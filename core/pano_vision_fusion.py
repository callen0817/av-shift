# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Unified 360° & Cubemap Panorama Vision Fusion Engine

Supports BOTH:
1. Embedded ASTM E57 `images2D` panoramas:
   - Pinhole cubemap faces (e.g. Matterport E57 6x4096x4096 calibrated views)
   - Spherical equirectangular panoramas (e.g. Leica RTC360 / BLK360 / FARO E57)
2. NavVis VLX / IVION `.bundle` panoramas (ZIP archive or extracted directory):
   - Equirectangular `.jpg` panoramas + `poses.csv` / `info/*-info.json` + alignment transforms

Pipeline:
- Extracts calibrated 6-DoF camera views (`CalibratedPanoView`)
- Converts equirectangular panoramas into distortion-free 90°-FOV rectilinear views
- Runs GPU-accelerated open-vocabulary architectural detection (YOLO-World via ultralytics)
  for Doors, Windows, and Casework
- Unprojects 2D bounding boxes via exact 3D camera rays onto extracted 3D wall planes
  with nearest-wall line-of-sight occlusion checking and multi-view consensus voting
- Fuses vision openings with LiDAR-detected openings calibrated by ReiSource's 143-model priors
"""

import io
import math
import os
import struct
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.learned_architectural_priors import get_door_priors, get_window_priors
from core.navvis_fusion import rotation_matrix_from_quaternion
from core.navvis_unifier import NavVisDatasetUnifier


# ---------------------------------------------------------------------------
# Low-level E57 CRC-paged binary helper (reads XML & JPEG blobs without
# loading gigabytes of 3D point buffers)
# ---------------------------------------------------------------------------

def has_e57_images2d(e57_path: str) -> bool:
    """Fast check (<0.1s on local disk) whether an ASTM E57 file contains embedded `images2D` panoramas."""
    if not e57_path or not os.path.isfile(e57_path) or not e57_path.lower().endswith(".e57"):
        return False
    try:
        with open(e57_path, "rb") as f:
            hdr = f.read(48)
            if len(hdr) < 48 or not hdr.startswith(b"ASTM-E57"):
                return False
            _, _, _, _, xml_off, xml_len, page_sz = struct.unpack("<8sIIQQQQ", hdr)
            xml_bytes = read_e57_logical_bytes(f, xml_off, xml_len, int(page_sz))
        return b"<images2D" in xml_bytes and (
            b"pinholeRepresentation" in xml_bytes or b"sphericalRepresentation" in xml_bytes
        )
    except Exception:
        return False


def read_e57_logical_bytes(fh, phys_off: int, length: int, page_sz: int = 1024) -> bytes:
    """Reads `length` logical bytes starting at physical byte offset `phys_off`, stripping 4-byte E57 page CRCs."""
    page_data_sz = page_sz - 4
    start_page = phys_off // page_sz
    in_first = phys_off % page_sz
    n_pages = (in_first + length + page_data_sz - 1) // page_data_sz + 1
    fh.seek(start_page * page_sz)
    raw = fh.read(n_pages * page_sz)
    if not raw:
        return b""
    buf = bytearray()
    for p in range(n_pages):
        s = p * page_sz
        chunk = raw[s : s + page_data_sz]
        if p == 0:
            chunk = chunk[in_first:]
        buf.extend(chunk)
        if len(buf) >= length:
            break
    return bytes(buf[:length])


@dataclass
class CalibratedPanoView:
    """Unified calibrated perspective (pinhole) camera view in world metric coordinates."""
    view_id: str
    station_id: str
    pos: np.ndarray            # (3,) world camera position in meters
    R_cam_to_world: np.ndarray # (3, 3) orthonormal matrix mapping camera axes -> world axes
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    # Camera axis sign convention:
    # ASTM E57 pinhole standard: +X right, +Y up, -Z forward => forward_sign=-1.0, up_sign=+1.0
    # OpenCV pinhole standard:   +X right, +Y down, +Z forward => forward_sign=+1.0, up_sign=-1.0
    forward_sign: float = -1.0
    up_sign: float = 1.0
    source_meta: dict = field(default_factory=dict)

    @property
    def forward_world(self) -> np.ndarray:
        """Unit viewing direction vector in world coordinates."""
        v = self.R_cam_to_world[:, 2] * self.forward_sign
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else v

    def is_horizontal_view(self, max_abs_pitch_z: float = 0.45) -> bool:
        """Returns True for wall-facing horizontal views (rejects straight-up ceiling / straight-down floor faces)."""
        return abs(float(self.forward_world[2])) <= max_abs_pitch_z

    def pixel_to_world_ray(self, u: float, v: float) -> np.ndarray:
        """Unprojects pixel coordinate (u, v) to a unit 3D ray direction in world coordinates."""
        x_c = (float(u) - self.cx) / self.fx
        # If camera +Y is UP (up_sign=+1), moving down in image (+v) decreases camera y_c
        y_c = -self.up_sign * ((float(v) - self.cy) / self.fy)
        z_c = self.forward_sign
        ray_cam = np.array([x_c, y_c, z_c], dtype=float)
        ray_w = self.R_cam_to_world @ ray_cam
        n = float(np.linalg.norm(ray_w))
        return ray_w / n if n > 1e-12 else ray_w

    def project_world_point(self, pt_world: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """Projects a 3D world point into (u, v, depth_m), or None if behind camera."""
        p_c = self.R_cam_to_world.T @ (np.asarray(pt_world, dtype=float) - self.pos)
        depth = float(p_c[2] * self.forward_sign)
        if depth <= 1e-3:
            return None
        u = self.cx + self.fx * (float(p_c[0]) / depth)
        v = self.cy - self.up_sign * self.fy * (float(p_c[1]) / depth)
        return float(u), float(v), depth


# ---------------------------------------------------------------------------
# Equirectangular -> 90° FOV Rectilinear Virtual Camera Generator
# ---------------------------------------------------------------------------

def _equirect_to_rectilinear_views(
    img_bgr: np.ndarray,
    pos: np.ndarray,
    R_pano_to_world: np.ndarray,
    station_id: str,
    n_yaw: int = 6,
    out_size: int = 1024,
    fov_deg: float = 90.0,
) -> List[Tuple[CalibratedPanoView, np.ndarray]]:
    """
    Slices a 360° equirectangular panorama into `n_yaw` distortion-free horizontal
    rectilinear perspective crops (default 6 views x 90° FOV with 30° horizontal overlap).
    Uses OpenCV camera convention (+X right, +Y down, +Z forward) in world coords.
    """
    h_eq, w_eq = img_bgr.shape[:2]
    f = 0.5 * out_size / math.tan(math.radians(fov_deg * 0.5))
    cx = cy = 0.5 * out_size

    # Precompute pixel grid in OpenCV camera coordinates (+x right, +y down, +z forward)
    u_grid, v_grid = np.meshgrid(np.arange(out_size, dtype=np.float32), np.arange(out_size, dtype=np.float32))
    x_c = (u_grid - cx) / f
    y_c = (v_grid - cy) / f
    z_c = np.ones_like(x_c)
    inv_norm = 1.0 / np.sqrt(x_c * x_c + y_c * y_c + z_c * z_c)
    dirs_cam = np.stack([x_c * inv_norm, y_c * inv_norm, z_c * inv_norm], axis=-1)  # (H, W, 3)

    results = []
    # Base local pano orientation: pano +X = forward (lon=0), +Y = left (lon=+pi/2), +Z = up
    # In OpenCV cam looking along pano yaw: cam +Z = [cos(y), sin(y), 0], cam +X = [sin(y), -cos(y), 0] (right), cam +Y = [0, 0, -1] (down)
    for k in range(n_yaw):
        yaw = (2.0 * math.pi * k) / n_yaw
        cy_a, sy_a = math.cos(yaw), math.sin(yaw)
        R_cam_to_pano = np.array([
            [sy_a,   0.0, cy_a],
            [-cy_a,  0.0, sy_a],
            [0.0,   -1.0, 0.0],
        ], dtype=np.float32)

        dirs_pano = dirs_cam @ R_cam_to_pano.T
        lon = np.arctan2(dirs_pano[..., 1], dirs_pano[..., 0])
        lat = np.arcsin(np.clip(dirs_pano[..., 2], -1.0, 1.0))

        # Match core/navvis_fusion.py convention: u = (lon/(2*pi) + 0.5) * W, v = (0.5 - lat/pi) * H
        map_x = ((lon / (2.0 * math.pi) + 0.5) * w_eq).astype(np.float32) % float(w_eq)
        map_y = np.clip((0.5 - lat / math.pi) * h_eq, 0.0, float(h_eq - 1)).astype(np.float32)

        crop_bgr = cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        R_cam_to_world = R_pano_to_world @ R_cam_to_pano.astype(float)
        view = CalibratedPanoView(
            view_id=f"{station_id}_yaw{int(round(math.degrees(yaw))):03d}",
            station_id=station_id,
            pos=np.asarray(pos, dtype=float),
            R_cam_to_world=R_cam_to_world,
            width=out_size,
            height=out_size,
            fx=float(f),
            fy=float(f),
            cx=float(cx),
            cy=float(cy),
            forward_sign=1.0,
            up_sign=-1.0,
        )
        results.append((view, crop_bgr))
    return results


# ---------------------------------------------------------------------------
# Source Readers: E57 Embedded images2D & NavVis .bundle
# ---------------------------------------------------------------------------

class E57PanoReader:
    """
    Lightweight reader for embedded `images2D` panoramas inside ASTM E57 files
    (Matterport pinhole cubemaps AND Leica/FARO spherical equirectangular panos).
    """

    def __init__(self, e57_path: str, forward_sign: float = -1.0, up_sign: float = 1.0):
        self.e57_path = os.path.abspath(e57_path)
        self.forward_sign = float(forward_sign)
        self.up_sign = float(up_sign)
        self.page_sz = 1024
        self.entries: List[dict] = []
        self._parse_xml()

    def _parse_xml(self):
        with open(self.e57_path, "rb") as f:
            hdr = f.read(48)
            if len(hdr) < 48 or not hdr.startswith(b"ASTM-E57"):
                raise ValueError(f"Not a valid ASTM E57 file: {self.e57_path}")
            _, _, _, _, xml_off, xml_len, page_sz = struct.unpack("<8sIIQQQQ", hdr)
            self.page_sz = int(page_sz)
            xml_bytes = read_e57_logical_bytes(f, xml_off, xml_len, self.page_sz)

        root = ET.fromstring(xml_bytes)
        ns = {"e": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}

        def _find(elem, tag):
            return elem.find(f"e:{tag}", ns) if ns else elem.find(tag)

        def _fval(parent, tag, default=0.0):
            if parent is None:
                return default
            el = _find(parent, tag)
            return float(el.text) if (el is not None and el.text) else default

        images2d = _find(root, "images2D")
        if images2d is None:
            return

        for idx, child in enumerate(images2d):
            pose = _find(child, "pose")
            if pose is None:
                continue
            rot = _find(pose, "rotation")
            tr = _find(pose, "translation")
            q = [_fval(rot, "w", 1.0), _fval(rot, "x", 0.0), _fval(rot, "y", 0.0), _fval(rot, "z", 0.0)]
            t = [_fval(tr, "x", 0.0), _fval(tr, "y", 0.0), _fval(tr, "z", 0.0)]
            R = rotation_matrix_from_quaternion(*q)
            station_id = f"st_{round(t[0], 2)}_{round(t[1], 2)}_{round(t[2], 2)}"

            pin = _find(child, "pinholeRepresentation")
            sph = _find(child, "sphericalRepresentation")
            if pin is not None:
                jpeg = _find(pin, "jpegImage")
                if jpeg is None or "fileOffset" not in jpeg.attrib:
                    continue
                fl = _fval(pin, "focalLength", 0.5)
                pw = max(1e-9, _fval(pin, "pixelWidth", 1.0 / 4096.0))
                ph = max(1e-9, _fval(pin, "pixelHeight", 1.0 / 4096.0))
                w = int(_fval(pin, "imageWidth", 4096))
                h = int(_fval(pin, "imageHeight", 4096))
                view = CalibratedPanoView(
                    view_id=f"e57_pin_{idx:04d}",
                    station_id=station_id,
                    pos=np.array(t, dtype=float),
                    R_cam_to_world=R,
                    width=w,
                    height=h,
                    fx=fl / pw,
                    fy=fl / ph,
                    cx=_fval(pin, "principalPointX", w * 0.5),
                    cy=_fval(pin, "principalPointY", h * 0.5),
                    forward_sign=self.forward_sign,
                    up_sign=self.up_sign,
                )
                self.entries.append({
                    "kind": "pinhole",
                    "view": view,
                    "fileOffset": int(jpeg.attrib["fileOffset"]),
                    "length": int(jpeg.attrib["length"]),
                    "q": q,
                    "t": t,
                })
            elif sph is not None:
                jpeg = _find(sph, "jpegImage")
                if jpeg is None or "fileOffset" not in jpeg.attrib:
                    continue
                self.entries.append({
                    "kind": "spherical",
                    "station_id": station_id,
                    "pos": np.array(t, dtype=float),
                    "R_cam_to_world": R,
                    "fileOffset": int(jpeg.attrib["fileOffset"]),
                    "length": int(jpeg.attrib["length"]),
                    "q": q,
                    "t": t,
                })

    def to_navvis_style_index(self) -> dict:
        """Exports station poses in the unified `navvis_index` schema for story detection & normal orientation."""
        seen = set()
        panos = []
        for idx, ent in enumerate(self.entries):
            t = ent["t"]
            key = (round(t[0], 2), round(t[1], 2), round(t[2], 2))
            if key in seen:
                continue
            seen.add(key)
            panos.append({
                "global_id": f"e57_station_{len(panos):04d}",
                "dataset_source": os.path.basename(self.e57_path),
                "timestamp": float(idx),
                "global_pose": [float(t[0]), float(t[1]), float(t[2])],
                "quaternion": [float(v) for v in ent["q"]],
            })
        return {
            "project_root": os.path.dirname(self.e57_path),
            "source_type": "e57_images2D",
            "datasets_count": 1,
            "total_panoramas": len(panos),
            "site_floors": [],
            "panos": panos,
        }

    def iter_horizontal_views(self, max_views: Optional[int] = None, resize_to: int = 1024):
        """Yields (CalibratedPanoView, bgr_image) pairs for all horizontal views (sorted by fileOffset for fast streaming)."""
        emitted = 0
        ordered = sorted(self.entries, key=lambda e: int(e.get("fileOffset", 0)))
        with open(self.e57_path, "rb") as fh:
            for ent in ordered:
                if max_views is not None and emitted >= max_views:
                    break
                if ent["kind"] == "pinhole":
                    view: CalibratedPanoView = ent["view"]
                    if not view.is_horizontal_view():
                        continue
                    raw = read_e57_logical_bytes(fh, ent["fileOffset"], ent["length"] + 32, self.page_sz)
                    soi = raw.find(b"\xff\xd8\xff")
                    if soi < 0:
                        continue
                    jpg = raw[soi : soi + ent["length"]]
                    img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    if resize_to and (img.shape[1] != resize_to or img.shape[0] != resize_to):
                        sx = float(resize_to) / float(view.width)
                        sy = float(resize_to) / float(view.height)
                        img = cv2.resize(img, (resize_to, resize_to), interpolation=cv2.INTER_AREA)
                        view = CalibratedPanoView(
                            view_id=view.view_id,
                            station_id=view.station_id,
                            pos=view.pos,
                            R_cam_to_world=view.R_cam_to_world,
                            width=resize_to,
                            height=resize_to,
                            fx=view.fx * sx,
                            fy=view.fy * sy,
                            cx=view.cx * sx,
                            cy=view.cy * sy,
                            forward_sign=view.forward_sign,
                            up_sign=view.up_sign,
                        )
                    yield view, img
                    emitted += 1
                elif ent["kind"] == "spherical":
                    raw = read_e57_logical_bytes(fh, ent["fileOffset"], ent["length"] + 32, self.page_sz)
                    soi = raw.find(b"\xff\xd8\xff")
                    if soi < 0:
                        continue
                    jpg = raw[soi : soi + ent["length"]]
                    eq_img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if eq_img is None:
                        continue
                    for v, crop in _equirect_to_rectilinear_views(
                        eq_img, ent["pos"], ent["R_cam_to_world"], ent["station_id"], n_yaw=6, out_size=resize_to or 1024
                    ):
                        if max_views is not None and emitted >= max_views:
                            break
                        yield v, crop
                        emitted += 1


# NavVis IVION `.nvr` cubemap face orientations in `cam_head` local frame
# (each 3x3 column matrix = [right_col, down_col, forward_col] in OpenCV +X right, +Y down, +Z forward):
# Verified against real NavVis VLX bundles + Revit GT:
#   Face 0 = +X, Face 1 = -X, Face 2 = +Y, Face 3 = -Y (Face 4 = +Z ceiling, Face 5 = -Z floor)
_NVR_FACE_ROTATIONS = {
    0: np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float),
    1: np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float),
    2: np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float),
    3: np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=float),
}


def decode_nvr_depth_faces(raw_bytes: bytes) -> Dict[int, np.ndarray]:
    """
    Decodes the 48 embedded 24-bit metric depth PNG tiles from the tail of a NavVis `.nvr`
    file into 4 horizontal `512x512` float32 Euclidean ray-distance maps (in meters)
    for cubemap Faces 0..3 (+X, -X, +Y, -Y).
    Exact NavVis formula (verified to 3mm): depth_m = (R + 256*G + 65536*B) / 1000.0.
    """
    if not raw_bytes or not raw_bytes.startswith(b"NVR"):
        return {}
    # Find tail PNG blocks (each cubemap face has 8 tiles: 4 rows x 2 cols of 128x256)
    png_spans: List[Tuple[int, int]] = []
    pos_idx = 0
    while True:
        idx = raw_bytes.find(b"\x89PNG\r\n\x1a\n", pos_idx)
        if idx < 0:
            break
        end = raw_bytes.find(b"IEND", idx)
        if end < 0:
            break
        png_spans.append((idx, end + 8))
        pos_idx = end + 8
    if len(png_spans) < 32:
        return {}

    depth_faces: Dict[int, np.ndarray] = {}
    for fi in range(4):
        rows = []
        ok = True
        for r in range(4):
            s0, e0 = png_spans[fi * 8 + r * 2]
            s1, e1 = png_spans[fi * 8 + r * 2 + 1]
            t0 = cv2.imdecode(np.frombuffer(raw_bytes[s0:e0], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            t1 = cv2.imdecode(np.frombuffer(raw_bytes[s1:e1], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if t0 is None or t1 is None or t0.ndim != 3 or t1.ndim != 3:
                ok = False
                break
            rows.append(np.hstack([t0, t1]))
        if not ok or len(rows) != 4:
            continue
        bgr = np.vstack(rows)
        # OpenCV loads PNG as BGR -> R=bgr[...,2], G=bgr[...,1], B=bgr[...,0]
        d_mm = (
            bgr[..., 2].astype(np.float32)
            + 256.0 * bgr[..., 1].astype(np.float32)
            + 65536.0 * bgr[..., 0].astype(np.float32)
        )
        depth_faces[fi] = d_mm * 0.001
    return depth_faces


def enrich_detections_with_depth(
    view: CalibratedPanoView,
    dets: List[dict],
    depth_map: Optional[np.ndarray],
) -> List[dict]:
    """
    Samples the calibrated Euclidean depth map inside each 2D bounding box to attach:
      - `optical_depth_m`: robust median ray distance (meters)
      - `pt3d`: exact 3D world centroid [x, y, z]
      - `bbox3d`: tight 3D world AABB [x0, y0, z0, x1, y1, z1] (rejecting background depth bleed)
    """
    if depth_map is None or not dets:
        return dets
    dh, dw = depth_map.shape[:2]
    sx = float(dw) / max(1.0, float(view.width))
    sy = float(dh) / max(1.0, float(view.height))

    for det in dets:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        # Sample inner 60% of box on a 5x5 grid
        us = np.linspace(x1 + 0.20 * bw, x2 - 0.20 * bw, 5)
        vs = np.linspace(y1 + 0.20 * bh, y2 - 0.20 * bh, 5)
        samples_d = []
        samples_uv = []
        for vv in vs:
            iy = int(np.clip(round(vv * sy), 0, dh - 1))
            for uu in us:
                ix = int(np.clip(round(uu * sx), 0, dw - 1))
                dm = float(depth_map[iy, ix])
                if 0.25 <= dm <= 20.0:
                    samples_d.append(dm)
                    samples_uv.append((float(uu), float(vv), dm))
        if len(samples_d) < 3:
            continue
        med_d = float(np.median(samples_d))
        det["optical_depth_m"] = round(med_d, 3)

        # Back-project inner samples within ±0.40m of median depth to build clean 3D AABB
        pts3d = []
        for uu, vv, dm in samples_uv:
            if abs(dm - med_d) <= 0.40:
                ray = view.pixel_to_world_ray(uu, vv)
                pts3d.append(view.pos + ray * dm)
        if not pts3d:
            ray_c = view.pixel_to_world_ray(0.5 * (x1 + x2), 0.5 * (y1 + y2))
            pts3d = [view.pos + ray_c * med_d]
        arr = np.asarray(pts3d, dtype=float)
        c3 = np.median(arr, axis=0)
        det["pt3d"] = [round(float(c3[0]), 3), round(float(c3[1]), 3), round(float(c3[2]), 3)]
        # Also project full bbox edges at med_d for accurate casework width/height extent
        edge_pts = []
        for (eu, ev) in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            edge_pts.append(view.pos + view.pixel_to_world_ray(eu, ev) * med_d)
        all_pts = np.vstack([arr, np.asarray(edge_pts, dtype=float)])
        mn = np.min(all_pts, axis=0)
        mx = np.max(all_pts, axis=0)
        det["bbox3d"] = [
            round(float(mn[0]), 3), round(float(mn[1]), 3), round(float(mn[2]), 3),
            round(float(mx[0]), 3), round(float(mx[1]), 3), round(float(mx[2]), 3),
        ]
    return dets


def decode_nvr_horizontal_cubemap_faces(
    raw_bytes: bytes,
    pos: np.ndarray,
    R_cam_head_to_world: np.ndarray,
    station_id: str,
    level: int = 1,
    resize_to: Optional[int] = None,
    include_depth: bool = False,
) -> List[Tuple]:
    """
    Natively decodes NavVis IVION `.nvr` (`NVR\\x01`) multi-resolution WebP cubemap files
    into 4 calibrated 90°-FOV horizontal perspective faces (Faces 0..3: +X, -X, +Y, -Y),
    skipping ceiling (Face 4) and floor (Face 5).
    When `include_depth=True`, yields `(CalibratedPanoView, face_bgr, depth_m_512)` triples.
    """
    if not raw_bytes or not raw_bytes.startswith(b"NVR"):
        return []

    depth_faces = decode_nvr_depth_faces(raw_bytes) if include_depth else {}

    # Fast header scan of all RIFF....WEBP chunk spans without decoding unused levels
    spans: List[Tuple[int, int]] = []
    pos_idx = 4
    n_bytes = len(raw_bytes)
    while pos_idx + 12 <= n_bytes:
        idx = raw_bytes.find(b"RIFF", pos_idx)
        if idx < 0 or idx + 12 > n_bytes:
            break
        sz = struct.unpack("<I", raw_bytes[idx + 4 : idx + 8])[0]
        if raw_bytes[idx + 8 : idx + 12] == b"WEBP" and idx + 8 + sz <= n_bytes:
            spans.append((idx, idx + 8 + sz))
            pos_idx = idx + 8 + sz
        else:
            pos_idx = idx + 4

    n_levels = len(spans) // 48
    if n_levels < 1:
        return []
    use_lvl = min(max(0, int(level)), n_levels - 1)
    lvl_base = use_lvl * 48

    results: List[Tuple] = []
    pos_arr = np.asarray(pos, dtype=float)

    def _decode_one_face(fi: int):
        f_base = lvl_base + fi * 8
        rows_img = []
        for r in range(4):
            s0, e0 = spans[f_base + r * 2]
            s1, e1 = spans[f_base + r * 2 + 1]
            t0 = cv2.imdecode(np.frombuffer(raw_bytes[s0:e0], dtype=np.uint8), cv2.IMREAD_COLOR)
            t1 = cv2.imdecode(np.frombuffer(raw_bytes[s1:e1], dtype=np.uint8), cv2.IMREAD_COLOR)
            if t0 is None or t1 is None:
                return None
            rows_img.append(np.hstack([t0, t1]))
        face_img = np.vstack(rows_img)
        if resize_to and (face_img.shape[1] != resize_to or face_img.shape[0] != resize_to):
            face_img = cv2.resize(face_img, (resize_to, resize_to), interpolation=cv2.INTER_AREA)

        h_f, w_f = face_img.shape[:2]
        R_cam_to_world = R_cam_head_to_world @ _NVR_FACE_ROTATIONS[fi]
        view = CalibratedPanoView(
            view_id=f"{station_id}_face{fi}",
            station_id=station_id,
            pos=pos_arr,
            R_cam_to_world=R_cam_to_world,
            width=w_f,
            height=h_f,
            fx=0.5 * float(w_f),
            fy=0.5 * float(h_f),
            cx=0.5 * float(w_f),
            cy=0.5 * float(h_f),
            forward_sign=1.0,
            up_sign=-1.0,
        )
        return (view, face_img, depth_faces.get(fi)) if include_depth else (view, face_img)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        for item in pool.map(_decode_one_face, range(4)):
            if item is not None:
                results.append(item)
    return results


class NavVisBundlePanoReader:
    """
    Reads equirectangular panoramas + 6-DoF poses directly from either:
    - A NavVis `.bundle` ZIP archive (streaming JPGs from the archive without full extraction)
    - An extracted NavVis dataset directory
    """

    def __init__(self, bundle_path: str, navvis_index: Optional[dict] = None):
        self.bundle_path = os.path.abspath(bundle_path)
        self.is_zip = os.path.isfile(self.bundle_path) and zipfile.is_zipfile(self.bundle_path)
        self.navvis_index = navvis_index
        if self.navvis_index is None:
            if os.path.isdir(self.bundle_path):
                unifier = NavVisDatasetUnifier(self.bundle_path)
                poses = unifier.load_and_unify_poses()
                self.navvis_index = {
                    "project_root": self.bundle_path,
                    "datasets_count": len(unifier.datasets),
                    "total_panoramas": len(poses),
                    "site_floors": unifier._parse_site_model(),
                    "panos": poses,
                }
            elif self.is_zip:
                import tempfile
                with tempfile.TemporaryDirectory(prefix="nv_meta_") as td:
                    with zipfile.ZipFile(self.bundle_path, "r") as zf:
                        meta = [m for m in zf.namelist() if m.endswith((".xml", ".csv", ".json"))]
                        zf.extractall(td, members=meta)
                    unifier = NavVisDatasetUnifier(td)
                    poses = unifier.load_and_unify_poses()
                    self.navvis_index = {
                        "project_root": self.bundle_path,
                        "datasets_count": len(unifier.datasets),
                        "total_panoramas": len(poses),
                        "site_floors": unifier._parse_site_model(),
                        "panos": poses,
                    }

    def iter_horizontal_views(
        self,
        max_views: Optional[int] = None,
        resize_to: int = 1024,
        station_stride: int = 1,
        include_depth: bool = False,
    ):
        """Yields `(CalibratedPanoView, bgr_image)` or `(CalibratedPanoView, bgr_image, depth_m)` for each NavVis panorama."""
        panos = (self.navvis_index or {}).get("panos", [])
        if not panos:
            return
        emitted = 0
        zf = zipfile.ZipFile(self.bundle_path, "r") if self.is_zip else None
        zip_lookup = {}
        if zf is not None:
            for name in zf.namelist():
                norm = name.replace("\\", "/").lstrip("./")
                zip_lookup[norm.lower()] = name
                zip_lookup[os.path.basename(norm).lower()] = name
        try:
            for p_idx in range(0, len(panos), max(1, int(station_stride))):
                if max_views is not None and emitted >= max_views:
                    break
                p = panos[p_idx]
                rel = (p.get("relative_image_path") or "").replace("\\", "/").lstrip("./")
                pos = np.array(p["global_pose"], dtype=float)
                R = rotation_matrix_from_quaternion(*p["quaternion"])
                st_id = p.get("global_id", f"nv_{p_idx:04d}")

                raw_nvr = None
                img = None
                if zf is not None:
                    cand = zip_lookup.get(rel.lower()) or zip_lookup.get(os.path.basename(rel).lower())
                    if cand:
                        low_c = cand.lower()
                        if low_c.endswith(".nvr"):
                            raw_nvr = zf.read(cand)
                        elif low_c.endswith((".jpg", ".jpeg", ".png")):
                            img = cv2.imdecode(np.frombuffer(zf.read(cand), dtype=np.uint8), cv2.IMREAD_COLOR)
                else:
                    full = os.path.join(self.bundle_path, rel)
                    if os.path.isfile(full):
                        low_f = full.lower()
                        if low_f.endswith(".nvr"):
                            with open(full, "rb") as nf:
                                raw_nvr = nf.read()
                        elif low_f.endswith((".jpg", ".jpeg", ".png")):
                            img = cv2.imread(full, cv2.IMREAD_COLOR)

                if raw_nvr is not None:
                    for item in decode_nvr_horizontal_cubemap_faces(
                        raw_nvr, pos, R, st_id, level=1, resize_to=resize_to, include_depth=include_depth
                    ):
                        if max_views is not None and emitted >= max_views:
                            break
                        yield item
                        emitted += 1
                elif img is not None:
                    for v, crop in _equirect_to_rectilinear_views(img, pos, R, st_id, n_yaw=6, out_size=resize_to or 1024):
                        if max_views is not None and emitted >= max_views:
                            break
                        yield (v, crop, None) if include_depth else (v, crop)
                        emitted += 1
        finally:
            if zf is not None:
                zf.close()


# ---------------------------------------------------------------------------
# GPU Architectural Opening & Casework Detector (Custom Fine-Tuned YOLO or YOLO-World)
# ---------------------------------------------------------------------------

DEFAULT_CUSTOM_WEIGHTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "weights",
    "reisource_arch_yolo.pt",
)

CUSTOM_ARCH_CLASSES = {0: "Door", 1: "Window", 2: "Casework", 3: "PlumbingFixture", 4: "Column"}

DEFAULT_ARCH_PROMPTS = [
    "door",
    "wooden door",
    "glass door",
    "doorway",
    "window",
    "glass window",
    "kitchen cabinet",
    "cabinet",
    "wardrobe",
    "toilet",
    "sink",
    "bathtub",
]

PROMPT_TO_SEMANTIC = {
    "door": "Door",
    "wooden door": "Door",
    "glass door": "Door",
    "doorway": "Door",
    "window": "Window",
    "glass window": "Window",
    "kitchen cabinet": "Casework",
    "cabinet": "Casework",
    "wardrobe": "Casework",
    "toilet": "PlumbingFixture",
    "sink": "PlumbingFixture",
    "bathtub": "PlumbingFixture",
    "Door": "Door",
    "Window": "Window",
    "Casework": "Casework",
    "PlumbingFixture": "PlumbingFixture",
    "Column": "Column",
}


def estimate_window_mullion_bays(
    img_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    max_bays: int = 6,
) -> int:
    """
    Estimates the number of vertical window panes/bays separated by interior vertical mullions
    from a calibrated RGB window crop using vertical Sobel edge energy projection.
    Returns integer bay count >= 1 (e.g. 2 for a paired double-hung / casement window).
    """
    if img_bgr is None or img_bgr.size == 0:
        return 1
    h_img, w_img = img_bgr.shape[:2]
    ix1, ix2 = max(0, int(round(x1))), min(w_img, int(round(x2)))
    iy1, iy2 = max(0, int(round(y1))), min(h_img, int(round(y2)))
    bw, bh = ix2 - ix1, iy2 - iy1
    if bw < 48 or bh < 40:
        return 1
    # Crop inner 70% vertically to avoid head/sill frame edges
    my = int(0.15 * bh)
    roi = img_bgr[iy1 + my : iy2 - my, ix1:ix2]
    if roi.size == 0:
        return 1
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Vertical edge energy (mullions create strong continuous vertical edges spanning most of the window height)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    col_energy = np.mean(gx, axis=0)
    if len(col_energy) < 16:
        return 1
    k = max(3, int(round(bw * 0.025)) | 1)
    smooth = np.convolve(col_energy, np.ones(k, dtype=np.float32) / float(k), mode="same")
    # Ignore outer 14% left/right jamb borders
    margin = max(4, int(0.14 * bw))
    interior = smooth[margin : bw - margin]
    if len(interior) < 8:
        return 1
    med = float(np.median(interior))
    p90 = float(np.percentile(interior, 90))
    thresh = max(med * 2.1, med + 0.55 * (p90 - med), 18.0)
    min_sep = max(6, int(0.14 * bw))

    peaks = []
    for idx in np.argsort(interior)[::-1]:
        if interior[idx] < thresh:
            break
        if all(abs(int(idx) - p) >= min_sep for p in peaks):
            peaks.append(int(idx))
        if len(peaks) >= max_bays - 1:
            break
    return min(max_bays, len(peaks) + 1)


class PanoOpeningDetector:
    """
    GPU-accelerated architectural detector supporting:
      1. `hybrid` (default when custom weights exist): Class-routed ensemble using fine-tuned
         ReiSource Architectural YOLO for high-precision Doors/Windows + YOLO-World v2 for
         open-vocabulary Casework & PlumbingFixtures (FP16 on CUDA).
      2. Custom fine-tuned ReiSource Architectural YOLO weights (`Door`, `Window`, `Casework`, `PlumbingFixture`, `Column`).
      3. Open-vocabulary YOLO-World v2 (`yolov8s-worldv2.pt`) zero-shot fallback.
    """

    def __init__(self, model_name: str = "auto", conf_thresh: float = 0.16, device: str = "auto"):
        if model_name == "auto":
            model_name = "hybrid" if os.path.isfile(DEFAULT_CUSTOM_WEIGHTS) else "yolov8s-worldv2.pt"
        elif model_name == "custom":
            model_name = DEFAULT_CUSTOM_WEIGHTS
        elif model_name == "world":
            model_name = "yolov8s-worldv2.pt"
        self.model_name = model_name
        self.conf_thresh = float(conf_thresh)
        self.device = device
        self.model = None
        self.aux_world_model = None
        self.is_custom = False
        self.is_hybrid = (model_name == "hybrid")
        self.prompts = list(DEFAULT_ARCH_PROMPTS)
        self.aux_prompts = ["kitchen cabinet", "cabinet", "wardrobe", "toilet", "sink", "bathtub"]

    def _ensure_loaded(self):
        if self.model is not None:
            return
        import torch
        from ultralytics import YOLO, YOLOWorld

        if self.device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.is_hybrid and os.path.isfile(DEFAULT_CUSTOM_WEIGHTS):
            self.is_custom = True
            self.model = YOLO(DEFAULT_CUSTOM_WEIGHTS)
            self.aux_world_model = YOLOWorld("yolov8s-worldv2.pt")
            self.aux_world_model.set_classes(self.aux_prompts)
            return

        bn = os.path.basename(self.model_name).lower()
        is_stock_world = ("world" in bn) and ("reisource" not in bn) and (not os.path.isfile(self.model_name) or bn.startswith("yolov8"))
        if is_stock_world:
            self.is_custom = False
            self.model = YOLOWorld(self.model_name)
            self.model.set_classes(self.prompts)
        else:
            self.is_custom = True
            self.model = YOLO(self.model_name)

    def detect_batch(self, images_bgr: List[np.ndarray], imgsz: int = 640) -> List[List[dict]]:
        """Runs batched FP16 GPU detection on BGR images, returning per-image lists of semantic boxes."""
        if not images_bgr:
            return []
        self._ensure_loaded()
        use_half = str(self.device).startswith("cuda")
        results = self.model.predict(
            images_bgr,
            conf=self.conf_thresh,
            iou=0.45,
            imgsz=imgsz,
            device=self.device,
            half=use_half,
            verbose=False,
        )
        out_all = []
        for res in results:
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                names_map = getattr(res, "names", None) or (CUSTOM_ARCH_CLASSES if self.is_custom else None)
                for box, cf, ci in zip(xyxy, confs, clss):
                    if self.is_custom:
                        raw_label = str(names_map.get(ci, CUSTOM_ARCH_CLASSES.get(ci, "unknown"))) if isinstance(names_map, dict) else CUSTOM_ARCH_CLASSES.get(ci, "unknown")
                        sem = PROMPT_TO_SEMANTIC.get(raw_label) or PROMPT_TO_SEMANTIC.get(raw_label.lower())
                        # In hybrid mode, route Casework/Plumbing to the auxiliary open-vocab YOLO-World head
                        if self.aux_world_model is not None and sem in ("Casework", "PlumbingFixture"):
                            continue
                    else:
                        raw_label = self.prompts[ci] if 0 <= ci < len(self.prompts) else "unknown"
                        sem = PROMPT_TO_SEMANTIC.get(raw_label)
                    if not sem:
                        continue
                    dets.append({
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                        "conf": float(cf),
                        "raw_label": raw_label,
                        "semantic": sem,
                    })
            out_all.append(dets)

        # Hybrid mode: append open-vocab Casework & PlumbingFixture boxes from YOLO-World v2
        if self.aux_world_model is not None:
            aux_results = self.aux_world_model.predict(
                images_bgr,
                conf=self.conf_thresh,
                iou=0.45,
                imgsz=imgsz,
                device=self.device,
                half=use_half,
                verbose=False,
            )
            for dets, res in zip(out_all, aux_results):
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    for box, cf, ci in zip(xyxy, confs, clss):
                        raw_label = self.aux_prompts[ci] if 0 <= ci < len(self.aux_prompts) else "unknown"
                        sem = PROMPT_TO_SEMANTIC.get(raw_label)
                        if sem in ("Casework", "PlumbingFixture"):
                            dets.append({
                                "x1": float(box[0]),
                                "y1": float(box[1]),
                                "x2": float(box[2]),
                                "y2": float(box[3]),
                                "conf": float(cf),
                                "raw_label": raw_label,
                                "semantic": sem,
                            })
        return out_all


# ---------------------------------------------------------------------------
# 3D Ray-to-Wall Projection & Multi-View Consensus Fusion
# ---------------------------------------------------------------------------

def _intersect_ray_with_wall_2d(origin_xy: np.ndarray, ray_xy: np.ndarray, wall) -> Optional[Tuple[float, float]]:
    """
    Intersects 2D ray P(t) = origin_xy + t * ray_xy with wall segment [wall.start, wall.end].
    Returns (t, u_along_wall) if t > 0 and hit lies along the wall, else None.
    """
    d = wall.direction
    det = float(ray_xy[0] * (-d[1]) - ray_xy[1] * (-d[0]))
    if abs(det) < 1e-7:
        return None
    rhs = wall.start - origin_xy
    t = float((rhs[0] * (-d[1]) - rhs[1] * (-d[0])) / det)
    u = float((ray_xy[0] * rhs[1] - ray_xy[1] * rhs[0]) / det)
    if t <= 0.0:
        return None
    return t, u


def project_detection_to_host_wall(
    view: CalibratedPanoView,
    det: dict,
    walls: list,
    floor_z: float,
    ceiling_z: float,
    min_dist: float = 0.55,
    max_dist: float = 7.50,
    min_cos_incidence: float = 0.40,
) -> Optional[dict]:
    """
    Unprojects a 2D detection bounding box onto the nearest unobstructed 3D host wall
    and returns exact metric opening geometry along that wall.
    """
    x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
    uc = 0.5 * (x1 + x2)
    vc = 0.5 * (y1 + y2)

    # Reject degenerate tiny boxes or full-frame wall artifacts (allow tall close-up hallway doors up to 0.995 height)
    bw_frac = (x2 - x1) / max(1.0, float(view.width))
    bh_frac = (y2 - y1) / max(1.0, float(view.height))
    if bw_frac > 0.95 or bh_frac > 0.995 or bw_frac < 0.03 or bh_frac < 0.05:
        return None
    if bw_frac > 0.90 and bh_frac > 0.95:
        return None

    ray_c = view.pixel_to_world_ray(uc, vc)
    ray_xy = ray_c[:2]
    r_xy_norm = float(np.linalg.norm(ray_xy))
    if r_xy_norm < 0.25:
        return None
    ray_xy_u = ray_xy / r_xy_norm

    # Find nearest wall intersected by center ray (handles occlusion automatically!)
    best_wall = None
    best_t_2d = float("inf")
    best_u = 0.0
    best_cos = 0.0

    for w in walls:
        if getattr(w, "wall_type", "") == "LowDivider" or w.length < 0.65:
            continue
        hit = _intersect_ray_with_wall_2d(view.pos[:2], ray_xy_u, w)
        if hit is None:
            continue
        t_2d, u_hit = hit
        if u_hit < -0.05 or u_hit > w.length + 0.05:
            continue
        t_3d = t_2d / r_xy_norm
        if t_3d < min_dist or t_3d > max_dist:
            continue
        z_hit = float(view.pos[2] + t_3d * ray_c[2])
        if z_hit < floor_z - 0.15 or z_hit > ceiling_z + 0.20:
            continue
        if t_2d < best_t_2d:
            best_t_2d = t_2d
            best_wall = w
            best_u = u_hit
            best_cos = abs(float(np.dot(ray_xy_u, w.normal)))

    if best_wall is None or best_cos < min_cos_incidence:
        return None

    # Optical-depth occlusion verification (when NavVis .nvr 24-bit depth map is available)
    t_3d_wall = float(best_t_2d / r_xy_norm)
    opt_d = det.get("optical_depth_m")
    if isinstance(opt_d, (int, float)) and opt_d > 0.25:
        sem_chk = det.get("semantic")
        raw_chk = str(det.get("raw_label", "")).lower()
        if sem_chk == "Door" and "doorway" not in raw_chk:
            # Closed/flush door surface should sit near the host wall (or open slightly into room);
            # reject if an occluding obstacle is > 0.70m closer or if it's a distant reflection > 1.8m deeper
            if opt_d < t_3d_wall - 0.70 or opt_d > t_3d_wall + 1.80:
                return None
        elif sem_chk == "Window":
            # Glass windows may return optical depth at the glass OR beyond (exterior), never far in front of wall
            if opt_d < t_3d_wall - 0.65:
                return None

    # Project left, right, bottom, and top rays onto the host wall plane
    def _hit_on_wall(u_px: float, v_px: float) -> Optional[Tuple[float, float]]:
        r = view.pixel_to_world_ray(u_px, v_px)
        rn = float(np.linalg.norm(r[:2]))
        if rn < 0.20:
            return None
        res = _intersect_ray_with_wall_2d(view.pos[:2], r[:2] / rn, best_wall)
        if res is None:
            return None
        t2, u_w = res
        t3 = t2 / rn
        if t3 <= 0.1 or t3 > max_dist * 1.5:
            return None
        z_w = float(view.pos[2] + t3 * r[2])
        return u_w, z_w

    h_left = _hit_on_wall(x1, vc)
    h_right = _hit_on_wall(x2, vc)
    h_top = _hit_on_wall(uc, y1)
    h_bot = _hit_on_wall(uc, y2)
    if not (h_left and h_right and h_top and h_bot):
        return None

    u0 = min(h_left[0], h_right[0])
    u1 = max(h_left[0], h_right[0])
    u0_clamped = max(0.05, min(best_wall.length - 0.05, u0))
    u1_clamped = max(0.05, min(best_wall.length - 0.05, u1))
    width_m = float(u1_clamped - u0_clamped)
    u_mid = 0.5 * (u0_clamped + u1_clamped)

    z_sill = float(max(floor_z, min(h_bot[1], h_top[1])))
    z_head = float(min(ceiling_z - 0.05, max(h_bot[1], h_top[1])))
    height_m = float(z_head - z_sill)

    sem = det["semantic"]
    story_h = ceiling_z - floor_z
    door_priors = get_door_priors()
    win_priors = get_window_priors()

    if sem == "Door":
        # Doors must reach near the floor (sill <= floor_z + 0.55m; camera may slightly clip bottom of door frame)
        if (z_sill - floor_z) > 0.60:
            return None
        if not (0.50 <= width_m <= max(2.40, door_priors["width_max"])):
            return None
        if height_m < 1.35:
            return None
        # Snap door sill to floor_z and clamp head height to plausible door range
        sill_final = floor_z
        height_final = float(np.clip(z_head - floor_z, 1.85, min(2.45, story_h - 0.05)))
    elif sem == "Window":
        if not (0.38 <= width_m <= max(3.60, win_priors["width_max"])):
            return None
        if not (0.35 <= height_m <= min(story_h - 0.15, 2.60)):
            return None
        sill_final = float(max(floor_z + 0.15, z_sill))
        height_final = float(min(ceiling_z - sill_final - 0.05, height_m))
        if height_final < 0.35:
            return None
    else:
        return None

    return {
        "wall_id": best_wall.wall_id,
        "type": sem,
        "u_mid": float(u_mid),
        "width": round(width_m, 3),
        "height": round(height_final, 3),
        "sill_z": round(sill_final, 3),
        "conf": float(det["conf"]),
        "dist_m": round(float(best_t_2d / r_xy_norm), 2),
        "cos_inc": round(float(best_cos), 3),
        "station_id": view.station_id,
        "view_id": view.view_id,
        "mullion_bays": int(det.get("mullion_bays", 1) or 1),
    }


def fuse_pano_detections_to_walls(
    walls: list,
    views_with_dets: List[Tuple[CalibratedPanoView, List[dict]]],
    floor_z: float,
    ceiling_z: float,
    single_view_conf: float = 0.30,
    multi_view_conf: float = 0.18,
    merge_u_tol: float = 0.60,
) -> dict:
    """
    Projects all calibrated panorama detections onto the story's 3D walls,
    performs multi-view consensus clustering per wall, and fuses them with existing
    LiDAR-detected openings on each wall.
    """
    wall_by_id = {w.wall_id: w for w in walls}
    per_wall_hits: Dict[str, List[dict]] = {}

    for view, dets in views_with_dets:
        # Filter views belonging to this story (tripod/camera head sits ~0.8..2.0m above its own floor)
        if view.pos[2] < floor_z + 0.30 or view.pos[2] > ceiling_z + 0.15:
            continue
        for det in dets:
            if det.get("semantic") not in ("Door", "Window"):
                continue
            proj = project_detection_to_host_wall(view, det, walls, floor_z, ceiling_z)
            if proj is not None:
                per_wall_hits.setdefault(proj["wall_id"], []).append(proj)

    stats = {"projected_hits": 0, "clusters": 0, "added_doors": 0, "added_windows": 0, "verified_lidar": 0}

    for wid, hits in per_wall_hits.items():
        w = wall_by_id.get(wid)
        if w is None:
            continue
        stats["projected_hits"] += len(hits)
        hits.sort(key=lambda h: h["u_mid"])

        # Cluster hits along wall by u_mid proximity
        clusters: List[List[dict]] = []
        for h in hits:
            placed = False
            for cl in clusters:
                cl_u = float(np.median([x["u_mid"] for x in cl]))
                if abs(h["u_mid"] - cl_u) <= merge_u_tol:
                    cl.append(h)
                    placed = True
                    break
            if not placed:
                clusters.append([h])

        for cl in clusters:
            stats["clusters"] += 1
            uniq_stations = {x["station_id"] for x in cl}
            max_conf = max(x["conf"] for x in cl)
            mean_conf = float(np.mean([x["conf"] for x in cl]))
            n_st = len(uniq_stations)

            # Accept if strong single-view OR corroborated across >= 2 stations
            if not (max_conf >= single_view_conf or (n_st >= 2 and mean_conf >= multi_view_conf)):
                continue

            # Weighted vote for Door vs Window
            door_score = sum(x["conf"] for x in cl if x["type"] == "Door")
            win_score = sum(x["conf"] for x in cl if x["type"] == "Window")
            op_type = "Door" if door_score >= win_score else "Window"
            typed = [x for x in cl if x["type"] == op_type]

            weights = np.array([x["conf"] * x["cos_inc"] / max(0.8, x["dist_m"]) for x in typed], dtype=float)
            weights /= max(1e-9, float(np.sum(weights)))
            u_mid = float(np.sum([x["u_mid"] * wt for x, wt in zip(typed, weights)]))
            width_m = float(np.median([x["width"] for x in typed]))
            height_m = float(np.median([x["height"] for x in typed]))
            sill_z = float(np.median([x["sill_z"] for x in typed]))

            # Check overlap with existing LiDAR opening on this wall
            overlap_op = None
            for existing in w.openings:
                if abs(float(existing["offset"]) - u_mid) < max(0.55, 0.5 * (existing["width"] + width_m) * 0.75):
                    overlap_op = existing
                    break

            if overlap_op is not None:
                overlap_op["vision_verified"] = True
                overlap_op["vision_views"] = n_st
                overlap_op["vision_conf"] = round(max_conf, 3)
                # If high-confidence multi-view vision disagrees on Door vs Window, trust vision
                if n_st >= 2 and max_conf >= 0.45 and overlap_op["type"] != op_type:
                    overlap_op["type"] = op_type
                stats["verified_lidar"] += 1
                continue

            # Add new vision-detected opening (captures closed doors & blinded/draped windows!)
            op_idx = len(w.openings) + 1
            w.add_opening(
                opening_id=f"OP_{w.wall_id}_V{op_idx}",
                name=f"Vision {op_type} {w.wall_id}_{op_idx}",
                offset_from_start=round(u_mid, 3),
                width=round(width_m, 3),
                height=round(height_m, 3),
                sill_z=round(sill_z, 3),
                opening_type=op_type,
            )
            w.openings[-1]["source"] = "pano_vision"
            w.openings[-1]["vision_verified"] = True
            w.openings[-1]["vision_views"] = n_st
            w.openings[-1]["vision_conf"] = round(max_conf, 3)
            if op_type == "Window":
                bays = int(round(float(np.median([x.get("mullion_bays", 1) for x in typed]))))
                if bays > 1 and width_m / float(bays) >= 0.28:
                    w.openings[-1]["mullion_bays"] = bays
                    w.openings[-1]["mullion_spacing_m"] = round(width_m / float(bays), 3)
            if op_type == "Door":
                stats["added_doors"] += 1
            else:
                stats["added_windows"] += 1

    return stats


def extract_casework_from_pano_detections(
    views_with_dets: List[Tuple[CalibratedPanoView, List[dict]]],
    floor_z: float,
    ceiling_z: float,
    dominant_angle: float = 0.0,
    level_id: str = "Level_00",
    level_name: str = "00_Ground_Floor",
    casework_id_offset: int = 0,
    cluster_radius: float = 0.90,
    min_single_conf: float = 0.36,
    min_multi_conf: float = 0.20,
) -> List[dict]:
    """
    Back-projects depth-enriched `Casework` vision detections (from NavVis `.nvr` 24-bit depth maps)
    directly into 3D world space, clusters multi-view observations across scan stations, and emits
    Building-Aligned 3D Casework (`OST_Casework` / `IfcFurniture`) entries for the BIM manifest.
    """
    story_h = ceiling_z - floor_z
    if story_h < 1.8 or not views_with_dets:
        return []

    raw_obs = []
    for view, dets in views_with_dets:
        if view.pos[2] < floor_z + 0.30 or view.pos[2] > ceiling_z + 0.15:
            continue
        for det in dets:
            if det.get("semantic") != "Casework":
                continue
            pt3 = det.get("pt3d")
            bb3 = det.get("bbox3d")
            opt_d = det.get("optical_depth_m")
            if not pt3 or not bb3 or not isinstance(opt_d, (int, float)):
                continue
            if opt_d < 0.45 or opt_d > 6.50:
                continue
            cz = float(pt3[2])
            if cz < floor_z - 0.10 or cz > ceiling_z + 0.10:
                continue
            raw_obs.append({
                "pt3": np.array(pt3, dtype=float),
                "bb3": np.array(bb3, dtype=float),
                "conf": float(det["conf"]),
                "station_id": view.station_id,
                "label": str(det.get("raw_label", "Casework")),
            })

    if not raw_obs:
        return []

    # Greedy 3D XY proximity clustering across stations
    raw_obs.sort(key=lambda o: o["conf"], reverse=True)
    clusters: List[List[dict]] = []
    for obs in raw_obs:
        placed = False
        for cl in clusters:
            cl_xy = np.median([x["pt3"][:2] for x in cl], axis=0)
            if float(np.linalg.norm(obs["pt3"][:2] - cl_xy)) <= cluster_radius:
                cl.append(obs)
                placed = True
                break
        if not placed:
            clusters.append([obs])

    c_a, s_a = math.cos(-dominant_angle), math.sin(-dominant_angle)
    R_to_bac = np.array([[c_a, -s_a], [s_a, c_a]], dtype=float)
    R_to_world = R_to_bac.T

    casework_out = []
    for cl in clusters:
        uniq_st = {x["station_id"] for x in cl}
        max_conf = max(x["conf"] for x in cl)
        mean_conf = float(np.mean([x["conf"] for x in cl]))
        if not (max_conf >= min_single_conf or (len(uniq_st) >= 2 and mean_conf >= min_multi_conf)):
            continue

        # Aggregate 3D extents in Building-Aligned Coordinates (BAC)
        corners_xy = []
        z0s, z1s = [], []
        for x in cl:
            b = x["bb3"]
            corners_xy.extend([[b[0], b[1]], [b[3], b[1]], [b[3], b[4]], [b[0], b[4]]])
            z0s.append(float(b[2]))
            z1s.append(float(b[5]))
        c_bac = (np.asarray(corners_xy, dtype=float) @ R_to_bac.T)
        x0, x1 = float(np.percentile(c_bac[:, 0], 15)), float(np.percentile(c_bac[:, 0], 85))
        y0, y1 = float(np.percentile(c_bac[:, 1], 15)), float(np.percentile(c_bac[:, 1], 85))
        dx = float(np.clip(x1 - x0, 0.45, 3.80))
        dy = float(np.clip(y1 - y0, 0.35, 3.80))
        # Ensure at least one horizontal dimension represents realistic cabinet depth (~0.45-0.65m)
        if min(dx, dy) < 0.38:
            if dx <= dy:
                mid = 0.5 * (x0 + x1)
                x0, x1, dx = mid - 0.28, mid + 0.28, 0.56
            else:
                mid = 0.5 * (y0 + y1)
                y0, y1, dy = mid - 0.28, mid + 0.28, 0.56

        z0 = float(max(floor_z, min(np.median(z0s), ceiling_z - 0.40)))
        z1 = float(min(ceiling_z - 0.05, max(np.median(z1s), z0 + 0.45)))
        if z0 - floor_z <= 0.28:
            z0 = floor_z
        height_m = float(np.clip(z1 - z0, 0.45, story_h - 0.05))

        rect_bac = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
        rect_world = rect_bac @ R_to_world.T
        center_w = np.mean(rect_world, axis=0)
        poly = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in rect_world]

        idx = casework_id_offset + len(casework_out) + 1
        casework_out.append({
            "id": f"CW_{level_id}_{len(casework_out)+1:02d}",
            "name": f"Vision Casework {idx:02d}",
            "category": "Casework",
            "revit_category": "OST_Casework",
            "level_id": level_id,
            "level_name": level_name,
            "pos": [round(float(center_w[0]), 3), round(float(center_w[1]), 3), round(z0, 3)],
            "size": [round(dx, 3), round(dy, 3), round(height_m, 3)],
            "base_z": round(z0, 3),
            "height": round(height_m, 3),
            "polygon": poly,
            "source": "pano_depth_vision",
            "vision_views": len(uniq_st),
            "vision_conf": round(max_conf, 3),
        })

    return casework_out


def extract_plumbing_from_pano_detections(
    views_with_dets: List[Tuple[CalibratedPanoView, List[dict]]],
    floor_z: float,
    ceiling_z: float,
    dominant_angle: float = 0.0,
    level_id: str = "Level_00",
    level_name: str = "00_Ground_Floor",
    fixture_id_offset: int = 0,
) -> List[dict]:
    """
    Back-projects depth-enriched `PlumbingFixture` vision detections (toilets, sinks, bathtubs)
    from NavVis `.nvr` 24-bit depth maps into 3D `OST_PlumbingFixtures` / `IfcSanitaryTerminal` entries.
    """
    if not views_with_dets:
        return []
    raw_obs = []
    for view, dets in views_with_dets:
        if view.pos[2] < floor_z + 0.30 or view.pos[2] > ceiling_z + 0.15:
            continue
        for det in dets:
            if det.get("semantic") != "PlumbingFixture":
                continue
            pt3, bb3, opt_d = det.get("pt3d"), det.get("bbox3d"), det.get("optical_depth_m")
            if not pt3 or not bb3 or not isinstance(opt_d, (int, float)) or not (0.40 <= opt_d <= 5.50):
                continue
            raw_obs.append({
                "pt3": np.array(pt3, dtype=float),
                "bb3": np.array(bb3, dtype=float),
                "conf": float(det["conf"]),
                "station_id": view.station_id,
                "label": str(det.get("raw_label", "PlumbingFixture")),
            })
    if not raw_obs:
        return []
    raw_obs.sort(key=lambda o: o["conf"], reverse=True)
    clusters: List[List[dict]] = []
    for obs in raw_obs:
        placed = False
        for cl in clusters:
            if float(np.linalg.norm(obs["pt3"][:2] - np.median([x["pt3"][:2] for x in cl], axis=0))) <= 0.70:
                cl.append(obs)
                placed = True
                break
        if not placed:
            clusters.append([obs])

    c_a, s_a = math.cos(-dominant_angle), math.sin(-dominant_angle)
    R_to_bac = np.array([[c_a, -s_a], [s_a, c_a]], dtype=float)
    R_to_world = R_to_bac.T

    out = []
    for cl in clusters:
        uniq_st = {x["station_id"] for x in cl}
        max_conf = max(x["conf"] for x in cl)
        if not (max_conf >= 0.34 or (len(uniq_st) >= 2 and float(np.mean([x["conf"] for x in cl])) >= 0.20)):
            continue
        c_xy = np.median([x["pt3"][:2] for x in cl], axis=0)
        dx = float(np.clip(np.median([x["bb3"][3] - x["bb3"][0] for x in cl]), 0.35, 1.80))
        dy = float(np.clip(np.median([x["bb3"][4] - x["bb3"][1] for x in cl]), 0.35, 1.20))
        h_m = float(np.clip(np.median([x["bb3"][5] - x["bb3"][2] for x in cl]), 0.40, 1.15))
        z0 = float(max(floor_z, min(np.median([x["bb3"][2] for x in cl]), floor_z + 0.85)))
        if z0 - floor_z <= 0.25:
            z0 = floor_z
        c_bac = c_xy @ R_to_bac.T
        rect_bac = np.array([
            [c_bac[0] - 0.5 * dx, c_bac[1] - 0.5 * dy],
            [c_bac[0] + 0.5 * dx, c_bac[1] - 0.5 * dy],
            [c_bac[0] + 0.5 * dx, c_bac[1] + 0.5 * dy],
            [c_bac[0] - 0.5 * dx, c_bac[1] + 0.5 * dy],
        ], dtype=float)
        poly = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in (rect_bac @ R_to_world.T)]
        idx = fixture_id_offset + len(out) + 1
        out.append({
            "id": f"PLM_{level_id}_{len(out)+1:02d}",
            "name": f"Vision {cl[0]['label'].title()} {idx:02d}",
            "category": "SanitaryTerminal",
            "revit_category": "OST_PlumbingFixtures",
            "level_id": level_id,
            "level_name": level_name,
            "pos": [round(float(c_xy[0]), 3), round(float(c_xy[1]), 3), round(z0, 3)],
            "size": [round(dx, 3), round(dy, 3), round(h_m, 3)],
            "base_z": round(z0, 3),
            "height": round(h_m, 3),
            "polygon": poly,
            "source": "pano_depth_vision",
            "vision_views": len(uniq_st),
            "vision_conf": round(max_conf, 3),
        })
    return out


def save_pano_detections_cache(
    cache_path: str,
    views_with_dets: List[Tuple[CalibratedPanoView, List[dict]]],
    pano_index: dict,
) -> None:
    """Persists calibrated camera views, 2D detections, and station pose index to a compact JSON cache."""
    import json
    payload = {
        "pano_index": pano_index,
        "views": [
            {
                "view_id": v.view_id,
                "station_id": v.station_id,
                "pos": [float(x) for x in v.pos],
                "R_cam_to_world": [[float(c) for c in row] for row in v.R_cam_to_world],
                "width": int(v.width),
                "height": int(v.height),
                "fx": float(v.fx),
                "fy": float(v.fy),
                "cx": float(v.cx),
                "cy": float(v.cy),
                "forward_sign": float(v.forward_sign),
                "up_sign": float(v.up_sign),
                "detections": dets,
            }
            for v, dets in views_with_dets
        ],
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def load_pano_detections_cache(cache_path: str) -> Tuple[List[Tuple[CalibratedPanoView, List[dict]]], dict]:
    """Loads calibrated camera views, 2D detections, and station pose index from a JSON cache."""
    import json
    with open(cache_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    out = []
    for item in payload.get("views", []):
        v = CalibratedPanoView(
            view_id=item["view_id"],
            station_id=item["station_id"],
            pos=np.array(item["pos"], dtype=float),
            R_cam_to_world=np.array(item["R_cam_to_world"], dtype=float),
            width=int(item["width"]),
            height=int(item["height"]),
            fx=float(item["fx"]),
            fy=float(item["fy"]),
            cx=float(item["cx"]),
            cy=float(item["cy"]),
            forward_sign=float(item.get("forward_sign", -1.0)),
            up_sign=float(item.get("up_sign", 1.0)),
        )
        out.append((v, item.get("detections", [])))
    return out, payload.get("pano_index", {})


def run_pano_vision_detection(
    pano_source_path: str,
    navvis_index: Optional[dict] = None,
    model_name: str = "auto",
    conf_thresh: float = 0.16,
    resize_to: int = 1024,
    batch_size: int = 32,
    max_views: Optional[int] = None,
    station_stride: int = 1,
    e57_forward_sign: float = -1.0,
    e57_up_sign: float = 1.0,
    include_depth: bool = True,
    cache_json_path: Optional[str] = None,
) -> Tuple[List[Tuple[CalibratedPanoView, List[dict]]], dict]:
    """
    High-level entry point: loads calibrated horizontal views from either an E57 file
    (with embedded `images2D`) or a NavVis `.bundle` archive/folder (including native `.nvr`
    24-bit metric depth maps when `include_depth=True`), runs batched GPU detection, enriches
    detections with exact 3D optical depth, and returns `(views_with_dets, pano_index)`.
    """
    if cache_json_path and os.path.isfile(cache_json_path):
        return load_pano_detections_cache(cache_json_path)

    ext = os.path.splitext(pano_source_path)[1].lower()
    is_e57 = ext == ".e57"
    if is_e57:
        reader = E57PanoReader(pano_source_path, forward_sign=e57_forward_sign, up_sign=e57_up_sign)
        pano_index = reader.to_navvis_style_index()
        view_iter = ((v, im, None) for v, im in reader.iter_horizontal_views(max_views=max_views, resize_to=resize_to))
    else:
        reader = NavVisBundlePanoReader(pano_source_path, navvis_index=navvis_index)
        pano_index = reader.navvis_index or {}
        view_iter = reader.iter_horizontal_views(
            max_views=max_views, resize_to=resize_to, station_stride=station_stride, include_depth=include_depth
        )
        if not include_depth:
            view_iter = ((v, im, None) for v, im in view_iter)

    detector = PanoOpeningDetector(model_name=model_name, conf_thresh=conf_thresh)
    views_with_dets: List[Tuple[CalibratedPanoView, List[dict]]] = []
    batch_views: List[CalibratedPanoView] = []
    batch_imgs: List[np.ndarray] = []
    batch_depths: List[Optional[np.ndarray]] = []

    def _flush_batch():
        if not batch_imgs:
            return
        dets_list = detector.detect_batch(batch_imgs)
        for v, img_b, d, dm in zip(batch_views, batch_imgs, dets_list, batch_depths):
            for det in d:
                if det.get("semantic") == "Window":
                    det["mullion_bays"] = estimate_window_mullion_bays(
                        img_b, det["x1"], det["y1"], det["x2"], det["y2"]
                    )
            if dm is not None:
                enrich_detections_with_depth(v, d, dm)
            views_with_dets.append((v, d))
        batch_views.clear()
        batch_imgs.clear()
        batch_depths.clear()

    for view, img_bgr, depth_m in view_iter:
        batch_views.append(view)
        batch_imgs.append(img_bgr)
        batch_depths.append(depth_m)
        if len(batch_imgs) >= batch_size:
            _flush_batch()
            if len(views_with_dets) % (batch_size * 3) == 0:
                print(
                    f"      [Vision] Processed {len(views_with_dets)} views "
                    f"({sum(len(d) for _, d in views_with_dets)} boxes)...",
                    flush=True,
                )

    _flush_batch()

    if cache_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_json_path)), exist_ok=True)
        save_pano_detections_cache(cache_json_path, views_with_dets, pano_index)

    return views_with_dets, pano_index
