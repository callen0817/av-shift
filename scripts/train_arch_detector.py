# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Self-Supervised Revit-GT -> NavVis `.nvr` Architectural Detector Trainer

Automatically generates depth-verified (Z-buffered) 2D bounding-box training datasets
from paired NavVis `.bundle` archives and extracted human Revit `*_rvt_gt.json` models,
then fine-tunes a lightweight architectural YOLO detector (`Door`, `Window`, `Casework`)
on GPU (CUDA) for direct drop-in use by `core/pano_vision_fusion.py`.

Zero manual image annotation required:
1. Transforms human Revit GT Doors, Windows (oriented along exact host wall direction),
   and Casework 3D boxes into the NavVis site coordinate frame.
2. Projects each 3D box onto every calibrated `.nvr` horizontal cubemap face.
3. Uses the `.nvr` embedded 24-bit metric depth map (exact to 3mm) as a Z-buffer to
   reject occluded objects behind foreground walls while preserving visible closed doors,
   open doorways, glass windows, and built-in casework.
4. Trains YOLOv8s on the resulting multi-project dataset and saves production weights
   to `data/weights/reisource_arch_yolo.pt`.
"""

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.pano_vision_fusion import NavVisBundlePanoReader


CLASS_NAMES = {0: "Door", 1: "Window", 2: "Casework", 3: "PlumbingFixture", 4: "Column"}


def _build_rvt_to_cloud_fn(gt: dict):
    """Returns a function mapping Revit world XYZ (meters) -> PointCloud/NavVis site XYZ (meters)."""
    pcs = gt.get("point_clouds") or []
    for pc in pcs:
        if pc.get("origin_m") and pc.get("basis_x") and pc.get("basis_y"):
            ox, oy, oz = [float(v) for v in pc["origin_m"]]
            bx = np.array(pc["basis_x"][:2], dtype=float)
            by = np.array(pc["basis_y"][:2], dtype=float)
            nx, ny = float(np.linalg.norm(bx)), float(np.linalg.norm(by))
            if nx > 1e-9:
                bx = bx / nx
            if ny > 1e-9:
                by = by / ny

            def _inv(pt):
                dx = float(pt[0]) - ox
                dy = float(pt[1]) - oy
                pz = float(pt[2]) - oz if len(pt) >= 3 else 0.0
                return np.array([dx * bx[0] + dy * bx[1], dx * by[0] + dy * by[1], pz], dtype=float)

            return _inv

    return lambda pt: np.array([float(pt[0]), float(pt[1]), float(pt[2]) if len(pt) >= 3 else 0.0], dtype=float)


def _auto_align_rvt_to_bundle(gt: dict, reader: NavVisBundlePanoReader):
    """
    Returns a callable `rvt_to_cloud(pt)` mapping Revit XYZ -> NavVis bundle XYZ.
    Uses the linked PointCloudInstance transform when it overlaps the bundle cameras;
    otherwise automatically solves (yaw, tx, ty, tz) by matching 24-bit `.nvr` depth
    horizon wall points against Revit GT wall segments via KD-tree chamfer alignment.
    Returns None if no reliable alignment (<0.55m median wall error) exists.
    """
    from scipy.spatial import cKDTree
    from scipy.optimize import minimize

    default_fn = _build_rvt_to_cloud_fn(gt)
    poses = (getattr(reader, "navvis_index", None) or {}).get("panos", [])
    walls = gt.get("walls", [])
    if not poses or not walls:
        return default_fn

    cam_xyz = np.asarray([p["pos"] for p in poses if "pos" in p], dtype=float)
    if len(cam_xyz) == 0:
        return default_fn
    w_def = []
    w_raw = []
    w_zmin = []
    for w in walls:
        s, e = w.get("start"), w.get("end")
        if not s or not e:
            continue
        bz = float(w.get("base_z", 0.0))
        w_zmin.append(bz)
        p0_raw = np.array([float(s[0]), float(s[1])], dtype=float)
        p1_raw = np.array([float(e[0]), float(e[1])], dtype=float)
        p0_def = default_fn([s[0], s[1], bz])
        p1_def = default_fn([e[0], e[1], bz])
        w_def.extend([p0_def, p1_def])
        L = float(np.linalg.norm(p1_raw - p0_raw))
        n_steps = max(2, int(L / 0.75) + 1)
        for t in np.linspace(0.0, 1.0, n_steps):
            w_raw.append(p0_raw * (1.0 - t) + p1_raw * t)

    if len(w_def) < 4 or len(w_raw) < 10:
        return default_fn

    w_def_arr = np.asarray(w_def, dtype=float)
    in_xy = (
        (cam_xyz[:, 0] >= w_def_arr[:, 0].min() - 4.0)
        & (cam_xyz[:, 0] <= w_def_arr[:, 0].max() + 4.0)
        & (cam_xyz[:, 1] >= w_def_arr[:, 1].min() - 4.0)
        & (cam_xyz[:, 1] <= w_def_arr[:, 1].max() + 4.0)
    )
    in_z = (
        (cam_xyz[:, 2] >= w_def_arr[:, 2].min() - 3.0)
        & (cam_xyz[:, 2] <= w_def_arr[:, 2].max() + 5.0)
    )
    if float(np.mean(in_xy & in_z)) >= 0.30:
        return default_fn

    # Unproject horizon rays from ~20 evenly spaced `.nvr` depth maps to get 2D scan wall points
    stride = max(1, len(poses) // 20)
    scan_pts = []
    for view, _img, depth_m in reader.iter_horizontal_views(
        resize_to=128, station_stride=stride, include_depth=True
    ):
        if depth_m is None:
            continue
        dh, dw = depth_m.shape[:2]
        row = dh // 2
        for col in range(0, dw, 4):
            dm = float(depth_m[row, col])
            if 0.6 <= dm <= 14.0:
                u = (col + 0.5) * (view.width / float(dw))
                v = (row + 0.5) * (view.height / float(dh))
                ray = view.pixel_to_world_ray(u, v)
                pt = view.position + ray * dm
                scan_pts.append(pt[:2])

    if len(scan_pts) < 40:
        return None

    scan_xy = np.asarray(scan_pts, dtype=float)
    if len(scan_xy) > 2500:
        idx = np.linspace(0, len(scan_xy) - 1, 2500, dtype=int)
        scan_xy = scan_xy[idx]

    w_raw_arr = np.asarray(w_raw, dtype=float)
    if len(w_raw_arr) > 1200:
        idx = np.linspace(0, len(w_raw_arr) - 1, 1200, dtype=int)
        w_raw_arr = w_raw_arr[idx]

    w_ctr = np.median(w_raw_arr, axis=0)
    s_ctr = np.median(scan_xy, axis=0)
    w_centered = w_raw_arr - w_ctr
    tree = cKDTree(scan_xy)

    def _score(params):
        yaw, tx, ty = params
        c, s_ang = math.cos(yaw), math.sin(yaw)
        rot = np.column_stack([
            w_centered[:, 0] * c - w_centered[:, 1] * s_ang + tx,
            w_centered[:, 0] * s_ang + w_centered[:, 1] * c + ty,
        ])
        d_w2s, _ = tree.query(rot)
        return float(np.mean(np.minimum(d_w2s, 2.5)))

    # Coarse 72-angle yaw search
    candidates = []
    for deg in range(0, 360, 5):
        rad = math.radians(deg)
        sc = _score((rad, float(s_ctr[0]), float(s_ctr[1])))
        candidates.append((sc, rad))
    candidates.sort(key=lambda x: x[0])

    # Fine Nelder-Mead refinement on top 4 yaws
    best_res = None
    for _, rad in candidates[:4]:
        res = minimize(
            _score,
            x0=np.array([rad, float(s_ctr[0]), float(s_ctr[1])], dtype=float),
            method="Nelder-Mead",
            options={"maxiter": 180, "xatol": 0.02, "fatol": 0.005},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    if best_res is None:
        return None

    yaw_opt, tx_opt, ty_opt = float(best_res.x[0]), float(best_res.x[1]), float(best_res.x[2])
    c_opt, s_opt = math.cos(yaw_opt), math.sin(yaw_opt)
    rot_all = np.column_stack([
        w_centered[:, 0] * c_opt - w_centered[:, 1] * s_opt + tx_opt,
        w_centered[:, 0] * s_opt + w_centered[:, 1] * c_opt + ty_opt,
    ])
    w_tree = cKDTree(rot_all)
    d_s2w, _ = w_tree.query(scan_xy)
    med_err = float(np.median(d_s2w))
    if med_err > 0.55:
        print(f"  [AutoAlign] Rejected (median scan->wall err={med_err:.2f}m > 0.55m)")
        return None

    tz_opt = float(np.percentile(cam_xyz[:, 2], 5)) - 1.45 - float(np.percentile(w_zmin, 5))
    print(
        f"  [AutoAlign] Recovered transform: yaw={math.degrees(yaw_opt):.1f}deg, "
        f"t=({tx_opt:.2f}, {ty_opt:.2f}, {tz_opt:.2f})m | median_err={med_err:.2f}m"
    )

    def _aligned_fn(pt):
        dx = float(pt[0]) - float(w_ctr[0])
        dy = float(pt[1]) - float(w_ctr[1])
        pz = (float(pt[2]) if len(pt) >= 3 else 0.0) + tz_opt
        return np.array(
            [dx * c_opt - dy * s_opt + tx_opt, dx * s_opt + dy * c_opt + ty_opt, pz],
            dtype=float,
        )

    return _aligned_fn


def _extract_gt_3d_objects(gt_json_path: str, rvt_to_cloud=None) -> List[dict]:
    """Extracts oriented 3D boxes in NavVis/cloud coordinates for all GT Doors, Windows, Casework, Plumbing, and Columns."""
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    if rvt_to_cloud is None:
        rvt_to_cloud = _build_rvt_to_cloud_fn(gt)

    # Index GT walls in cloud coordinates for exact opening orientation & wall normal
    wall_map = {}
    wall_list = []
    wall_pts_xy = []
    for w in gt.get("walls", []):
        s, e = w.get("start"), w.get("end")
        if not s or not e:
            continue
        p0 = rvt_to_cloud([s[0], s[1], w.get("base_z", 0.0)])
        p1 = rvt_to_cloud([e[0], e[1], w.get("base_z", 0.0)])
        v = p1[:2] - p0[:2]
        L = float(np.linalg.norm(v))
        if L < 0.20:
            continue
        d = v / L
        n = np.array([-d[1], d[0]], dtype=float)
        winfo = {"id": str(w.get("id", "")), "p0": p0[:2], "p1": p1[:2], "dir": d, "norm": n, "L": L}
        wall_map[winfo["id"]] = winfo
        wall_list.append(winfo)
        wall_pts_xy.extend([p0[:2], p1[:2]])

    if wall_pts_xy:
        w_arr = np.asarray(wall_pts_xy, dtype=float)
        wx0, wy0 = float(w_arr[:, 0].min()), float(w_arr[:, 1].min())
        wx1, wy1 = float(w_arr[:, 0].max()), float(w_arr[:, 1].max())
    else:
        wx0 = wy0 = -1e6
        wx1 = wy1 = 1e6

    def _is_unlocated_zero(pt_raw):
        return (
            abs(float(pt_raw[0])) < 1e-6
            and abs(float(pt_raw[1])) < 1e-6
            and (len(pt_raw) < 3 or abs(float(pt_raw[2])) < 1e-6)
        )

    def _find_host_wall(pos_xy, host_id):
        if host_id and str(host_id) in wall_map:
            return wall_map[str(host_id)]
        best_w, best_d = None, 0.75
        for wi in wall_list:
            rel = pos_xy - wi["p0"]
            u = float(np.dot(rel, wi["dir"]))
            if -0.20 <= u <= wi["L"] + 0.20:
                perp = abs(float(np.dot(rel, wi["norm"])))
                if perp < best_d:
                    best_d, best_w = perp, wi
        return best_w

    objects = []

    # 1. Doors (class 0) & Windows (class 1)
    for cls_id, key, w_def, h_def in (
        (0, "doors", 0.86, 2.08),
        (1, "windows", 1.10, 1.45),
    ):
        for item in gt.get(key, []):
            pos_raw = item.get("pos")
            if not pos_raw or len(pos_raw) < 3 or _is_unlocated_zero(pos_raw):
                continue
            p_base = rvt_to_cloud(pos_raw)
            if p_base[0] < wx0 - 3.0 or p_base[0] > wx1 + 3.0 or p_base[1] < wy0 - 3.0 or p_base[1] > wy1 + 3.0:
                continue
            w_m = item.get("width")
            h_m = item.get("height")
            w_m = float(w_m) if isinstance(w_m, (int, float)) and 0.35 <= float(w_m) <= 4.0 else w_def
            h_m = float(h_m) if isinstance(h_m, (int, float)) and 0.35 <= float(h_m) <= 3.5 else h_def

            hw = _find_host_wall(p_base[:2], item.get("host_id"))
            if hw is None:
                continue
            d2 = hw["dir"]
            n2 = hw["norm"]
            # Revit door/window LocationPoint Z can be at floor/sill elevation
            z0 = float(p_base[2])
            z1 = z0 + h_m
            zc = 0.5 * (z0 + z1)
            center = np.array([p_base[0], p_base[1], zc], dtype=float)
            half_w = 0.5 * w_m
            corners = np.array([
                [p_base[0] - half_w * d2[0], p_base[1] - half_w * d2[1], z0],
                [p_base[0] + half_w * d2[0], p_base[1] + half_w * d2[1], z0],
                [p_base[0] + half_w * d2[0], p_base[1] + half_w * d2[1], z1],
                [p_base[0] - half_w * d2[0], p_base[1] - half_w * d2[1], z1],
            ], dtype=float)
            objects.append({
                "cls": cls_id,
                "name": CLASS_NAMES[cls_id],
                "center": center,
                "corners": corners,
                "normal_2d": n2,
                "width": w_m,
                "height": h_m,
            })

    # Collect GT level Z elevations (in cloud coords) to distinguish LocationPoint (at floor_z) vs BBoxCenter casework
    level_zs = []
    for lv in gt.get("levels", []):
        if lv.get("elevation") is not None:
            level_zs.append(float(rvt_to_cloud([0.0, 0.0, float(lv["elevation"])])[2]))

    # 2. Casework (class 2)
    for item in gt.get("casework", []):
        pos_raw = item.get("pos")
        sz = item.get("size")
        if not pos_raw or len(pos_raw) < 3 or _is_unlocated_zero(pos_raw):
            continue
        if not sz or len(sz) < 3:
            continue
        dx, dy, dz = float(sz[0]), float(sz[1]), float(sz[2])
        if max(dx, dy) < 0.35 or max(dx, dy) > 5.0 or dz < 0.35 or dz > 3.2:
            continue
        p_c = rvt_to_cloud(pos_raw)
        if p_c[0] < wx0 - 3.0 or p_c[0] > wx1 + 3.0 or p_c[1] < wy0 - 3.0 or p_c[1] > wy1 + 3.0:
            continue
        hx, hy = 0.5 * dx, 0.5 * dy
        # Model-in-Place Revit casework has Location=None -> pos is 3D BBox center; LocationPoint casework sits on floor_z
        on_floor_datum = any(abs(float(p_c[2]) - lz) <= 0.18 for lz in level_zs) if level_zs else False
        if on_floor_datum:
            z0 = float(p_c[2])
            z1 = z0 + dz
        else:
            z0 = float(p_c[2]) - 0.5 * dz
            z1 = float(p_c[2]) + 0.5 * dz
        center = np.array([p_c[0], p_c[1], 0.5 * (z0 + z1)], dtype=float)
        corners = np.array([
            [p_c[0] - hx, p_c[1] - hy, z0],
            [p_c[0] + hx, p_c[1] - hy, z0],
            [p_c[0] + hx, p_c[1] + hy, z0],
            [p_c[0] - hx, p_c[1] + hy, z0],
            [p_c[0] - hx, p_c[1] - hy, z1],
            [p_c[0] + hx, p_c[1] - hy, z1],
            [p_c[0] + hx, p_c[1] + hy, z1],
            [p_c[0] - hx, p_c[1] + hy, z1],
        ], dtype=float)
        objects.append({
            "cls": 2,
            "name": "Casework",
            "center": center,
            "corners": corners,
            "normal_2d": None,
            "width": max(dx, dy),
            "height": dz,
        })

    # 3. Plumbing Fixtures (class 3) & Structural Columns (class 4)
    for cls_id, key, cname, def_sz in (
        (3, "plumbing", "PlumbingFixture", [0.55, 0.55, 0.80]),
        (4, "columns", "Column", [0.35, 0.35, 2.70]),
    ):
        for item in gt.get(key, []):
            pos_raw = item.get("pos") or item.get("center")
            if not pos_raw or len(pos_raw) < 2 or _is_unlocated_zero(pos_raw):
                continue
            p_c = rvt_to_cloud([pos_raw[0], pos_raw[1], pos_raw[2] if len(pos_raw) >= 3 else item.get("base_z", 0.0)])
            if p_c[0] < wx0 - 3.0 or p_c[0] > wx1 + 3.0 or p_c[1] < wy0 - 3.0 or p_c[1] > wy1 + 3.0:
                continue
            sz = item.get("size") or [item.get("width", def_sz[0]), item.get("depth", def_sz[1]), item.get("height", def_sz[2])]
            dx = float(sz[0]) if isinstance(sz[0], (int, float)) and 0.10 <= float(sz[0]) <= 2.5 else def_sz[0]
            dy = float(sz[1]) if isinstance(sz[1], (int, float)) and 0.10 <= float(sz[1]) <= 2.5 else def_sz[1]
            dz = float(sz[2]) if isinstance(sz[2], (int, float)) and 0.25 <= float(sz[2]) <= 4.5 else def_sz[2]
            hx, hy = 0.5 * dx, 0.5 * dy
            on_floor = any(abs(float(p_c[2]) - lz) <= 0.20 for lz in level_zs) if level_zs else True
            z0 = float(p_c[2]) if (on_floor or cls_id == 4) else (float(p_c[2]) - 0.5 * dz)
            z1 = z0 + dz
            center = np.array([p_c[0], p_c[1], 0.5 * (z0 + z1)], dtype=float)
            corners = np.array([
                [p_c[0] - hx, p_c[1] - hy, z0], [p_c[0] + hx, p_c[1] - hy, z0],
                [p_c[0] + hx, p_c[1] + hy, z0], [p_c[0] - hx, p_c[1] + hy, z0],
                [p_c[0] - hx, p_c[1] - hy, z1], [p_c[0] + hx, p_c[1] - hy, z1],
                [p_c[0] + hx, p_c[1] + hy, z1], [p_c[0] - hx, p_c[1] + hy, z1],
            ], dtype=float)
            objects.append({
                "cls": cls_id, "name": cname, "center": center,
                "corners": corners, "normal_2d": None, "width": max(dx, dy), "height": dz,
            })

    return objects


def _project_and_verify_box(view, depth_map: Optional[np.ndarray], obj: dict) -> Optional[Tuple[int, float, float, float, float]]:
    """
    Projects a 3D GT object onto `view` and checks visibility against the `.nvr` 24-bit depth map.
    Returns normalized YOLO `(cls_id, xc, yc, w, h)` if clearly visible, else None.
    """
    rel = obj["center"] - view.pos
    dist = float(np.linalg.norm(rel))
    if dist < 0.70 or dist > 6.50:
        return None
    # Same-story check (avoid labeling doors on floors above/below)
    if abs(float(rel[2])) > 1.75:
        return None

    # Check wall incidence angle for Doors & Windows (reject extreme grazing edge-on views)
    if obj["normal_2d"] is not None:
        r_xy = rel[:2]
        rn = float(np.linalg.norm(r_xy))
        if rn < 0.30:
            return None
        cos_inc = abs(float(np.dot(r_xy / rn, obj["normal_2d"])))
        if cos_inc < 0.38:
            return None

    # Center must project in front of camera and near/inside image
    c_proj = view.project_world_point(obj["center"])
    if c_proj is None:
        return None
    cu, cv_p, c_depth = c_proj
    W, H = float(view.width), float(view.height)
    if cu < -0.15 * W or cu > 1.15 * W or cv_p < -0.15 * H or cv_p > 1.15 * H:
        return None

    # Project all 3D corners
    us, vs = [], []
    for corner in obj["corners"]:
        cp = view.project_world_point(corner)
        if cp is not None and cp[2] > 0.25:
            us.append(cp[0])
            vs.append(cp[1])
    if len(us) < 2:
        return None

    raw_x1, raw_x2 = min(us), max(us)
    raw_y1, raw_y2 = min(vs), max(vs)
    raw_area = max(1.0, (raw_x2 - raw_x1) * (raw_y2 - raw_y1))

    x1 = max(0.0, min(W - 1.0, raw_x1))
    x2 = max(0.0, min(W - 1.0, raw_x2))
    y1 = max(0.0, min(H - 1.0, raw_y1))
    y2 = max(0.0, min(H - 1.0, raw_y2))
    bw, bh = x2 - x1, y2 - y1
    if bw < 0.045 * W or bh < 0.055 * H:
        return None
    if bw > 0.94 * W and bh > 0.94 * H:
        return None
    # At least 45% of the projected box must lie inside the frame (avoid tiny edge slivers)
    if (bw * bh) / raw_area < 0.45:
        return None

    # EXACT Z-BUFFER OCCLUSION CHECK using the `.nvr` 24-bit Euclidean depth map!
    if depth_map is not None:
        dh, dw = depth_map.shape[:2]
        sx, sy = float(dw) / W, float(dh) / H
        u_grid = np.linspace(x1 + 0.15 * bw, x2 - 0.15 * bw, 5)
        v_grid = np.linspace(y1 + 0.15 * bh, y2 - 0.15 * bh, 5)
        d_samples = []
        for vv in v_grid:
            iy = int(np.clip(round(vv * sy), 0, dh - 1))
            for uu in u_grid:
                ix = int(np.clip(round(uu * sx), 0, dw - 1))
                dm = float(depth_map[iy, ix])
                if dm > 0.15:
                    d_samples.append(dm)
        if len(d_samples) < 5:
            return None
        arr_d = np.asarray(d_samples, dtype=float)
        cls_id = obj["cls"]

        if cls_id == 0:  # Door (closed leaf sits at `dist`, open doorway passes rays >= `dist` with jambs at `dist`)
            on_surface = float(np.mean(np.abs(arr_d - dist) <= 0.55))
            unoccluded = float(np.mean(arr_d >= dist - 0.45))
            if on_surface < 0.28:
                # Check if it's an open doorway: rays pass through interior (unoccluded >= 0.65) AND jamb borders sit near `dist`
                if unoccluded < 0.65:
                    return None
                border_d = []
                for uu in (max(0.0, x1 - 8.0), min(W - 1.0, x2 + 8.0)):
                    ix = int(np.clip(round(uu * sx), 0, dw - 1))
                    for vv in v_grid:
                        iy = int(np.clip(round(vv * sy), 0, dh - 1))
                        dm = float(depth_map[iy, ix])
                        if dm > 0.15:
                            border_d.append(dm)
                if not border_d or float(np.mean(np.abs(np.asarray(border_d) - dist) <= 0.65)) < 0.30:
                    return None
        elif cls_id == 1:  # Window (glass returns `dist` OR passes through to exterior `> dist`, never far closer!)
            unoccluded = float(np.mean(arr_d >= dist - 0.50))
            if unoccluded < 0.55:
                return None
        else:  # Casework (solid cabinet surface sits at `dist ± 0.65m`, accounting for cabinet depth)
            on_surface = float(np.mean(np.abs(arr_d - dist) <= 0.70))
            if on_surface < 0.30:
                return None

    xc = 0.5 * (x1 + x2) / W
    yc = 0.5 * (y1 + y2) / H
    wn = bw / W
    hn = bh / H
    return (obj["cls"], xc, yc, wn, hn)


def generate_dataset(
    pairs: List[dict],
    out_dataset_dir: str,
    val_projects: Optional[List[str]] = None,
    img_size: int = 640,
    max_neg_ratio: float = 0.15,
    save_debug_vis: int = 8,
) -> str:
    """
    Generates a YOLO-format dataset (`images/{train,val}`, `labels/{train,val}`, `data.yaml`)
    from paired NavVis `.bundle` + Revit `*_rvt_gt.json` projects.
    """
    val_set = set(val_projects or [])
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dataset_dir, "labels", split), exist_ok=True)
    vis_dir = os.path.join(out_dataset_dir, "debug_vis")
    if save_debug_vis > 0:
        os.makedirs(vis_dir, exist_ok=True)

    stats = {
        "train": {"images": 0, **{cname: 0 for cname in CLASS_NAMES.values()}, "negatives": 0},
        "val": {"images": 0, **{cname: 0 for cname in CLASS_NAMES.values()}, "negatives": 0},
    }
    vis_saved = 0

    for pair in pairs:
        slug = pair["slug"]
        bundle_path = pair["bundle"]
        gt_path = pair["gt"]
        stride = int(pair.get("stride", 1))
        split = "val" if slug in val_set else "train"
        t0 = time.time()

        reader = NavVisBundlePanoReader(bundle_path)
        with open(gt_path, "r", encoding="utf-8") as gf:
            gt_raw = json.load(gf)
        rvt_to_cloud = _auto_align_rvt_to_bundle(gt_raw, reader)
        if rvt_to_cloud is None:
            print(f"  [{split:5s}] {slug}: skipped (unaligned / no valid overlap)")
            continue
        objs = _extract_gt_3d_objects(gt_path, rvt_to_cloud=rvt_to_cloud)
        p_imgs, p_boxes, p_negs = 0, 0, 0

        for idx, (view, img_bgr, depth_m) in enumerate(
            reader.iter_horizontal_views(resize_to=img_size, station_stride=stride, include_depth=True)
        ):
            labels = []
            for obj in objs:
                box = _project_and_verify_box(view, depth_m, obj)
                if box is not None:
                    labels.append(box)

            if not labels:
                # Keep a small fraction of clean negative background views to curb false positives
                if p_negs >= max(2, int(p_imgs * max_neg_ratio)):
                    continue
                p_negs += 1
                stats[split]["negatives"] += 1

            stem = f"{slug}_{idx:05d}"
            img_out = os.path.join(out_dataset_dir, "images", split, f"{stem}.jpg")
            lbl_out = os.path.join(out_dataset_dir, "labels", split, f"{stem}.txt")
            cv2.imwrite(img_out, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            with open(lbl_out, "w", encoding="utf-8") as lf:
                for cls_id, xc, yc, wn, hn in labels:
                    lf.write(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
                    stats[split][CLASS_NAMES[cls_id]] += 1
                    p_boxes += 1

            p_imgs += 1
            stats[split]["images"] += 1

            if labels and vis_saved < save_debug_vis and (idx % 7 == 0):
                vis = img_bgr.copy()
                colors = {0: (0, 230, 0), 1: (255, 170, 0), 2: (0, 120, 255), 3: (220, 0, 220), 4: (0, 220, 220)}
                for cls_id, xc, yc, wn, hn in labels:
                    x1 = int((xc - 0.5 * wn) * img_size)
                    y1 = int((yc - 0.5 * hn) * img_size)
                    x2 = int((xc + 0.5 * wn) * img_size)
                    y2 = int((yc + 0.5 * hn) * img_size)
                    col = colors[cls_id]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(vis, CLASS_NAMES[cls_id], (x1 + 3, max(16, y1 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                cv2.imwrite(os.path.join(vis_dir, f"vis_{stem}.jpg"), vis)
                vis_saved += 1

        print(
            f"  [{split:5s}] {slug:<18} -> {p_imgs:4d} images, {p_boxes:4d} depth-verified GT boxes "
            f"({len(objs)} 3D GT objs) in {time.time()-t0:.1f}s",
            flush=True,
        )

    yaml_path = os.path.join(out_dataset_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(f"path: {os.path.abspath(out_dataset_dir)}\n")
        yf.write("train: images/train\n")
        yf.write("val: images/val\n")
        yf.write("names:\n")
        for cid, cname in CLASS_NAMES.items():
            yf.write(f"  {cid}: {cname}\n")

    with open(os.path.join(out_dataset_dir, "dataset_stats.json"), "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)

    print("\nDataset Summary:", json.dumps(stats, indent=2), flush=True)
    return yaml_path


def train_yolo_arch_detector(
    data_yaml: str,
    out_weights_path: str,
    base_model: str = "yolov8s-worldv2.pt",
    epochs: int = 25,
    imgsz: int = 640,
    batch: int = 16,
    freeze: int = 10,
    lr0: float = 0.0005,
    project_dir: Optional[str] = None,
):
    """
    Fine-tunes a dedicated 3-class architectural detector (`Door`, `Window`, `Casework`) on GPU.
    Defaults to `yolov8s-worldv2.pt` (Objects365/GoldG door+window pretrained) with frozen backbone
    layers (`freeze=10`) and gentle learning rate (`lr0=5e-4`) so it adapts to NavVis architectural
    imagery without forgetting out-of-domain building styles when training on small project sets.
    """
    import shutil
    import torch
    from ultralytics import YOLO, YOLOWorld

    device = "0" if torch.cuda.is_available() else "cpu"
    print(
        f"\n[Train] Fine-tuning {base_model} on {data_yaml} "
        f"(device={device}, epochs={epochs}, imgsz={imgsz}, freeze={freeze}, lr0={lr0})...",
        flush=True,
    )
    if "world" in os.path.basename(base_model).lower():
        model = YOLOWorld(base_model)
        model.set_classes(["door", "window", "cabinet", "toilet", "column"])
    else:
        model = YOLO(base_model)
    run_proj = project_dir or os.path.join(os.path.dirname(os.path.abspath(data_yaml)), "runs")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=run_proj,
        name="reisource_arch_yolo",
        exist_ok=True,
        freeze=freeze,
        lr0=lr0,
        lrf=0.05,
        patience=10,
        hsv_h=0.02,
        hsv_s=0.45,
        hsv_v=0.40,
        degrees=3.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.6,
        workers=0,  # Windows-safe single-process loader
        verbose=True,
    )
    best_pt = os.path.join(run_proj, "reisource_arch_yolo", "weights", "best.pt")
    if os.path.isfile(best_pt):
        os.makedirs(os.path.dirname(os.path.abspath(out_weights_path)), exist_ok=True)
        shutil.copy2(best_pt, out_weights_path)
        print(f"[Train] Saved production weights -> {out_weights_path}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description="Generate depth-verified Revit-GT -> NVR dataset & fine-tune architectural YOLO.")
    ap.add_argument("--pairs-json", required=True, help="JSON list of {slug, bundle, gt, stride} pairs")
    ap.add_argument("--out-dir", required=True, help="Directory to write YOLO dataset & training runs")
    ap.add_argument("--val-projects", nargs="*", default=[], help="Slugs held out for validation")
    ap.add_argument("--out-weights", default=os.path.join(REPO_ROOT, "data", "weights", "reisource_arch_yolo.pt"))
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dataset-only", action="store_true")
    args = ap.parse_args()

    with open(args.pairs_json, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    yaml_path = generate_dataset(
        pairs=pairs,
        out_dataset_dir=args.out_dir,
        val_projects=args.val_projects,
        img_size=args.imgsz,
    )
    if not args.dataset_only:
        train_yolo_arch_detector(
            data_yaml=yaml_path,
            out_weights_path=args.out_weights,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
        )


if __name__ == "__main__":
    main()
