# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Normal-Driven Multi-Story 3D Scan-to-BIM Engine
Industry-grade point-cloud-to-BIM segmentation pipeline:
1. Pre-oriented E57 surface normals (or Open3D normals oriented toward NavVis camera poses)
2. Building-Aligned Coordinate (BAC) frame from vertical-wall normal histogram
3. Upward/downward normal-separated multi-story floor & ceiling datum detection
4. BAC-aligned rectilinear Slab & Ceiling footprint polygonization
5. 3D normal-clustered planar wall face extraction, opposing-face pairing, & support QA filtering
6. Structural Column extraction (DBSCAN vertical shaft clustering, rectangular/circular fit)
7. Structural Beam extraction (ceiling-soffit / plenum elongated 3D cluster fitting)
8. 2D (u, z) elevation void detection for Doors & Windows + automated QA recall metrics
"""

from collections import deque
import math
import numpy as np

from .learned_architectural_priors import get_beam_priors, get_column_priors, get_window_priors
from .pretrained_segmentation import PretrainedSegmenter
from .runs_engine import extract_mep_runs
from .walls_engine import (
    AnalyticalWall,
    STANDARD_DOOR_WIDTHS,
    extend_wall_endpoints_for_closure,
    mitre_wall_network,
    snap_to_catalog,
)


def voxel_downsample(xyz, voxel_size=0.05, normals=None):
    """Fast vectorized O(N) voxel grid centroid downsampling (preserving normals if given)."""
    if len(xyz) == 0 or voxel_size <= 0:
        return (xyz, normals) if normals is not None else xyz
    coords = np.floor(xyz / float(voxel_size)).astype(np.int64)
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    sorted_coords = coords[order]
    sorted_pts = xyz[order]
    diff = np.any(np.diff(sorted_coords, axis=0) != 0, axis=1)
    split_idx = np.flatnonzero(diff) + 1
    starts = np.concatenate([[0], split_idx])
    counts = np.diff(np.concatenate([starts, [len(sorted_pts)]]))

    # Vectorized reduceat is 10x faster than Python list comprehension over np.split
    sum_pts = np.add.reduceat(sorted_pts, starts, axis=0)
    down_xyz = sum_pts / counts[:, None]

    if normals is None:
        return down_xyz

    sorted_n = normals[order]
    sum_n = np.add.reduceat(sorted_n, starts, axis=0)
    norms = np.linalg.norm(sum_n, axis=1, keepdims=True)
    down_n = np.divide(sum_n, np.maximum(norms, 1e-9))
    return down_xyz, down_n


def ensure_oriented_normals(xyz, normals=None, navvis_index=None, scanner_positions=None):
    """
    Returns unit-length oriented 3D surface normals (N, 3).
    - If pre-oriented normals are provided (e.g. from E57 nor:normalX/Y/Z), normalizes them.
    - Otherwise estimates normals via Open3D and orients them toward the nearest NavVis
      camera pose or terrestrial E57 scanner station (falling back to interior centroid).
    """
    if normals is not None and len(normals) == len(xyz):
        n = np.asarray(normals, dtype=float)
        lens = np.linalg.norm(n, axis=1, keepdims=True)
        valid = (lens[:, 0] > 1e-6) & np.isfinite(n).all(axis=1)
        if np.mean(valid) > 0.85:
            out = np.zeros_like(n)
            out[valid] = n[valid] / lens[valid]
            return out

    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.13, max_nn=18))
    n = np.asarray(pcd.normals, dtype=float)

    # Orient normals consistently toward scanner camera/station positions (or room centroid)
    cam_pts = []
    if navvis_index and navvis_index.get("panos"):
        for p in navvis_index["panos"]:
            gp = p.get("global_pose")
            if gp and len(gp) >= 3:
                cam_pts.append(gp[:3])
    if scanner_positions:
        for sp in scanner_positions:
            if sp is not None and len(sp) >= 3:
                cam_pts.append([float(sp[0]), float(sp[1]), float(sp[2])])

    if cam_pts:
        from scipy.spatial import cKDTree
        cam_arr = np.asarray(cam_pts, dtype=float)
        tree = cKDTree(cam_arr)
        _, nearest_idx = tree.query(xyz, k=1)
        view_vecs = cam_arr[nearest_idx] - xyz
        flip = np.sum(n * view_vecs, axis=1) < 0.0
        n[flip] *= -1.0
    else:
        center = np.mean(xyz, axis=0)
        view_vecs = center[None, :] - xyz
        flip = np.sum(n * view_vecs, axis=1) < 0.0
        n[flip] *= -1.0

    return n


def estimate_dominant_axis_from_normals(normals):
    """
    Estimates the building's dominant orthogonal axis angle in [0, pi/2) directly from
    the histogram of vertical-surface horizontal normals (|nz| < 0.20).
    """
    vert = np.abs(normals[:, 2]) < 0.20
    if np.count_nonzero(vert) < 50:
        return 0.0
    vn = normals[vert]
    angles = np.mod(np.arctan2(vn[:, 1], vn[:, 0]), np.pi * 0.5)
    hist, edges = np.histogram(angles, bins=180, range=(0.0, np.pi * 0.5))
    # Circular smoothing with [0.25, 0.5, 0.25]
    padded = np.concatenate([[hist[-1]], hist, [hist[0]]]).astype(float)
    smooth = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    best_bin = int(np.argmax(smooth))
    peak_angle = float(0.5 * (edges[best_bin] + edges[best_bin + 1]))
    # Refine peak with mean of angles within +/- 2.5 deg (folded mod pi/2)
    diff = np.abs((angles - peak_angle + np.pi * 0.25) % (np.pi * 0.5) - np.pi * 0.25)
    near = angles[diff <= np.radians(2.5)]
    if len(near) > 10:
        # Circular mean in 4x angle space (period pi/2)
        best_angle = float((np.arctan2(np.mean(np.sin(4.0 * near)), np.mean(np.cos(4.0 * near))) / 4.0) % (np.pi * 0.5))
    else:
        best_angle = peak_angle
    if best_angle < np.radians(2.0) or abs(best_angle - np.pi * 0.5) < np.radians(2.0):
        return 0.0
    return best_angle


def _rot2d(xy, angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.column_stack([xy[:, 0] * c - xy[:, 1] * s, xy[:, 0] * s + xy[:, 1] * c])


def detect_elevation_datums(z_vals, bin_size=0.02, min_separation=0.6, floor_z_pts=None, ceil_z_pts=None):
    """
    Single-story Z-histogram elevation datum detector.
    When upward-normal `floor_z_pts` and downward-normal `ceil_z_pts` are supplied,
    separates true finished floors from desk/counter tops and true ceilings from floors.
    Always enforces a realistic minimum clear story height (>= 1.85m) when selecting ceilings.
    """
    z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
    if z_max - z_min < 0.2:
        return z_min, z_max, z_max

    # Normal-separated path (robust against desks, counters, and sidewalk steps)
    if floor_z_pts is not None and ceil_z_pts is not None and len(floor_z_pts) >= 50 and len(ceil_z_pts) >= 50:
        span = z_max - z_min
        f_hi = min(z_min + max(2.0, 0.45 * span), z_max - 1.5)
        f_z = _find_strongest_z_peak(floor_z_pts, z_min - 0.05, max(z_min + 0.5, f_hi), bin_size=0.03)
        if f_z is None:
            f_z = _find_strongest_z_peak(floor_z_pts, z_min - 0.05, z_max, bin_size=0.03)
        if f_z is not None:
            c_lo = f_z + 1.90
            c_hi = min(z_max + 0.05, f_z + 5.00)
            c_z = _find_strongest_z_peak(ceil_z_pts, c_lo, c_hi, bin_size=0.03) if c_hi > c_lo + 0.1 else None
            if c_z is not None:
                d_z = _find_strongest_z_peak(ceil_z_pts, c_z + 0.35, min(z_max + 0.05, f_z + 5.50), bin_size=0.04)
                return round(f_z, 3), round(c_z, 3), round(d_z if d_z is not None else c_z, 3)

    bins = max(20, int(np.ceil((z_max - z_min) / bin_size)))
    hist, edges = np.histogram(z_vals, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth = np.convolve(hist.astype(float), [0.25, 0.5, 0.25], mode="same") if len(hist) >= 3 else hist.astype(float)
    nonzero = smooth[smooth > 0]
    baseline = float(np.median(nonzero)) if len(nonzero) > 0 else 0.0
    min_peak_height = max(baseline * 2.5, float(smooth.max()) * 0.15)
    peaks = []
    for idx in np.argsort(smooth)[::-1]:
        if smooth[idx] < min_peak_height:
            break
        z_c = float(centers[idx])
        if all(abs(z_c - p) >= min_separation for p in peaks):
            peaks.append(z_c)
        if len(peaks) >= 6:
            break
    peaks.sort()
    floor_z = peaks[0] if peaks else z_min
    # Never pick a desk/counter (< 1.85m above floor) as the ceiling datum
    ceil_candidates = [p for p in peaks if p >= floor_z + 1.85]
    if ceil_candidates:
        ceiling_z = ceil_candidates[0]
        deck_z = ceil_candidates[-1]
    else:
        ceiling_z = peaks[1] if len(peaks) > 1 and (peaks[1] - floor_z) >= 1.5 else max(floor_z + 2.4, z_max - 0.3)
        deck_z = peaks[-1] if len(peaks) > 2 else ceiling_z
    return round(floor_z, 3), round(ceiling_z, 3), round(deck_z, 3)


def _find_strongest_z_peak(z_vals, z_lo, z_hi, bin_size=0.03):
    """Finds the densest horizontal Z-plane within [z_lo, z_hi]."""
    mask = (z_vals >= z_lo) & (z_vals <= z_hi)
    sub = z_vals[mask]
    if len(sub) < 25:
        return None
    bins = max(8, int(np.ceil((z_hi - z_lo) / bin_size)))
    hist, edges = np.histogram(sub, bins=bins, range=(z_lo, z_hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth = np.convolve(hist.astype(float), [0.25, 0.5, 0.25], mode="same") if len(hist) >= 3 else hist.astype(float)
    best = int(np.argmax(smooth))
    if smooth[best] < 8:
        return None
    return round(float(centers[best]), 3)


def detect_building_stories(xyz, normals=None, navvis_index=None):
    """
    Detects all building stories using upward-normal floor points (nz > 0.80) and
    downward-normal ceiling points (nz < -0.80), cross-checked with NavVis site_model.json
    and footprint poses when available.
    """
    z_vals = xyz[:, 2]
    z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
    if normals is not None and len(normals) == len(xyz):
        floor_z_pts = z_vals[normals[:, 2] > 0.80]
        ceil_z_pts = z_vals[normals[:, 2] < -0.80]
        if len(floor_z_pts) < 100:
            floor_z_pts = z_vals[np.abs(normals[:, 2]) > 0.80]
        if len(ceil_z_pts) < 100:
            ceil_z_pts = z_vals[np.abs(normals[:, 2]) > 0.80]
    else:
        floor_z_pts = z_vals
        ceil_z_pts = z_vals

    stories = []
    site_floors = (navvis_index or {}).get("site_floors") or []
    fp_pts = []
    has_footprint_pose = False
    if navvis_index and navvis_index.get("panos"):
        for p in navvis_index["panos"]:
            if p.get("footprint_pose") and len(p["footprint_pose"]) >= 3:
                fp_pts.append(p["footprint_pose"])
                has_footprint_pose = True
            elif p.get("global_pose") and len(p["global_pose"]) >= 3:
                fp_pts.append(p["global_pose"])
    fp_pts = np.array(fp_pts, dtype=float) if fp_pts else np.empty((0, 3), dtype=float)

    if site_floors:
        sorted_sf = sorted(
            [sf for sf in site_floors if sf.get("z_min") is not None and sf.get("z_max") is not None],
            key=lambda s: float(s["z_min"]),
        )
        for idx, sf in enumerate(sorted_sf):
            z_lo, z_hi = float(sf["z_min"]), float(sf["z_max"])
            # Search lower 55% of site_model floor interval (never clip below z_lo so deep basements are found)
            f_search_lo, f_search_hi = z_lo - 0.25, z_lo + 0.55 * (z_hi - z_lo)
            if len(fp_pts) > 0:
                in_f = fp_pts[(fp_pts[:, 2] >= z_lo - 0.3) & (fp_pts[:, 2] <= z_hi)]
                if len(in_f) >= 5:
                    p15_fp_z = float(np.percentile(in_f[:, 2], 15))
                    p85_fp_z = float(np.percentile(in_f[:, 2], 85))
                    f_search_lo = max(z_lo - 0.3, p15_fp_z - 1.2)
                    f_search_hi = min(z_hi - 1.5, p85_fp_z + 0.6)

            floor_z = _find_strongest_z_peak(floor_z_pts, f_search_lo, f_search_hi)
            if floor_z is None:
                floor_z = _find_strongest_z_peak(z_vals, z_lo - 0.25, z_lo + 0.55 * (z_hi - z_lo))
            if floor_z is None:
                floor_z = round(z_lo + 0.5, 3)

            next_z_hi = float(sorted_sf[idx + 1]["z_min"]) if idx + 1 < len(sorted_sf) else z_hi
            c_lo = floor_z + 2.15
            c_hi = min(next_z_hi + 0.15, floor_z + 4.40)
            ceil_z = _find_strongest_z_peak(ceil_z_pts, c_lo, c_hi) if c_hi > c_lo + 0.2 else None
            if ceil_z is None and c_hi > c_lo + 0.2:
                ceil_z = _find_strongest_z_peak(z_vals, c_lo, c_hi)
            if ceil_z is None:
                ceil_z = round(min(z_hi - 0.15, floor_z + 3.0), 3)

            in_story = np.count_nonzero((z_vals >= floor_z - 0.2) & (z_vals <= ceil_z + 0.2))
            if in_story >= 500:
                fname = str(sf.get("name", f"{idx:02d}")).strip()
                stories.append({
                    "id": f"Level_{idx:02d}",
                    "name": f"Level_{fname}",
                    "floor_z": float(floor_z),
                    "ceiling_z": float(ceil_z),
                })

    # Camera-pose guided story detection (when E57 images2D or NavVis poses exist without site_model.json)
    if not stories and len(fp_pts) >= 5:
        # Deduplicate co-located stations (e.g. 6 cubemap faces per scan station)
        uniq_st = np.unique(np.round(fp_pts, 1), axis=0)
        if len(uniq_st) >= 4:
            st_z = uniq_st[:, 2]
            cz_min, cz_max = float(np.min(st_z)), float(np.max(st_z))
            if cz_max - cz_min >= 1.25:
                c_bins = max(6, int(np.ceil((cz_max - cz_min + 0.6) / 0.35)))
                chist, cedges = np.histogram(st_z, bins=c_bins, range=(cz_min - 0.3, cz_max + 0.3))
                ccenters = 0.5 * (cedges[:-1] + cedges[1:])
                csmooth = np.convolve(chist.astype(float), [0.25, 0.5, 0.25], mode="same")
                min_st = max(2.0, 0.05 * len(uniq_st))
                cam_z_peaks = []
                for ci in np.argsort(csmooth)[::-1]:
                    if csmooth[ci] < min_st:
                        break
                    zc = float(ccenters[ci])
                    if all(abs(zc - p) >= 1.25 for p in cam_z_peaks):
                        cam_z_peaks.append(zc)
                cam_z_peaks.sort()
            else:
                cam_z_peaks = [float(np.median(st_z))]

            f_mask_n = (normals[:, 2] > 0.75) if (normals is not None and len(normals) == len(xyz)) else np.ones(len(xyz), dtype=bool)
            c_mask_n = (normals[:, 2] < -0.75) if (normals is not None and len(normals) == len(xyz)) else np.ones(len(xyz), dtype=bool)
            cand_stories = []
            for idx, zc in enumerate(cam_z_peaks):
                near_cam = uniq_st[np.abs(st_z - zc) <= 0.60]
                if len(near_cam) == 0:
                    continue
                x_lo, x_hi = float(np.min(near_cam[:, 0])) - 6.0, float(np.max(near_cam[:, 0])) + 6.0
                y_lo, y_hi = float(np.min(near_cam[:, 1])) - 6.0, float(np.max(near_cam[:, 1])) + 6.0
                in_xy = (xyz[:, 0] >= x_lo) & (xyz[:, 0] <= x_hi) & (xyz[:, 1] >= y_lo) & (xyz[:, 1] <= y_hi)
                loc_f_z = z_vals[in_xy & f_mask_n]
                loc_c_z = z_vals[in_xy & c_mask_n]
                if len(loc_f_z) < 100:
                    loc_f_z = z_vals[in_xy]
                if len(loc_c_z) < 100:
                    loc_c_z = z_vals[in_xy]

                if has_footprint_pose:
                    f_lo, f_hi = zc - 0.55, zc + 0.35
                else:
                    f_lo, f_hi = zc - 1.95, zc - 0.85
                f_z = _find_strongest_z_peak(loc_f_z, f_lo, f_hi)
                if f_z is None:
                    f_z = round(zc if has_footprint_pose else (zc - 1.50), 3)

                # For vertically stacked stories (>= 2.1m above), cap ceiling below next floor;
                # for split-level adjacent wings (< 2.1m Z offset), allow full local ceiling height!
                stacked_next = [p for p in cam_z_peaks[idx + 1 :] if (p - zc) >= 2.10]
                next_cam = stacked_next[0] if stacked_next else None
                c_lo = f_z + 2.00
                c_hi = min(f_z + 4.40, (next_cam - (0.10 if has_footprint_pose else 1.25)) if next_cam is not None else (f_z + 4.40))
                if c_hi <= c_lo + 0.15:
                    c_hi = f_z + 3.00
                c_z = _find_strongest_z_peak(loc_c_z, c_lo, c_hi) or round(min(c_hi, f_z + 2.65), 3)
                if np.count_nonzero(in_xy & (z_vals >= f_z - 0.2) & (z_vals <= c_z + 0.2)) >= 300:
                    cand_stories.append({"floor_z": float(f_z), "ceiling_z": float(c_z)})

            # Deduplicate stories whose detected floors collapsed within 1.2m
            for st in sorted(cand_stories, key=lambda s: s["floor_z"]):
                if all(abs(st["floor_z"] - prev["floor_z"]) >= 1.20 for prev in stories):
                    idx = len(stories)
                    stories.append({
                        "id": f"Level_{idx:02d}",
                        "name": f"Level_{idx:02d}" if len(cand_stories) > 1 else "00_Ground_Floor",
                        "floor_z": st["floor_z"],
                        "ceiling_z": st["ceiling_z"],
                    })

    if not stories:
        span = z_max - z_min
        if span <= 4.8:
            f_z, c_z, _ = detect_elevation_datums(z_vals, floor_z_pts=floor_z_pts, ceil_z_pts=ceil_z_pts)
            stories.append({
                "id": "Level_00",
                "name": "00_Ground_Floor",
                "floor_z": float(f_z),
                "ceiling_z": float(c_z),
            })
        else:
            # Filter out exterior yard/terrain/roof points that have no indoor ceiling 1.85..4.80m above them
            indoor_floor_z = floor_z_pts
            if normals is not None and len(normals) == len(xyz):
                up_mask = normals[:, 2] > 0.78
                dn_mask = normals[:, 2] < -0.78
                if np.count_nonzero(up_mask) >= 300 and np.count_nonzero(dn_mask) >= 300:
                    up_xyz = xyz[up_mask]
                    dn_xyz = xyz[dn_mask]
                    # 1.0m XY cell lookup of ceiling Z values
                    cell_sz = 1.0
                    c_gx = np.floor(dn_xyz[:, 0] / cell_sz).astype(np.int64)
                    c_gy = np.floor(dn_xyz[:, 1] / cell_sz).astype(np.int64)
                    # Pack (gx, gy) into 64-bit keys and compute per-cell max & min ceiling Z
                    c_keys = (c_gx << 32) ^ (c_gy & 0xFFFFFFFF)
                    order = np.argsort(c_keys)
                    sk = c_keys[order]
                    sz = dn_xyz[order, 2]
                    uniq_k, start_idx = np.unique(sk, return_index=True)
                    cell_cmax = np.maximum.reduceat(sz, start_idx)
                    cell_cmin = np.minimum.reduceat(sz, start_idx)

                    f_gx = np.floor(up_xyz[:, 0] / cell_sz).astype(np.int64)
                    f_gy = np.floor(up_xyz[:, 1] / cell_sz).astype(np.int64)
                    f_keys = (f_gx << 32) ^ (f_gy & 0xFFFFFFFF)
                    pos = np.searchsorted(uniq_k, f_keys)
                    valid_k = (pos < len(uniq_k)) & (uniq_k[np.minimum(pos, len(uniq_k) - 1)] == f_keys)
                    has_ceil = np.zeros(len(up_xyz), dtype=bool)
                    if np.any(valid_k):
                        idx_v = pos[valid_k]
                        fz_v = up_xyz[valid_k, 2]
                        has_ceil[valid_k] = (
                            ((cell_cmax[idx_v] - fz_v) >= 1.85) & ((cell_cmin[idx_v] - fz_v) <= 4.80)
                        )
                    if np.count_nonzero(has_ceil) >= 400:
                        indoor_floor_z = up_xyz[has_ceil, 2]

            bins = max(40, int(np.ceil(span / 0.04)))
            hist, edges = np.histogram(indoor_floor_z, bins=bins, range=(z_min, z_max))
            centers = 0.5 * (edges[:-1] + edges[1:])
            smooth = np.convolve(hist.astype(float), [0.25, 0.5, 0.25], mode="same")
            nonzero = smooth[smooth > 0]
            baseline = float(np.median(nonzero)) if len(nonzero) > 0 else 0.0
            min_pk = max(baseline * 2.5, float(smooth.max()) * 0.09)
            slab_peaks = []
            for i in np.argsort(smooth)[::-1]:
                if smooth[i] < min_pk:
                    break
                zc = float(centers[i])
                if all(abs(zc - p) >= 2.20 for p in slab_peaks):
                    slab_peaks.append(zc)
            slab_peaks.sort()

            if len(slab_peaks) < 2:
                f_z, c_z, _ = detect_elevation_datums(z_vals, floor_z_pts=indoor_floor_z, ceil_z_pts=ceil_z_pts)
                stories.append({"id": "Level_00", "name": "00_Ground_Floor", "floor_z": float(f_z), "ceiling_z": float(c_z)})
            else:
                for idx in range(len(slab_peaks)):
                    f_z = round(slab_peaks[idx], 3)
                    if idx + 1 < len(slab_peaks):
                        next_f = slab_peaks[idx + 1]
                        c_hi = min(next_f - 0.15, f_z + 4.8)
                        c_z = _find_strongest_z_peak(ceil_z_pts, f_z + 2.00, c_hi) or round(min(next_f - 0.30, f_z + 3.0), 3)
                    else:
                        c_z = _find_strongest_z_peak(ceil_z_pts, f_z + 2.00, min(z_max, f_z + 4.8))
                        if c_z is None:
                            continue
                    if np.count_nonzero((z_vals >= f_z - 0.2) & (z_vals <= c_z + 0.2)) >= 300:
                        stories.append({"id": f"Level_{idx:02d}", "name": f"Level_{idx:02d}", "floor_z": float(f_z), "ceiling_z": float(c_z)})
                if not stories:
                    f_z, c_z, _ = detect_elevation_datums(z_vals, floor_z_pts=indoor_floor_z, ceil_z_pts=ceil_z_pts)
                    stories.append({"id": "Level_00", "name": "00_Ground_Floor", "floor_z": float(f_z), "ceiling_z": float(c_z)})

    # Populate next_floor_z for structural beam plenum detection (never clip below own ceiling_z on split-level wings)
    for idx, st in enumerate(stories):
        if idx + 1 < len(stories):
            st["next_floor_z"] = max(st["ceiling_z"] + 0.15, stories[idx + 1]["floor_z"])
        else:
            st["next_floor_z"] = st["ceiling_z"] + 0.45

    return stories


def _douglas_peucker(pts, tol=0.25):
    if len(pts) <= 3:
        return pts
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-9:
        dists = np.linalg.norm(pts - p0, axis=1)
    else:
        rel = pts - p0
        dists = np.abs(v[0] * rel[:, 1] - v[1] * rel[:, 0]) / L
    idx = int(np.argmax(dists))
    if dists[idx] > tol:
        left = _douglas_peucker(pts[: idx + 1], tol)
        right = _douglas_peucker(pts[idx:], tol)
        return np.vstack([left[:-1], right])
    return np.vstack([p0, p1])


def extract_horizontal_polygons_bac(pts_2d_world, dominant_angle, cell_size=0.35, min_area_m2=8.0, navvis_xy_world=None):
    """
    Rotates horizontal floor/ceiling points into Building-Aligned Coordinates (BAC),
    extracts clean rectilinear footprint polygon(s), and transforms them back to world XY.
    """
    if len(pts_2d_world) < 30:
        return []

    pts_bac = _rot2d(pts_2d_world, -dominant_angle)
    nv_bac = _rot2d(navvis_xy_world, -dominant_angle) if (navvis_xy_world is not None and len(navvis_xy_world) > 0) else None

    x_min, y_min = float(np.min(pts_bac[:, 0])), float(np.min(pts_bac[:, 1]))
    x_max, y_max = float(np.max(pts_bac[:, 0])), float(np.max(pts_bac[:, 1]))
    nx = int(np.ceil((x_max - x_min) / cell_size)) + 4
    ny = int(np.ceil((y_max - y_min) / cell_size)) + 4
    if nx * ny > 400_000 or nx < 4 or ny < 4:
        return []

    gx = np.clip(((pts_bac[:, 0] - x_min) / cell_size).astype(int) + 2, 1, nx - 2)
    gy = np.clip(((pts_bac[:, 1] - y_min) / cell_size).astype(int) + 2, 1, ny - 2)
    counts = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(counts, (gy, gx), 1)
    grid = (counts >= 2).astype(np.uint8)

    # 2-pass morphological closing to produce a single clean architectural footprint per wing
    closed = grid.copy()
    for _ in range(2):
        dil = closed.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dil |= np.roll(np.roll(closed, dy, axis=0), dx, axis=1)
        closed = dil
    for _ in range(2):
        ero = closed.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ero &= np.roll(np.roll(closed, dy, axis=0), dx, axis=1)
        closed = ero

    visited = np.zeros_like(closed, dtype=bool)
    polygons = []
    min_cells = max(4, int(min_area_m2 / (cell_size ** 2)))

    for y0 in range(1, ny - 1):
        for x0 in range(1, nx - 1):
            if closed[y0, x0] == 1 and not visited[y0, x0]:
                comp = []
                q = deque([(y0, x0)])
                visited[y0, x0] = True
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny_i, nx_i = cy + dy, cx + dx
                        if 0 <= ny_i < ny and 0 <= nx_i < nx and not visited[ny_i, nx_i] and closed[ny_i, nx_i] == 1:
                            visited[ny_i, nx_i] = True
                            q.append((ny_i, nx_i))

                if len(comp) < min_cells:
                    continue

                comp_set = set(comp)
                if nv_bac is not None and len(nv_bac) > 0:
                    comp_pts = np.array([[x_min + (cx - 1.5) * cell_size, y_min + (cy - 1.5) * cell_size] for cy, cx in comp])
                    d_min = float(np.min(np.linalg.norm(comp_pts[:, None, :] - nv_bac[None, :, :], axis=2)))
                    if d_min > 5.0:
                        continue

                edges = {}
                for cy, cx in comp:
                    if (cy - 1, cx) not in comp_set:
                        edges.setdefault((cx, cy), []).append((cx + 1, cy))
                    if (cy + 1, cx) not in comp_set:
                        edges.setdefault((cx + 1, cy + 1), []).append((cx, cy + 1))
                    if (cy, cx - 1) not in comp_set:
                        edges.setdefault((cx, cy + 1), []).append((cx, cy))
                    if (cy, cx + 1) not in comp_set:
                        edges.setdefault((cx + 1, cy), []).append((cx + 1, cy + 1))

                best_loop = []
                used_starts = set()
                for start_v in list(edges.keys()):
                    if start_v in used_starts:
                        continue
                    loop = [start_v]
                    curr = start_v
                    for _ in range(len(edges) + 2):
                        nxts = edges.get(curr)
                        if not nxts:
                            break
                        nxt = nxts.pop(0)
                        used_starts.add(curr)
                        if nxt == start_v:
                            break
                        loop.append(nxt)
                        curr = nxt
                    if len(loop) > len(best_loop):
                        best_loop = loop

                if len(best_loop) >= 4:
                    bac_pts = np.array(
                        [[x_min + (vx - 2) * cell_size, y_min + (vy - 2) * cell_size] for vx, vy in best_loop],
                        dtype=float,
                    )
                    simp_bac = _douglas_peucker(np.vstack([bac_pts, bac_pts[0]]), tol=cell_size * 0.85)[:-1]
                    if len(simp_bac) >= 3:
                        world_pts = _rot2d(simp_bac, dominant_angle)
                        polygons.append([[round(float(p[0]), 3), round(float(p[1]), 3)] for p in world_pts])

    return polygons


def _split_contiguous_runs(along_vals, max_gap=0.65, min_length=0.65, min_points=30):
    """Splits 1D coordinates along a planar wall face into contiguous [u0, u1] segments."""
    if len(along_vals) < min_points:
        return []
    s = np.sort(along_vals)
    gaps = np.diff(s)
    split_pts = np.flatnonzero(gaps > max_gap) + 1
    runs = []
    for g in np.split(s, split_pts):
        if len(g) < min_points:
            continue
        u0 = float(np.percentile(g, 1))
        u1 = float(np.percentile(g, 99))
        if (u1 - u0) >= min_length:
            runs.append((u0, u1, len(g)))
    return runs


def _compute_surface_support(u_vals, z_vals, u0, u1, floor_z, ceiling_z, cell=0.22):
    """Computes fraction of (u, z) wall face cells backed by actual scan points."""
    nu = max(1, int(math.ceil((u1 - u0) / cell)))
    nz = max(1, int(math.ceil((ceiling_z - floor_z) / cell)))
    iu = np.clip(((u_vals - u0) / cell).astype(int), 0, nu - 1)
    iz = np.clip(((z_vals - floor_z) / cell).astype(int), 0, nz - 1)
    occ = len(set(zip(iu.tolist(), iz.tolist())))
    return occ / float(nu * nz)


def extract_planar_walls(
    story_xyz,
    story_normals,
    floor_z,
    ceiling_z,
    dominant_angle=0.0,
    level_id="Level_00",
    level_name="00_Ground_Floor",
    wall_id_offset=0,
    exact_as_built=True,
    segmenter=None,
    scanner_oriented_normals=True,
    slab_polygons=None,
):
    """
    Normal-clustered 3D planar wall face segmentation + opposing-face wall pairing.
    Eliminates phantom RANSAC walls across empty space and measures true wall thickness.
    When exact_as_built=True, preserves exact measured thicknesses and only snaps wall
    angles to orthogonal axes if within 1.2 degrees.
    """
    story_h = ceiling_z - floor_z
    if story_h < 1.2 or len(story_xyz) < 100:
        return []

    # 1. Select vertical architectural wall points (filtering out furniture/shelving/clutter)
    if segmenter is not None:
        vmask = segmenter.filter_wall_structure(story_xyz, story_normals, floor_z, ceiling_z)
    else:
        vmask = (
            (np.abs(story_normals[:, 2]) < 0.22)
            & (story_xyz[:, 2] >= floor_z + 0.25)
            & (story_xyz[:, 2] <= ceiling_z - 0.15)
        )
    if np.count_nonzero(vmask) < 80:
        return []

    v_xyz = story_xyz[vmask]
    v_nor = story_normals[vmask]

    # Rotate XY and horizontal normals into Building-Aligned Coordinates (BAC)
    xy_bac = _rot2d(v_xyz[:, :2], -dominant_angle)
    nxy_bac = _rot2d(v_nor[:, :2], -dominant_angle)
    n_lens = np.linalg.norm(nxy_bac, axis=1, keepdims=True)
    nxy_bac = np.divide(nxy_bac, np.maximum(n_lens, 1e-9))
    angles_deg = np.degrees(np.arctan2(nxy_bac[:, 1], nxy_bac[:, 0])) % 360.0

    # 2. Extract planar face patches per directional bucket (primary orthogonal + strong diagonal)
    bucket_centers = [0.0, 90.0, 180.0, 270.0]
    # Also check 15-deg diagonal buckets for angled walls
    for ang in range(15, 360, 15):
        if any(min(abs(ang - c), 360.0 - abs(ang - c)) < 10.0 for c in bucket_centers):
            continue
        diff = np.minimum(np.abs(angles_deg - ang), 360.0 - np.abs(angles_deg - ang))
        if np.count_nonzero(diff <= 7.5) >= 250:
            bucket_centers.append(float(ang))

    faces = []
    for ang_deg in bucket_centers:
        diff = np.minimum(np.abs(angles_deg - ang_deg), 360.0 - np.abs(angles_deg - ang_deg))
        bmask = diff <= 8.0
        if np.count_nonzero(bmask) < 40:
            continue

        b_xy = xy_bac[bmask]
        b_z = v_xyz[bmask, 2]
        # Compute exact measured mean normal for this directional bucket
        mean_n = np.mean(nxy_bac[bmask], axis=0)
        n_len = float(np.linalg.norm(mean_n))
        measured_n = mean_n / n_len if n_len > 1e-6 else np.array([math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))], dtype=float)
        if ang_deg in (0.0, 90.0, 180.0, 270.0):
            rad = math.radians(ang_deg)
            ortho_n = np.array([math.cos(rad), math.sin(rad)], dtype=float)
            ang_diff_deg = math.degrees(math.acos(float(np.clip(np.dot(measured_n, ortho_n), -1.0, 1.0))))
            snap_tol = 1.2 if exact_as_built else 6.0
            n_vec = ortho_n if ang_diff_deg <= snap_tol else measured_n
        else:
            n_vec = measured_n
        t_vec = np.array([-n_vec[1], n_vec[0]], dtype=float)

        d_vals = b_xy @ n_vec
        u_vals = b_xy @ t_vec

        d_min, d_max = float(np.min(d_vals)), float(np.max(d_vals))
        if d_max - d_min < 0.02:
            d_peaks = [0.5 * (d_min + d_max)]
        else:
            bins = max(10, int(math.ceil((d_max - d_min) / 0.025)))
            hist, edges = np.histogram(d_vals, bins=bins, range=(d_min, d_max))
            centers = 0.5 * (edges[:-1] + edges[1:])
            smooth = np.convolve(hist.astype(float), [0.25, 0.5, 0.25], mode="same") if len(hist) >= 3 else hist.astype(float)
            d_peaks = []
            for idx in np.argsort(smooth)[::-1]:
                if smooth[idx] < 16:
                    break
                dc = float(centers[idx])
                if all(abs(dc - p) >= 0.060 for p in d_peaks):
                    d_peaks.append(dc)

        for d0 in d_peaks:
            pmask = np.abs(d_vals - d0) <= 0.050
            if np.count_nonzero(pmask) < 22:
                continue
            p_u = u_vals[pmask]
            p_d = d_vals[pmask]
            p_z = b_z[pmask]

            runs = _split_contiguous_runs(p_u, max_gap=0.70, min_length=0.40, min_points=22)
            for u0, u1, _ in runs:
                rmask = (p_u >= u0 - 0.04) & (p_u <= u1 + 0.04)
                ru = p_u[rmask]
                rd = p_d[rmask]
                rz = p_z[rmask]
                if len(ru) < 22:
                    continue
                z_lo_r = float(np.percentile(rz, 3))
                z_hi_r = float(np.percentile(rz, 97))
                z_span = z_hi_r - z_lo_r
                full_min_span = min(1.15, 0.45 * story_h)
                is_low_wall = False
                if z_span >= full_min_span:
                    support = _compute_surface_support(ru, rz, u0, u1, floor_z, ceiling_z)
                    if support < 0.25:
                        continue
                    meas_h = round(story_h, 3)
                else:
                    # Half-height architectural parapet / pony wall / knee divider (LowDivider)
                    top_off = z_hi_r - floor_z
                    if not (
                        z_span >= 0.55
                        and (z_lo_r - floor_z) <= 0.42
                        and 0.75 <= top_off <= 1.55
                        and (u1 - u0) >= 1.25
                    ):
                        continue
                    support = _compute_surface_support(ru, rz, u0, u1, floor_z, z_hi_r)
                    if support < 0.45:
                        continue
                    is_low_wall = True
                    meas_h = round(top_off, 3)

                faces.append({
                    "ang_deg": ang_deg,
                    "n": n_vec,
                    "t": t_vec,
                    "d": float(np.median(rd)),
                    "u0": u0,
                    "u1": u1,
                    "support": support,
                    "count": len(ru),
                    "is_low_wall": is_low_wall,
                    "measured_height": meas_h,
                    "used": False,
                })

    # 3. Pair opposite-facing parallel faces into double-sided walls
    walls_bac = []
    faces.sort(key=lambda f: f["count"], reverse=True)
    for i, f1 in enumerate(faces):
        if f1["used"]:
            continue
        best_j = None
        best_score = -1.0
        for j in range(i + 1, len(faces)):
            f2 = faces[j]
            if f2["used"] or f2.get("is_low_wall", False) != f1.get("is_low_wall", False):
                continue
            # Opposite normals: n1 . n2 < -0.95
            if float(np.dot(f1["n"], f2["n"])) > -0.95:
                continue
            # Signed wall thickness: when normals point outward into rooms (toward scanner),
            # a solid wall between opposing faces satisfies d1 + d2 > 0, whereas two opposing walls
            # of a narrow closet/alcove facing across empty air satisfy d1 + d2 < 0.
            signed_sep = f1["d"] + f2["d"]
            if scanner_oriented_normals:
                if not (0.07 <= signed_sep <= 0.62):
                    continue
                abs_sep = signed_sep
            else:
                abs_sep = abs(signed_sep)
                if not (0.07 <= abs_sep <= 0.42):
                    continue
            # Note: since t2 = -t1 for opposite normals, f2's u range in f1's tangent frame is [-f2.u1, -f2.u0]
            f2_u0_in_f1 = -f2["u1"]
            f2_u1_in_f1 = -f2["u0"]
            ov = min(f1["u1"], f2_u1_in_f1) - max(f1["u0"], f2_u0_in_f1)
            if ov < 0.35:
                continue
            # Thick structural/masonry party walls (>0.34m) must have strong support on both faces;
            # extra-thick demising/chase walls (>0.42m) must also span >= 1.8m overlap.
            if abs_sep > 0.34 and min(f1["support"], f2["support"]) < 0.34:
                continue
            if abs_sep > 0.42 and ov < 1.80:
                continue
            score = ov / (abs_sep + 0.1)
            if score > best_score:
                best_score = score
                best_j = j

        if best_j is not None:
            f2 = faces[best_j]
            f1["used"] = True
            f2["used"] = True
            d_mid = 0.5 * (f1["d"] - f2["d"])
            thk = float(np.clip(abs(f1["d"] + f2["d"]), 0.085, 0.62))
            u0 = min(f1["u0"], -f2["u1"])
            u1 = max(f1["u1"], -f2["u0"])
            p_start_bac = f1["n"] * d_mid + f1["t"] * u0
            p_end_bac = f1["n"] * d_mid + f1["t"] * u1
            is_low = f1.get("is_low_wall", False)
            walls_bac.append({
                "p_start": p_start_bac,
                "p_end": p_end_bac,
                "thickness": thk,
                "support": round(0.5 * (f1["support"] + f2["support"]), 3),
                "double_sided": True,
                "is_ortho": f1["ang_deg"] in (0.0, 90.0, 180.0, 270.0),
                "is_low_wall": is_low,
                "measured_height": round(0.5 * (f1["measured_height"] + f2["measured_height"]), 3) if is_low else round(story_h, 3),
                "wall_type": "LowDivider" if is_low else ("Exterior" if thk >= 0.17 else "Interior"),
            })
        elif (f1["u1"] - f1["u0"]) >= 0.55 and f1["support"] >= 0.30:
            # Single-sided perimeter/return wall: offset behind the face by half thickness
            f1["used"] = True
            is_low = f1.get("is_low_wall", False)
            thk = 0.152
            d_mid = f1["d"] - 0.5 * thk
            p_start_bac = f1["n"] * d_mid + f1["t"] * f1["u0"]
            p_end_bac = f1["n"] * d_mid + f1["t"] * f1["u1"]
            walls_bac.append({
                "p_start": p_start_bac,
                "p_end": p_end_bac,
                "thickness": thk,
                "support": round(f1["support"], 3),
                "double_sided": False,
                "is_ortho": f1["ang_deg"] in (0.0, 90.0, 180.0, 270.0),
                "is_low_wall": is_low,
                "measured_height": f1["measured_height"] if is_low else round(story_h, 3),
                "wall_type": "LowDivider" if is_low else ("Exterior" if (f1["u1"] - f1["u0"]) >= 2.0 else "Interior"),
            })

    # 4. Deduplicate overlapping collinear walls in BAC
    deduped = []
    walls_bac.sort(key=lambda w: float(np.linalg.norm(w["p_end"] - w["p_start"])), reverse=True)
    for wb in walls_bac:
        v = wb["p_end"] - wb["p_start"]
        L = float(np.linalg.norm(v))
        if L < 0.40:
            continue
        d = v / L
        is_dup = False
        for prev in deduped:
            pv = prev["p_end"] - prev["p_start"]
            pL = float(np.linalg.norm(pv))
            pd = pv / pL
            if abs(float(np.dot(d, pd))) > 0.99:
                mid = 0.5 * (wb["p_start"] + wb["p_end"])
                perp = abs(float(np.dot(mid - prev["p_start"], np.array([-pd[1], pd[0]]))))
                if perp < 0.24:
                    u0 = float(np.dot(wb["p_start"] - prev["p_start"], pd))
                    u1 = float(np.dot(wb["p_end"] - prev["p_start"], pd))
                    ov = min(max(u0, u1), pL) - max(min(u0, u1), 0.0)
                    if ov > 0.55 * min(L, pL):
                        is_dup = True
                        break
        if not is_dup:
            deduped.append(wb)

    # 4b. Reject tiny diagonal corner-noise slivers adjacent to orthogonal walls
    ortho_walls = [w for w in deduped if w.get("is_ortho", True)]
    if ortho_walls:
        cleaned = []
        for wb in deduped:
            if not wb.get("is_ortho", True):
                L = float(np.linalg.norm(wb["p_end"] - wb["p_start"]))
                if L < 0.90:
                    mid = 0.5 * (wb["p_start"] + wb["p_end"])
                    near_ortho = False
                    for ow in ortho_walls:
                        ov = ow["p_end"] - ow["p_start"]
                        oL = float(np.linalg.norm(ov))
                        if oL < 1e-4:
                            continue
                        t = float(np.clip(np.dot(mid - ow["p_start"], ov) / (oL * oL), 0.0, 1.0))
                        if float(np.linalg.norm(mid - (ow["p_start"] + t * ov))) < 0.30:
                            near_ortho = True
                            break
                    if near_ortho:
                        continue
            cleaned.append(wb)
        deduped = cleaned

    # 4c. Reject stray outdoor site/neighbor walls far outside the detected floor slab footprint
    if slab_polygons:
        slab_polys_bac = [
            _rot2d(np.asarray(poly, dtype=float), -dominant_angle)
            for poly in slab_polygons
            if poly and len(poly) >= 3
        ]
        if slab_polys_bac:
            def _pt_near_poly(pt, poly, margin=1.8):
                # Fast bounding-box reject
                if (
                    pt[0] < poly[:, 0].min() - margin or pt[0] > poly[:, 0].max() + margin
                    or pt[1] < poly[:, 1].min() - margin or pt[1] > poly[:, 1].max() + margin
                ):
                    return False
                # Ray-casting point-in-polygon check
                inside = False
                n_v = len(poly)
                j = n_v - 1
                for i in range(n_v):
                    xi, yi = poly[i, 0], poly[i, 1]
                    xj, yj = poly[j, 0], poly[j, 1]
                    if ((yi > pt[1]) != (yj > pt[1])) and (pt[0] < (xj - xi) * (pt[1] - yi) / ((yj - yi) + 1e-12) + xi):
                        inside = not inside
                    j = i
                if inside:
                    return True
                # Distance to polygon edges
                p_next = np.roll(poly, -1, axis=0)
                seg = p_next - poly
                l2 = np.sum(seg * seg, axis=1)
                t = np.clip(np.sum((pt[None, :] - poly) * seg, axis=1) / np.maximum(l2, 1e-9), 0.0, 1.0)
                proj = poly + t[:, None] * seg
                return float(np.min(np.linalg.norm(proj - pt[None, :], axis=1))) <= margin

            in_bounds = []
            for wb in deduped:
                mid = 0.5 * (wb["p_start"] + wb["p_end"])
                if any(_pt_near_poly(mid, sp, margin=1.8) for sp in slab_polys_bac):
                    in_bounds.append(wb)
            if len(in_bounds) >= max(2, int(0.5 * len(deduped))):
                deduped = in_bounds

    # 5. Snap nearby orthogonal/angled wall endpoints (L-corners & T-junctions) for watertight joins
    _snap_wall_endpoints(deduped, tol=0.35)

    # 6. Transform back to world coordinates, instantiate AnalyticalWalls, & detect Doors/Windows
    walls = []
    for idx, wb in enumerate(deduped):
        pts_w = _rot2d(np.vstack([wb["p_start"], wb["p_end"]]), dominant_angle)
        w_idx = wall_id_offset + len(walls) + 1
        wall = AnalyticalWall(
            wall_id=f"W_{level_id}_{len(walls)+1:02d}",
            name=f"{wb['wall_type']} Wall {w_idx:02d}",
            p_start=pts_w[0],
            p_end=pts_w[1],
            base_z=floor_z,
            height=wb.get("measured_height", round(story_h, 3)),
            raw_thickness=wb["thickness"],
            wall_type=wb["wall_type"],
            exact_as_built=exact_as_built,
        )
        wall.level_id = level_id
        wall.level_name = level_name
        wall.surface_support = wb["support"]
        wall.double_sided = wb["double_sided"]

        if wall.wall_type != "LowDivider":
            _detect_wall_openings_2d(wall, story_xyz, floor_z, ceiling_z)
        walls.append(wall)

    return walls


def merge_collinear_walls_and_extract_doors(
    walls,
    story_xyz,
    floor_z,
    ceiling_z,
    angle_tol_deg=2.5,
    lateral_tol=0.12,
    min_door_gap=0.65,
    max_door_gap=2.40,
    exact_as_built=True,
):
    """
    Post-extraction pass: merges collinear wall segments separated by doorway gaps
    (0.65m .. 2.40m) or small collinear splits (< 0.65m).
    When a 0.65m .. 2.40m gap has header points above floor_z + 1.95m (or aligns
    along a matching partition thickness), merges the two segments into a single
    continuous AnalyticalWall and punches a Door opening spanning the gap.
    """
    if len(walls) < 2:
        return walls

    story_h = ceiling_z - floor_z
    cos_tol = math.cos(math.radians(angle_tol_deg))
    hdr_pts = story_xyz[(story_xyz[:, 2] >= floor_z + 1.95) & (story_xyz[:, 2] <= ceiling_z + 0.05), :2]

    merged_list = list(walls)
    changed = True
    while changed:
        changed = False
        best_pair = None
        best_gap = float("inf")

        for i in range(len(merged_list)):
            w1 = merged_list[i]
            if w1.length < 0.30 or w1.wall_type == "LowDivider":
                continue
            d1 = w1.direction
            n1 = w1.normal
            for j in range(i + 1, len(merged_list)):
                w2 = merged_list[j]
                if w2.length < 0.30 or w2.wall_type == "LowDivider":
                    continue
                d2 = w2.direction
                if abs(float(np.dot(d1, d2))) < cos_tol:
                    continue
                # Check lateral offset of w2's endpoints from w1's centerline
                lat_s = abs(float(np.dot(w2.start - w1.start, n1)))
                lat_e = abs(float(np.dot(w2.end - w1.start, n1)))
                if max(lat_s, lat_e) > lateral_tol:
                    continue

                # Project w2 endpoints onto w1's 1D line coordinate u
                u1_0, u1_1 = 0.0, w1.length
                u2_s = float(np.dot(w2.start - w1.start, d1))
                u2_e = float(np.dot(w2.end - w1.start, d1))
                u2_0, u2_1 = min(u2_s, u2_e), max(u2_s, u2_e)

                # Compute gap between [u1_0, u1_1] and [u2_0, u2_1]
                if u2_0 >= u1_1:
                    gap = u2_0 - u1_1
                    gap_u0, gap_u1 = u1_1, u2_0
                elif u1_0 >= u2_1:
                    gap = u1_0 - u2_1
                    gap_u0, gap_u1 = u2_1, u1_0
                else:
                    continue  # overlapping, not separated

                if gap > max_door_gap:
                    continue

                # For doorway-sized gaps (0.65m .. 2.40m), verify header points OR compatible partition alignment
                is_door_gap = gap >= min_door_gap
                if is_door_gap:
                    has_header = False
                    if len(hdr_pts) > 0:
                        rel_h = hdr_pts - w1.start[None, :]
                        uh = rel_h @ d1
                        ph = np.abs(rel_h @ n1)
                        hdr_cnt = int(np.count_nonzero((uh >= gap_u0) & (uh <= gap_u1) & (ph <= max(w1.thickness, w2.thickness) * 0.5 + 0.14)))
                        has_header = hdr_cnt >= 3
                    compatible_partition = (abs(w1.thickness - w2.thickness) <= 0.12) and (min(w1.length, w2.length) >= 0.45)
                    if not (has_header or compatible_partition):
                        continue

                if gap < best_gap:
                    best_gap = gap
                    best_pair = (i, j, u2_s, u2_e, gap, gap_u0, gap_u1, is_door_gap)

        if best_pair is not None:
            i, j, u2_s, u2_e, gap, gap_u0, gap_u1, is_door_gap = best_pair
            w1 = merged_list[i]
            w2 = merged_list[j]
            d1 = w1.direction
            n1 = w1.normal

            u_min = min(0.0, u2_s, u2_e)
            u_max = max(w1.length, u2_s, u2_e)
            # Weighted average centerline lateral shift
            lat_w2 = float(np.dot(0.5 * (w2.start + w2.end) - w1.start, n1))
            lat_mid = (lat_w2 * w2.length) / max(w1.length + w2.length, 1e-6)
            p_start = w1.start + d1 * u_min + n1 * lat_mid
            p_end = w1.start + d1 * u_max + n1 * lat_mid
            thk = (w1.thickness * w1.length + w2.thickness * w2.length) / max(w1.length + w2.length, 1e-6)

            merged = AnalyticalWall(
                wall_id=w1.wall_id,
                name=w1.name,
                p_start=p_start,
                p_end=p_end,
                base_z=w1.base_z,
                height=max(w1.height, w2.height),
                raw_thickness=thk,
                wall_type=w1.wall_type,
                exact_as_built=exact_as_built,
            )
            merged.level_id = getattr(w1, "level_id", "Level_00")
            merged.level_name = getattr(w1, "level_name", "00_Ground_Floor")
            merged.surface_support = round(0.5 * (getattr(w1, "surface_support", 1.0) + getattr(w2, "surface_support", 1.0)), 3)
            merged.double_sided = getattr(w1, "double_sided", False) or getattr(w2, "double_sided", False)

            # Re-map existing openings from w1 and w2 onto merged wall coordinates
            for op in w1.openings:
                new_off = float(op["offset"]) - u_min
                merged.openings.append({**op, "offset": round(new_off, 3)})
            w2_reversed = float(np.dot(w2.direction, d1)) < 0
            for op in w2.openings:
                op_u_in_w1 = (u2_s - float(op["offset"])) if w2_reversed else (u2_s + float(op["offset"]))
                new_off = op_u_in_w1 - u_min
                merged.openings.append({**op, "offset": round(new_off, 3)})

            if is_door_gap and story_h >= 2.0:
                door_center = 0.5 * (gap_u0 + gap_u1) - u_min
                door_w = snap_to_catalog(gap, STANDARD_DOOR_WIDTHS, tolerance=0.14) if not exact_as_built else round(gap, 3)
                op_idx = len(merged.openings) + 1
                merged.add_opening(
                    opening_id=f"OP_{merged.wall_id}_M{op_idx}",
                    name=f"Merged Door {merged.wall_id}_{op_idx}",
                    offset_from_start=round(door_center, 3),
                    width=door_w,
                    height=min(2.134, max(1.95, story_h - 0.10)),
                    sill_z=floor_z,
                    opening_type="Door",
                )

            merged_list[i] = merged
            merged_list.pop(j)
            changed = True

    return merged_list


def bridge_corner_doorways(
    walls,
    story_xyz,
    story_normals,
    floor_z,
    ceiling_z,
    min_door_gap=0.68,
    max_door_gap=1.30,
    exact_as_built=True,
):
    """
    Header-verified corner-adjacent doorway solver:
    Many architectural doorways sit directly adjacent to a perpendicular wall (L/T corner)
    rather than between two collinear segments. When a wall terminates 0.68m..1.30m short
    of a perpendicular wall AND the point cloud contains vertical-normal header points
    in [floor_z + 1.95m, ceiling_z - 0.10m] spanning the gap with an open walkthrough void
    below, extends the wall to close the room loop and punches a native Door opening.
    """
    story_h = ceiling_z - floor_z
    if len(walls) < 2 or story_h < 2.10 or len(story_xyz) < 100:
        return walls

    # Strict vertical-normal header points strictly below ceiling slab
    z = story_xyz[:, 2]
    hdr_mask = (z >= floor_z + 1.95) & (z <= ceiling_z - 0.08)
    if story_normals is not None and len(story_normals) == len(story_xyz):
        hdr_mask &= np.abs(story_normals[:, 2]) < 0.30
    hdr_xyz = story_xyz[hdr_mask]
    if len(hdr_xyz) < 10:
        return walls

    mid_mask = (z >= floor_z + 0.30) & (z <= floor_z + 1.75)
    mid_xy = story_xyz[mid_mask, :2]

    for i, w1 in enumerate(walls):
        if w1.length < 0.40 or w1.wall_type == "LowDivider":
            continue
        d1 = w1.direction
        n1 = w1.normal
        band = w1.thickness * 0.5 + 0.12

        for is_start in (True, False):
            ep = w1.start if is_start else w1.end
            out_dir = -d1 if is_start else d1

            best_inter = None
            best_gap = max_door_gap + 1.0
            for j, w2 in enumerate(walls):
                if i == j or w2.length < 0.35 or w2.wall_type == "LowDivider":
                    continue
                d2 = w2.direction
                # Require nearly perpendicular host corner wall
                if abs(float(np.dot(d1, d2))) > 0.35:
                    continue
                det = out_dir[0] * (-d2[1]) - out_dir[1] * (-d2[0])
                if abs(det) < 1e-6:
                    continue
                rhs = w2.start - ep
                t_ext = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det
                s_on_w2 = (out_dir[0] * rhs[1] - out_dir[1] * rhs[0]) / det
                if not (min_door_gap <= t_ext <= max_door_gap):
                    continue
                if not (-0.15 <= s_on_w2 <= w2.length + 0.15):
                    continue
                if t_ext < best_gap:
                    best_gap = t_ext
                    best_inter = ep + t_ext * out_dir

            if best_inter is None:
                continue

            # Verify vertical-normal header points span the doorway gap
            rel_h = hdr_xyz[:, :2] - ep[None, :]
            uh = rel_h @ out_dir
            ph = np.abs(rel_h @ n1)
            in_hdr = (uh >= 0.05) & (uh <= best_gap - 0.05) & (ph <= band)
            n_hdr = int(np.count_nonzero(in_hdr))
            if n_hdr < 6:
                continue

            # Check header coverage across the gap (at least 50% of 15cm bins populated)
            n_bins = max(3, int(math.floor(best_gap / 0.15)))
            h_bins = np.clip((uh[in_hdr] / (best_gap / n_bins)).astype(int), 0, n_bins - 1)
            if len(np.unique(h_bins)) / float(n_bins) < 0.50:
                continue

            # Verify open walkthrough void in mid-height band (not a solid wall/cabinet)
            if len(mid_xy) > 0:
                rel_m = mid_xy - ep[None, :]
                um = rel_m @ out_dir
                pm = np.abs(rel_m @ n1)
                in_mid = (um >= 0.12) & (um <= best_gap - 0.12) & (pm <= w1.thickness * 0.5 + 0.06)
                m_bins = np.clip((um[in_mid] / (best_gap / n_bins)).astype(int), 0, n_bins - 1) if np.any(in_mid) else np.array([], dtype=int)
                if len(np.unique(m_bins)) / float(n_bins) > 0.45:
                    continue

            # Measure door head height directly from header points
            meas_head = float(np.percentile(hdr_xyz[in_hdr, 2], 10))
            door_h = float(np.clip(meas_head - floor_z, 1.95, min(2.45, story_h - 0.08)))
            door_w = round(best_gap - 0.06, 3) if exact_as_built else snap_to_catalog(best_gap - 0.06, STANDARD_DOOR_WIDTHS, tolerance=0.14)
            door_w = max(0.65, min(door_w, best_gap - 0.02))

            if is_start:
                w1.start = best_inter.copy()
                for op in w1.openings:
                    op["offset"] = round(float(op["offset"]) + best_gap, 3)
                door_offset = round(0.5 * best_gap, 3)
            else:
                old_len = w1.length
                w1.end = best_inter.copy()
                door_offset = round(old_len + 0.5 * best_gap, 3)

            op_idx = len(w1.openings) + 1
            w1.add_opening(
                opening_id=f"OP_{w1.wall_id}_C{op_idx}",
                name=f"Corner Door {w1.wall_id}_{op_idx}",
                offset_from_start=door_offset,
                width=door_w,
                height=round(door_h, 3),
                sill_z=floor_z,
                opening_type="Door",
            )

    return walls


def _snap_wall_endpoints(walls_bac, tol=0.35):
    """Snaps wall endpoints to nearby perpendicular/angled wall intersections (L-corners & T-junctions)."""
    for i, w1 in enumerate(walls_bac):
        p1, p2 = w1["p_start"], w1["p_end"]
        v1 = p2 - p1
        L1 = float(np.linalg.norm(v1))
        if L1 < 1e-4:
            continue
        d1 = v1 / L1
        for ep_key in ("p_start", "p_end"):
            ep = w1[ep_key]
            best_pt = None
            best_dist = tol
            for j, w2 in enumerate(walls_bac):
                if i == j:
                    continue
                q1, q2 = w2["p_start"], w2["p_end"]
                v2 = q2 - q1
                L2 = float(np.linalg.norm(v2))
                if L2 < 1e-4:
                    continue
                d2 = v2 / L2
                if abs(float(np.dot(d1, d2))) > 0.85:
                    continue
                # Line-line intersection of infinite lines (p1 + t*d1 = q1 + s*d2)
                det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
                if abs(det) < 1e-6:
                    continue
                rhs = q1 - p1
                t = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det
                s = (d1[0] * rhs[1] - d1[1] * rhs[0]) / det
                ix_pt = p1 + t * d1
                dist_ep = float(np.linalg.norm(ix_pt - ep))
                if dist_ep < best_dist and (-tol <= s <= L2 + tol):
                    best_dist = dist_ep
                    best_pt = ix_pt
            if best_pt is not None:
                w1[ep_key] = best_pt


def _detect_wall_openings_2d(wall, story_xyz, floor_z, ceiling_z, bin_w=0.06):
    """
    Projects points near the wall onto its 2D (u, z) elevation plane using signed-depth
    face-vs-recess separation and local scan-density normalization to detect BOTH:
    1. Open void Doors & clear-glass Windows (on-face density drops <= 22% of local baseline)
    2. Recessed residential Windows (frames/blinds/glass) & closed Door leaves (on-face density
       drops <= 40% while points recessed 3.2..18 cm inward from the wall face spike)
    Calibrated from ReiSource's 132-model empirical corpus priors. Measures actual sill_z and
    head_z directly from the local (u, z) profile and skips overlaps with existing openings.
    """
    story_h = ceiling_z - floor_z
    if wall.length < 1.0 or story_h < 2.0:
        return

    win_priors = get_window_priors()
    rel = story_xyz[:, :2] - wall.start[None, :]
    u = rel @ wall.direction
    s_perp = rel @ wall.normal
    z = story_xyz[:, 2]
    ht = 0.5 * wall.thickness
    band = ht + 0.12
    mask = (u >= 0.0) & (u <= wall.length) & (np.abs(s_perp) <= band) & (z >= floor_z + 0.10) & (z <= ceiling_z - 0.05)
    if np.count_nonzero(mask) < 35:
        return

    u_l = u[mask]
    sp_l = s_perp[mask]
    z_l = z[mask]
    n_bins = max(8, int(math.floor(wall.length / bin_w)))

    sill_hi = min(floor_z + win_priors["sill_max"], floor_z + 1.15)
    sill_mask = (z_l >= floor_z + 0.12) & (z_l <= sill_hi)
    mid_lo = floor_z + 0.95
    mid_hi = min(floor_z + 1.92, ceiling_z - 0.22)
    mid_mask = (z_l >= mid_lo) & (z_l <= mid_hi)
    hdr_mask = (z_l >= floor_z + 1.95) & (z_l <= ceiling_z - 0.05)

    # Identify exact wall-face offset(s) on +normal and/or -normal side of this wall
    pos_pts = sp_l[mid_mask & (sp_l > 0.0)]
    neg_pts = sp_l[mid_mask & (sp_l < 0.0)]
    sides = []
    if len(pos_pts) >= 15:
        sides.append((+1.0, max(0.025, float(np.percentile(pos_pts, 75)))))
    if len(neg_pts) >= 15:
        sides.append((-1.0, min(-0.025, float(np.percentile(neg_pts, 25)))))

    if sides:
        on_face = np.zeros(len(u_l), dtype=bool)
        recessed = np.zeros(len(u_l), dtype=bool)
        for sign, f_off in sides:
            on_face |= (np.abs(sp_l - f_off) <= 0.028)
            inward = (f_off - sp_l) * sign
            recessed |= (inward >= 0.032) & (inward <= max(0.16, wall.thickness + 0.04))
        recessed &= (~on_face)
    else:
        # Fallback for very sparse synthetic/thin walls
        on_face = np.abs(sp_l) <= (ht + 0.06)
        recessed = np.zeros(len(u_l), dtype=bool)

    face_mid_cnt, _ = np.histogram(u_l[mid_mask & on_face], bins=n_bins, range=(0.0, wall.length))
    rec_mid_cnt, _ = np.histogram(u_l[mid_mask & recessed], bins=n_bins, range=(0.0, wall.length))
    face_sill_cnt, _ = np.histogram(u_l[sill_mask & on_face], bins=n_bins, range=(0.0, wall.length))
    hdr_cnt, _ = np.histogram(u_l[hdr_mask], bins=n_bins, range=(0.0, wall.length))

    nz_mid = face_mid_cnt[face_mid_cnt > 0]
    med_mid = float(np.median(nz_mid)) if len(nz_mid) > 0 else 0.0
    if med_mid < 1.5:
        return

    nz_sill = face_sill_cnt[face_sill_cnt > 0]
    med_sill = float(np.median(nz_sill)) if len(nz_sill) > 0 else med_mid

    # Local +/- 1.5m non-zero baseline adapts to varying scan range along long walls
    half_win = max(6, int(round(1.5 / bin_w)))
    local_mid = np.full(n_bins, med_mid, dtype=float)
    for bi in range(n_bins):
        lo_b = max(0, bi - half_win)
        hi_b = min(n_bins, bi + half_win + 1)
        win_nz = face_mid_cnt[lo_b:hi_b]
        win_nz = win_nz[win_nz > 0]
        if len(win_nz) >= 5:
            local_mid[bi] = max(0.55 * med_mid, float(np.median(win_nz)))

    # Opening bin: EITHER open void on wall face (<= 22% local baseline)
    # OR recessed window/closed door (face <= 38% local baseline AND recessed points >= 2 & >= 25% baseline)
    low_mid = (face_mid_cnt <= np.maximum(0.0, 0.22 * local_mid)) | (
        (face_mid_cnt <= np.maximum(1.0, 0.38 * local_mid))
        & (rec_mid_cnt >= np.maximum(2.0, 0.25 * local_mid))
    )

    in_gap = False
    gap_start = 0
    for i, is_low in enumerate(low_mid):
        if is_low and not in_gap:
            in_gap = True
            gap_start = i
        elif (not is_low or i == n_bins - 1) and in_gap:
            end_i = i if not is_low else i + 1
            in_gap = False
            gap_bins = end_i - gap_start
            gap_w = gap_bins * bin_w
            u_g0 = gap_start * bin_w
            u_g1 = end_i * bin_w
            center_off = 0.5 * (u_g0 + u_g1)
            if center_off <= 0.20 or (wall.length - center_off) <= 0.20:
                continue

            # Skip if already overlaps an existing opening on this wall
            if any(abs(float(op["offset"]) - center_off) < 0.5 * (float(op["width"]) + gap_w) for op in wall.openings):
                continue

            hdr_pts = int(np.sum(hdr_cnt[gap_start:end_i]))
            sill_pts = int(np.sum(face_sill_cnt[gap_start:end_i]))
            has_header = hdr_pts >= 1 or np.count_nonzero(hdr_mask) < 10

            # Measure actual sill elevation and header elevation inside the gap
            in_u = (u_l >= u_g0) & (u_l <= u_g1)
            gap_sill_z = z_l[in_u & sill_mask & on_face]
            gap_hdr_z = z_l[in_u & hdr_mask]

            # Door: sparse/empty on-face sill AND void/recessed mid-height, with header support
            if has_header and sill_pts <= max(1, int(0.22 * med_sill * gap_bins)) and 0.54 <= gap_w <= 2.25:
                door_w = round(gap_w, 3) if wall.exact_as_built else snap_to_catalog(gap_w, STANDARD_DOOR_WIDTHS, tolerance=0.12)
                meas_head = float(np.percentile(gap_hdr_z, 10)) if len(gap_hdr_z) >= 4 else (floor_z + min(2.24, story_h - 0.10))
                door_h = float(np.clip(meas_head - floor_z, 1.95, min(2.60, story_h - 0.08)))
                op_idx = len(wall.openings) + 1
                wall.add_opening(
                    opening_id=f"OP_{wall.wall_id}_{op_idx}",
                    name=f"Detected Door {wall.wall_id}_{op_idx}",
                    offset_from_start=round(center_off, 3),
                    width=door_w,
                    height=round(door_h, 3),
                    sill_z=floor_z,
                    opening_type="Door",
                )
            # Window: solid on-face sill below (0.22m..1.25m) and void/recessed mid-height
            elif (
                sill_pts >= max(3, int(0.28 * med_sill * gap_bins))
                and win_priors["width_min"] <= gap_w <= win_priors["width_max"]
                and (has_header or wall.wall_type.startswith("Exterior") or not getattr(wall, "double_sided", True))
            ):
                meas_sill = float(np.percentile(gap_sill_z, 90)) if len(gap_sill_z) >= 3 else (floor_z + win_priors["sill_median"])
                meas_sill = float(np.clip(meas_sill, floor_z + win_priors["sill_min"], floor_z + win_priors["sill_max"]))
                if len(gap_hdr_z) >= 4:
                    meas_head = float(np.percentile(gap_hdr_z, 10))
                else:
                    meas_head = min(ceiling_z - 0.12, meas_sill + win_priors["height_median"])
                win_h = float(np.clip(meas_head - meas_sill, win_priors["height_min"], max(0.75, ceiling_z - meas_sill - 0.06)))
                op_idx = len(wall.openings) + 1
                wall.add_opening(
                    opening_id=f"WIN_{wall.wall_id}_{op_idx}",
                    name=f"Detected Window {wall.wall_id}_{op_idx}",
                    offset_from_start=round(center_off, 3),
                    width=round(gap_w, 3),
                    height=round(win_h, 3),
                    sill_z=round(meas_sill, 3),
                    opening_type="Window",
                )


def extract_structural_columns(
    story_xyz,
    story_normals,
    walls,
    floor_z,
    ceiling_z,
    dominant_angle=0.0,
    level_id="Level_00",
    level_name="00_Ground_Floor",
    col_id_offset=0,
):
    """
    Extracts Structural Columns (IfcColumn) from remaining vertical-normal points
    not belonging to walls via Open3D DBSCAN clustering + vertical shaft validation.
    """
    story_h = ceiling_z - floor_z
    if story_h < 1.5 or len(story_xyz) < 100:
        return []

    vmask = (
        (np.abs(story_normals[:, 2]) < 0.28)
        & (story_xyz[:, 2] >= floor_z + 0.25)
        & (story_xyz[:, 2] <= ceiling_z - 0.15)
    )
    cand_xyz = story_xyz[vmask]
    if len(cand_xyz) < 40:
        return []

    # Remove points belonging to any extracted wall
    keep = np.ones(len(cand_xyz), dtype=bool)
    xy = cand_xyz[:, :2]
    for w in walls:
        rel = xy - w.start[None, :]
        u = rel @ w.direction
        perp = np.abs(rel @ w.normal)
        in_w = (u >= -0.10) & (u <= w.length + 0.10) & (perp <= w.thickness * 0.5 + 0.14)
        keep &= ~in_w

    rem_xyz = cand_xyz[keep]
    if len(rem_xyz) < 35:
        return []

    col_priors = get_column_priors()
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(rem_xyz)
    labels = np.asarray(pcd.cluster_dbscan(eps=0.14, min_points=18, print_progress=False))
    max_lbl = int(labels.max()) if len(labels) > 0 else -1
    if max_lbl < 0:
        return []

    columns = []
    for lbl in range(max_lbl + 1):
        pts = rem_xyz[labels == lbl]
        if len(pts) < 22:
            continue

        z_lo, z_hi = float(np.percentile(pts[:, 2], 2)), float(np.percentile(pts[:, 2], 98))
        z_span = z_hi - z_lo
        if z_span < 0.48 * story_h:
            continue

        # Check continuous vertical shaft occupancy (rejects isolated clutter)
        n_zbins = max(4, int(story_h / 0.25))
        iz = np.clip(((pts[:, 2] - floor_z) / 0.25).astype(int), 0, n_zbins - 1)
        if len(np.unique(iz)) / float(n_zbins) < 0.46:
            continue

        xy_bac = _rot2d(pts[:, :2], -dominant_angle)
        x0, x1 = float(np.percentile(xy_bac[:, 0], 3)), float(np.percentile(xy_bac[:, 0], 97))
        y0, y1 = float(np.percentile(xy_bac[:, 1], 3)), float(np.percentile(xy_bac[:, 1], 97))
        dx, dy = x1 - x0, y1 - y0
        if not (col_priors["dim_min"] <= dx <= col_priors["dim_max"] and col_priors["dim_min"] <= dy <= col_priors["dim_max"]):
            continue
        if max(dx, dy) / max(min(dx, dy), 1e-6) > 2.8:
            continue

        c_bac = np.array([[0.5 * (x0 + x1), 0.5 * (y0 + y1)]], dtype=float)
        c_world = _rot2d(c_bac, dominant_angle)[0]

        # Circular vs rectangular heuristic from radial distance variance
        r_dists = np.linalg.norm(xy_bac - c_bac, axis=1)
        r_med = float(np.median(r_dists))
        r_cv = float(np.std(r_dists) / max(r_med, 1e-6))
        is_circular = (abs(dx - dy) / max(dx, dy) < 0.20) and (r_cv < 0.14)

        c_idx = col_id_offset + len(columns) + 1
        columns.append({
            "id": f"COL_{level_id}_{len(columns)+1:02d}",
            "name": f"Structural Column {c_idx:02d}",
            "level_id": level_id,
            "level_name": level_name,
            "shape": "circular" if is_circular else "rectangular",
            "center": [round(float(c_world[0]), 3), round(float(c_world[1]), 3)],
            "width": round(dx, 3),
            "depth": round(dy, 3),
            "radius": round(0.25 * (dx + dy), 3),
            "base_z": round(floor_z, 3),
            "height": round(story_h, 3),
            "rotation_deg": round(float(np.degrees(dominant_angle)), 2),
            "point_count": int(len(pts)),
        })

    return columns


def extract_structural_beams(
    story_xyz,
    story_normals,
    walls,
    columns,
    floor_z,
    ceiling_z,
    next_floor_z,
    dominant_angle=0.0,
    level_id="Level_00",
    level_name="00_Ground_Floor",
    beam_id_offset=0,
):
    """
    Extracts Structural Beams (IfcBeam) from drop-beam soffits below the ceiling
    and exposed linear structural framing in the ceiling plenum via 3D DBSCAN clustering.
    """
    story_h = ceiling_z - floor_z
    if story_h < 1.8 or len(story_xyz) < 100:
        return []

    z = story_xyz[:, 2]
    # Drop-beam zone below ceiling + plenum structural zone above ceiling
    drop_mask = (z >= ceiling_z - 0.65) & (z <= ceiling_z - 0.08)
    plenum_mask = (z >= ceiling_z + 0.08) & (z <= min(next_floor_z - 0.08, ceiling_z + 0.75))
    bmask = drop_mask | plenum_mask
    cand_xyz = story_xyz[bmask]
    cand_nor = story_normals[bmask] if (story_normals is not None and len(story_normals) == len(story_xyz)) else None
    if len(cand_xyz) < 40:
        return []

    # Exclude points inside walls or columns
    keep = np.ones(len(cand_xyz), dtype=bool)
    xy = cand_xyz[:, :2]
    for w in walls:
        rel = xy - w.start[None, :]
        u = rel @ w.direction
        perp = np.abs(rel @ w.normal)
        keep &= ~((u >= -0.10) & (u <= w.length + 0.10) & (perp <= w.thickness * 0.5 + 0.15))
    for col in columns:
        c = np.array(col["center"], dtype=float)
        r = 0.5 * max(col["width"], col["depth"]) + 0.15
        keep &= np.linalg.norm(xy - c[None, :], axis=1) > r

    rem_xyz = cand_xyz[keep]
    rem_nor = cand_nor[keep] if cand_nor is not None else None
    if len(rem_xyz) < 35:
        return []

    beam_priors = get_beam_priors()
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(rem_xyz)
    labels = np.asarray(pcd.cluster_dbscan(eps=0.13, min_points=22, print_progress=False))
    max_lbl = int(labels.max()) if len(labels) > 0 else -1
    if max_lbl < 0:
        return []

    beams = []
    for lbl in range(max_lbl + 1):
        lbl_mask = labels == lbl
        pts = rem_xyz[lbl_mask]
        if len(pts) < 28:
            continue

        # Reject sloped/vaulted ceiling planes (real structural beams have vertical webs & horizontal soffits)
        if rem_nor is not None:
            az = np.abs(rem_nor[lbl_mask, 2])
            sloped_frac = float(np.mean((az > 0.25) & (az < 0.82)))
            if sloped_frac > 0.45:
                continue

        xy_bac = _rot2d(pts[:, :2], -dominant_angle)
        centroid = xy_bac.mean(axis=0)
        centered = xy_bac - centroid
        cov = (centered.T @ centered) / max(1, len(centered))
        _, eigvecs = np.linalg.eigh(cov)
        axis_bac = eigvecs[:, 1]
        # Snap beam direction to BAC X or Y if within 8 degrees
        ang = math.atan2(axis_bac[1], axis_bac[0])
        for k in range(-4, 5):
            target = k * (math.pi * 0.5)
            if abs((ang - target + math.pi) % (2 * math.pi) - math.pi) <= math.radians(8.0):
                axis_bac = np.array([math.cos(target), math.sin(target)], dtype=float)
                break
        norm_bac = np.array([-axis_bac[1], axis_bac[0]], dtype=float)

        u = centered @ axis_bac
        v = centered @ norm_bac
        u0, u1 = float(np.percentile(u, 2)), float(np.percentile(u, 98))
        v0, v1 = float(np.percentile(v, 3)), float(np.percentile(v, 97))
        z0, z1 = float(np.percentile(pts[:, 2], 3)), float(np.percentile(pts[:, 2], 97))

        length = u1 - u0
        width = v1 - v0
        depth = max(0.10, z1 - z0)

        if (
            length < 1.20
            or not (beam_priors["width_min"] <= width <= beam_priors["width_max"])
            or not (beam_priors["depth_min"] <= depth <= beam_priors["depth_max"])
        ):
            continue
        if length / max(width, 1e-6) < 2.8:
            continue

        # Verify linear continuity along beam length
        n_ubins = max(4, int(length / 0.25))
        iu = np.clip(((u - u0) / 0.25).astype(int), 0, n_ubins - 1)
        if len(np.unique(iu)) / float(n_ubins) < 0.55:
            continue

        v_mid = 0.5 * (v0 + v1)
        p_s_bac = centroid + axis_bac * u0 + norm_bac * v_mid
        p_e_bac = centroid + axis_bac * u1 + norm_bac * v_mid
        pts_w = _rot2d(np.vstack([p_s_bac, p_e_bac]), dominant_angle)

        b_idx = beam_id_offset + len(beams) + 1
        top_z = round(min(z1, ceiling_z) if z1 <= ceiling_z + 0.05 else z1, 3)
        beams.append({
            "id": f"BEAM_{level_id}_{len(beams)+1:02d}",
            "name": f"Structural Beam {b_idx:02d}",
            "level_id": level_id,
            "level_name": level_name,
            "start": [round(float(pts_w[0][0]), 3), round(float(pts_w[0][1]), 3), top_z],
            "end": [round(float(pts_w[1][0]), 3), round(float(pts_w[1][1]), 3), top_z],
            "width": round(width, 3),
            "depth": round(depth, 3),
            "length": round(length, 3),
            "top_z": top_z,
            "bottom_z": round(top_z - depth, 3),
            "justification": "top",
            "point_count": int(len(pts)),
        })

    return beams


def _segment_spaces(walls, x_min, x_max, y_min, y_max, floor_z, ceiling_z, level_id="Level_00", level_name="00_Ground_Floor", res=0.18, dominant_angle=0.0):
    """
    Segments enclosed architectural rooms (IfcSpace) via BAC-aligned 2D occupancy-grid
    flood fill and traces each room's true rectilinear boundary polygon (not a world AABB).
    """
    if not walls:
        return []

    # Rotate wall endpoints into Building-Aligned Coordinates (BAC) for exact room polygons
    wall_segs_bac = []
    all_pts_bac = []
    for w in walls:
        p_bac = _rot2d(np.vstack([w.start, w.end]), -dominant_angle)
        wall_segs_bac.append((p_bac[0], p_bac[1], w.length))
        all_pts_bac.append(p_bac)
    merged_bac = np.vstack(all_pts_bac)
    bx_min, by_min = float(merged_bac[:, 0].min()), float(merged_bac[:, 1].min())
    bx_max, by_max = float(merged_bac[:, 0].max()), float(merged_bac[:, 1].max())

    nx = max(10, int(math.ceil((bx_max - bx_min) / res)) + 4)
    ny = max(10, int(math.ceil((by_max - by_min) / res)) + 4)
    if nx * ny > 250000:
        return []

    grid = np.zeros((ny, nx), dtype=np.uint8)
    for p0, p1, wlen in wall_segs_bac:
        steps = max(2, int(math.ceil(wlen / (res * 0.5))))
        ts = np.linspace(0.0, 1.0, steps)
        pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        gx = np.clip(((pts[:, 0] - bx_min) / res).astype(int) + 2, 0, nx - 1)
        gy = np.clip(((pts[:, 1] - by_min) / res).astype(int) + 2, 0, ny - 1)
        grid[gy, gx] = 1

    visited = np.zeros_like(grid, dtype=bool)
    q = deque([(0, 0)])
    visited[0, 0] = True
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny_i, nx_i = cy + dy, cx + dx
            if 0 <= ny_i < ny and 0 <= nx_i < nx and not visited[ny_i, nx_i] and grid[ny_i, nx_i] == 0:
                visited[ny_i, nx_i] = True
                q.append((ny_i, nx_i))

    spaces = []
    for y0 in range(ny):
        for x0 in range(nx):
            if grid[y0, x0] == 0 and not visited[y0, x0]:
                comp = []
                cq = deque([(y0, x0)])
                visited[y0, x0] = True
                while cq:
                    cy, cx = cq.popleft()
                    comp.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny_i, nx_i = cy + dy, cx + dx
                        if 0 <= ny_i < ny and 0 <= nx_i < nx and not visited[ny_i, nx_i] and grid[ny_i, nx_i] == 0:
                            visited[ny_i, nx_i] = True
                            cq.append((ny_i, nx_i))
                area = len(comp) * (res ** 2)
                if 2.0 <= area <= 500.0:
                    comp_set = set(comp)
                    edges = {}
                    for cy, cx in comp:
                        if (cy - 1, cx) not in comp_set:
                            edges.setdefault((cx, cy), []).append((cx + 1, cy))
                        if (cy + 1, cx) not in comp_set:
                            edges.setdefault((cx + 1, cy + 1), []).append((cx, cy + 1))
                        if (cy, cx - 1) not in comp_set:
                            edges.setdefault((cx, cy + 1), []).append((cx, cy))
                        if (cy, cx + 1) not in comp_set:
                            edges.setdefault((cx + 1, cy), []).append((cx + 1, cy + 1))

                    best_loop = []
                    used_starts = set()
                    for start_v in list(edges.keys()):
                        if start_v in used_starts:
                            continue
                        loop = [start_v]
                        curr = start_v
                        for _ in range(len(edges) + 2):
                            nxts = edges.get(curr)
                            if not nxts:
                                break
                            nxt = nxts.pop(0)
                            used_starts.add(curr)
                            if nxt == start_v:
                                break
                            loop.append(nxt)
                            curr = nxt
                        if len(loop) > len(best_loop):
                            best_loop = loop

                    if len(best_loop) >= 4:
                        bac_poly = np.array(
                            [[bx_min + (vx - 2) * res, by_min + (vy - 2) * res] for vx, vy in best_loop],
                            dtype=float,
                        )
                        simp_bac = _douglas_peucker(np.vstack([bac_poly, bac_poly[0]]), tol=res * 0.75)[:-1]
                        if len(simp_bac) >= 3:
                            world_poly = _rot2d(simp_bac, dominant_angle)
                            poly_out = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in world_poly]
                        else:
                            poly_out = None
                    else:
                        poly_out = None

                    if poly_out is None:
                        ys = [c[0] for c in comp]
                        xs = [c[1] for c in comp]
                        rect_bac = np.array([
                            [bx_min + (min(xs) - 2) * res, by_min + (min(ys) - 2) * res],
                            [bx_min + (max(xs) - 1) * res, by_min + (min(ys) - 2) * res],
                            [bx_min + (max(xs) - 1) * res, by_min + (max(ys) - 1) * res],
                            [bx_min + (min(xs) - 2) * res, by_min + (max(ys) - 1) * res],
                        ], dtype=float)
                        world_poly = _rot2d(rect_bac, dominant_angle)
                        poly_out = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in world_poly]

                    spaces.append({
                        "id": f"SPACE_{level_id}_{len(spaces)+1:02d}",
                        "name": f"Room {level_id}_{len(spaces)+1:02d}",
                        "level_id": level_id,
                        "level_name": level_name,
                        "area_m2": round(area, 2),
                        "elevation": floor_z,
                        "height": round(ceiling_z - floor_z, 3),
                        "polygon": poly_out,
                    })
    return spaces


def _compute_story_wall_recall(story_xyz, story_normals, walls, columns, floor_z, ceiling_z, tol=0.10):
    """Computes fraction of vertical wall/column scan points explained within `tol` meters of BIM geometry."""
    vmask = (
        (np.abs(story_normals[:, 2]) < 0.22)
        & (story_xyz[:, 2] >= floor_z + 0.35)
        & (story_xyz[:, 2] <= ceiling_z - 0.20)
    )
    pts = story_xyz[vmask, :2]
    if len(pts) == 0:
        return 0.0
    explained = np.zeros(len(pts), dtype=bool)
    for w in walls:
        rel = pts - w.start[None, :]
        u = rel @ w.direction
        perp = np.abs(rel @ w.normal)
        explained |= (u >= -0.05) & (u <= w.length + 0.05) & (perp <= w.thickness * 0.5 + tol)
    for col in columns:
        c = np.array(col["center"], dtype=float)
        r = 0.5 * max(col["width"], col["depth"]) + tol
        explained |= np.linalg.norm(pts - c[None, :], axis=1) <= r
    return round(float(np.mean(explained)), 4)


def extract_custom_elements(
    story_xyz,
    walls,
    columns,
    beams,
    floor_z,
    ceiling_z,
    level_id="Level_00",
    level_name="00_Ground_Floor",
    elem_id_offset=0,
    max_elements=40,
):
    """
    Clusters remaining non-wall, non-column, non-beam interior objects (millwork,
    islands, counters, plumbing/equipment, furniture) via 3D DBSCAN and extracts
    their exact 2D convex-hull footprint polygons + Z-extrusions.
    """
    story_h = ceiling_z - floor_z
    if story_h < 1.2 or len(story_xyz) < 100:
        return []

    # Interior object height band: above floor slab (+0.15m) to below ceiling (-0.35m)
    z = story_xyz[:, 2]
    imask = (z >= floor_z + 0.15) & (z <= ceiling_z - 0.35)
    cand_xyz = story_xyz[imask]
    if len(cand_xyz) < 40:
        return []

    # Exclude points belonging to walls, columns, or beams
    keep = np.ones(len(cand_xyz), dtype=bool)
    xy = cand_xyz[:, :2]
    for w in walls:
        rel = xy - w.start[None, :]
        u = rel @ w.direction
        perp = np.abs(rel @ w.normal)
        keep &= ~((u >= -0.10) & (u <= w.length + 0.10) & (perp <= w.thickness * 0.5 + 0.16))
    for col in columns:
        c = np.array(col["center"], dtype=float)
        r = 0.5 * max(col["width"], col["depth"]) + 0.16
        keep &= np.linalg.norm(xy - c[None, :], axis=1) > r

    rem_xyz = cand_xyz[keep]
    if len(rem_xyz) < 40:
        return []

    # Subsample if very dense so DBSCAN stays fast
    if len(rem_xyz) > 40_000:
        rng = np.random.default_rng(42)
        rem_xyz = rem_xyz[rng.choice(len(rem_xyz), 40_000, replace=False)]

    import open3d as o3d
    from scipy.spatial import ConvexHull

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(rem_xyz)
    labels = np.asarray(pcd.cluster_dbscan(eps=0.18, min_points=35, print_progress=False))
    max_lbl = int(labels.max()) if len(labels) > 0 else -1
    if max_lbl < 0:
        return []

    # Sort clusters by size (largest meaningful interior objects first)
    cluster_ids = sorted(
        range(max_lbl + 1),
        key=lambda l: int(np.count_nonzero(labels == l)),
        reverse=True,
    )

    custom_elements = []
    for lbl in cluster_ids:
        if len(custom_elements) >= max_elements:
            break
        pts = rem_xyz[labels == lbl]
        if len(pts) < 45:
            continue

        z0 = float(np.percentile(pts[:, 2], 3))
        z1 = float(np.percentile(pts[:, 2], 97))
        height = z1 - z0
        if height < 0.30 or height > story_h - 0.10:
            continue

        dx = float(np.percentile(pts[:, 0], 98) - np.percentile(pts[:, 0], 2))
        dy = float(np.percentile(pts[:, 1], 98) - np.percentile(pts[:, 1], 2))
        if max(dx, dy) < 0.35 or max(dx, dy) > 8.0 or min(dx, dy) < 0.18:
            continue

        try:
            hull = ConvexHull(pts[:, :2])
            hull_pts = pts[hull.vertices, :2]
            poly = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in hull_pts]
            area_m2 = float(hull.volume)  # in 2D, ConvexHull.volume is polygon area
        except Exception:
            continue

        if area_m2 < 0.12 or area_m2 > 25.0:
            continue

        # Compute proximity to nearest wall for semantic classification (eliminates IfcBuildingElementProxy)
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        min_wall_dist = float("inf")
        for w in walls:
            rel = np.array([cx, cy]) - w.start
            u_p = float(np.clip(np.dot(rel, w.direction), 0.0, w.length))
            closest = w.start + w.direction * u_p
            d_w = float(np.linalg.norm(np.array([cx, cy]) - closest))
            if d_w < min_wall_dist:
                min_wall_dist = d_w

        # Classify every custom element into a specific IFC4/Revit semantic category (0 Proxy fallbacks)
        base_off = z0 - floor_z
        if base_off <= 0.35 and height >= 1.55 and max(dx, dy) <= 1.25:
            cat, revit_cat = "Columns", "OST_Columns"
        elif base_off <= 0.45 and height <= 1.15 and area_m2 <= 0.85 and min_wall_dist <= 0.55:
            cat, revit_cat = "SanitaryTerminal", "OST_PlumbingFixtures"
        elif base_off <= 0.35 and 0.65 <= height <= 1.25 and max(dx, dy) >= 1.05:
            cat, revit_cat = "Casework", "OST_Casework"
        elif base_off <= 0.40 and height <= 1.35:
            cat, revit_cat = "Furniture", "OST_Furniture"
        else:
            cat, revit_cat = "MechanicalEquipment", "OST_MechanicalEquipment"

        c_idx = elem_id_offset + len(custom_elements) + 1
        custom_elements.append({
            "id": f"CUST_{level_id}_{len(custom_elements)+1:02d}",
            "name": f"AsBuilt {cat} {c_idx:02d}",
            "category": cat,
            "revit_category": revit_cat,
            "level_id": level_id,
            "level_name": level_name,
            "base_z": round(max(floor_z, z0), 3),
            "height": round(height, 3),
            "area_m2": round(area_m2, 3),
            "polygon": poly,
            "point_count": int(len(pts)),
        })

    return custom_elements


def refine_wall_graph_with_camera_rays(walls, story_camera_xy=None, floor_z=0.0, ceiling_z=2.7, max_parallel_gap=0.34):
    """
    Global wall-graph topology refinement:
    1. Merges parallel duplicate/split walls on the same story (within `max_parallel_gap`
       perpendicular distance and >= 55% longitudinal overlap) into a single exact-thickness
       wall while preserving all hosted openings.
    2. Uses consecutive camera trajectory segments (`dist <= 2.8m`) physically crossing through
       a wall interior to carve/verify open walkthrough Doorways where no opening existed yet.
    """
    if not walls:
        return walls

    # 1. Parallel split-wall deduplication (keeps longer wall, widens thickness if double-sided)
    sorted_w = sorted(walls, key=lambda w: w.length, reverse=True)
    merged_flags = [False] * len(sorted_w)
    kept = []
    for i, wi in enumerate(sorted_w):
        if merged_flags[i]:
            continue
        if wi.wall_type == "LowDivider":
            kept.append(wi)
            continue
        for j in range(i + 1, len(sorted_w)):
            if merged_flags[j]:
                continue
            wj = sorted_w[j]
            if wj.wall_type == "LowDivider":
                continue
            if abs(float(np.dot(wi.direction, wj.direction))) < 0.96:
                continue
            # Perpendicular distance between centerlines
            perp_s = abs(float(np.dot(wj.start - wi.start, wi.normal)))
            perp_e = abs(float(np.dot(wj.end - wi.start, wi.normal)))
            perp_d = 0.5 * (perp_s + perp_e)
            if perp_d > max(max_parallel_gap, 0.5 * (wi.thickness + wj.thickness) + 0.14):
                continue
            u0 = float(np.dot(wj.start - wi.start, wi.direction))
            u1 = float(np.dot(wj.end - wi.start, wi.direction))
            lo, hi = min(u0, u1), max(u0, u1)
            ov = min(wi.length, hi) - max(0.0, lo)
            if ov < 0.55 * max(0.2, wj.length):
                continue
            # Merge wj into wi: adopt combined thickness if it spans both faces, transfer unique openings
            comb_thk = float(np.clip(perp_d + 0.5 * (wi.thickness + wj.thickness), wi.thickness, 0.60))
            if comb_thk > wi.thickness and perp_d >= 0.08:
                wi.thickness = round(comb_thk, 3)
            for op in wj.openings:
                op_pt = wj.start + wj.direction * float(op["offset"])
                u_on_i = float(np.dot(op_pt - wi.start, wi.direction))
                if 0.15 <= u_on_i <= wi.length - 0.15:
                    if all(abs(float(ex["offset"]) - u_on_i) > 0.55 for ex in wi.openings):
                        new_op = dict(op)
                        new_op["offset"] = round(u_on_i, 3)
                        wi.openings.append(new_op)
            merged_flags[j] = True
        kept.append(wi)

    # 2. Camera walk-through trajectory doorway verification
    if story_camera_xy is not None and len(story_camera_xy) >= 2:
        pts = np.asarray(story_camera_xy, dtype=float)
        story_h = max(2.0, ceiling_z - floor_z)
        door_h = round(min(2.134, story_h - 0.15), 3)
        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            seg_v = p1 - p0
            seg_len = float(np.linalg.norm(seg_v))
            if seg_len < 0.25 or seg_len > 2.80:
                continue
            for w in kept:
                if w.wall_type == "LowDivider" or w.length < 0.90:
                    continue
                # 2D segment-segment intersection: p0 + t*seg_v = w.start + u*w.direction
                det = float(seg_v[0] * (-w.direction[1]) - seg_v[1] * (-w.direction[0]))
                if abs(det) < 1e-6:
                    continue
                rhs = w.start - p0
                t = float((rhs[0] * (-w.direction[1]) - rhs[1] * (-w.direction[0])) / det)
                u = float((seg_v[0] * rhs[1] - seg_v[1] * rhs[0]) / det)
                if 0.08 <= t <= 0.92 and 0.35 <= u <= w.length - 0.35:
                    if all(abs(float(ex["offset"]) - u) > 0.65 for ex in w.openings):
                        op_idx = len(w.openings) + 1
                        w.add_opening(
                            opening_id=f"OP_{w.wall_id}_T{op_idx}",
                            name=f"Trajectory Door {w.wall_id}_{op_idx}",
                            offset_from_start=round(u, 3),
                            width=0.914,
                            height=door_h,
                            sill_z=floor_z,
                            opening_type="Door",
                        )
                        w.openings[-1]["source"] = "camera_trajectory"

    return kept


class SpatialBIMExtractor:
    def __init__(self, target_lod=300, voxel_size=0.05, exact_as_built=True, seg_backend="auto"):
        self.target_lod = target_lod
        self.voxel_size = float(voxel_size)
        self.exact_as_built = bool(exact_as_built)
        self.segmenter = PretrainedSegmenter(backend=seg_backend)

    def extract_from_pointcloud(self, cloud_data, site_name="Site", navvis_index=None, pano_views_with_dets=None):
        """
        cloud_data: dict with 'xyz' (N, 3), optional 'normals' (N, 3), optional 'rgb' (N, 3)
        navvis_index: optional unified NavVis or E57 pose index dict (site_floors + 6-DoF/footprint poses)
        pano_views_with_dets: optional list of (CalibratedPanoView, detections) for tri-modal wall opening fusion
        Returns a structured multi-story BIM manifest with Levels, Slabs, Ceilings, Walls,
        Structural Columns, Structural Beams, Doors, Windows, Spaces, and QA metrics.
        """
        xyz_raw = np.asarray(cloud_data["xyz"], dtype=float)
        nor_raw = cloud_data.get("normals")
        if nor_raw is not None:
            nor_raw = np.asarray(nor_raw, dtype=float)

        if len(xyz_raw) > 5000:
            if nor_raw is not None and len(nor_raw) == len(xyz_raw):
                xyz, normals = voxel_downsample(xyz_raw, self.voxel_size, normals=nor_raw)
            else:
                xyz = voxel_downsample(xyz_raw, self.voxel_size)
                normals = None
        else:
            xyz, normals = xyz_raw, nor_raw

        scanner_positions = cloud_data.get("scanner_positions")
        has_scanner_orientation = bool(
            (nor_raw is not None and len(nor_raw) == len(xyz_raw))
            or (navvis_index and navvis_index.get("panos"))
            or (scanner_positions and len(scanner_positions) > 0)
        )
        normals = ensure_oriented_normals(
            xyz, normals=normals, navvis_index=navvis_index, scanner_positions=scanner_positions
        )
        dominant_angle = estimate_dominant_axis_from_normals(normals)
        stories = detect_building_stories(xyz, normals=normals, navvis_index=navvis_index)

        z_vals = xyz[:, 2]
        z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
        x_min, x_max = float(np.min(xyz[:, 0])), float(np.max(xyz[:, 0]))
        y_min, y_max = float(np.min(xyz[:, 1])), float(np.max(xyz[:, 1]))

        nv_pts = []
        if navvis_index and navvis_index.get("panos"):
            for p in navvis_index["panos"]:
                fp = p.get("footprint_pose") or p.get("global_pose")
                if fp and len(fp) >= 3:
                    nv_pts.append(fp)
        nv_pts = np.array(nv_pts, dtype=float) if nv_pts else np.empty((0, 3), dtype=float)

        levels = []
        slabs = []
        ceilings = []
        wall_dicts = []
        columns = []
        beams = []
        mep_runs = []
        mep_fittings = []
        custom_elements = []
        casework = []
        plumbing_fixtures = []
        doors = []
        windows = []
        spaces = []
        qa_metrics = {}

        for st in stories:
            lvl_id = st["id"]
            lvl_name = st["name"]
            floor_z = st["floor_z"]
            ceiling_z = st["ceiling_z"]
            next_floor_z = st["next_floor_z"]
            levels.append({"id": lvl_id, "name": lvl_name, "elevation": floor_z})

            story_nv_xy = None
            if len(nv_pts) > 0:
                in_st = nv_pts[(nv_pts[:, 2] >= floor_z - 0.5) & (nv_pts[:, 2] <= ceiling_z + 0.5)]
                if len(in_st) > 0:
                    story_nv_xy = in_st[:, :2]

            # 1. Floor Slab polygons from upward-facing horizontal normals
            f_mask = (z_vals >= floor_z - 0.14) & (z_vals <= floor_z + 0.14) & (normals[:, 2] > 0.75)
            if np.count_nonzero(f_mask) < 30:
                f_mask = (z_vals >= floor_z - 0.14) & (z_vals <= floor_z + 0.14)
            floor_slice = xyz[f_mask]
            floor_polys = extract_horizontal_polygons_bac(
                floor_slice[:, :2], dominant_angle, cell_size=0.35, min_area_m2=8.0, navvis_xy_world=story_nv_xy
            )
            if not floor_polys and len(floor_slice) >= 20:
                fx0, fx1 = float(np.percentile(floor_slice[:, 0], 1)), float(np.percentile(floor_slice[:, 0], 99))
                fy0, fy1 = float(np.percentile(floor_slice[:, 1], 1)), float(np.percentile(floor_slice[:, 1], 99))
                floor_polys = [[[round(fx0, 3), round(fy0, 3)], [round(fx1, 3), round(fy0, 3)], [round(fx1, 3), round(fy1, 3)], [round(fx0, 3), round(fy1, 3)]]]

            for p_idx, poly in enumerate(floor_polys):
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                slabs.append({
                    "id": f"Floor_{lvl_id}_{p_idx+1:02d}",
                    "name": f"Floor Slab {lvl_name} ({p_idx+1})",
                    "type": "InteriorFloor",
                    "level_id": lvl_id,
                    "level_name": lvl_name,
                    "x_min": min(xs), "x_max": max(xs),
                    "y_min": min(ys), "y_max": max(ys),
                    "polygon": poly,
                    "elevation_top": floor_z,
                    "thickness": 0.15,
                })

            # 2. Ceiling polygons from downward-facing horizontal normals
            c_mask = (z_vals >= ceiling_z - 0.15) & (z_vals <= ceiling_z + 0.15) & (normals[:, 2] < -0.75)
            if np.count_nonzero(c_mask) < 30:
                c_mask = (z_vals >= ceiling_z - 0.15) & (z_vals <= ceiling_z + 0.15)
            ceil_slice = xyz[c_mask]
            ceil_polys = extract_horizontal_polygons_bac(
                ceil_slice[:, :2], dominant_angle, cell_size=0.35, min_area_m2=8.0, navvis_xy_world=story_nv_xy
            )
            if not ceil_polys and len(ceil_slice) >= 20:
                cx0, cx1 = float(np.percentile(ceil_slice[:, 0], 1)), float(np.percentile(ceil_slice[:, 0], 99))
                cy0, cy1 = float(np.percentile(ceil_slice[:, 1], 1)), float(np.percentile(ceil_slice[:, 1], 99))
                ceil_polys = [[[round(cx0, 3), round(cy0, 3)], [round(cx1, 3), round(cy0, 3)], [round(cx1, 3), round(cy1, 3)], [round(cx0, 3), round(cy1, 3)]]]

            for p_idx, poly in enumerate(ceil_polys):
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                ceilings.append({
                    "id": f"Ceiling_{lvl_id}_{p_idx+1:02d}",
                    "name": f"Ceiling {lvl_name} ({p_idx+1})",
                    "type": "SuspendedCeiling",
                    "level_id": lvl_id,
                    "level_name": lvl_name,
                    "x_min": min(xs), "x_max": max(xs),
                    "y_min": min(ys), "y_max": max(ys),
                    "polygon": poly,
                    "elevation": ceiling_z,
                    "thickness": 0.04,
                })

            # Slice points belonging to this story (floor to next floor plenum)
            st_mask = (z_vals >= floor_z - 0.05) & (z_vals <= next_floor_z + 0.05)
            st_xyz = xyz[st_mask]
            st_nor = normals[st_mask]

            # 3. 3D Planar Patch Wall Extraction + Collinear Doorway Merging + Window/Door Pass + Corner Closure
            walls = extract_planar_walls(
                st_xyz, st_nor,
                floor_z=floor_z,
                ceiling_z=ceiling_z,
                dominant_angle=dominant_angle,
                level_id=lvl_id,
                level_name=lvl_name,
                wall_id_offset=len(wall_dicts),
                exact_as_built=self.exact_as_built,
                segmenter=self.segmenter,
                scanner_oriented_normals=has_scanner_orientation,
                slab_polygons=floor_polys,
            )
            walls = merge_collinear_walls_and_extract_doors(
                walls, st_xyz, floor_z, ceiling_z, exact_as_built=self.exact_as_built
            )
            walls = bridge_corner_doorways(
                walls, st_xyz, st_nor, floor_z, ceiling_z, exact_as_built=self.exact_as_built
            )
            # Re-run 2D opening detection on merged walls so newly continuous walls get window/door checks
            for w in walls:
                if w.wall_type != "LowDivider":
                    _detect_wall_openings_2d(w, st_xyz, floor_z, ceiling_z)
            walls = extend_wall_endpoints_for_closure(walls, max_extension=0.65)
            walls = refine_wall_graph_with_camera_rays(
                walls, story_camera_xy=story_nv_xy, floor_z=floor_z, ceiling_z=ceiling_z
            )
            vision_stats = None
            if pano_views_with_dets:
                try:
                    from core.pano_vision_fusion import fuse_pano_detections_to_walls
                    vision_stats = fuse_pano_detections_to_walls(
                        walls, pano_views_with_dets, floor_z=floor_z, ceiling_z=ceiling_z
                    )
                except Exception as exc:
                    vision_stats = {"error": str(exc)}
            joins = mitre_wall_network(walls)

            for w in walls:
                j_s, j_e = joins.get(w.wall_id, (None, None))
                w_dict = w.to_dict(join_start=j_s, join_end=j_e)
                w_dict["level_id"] = lvl_id
                w_dict["level_name"] = lvl_name
                w_dict["surface_support"] = getattr(w, "surface_support", 1.0)
                w_dict["double_sided"] = getattr(w, "double_sided", True)
                w_dict["residuals"] = w.compute_point_residuals(st_xyz)
                wall_dicts.append(w_dict)

                for op in w.openings:
                    loc_2d = w.start + w.direction * op["offset"]
                    op_entry = {
                        "id": op["id"],
                        "name": op["name"],
                        "host": w.wall_id,
                        "level_id": lvl_id,
                        "level_name": lvl_name,
                        "type": op["type"],
                        "offset": op["offset"],
                        "width": op["width"],
                        "height": op["height"],
                        "sill_z": op["sill_z"],
                        "pos": [round(float(loc_2d[0]), 3), round(float(loc_2d[1]), 3), round(op["sill_z"], 3)],
                    }
                    for meta_k in ("source", "vision_verified", "vision_views", "vision_conf", "mullion_bays", "mullion_spacing_m", "subtype"):
                        if meta_k in op:
                            op_entry[meta_k] = op[meta_k]
                    target_list = windows if op["type"] == "Window" else doors
                    # Cross-wall 3D deduplication on the same story (prevents double openings on parallel split walls)
                    dup_idx = None
                    for prev_i, prev_op in enumerate(target_list):
                        if prev_op.get("level_id") != lvl_id:
                            continue
                        dx_p = op_entry["pos"][0] - prev_op["pos"][0]
                        dy_p = op_entry["pos"][1] - prev_op["pos"][1]
                        if (dx_p * dx_p + dy_p * dy_p) <= (0.55 ** 2) and abs(op_entry["sill_z"] - prev_op["sill_z"]) <= 1.0:
                            dup_idx = prev_i
                            break
                    if dup_idx is not None:
                        prev_op = target_list[dup_idx]
                        new_score = (1 if op_entry.get("vision_verified") else 0, float(op_entry.get("vision_conf", 0.0)))
                        old_score = (1 if prev_op.get("vision_verified") else 0, float(prev_op.get("vision_conf", 0.0)))
                        if new_score > old_score:
                            target_list[dup_idx] = op_entry
                    else:
                        target_list.append(op_entry)

            # 4. PRIORITY: Structural Columns (IfcColumn)
            st_cols = extract_structural_columns(
                st_xyz, st_nor, walls,
                floor_z=floor_z,
                ceiling_z=ceiling_z,
                dominant_angle=dominant_angle,
                level_id=lvl_id,
                level_name=lvl_name,
                col_id_offset=len(columns),
            )
            columns.extend(st_cols)

            # 5. PRIORITY: Structural Beams (IfcBeam)
            st_beams = extract_structural_beams(
                st_xyz, st_nor, walls, st_cols,
                floor_z=floor_z,
                ceiling_z=ceiling_z,
                next_floor_z=next_floor_z,
                dominant_angle=dominant_angle,
                level_id=lvl_id,
                level_name=lvl_name,
                beam_id_offset=len(beams),
            )
            beams.extend(st_beams)

            # 5a. Overhead/Plenum MEP Duct & Pipe Runs + Fittings (calibrated by 40k+ MEP priors)
            st_mep_runs, st_mep_fits = extract_mep_runs(
                st_xyz, st_nor, walls, st_cols, st_beams,
                floor_z=floor_z,
                ceiling_z=ceiling_z,
                next_floor_z=next_floor_z,
                dominant_angle=dominant_angle,
                level_id=lvl_id,
                level_name=lvl_name,
                run_id_offset=len(mep_runs),
                exact_as_built=self.exact_as_built,
            )
            mep_runs.extend(st_mep_runs)
            mep_fittings.extend(st_mep_fits)

            # 5b. Non-Wall Interior Custom Elements (Casework, Furniture, Equipment)
            st_custom = extract_custom_elements(
                st_xyz, walls, st_cols, st_beams,
                floor_z=floor_z,
                ceiling_z=ceiling_z,
                level_id=lvl_id,
                level_name=lvl_name,
                elem_id_offset=len(custom_elements),
            )
            custom_elements.extend(st_custom)

            # 5c. Depth-Backprojected 3D Vision Casework & Plumbing Fixtures (from NavVis .nvr 24-bit depth maps)
            if pano_views_with_dets:
                try:
                    from core.pano_vision_fusion import (
                        extract_casework_from_pano_detections,
                        extract_plumbing_from_pano_detections,
                    )
                    st_cw = extract_casework_from_pano_detections(
                        pano_views_with_dets,
                        floor_z=floor_z,
                        ceiling_z=ceiling_z,
                        dominant_angle=dominant_angle,
                        level_id=lvl_id,
                        level_name=lvl_name,
                        casework_id_offset=len(casework),
                    )
                    casework.extend(st_cw)
                    st_plm = extract_plumbing_from_pano_detections(
                        pano_views_with_dets,
                        floor_z=floor_z,
                        ceiling_z=ceiling_z,
                        dominant_angle=dominant_angle,
                        level_id=lvl_id,
                        level_name=lvl_name,
                        fixture_id_offset=len(plumbing_fixtures),
                    )
                    plumbing_fixtures.extend(st_plm)
                except Exception:
                    pass

            # 6. Enclosed Room Segmentation (full-height walls only, excluding half-height parapets)
            full_walls = [w for w in walls if w.wall_type != "LowDivider"]
            if full_walls:
                wx_min = min(min(w.start[0], w.end[0]) for w in full_walls)
                wx_max = max(max(w.start[0], w.end[0]) for w in full_walls)
                wy_min = min(min(w.start[1], w.end[1]) for w in full_walls)
                wy_max = max(max(w.start[1], w.end[1]) for w in full_walls)
                spaces.extend(_segment_spaces(full_walls, wx_min, wx_max, wy_min, wy_max, floor_z, ceiling_z, level_id=lvl_id, level_name=lvl_name, dominant_angle=dominant_angle))

            # 7. Per-story QA recall
            recall = _compute_story_wall_recall(st_xyz, st_nor, walls, st_cols, floor_z, ceiling_z)
            qa_metrics[lvl_name] = {
                "floor_z": floor_z,
                "ceiling_z": ceiling_z,
                "walls": len(walls),
                "columns": len(st_cols),
                "beams": len(st_beams),
                "doors": sum(1 for d in doors if d["level_id"] == lvl_id),
                "windows": sum(1 for wi in windows if wi["level_id"] == lvl_id),
                "wall_cloud_recall_10cm": recall,
                "mean_surface_support": round(float(np.mean([getattr(w, "surface_support", 1.0) for w in walls])), 3) if walls else 0.0,
            }
            if vision_stats:
                qa_metrics[lvl_name]["vision_fusion"] = vision_stats

        if len(stories) == 1:
            levels.append({"id": "Level_01", "name": "01_Ceiling_Level", "elevation": stories[0]["ceiling_z"]})
        elif len(stories) > 1:
            levels.append({"id": f"Level_{len(stories):02d}", "name": "Roof_Ceiling_Level", "elevation": stories[-1]["ceiling_z"]})

        manifest = {
            "project": f"{site_name} Scan-to-BIM Model",
            "target_lod": self.target_lod,
            "exact_as_built": self.exact_as_built,
            "segmentation_backend": self.segmenter.active_backend,
            "dominant_orientation_deg": round(float(np.degrees(dominant_angle)), 2),
            "bounds": {
                "x": [round(x_min, 3), round(x_max, 3)],
                "y": [round(y_min, 3), round(y_max, 3)],
                "z": [round(z_min, 3), round(z_max, 3)],
            },
            "levels": levels,
            "slabs": slabs,
            "ceilings": ceilings,
            "walls": wall_dicts,
            "columns": columns,
            "beams": beams,
            "mep_runs": mep_runs,
            "mep_fittings": mep_fittings,
            "custom_elements": custom_elements,
            "doors": doors,
            "windows": windows,
            "spaces": spaces,
            "qa_metrics": qa_metrics,
            "plumbing_fixtures": plumbing_fixtures,
            "casework": casework,
        }

        return manifest
