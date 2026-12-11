# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Ground-Truth IFC Corpus Ingestion & Architectural Prior Learner
Ingests real Revit/IFC ground-truth BIM models to extract empirical distributions for:
- Wall thicknesses (exterior vs interior) & wall heights
- Door widths & heights
- Window widths, heights, and sill heights
- Structural column & beam cross-section dimensions
- Floor slab thicknesses & story-to-story elevations

Outputs `data/learned_priors_corpus.json`, automatically consumed by
`core/learned_architectural_priors.py`, `core/walls_engine.py`, and `core/spatial_extractor.py`.
"""

import argparse
import datetime
import json
import math
import os
import sys
import numpy as np
import ifcopenshell
import ifcopenshell.util.element
import ifcopenshell.util.placement
import ifcopenshell.util.unit

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
DEFAULT_OUT = os.path.join(REPO_ROOT, "data", "learned_priors_corpus.json")
DEFAULT_INVENTORY = os.path.join(REPO_ROOT, "data", "project_archive_inventory.json")


def _extract_profile_dims(elem, scale):
    """Extracts (dim_a, dim_b, depth) in meters from IfcExtrudedAreaSolid representations."""
    rep = getattr(elem, "Representation", None)
    if not rep:
        return None
    for sr in getattr(rep, "Representations", []) or []:
        for item in getattr(sr, "Items", []) or []:
            if item.is_a("IfcExtrudedAreaSolid"):
                depth = float(item.Depth) * scale
                prof = item.SweptArea
                if prof.is_a("IfcRectangleProfileDef"):
                    return (float(prof.XDim) * scale, float(prof.YDim) * scale, depth)
                if prof.is_a("IfcCircleProfileDef"):
                    d = 2.0 * float(prof.Radius) * scale
                    return (d, d, depth)
                if prof.is_a("IfcIShapeProfileDef"):
                    return (float(prof.OverallWidth) * scale, float(prof.OverallDepth) * scale, depth)
                if prof.is_a("IfcArbitraryClosedProfileDef"):
                    curve = getattr(prof, "OuterCurve", None)
                    if curve and curve.is_a("IfcPolyline") and getattr(curve, "Points", None):
                        pts = np.array([[float(c) * scale for c in p.Coordinates[:2]] for p in curve.Points], dtype=float)
                        if len(pts) >= 3:
                            span = pts.max(axis=0) - pts.min(axis=0)
                            return (float(span[0]), float(span[1]), depth)
    return None


def _extract_wall_thickness_and_height(wall, scale):
    """Returns (thickness_m, height_m, is_external) for an IfcWall/IfcWallStandardCase."""
    thk = None
    height = None
    is_ext = None

    # 1. Check Pset_WallCommon & BaseQuantities
    try:
        psets = ifcopenshell.util.element.get_psets(wall)
        wc = psets.get("Pset_WallCommon") or {}
        if "IsExternal" in wc and wc["IsExternal"] is not None:
            is_ext = bool(wc["IsExternal"])
        for qname in ("Qto_WallBaseQuantities", "BaseQuantities"):
            q = psets.get(qname) or {}
            if thk is None and q.get("Width"):
                thk = float(q["Width"]) * scale
            if height is None and q.get("Height"):
                height = float(q["Height"]) * scale
    except Exception:
        pass

    # 2. Check material layer set thickness (most reliable in Revit IFC exports)
    if thk is None:
        try:
            mat = ifcopenshell.util.element.get_material(wall)
            if mat is not None:
                layer_set = getattr(mat, "ForLayerSet", None) or (mat if mat.is_a("IfcMaterialLayerSet") else None)
                if layer_set and getattr(layer_set, "MaterialLayers", None):
                    total = sum(float(l.LayerThickness) * scale for l in layer_set.MaterialLayers if l.LayerThickness)
                    if 0.04 <= total <= 1.20:
                        thk = total
        except Exception:
            pass

    # 3. Fallback to ExtrudedAreaSolid footprint
    dims = _extract_profile_dims(wall, scale)
    if dims is not None:
        dx, dy, dz = dims
        if thk is None:
            cand = min(dx, dy)
            if 0.04 <= cand <= 1.20:
                thk = cand
        if height is None and 0.3 <= dz <= 12.0:
            height = dz

    # Heuristic fallback for IsExternal from Type/Name
    if is_ext is None:
        label = f"{getattr(wall, 'Name', '') or ''} {getattr(wall, 'ObjectType', '') or ''}".lower()
        if any(k in label for k in ("exterior", "ext ", "ext_", "demising", "facade", "masonry", "cmu", "brick")):
            is_ext = True
        elif any(k in label for k in ("interior", "int ", "int_", "partition", "stud", "gwb", "furring")):
            is_ext = False

    if thk is not None and not (0.04 <= thk <= 1.00):
        thk = None
    if height is not None and not (0.40 <= height <= 10.0):
        height = None
    return thk, height, is_ext


def _find_modes(values, bin_width=0.012, min_separation=0.025, top_k=8):
    """Finds prominent modes in a 1D metric distribution."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < 3:
        return [round(float(v), 3) for v in sorted(set(np.round(arr, 3)))]
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax - vmin < bin_width:
        return [round(float(np.median(arr)), 3)]
    bins = max(5, int(math.ceil((vmax - vmin) / bin_width)))
    hist, edges = np.histogram(arr, bins=bins, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    modes = []
    for idx in np.argsort(hist)[::-1]:
        if hist[idx] < max(2, int(0.02 * len(arr))):
            break
        c = float(centers[idx])
        if all(abs(c - m) >= min_separation for m in modes):
            near = arr[np.abs(arr - c) <= bin_width]
            modes.append(round(float(np.median(near)) if len(near) else c, 3))
        if len(modes) >= top_k:
            break
    return sorted(modes)


def _summarize(values, bin_width=0.015, min_sep=0.03, top_k=8):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return {"count": 0}
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(np.max(arr)), 3),
        "modes": _find_modes(arr, bin_width=bin_width, min_separation=min_sep, top_k=top_k),
    }


def extract_ifc_stats(ifc_path):
    """Extracts raw metric architectural element dimensions from one ground-truth IFC file."""
    model = ifcopenshell.open(ifc_path)
    scale = float(ifcopenshell.util.unit.calculate_unit_scale(model))

    wall_thk_all, wall_thk_ext, wall_thk_int, wall_heights = [], [], [], []
    door_w, door_h = [], []
    win_w, win_h, win_sill = [], [], []
    col_dims, beam_w, beam_d, slab_thk, story_gaps = [], [], [], [], []

    # Storey elevations
    elevs = sorted(set(
        round(float(s.Elevation) * scale, 3)
        for s in model.by_type("IfcBuildingStorey")
        if s.Elevation is not None
    ))
    for i in range(len(elevs) - 1):
        dz = elevs[i + 1] - elevs[i]
        if 2.1 <= dz <= 6.5:
            story_gaps.append(dz)

    # Walls
    seen_walls = set()
    for w in model.by_type("IfcWall"):
        if w.id() in seen_walls:
            continue
        seen_walls.add(w.id())
        thk, h, is_ext = _extract_wall_thickness_and_height(w, scale)
        if thk is not None:
            wall_thk_all.append(thk)
            if is_ext is True:
                wall_thk_ext.append(thk)
            elif is_ext is False:
                wall_thk_int.append(thk)
        if h is not None:
            wall_heights.append(h)

    # Doors
    for d in model.by_type("IfcDoor"):
        ow = getattr(d, "OverallWidth", None)
        oh = getattr(d, "OverallHeight", None)
        if ow and 0.45 <= float(ow) * scale <= 3.2:
            door_w.append(float(ow) * scale)
        if oh and 1.70 <= float(oh) * scale <= 3.5:
            door_h.append(float(oh) * scale)

    # Windows
    for wi in model.by_type("IfcWindow"):
        ow = getattr(wi, "OverallWidth", None)
        oh = getattr(wi, "OverallHeight", None)
        if ow and 0.30 <= float(ow) * scale <= 5.0:
            win_w.append(float(ow) * scale)
        if oh and 0.30 <= float(oh) * scale <= 4.0:
            win_h.append(float(oh) * scale)
        try:
            mat = ifcopenshell.util.placement.get_local_placement(wi.ObjectPlacement)
            wz = float(mat[2, 3]) * scale
            storey = ifcopenshell.util.element.get_container(wi)
            if storey and storey.is_a("IfcBuildingStorey") and storey.Elevation is not None:
                sill = wz - float(storey.Elevation) * scale
                if 0.0 <= sill <= 2.2:
                    win_sill.append(sill)
        except Exception:
            pass

    # Columns
    for c in model.by_type("IfcColumn"):
        dims = _extract_profile_dims(c, scale)
        if dims is not None:
            a, b, _ = dims
            if 0.08 <= min(a, b) and max(a, b) <= 1.8:
                col_dims.append(min(a, b))
                col_dims.append(max(a, b))

    # Beams
    for b in model.by_type("IfcBeam"):
        dims = _extract_profile_dims(b, scale)
        if dims is not None:
            x, y, _ = dims
            w_m, d_m = min(x, y), max(x, y)
            if 0.05 <= w_m <= 1.0 and 0.08 <= d_m <= 1.5:
                beam_w.append(w_m)
                beam_d.append(d_m)

    # Slabs
    for s in model.by_type("IfcSlab"):
        dims = _extract_profile_dims(s, scale)
        if dims is not None:
            _, _, dz = dims
            if 0.04 <= dz <= 0.80:
                slab_thk.append(dz)

    # MEP Ducts & Pipes (for runs_engine priors)
    duct_dims, pipe_dims = [], []
    for cls_name, bucket in (("IfcDuctSegment", duct_dims), ("IfcFlowSegment", duct_dims), ("IfcPipeSegment", pipe_dims)):
        try:
            for seg in model.by_type(cls_name):
                dims = _extract_profile_dims(seg, scale)
                if dims is not None:
                    a, b, _ = dims
                    d_min, d_max = min(a, b), max(a, b)
                    if 0.015 <= d_min and d_max <= 1.50:
                        bucket.append(round(d_max, 3))
        except Exception:
            pass

    return {
        "file": os.path.basename(ifc_path),
        "path": os.path.abspath(ifc_path),
        "schema": model.schema,
        "unit_scale_to_m": round(scale, 6),
        "counts": {
            "walls": len(seen_walls),
            "doors": len(model.by_type("IfcDoor")),
            "windows": len(model.by_type("IfcWindow")),
            "columns": len(model.by_type("IfcColumn")),
            "beams": len(model.by_type("IfcBeam")),
            "slabs": len(model.by_type("IfcSlab")),
            "mep_segments": len(duct_dims) + len(pipe_dims),
        },
        "raw": {
            "wall_thickness_all": wall_thk_all,
            "wall_thickness_ext": wall_thk_ext,
            "wall_thickness_int": wall_thk_int,
            "wall_height": wall_heights,
            "door_width": door_w,
            "door_height": door_h,
            "window_width": win_w,
            "window_height": win_h,
            "window_sill": win_sill,
            "column_dim": col_dims,
            "beam_width": beam_w,
            "beam_depth": beam_d,
            "slab_thickness": slab_thk,
            "story_height": story_gaps,
            "mep_duct_dim": duct_dims,
            "mep_pipe_dim": pipe_dims,
        },
    }


def extract_rvt_json_stats(json_path):
    """Extracts raw metric architectural/structural/MEP dimensions from an `*_rvt_gt.json` file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    wall_thk_all, wall_thk_ext, wall_thk_int, wall_heights = [], [], [], []
    for w in data.get("walls", []):
        thk = w.get("thickness")
        if thk and 0.04 <= float(thk) <= 1.00:
            wall_thk_all.append(float(thk))
            if w.get("is_external") is True:
                wall_thk_ext.append(float(thk))
            elif w.get("is_external") is False:
                wall_thk_int.append(float(thk))
        h = w.get("height")
        if h and 0.40 <= float(h) <= 10.0:
            wall_heights.append(float(h))

    door_w, door_h = [], []
    for d in data.get("doors", []):
        if d.get("width") and 0.45 <= float(d["width"]) <= 3.2:
            door_w.append(float(d["width"]))
        if d.get("height") and 1.70 <= float(d["height"]) <= 3.5:
            door_h.append(float(d["height"]))

    win_w, win_h, win_sill = [], [], []
    for wi in data.get("windows", []):
        if wi.get("width") and 0.30 <= float(wi["width"]) <= 5.0:
            win_w.append(float(wi["width"]))
        if wi.get("height") and 0.30 <= float(wi["height"]) <= 4.0:
            win_h.append(float(wi["height"]))
        if wi.get("sill_m") is not None and 0.0 <= float(wi["sill_m"]) <= 2.2:
            win_sill.append(float(wi["sill_m"]))

    col_dims = []
    for c in data.get("columns", []):
        w, d = c.get("width"), c.get("depth")
        if w and d and 0.08 <= min(float(w), float(d)) and max(float(w), float(d)) <= 1.8:
            col_dims.extend([float(w), float(d)])

    beam_w, beam_d = [], []
    for b in data.get("beams", []):
        w, d = b.get("width"), b.get("depth")
        if w and d and 0.05 <= float(w) <= 1.0 and 0.08 <= float(d) <= 1.5:
            beam_w.append(float(w))
            beam_d.append(float(d))

    slab_thk = [
        float(s["thickness"])
        for s in data.get("floors", [])
        if s.get("thickness") and 0.04 <= float(s["thickness"]) <= 0.80
    ]

    elevs = sorted(set(round(float(lv["elevation"]), 3) for lv in data.get("levels", []) if lv.get("elevation") is not None))
    story_gaps = [elevs[i + 1] - elevs[i] for i in range(len(elevs) - 1) if 2.1 <= (elevs[i + 1] - elevs[i]) <= 6.5]

    duct_dims = []
    for du in data.get("ducts", []):
        cand = max(float(du.get("width") or 0.0), float(du.get("height") or 0.0), float(du.get("diameter") or 0.0))
        if 0.05 <= cand <= 1.50:
            duct_dims.append(cand)

    pipe_dims = []
    for pi in data.get("pipes", []):
        cand = float(pi.get("diameter") or 0.0)
        if 0.015 <= cand <= 0.80:
            pipe_dims.append(cand)

    return {
        "file": os.path.basename(json_path),
        "path": os.path.abspath(json_path),
        "schema": "RVT_GT_JSON",
        "unit_scale_to_m": 1.0,
        "counts": {
            "walls": len(data.get("walls", [])),
            "doors": len(data.get("doors", [])),
            "windows": len(data.get("windows", [])),
            "columns": len(data.get("columns", [])),
            "beams": len(data.get("beams", [])),
            "slabs": len(data.get("floors", [])),
            "mep_segments": len(duct_dims) + len(pipe_dims),
        },
        "raw": {
            "wall_thickness_all": wall_thk_all,
            "wall_thickness_ext": wall_thk_ext,
            "wall_thickness_int": wall_thk_int,
            "wall_height": wall_heights,
            "door_width": door_w,
            "door_height": door_h,
            "window_width": win_w,
            "window_height": win_h,
            "window_sill": win_sill,
            "column_dim": col_dims,
            "beam_width": beam_w,
            "beam_depth": beam_d,
            "slab_thickness": slab_thk,
            "story_height": story_gaps,
            "mep_duct_dim": duct_dims,
            "mep_pipe_dim": pipe_dims,
        },
    }


def _merge_distribution(old_dist, new_vals, bin_width=0.015, min_sep=0.025, top_k=8):
    """Statistically merges an existing summarized distribution with new raw metric samples."""
    new_arr = np.asarray(new_vals, dtype=float)
    n1 = int((old_dist or {}).get("count", 0))
    n2 = int(len(new_arr))
    if n1 == 0:
        return _summarize(new_vals, bin_width=bin_width, min_sep=min_sep, top_k=top_k)
    if n2 == 0:
        return dict(old_dist)

    # Reconstruct n1 quantile-faithful samples from old_dist inverse CDF to merge p10/median/p90 accurately
    qs = np.linspace(0.0, 1.0, max(n1, 2))
    knots_q = [0.0, 0.10, 0.50, 0.90, 1.0]
    knots_v = [
        float(old_dist["min"]),
        float(old_dist["p10"]),
        float(old_dist["median"]),
        float(old_dist["p90"]),
        float(old_dist["max"]),
    ]
    old_synth = np.interp(qs, knots_q, knots_v)
    merged = np.concatenate([old_synth, new_arr])

    # Preserve both existing and new architectural modes, merging clusters closer than min_sep
    new_modes = _find_modes(new_arr, bin_width=bin_width, min_separation=min_sep, top_k=top_k)
    cand_modes = [(m, n1) for m in (old_dist.get("modes") or [])] + [(m, n2) for m in new_modes]
    cand_modes.sort(key=lambda x: x[1], reverse=True)
    merged_modes = []
    for m, _w in cand_modes:
        if all(abs(m - ex) >= min_sep for ex in merged_modes):
            merged_modes.append(round(float(m), 3))
        if len(merged_modes) >= top_k:
            break

    exact_mean = (n1 * float(old_dist["mean"]) + float(np.sum(new_arr))) / float(n1 + n2)
    return {
        "count": n1 + n2,
        "min": round(min(float(old_dist["min"]), float(np.min(new_arr))), 3),
        "p10": round(float(np.percentile(merged, 10)), 3),
        "median": round(float(np.median(merged)), 3),
        "mean": round(exact_mean, 3),
        "p90": round(float(np.percentile(merged, 90)), 3),
        "max": round(max(float(old_dist["max"]), float(np.max(new_arr))), 3),
        "modes": sorted(merged_modes),
    }


def ingest_ifc_corpus(
    ifc_paths,
    out_json=DEFAULT_OUT,
    free_space=False,
    rvt_json_paths=None,
    raw_cache_path=None,
    merge_existing=False,
):
    """Ingests multiple ground-truth IFC and/or extracted RVT GT JSON files into learned priors.
    If `merge_existing=True` and `out_json` exists, merges new models into the existing corpus
    without re-hydrating previously ingested cloud IFC files.
    """
    from scripts.process_scan_bundle import _ensure_file_hydrated, free_cloud_cache

    keys = (
        "wall_thickness_all", "wall_thickness_ext", "wall_thickness_int", "wall_height",
        "door_width", "door_height", "window_width", "window_height", "window_sill",
        "column_dim", "beam_width", "beam_depth", "slab_thickness", "story_height",
        "mep_duct_dim", "mep_pipe_dim",
    )

    existing_corpus = None
    existing_files = set()
    if merge_existing and os.path.isfile(out_json):
        with open(out_json, "r", encoding="utf-8") as ef:
            existing_corpus = json.load(ef)
        existing_files = {p.get("file") for p in existing_corpus.get("projects", []) if p.get("file")}

    cached_models = {}
    if raw_cache_path and os.path.isfile(raw_cache_path):
        try:
            with open(raw_cache_path, "r", encoding="utf-8") as cf:
                cached_models = json.load(cf)
        except Exception:
            cached_models = {}

    new_models = {}

    def _record(st):
        if sum(int(v) for v in st.get("counts", {}).values()) == 0:
            print(f"  [Skip] Empty template (0 elements): {st['file']}", flush=True)
            return
        if merge_existing and st["file"] in existing_files:
            print(f"  [Skip] Already in corpus: {st['file']}", flush=True)
            return
        entry = {
            "file": st["file"],
            "schema": st["schema"],
            "unit_scale_to_m": st["unit_scale_to_m"],
            "counts": st["counts"],
            "raw": st["raw"],
        }
        cached_models[st["file"]] = entry
        new_models[st["file"]] = entry

    for p in (ifc_paths or []):
        if not os.path.isfile(p):
            continue
        fname = os.path.basename(p)
        if merge_existing and fname in existing_files:
            print(f"  [Skip] Already in corpus: {fname}", flush=True)
            continue
        if raw_cache_path and fname in cached_models:
            print(f"Using cached IFC stats: {fname}", flush=True)
            continue
        print(f"Ingesting IFC ground truth: {p}", flush=True)
        try:
            _ensure_file_hydrated(p)
            st = extract_ifc_stats(p)
            _record(st)
        except Exception as exc:
            print(f"  [Warn] Skipped {fname}: {exc}", flush=True)
            continue
        finally:
            if free_space:
                free_cloud_cache(p)

    for jp in (rvt_json_paths or []):
        if not os.path.isfile(jp):
            continue
        fname = os.path.basename(jp)
        if merge_existing and fname in existing_files:
            print(f"  [Skip] Already in corpus: {fname}", flush=True)
            continue
        print(f"Ingesting Revit GT JSON: {jp}", flush=True)
        try:
            st = extract_rvt_json_stats(jp)
            _record(st)
        except Exception as exc:
            print(f"  [Warn] Skipped {fname}: {exc}", flush=True)
            continue

    if raw_cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(raw_cache_path)), exist_ok=True)
        with open(raw_cache_path, "w", encoding="utf-8") as cf:
            json.dump(cached_models, cf)

    source_models = new_models if existing_corpus is not None else cached_models
    per_project = list(existing_corpus.get("projects", [])) if existing_corpus is not None else []
    agg = {k: [] for k in keys}
    for st in source_models.values():
        for k in keys:
            agg[k].extend(st["raw"].get(k, []))
        per_project.append({
            "file": st["file"],
            "schema": st["schema"],
            "unit_scale_to_m": st["unit_scale_to_m"],
            "counts": st["counts"],
            "wall_thickness_median_m": round(float(np.median(st["raw"]["wall_thickness_all"])), 3) if st["raw"].get("wall_thickness_all") else None,
            "door_width_median_m": round(float(np.median(st["raw"]["door_width"])), 3) if st["raw"].get("door_width") else None,
            "window_width_median_m": round(float(np.median(st["raw"]["window_width"])), 3) if st["raw"].get("window_width") else None,
        })

    dist_specs = (
        ("wall_thickness_all_m", "wall_thickness_all", 0.012, 0.025, 10),
        ("wall_thickness_exterior_m", "wall_thickness_ext", 0.015, 0.03, 6),
        ("wall_thickness_interior_m", "wall_thickness_int", 0.012, 0.025, 6),
        ("wall_height_m", "wall_height", 0.08, 0.20, 6),
        ("door_width_m", "door_width", 0.025, 0.05, 8),
        ("door_height_m", "door_height", 0.04, 0.08, 5),
        ("window_width_m", "window_width", 0.05, 0.10, 8),
        ("window_height_m", "window_height", 0.05, 0.10, 6),
        ("window_sill_m", "window_sill", 0.05, 0.10, 5),
        ("column_dim_m", "column_dim", 0.03, 0.06, 6),
        ("beam_width_m", "beam_width", 0.025, 0.05, 6),
        ("beam_depth_m", "beam_depth", 0.03, 0.06, 6),
        ("slab_thickness_m", "slab_thickness", 0.02, 0.04, 5),
        ("story_height_m", "story_height", 0.10, 0.25, 6),
        ("mep_duct_dim_m", "mep_duct_dim", 0.025, 0.05, 8),
        ("mep_pipe_dim_m", "mep_pipe_dim", 0.015, 0.03, 6),
    )
    old_dists = (existing_corpus or {}).get("distributions", {})
    distributions = {}
    for d_key, raw_key, bw, sep, tk in dist_specs:
        if existing_corpus is not None:
            distributions[d_key] = _merge_distribution(old_dists.get(d_key), agg[raw_key], bin_width=bw, min_sep=sep, top_k=tk)
        else:
            distributions[d_key] = _summarize(agg[raw_key], bin_width=bw, min_sep=sep, top_k=tk)

    corpus = {
        "generated_at": datetime.datetime.now().isoformat(),
        "models_ingested": len(per_project),
        "projects": per_project,
        "distributions": distributions,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2)
    print(f"\nSaved Learned Priors Corpus ({len(per_project)} models): {out_json}")
    return corpus


def discover_gt_ifcs_from_inventory(inv_path):
    """Finds non-generated ground-truth .ifc files from project_archive_inventory.json."""
    if not os.path.isfile(inv_path):
        return []
    with open(inv_path, "r", encoding="utf-8") as f:
        inv = json.load(f)
    paths = []
    for group in ("paired_scan_and_bim", "bim_models_only"):
        for entry in inv.get(group, []):
            for b in entry.get("bims", []):
                if b.get("ext") != ".ifc":
                    continue
                name = b.get("name", "")
                # Skip our own automated pipeline outputs
                if name.endswith("_BIM.ifc") or "Automated_BIM" in name:
                    continue
                paths.append(b["path"])
    return sorted(set(paths))


def main():
    parser = argparse.ArgumentParser(description="Ingest ground-truth IFC models to learn empirical architectural priors.")
    parser.add_argument("--ifcs", nargs="*", help="Explicit IFC file paths to ingest")
    parser.add_argument("--rvt-jsons", nargs="*", help="Explicit *_rvt_gt.json file paths to ingest")
    parser.add_argument("--rvt-dir", help="Directory containing extracted *_rvt_gt.json files")
    parser.add_argument("--from-inventory", default=DEFAULT_INVENTORY, help="Project archive inventory JSON path")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output learned priors JSON path")
    parser.add_argument("--raw-cache", help="Optional local cache JSON storing per-model raw measurements for fast incremental merges")
    parser.add_argument("--merge-existing", action="store_true", help="Merge newly provided IFC/RVT files into existing --out corpus without re-hydrating prior models")
    parser.add_argument("--free-space", action="store_true", help="Safely dehydrate OneDrive/ACCDocs cloud files after ingestion")
    args = parser.parse_args()

    ifc_paths = args.ifcs if args.ifcs is not None else ([] if args.merge_existing else discover_gt_ifcs_from_inventory(args.from_inventory))
    rvt_jsons = list(args.rvt_jsons or [])
    if args.rvt_dir and os.path.isdir(args.rvt_dir):
        for fn in sorted(os.listdir(args.rvt_dir)):
            if fn.endswith("_rvt_gt.json"):
                rvt_jsons.append(os.path.join(args.rvt_dir, fn))
    if not ifc_paths and not rvt_jsons and not (args.raw_cache and os.path.isfile(args.raw_cache)):
        print("No ground-truth IFC or RVT JSON files found.")
        return
    corpus = ingest_ifc_corpus(
        ifc_paths,
        out_json=args.out,
        free_space=args.free_space,
        rvt_json_paths=rvt_jsons,
        raw_cache_path=args.raw_cache,
        merge_existing=args.merge_existing,
    )
    for k, v in corpus["distributions"].items():
        if v.get("count", 0) > 0:
            print(f"  {k:<28s}: n={v['count']:4d} | med={v['median']:.3f}m | p10..p90=[{v['p10']:.3f}, {v['p90']:.3f}] | modes={v['modes']}")


if __name__ == "__main__":
    main()
