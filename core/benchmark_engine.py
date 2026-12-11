# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Model Benchmarking & Reverse Engineering Engine
Compares Automated Scan2BIM Model against Manual Ground Truth BIM Model (Revit/IFC)
to calculate precision, recall, positional error, and extract learned architectural priors.
"""

import os
import json
import numpy as np

class BIMBenchmarkEngine:
    def __init__(self, gt_elements_path, auto_manifest_path):
        self.gt_elements_path = gt_elements_path
        self.auto_manifest_path = auto_manifest_path
        
        with open(gt_elements_path, "r", encoding="utf-8") as f:
            self.gt_all = json.load(f)
            
        with open(auto_manifest_path, "r", encoding="utf-8") as f:
            self.auto_manifest = json.load(f)
            
        # Filter GT elements to project space (X >= 2.5m)
        self.gt_project = [e for e in self.gt_all if e.get("center", [0])[0] >= 2.5]

    def benchmark_doors(self, tol=0.40):
        """Matches doors between GT and Automated BIM."""
        gt_doors = [e for e in self.gt_project if e.get("category") == "Doors"]
        auto_doors = self.auto_manifest.get("doors", [])
        
        matched_gt = set()
        matched_auto = set()
        pairs = []
        
        for ai, ad in enumerate(auto_doors):
            a_pos = np.array(ad.get("pos", [0, 0, 0])[:2])
            best_dist = float("inf")
            best_gi = None
            for gi, gd in enumerate(gt_doors):
                if gi in matched_gt:
                    continue
                g_pos = np.array(gd.get("center", [0, 0, 0])[:2])
                dist = np.linalg.norm(a_pos - g_pos)
                if dist < best_dist and dist <= tol:
                    best_dist = dist
                    best_gi = gi
            if best_gi is not None:
                matched_gt.add(best_gi)
                matched_auto.add(ai)
                pairs.append({
                    "auto_id": ad.get("id"),
                    "gt_pos": gt_doors[best_gi]["center"][:2],
                    "auto_pos": ad["pos"][:2],
                    "dist_mm": round(best_dist * 1000, 1)
                })
                
        recall = len(matched_gt) / len(gt_doors) if gt_doors else 1.0
        precision = len(matched_auto) / len(auto_doors) if auto_doors else 1.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        mean_error = np.mean([p["dist_mm"] for p in pairs]) if pairs else 0.0
        
        return {
            "category": "Doors",
            "gt_count": len(gt_doors),
            "auto_count": len(auto_doors),
            "matched_count": len(pairs),
            "recall": round(recall, 3),
            "precision": round(precision, 3),
            "f1_score": round(f1, 3),
            "mean_error_mm": round(mean_error, 1),
            "pairs": pairs,
            "unmatched_gt": [gt_doors[i]["center"][:2] for i in range(len(gt_doors)) if i not in matched_gt],
            "unmatched_auto": [auto_doors[i]["id"] for i in range(len(auto_doors)) if i not in matched_auto]
        }

    def benchmark_plumbing(self, tol=0.50):
        """Matches plumbing fixtures between GT and Automated BIM."""
        gt_plumb = [e for e in self.gt_project if e.get("category") == "Plumbing Fixtures"]
        auto_plumb = self.auto_manifest.get("plumbing", [])
        
        matched_gt = set()
        matched_auto = set()
        pairs = []
        
        for ai, ap in enumerate(auto_plumb):
            a_pos = np.array(ap.get("pos", [0, 0, 0])[:2])
            best_dist = float("inf")
            best_gi = None
            for gi, gp in enumerate(gt_plumb):
                if gi in matched_gt:
                    continue
                g_pos = np.array(gp.get("center", [0, 0, 0])[:2])
                dist = np.linalg.norm(a_pos - g_pos)
                if dist < best_dist and dist <= tol:
                    best_dist = dist
                    best_gi = gi
            if best_gi is not None:
                matched_gt.add(best_gi)
                matched_auto.add(ai)
                pairs.append({
                    "auto_id": ap.get("id"),
                    "gt_pos": gt_plumb[best_gi]["center"][:2],
                    "auto_pos": ap["pos"][:2],
                    "dist_mm": round(best_dist * 1000, 1)
                })
                
        recall = len(matched_gt) / len(gt_plumb) if gt_plumb else 1.0
        precision = len(matched_auto) / len(auto_plumb) if auto_plumb else 1.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        mean_error = np.mean([p["dist_mm"] for p in pairs]) if pairs else 0.0
        
        return {
            "category": "Plumbing Fixtures",
            "gt_count": len(gt_plumb),
            "auto_count": len(auto_plumb),
            "matched_count": len(pairs),
            "recall": round(recall, 3),
            "precision": round(precision, 3),
            "f1_score": round(f1, 3),
            "mean_error_mm": round(mean_error, 1),
            "pairs": pairs,
            "unmatched_gt": [gt_plumb[i]["center"][:2] for i in range(len(gt_plumb)) if i not in matched_gt],
            "unmatched_auto": [auto_plumb[i]["id"] for i in range(len(auto_plumb)) if i not in matched_auto]
        }

    def benchmark_demising_walls(self):
        """Compares primary demising walls (North, South, East, West)."""
        gt_walls = [e for e in self.gt_project if e.get("category") == "Walls"]
        auto_walls = {w["id"]: w for w in self.auto_manifest.get("walls", [])}
        
        # Demising GT targets:
        # North: Y ~ 0.983, Length > 10m
        gt_north = [w for w in gt_walls if abs(w["center"][1] - 0.983) < 0.1 and w["size"][0] > 10][0]
        # South: Y ~ -4.287, Length > 10m
        gt_south = [w for w in gt_walls if abs(w["center"][1] - (-4.287)) < 0.1 and w["size"][0] > 10][0]
        # East: X ~ 18.538
        gt_east = [w for w in gt_walls if abs(w["center"][0] - 18.538) < 0.1 and w["size"][1] > 3][0]
        
        auto_north = auto_walls.get("W_EXT_NORTH")
        auto_south = auto_walls.get("W_EXT_SOUTH_A")
        auto_east = auto_walls.get("W_EXT_EAST_A")
        
        diffs = {}
        if auto_north:
            mid_y = (auto_north["p1"][1] + auto_north["p2"][1]) / 2.0
            diffs["North_Demising"] = {
                "gt_y": gt_north["center"][1],
                "auto_mid_y": round(mid_y, 3),
                "delta_y_mm": round(abs(mid_y - gt_north["center"][1]) * 1000, 1),
                "gt_height": gt_north["size"][2],
                "auto_height": auto_north["height"],
                "delta_h_mm": round(abs(auto_north["height"] - gt_north["size"][2]) * 1000, 1)
            }
        if auto_south:
            diffs["South_Demising"] = {
                "gt_y": gt_south["center"][1],
                "auto_y": auto_south["p1"][1],
                "delta_y_mm": round(abs(auto_south["p1"][1] - gt_south["center"][1]) * 1000, 1),
                "gt_height": gt_south["size"][2],
                "auto_height": auto_south["height"],
                "delta_h_mm": round(abs(auto_south["height"] - gt_south["size"][2]) * 1000, 1)
            }
        if auto_east:
            diffs["East_Demising"] = {
                "gt_x": gt_east["center"][0],
                "auto_x": auto_east["p1"][0],
                "delta_x_mm": round(abs(auto_east["p1"][0] - gt_east["center"][0]) * 1000, 1),
                "gt_height": gt_east["size"][2],
                "auto_height": auto_east["height"],
                "delta_h_mm": round(abs(auto_east["height"] - gt_east["size"][2]) * 1000, 1)
            }
        return diffs

    def run_full_benchmark(self):
        doors_res = self.benchmark_doors()
        plumb_res = self.benchmark_plumbing()
        demising_res = self.benchmark_demising_walls()
        
        report = {
            "doors_evaluation": doors_res,
            "plumbing_evaluation": plumb_res,
            "demising_evaluation": demising_res,
            "overall_summary": {
                "doors_f1": doors_res["f1_score"],
                "plumbing_f1": plumb_res["f1_score"],
                "doors_mean_error_mm": doors_res["mean_error_mm"],
                "plumbing_mean_error_mm": plumb_res["mean_error_mm"]
            }
        }
        return report


def _polygon_area_2d(poly):
    if not poly or len(poly) < 3:
        return 0.0
    xs = np.array([p[0] for p in poly], dtype=float)
    ys = np.array([p[1] for p in poly], dtype=float)
    return 0.5 * float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def evaluate_manifest_qa(manifest):
    """
    Computes standardized self-contained Scan-to-BIM quality metrics for any manifest:
    - Weighted wall cloud Recall@10cm across all stories
    - Mean point-to-wall-face residual (mm)
    - Wall thickness sanity (median, p90, fraction > 0.38m)
    - Space polygon fidelity (ratio of traced polygon area to flood-fill area_m2)
    - Total element counts (levels, walls, columns, beams, doors, windows, spaces)
    """
    walls = manifest.get("walls", [])
    spaces = manifest.get("spaces", [])
    qa_map = manifest.get("qa_metrics", {})

    recalls = [float(v.get("wall_cloud_recall_10cm", 0.0)) for v in qa_map.values()]
    supports = [float(v.get("mean_surface_support", 0.0)) for v in qa_map.values() if v.get("walls", 0) > 0]
    residuals = [
        float(w["residuals"]["mean_abs_error_m"]) * 1000.0
        for w in walls
        if isinstance(w.get("residuals"), dict) and w["residuals"].get("count", 0) > 0
    ]
    thks = [float(w.get("thickness", 0.0)) for w in walls if w.get("thickness")]
    over_thick = sum(1 for t in thks if t > 0.38)

    space_ratios = []
    for sp in spaces:
        poly_a = _polygon_area_2d(sp.get("polygon"))
        cell_a = float(sp.get("area_m2", 0.0))
        if poly_a > 0.0 and cell_a > 0.0:
            space_ratios.append(poly_a / cell_a)

    return {
        "project": manifest.get("project", "Unknown"),
        "dominant_orientation_deg": manifest.get("dominant_orientation_deg", 0.0),
        "counts": {
            "levels": len(manifest.get("levels", [])),
            "slabs": len(manifest.get("slabs", [])),
            "ceilings": len(manifest.get("ceilings", [])),
            "walls": len(walls),
            "columns": len(manifest.get("columns", [])),
            "beams": len(manifest.get("beams", [])),
            "doors": len(manifest.get("doors", [])),
            "windows": len(manifest.get("windows", [])),
            "spaces": len(spaces),
            "custom_elements": len(manifest.get("custom_elements", [])),
        },
        "mean_wall_recall_10cm": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "mean_surface_support": round(float(np.mean(supports)), 4) if supports else 0.0,
        "mean_face_residual_mm": round(float(np.mean(residuals)), 2) if residuals else 0.0,
        "wall_thickness_median_m": round(float(np.median(thks)), 3) if thks else 0.0,
        "wall_thickness_max_m": round(float(max(thks)), 3) if thks else 0.0,
        "over_thick_wall_count": int(over_thick),
        "mean_space_poly_to_area_ratio": round(float(np.mean(space_ratios)), 3) if space_ratios else 1.0,
    }


def extract_ifc_gt_manifest(ifc_path):
    """
    Extracts canonical metric ground-truth walls, doors, windows, columns, beams, and
    storey datums directly from any IFC2x3 or IFC4 file via `ifcopenshell`.
    """
    import ifcopenshell
    import ifcopenshell.util.element
    import ifcopenshell.util.placement
    import ifcopenshell.util.unit

    model = ifcopenshell.open(ifc_path)
    scale = float(ifcopenshell.util.unit.calculate_unit_scale(model))

    def _to_world(mat, pt3):
        v = np.array([pt3[0] * scale, pt3[1] * scale, pt3[2] * scale, 1.0], dtype=float)
        # get_local_placement returns translation in file units; scale translation column
        m = np.array(mat, dtype=float)
        m[:3, 3] *= scale
        return (m @ v)[:3]

    levels = [
        {"name": s.Name or f"Storey_{i}", "elevation": round(float(s.Elevation or 0.0) * scale, 3)}
        for i, s in enumerate(model.by_type("IfcBuildingStorey"))
    ]

    walls = []
    seen_w = set()
    for w in model.by_type("IfcWall"):
        if w.id() in seen_w:
            continue
        seen_w.add(w.id())
        if not getattr(w, "ObjectPlacement", None) or not getattr(w, "Representation", None):
            continue
        try:
            mat = ifcopenshell.util.placement.get_local_placement(w.ObjectPlacement)
        except Exception:
            continue

        p1, p2, thk, height = None, None, None, None
        # 1. Extract Axis Curve2D start/end if present
        for sr in w.Representation.Representations or []:
            ident = (getattr(sr, "RepresentationIdentifier", "") or "").lower()
            if ident == "axis":
                for it in sr.Items or []:
                    if it.is_a("IfcPolyline") and len(it.Points) >= 2:
                        c0 = it.Points[0].Coordinates
                        c1 = it.Points[-1].Coordinates
                        p1 = _to_world(mat, (float(c0[0]), float(c0[1]), 0.0))
                        p2 = _to_world(mat, (float(c1[0]), float(c1[1]), 0.0))
            elif ident == "body":
                for it in sr.Items or []:
                    if it.is_a("IfcExtrudedAreaSolid"):
                        height = float(it.Depth) * scale
                        prof = it.SweptArea
                        if prof.is_a("IfcRectangleProfileDef"):
                            dx, dy = float(prof.XDim) * scale, float(prof.YDim) * scale
                            thk = min(dx, dy)
                            if p1 is None:
                                ox, oy = 0.0, 0.0
                                if getattr(it, "Position", None) and it.Position.Location:
                                    loc = it.Position.Location.Coordinates
                                    ox, oy = float(loc[0]), float(loc[1])
                                half_l = 0.5 * (max(dx, dy) / max(scale, 1e-9))
                                if dx >= dy:
                                    p1 = _to_world(mat, (ox - half_l, oy, 0.0))
                                    p2 = _to_world(mat, (ox + half_l, oy, 0.0))
                                else:
                                    p1 = _to_world(mat, (ox, oy - half_l, 0.0))
                                    p2 = _to_world(mat, (ox, oy + half_l, 0.0))
                        elif prof.is_a("IfcArbitraryClosedProfileDef"):
                            curve = getattr(prof, "OuterCurve", None)
                            if curve and curve.is_a("IfcPolyline") and len(curve.Points) >= 3:
                                pts = np.array([[float(c) * scale for c in p.Coordinates[:2]] for p in curve.Points], dtype=float)
                                span = pts.max(axis=0) - pts.min(axis=0)
                                thk = float(min(span[0], span[1]))

        if thk is None:
            try:
                m_ent = ifcopenshell.util.element.get_material(w)
                ls = getattr(m_ent, "ForLayerSet", None) or (m_ent if m_ent and m_ent.is_a("IfcMaterialLayerSet") else None)
                if ls and getattr(ls, "MaterialLayers", None):
                    thk = sum(float(l.LayerThickness) * scale for l in ls.MaterialLayers if l.LayerThickness)
            except Exception:
                pass

        if p1 is not None and p2 is not None:
            L = float(np.linalg.norm(p2[:2] - p1[:2]))
            if L >= 0.15:
                walls.append({
                    "id": w.GlobalId,
                    "name": w.Name or w.GlobalId,
                    "start": [round(float(p1[0]), 3), round(float(p1[1]), 3)],
                    "end": [round(float(p2[0]), 3), round(float(p2[1]), 3)],
                    "base_z": round(float(p1[2]), 3),
                    "length": round(L, 3),
                    "thickness": round(float(thk), 3) if thk and 0.03 <= thk <= 1.2 else 0.15,
                    "height": round(float(height), 3) if height and 0.3 <= height <= 12.0 else 3.0,
                })

    def _extract_point_elems(ifc_cls):
        out = []
        for el in model.by_type(ifc_cls):
            if not getattr(el, "ObjectPlacement", None):
                continue
            try:
                mat = ifcopenshell.util.placement.get_local_placement(el.ObjectPlacement)
                pos = (np.array(mat[:3, 3], dtype=float) * scale).tolist()
                entry = {"id": el.GlobalId, "name": el.Name or el.GlobalId, "pos": [round(v, 3) for v in pos]}
                if getattr(el, "OverallWidth", None):
                    entry["width"] = round(float(el.OverallWidth) * scale, 3)
                if getattr(el, "OverallHeight", None):
                    entry["height"] = round(float(el.OverallHeight) * scale, 3)
                out.append(entry)
            except Exception:
                pass
        return out

    return {
        "source_ifc": os.path.abspath(ifc_path),
        "schema": model.schema,
        "levels": levels,
        "walls": walls,
        "doors": _extract_point_elems("IfcDoor"),
        "windows": _extract_point_elems("IfcWindow"),
        "columns": _extract_point_elems("IfcColumn"),
        "beams": _extract_point_elems("IfcBeam"),
    }


def _sample_wall_segments(wall_list, step=0.10):
    """Samples 2D points (N, 2), unit directions (N, 2), and thicknesses (N,) along wall centerlines."""
    pts, dirs, thks = [], [], []
    for w in wall_list:
        p1 = np.array(w.get("start", w.get("p1")), dtype=float)[:2]
        p2 = np.array(w.get("end", w.get("p2")), dtype=float)[:2]
        v = p2 - p1
        L = float(np.linalg.norm(v))
        if L < 0.10:
            continue
        d = v / L
        n = max(2, int(np.ceil(L / step)) + 1)
        ts = np.linspace(0.0, 1.0, n)
        seg_pts = p1[None, :] + ts[:, None] * v[None, :]
        pts.append(seg_pts)
        dirs.append(np.tile(d, (n, 1)))
        thks.append(np.full(n, float(w.get("thickness", 0.15)), dtype=float))
    if not pts:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    return np.vstack(pts), np.vstack(dirs), np.concatenate(thks)


def _benchmark_gt_dict(gt, auto, gt_label, wall_tol=0.25, opening_tol=0.65):
    """Core metric evaluator comparing canonical GT dict against an automated BIM manifest."""
    from scipy.spatial import cKDTree

    gt_pts, gt_dirs, gt_thks = _sample_wall_segments(gt.get("walls", []))
    auto_pts, auto_dirs, auto_thks = _sample_wall_segments(auto.get("walls", []))

    wall_eval = {
        "gt_wall_count": len(gt.get("walls", [])),
        "auto_wall_count": len(auto.get("walls", [])),
        "gt_total_length_m": round(sum(float(w.get("length", 0.0)) for w in gt.get("walls", [])), 2),
        "auto_total_length_m": round(sum(float(w.get("length", 0.0)) for w in auto.get("walls", [])), 2),
        "recall": 0.0,
        "precision": 0.0,
        "f1": 0.0,
        "mean_centerline_error_mm": 0.0,
        "mean_thickness_error_mm": 0.0,
    }

    if len(gt_pts) > 0 and len(auto_pts) > 0:
        auto_tree = cKDTree(auto_pts)
        d_g2a, idx_g2a = auto_tree.query(gt_pts, k=1)
        par_g2a = np.abs(np.sum(gt_dirs * auto_dirs[idx_g2a], axis=1)) >= 0.90
        matched_gt = (d_g2a <= wall_tol) & par_g2a
        recall = float(np.mean(matched_gt))

        gt_tree = cKDTree(gt_pts)
        d_a2g, idx_a2g = gt_tree.query(auto_pts, k=1)
        par_a2g = np.abs(np.sum(auto_dirs * gt_dirs[idx_a2g], axis=1)) >= 0.90
        matched_auto = (d_a2g <= wall_tol) & par_a2g
        precision = float(np.mean(matched_auto))

        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mean_err_mm = float(np.mean(d_g2a[matched_gt]) * 1000.0) if np.any(matched_gt) else 0.0
        thk_err_mm = float(np.mean(np.abs(gt_thks[matched_gt] - auto_thks[idx_g2a[matched_gt]])) * 1000.0) if np.any(matched_gt) else 0.0

        wall_eval.update({
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "mean_centerline_error_mm": round(mean_err_mm, 1),
            "mean_thickness_error_mm": round(thk_err_mm, 1),
        })

    in_scope_walls = None
    if len(gt_pts) > 0 and len(auto_pts) > 0:
        gt_mn = gt_pts.min(axis=0) - 0.50
        gt_mx = gt_pts.max(axis=0) + 0.50
        in_mask = np.all((auto_pts >= gt_mn) & (auto_pts <= gt_mx), axis=1)
        if np.any(in_mask):
            sc_pts = auto_pts[in_mask]
            sc_dirs = auto_dirs[in_mask]
            sc_thks = auto_thks[in_mask]
            sc_tree = cKDTree(sc_pts)
            d_g2s, idx_g2s = sc_tree.query(gt_pts, k=1)
            par_g2s = np.abs(np.sum(gt_dirs * sc_dirs[idx_g2s], axis=1)) >= 0.90
            m_gt_s = (d_g2s <= wall_tol) & par_g2s
            s_rec = float(np.mean(m_gt_s))
            d_s2g, idx_s2g = gt_tree.query(sc_pts, k=1)
            par_s2g = np.abs(np.sum(sc_dirs * gt_dirs[idx_s2g], axis=1)) >= 0.90
            m_sc = (d_s2g <= wall_tol) & par_s2g
            s_prec = float(np.mean(m_sc))
            s_f1 = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) > 0 else 0.0
            in_scope_walls = {
                "recall": round(s_rec, 4),
                "precision": round(s_prec, 4),
                "f1": round(s_f1, 4),
                "mean_centerline_error_mm": round(float(np.mean(d_g2s[m_gt_s]) * 1000.0), 1) if np.any(m_gt_s) else 0.0,
                "mean_thickness_error_mm": round(float(np.mean(np.abs(gt_thks[m_gt_s] - sc_thks[idx_g2s[m_gt_s]])) * 1000.0), 1) if np.any(m_gt_s) else 0.0,
            }

    gt_bbox_min = gt_pts.min(axis=0) if len(gt_pts) > 0 else None
    gt_bbox_max = gt_pts.max(axis=0) if len(gt_pts) > 0 else None

    def _match_points(gt_list, auto_list, pos_key_auto="pos", tol=opening_tol, z_tol=1.65):
        # Filter out un-located Revit curtain-panel dummies at exact [0, 0, 0] when outside wall bbox
        valid_gt = []
        unlocated_gt = 0
        for g in gt_list:
            gp = g.get("pos") or g.get("center")
            if not gp or len(gp) < 2:
                unlocated_gt += 1
                continue
            if (
                gt_bbox_min is not None
                and abs(float(gp[0])) < 1e-6
                and abs(float(gp[1])) < 1e-6
                and (len(gp) < 3 or abs(float(gp[2])) < 1e-6)
                and (
                    0.0 < float(gt_bbox_min[0]) - 1.0
                    or 0.0 > float(gt_bbox_max[0]) + 1.0
                    or 0.0 < float(gt_bbox_min[1]) - 1.0
                    or 0.0 > float(gt_bbox_max[1]) + 1.0
                )
            ):
                unlocated_gt += 1
                continue
            valid_gt.append(g)

        if not valid_gt and not auto_list:
            return {"gt": 0, "auto": 0, "matched": 0, "recall": 1.0, "precision": 1.0, "f1": 1.0, "mean_err_mm": 0.0}
        matched_g, dists = set(), []
        for a in auto_list:
            ap = a.get(pos_key_auto) or a.get("center")
            if not ap or len(ap) < 2:
                continue
            a_xy = np.array(ap[:2], dtype=float)
            a_z = float(ap[2]) if len(ap) >= 3 else None
            best_d, best_gi = float("inf"), None
            for gi, g in enumerate(valid_gt):
                if gi in matched_g:
                    continue
                gp = g.get("pos") or g.get("center")
                if not gp or len(gp) < 2:
                    continue
                if a_z is not None and len(gp) >= 3 and abs(a_z - float(gp[2])) > z_tol:
                    continue
                gw = g.get("width")
                eff_tol = max(tol, min(1.60, 0.5 * float(gw))) if isinstance(gw, (int, float)) and gw > 0 else tol
                d = float(np.linalg.norm(a_xy - np.array(gp[:2], dtype=float)))
                if d < best_d and d <= eff_tol:
                    best_d, best_gi = d, gi
            if best_gi is not None:
                matched_g.add(best_gi)
                dists.append(best_d * 1000.0)
        rec = len(matched_g) / len(valid_gt) if valid_gt else 1.0
        prec = len(matched_g) / len(auto_list) if auto_list else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        res = {
            "gt": len(valid_gt),
            "auto": len(auto_list),
            "matched": len(matched_g),
            "recall": round(rec, 3),
            "precision": round(prec, 3),
            "f1": round(f1, 3),
            "mean_err_mm": round(float(np.mean(dists)), 1) if dists else 0.0,
        }
        if unlocated_gt > 0:
            res["gt_unlocated_skipped"] = unlocated_gt
        return res

    out = {
        "gt_source": gt_label,
        "auto_project": auto.get("project", "Unknown"),
        "wall_tol_m": wall_tol,
        "walls": wall_eval,
        "doors": _match_points(gt.get("doors", []), auto.get("doors", []), pos_key_auto="pos", tol=opening_tol),
        "windows": _match_points(gt.get("windows", []), auto.get("windows", []), pos_key_auto="pos", tol=opening_tol),
        "columns": _match_points(gt.get("columns", []), auto.get("columns", []), pos_key_auto="center", tol=opening_tol),
        "casework": _match_points(gt.get("casework", []), auto.get("casework", []), pos_key_auto="pos", tol=max(opening_tol, 1.0)),
    }
    if in_scope_walls is not None:
        out["walls_in_gt_scope"] = in_scope_walls
    return out


def _transform_auto_manifest_2d(auto, origin_m, basis_x, basis_y):
    """Applies a Revit PointCloudInstance rigid 2D transform (x' = origin + x*bx_u + y*by_u) to an auto manifest.
    Normalizes basis_x/basis_y to unit vectors because Revit stores meters-to-feet scale (~3.28084) in BasisX/BasisY.
    """
    ox, oy = float(origin_m[0]), float(origin_m[1])
    bx = np.array(basis_x[:2], dtype=float)
    by = np.array(basis_y[:2], dtype=float)
    nx = float(np.linalg.norm(bx))
    ny = float(np.linalg.norm(by))
    if nx > 1e-9:
        bx = bx / nx
    if ny > 1e-9:
        by = by / ny

    def _tf(pt):
        px, py = float(pt[0]), float(pt[1])
        out = [ox + px * bx[0] + py * by[0], oy + px * bx[1] + py * by[1]]
        if len(pt) >= 3:
            out.append(float(pt[2]) + float(origin_m[2]))
        return out

    tf_auto = dict(auto)
    tf_auto["walls"] = [
        {**w, "start": _tf(w.get("start", w.get("p1"))), "end": _tf(w.get("end", w.get("p2")))}
        for w in auto.get("walls", [])
    ]
    tf_auto["doors"] = [{**d, "pos": _tf(d["pos"])} for d in auto.get("doors", []) if d.get("pos")]
    tf_auto["windows"] = [{**wi, "pos": _tf(wi["pos"])} for wi in auto.get("windows", []) if wi.get("pos")]
    tf_auto["columns"] = [{**c, "center": _tf(c["center"])} for c in auto.get("columns", []) if c.get("center")]
    tf_auto["casework"] = [{**cw, "pos": _tf(cw["pos"])} for cw in auto.get("casework", []) if cw.get("pos")]
    return tf_auto


def _alignment_score(rep):
    """Combined alignment quality score across walls, columns, doors, and windows present in GT."""
    score = 0.0
    if rep["walls"]["gt_wall_count"] > 0:
        score += 3.0 * float(rep["walls"]["f1"])
    if rep["columns"]["gt"] > 0:
        score += 2.0 * float(rep["columns"]["f1"])
    if rep["doors"]["gt"] > 0:
        score += 1.0 * float(rep["doors"]["f1"])
    if rep["windows"]["gt"] > 0:
        score += 1.0 * float(rep["windows"]["f1"])
    return score


def benchmark_against_rvt_gt(rvt_gt_json_path, auto_manifest_path, wall_tol=0.25, opening_tol=0.65):
    """
    Benchmarks an automated Scan2BIM manifest against an extracted Revit `*_rvt_gt.json`.
    Automatically applies the linked PointCloudInstance rigid transform if present and improves alignment.
    """
    with open(rvt_gt_json_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    with open(auto_manifest_path, "r", encoding="utf-8") as f:
        auto = json.load(f)

    label = os.path.basename(rvt_gt_json_path)
    best_rep = _benchmark_gt_dict(gt, auto, label, wall_tol=wall_tol, opening_tol=opening_tol)
    best_rep["alignment_used"] = "identity"
    best_score = _alignment_score(best_rep)

    for pc in gt.get("point_clouds", []):
        if pc.get("origin_m") and pc.get("basis_x") and pc.get("basis_y"):
            tf_auto = _transform_auto_manifest_2d(auto, pc["origin_m"], pc["basis_x"], pc["basis_y"])
            cand = _benchmark_gt_dict(gt, tf_auto, label, wall_tol=wall_tol, opening_tol=opening_tol)
            cand_score = _alignment_score(cand)
            if cand_score > best_score:
                best_rep = cand
                best_score = cand_score
                best_rep["alignment_used"] = f"PointCloudInstance:{pc.get('name', 'linked')}"
    return best_rep


def benchmark_against_ifc(gt_ifc_path, auto_manifest_path, wall_tol=0.25, opening_tol=0.65):
    """
    General Scan-to-BIM vs. Ground-Truth IFC evaluator:
    Computes length-weighted Wall Recall, Wall Precision, Wall F1, Mean Centerline Error (mm),
    Mean Thickness Error (mm), plus Door, Window, and Column F1 metrics.
    """
    gt = extract_ifc_gt_manifest(gt_ifc_path)
    with open(auto_manifest_path, "r", encoding="utf-8") as f:
        auto = json.load(f)
    rep = _benchmark_gt_dict(gt, auto, os.path.basename(gt_ifc_path), wall_tol=wall_tol, opening_tol=opening_tol)
    rep["gt_ifc"] = os.path.basename(gt_ifc_path)
    return rep


if __name__ == "__main__":
    gt_path = r"C:\Users\calle\.gemini\antigravity\scratch\eyesonpark_gt\all_placed_building_elements.json"
    auto_manifest = r"C:\Users\calle\.gemini\antigravity\scratch\reisource_scan2bim\data\eyesonpark_bim_manifest.json"
    
    engine = BIMBenchmarkEngine(gt_path, auto_manifest)
    res = engine.run_full_benchmark()
    print(json.dumps(res, indent=2))
