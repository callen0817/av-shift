# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Linear MEPF & Structural Framing "Run" Engine
Inspired by BIMCraft runs.rs:
- Unified 3D representation of linear building elements:
  Beams, ducts, pipes, conduits, cable trays, and structural columns.
- Applies professional justification:
  * Structural framing & beams: Justified to TOP (flush to underside of slab).
  * MEP pipes, ducts & conduit: Justified to CENTER.
- Computes 3D tube (24 sides) or extruded prism profiles with accurate slope/pitch.
- Maps directly to standard IFC4 product entities.
"""

import math
import numpy as np

RUN_IFC_MAPPING = {
    "beam": ("IfcBeam", "BEAM"),
    "column": ("IfcColumn", "COLUMN"),
    "duct": ("IfcDuctSegment", "RIGIDSEGMENT"),
    "pipe": ("IfcPipeSegment", "RIGIDSEGMENT"),
    "conduit": ("IfcCableCarrierSegment", "CONDUITSEGMENT"),
    "cabletray": ("IfcCableCarrierSegment", "CABLETRAYSEGMENT"),
}

class LinearRun:
    def __init__(self, run_id, name, category, pt_start, pt_end, profile_type="round", 
                 radius=0.05, width=0.20, height=0.20, justification=None):
        self.run_id = run_id
        self.name = name
        self.category = category.lower()
        self.start = np.array(pt_start, dtype=float)
        self.end = np.array(pt_end, dtype=float)
        self.profile_type = profile_type # "round" or "rectangular"
        self.radius = float(radius)
        self.width = float(width)
        self.height = float(height)

        # BIMCraft justification rules:
        # Beams default to Top, MEP defaults to Center
        if justification:
            self.justification = justification.lower()
        else:
            self.justification = "top" if self.category in ("beam", "stripfooting") else "center"

    @property
    def vector_3d(self):
        return self.end - self.start

    @property
    def length_3d(self):
        return float(np.linalg.norm(self.vector_3d))

    @property
    def plan_length(self):
        return float(np.linalg.norm(self.vector_3d[:2]))

    @property
    def slope_degrees(self):
        L_plan = self.plan_length
        dz = abs(self.end[2] - self.start[2])
        return math.degrees(math.atan2(dz, L_plan)) if L_plan > 1e-6 else 90.0

    @property
    def ifc_class_and_type(self):
        return RUN_IFC_MAPPING.get(self.category, ("IfcBuildingElementProxy", "USERDEFINED"))

    def get_adjusted_centerline(self):
        """
        Adjusts 3D centerline based on justification:
        If 'top', drops centerline by half-height so upper boundary flushes with start[2].
        """
        if self.justification == "top":
            drop = self.height * 0.5
            adj_start = self.start - np.array([0, 0, drop])
            adj_end = self.end - np.array([0, 0, drop])
            return adj_start, adj_end
        return self.start, self.end

    def to_dict(self):
        adj_s, adj_e = self.get_adjusted_centerline()
        ifc_cls, predef = self.ifc_class_and_type
        return {
            "id": self.run_id,
            "name": self.name,
            "category": self.category,
            "ifc_class": ifc_cls,
            "predefined_type": predef,
            "profile_type": self.profile_type,
            "radius": round(self.radius, 4),
            "width": round(self.width, 4),
            "height": round(self.height, 4),
            "justification": self.justification,
            "start": [round(float(v), 4) for v in adj_s],
            "end": [round(float(v), 4) for v in adj_e],
            "slope_degrees": round(self.slope_degrees, 3),
        }


FITTING_IFC_MAPPING = {
    "duct": ("IfcDuctFitting", "BEND"),
    "pipe": ("IfcPipeFitting", "BEND"),
    "conduit": ("IfcCableCarrierFitting", "BEND"),
    "cabletray": ("IfcCableCarrierFitting", "BEND"),
}


def generate_fittings(runs, join_tolerance=0.15, min_angle_deg=5.0):
    """
    Detects connected MEP linear runs sharing an endpoint within join_tolerance
    and emits parametric elbow/transition fitting descriptors.
    """
    fittings = []
    seen_pairs = set()
    for i, r1 in enumerate(runs):
        if r1.category not in FITTING_IFC_MAPPING:
            continue
        for j in range(i + 1, len(runs)):
            r2 = runs[j]
            if r1.category != r2.category:
                continue
            endpoints_1 = (r1.start, r1.end)
            endpoints_2 = (r2.start, r2.end)
            for p1 in endpoints_1:
                for p2 in endpoints_2:
                    if float(np.linalg.norm(p1 - p2)) <= join_tolerance:
                        pair_key = (r1.run_id, r2.run_id)
                        if pair_key in seen_pairs:
                            continue
                        v1 = r1.vector_3d
                        v2 = r2.vector_3d
                        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                        if n1 < 1e-6 or n2 < 1e-6:
                            continue
                        cos_a = float(np.clip(abs(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0))
                        angle = math.degrees(math.acos(cos_a))
                        if angle >= min_angle_deg:
                            seen_pairs.add(pair_key)
                            ifc_cls, predef = FITTING_IFC_MAPPING[r1.category]
                            mid = 0.5 * (p1 + p2)
                            fittings.append({
                                "id": f"FIT_{r1.run_id}_{r2.run_id}",
                                "name": f"{r1.category.title()} Fitting ({angle:.0f} deg)",
                                "category": r1.category,
                                "ifc_class": ifc_cls,
                                "predefined_type": predef,
                                "location": [round(float(v), 4) for v in mid],
                                "width": round(max(r1.width, r2.width), 4),
                                "height": round(max(r1.height, r2.height), 4),
                                "angle_degrees": round(angle, 2),
                                "connected_runs": [r1.run_id, r2.run_id],
                            })
    return fittings


def _snap_val(val, modes, tol=0.025):
    if not modes:
        return round(float(val), 4)
    best = min(modes, key=lambda m: abs(m - val))
    return round(float(best), 4) if abs(best - val) <= tol else round(float(val), 4)


def extract_mep_runs(
    story_xyz,
    story_normals,
    walls,
    columns,
    beams,
    floor_z,
    ceiling_z,
    next_floor_z,
    dominant_angle=0.0,
    level_id="Level_00",
    level_name="00_Ground_Floor",
    run_id_offset=0,
    exact_as_built=True,
):
    """
    Extracts overhead/plenum MEP linear runs (IfcPipeSegment & IfcDuctSegment) and
    connected bend fittings from non-wall, non-column, non-beam overhead point clusters,
    calibrated using ReiSource's 40,975-segment empirical MEP priors.
    """
    from core.learned_architectural_priors import get_mep_priors

    story_h = ceiling_z - floor_z
    if story_h < 1.8 or len(story_xyz) < 120:
        return [], []

    z = story_xyz[:, 2]
    # Overhead/exposed MEP zone below ceiling (-0.90m) + plenum above ceiling
    z_lo = ceiling_z - min(0.95, 0.30 * story_h)
    z_hi = max(ceiling_z + 0.05, min(next_floor_z - 0.05, ceiling_z + 0.90))
    mmask = (z >= z_lo) & (z <= z_hi)
    # Exclude flat ceiling slab plane points right at ceiling_z
    if story_normals is not None and len(story_normals) == len(story_xyz):
        flat_ceil = (np.abs(z - ceiling_z) <= 0.08) & (np.abs(story_normals[:, 2]) > 0.82)
        mmask &= ~flat_ceil

    cand_xyz = story_xyz[mmask]
    if len(cand_xyz) < 35:
        return [], []

    # Exclude points belonging to walls, columns, or already-extracted structural beams
    keep = np.ones(len(cand_xyz), dtype=bool)
    xy = cand_xyz[:, :2]
    for w in walls:
        rel = xy - w.start[None, :]
        u = rel @ w.direction
        perp = np.abs(rel @ w.normal)
        keep &= ~((u >= -0.10) & (u <= w.length + 0.10) & (perp <= w.thickness * 0.5 + 0.14))
    for col in columns:
        c = np.array(col["center"], dtype=float)
        r = 0.5 * max(col["width"], col["depth"]) + 0.14
        keep &= np.linalg.norm(xy - c[None, :], axis=1) > r
    for bm in beams:
        bs = np.array(bm["start"][:2], dtype=float)
        be = np.array(bm["end"][:2], dtype=float)
        bv = be - bs
        bL = float(np.linalg.norm(bv))
        if bL < 0.1:
            continue
        bd = bv / bL
        bn = np.array([-bd[1], bd[0]])
        rel = xy - bs[None, :]
        u = rel @ bd
        perp = np.abs(rel @ bn)
        in_b_xy = (u >= -0.10) & (u <= bL + 0.10) & (perp <= 0.5 * bm.get("width", 0.25) + 0.12)
        in_b_z = (cand_xyz[:, 2] >= bm.get("bottom_z", ceiling_z - 0.5) - 0.10) & (cand_xyz[:, 2] <= bm.get("top_z", ceiling_z) + 0.10)
        keep &= ~(in_b_xy & in_b_z)

    rem_xyz = cand_xyz[keep]
    if len(rem_xyz) < 30:
        return [], []
    if len(rem_xyz) > 35_000:
        rng = np.random.default_rng(42)
        rem_xyz = rem_xyz[rng.choice(len(rem_xyz), 35_000, replace=False)]

    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(rem_xyz)
    labels = np.asarray(pcd.cluster_dbscan(eps=0.10, min_points=16, print_progress=False))
    max_lbl = int(labels.max()) if len(labels) > 0 else -1
    if max_lbl < 0:
        return [], []

    mep_priors = get_mep_priors()
    pipe_modes = mep_priors.get("pipe_dim_modes") or [0.025, 0.064, 0.102, 0.152, 0.203]
    duct_modes = mep_priors.get("duct_dim_modes") or [0.152, 0.254, 0.374, 0.457, 0.508]

    run_objs = []
    run_dicts = []
    for lbl in range(max_lbl + 1):
        pts = rem_xyz[labels == lbl]
        if len(pts) < 18:
            continue

        # 3D PCA to find primary run axis and cross-section extents
        ctr = pts.mean(axis=0)
        centered = pts - ctr
        cov = (centered.T @ centered) / max(1, len(centered))
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigvals sorted ascending -> axis_0 is primary (largest eigenvalue)
        axis = eigvecs[:, 2]
        ortho1 = eigvecs[:, 1]
        ortho2 = eigvecs[:, 0]

        # Require strongly elongated 1D linear run (not flat sheet or blob)
        if eigvals[2] < 1e-4 or (eigvals[2] / max(eigvals[1], 1e-6)) < 8.0:
            continue

        u = centered @ axis
        v1 = centered @ ortho1
        v2 = centered @ ortho2
        u0, u1 = float(np.percentile(u, 2)), float(np.percentile(u, 98))
        length = u1 - u0
        d1 = float(np.percentile(v1, 96) - np.percentile(v1, 4))
        d2 = float(np.percentile(v2, 96) - np.percentile(v2, 4))
        cross_max = max(d1, d2)
        cross_min = max(0.02, min(d1, d2))

        if length < 0.85 or cross_max < 0.025 or cross_max > 1.15:
            continue
        if length / max(cross_max, 1e-6) < 3.8:
            continue

        # Check axial continuity (reject disconnected noise strings)
        n_bins = max(4, int(length / 0.22))
        iu = np.clip(((u - u0) / 0.22).astype(int), 0, n_bins - 1)
        if len(np.unique(iu)) / float(n_bins) < 0.50:
            continue

        # Classify Pipe vs Duct using empirical cross-section & circularity
        rad = np.sqrt(v1 * v1 + v2 * v2)
        r_med = float(np.median(rad))
        r_cv = float(np.std(rad) / max(r_med, 1e-6))
        is_round = (cross_max / cross_min <= 1.45) and (r_cv <= 0.35)

        if cross_max <= 0.21 and is_round:
            cat = "pipe"
            profile = "round"
            diam = cross_max if exact_as_built else _snap_val(cross_max, pipe_modes, tol=0.025)
            diam = max(0.025, min(0.22, diam))
            rw = rh = diam
            radius = 0.5 * diam
        elif 0.14 <= cross_max <= 1.15:
            cat = "duct"
            profile = "round" if is_round else "rectangular"
            rw = cross_max if exact_as_built else _snap_val(cross_max, duct_modes, tol=0.04)
            rh = cross_min if exact_as_built else _snap_val(cross_min, duct_modes, tol=0.04)
            radius = 0.5 * rw
        else:
            continue

        p_start = ctr + axis * u0
        p_end = ctr + axis * u1
        idx_n = run_id_offset + len(run_objs) + 1
        rid = f"MEP_{cat.upper()}_{level_id}_{len(run_objs)+1:02d}"
        run = LinearRun(
            run_id=rid,
            name=f"AsBuilt {cat.title()} Run {idx_n:02d}",
            category=cat,
            pt_start=p_start,
            pt_end=p_end,
            profile_type=profile,
            radius=radius,
            width=rw,
            height=rh,
            justification="center",
        )
        run_objs.append(run)
        rd = run.to_dict()
        rd["level_id"] = level_id
        rd["level_name"] = level_name
        rd["length"] = round(length, 3)
        rd["point_count"] = int(len(pts))
        run_dicts.append(rd)

    fittings = generate_fittings(run_objs, join_tolerance=0.20, min_angle_deg=15.0)
    for fit in fittings:
        fit["level_id"] = level_id
        fit["level_name"] = level_name
    return run_dicts, fittings
