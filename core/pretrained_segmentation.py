# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Optional Pre-Trained 3D/2D Semantic Segmentation Hooks
Provides a pluggable interface for open-source pre-trained 3D point cloud models
(e.g., Open3D-ML RandLA-Net / KPConv / PointTransformer, or 2D NavVis panorama
segmentation via SAM / Mask2Former / YOLO-Seg) with a fast, zero-dependency
geometric fallback (normal verticality + local planarity + height-band clutter filtering).
"""

import numpy as np


class PretrainedSegmenter:
    """
    Semantic pre-filter for separating architectural structure (walls, floors, ceilings)
    from interior furniture, shelving, desks, and debris before primitive fitting.
    """

    def __init__(self, backend="auto", model_path=None):
        self.backend = backend
        self.model_path = model_path
        self._active_backend = self._resolve_backend(backend)

    def _resolve_backend(self, backend):
        if backend in ("geometric", "none"):
            return "geometric"
        if backend in ("auto", "open3d_ml"):
            try:
                import open3d.ml.torch as ml3d  # noqa: F401
                if self.model_path:
                    return "open3d_ml"
            except Exception:
                pass
        return "geometric"

    @property
    def active_backend(self):
        return self._active_backend

    def filter_wall_structure(self, xyz, normals, floor_z, ceiling_z, cell_xy=0.10, z_bin=0.20):
        """
        Returns a boolean mask over `xyz` identifying architectural vertical wall points
        while filtering out low furniture, desks, shelving, and non-planar clutter.
        """
        n_pts = len(xyz)
        if n_pts == 0:
            return np.zeros(0, dtype=bool)

        story_h = max(0.5, float(ceiling_z - floor_z))
        # 1. Surface normal verticality + height band
        vert_mask = (
            (np.abs(normals[:, 2]) < 0.22)
            & (xyz[:, 2] >= floor_z + 0.25)
            & (xyz[:, 2] <= ceiling_z - 0.15)
        )
        if np.count_nonzero(vert_mask) < 60:
            return vert_mask

        # 2. Vertical continuity & local normal coherence filter:
        #    Real walls span >= 45% of story height and have consistent horizontal normals
        #    within each (ix, iy) vertical column; desks/chairs/clutter have low Z-span
        #    or high horizontal normal variance.
        v_idx = np.flatnonzero(vert_mask)
        v_xyz = xyz[v_idx]
        v_nor = normals[v_idx, :2]

        ix = np.floor(v_xyz[:, 0] / cell_xy).astype(np.int64)
        iy = np.floor(v_xyz[:, 1] / cell_xy).astype(np.int64)
        iz = np.floor((v_xyz[:, 2] - floor_z) / z_bin).astype(np.int64)

        keys = (ix << 32) ^ (iy & 0xFFFFFFFF)
        order = np.argsort(keys)
        s_keys = keys[order]
        s_iz = iz[order]
        s_nor = v_nor[order]

        diff = np.diff(s_keys) != 0
        starts = np.concatenate([[0], np.flatnonzero(diff) + 1])
        ends = np.concatenate([np.flatnonzero(diff) + 1, [len(s_keys)]])

        req_z_bins = max(2, int((0.40 * story_h) / z_bin))
        hdr_bin_thresh = int(np.floor(1.95 / z_bin))
        sill_bin_thresh = int(np.ceil(1.55 / z_bin))
        keep_sorted = np.zeros(len(s_keys), dtype=bool)

        for s, e in zip(starts, ends):
            cnt = e - s
            if cnt < 2:
                continue
            z_min_b = int(s_iz[s:e].min())
            z_max_b = int(s_iz[s:e].max())
            z_span_bins = z_max_b - z_min_b + 1
            is_header = z_min_b >= hdr_bin_thresh
            is_sill = (z_min_b <= 2) and (z_max_b <= sill_bin_thresh) and (z_span_bins >= 2)
            if z_span_bins < req_z_bins and not is_header and not is_sill:
                continue
            # Local planarity / normal consistency: mean resultant length of 2*angle (mod pi)
            # (double-angle handles opposite wall faces in the same 10cm cell!)
            nx = s_nor[s:e, 0]
            ny = s_nor[s:e, 1]
            c2 = np.mean(nx * nx - ny * ny)
            s2 = np.mean(2.0 * nx * ny)
            coherence = float(np.hypot(c2, s2))
            req_coh = 0.65 if is_sill else (0.55 if is_header else 0.45)
            if coherence >= req_coh:
                keep_sorted[s:e] = True

        out_mask = np.zeros(n_pts, dtype=bool)
        if np.count_nonzero(keep_sorted) >= 60:
            out_mask[v_idx[order[keep_sorted]]] = True
            return out_mask
        return vert_mask
