# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Direct Autodesk ReCap (.rcp / .rcs) Point-Cloud Extractor via Revit 2024–2027
Eliminates manual ReCap -> E57 conversion by using Revit's native PointCloudEngine API
(`PointCloudType.Create` + `PointCloudInstance.GetPoints`) inside `pyrevit run`.

Environment variables:
  S2B_RCP_PATH    : Absolute path to input .rcp or .rcs file
  S2B_OUT_XYZ_BIN : Absolute path to output float32 binary file (N x 3 metric meters)
  S2B_OUT_RGB_BIN : Optional path to output uint8 binary file (N x 3 RGB 0..255)
  S2B_OUT_META    : Path to output JSON status & metadata
  S2B_MAX_POINTS  : Target point budget (default: 3000000)

Usage:
  pyrevit run scripts/extract_rcp_points_pyrevit.py --revit=2027 --purge
"""

import array
import io
import json
import math
import os
import traceback

FT_TO_M = 0.3048


def _make_box_filter(min_x, min_y, min_z, max_x, max_y, max_z):
    from System.Collections.Generic import List
    from Autodesk.Revit.DB import Plane, XYZ
    from Autodesk.Revit.DB.PointClouds import PointCloudFilterFactory

    planes = List[Plane]()
    # Normal points INWARD into the accepted region for MultiPlaneFilter
    planes.Add(Plane.CreateByNormalAndOrigin(XYZ(1.0, 0.0, 0.0), XYZ(min_x, 0.0, 0.0)))
    planes.Add(Plane.CreateByNormalAndOrigin(XYZ(-1.0, 0.0, 0.0), XYZ(max_x, 0.0, 0.0)))
    planes.Add(Plane.CreateByNormalAndOrigin(XYZ(0.0, 1.0, 0.0), XYZ(0.0, min_y, 0.0)))
    planes.Add(Plane.CreateByNormalAndOrigin(XYZ(0.0, -1.0, 0.0), XYZ(0.0, max_y, 0.0)))
    planes.Add(Plane.CreateByNormalAndOrigin(XYZ(0.0, 0.0, 1.0), XYZ(0.0, 0.0, min_z)))
    planes.Add(Plane.CreateByNormalAndOrigin(XYZ(0.0, 0.0, -1.0), XYZ(0.0, 0.0, max_z)))
    return PointCloudFilterFactory.CreateMultiPlaneFilter(planes)


def _extract_rcp_in_revit():
    rcp_path = os.environ.get("S2B_RCP_PATH", "").strip()
    out_xyz = os.environ.get("S2B_OUT_XYZ_BIN", "").strip()
    out_rgb = os.environ.get("S2B_OUT_RGB_BIN", "").strip()
    out_meta = os.environ.get("S2B_OUT_META", "").strip()
    max_points = int(os.environ.get("S2B_MAX_POINTS", "3000000"))

    if not rcp_path or not out_xyz or not out_meta:
        return

    uiapp = __revit__  # noqa: F821
    app = uiapp.Application
    doc = None
    try:
        from Autodesk.Revit.DB import (
            PointCloudInstance,
            PointCloudType,
            Transaction,
            Transform,
            UnitSystem,
        )

        # Create a clean temporary blank Revit document in memory (never saved)
        doc = app.NewProjectDocument(UnitSystem.Imperial)
        t = Transaction(doc, "Link ReCap Point Cloud")
        t.Start()
        ext = os.path.splitext(rcp_path)[1].lower().lstrip(".")
        engine_id = "rcp" if ext in ("rcp", "rcs") else ext
        pc_type = PointCloudType.Create(doc, engine_id, rcp_path)
        pc_inst = PointCloudInstance.Create(doc, pc_type.Id, Transform.Identity)
        t.Commit()

        bb = pc_inst.get_BoundingBox(None)
        if bb is None:
            raise RuntimeError("PointCloudInstance returned empty BoundingBox.")

        # Revit API contract for PointCloudInstance.GetPoints(filter, avgDist, numPoints):
        #  - `filter` planes and `avgDist` are in REVIT DOCUMENT FEET (`bb.Min..bb.Max`).
        #  - Returned `CloudPoint` X/Y/Z are in POINT-CLOUD LOCAL UNITS (meters if BasisX norm ~3.28084,
        #    feet if BasisX norm ~1.0). Multiply by `s_to_m = norm(BasisX) * FT_TO_M` for exact meters.
        tf = pc_inst.GetTotalTransform()
        scale_local_to_ft = math.sqrt(tf.BasisX.X ** 2 + tf.BasisX.Y ** 2 + tf.BasisX.Z ** 2) or 1.0
        s_to_m = scale_local_to_ft * FT_TO_M

        x0, y0, z0 = float(bb.Min.X), float(bb.Min.Y), float(bb.Min.Z)
        x1, y1, z1 = float(bb.Max.X), float(bb.Max.Y), float(bb.Max.Z)
        dx = max(1.0, x1 - x0)
        dy = max(1.0, y1 - y0)

        # Revit caps a single GetPoints() call at 1,000,000 points.
        # Subdivide XY footprint (in Revit feet) into tiles to collect up to `max_points` uniformly.
        n_tiles_target = max(1, int(math.ceil(float(max_points) / 850000.0)))
        nx = max(1, int(math.ceil(math.sqrt(n_tiles_target * (dx / max(dy, 1e-3))))))
        ny = max(1, int(math.ceil(float(n_tiles_target) / float(nx))))
        per_tile_cap = min(950000, max(100000, int(math.ceil(float(max_points) / float(nx * ny))) + 50000))
        avg_dist_ft = 0.05  # ~15 mm target spacing in Revit feet

        xyz_buf = array.array("f")
        rgb_buf = array.array("B") if out_rgb else None
        total_pts = 0
        pad = 0.5  # ft safety pad on outer bounds

        for ix in range(nx):
            tx0 = (x0 - pad) if ix == 0 else (x0 + (dx * ix) / nx)
            tx1 = (x1 + pad) if ix == nx - 1 else (x0 + (dx * (ix + 1)) / nx)
            for iy in range(ny):
                ty0 = (y0 - pad) if iy == 0 else (y0 + (dy * iy) / ny)
                ty1 = (y1 + pad) if iy == ny - 1 else (y0 + (dy * (iy + 1)) / ny)
                flt = _make_box_filter(tx0, ty0, z0 - pad, tx1, ty1, z1 + pad)
                pts_coll = pc_inst.GetPoints(flt, avg_dist_ft, per_tile_cap)
                if pts_coll is None:
                    continue
                for pt in pts_coll:
                    xyz_buf.append(float(pt.X) * s_to_m)
                    xyz_buf.append(float(pt.Y) * s_to_m)
                    xyz_buf.append(float(pt.Z) * s_to_m)
                    if rgb_buf is not None:
                        c = int(pt.Color)
                        rgb_buf.append(c & 0xFF)
                        rgb_buf.append((c >> 8) & 0xFF)
                        rgb_buf.append((c >> 16) & 0xFF)
                    total_pts += 1

        out_dir = os.path.dirname(os.path.abspath(out_xyz))
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        with open(out_xyz, "wb") as f:
            xyz_buf.tofile(f)
        if rgb_buf is not None and out_rgb:
            with open(out_rgb, "wb") as f:
                rgb_buf.tofile(f)

        meta = {
            "status": "OK",
            "source": rcp_path,
            "point_count": total_pts,
            "scale_local_to_m": round(s_to_m, 6),
            "tiles": [nx, ny],
            "bbox_min_m": [round(x0 * FT_TO_M, 4), round(y0 * FT_TO_M, 4), round(z0 * FT_TO_M, 4)],
            "bbox_max_m": [round(x1 * FT_TO_M, 4), round(y1 * FT_TO_M, 4), round(z1 * FT_TO_M, 4)],
        }
        with io.open(out_meta, "w", encoding="utf-8") as mf:
            mf.write(json.dumps(meta, indent=2))
    except Exception:
        meta = {"status": "ERROR", "source": rcp_path, "traceback": traceback.format_exc()}
        with io.open(out_meta, "w", encoding="utf-8") as mf:
            mf.write(json.dumps(meta, indent=2))
    finally:
        if doc is not None:
            try:
                doc.Close(False)
            except Exception:
                pass


if __name__ == "__main__":
    try:
        __revit__  # noqa: F821
        _extract_rcp_in_revit()
    except NameError:
        print("Run via `pyrevit run scripts/extract_rcp_points_pyrevit.py --revit=2027 --purge` with S2B_RCP_PATH set.")
