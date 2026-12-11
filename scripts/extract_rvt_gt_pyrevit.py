# -*- coding: utf-8 -*-
"""
reisource_scan2bim — pyRevit / Revit 2024-2027 Ground-Truth Extractor
Compatible with IronPython 2.7 (`pyrevit run` default engine) and CPython 3.
Extracts clean metric ground truth from any `.rvt` model:
  Levels, Walls, Doors, Windows, Columns, Beams, Floors, Ceilings, Rooms,
  Ducts, Pipes, Plumbing Fixtures, Casework, and Linked PointCloudInstance metadata.

Usage via CLI (always run against a temp copy so ACCDocs source files are never touched):
    pyrevit run scripts/extract_rvt_gt_pyrevit.py <temp_copy.rvt> --revit=2027 --purge
"""

import io
import json
import math
import os
import traceback

FT_TO_M = 0.3048
FT2_TO_M2 = FT_TO_M * FT_TO_M


def _eid(elem):
    try:
        return str(elem.Id.Value)
    except Exception:
        try:
            return str(elem.Id.IntegerValue)
        except Exception:
            return "0"


def _xyz_to_m(pt):
    return [
        round(float(pt.X) * FT_TO_M, 4),
        round(float(pt.Y) * FT_TO_M, 4),
        round(float(pt.Z) * FT_TO_M, 4),
    ]


def _param_double(elem, bip):
    if elem is None:
        return None
    try:
        p = elem.get_Parameter(bip)
        if p is not None and p.HasValue:
            return float(p.AsDouble())
    except Exception:
        pass
    return None


def _elem_name(elem):
    if elem is None:
        return ""
    try:
        from Autodesk.Revit.DB import BuiltInParameter
        p = elem.get_Parameter(BuiltInParameter.SYMBOL_NAME_PARAM)
        if p is not None and p.HasValue and p.AsString():
            return str(p.AsString())
    except Exception:
        pass
    try:
        return str(elem.Name)
    except Exception:
        return ""


def _bbox_size_m(elem):
    try:
        bb = elem.get_BoundingBox(None)
        if bb is not None:
            return [
                round(abs(float(bb.Max.X - bb.Min.X)) * FT_TO_M, 4),
                round(abs(float(bb.Max.Y - bb.Min.Y)) * FT_TO_M, 4),
                round(abs(float(bb.Max.Z - bb.Min.Z)) * FT_TO_M, 4),
            ]
    except Exception:
        pass
    return None


def _bbox_center_m(elem):
    try:
        bb = elem.get_BoundingBox(None)
        if bb is not None:
            return [
                round(0.5 * float(bb.Min.X + bb.Max.X) * FT_TO_M, 4),
                round(0.5 * float(bb.Min.Y + bb.Max.Y) * FT_TO_M, 4),
                round(float(bb.Min.Z) * FT_TO_M, 4),
            ]
    except Exception:
        pass
    return None


def extract_revit_ground_truth(doc, out_json_path):
    """Extracts structured metric BIM ground truth from an active Autodesk Revit Document."""
    from Autodesk.Revit.DB import (
        BuiltInCategory,
        BuiltInParameter,
        FilteredElementCollector,
        LocationCurve,
        LocationPoint,
        PointCloudInstance,
        WallFunction,
    )

    # 1. Levels
    levels = []
    level_elev_by_id = {}
    for lv in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Levels).WhereElementIsNotElementType():
        elev_m = round(float(lv.Elevation) * FT_TO_M, 4)
        lid = _eid(lv)
        level_elev_by_id[lid] = elev_m
        levels.append({"id": lid, "name": _elem_name(lv), "elevation": elev_m})
    levels.sort(key=lambda x: x["elevation"])

    # 2. Walls
    walls = []
    for w in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Walls).WhereElementIsNotElementType():
        try:
            loc = w.Location
            if not isinstance(loc, LocationCurve):
                continue
            c = loc.Curve
            p0 = _xyz_to_m(c.GetEndPoint(0))
            p1 = _xyz_to_m(c.GetEndPoint(1))
            length_m = round(float(c.Length) * FT_TO_M, 4)
            if length_m < 0.05:
                continue

            h_ft = _param_double(w, BuiltInParameter.WALL_USER_HEIGHT_PARAM)
            bb_sz = _bbox_size_m(w)
            height_m = round(h_ft * FT_TO_M, 4) if (h_ft is not None and h_ft > 0.1) else (bb_sz[2] if bb_sz else 3.0)
            thk_m = round(float(w.Width) * FT_TO_M, 4) if hasattr(w, "Width") and w.Width > 0 else 0.15

            base_z = p0[2]
            try:
                bl = doc.GetElement(w.LevelId)
                if bl is not None and hasattr(bl, "Elevation"):
                    b_off = _param_double(w, BuiltInParameter.WALL_BASE_OFFSET) or 0.0
                    base_z = round((float(bl.Elevation) + b_off) * FT_TO_M, 4)
            except Exception:
                pass

            wt = doc.GetElement(w.GetTypeId())
            wt_name = _elem_name(wt)
            is_ext = None
            try:
                if wt is not None and hasattr(wt, "Function"):
                    fn = wt.Function
                    if fn == WallFunction.Exterior or fn == WallFunction.Foundation or fn == WallFunction.Retaining:
                        is_ext = True
                    elif fn == WallFunction.Interior:
                        is_ext = False
            except Exception:
                pass
            if is_ext is None:
                low = wt_name.lower()
                if any(k in low for k in ("ext", "demis", "facade", "brick", "cmu", "concrete")):
                    is_ext = True
                elif any(k in low for k in ("int", "part", "stud", "gwb", "furr")):
                    is_ext = False

            walls.append({
                "id": _eid(w),
                "name": wt_name,
                "start": p0[:2],
                "end": p1[:2],
                "base_z": base_z,
                "length": length_m,
                "thickness": thk_m,
                "height": height_m,
                "is_external": is_ext,
            })
        except Exception:
            continue

    # 3. Doors & Windows
    def _collect_openings(bic, is_window=False):
        out = []
        for fi in FilteredElementCollector(doc).OfCategory(bic).WhereElementIsNotElementType():
            try:
                loc = fi.Location
                if isinstance(loc, LocationPoint):
                    pos = _xyz_to_m(loc.Point)
                else:
                    pos = _bbox_center_m(fi)
                if pos is None:
                    continue
                sym = doc.GetElement(fi.GetTypeId())
                w_ft = (
                    _param_double(fi, BuiltInParameter.WINDOW_WIDTH if is_window else BuiltInParameter.DOOR_WIDTH)
                    or _param_double(sym, BuiltInParameter.WINDOW_WIDTH if is_window else BuiltInParameter.DOOR_WIDTH)
                    or _param_double(sym, BuiltInParameter.FAMILY_WIDTH_PARAM)
                    or _param_double(fi, BuiltInParameter.FAMILY_WIDTH_PARAM)
                )
                h_ft = (
                    _param_double(fi, BuiltInParameter.WINDOW_HEIGHT if is_window else BuiltInParameter.DOOR_HEIGHT)
                    or _param_double(sym, BuiltInParameter.WINDOW_HEIGHT if is_window else BuiltInParameter.DOOR_HEIGHT)
                    or _param_double(sym, BuiltInParameter.FAMILY_HEIGHT_PARAM)
                    or _param_double(fi, BuiltInParameter.FAMILY_HEIGHT_PARAM)
                )
                sill_ft = _param_double(fi, BuiltInParameter.INSTANCE_SILL_HEIGHT_PARAM)
                bb_sz = _bbox_size_m(fi)
                width_m = round(w_ft * FT_TO_M, 4) if (w_ft and w_ft > 0.1) else (round(max(bb_sz[0], bb_sz[1]), 4) if bb_sz else None)
                height_m = round(h_ft * FT_TO_M, 4) if (h_ft and h_ft > 0.1) else (bb_sz[2] if bb_sz else None)
                host_id = _eid(fi.Host) if hasattr(fi, "Host") and fi.Host is not None else None
                entry = {
                    "id": _eid(fi),
                    "name": _elem_name(sym) or _elem_name(fi),
                    "pos": pos,
                    "host_id": host_id,
                }
                if width_m is not None and 0.25 <= width_m <= 6.0:
                    entry["width"] = width_m
                if height_m is not None and 0.25 <= height_m <= 5.0:
                    entry["height"] = height_m
                if sill_ft is not None:
                    entry["sill_m"] = round(sill_ft * FT_TO_M, 4)
                out.append(entry)
            except Exception:
                continue
        return out

    doors = _collect_openings(BuiltInCategory.OST_Doors, is_window=False)
    windows = _collect_openings(BuiltInCategory.OST_Windows, is_window=True)

    # 4. Structural & Architectural Columns
    columns = []
    for bic in (BuiltInCategory.OST_StructuralColumns, BuiltInCategory.OST_Columns):
        for col in FilteredElementCollector(doc).OfCategory(bic).WhereElementIsNotElementType():
            try:
                loc = col.Location
                pos = _xyz_to_m(loc.Point) if isinstance(loc, LocationPoint) else _bbox_center_m(col)
                if pos is None:
                    continue
                bb_sz = _bbox_size_m(col) or [0.3, 0.3, 3.0]
                sym = doc.GetElement(col.GetTypeId())
                columns.append({
                    "id": _eid(col),
                    "name": _elem_name(sym) or _elem_name(col),
                    "pos": pos,
                    "width": round(min(bb_sz[0], bb_sz[1]), 4),
                    "depth": round(max(bb_sz[0], bb_sz[1]), 4),
                    "height": bb_sz[2],
                })
            except Exception:
                continue

    # 5. Structural Beams / Framing
    beams = []
    for bm in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_StructuralFraming).WhereElementIsNotElementType():
        try:
            loc = bm.Location
            sym = doc.GetElement(bm.GetTypeId())
            bb_sz = _bbox_size_m(bm)
            entry = {"id": _eid(bm), "name": _elem_name(sym) or _elem_name(bm)}
            if isinstance(loc, LocationCurve):
                c = loc.Curve
                entry["start"] = _xyz_to_m(c.GetEndPoint(0))
                entry["end"] = _xyz_to_m(c.GetEndPoint(1))
                entry["length"] = round(float(c.Length) * FT_TO_M, 4)
            else:
                entry["pos"] = _bbox_center_m(bm)
            w_ft = _param_double(sym, BuiltInParameter.STRUCTURAL_SECTION_COMMON_WIDTH)
            h_ft = _param_double(sym, BuiltInParameter.STRUCTURAL_SECTION_COMMON_HEIGHT)
            if w_ft and w_ft > 0.05:
                entry["width"] = round(w_ft * FT_TO_M, 4)
            elif bb_sz:
                entry["width"] = round(min(bb_sz[0], bb_sz[1]), 4)
            if h_ft and h_ft > 0.05:
                entry["depth"] = round(h_ft * FT_TO_M, 4)
            elif bb_sz:
                entry["depth"] = bb_sz[2]
            beams.append(entry)
        except Exception:
            continue

    # 6. Floors & Ceilings
    def _collect_slabs(bic):
        out = []
        for s in FilteredElementCollector(doc).OfCategory(bic).WhereElementIsNotElementType():
            try:
                st = doc.GetElement(s.GetTypeId())
                thk_ft = _param_double(s, BuiltInParameter.FLOOR_ATTR_THICKNESS_PARAM) or _param_double(st, BuiltInParameter.FLOOR_ATTR_THICKNESS_PARAM)
                if thk_ft is None and st is not None and hasattr(st, "GetCompoundStructure"):
                    cs = st.GetCompoundStructure()
                    if cs is not None:
                        thk_ft = float(cs.GetWidth())
                area_ft2 = _param_double(s, BuiltInParameter.HOST_AREA_COMPUTED)
                bb = s.get_BoundingBox(None)
                out.append({
                    "id": _eid(s),
                    "name": _elem_name(st) or _elem_name(s),
                    "thickness": round(thk_ft * FT_TO_M, 4) if (thk_ft and thk_ft > 0.01) else None,
                    "area_m2": round(area_ft2 * FT2_TO_M2, 2) if (area_ft2 and area_ft2 > 0) else None,
                    "elevation_top": round(float(bb.Max.Z) * FT_TO_M, 4) if bb is not None else None,
                })
            except Exception:
                continue
        return out

    floors = _collect_slabs(BuiltInCategory.OST_Floors)
    ceilings = _collect_slabs(BuiltInCategory.OST_Ceilings)

    # 7. Rooms
    rooms = []
    for rm in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Rooms).WhereElementIsNotElementType():
        try:
            area_ft2 = float(rm.Area) if hasattr(rm, "Area") else 0.0
            if area_ft2 <= 1.0:
                continue
            loc = rm.Location
            pos = _xyz_to_m(loc.Point) if isinstance(loc, LocationPoint) else _bbox_center_m(rm)
            rooms.append({
                "id": _eid(rm),
                "name": _elem_name(rm),
                "area_m2": round(area_ft2 * FT2_TO_M2, 2),
                "pos": pos,
            })
        except Exception:
            continue

    # 8. MEP Ducts & Pipes
    def _collect_mep(bic, is_pipe=False):
        out = []
        for el in FilteredElementCollector(doc).OfCategory(bic).WhereElementIsNotElementType():
            try:
                loc = el.Location
                if not isinstance(loc, LocationCurve):
                    continue
                c = loc.Curve
                entry = {
                    "id": _eid(el),
                    "start": _xyz_to_m(c.GetEndPoint(0)),
                    "end": _xyz_to_m(c.GetEndPoint(1)),
                    "length": round(float(c.Length) * FT_TO_M, 4),
                }
                if is_pipe:
                    d_ft = _param_double(el, BuiltInParameter.RBS_PIPE_DIAMETER_PARAM)
                    if d_ft and d_ft > 0:
                        entry["diameter"] = round(d_ft * FT_TO_M, 4)
                else:
                    w_ft = _param_double(el, BuiltInParameter.RBS_CURVE_WIDTH_PARAM)
                    h_ft = _param_double(el, BuiltInParameter.RBS_CURVE_HEIGHT_PARAM)
                    d_ft = _param_double(el, BuiltInParameter.RBS_CURVE_DIAMETER_PARAM)
                    if w_ft and w_ft > 0:
                        entry["width"] = round(w_ft * FT_TO_M, 4)
                    if h_ft and h_ft > 0:
                        entry["height"] = round(h_ft * FT_TO_M, 4)
                    if d_ft and d_ft > 0:
                        entry["diameter"] = round(d_ft * FT_TO_M, 4)
                out.append(entry)
            except Exception:
                continue
        return out

    ducts = _collect_mep(BuiltInCategory.OST_DuctCurves, is_pipe=False)
    pipes = _collect_mep(BuiltInCategory.OST_PipeCurves, is_pipe=True)

    # 9. Plumbing Fixtures & Casework
    def _collect_simple(bic):
        out = []
        for fi in FilteredElementCollector(doc).OfCategory(bic).WhereElementIsNotElementType():
            try:
                loc = fi.Location
                pos = _xyz_to_m(loc.Point) if isinstance(loc, LocationPoint) else _bbox_center_m(fi)
                if pos is None:
                    continue
                sym = doc.GetElement(fi.GetTypeId())
                out.append({
                    "id": _eid(fi),
                    "name": _elem_name(sym) or _elem_name(fi),
                    "pos": pos,
                    "size": _bbox_size_m(fi),
                })
            except Exception:
                continue
        return out

    plumbing = _collect_simple(BuiltInCategory.OST_PlumbingFixtures)
    casework = _collect_simple(BuiltInCategory.OST_Casework)

    # 10. Linked PointCloudInstances (.rcp / .rcs)
    point_clouds = []
    for pc in FilteredElementCollector(doc).OfClass(PointCloudInstance).WhereElementIsNotElementType():
        try:
            pc_type = doc.GetElement(pc.GetTypeId())
            bb = pc.get_BoundingBox(None)
            tf = pc.GetTotalTransform()
            bx_raw = [float(tf.BasisX.X), float(tf.BasisX.Y), float(tf.BasisX.Z)]
            by_raw = [float(tf.BasisY.X), float(tf.BasisY.Y), float(tf.BasisY.Z)]
            sx = math.sqrt(bx_raw[0] ** 2 + bx_raw[1] ** 2 + bx_raw[2] ** 2) or 1.0
            sy = math.sqrt(by_raw[0] ** 2 + by_raw[1] ** 2 + by_raw[2] ** 2) or 1.0
            info = {
                "id": _eid(pc),
                "name": _elem_name(pc_type) or _elem_name(pc),
                "origin_m": _xyz_to_m(tf.Origin),
                "basis_x": [round(v / sx, 6) for v in bx_raw],
                "basis_y": [round(v / sy, 6) for v in by_raw],
                "scale": round(sx, 6),
                "bbox_min_m": _xyz_to_m(bb.Min) if bb is not None else None,
                "bbox_max_m": _xyz_to_m(bb.Max) if bb is not None else None,
            }
            try:
                from Autodesk.Revit.DB import ModelPathUtils
                mp = pc_type.GetPath()
                if mp is not None:
                    info["linked_path"] = str(ModelPathUtils.ConvertModelPathToUserVisiblePath(mp))
            except Exception:
                pass
            point_clouds.append(info)
        except Exception:
            continue

    data = {
        "project": str(doc.Title),
        "counts": {
            "levels": len(levels),
            "walls": len(walls),
            "doors": len(doors),
            "windows": len(windows),
            "columns": len(columns),
            "beams": len(beams),
            "floors": len(floors),
            "ceilings": len(ceilings),
            "rooms": len(rooms),
            "ducts": len(ducts),
            "pipes": len(pipes),
            "plumbing": len(plumbing),
            "casework": len(casework),
            "point_clouds": len(point_clouds),
        },
        "levels": levels,
        "walls": walls,
        "doors": doors,
        "windows": windows,
        "columns": columns,
        "beams": beams,
        "floors": floors,
        "ceilings": ceilings,
        "rooms": rooms,
        "ducts": ducts,
        "pipes": pipes,
        "plumbing": plumbing,
        "casework": casework,
        "point_clouds": point_clouds,
    }

    out_dir = os.path.dirname(os.path.abspath(out_json_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with io.open(out_json_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2))
    return data


def _safe_slug(name):
    out = []
    for ch in str(name).lower():
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "revit_model"


def _run_in_revit():
    out_dir = os.environ.get(
        "S2B_OUT_DIR",
        os.path.join(os.path.expanduser("~"), "Desktop", "s2b_rvt_gt"),
    )
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    uiapp = __revit__  # noqa: F821
    app = uiapp.Application

    # Auto-dismiss modal dialogs (e.g. unresolved external links, worksharing notices) & warnings
    _dlg_handler = None
    _fail_handler = None
    try:
        from System import EventHandler
        from Autodesk.Revit.UI.Events import DialogBoxShowingEventArgs
        from Autodesk.Revit.DB.Events import FailuresProcessingEventArgs
        from Autodesk.Revit.DB import FailureProcessingResult

        def _on_dialog(sender, args):
            try:
                did = str(getattr(args, "DialogId", "") or "")
                # 1002 = "Ignore and continue opening the project" (avoid 1001 "Open Manage Links")
                if "Unresolved_References" in did or "Missing" in did or "Links" in did:
                    args.OverrideResult(1002)
                    return
                if "TaskDialog_Worksharing" in did or "Detach" in did:
                    args.OverrideResult(1001)
                    return
                # Default OK (1) / Close (8)
                args.OverrideResult(1)
            except Exception:
                pass

        def _on_failures(sender, args):
            try:
                fa = args.GetFailuresAccessor()
                fa.DeleteAllWarnings()
                args.SetProcessingResult(FailureProcessingResult.Continue)
            except Exception:
                pass

        _dlg_handler = EventHandler[DialogBoxShowingEventArgs](_on_dialog)
        _fail_handler = EventHandler[FailuresProcessingEventArgs](_on_failures)
        uiapp.DialogBoxShowing += _dlg_handler
        app.FailuresProcessing += _fail_handler
    except Exception:
        pass

    # Support both `pyrevit run ... --models=...` (sets __models__) and interactive/single-model runs
    models = []
    try:
        m_var = __models__  # noqa: F821
        if m_var:
            models = list(m_var)
    except NameError:
        pass

    try:
        if models:
            from Autodesk.Revit.DB import (
                BasicFileInfo,
                DetachFromCentralOption,
                ModelPathUtils,
                OpenOptions,
                WorksetConfiguration,
                WorksetConfigurationOption,
            )
            for m_path in models:
                slug = _safe_slug(os.path.splitext(os.path.basename(m_path))[0])
                log_path = os.path.join(out_dir, "{0}_status.txt".format(slug))
                doc = None
                try:
                    opts = OpenOptions()
                    opts.Audit = False
                    is_ws = False
                    try:
                        bfi = BasicFileInfo.Extract(m_path)
                        is_ws = bool(bfi.IsWorkshared)
                    except Exception:
                        is_ws = False
                    if is_ws:
                        opts.DetachFromCentralOption = DetachFromCentralOption.DetachAndPreserveWorksets
                        ws_cfg = WorksetConfiguration(WorksetConfigurationOption.OpenAllWorksets)
                        opts.SetOpenWorksetsConfiguration(ws_cfg)
                    else:
                        opts.DetachFromCentralOption = DetachFromCentralOption.DoNotDetach
                    mp = ModelPathUtils.ConvertUserVisiblePathToModelPath(m_path)
                    doc = app.OpenDocumentFile(mp, opts)
                    out_json = os.path.join(out_dir, "{0}_rvt_gt.json".format(slug))
                    res = extract_revit_ground_truth(doc, out_json)
                    with io.open(log_path, "w", encoding="utf-8") as lf:
                        lf.write("OK {0}\n".format(json.dumps(res["counts"])))
                except Exception:
                    with io.open(log_path, "w", encoding="utf-8") as lf:
                        lf.write("ERROR\n" + traceback.format_exc())
                finally:
                    if doc is not None:
                        try:
                            doc.Close(False)
                        except Exception:
                            pass
        elif uiapp.ActiveUIDocument is not None and uiapp.ActiveUIDocument.Document is not None:
            doc = uiapp.ActiveUIDocument.Document
            slug = _safe_slug(doc.Title)
            out_json = os.path.join(out_dir, "{0}_rvt_gt.json".format(slug))
            log_path = os.path.join(out_dir, "{0}_status.txt".format(slug))
            try:
                res = extract_revit_ground_truth(doc, out_json)
                with io.open(log_path, "w", encoding="utf-8") as lf:
                    lf.write("OK {0}\n".format(json.dumps(res["counts"])))
            except Exception:
                with io.open(log_path, "w", encoding="utf-8") as lf:
                    lf.write("ERROR\n" + traceback.format_exc())
    finally:
        try:
            if _dlg_handler is not None:
                uiapp.DialogBoxShowing -= _dlg_handler
            if _fail_handler is not None:
                app.FailuresProcessing -= _fail_handler
        except Exception:
            pass


if __name__ == "__main__":
    try:
        __revit__  # noqa: F821
        _run_in_revit()
    except NameError:
        print("Run via `pyrevit run scripts/extract_rvt_gt_pyrevit.py <model.rvt> --revit=2027 --purge` or inside Revit.")
