# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Native IFC4 & Revit Exporter
Translates geometric manifests into strict IFC4 standards and IronPython 2.7 / CPython 3
compatible Autodesk Revit 2024–2027 automation scripts (`build_<project>_revit.py`).
"""

import datetime
import json


class BIMModelExporter:
    def __init__(self, manifest):
        self.manifest = manifest

    def export_revit_script(self, out_script_path):
        """
        Generates a self-contained IronPython 2.7 + CPython 3 compatible pyRevit / Revit API
        automation script supporting both interactive Revit execution AND headless `.rvt`
        generation via `pyrevit run <script.py> --revit=2027 --purge` with `S2B_SAVE_RVT`.
        """
        manifest_json = json.dumps(self.manifest, indent=2)
        gen_time = datetime.datetime.now().isoformat()
        proj_name = self.manifest.get("project", "Scan2BIM")

        template = r'''# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Native Autodesk Revit 2024–2027 Automation Generator
Generated: __GEN_TIME__
Project: __PROJECT_NAME__

Usage:
  1. Interactive in Revit: run inside pyRevit / Revit Python Shell on an open project.
  2. Headless CLI build:
       set S2B_SAVE_RVT=C:/path/to/output_model.rvt
       pyrevit run <this_script.py> --revit=2027 --purge
"""

import io
import json
import math
import os
import traceback

try:
    import clr
    clr.AddReference("RevitAPI")
    from Autodesk.Revit.DB import (
        BuiltInCategory,
        BuiltInParameter,
        CurveLoop,
        DirectShape,
        ElementId,
        FilteredElementCollector,
        Floor,
        GeometryCreationUtilities,
        Level,
        Line,
        SaveAsOptions,
        Structure,
        Transaction,
        UnitSystem,
        Wall,
        XYZ,
    )
    from System.Collections.Generic import List
    IN_REVIT = True
except Exception:
    IN_REVIT = False

M_TO_FT = 3.280839895
MANIFEST_DATA = json.loads(r"""__MANIFEST_JSON__""")


def m2ft(val):
    return float(val) * M_TO_FT


def _get_type_name(elem):
    try:
        p = elem.get_Parameter(BuiltInParameter.SYMBOL_NAME_PARAM)
        if p is not None and p.HasValue and p.AsString():
            return str(p.AsString())
    except Exception:
        pass
    try:
        return str(elem.Name)
    except Exception:
        return ""


def get_or_create_exact_wall_type(doc, target_thickness_m, wall_type_hint="Interior", _cache=None):
    thk_mm = int(round(float(target_thickness_m) * 1000.0))
    type_name = "AsBuilt_Wall_{0}mm".format(thk_mm)
    if _cache is not None and type_name in _cache:
        return _cache[type_name]
    for wt in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Walls).WhereElementIsElementType():
        if _get_type_name(wt) == type_name:
            if _cache is not None:
                _cache[type_name] = wt
            return wt
    target_ft = m2ft(target_thickness_m)
    best, best_diff = None, float("inf")
    for wt in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Walls).WhereElementIsElementType():
        try:
            if not hasattr(wt, "Width"):
                continue
            cs = wt.GetCompoundStructure()
            if cs is None:
                continue
            diff = abs(float(wt.Width) - target_ft)
            if diff < best_diff:
                best_diff, best = diff, wt
        except Exception:
            continue
    if best is None:
        return None
    try:
        new_wt = best.Duplicate(type_name)
        cs = new_wt.GetCompoundStructure()
        if cs is not None:
            layers = list(cs.GetLayers())
            if layers:
                other_ft = sum(float(l.Width) for l in layers[1:])
                cs.SetLayerWidth(0, max(m2ft(0.01), target_ft - other_ft))
                new_wt.SetCompoundStructure(cs)
        if _cache is not None:
            _cache[type_name] = new_wt
        return new_wt
    except Exception:
        return best


def _create_box_directshape(doc, center_xyz, length_ft, width_ft, height_ft, ux, uy, bic, name):
    """Creates a clean oriented rectangular DirectShape prism in Revit."""
    hl = 0.5 * max(0.05, length_ft)
    hw = 0.5 * max(0.05, width_ft)
    hh = 0.5 * max(0.05, height_ft)
    nx, ny = -uy, ux
    cx, cy, cz = center_xyz.X, center_xyz.Y, center_xyz.Z - hh
    corners = [
        XYZ(cx - hl * ux - hw * nx, cy - hl * uy - hw * ny, cz),
        XYZ(cx + hl * ux - hw * nx, cy + hl * uy - hw * ny, cz),
        XYZ(cx + hl * ux + hw * nx, cy + hl * uy + hw * ny, cz),
        XYZ(cx - hl * ux + hw * nx, cy - hl * uy + hw * ny, cz),
    ]
    loop = CurveLoop()
    for i in range(4):
        loop.Append(Line.CreateBound(corners[i], corners[(i + 1) % 4]))
    loops = List[CurveLoop]()
    loops.Add(loop)
    solid = GeometryCreationUtilities.CreateExtrusionGeometry(loops, XYZ.BasisZ, 2.0 * hh)
    ds = DirectShape.CreateElement(doc, ElementId(bic))
    ds.SetShape([solid])
    ds.Name = str(name)
    return ds


def build_model(doc):
    counts = {
        "levels": 0, "slabs": 0, "walls": 0, "doors": 0, "windows": 0,
        "columns": 0, "beams": 0, "mep_runs": 0, "custom_elements": 0,
    }
    t = Transaction(doc, "reisource_scan2bim - Build Model")
    t.Start()

    existing_lvls = {}
    for l in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Levels).WhereElementIsNotElementType():
        existing_lvls[_get_type_name(l)] = l

    level_map = {}
    base_level = None
    for lvl_info in MANIFEST_DATA.get("levels", []):
        lname = str(lvl_info["name"])
        lvl = existing_lvls.get(lname)
        if lvl is None:
            lvl = Level.Create(doc, m2ft(lvl_info["elevation"]))
            try:
                lvl.Name = lname
            except Exception:
                pass
            counts["levels"] += 1
        level_map[lvl_info.get("id", lname)] = lvl
        level_map[lname] = lvl
        if base_level is None:
            base_level = lvl
    if base_level is None:
        base_level = Level.Create(doc, 0.0)
        try:
            base_level.Name = "01_Ground Floor"
        except Exception:
            pass

    def _get_lvl(item):
        return level_map.get(item.get("level_id") or item.get("level_name"), base_level)

    # 1. Floor Slabs
    floor_type = FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Floors).WhereElementIsElementType().FirstElement()
    if floor_type is not None:
        for s in MANIFEST_DATA.get("slabs", MANIFEST_DATA.get("floors", [])):
            try:
                lvl = _get_lvl(s)
                elev = m2ft(s.get("elevation_top", s.get("elevation", 0.0)))
                poly = s.get("polygon") or [
                    [s["x_min"], s["y_min"]], [s["x_max"], s["y_min"]],
                    [s["x_max"], s["y_max"]], [s["x_min"], s["y_max"]],
                ]
                loop = CurveLoop()
                for i in range(len(poly)):
                    pa, pb = poly[i], poly[(i + 1) % len(poly)]
                    p_a = XYZ(m2ft(pa[0]), m2ft(pa[1]), elev)
                    p_b = XYZ(m2ft(pb[0]), m2ft(pb[1]), elev)
                    if p_a.DistanceTo(p_b) > 0.02:
                        loop.Append(Line.CreateBound(p_a, p_b))
                loops = List[CurveLoop]()
                loops.Add(loop)
                Floor.Create(doc, loops, floor_type.Id, lvl.Id)
                counts["slabs"] += 1
            except Exception:
                continue

    # 2. Native Walls (with exact as-built thickness WallTypes)
    created_walls = {}
    wall_levels = {}
    wall_type_cache = {}
    for w in MANIFEST_DATA.get("walls", []):
        try:
            p1 = w.get("start", w.get("p1"))
            p2 = w.get("end", w.get("p2"))
            z_ft = m2ft(w.get("base_elevation", w.get("base_z", 0.0)))
            pa = XYZ(m2ft(p1[0]), m2ft(p1[1]), z_ft)
            pb = XYZ(m2ft(p2[0]), m2ft(p2[1]), z_ft)
            if pa.DistanceTo(pb) < 0.1:
                continue
            lvl = _get_lvl(w)
            wt = get_or_create_exact_wall_type(doc, w.get("thickness", 0.127), w.get("type", "Interior"), _cache=wall_type_cache)
            if wt is not None:
                w_el = Wall.Create(doc, Line.CreateBound(pa, pb), wt.Id, lvl.Id, max(0.5, m2ft(w["height"])), 0.0, False, False)
                created_walls[w["id"]] = w_el
                wall_levels[w["id"]] = lvl
                counts["walls"] += 1
        except Exception:
            continue

    doc.Regenerate()

    # 3. Doors (exact-dimension parametric duplicated FamilyTypes)
    def _set_param_ft(elem, bips, val_ft):
        for bip in bips:
            try:
                p = elem.get_Parameter(bip)
                if p is not None and not p.IsReadOnly:
                    p.Set(float(val_ft))
                    return True
            except Exception:
                continue
        return False

    def _get_or_create_sized_symbol(base_sym, width_m, height_m, is_window=False, tag="", _cache=None):
        if base_sym is None:
            return None
        w_in = round(float(width_m) * M_TO_FT * 12.0 * 2.0) / 2.0
        h_in = round(float(height_m) * M_TO_FT * 12.0 * 2.0) / 2.0
        prefix = "S2B_Win" if is_window else "S2B_Door"
        suffix = ("_" + str(tag)) if tag else ""
        tname = "{0}_{1:g}x{2:g}in{3}".format(prefix, w_in, h_in, suffix)
        if _cache is not None and tname in _cache:
            return _cache[tname]
        bic = BuiltInCategory.OST_Windows if is_window else BuiltInCategory.OST_Doors
        for sym in FilteredElementCollector(doc).OfCategory(bic).WhereElementIsElementType():
            try:
                if sym.Name == tname:
                    if not sym.IsActive:
                        sym.Activate()
                    if _cache is not None:
                        _cache[tname] = sym
                    return sym
            except Exception:
                continue
        try:
            new_sym = base_sym.Duplicate(tname)
            w_bips = [BuiltInParameter.WINDOW_WIDTH, BuiltInParameter.FAMILY_WIDTH_PARAM] if is_window else [BuiltInParameter.DOOR_WIDTH, BuiltInParameter.FAMILY_WIDTH_PARAM]
            h_bips = [BuiltInParameter.WINDOW_HEIGHT, BuiltInParameter.FAMILY_HEIGHT_PARAM] if is_window else [BuiltInParameter.DOOR_HEIGHT, BuiltInParameter.FAMILY_HEIGHT_PARAM]
            _set_param_ft(new_sym, w_bips, m2ft(width_m))
            _set_param_ft(new_sym, h_bips, m2ft(height_m))
            if not new_sym.IsActive:
                new_sym.Activate()
            doc.Regenerate()
            if _cache is not None:
                _cache[tname] = new_sym
            return new_sym
        except Exception:
            if not base_sym.IsActive:
                base_sym.Activate()
            return base_sym

    door_sym = FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Doors).WhereElementIsElementType().FirstElement()
    door_type_cache = {}
    if door_sym is not None:
        if not door_sym.IsActive:
            door_sym.Activate()
            doc.Regenerate()
        for d in MANIFEST_DATA.get("doors", MANIFEST_DATA.get("openings", [])):
            try:
                host_id = d.get("host", d.get("host_wall"))
                host = created_walls.get(host_id)
                pos = d.get("pos", d.get("location"))
                if host and pos:
                    lvl = wall_levels.get(host_id, base_level)
                    w_m = float(d.get("width", 0.914))
                    h_m = float(d.get("height", 2.134))
                    sub = d.get("subtype", "Double" if w_m >= 1.45 else "")
                    sym = _get_or_create_sized_symbol(door_sym, w_m, h_m, is_window=False, tag=sub, _cache=door_type_cache)
                    inst = doc.Create.NewFamilyInstance(
                        XYZ(m2ft(pos[0]), m2ft(pos[1]), m2ft(pos[2])),
                        sym, host, lvl, Structure.StructuralType.NonStructural
                    )
                    c_p = inst.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
                    if c_p is not None and not c_p.IsReadOnly:
                        c_p.Set("S2B {0} {1:.2f}x{2:.2f}m".format(sub or "Door", w_m, h_m))
                    counts["doors"] += 1
            except Exception:
                continue

    # 4. Windows (exact-dimension parametric duplicated FamilyTypes + mullion bay metadata)
    win_sym = FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Windows).WhereElementIsElementType().FirstElement()
    win_type_cache = {}
    if win_sym is not None:
        if not win_sym.IsActive:
            win_sym.Activate()
            doc.Regenerate()
        for wi in MANIFEST_DATA.get("windows", []):
            try:
                host_id = wi.get("host", wi.get("host_wall"))
                host = created_walls.get(host_id)
                pos = wi.get("pos", wi.get("location"))
                if host and pos:
                    lvl = wall_levels.get(host_id, base_level)
                    w_m = float(wi.get("width", 1.0))
                    h_m = float(wi.get("height", 1.2))
                    bays = int(wi.get("mullion_bays", 1) or 1)
                    tag = "{0}Bay".format(bays) if bays > 1 else ""
                    sym = _get_or_create_sized_symbol(win_sym, w_m, h_m, is_window=True, tag=tag, _cache=win_type_cache)
                    inst = doc.Create.NewFamilyInstance(
                        XYZ(m2ft(pos[0]), m2ft(pos[1]), m2ft(pos[2])),
                        sym, host, lvl, Structure.StructuralType.NonStructural
                    )
                    sill_p = inst.get_Parameter(BuiltInParameter.INSTANCE_SILL_HEIGHT_PARAM)
                    if sill_p is not None and not sill_p.IsReadOnly:
                        sill_rel = float(wi.get("sill_z", pos[2])) - (float(lvl.Elevation) / M_TO_FT)
                        sill_p.Set(max(0.0, m2ft(sill_rel)))
                    c_p = inst.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
                    if c_p is not None and not c_p.IsReadOnly:
                        m_sp = wi.get("mullion_spacing_m")
                        note = "S2B Win {0:.2f}x{1:.2f}m".format(w_m, h_m)
                        if bays > 1 and m_sp:
                            note += " | {0}-bay @ {1:.2f}m".format(bays, float(m_sp))
                        c_p.Set(note)
                    counts["windows"] += 1
            except Exception:
                continue

    # 5. Structural Columns (Native family if loaded, else DirectShape under OST_StructuralColumns)
    col_sym = FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_StructuralColumns).WhereElementIsElementType().FirstElement()
    if col_sym is not None and not col_sym.IsActive:
        col_sym.Activate()
        doc.Regenerate()
    for c in MANIFEST_DATA.get("columns", []):
        try:
            lvl = _get_lvl(c)
            cx, cy = c["center"]
            bz = float(c.get("base_z", 0.0))
            ch = float(c.get("height", 3.0))
            if col_sym is not None:
                doc.Create.NewFamilyInstance(XYZ(m2ft(cx), m2ft(cy), m2ft(bz)), col_sym, lvl, Structure.StructuralType.Column)
            else:
                _create_box_directshape(
                    doc, XYZ(m2ft(cx), m2ft(cy), m2ft(bz + 0.5 * ch)),
                    m2ft(c.get("width", 0.3)), m2ft(c.get("depth", 0.3)), m2ft(ch),
                    1.0, 0.0, BuiltInCategory.OST_StructuralColumns, c.get("name", c.get("id", "Column"))
                )
            counts["columns"] += 1
        except Exception:
            continue

    # 6. Structural Beams (Native family if loaded, else DirectShape under OST_StructuralFraming)
    beam_sym = FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_StructuralFraming).WhereElementIsElementType().FirstElement()
    if beam_sym is not None and not beam_sym.IsActive:
        beam_sym.Activate()
        doc.Regenerate()
    for b in MANIFEST_DATA.get("beams", []):
        try:
            lvl = _get_lvl(b)
            s, e = b["start"], b["end"]
            pa = XYZ(m2ft(s[0]), m2ft(s[1]), m2ft(b.get("top_z", s[2])))
            pb = XYZ(m2ft(e[0]), m2ft(e[1]), m2ft(b.get("top_z", e[2])))
            dist = pa.DistanceTo(pb)
            if dist < 0.2:
                continue
            if beam_sym is not None:
                doc.Create.NewFamilyInstance(Line.CreateBound(pa, pb), beam_sym, lvl, Structure.StructuralType.Beam)
            else:
                ux = (pb.X - pa.X) / dist
                uy = (pb.Y - pa.Y) / dist
                mid = XYZ(0.5 * (pa.X + pb.X), 0.5 * (pa.Y + pb.Y), pa.Z - 0.5 * m2ft(b.get("depth", 0.25)))
                _create_box_directshape(
                    doc, mid, dist, m2ft(b.get("width", 0.2)), m2ft(b.get("depth", 0.25)),
                    ux, uy, BuiltInCategory.OST_StructuralFraming, b.get("name", b.get("id", "Beam"))
                )
            counts["beams"] += 1
        except Exception:
            continue

    # 7. Overhead MEP Duct & Pipe Runs (DirectShape under OST_DuctCurves / OST_PipeCurves)
    for run in MANIFEST_DATA.get("mep_runs", []):
        try:
            s, e = run["start"], run["end"]
            pa = XYZ(m2ft(s[0]), m2ft(s[1]), m2ft(s[2]))
            pb = XYZ(m2ft(e[0]), m2ft(e[1]), m2ft(e[2]))
            dist = pa.DistanceTo(pb)
            if dist < 0.2:
                continue
            plan_d = math.hypot(pb.X - pa.X, pb.Y - pa.Y)
            ux = (pb.X - pa.X) / plan_d if plan_d > 1e-4 else 1.0
            uy = (pb.Y - pa.Y) / plan_d if plan_d > 1e-4 else 0.0
            mid = XYZ(0.5 * (pa.X + pb.X), 0.5 * (pa.Y + pb.Y), 0.5 * (pa.Z + pb.Z))
            bic = BuiltInCategory.OST_PipeCurves if run.get("category") == "pipe" else BuiltInCategory.OST_DuctCurves
            _create_box_directshape(
                doc, mid, dist, m2ft(run.get("width", 0.15)), m2ft(run.get("height", 0.15)),
                ux, uy, bic, run.get("name", run.get("id", "MEP_Run"))
            )
            counts["mep_runs"] += 1
        except Exception:
            continue

    # 8. Semantic Custom Elements (Casework, Furniture, Plumbing, Mechanical Equipment)
    cat_map = {
        "OST_Casework": BuiltInCategory.OST_Casework,
        "OST_Columns": BuiltInCategory.OST_Columns,
        "OST_Furniture": BuiltInCategory.OST_Furniture,
        "OST_PlumbingFixtures": BuiltInCategory.OST_PlumbingFixtures,
        "OST_MechanicalEquipment": BuiltInCategory.OST_MechanicalEquipment,
        "OST_SpecialityEquipment": BuiltInCategory.OST_SpecialityEquipment,
    }
    for cust in list(MANIFEST_DATA.get("custom_elements", [])) + list(MANIFEST_DATA.get("casework", [])) + list(MANIFEST_DATA.get("plumbing_fixtures", [])):
        poly = cust.get("polygon") or []
        if len(poly) < 3:
            continue
        try:
            z_ft = m2ft(cust.get("base_z", 0.0))
            h_ft = max(m2ft(0.05), m2ft(cust.get("height", 0.5)))
            loop = CurveLoop()
            for i in range(len(poly)):
                pa, pb = poly[i], poly[(i + 1) % len(poly)]
                p_a = XYZ(m2ft(pa[0]), m2ft(pa[1]), z_ft)
                p_b = XYZ(m2ft(pb[0]), m2ft(pb[1]), z_ft)
                if p_a.DistanceTo(p_b) > 0.02:
                    loop.Append(Line.CreateBound(p_a, p_b))
            loops = List[CurveLoop]()
            loops.Add(loop)
            solid = GeometryCreationUtilities.CreateExtrusionGeometry(loops, XYZ.BasisZ, h_ft)
            bic = cat_map.get(cust.get("revit_category", ""), BuiltInCategory.OST_SpecialityEquipment)
            ds = DirectShape.CreateElement(doc, ElementId(bic))
            ds.SetShape([solid])
            ds.Name = str(cust.get("name", cust.get("id", "AsBuilt_Element")))
            counts["custom_elements"] += 1
        except Exception:
            continue

    t.Commit()
    return counts


def _run_entry():
    save_rvt = os.environ.get("S2B_SAVE_RVT", "").strip()
    status_out = os.environ.get("S2B_BUILD_STATUS", "").strip()
    uiapp = __revit__  # noqa: F821
    app = uiapp.Application
    created_doc = False
    doc = None
    try:
        if uiapp.ActiveUIDocument is not None and uiapp.ActiveUIDocument.Document is not None and not save_rvt:
            doc = uiapp.ActiveUIDocument.Document
        else:
            # Auto-discover installed Revit Imperial template (has Door/Window/Column/Beam families preloaded)
            tpl = os.environ.get("S2B_TEMPLATE_RTE", "").strip()
            if not tpl or not os.path.isfile(tpl):
                ver = str(getattr(app, "VersionNumber", "2027"))
                for cand in (
                    r"C:\ProgramData\Autodesk\RVT {0}\Templates\Default_I_ENU.rte".format(ver),
                    r"C:\ProgramData\Autodesk\RVT {0}\Templates\English-Imperial\Default-enu.rte".format(ver),
                    r"C:\ProgramData\Autodesk\RVT 2027\Templates\Default_I_ENU.rte",
                ):
                    if os.path.isfile(cand):
                        tpl = cand
                        break
            if tpl and os.path.isfile(tpl):
                doc = app.NewProjectDocument(tpl)
            else:
                doc = app.NewProjectDocument(UnitSystem.Imperial)
            created_doc = True

        counts = build_model(doc)
        if save_rvt:
            out_dir = os.path.dirname(os.path.abspath(save_rvt))
            if out_dir and not os.path.isdir(out_dir):
                os.makedirs(out_dir)
            opts = SaveAsOptions()
            opts.OverwriteExistingFile = True
            doc.SaveAs(save_rvt, opts)
        res = {"status": "OK", "counts": counts, "saved_rvt": save_rvt}
        if status_out:
            with io.open(status_out, "w", encoding="utf-8") as sf:
                sf.write(json.dumps(res, indent=2))
        print("Revit build OK: {0}".format(json.dumps(counts)))
    except Exception:
        err = {"status": "ERROR", "traceback": traceback.format_exc()}
        if status_out:
            with io.open(status_out, "w", encoding="utf-8") as sf:
                sf.write(json.dumps(err, indent=2))
        raise
    finally:
        if created_doc and doc is not None:
            try:
                doc.Close(False)
            except Exception:
                pass


if __name__ == "__main__":
    if IN_REVIT:
        _run_entry()
    else:
        print("Loaded manifest: {0} ({1} walls)".format(MANIFEST_DATA.get("project"), len(MANIFEST_DATA.get("walls", []))))
'''
        script_content = (
            template
            .replace("__GEN_TIME__", gen_time)
            .replace("__PROJECT_NAME__", proj_name)
            .replace("__MANIFEST_JSON__", manifest_json)
        )
        with open(out_script_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        return out_script_path
