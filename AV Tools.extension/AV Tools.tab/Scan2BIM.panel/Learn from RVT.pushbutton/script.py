# -*- coding: utf-8 -*-
"""
AV Tools -> Learn from Final RVT (Revit 2024-2027 pyRevit Pushbutton)

Extracts all finished architectural elements from the active Revit document
and merges its learned dimensional priors into `data/learned_priors_corpus.json`.
"""

import json
import os
import re
import subprocess
import tempfile

from Autodesk.Revit.DB import (
    BuiltInCategory,
    BuiltInParameter,
    FilteredElementCollector,
    LocationCurve,
    LocationPoint,
)
from pyrevit import forms, revit

FT_TO_M = 0.3048


def _find_repo_root():
    for env_key in ("AV_SHIFT_ROOT", "REISOURCE_SCAN2BIM_ROOT"):
        env_root = os.environ.get(env_key)
        if env_root and os.path.isfile(os.path.join(env_root, "scripts", "ingest_ifc_priors.py")):
            return env_root
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        if os.path.isfile(os.path.join(cur, "scripts", "ingest_ifc_priors.py")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def _get_param_m(elem, bip, default_val=0.0):
    try:
        p = elem.get_Parameter(bip)
        if p and p.HasValue:
            return round(float(p.AsDouble()) * FT_TO_M, 4)
    except Exception:
        pass
    return default_val


def _extract_active_doc_gt(doc):
    title = doc.Title or "ActiveRevitProject"
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", title).strip("_") or "project"
    data = {"project": slug, "source": "av_tools_learn_button", "levels": [], "walls": [], "doors": [], "windows": []}

    for lvl in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Levels).WhereElementIsNotElementType():
        data["levels"].append({"name": lvl.Name, "elevation_m": round(float(lvl.Elevation) * FT_TO_M, 4)})

    for w in FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Walls).WhereElementIsNotElementType():
        loc = w.Location
        if not isinstance(loc, LocationCurve) or loc.Curve is None:
            continue
        p0, p1 = loc.Curve.GetEndPoint(0), loc.Curve.GetEndPoint(1)
        data["walls"].append({
            "id": str(w.Id.Value if hasattr(w.Id, "Value") else w.Id.IntegerValue),
            "start": [round(p0.X * FT_TO_M, 4), round(p0.Y * FT_TO_M, 4)],
            "end": [round(p1.X * FT_TO_M, 4), round(p1.Y * FT_TO_M, 4)],
            "base_z": round(p0.Z * FT_TO_M, 4),
            "thickness": round(float(w.Width) * FT_TO_M, 4) if hasattr(w, "Width") else 0.15,
            "height": _get_param_m(w, BuiltInParameter.WALL_USER_HEIGHT_PARAM, 2.7),
        })

    def _collect_openings(bic, target_list):
        for el in FilteredElementCollector(doc).OfCategory(bic).WhereElementIsNotElementType():
            loc = el.Location
            if not isinstance(loc, LocationPoint) or loc.Point is None:
                continue
            pt = loc.Point
            sym = el.Symbol if hasattr(el, "Symbol") else None
            w_m = _get_param_m(sym, BuiltInParameter.DOOR_WIDTH, 0.0) if sym else 0.0
            if w_m <= 0.01 and sym:
                w_m = _get_param_m(sym, BuiltInParameter.WINDOW_WIDTH, 0.0)
            h_m = _get_param_m(sym, BuiltInParameter.DOOR_HEIGHT, 0.0) if sym else 0.0
            if h_m <= 0.01 and sym:
                h_m = _get_param_m(sym, BuiltInParameter.WINDOW_HEIGHT, 0.0)
            target_list.append({
                "position": [round(pt.X * FT_TO_M, 4), round(pt.Y * FT_TO_M, 4), round(pt.Z * FT_TO_M, 4)],
                "width": w_m or 0.91,
                "height": h_m or 2.13,
            })

    _collect_openings(BuiltInCategory.OST_Doors, data["doors"])
    _collect_openings(BuiltInCategory.OST_Windows, data["windows"])
    return slug, data


def main():
    repo_root = _find_repo_root()
    if not repo_root:
        forms.alert(
            "Could not locate the AV Shift repository.\n"
            "Set the AV_SHIFT_ROOT environment variable to your av-shift folder.",
            title="AV Shift",
        )
        return

    doc = revit.doc
    if doc is None:
        forms.alert("Please open a finished Revit model first.", title="AV Shift")
        return

    slug, gt_data = _extract_active_doc_gt(doc)
    tmp_dir = tempfile.mkdtemp(prefix="av_shift_learn_")
    gt_path = os.path.join(tmp_dir, "{}_rvt_gt.json".format(slug))
    with open(gt_path, "w") as f:
        json.dump(gt_data, f, indent=2)

    venv_py = os.path.join(repo_root, ".venv", "Scripts", "python.exe")
    if not os.path.isfile(venv_py):
        venv_py = "python"

    priors_path = os.path.join(repo_root, "data", "learned_priors_corpus.json")
    cmd = [
        venv_py,
        os.path.join(repo_root, "scripts", "ingest_ifc_priors.py"),
        "--rvt-gt",
        gt_path,
        "--out",
        priors_path,
        "--merge-existing",
    ]
    res = subprocess.call(cmd, cwd=repo_root)
    if res == 0:
        forms.alert(
            "Successfully learned from '{}'!\n\n"
            "Extracted: {} walls, {} doors, {} windows.\n"
            "Merged into: {}".format(
                doc.Title, len(gt_data["walls"]), len(gt_data["doors"]), len(gt_data["windows"]), priors_path
            ),
            title="AV Shift — Learned!",
        )
    else:
        forms.alert("Failed to merge priors (exit code {}).".format(res), title="AV Shift Error")


if __name__ == "__main__":
    main()
