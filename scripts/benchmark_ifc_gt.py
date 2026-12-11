# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Paired Ground-Truth IFC vs. Automated BIM Benchmark CLI
Evaluates any automated BIM manifest JSON against a human-authored IFC2x3/IFC4 model:
- Length-weighted Wall Recall, Precision, F1, Centerline Error (mm), Thickness Error (mm)
- Door, Window, and Structural Column Recall, Precision, F1, Positional Error (mm)
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.benchmark_engine import benchmark_against_ifc, benchmark_against_rvt_gt


def main():
    parser = argparse.ArgumentParser(description="Benchmark an automated BIM manifest against a ground-truth IFC or Revit GT JSON.")
    parser.add_argument("--gt-ifc", help="Path to ground-truth .ifc file")
    parser.add_argument("--gt-rvt-json", help="Path to extracted *_rvt_gt.json file")
    parser.add_argument("--manifest", required=True, help="Path to automated *_bim_manifest.json")
    parser.add_argument("--wall-tol", type=float, default=0.25, help="Wall centerline matching tolerance in meters")
    parser.add_argument("--opening-tol", type=float, default=0.65, help="Door/Window/Column matching tolerance in meters")
    parser.add_argument("--out", help="Optional path to save JSON report")
    args = parser.parse_args()

    if args.gt_rvt_json:
        report = benchmark_against_rvt_gt(
            args.gt_rvt_json,
            args.manifest,
            wall_tol=args.wall_tol,
            opening_tol=args.opening_tol,
        )
    elif args.gt_ifc:
        report = benchmark_against_ifc(
            args.gt_ifc,
            args.manifest,
            wall_tol=args.wall_tol,
            opening_tol=args.opening_tol,
        )
    else:
        raise SystemExit("Provide either --gt-ifc or --gt-rvt-json")
    print(json.dumps(report, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved IFC benchmark report: {args.out}")


if __name__ == "__main__":
    main()
