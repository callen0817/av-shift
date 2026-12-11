"""
Multi-Project Regression Scorecard for `reisource_scan2bim`.

Evaluates a list of `(manifest_json, gt_json)` pairs using `core.bim_benchmark`
and prints a Markdown regression table + optional JSON scorecard, with exit code
enforcement (`--min-wall-f1`) so accuracy regressions are caught immediately.

Usage:
    python scripts/run_regression_suite.py --pairs path/to/pairs.json [--out scorecard.json] [--min-wall-f1 0.50]
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.bim_benchmark import evaluate_manifest_against_gt


def run_suite(pairs: list, out_json: str = None, min_wall_f1: float = 0.0) -> int:
    rows = []
    for item in pairs:
        name = item.get("name") or os.path.basename(item["manifest"])
        m_path = item["manifest"]
        g_path = item["gt"]
        if not (os.path.isfile(m_path) and os.path.isfile(g_path)):
            print(f"[SKIP] {name}: missing manifest or gt file")
            continue
        with open(m_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        with open(g_path, "r", encoding="utf-8") as gf:
            gt = json.load(gf)

        res = evaluate_manifest_against_gt(manifest, gt)
        w = res.get("walls", {})
        d = res.get("doors", {})
        win = res.get("windows", {})
        rows.append({
            "project": name,
            "wall_f1": float(w.get("f1", 0.0)),
            "wall_centerline_err_m": float(w.get("mean_centerline_err_m", 0.0)),
            "doors_pred": int(d.get("pred_count", 0)),
            "doors_gt": int(d.get("gt_count", 0)),
            "windows_pred": int(win.get("pred_count", 0)),
            "windows_gt": int(win.get("gt_count", 0)),
        })

    if not rows:
        print("No valid benchmark pairs evaluated.")
        return 1

    print("\n| Project | Wall F1 | Centerline Err (m) | Doors (Pred/GT) | Windows (Pred/GT) |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['project']} | {r['wall_f1']*100:.1f}% | {r['wall_centerline_err_m']:.3f}m | "
            f"{r['doors_pred']}/{r['doors_gt']} | {r['windows_pred']}/{r['windows_gt']} |"
        )

    avg_f1 = sum(r["wall_f1"] for r in rows) / len(rows)
    avg_err = sum(r["wall_centerline_err_m"] for r in rows) / len(rows)
    print(f"\nAverage Wall F1: {avg_f1*100:.1f}% | Average Centerline Err: {avg_err:.3f}m ({len(rows)} projects)")

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"average_wall_f1": avg_f1, "average_centerline_err_m": avg_err, "projects": rows}, f, indent=2)
        print(f"Saved scorecard: {out_json}")

    if min_wall_f1 > 0.0 and avg_f1 < min_wall_f1:
        print(f"[FAIL] Average Wall F1 {avg_f1:.3f} < threshold {min_wall_f1:.3f}")
        return 2
    return 0


def main():
    ap = argparse.ArgumentParser(description="Run multi-project Scan-to-BIM regression suite.")
    ap.add_argument("--pairs", required=True, help="JSON file listing [{name, manifest, gt}, ...]")
    ap.add_argument("--out", default=None, help="Optional output JSON scorecard path")
    ap.add_argument("--min-wall-f1", type=float, default=0.0, help="Fail if average Wall F1 is below this threshold")
    args = ap.parse_args()

    with open(args.pairs, "r", encoding="utf-8") as f:
        pairs = json.load(f)
    sys.exit(run_suite(pairs, out_json=args.out, min_wall_f1=args.min_wall_f1))


if __name__ == "__main__":
    main()
