# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Multi-Project Sample Ingestion & Benchmark Runner
Ingests multiple real LiDAR scans (.e57/.las/.laz/.ply/.npz), optionally refreshes
learned architectural priors from ground-truth IFC models, produces BIM manifests,
native IFC4 models, Revit generators, and QA overlays, and writes a consolidated
multi-project benchmark report (`data/sample_ingestion_benchmark.json`).
"""

import argparse
import datetime
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.benchmark_engine import evaluate_manifest_qa
from scripts.process_scan_bundle import free_cloud_cache, run_scan_pipeline


def run_batch_ingestion(projects, out_dir=None, voxel_size=0.05, refresh_priors=False, free_space=False):
    """
    projects: list of dicts with keys: name, e57, optional bundle
    """
    if out_dir is None:
        out_dir = os.path.join(REPO_ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)

    if refresh_priors:
        from scripts.ingest_ifc_priors import discover_gt_ifcs_from_inventory, ingest_ifc_corpus
        inv_path = os.path.join(REPO_ROOT, "data", "project_archive_inventory.json")
        ifcs = discover_gt_ifcs_from_inventory(inv_path)
        if ifcs:
            ingest_ifc_corpus(ifcs)

    results = []
    for proj in projects:
        name = proj["name"]
        e57 = proj["e57"]
        bundle = proj.get("bundle")
        if not os.path.exists(e57):
            print(f"[Skip] Missing scan: {name} -> {e57}")
            continue
        t0 = time.time()
        try:
            manifest_path = run_scan_pipeline(
                e57_path=e57,
                bundle_path=bundle,
                project_name=name,
                out_dir=out_dir,
                voxel_size=voxel_size,
            )
        finally:
            if free_space:
                if free_cloud_cache(e57):
                    print(f"      Freed local cloud cache (kept intact in cloud): {os.path.basename(e57)}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        qa = evaluate_manifest_qa(manifest)
        qa["elapsed_sec"] = round(time.time() - t0, 2)
        qa["manifest_path"] = os.path.relpath(manifest_path, REPO_ROOT)
        results.append(qa)

    report = {
        "generated_at": datetime.datetime.now().isoformat(),
        "projects_ingested": len(results),
        "results": results,
    }
    report_path = os.path.join(out_dir, "sample_ingestion_benchmark.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Multi-Project Benchmark Report: {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Batch-ingest sample LiDAR scans and record Scan2BIM benchmarks.")
    parser.add_argument("--config", help="Optional JSON file listing projects [{name, e57, bundle?}, ...]")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data"), help="Output directory")
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--refresh-priors", action="store_true", help="Re-ingest IFC ground-truth priors first")
    parser.add_argument("--free-space", action="store_true", help="Safely dehydrate OneDrive/ACCDocs cloud files after ingestion")
    args = parser.parse_args()

    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            projects = json.load(f)
    else:
        projects = [
            {
                "name": "AV_ScanAR_Test",
                "e57": r"C:\Users\ChristopherAllen\OneDrive - Reisource\_INTERNAL\AV scanAR_Data Sync\test.e57",
                "bundle": r"C:\Users\ChristopherAllen\OneDrive - Reisource\_INTERNAL\AV scanAR_Data Sync",
            },
            {
                "name": "EyesOnPark_Auto",
                "e57": r"C:\Users\ChristopherAllen\OneDrive - Reisource\PROJECTS\NYC\Eyes on Park\EyesOnPark.e57",
            },
            {
                "name": "245_E_25_15F",
                "e57": r"C:\Users\ChristopherAllen\OneDrive - Reisource\PROJECTS\NYC\NY-245 E 25 15F\245+E+25_15F.e57",
            },
        ]

    run_batch_ingestion(projects, out_dir=args.out_dir, voxel_size=args.voxel_size, refresh_priors=args.refresh_priors, free_space=args.free_space)


if __name__ == "__main__":
    main()
