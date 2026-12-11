# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Project Archive & Folder Crawler
Scans local workspaces, Downloads, project drives, and Autodesk Forma / OneDrive folders
to index Scan-to-BIM datasets into `data/project_archive_inventory.json`:
  - paired_scan_and_bim: folders containing both raw scans (.e57/.rcp/.rcs/.las/.laz/.bundle)
    and BIM deliverables (.rvt/.ifc)
  - raw_scans_only: unmodeled scans ready for batch Scan-to-BIM conversion
  - bim_models_only: standalone .rvt/.ifc models for architectural prior extraction
"""

import argparse
import datetime
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(REPO_ROOT, "data", "project_archive_inventory.json")

SCAN_EXTS = {".e57", ".rcp", ".rcs", ".las", ".laz", ".bundle"}
BIM_EXTS = {".rvt", ".ifc"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache"}


def _file_info(full_path):
    try:
        st = os.stat(full_path)
        size_mb = round(st.st_size / (1024.0 * 1024.0), 2)
        mtime = datetime.datetime.fromtimestamp(st.st_mtime).isoformat()
    except OSError:
        size_mb = 0.0
        mtime = None
    return {
        "name": os.path.basename(full_path),
        "path": os.path.abspath(full_path),
        "ext": os.path.splitext(full_path)[1].lower(),
        "size_mb": size_mb,
        "modified": mtime,
    }


def crawl_roots(roots, max_depth=4):
    """Crawls `roots` up to `max_depth` and classifies folders by scan/BIM contents."""
    folder_map = {}

    for root_dir in roots:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        root_abs = os.path.abspath(root_dir)
        base_depth = root_abs.rstrip(os.sep).count(os.sep)

        for curr_dir, dirnames, filenames in os.walk(root_abs):
            # Prune hidden/build directories and respect max_depth
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            depth = curr_dir.rstrip(os.sep).count(os.sep) - base_depth
            if depth >= max_depth:
                dirnames[:] = []

            scans = []
            bims = []
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext in SCAN_EXTS:
                    scans.append(_file_info(os.path.join(curr_dir, fn)))
                elif ext in BIM_EXTS:
                    bims.append(_file_info(os.path.join(curr_dir, fn)))

            if scans or bims:
                folder_map[curr_dir] = {
                    "folder": curr_dir,
                    "folder_name": os.path.basename(curr_dir) or curr_dir,
                    "scans": sorted(scans, key=lambda x: x["name"].lower()),
                    "bims": sorted(bims, key=lambda x: x["name"].lower()),
                }

    paired = []
    raw_only = []
    bim_only = []

    for entry in sorted(folder_map.values(), key=lambda x: x["folder"].lower()):
        has_s = len(entry["scans"]) > 0
        has_b = len(entry["bims"]) > 0
        if has_s and has_b:
            paired.append(entry)
        elif has_s:
            raw_only.append(entry)
        elif has_b:
            bim_only.append(entry)

    return {
        "generated_at": datetime.datetime.now().isoformat(),
        "scanned_roots": [os.path.abspath(r) for r in roots if r and os.path.isdir(r)],
        "summary": {
            "paired_scan_and_bim_count": len(paired),
            "raw_scans_only_count": len(raw_only),
            "bim_models_only_count": len(bim_only),
            "total_scan_files": sum(len(e["scans"]) for e in paired + raw_only),
            "total_bim_files": sum(len(e["bims"]) for e in paired + bim_only),
        },
        "paired_scan_and_bim": paired,
        "raw_scans_only": raw_only,
        "bim_models_only": bim_only,
    }


def main():
    parser = argparse.ArgumentParser(description="Crawl local folders for Scan2BIM datasets and BIM models.")
    parser.add_argument(
        "--roots",
        nargs="+",
        default=[
            r"C:\Users\ChristopherAllen\OneDrive - Reisource\Desktop\AIs2b",
            r"C:\Users\ChristopherAllen\Downloads",
        ],
        help="One or more root directories to crawl",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output inventory JSON path")
    parser.add_argument("--max-depth", type=int, default=4, help="Max directory recursion depth")
    args = parser.parse_args()

    inventory = crawl_roots(args.roots, max_depth=args.max_depth)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)

    s = inventory["summary"]
    print(f"Saved Project Archive Inventory: {args.out}")
    print(
        f"  Paired Scan+BIM folders: {s['paired_scan_and_bim_count']} | "
        f"Raw Scans Only: {s['raw_scans_only_count']} | "
        f"BIM Models Only: {s['bim_models_only_count']}"
    )
    print(f"  Total scan files: {s['total_scan_files']} | Total BIM files: {s['total_bim_files']}")


if __name__ == "__main__":
    main()
