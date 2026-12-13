# AV Shift

Local-first coordinate, datum, and unit transformation studio for point clouds — an Artificial Vision product.

## Features (Baseline Scaffold)
- Shared hardened `av_common` I/O layer (PLY, XYZ, LAS/LAZ, isolated-subprocess E57, read-only memmapped cache).
- Deterministic rigid offset / scale transformation pipeline (`core/pipeline.py`) with atomic verified PLY export.
- Desktop PySide6 studio shell (`ui/app.py`) and headless CLI (`launch.py`).
- GitHub Actions CI for Ubuntu and Windows (Python 3.12).

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m unittest discover -s tests -v
```

### CLI Usage
```bash
python launch.py --input scan.ply --output shifted.ply --dx 10.0 --dy -5.0 --dz 0.0 --scale 1.0
```

### Desktop GUI
```bash
python launch.py
# Headless smoke test:
QT_QPA_PLATFORM=offscreen python launch.py --smoke-test
```

### Automated Scan-to-BIM Engine & Native Revit 2024–2027+ Add-In (`AV Tools` Ribbon)
- Full Tri-Modal Scan-to-BIM pipeline (`core/`, `scripts/process_scan_bundle.py`, `data/learned_priors_corpus.json`) with FP16 hybrid panorama vision, 24-bit `.nvr` depth fusion, exact-dimension Revit family duplication, and native IFC4 export.
- **Native C# Revit 2024–2027+ Add-In (No pyRevit Required)**: Run `revit-addin\install_revit_addin.bat`. Multi-target compiled binaries for Revit 2024 (`net48`), Revit 2025–2026 (`net8.0-windows`), and Revit 2027+ (`net10.0-windows`) add **AV Shift** and **Learn from Final RVT** directly to the shared **AV Tools** ribbon tab (creating the tab automatically if it does not exist, or joining your existing **AV Tools** ribbon alongside `NF Xplode` and `AV Snap`).
