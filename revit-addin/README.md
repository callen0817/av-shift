# AV Tools — AV Shift Native Revit Add-In (Revit 2024–Current)

Native C# Revit add-in for **Autodesk Revit 2024, 2025, 2026, and 2027+** — **no pyRevit required**.

## Features
- **Shared `AV Tools` Ribbon Tab**: Automatically joins the existing `AV Tools` ribbon alongside `NF Xplode` and `AV Snap` (or creates `AV Tools` if not yet present).
- **AV Shift**: Runs the automated Scan-to-BIM engine on a point cloud (`.e57`, `.las`, `.laz`, `.ply`, `.npz`) + optional NavVis `.bundle` and builds native Revit Levels, Walls, Doors, and Windows directly in the active document.
- **Learn from Final RVT**: Extracts finished Wall, Door, and Window dimensions from the active Revit document into `data/learned_priors_corpus.json`.

## Installation (Windows, Revit 2024–2027+)
1. Double-click **`install_revit_addin.bat`**.
2. Open Revit 2024–2027+ and select the **AV Tools** tab → **AV Shift** panel.

## Uninstall
Double-click **`uninstall_revit_addin.bat`** (removes only AV Shift without affecting other AV Tools add-ins).
