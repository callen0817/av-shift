# -*- coding: utf-8 -*-
"""
reisource_scan2bim — End-to-End Scan & Bundle Ingestion Pipeline
Ingests:
- Raw LiDAR point clouds (.e57, .las, .laz, .ply, .npz)
- NavVis VLX / IVION .bundle archives (ZIP-based or extracted directory with dataset alignment XMLs,
  poses.csv, and 360° panoramas)

Produces:
1. Structured BIM Manifest JSON (<out_dir>/<project_slug>_bim_manifest.json)
2. Unified NavVis Pose Index JSON (<out_dir>/<project_slug>_navvis_index.json) if bundle provided
3. Certified IFC4 Model (<out_dir>/<project_slug>_BIM.ifc)
4. Self-contained Autodesk Revit 2024–2027 Python Generator (<out_dir>/build_<project_slug>_revit.py)
"""

import argparse
import glob
import json
import os
import sys
import tempfile
import time
import zipfile
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.bim_exporter import BIMModelExporter
from core.navvis_unifier import NavVisDatasetUnifier
from core.spatial_extractor import SpatialBIMExtractor


def find_e57_in_directory(search_dir, hint="2525"):
    """Finds a matching .e57/.las/.laz/.rcp/.rcs/.ply/.npz file in search_dir."""
    if os.path.isfile(search_dir):
        return search_dir
    if not os.path.isdir(search_dir):
        return None
    exts = ("*.e57", "*.E57", "*.las", "*.laz", "*.rcp", "*.rcs", "*.ply", "*.npz")
    candidates = []
    for ext in exts:
        candidates.extend(glob.glob(os.path.join(search_dir, ext)))
    if not candidates:
        return None
    hint_lower = hint.lower()
    for c in candidates:
        if hint_lower in os.path.basename(c).lower() or "belmont" in os.path.basename(c).lower():
            return c
    return candidates[0]


def _ensure_file_hydrated(path):
    """
    On Windows OneDrive / Desktop Connector Files On-Demand, C++ libraries (libe57) can
    fail with ErrorReadFailed on unhydrated cloud-only placeholders
    (FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000).
    Triggering a sequential Python read hydrates the file cleanly before libe57 opens it.
    """
    if os.name != "nt" or not os.path.isfile(path):
        return
    try:
        import ctypes
        attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        if attrs != -1 and (attrs & 0x400000):
            print(f"      Hydrating cloud file before read: {os.path.basename(path)}...", flush=True)
            with open(path, "rb") as fh:
                while fh.read(4 * 1024 * 1024):
                    pass
    except Exception:
        pass


def free_cloud_cache(path):
    """
    Safely frees local disk space for a OneDrive or Autodesk Desktop Connector cloud-backed
    file using Windows Cloud Files attributes (`attrib +U -P`), converting it back to an
    online-only placeholder WITHOUT deleting the file from OneDrive/ACC cloud.
    Only operates on reparse-point cloud files (never deletes local-only files).
    """
    if os.name != "nt" or not path or not os.path.isfile(path):
        return False
    try:
        import ctypes
        import gc
        import subprocess
        gc.collect()
        attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        abs_p = os.path.abspath(path)
        low_p = abs_p.lower()
        # Hydrated OneDrive / Autodesk Desktop Connector files often clear FILE_ATTRIBUTE_REPARSE_POINT (0x400)
        # while remaining inside a cloud sync root; allow either reparse point OR known cloud sync root.
        is_cloud_root = ("\\dc\\accdocs\\" in low_p) or ("\\onedrive" in low_p)
        if attrs != -1 and ((attrs & 0x400) or is_cloud_root):
            res = subprocess.run(
                ["attrib", "+U", "-P", abs_p],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return res.returncode == 0
    except Exception:
        pass
    return False


def _load_recap_via_revit(rcp_path, max_points=3_000_000, revit_year="2027", timeout_sec=360):
    """
    Reads an Autodesk ReCap `.rcp` or `.rcs` point cloud directly into metric (N, 3) float64
    `xyz` and optional normalized `rgb` arrays via Revit's native PointCloudEngine API
    (`scripts/extract_rcp_points_pyrevit.py`), avoiding any manual ReCap -> E57 conversion.
    """
    import shutil
    import subprocess

    extract_script = os.path.join(REPO_ROOT, "scripts", "extract_rcp_points_pyrevit.py")
    if not os.path.isfile(extract_script):
        raise FileNotFoundError(f"Missing ReCap extractor script: {extract_script}")

    abs_rcp = os.path.abspath(rcp_path)
    tmp_dir = tempfile.mkdtemp(prefix="s2b_rcp_extract_")
    try:
        out_xyz = os.path.join(tmp_dir, "points_xyz.bin")
        out_rgb = os.path.join(tmp_dir, "points_rgb.bin")
        out_meta = os.path.join(tmp_dir, "meta.json")
        log_file = os.path.join(tmp_dir, "pyrevit_rcp.log")

        env = os.environ.copy()
        env["S2B_RCP_PATH"] = abs_rcp
        env["S2B_OUT_XYZ_BIN"] = out_xyz
        env["S2B_OUT_RGB_BIN"] = out_rgb
        env["S2B_OUT_META"] = out_meta
        env["S2B_MAX_POINTS"] = str(int(max_points))

        cmd = ["pyrevit", "run", extract_script, f"--revit={revit_year}", "--purge"]
        print(f"      Extracting ReCap cloud natively via Revit {revit_year} PointCloudEngine: {os.path.basename(abs_rcp)}...", flush=True)
        with open(log_file, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
                raise RuntimeError(f"Timed out extracting ReCap cloud '{abs_rcp}' after {timeout_sec}s")

        if not os.path.isfile(out_meta):
            err_txt = ""
            try:
                err_txt = open(log_file, encoding="utf-8", errors="replace").read()[-800:]
            except Exception:
                pass
            raise RuntimeError(f"Revit PointCloudEngine produced no metadata for '{abs_rcp}'. Log: {err_txt}")

        with open(out_meta, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        if meta.get("status") != "OK" or not os.path.isfile(out_xyz):
            raise RuntimeError(f"Revit PointCloudEngine error for '{abs_rcp}': {meta.get('traceback', meta)}")

        xyz = np.fromfile(out_xyz, dtype=np.float32).reshape(-1, 3).astype(np.float64)
        rgb = None
        if os.path.isfile(out_rgb) and os.path.getsize(out_rgb) == len(xyz) * 3:
            rgb = (np.fromfile(out_rgb, dtype=np.uint8).reshape(-1, 3).astype(np.float32)) / 255.0
        print(f"      Extracted {len(xyz):,} native metric points from {os.path.basename(abs_rcp)} (tiles={meta.get('tiles')}).", flush=True)
        return xyz, rgb
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def load_point_cloud(cloud_path, max_points=6_000_000, voxel_size=0.04):
    """
    Loads 3D point cloud coordinates, pre-oriented surface normals (if present),
    and terrestrial scanner station positions from .e57, .las/.laz, .ply, or .npz.
    For multi-hundred-million-point E57 scans, streams chunks via libe57 and preserves
    scanner-oriented nor:normalX/Y/Z vectors without multi-GB RAM spikes.
    """
    _ensure_file_hydrated(cloud_path)
    ext = os.path.splitext(cloud_path)[1].lower()
    xyz = None
    normals = None
    rgb = None
    scanner_positions = []

    if ext == ".npz":
        data = np.load(cloud_path)
        key = "xyz" if "xyz" in data else ("points" if "points" in data else list(data.keys())[0])
        xyz = np.asarray(data[key][:, :3], dtype=float)
        if "normals" in data:
            normals = np.asarray(data["normals"][:, :3], dtype=float)
        if "rgb" in data:
            rgb = np.asarray(data["rgb"], dtype=float)

    elif ext == ".e57":
        try:
            import pye57
            e57 = pye57.E57(cloud_path)
            chunks = []
            norm_chunks = []
            n_scans = e57.scan_count
            stride = max(1, n_scans // 20)
            for idx in range(0, n_scans, stride):
                header = e57.get_header(idx)
                n_pts = int(header.point_count)
                fields = set(header.point_fields)
                has_normals = all(f in fields for f in ("nor:normalX", "nor:normalY", "nor:normalZ"))

                if n_pts > 5_000_000 or has_normals:
                    chunk_size = min(n_pts, 5_000_000)
                    pt_step = max(1, n_pts // max_points)
                    bx = np.zeros(chunk_size, dtype=np.float64)
                    by = np.zeros(chunk_size, dtype=np.float64)
                    bz = np.zeros(chunk_size, dtype=np.float64)
                    vbuf = pye57.libe57.VectorSourceDestBuffer()
                    for fname, arr in (("cartesianX", bx), ("cartesianY", by), ("cartesianZ", bz)):
                        vbuf.append(pye57.libe57.SourceDestBuffer(e57.image_file, fname, arr, chunk_size, True, True))
                    if has_normals:
                        bnx = np.zeros(chunk_size, dtype=np.float64)
                        bny = np.zeros(chunk_size, dtype=np.float64)
                        bnz = np.zeros(chunk_size, dtype=np.float64)
                        for fname, arr in (("nor:normalX", bnx), ("nor:normalY", bny), ("nor:normalZ", bnz)):
                            vbuf.append(pye57.libe57.SourceDestBuffer(e57.image_file, fname, arr, chunk_size, True, True))

                    reader = header.points.reader(vbuf)
                    scan_pts = []
                    scan_nors = []
                    try:
                        while True:
                            got = reader.read()
                            if got == 0:
                                break
                            scan_pts.append(np.column_stack([bx[:got:pt_step], by[:got:pt_step], bz[:got:pt_step]]))
                            if has_normals:
                                scan_nors.append(np.column_stack([bnx[:got:pt_step], bny[:got:pt_step], bnz[:got:pt_step]]))
                    finally:
                        reader.close()

                    pts = np.vstack(scan_pts)
                    if header.has_pose():
                        pts = e57.to_global(pts, header.rotation, header.translation)
                        scanner_positions.append([float(v) for v in header.translation])
                    chunks.append(pts)
                    if has_normals and scan_nors:
                        nors = np.vstack(scan_nors)
                        if header.has_pose():
                            nors = e57.to_global(nors, header.rotation, np.zeros(3))
                        norm_chunks.append(nors)
                else:
                    raw = e57.read_scan(idx, intensity=False, colors=False, ignore_missing_fields=True)
                    pts = np.column_stack([raw["cartesianX"], raw["cartesianY"], raw["cartesianZ"]])
                    if header.has_pose():
                        scanner_positions.append([float(v) for v in header.translation])
                    chunks.append(pts)
            xyz = np.vstack(chunks)
            if norm_chunks and len(norm_chunks) == len(chunks):
                normals = np.vstack(norm_chunks)
        except ImportError:
            try:
                import open3d as o3d
                pcd = o3d.io.read_point_cloud(cloud_path)
                xyz = np.asarray(pcd.points, dtype=float)
                if pcd.has_normals():
                    normals = np.asarray(pcd.normals, dtype=float)
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot read .e57 file '{cloud_path}'. Install pye57 (`pip install pye57`) or open3d (`pip install open3d`). Error: {exc}"
                ) from exc

    elif ext in (".las", ".laz"):
        import laspy
        with laspy.open(cloud_path) as lf:
            total_pts = int(lf.header.point_count)
            step = max(1, total_pts // max_points)
            xyz_chunks, rgb_chunks = [], []
            has_rgb = all(d in lf.header.point_format.dimension_names for d in ("red", "green", "blue"))
            for chunk in lf.chunk_iterator(2_000_000):
                xyz_chunks.append(
                    np.column_stack([chunk.x[::step], chunk.y[::step], chunk.z[::step]]).astype(np.float64)
                )
                if has_rgb:
                    r = np.asarray(chunk.red[::step], dtype=np.float32)
                    g = np.asarray(chunk.green[::step], dtype=np.float32)
                    b = np.asarray(chunk.blue[::step], dtype=np.float32)
                    scale_c = 65535.0 if max(float(r.max(initial=0)), float(g.max(initial=0)), float(b.max(initial=0))) > 255.0 else 255.0
                    rgb_chunks.append(np.column_stack([r / scale_c, g / scale_c, b / scale_c]))
            xyz = np.vstack(xyz_chunks) if xyz_chunks else np.empty((0, 3), dtype=np.float64)
            if has_rgb and rgb_chunks:
                rgb = np.vstack(rgb_chunks)

    elif ext in (".rcp", ".rcs"):
        xyz, rgb = _load_recap_via_revit(cloud_path, max_points=min(max_points, 3_500_000))

    elif ext == ".ply":
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(cloud_path)
        xyz = np.asarray(pcd.points, dtype=float)
        if pcd.has_normals():
            normals = np.asarray(pcd.normals, dtype=float)

    else:
        raise ValueError(f"Unsupported point cloud extension: {ext}")

    # Filter NaNs/Infs
    valid = np.isfinite(xyz).all(axis=1)
    if normals is not None and len(normals) == len(xyz):
        valid &= np.isfinite(normals).all(axis=1)
        normals = normals[valid]
    else:
        normals = None
    if rgb is not None and len(rgb) == len(xyz):
        rgb = rgb[valid]
    else:
        rgb = None
    xyz = xyz[valid]

    if len(xyz) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(xyz), size=max_points, replace=False)
        xyz = xyz[idx]
        if normals is not None:
            normals = normals[idx]
        if rgb is not None:
            rgb = rgb[idx]

    return {"xyz": xyz, "normals": normals, "rgb": rgb, "scanner_positions": scanner_positions}


def ingest_navvis_bundle(bundle_path, out_index_json):
    """
    Ingests either an extracted NavVis directory or a .bundle (ZIP archive) file,
    unifies all walk trajectories and alignment matrices, and writes out_index_json.
    """
    if not bundle_path or not os.path.exists(bundle_path):
        return None

    if os.path.isdir(bundle_path):
        unifier = NavVisDatasetUnifier(bundle_path)
        return unifier.export_unified_index(out_index_json)

    if zipfile.is_zipfile(bundle_path):
        with tempfile.TemporaryDirectory(prefix="navvis_bundle_") as tmpdir:
            with zipfile.ZipFile(bundle_path, "r") as zf:
                # Extract only alignment XMLs and poses.csv metadata for speed
                members = [
                    m for m in zf.namelist()
                    if m.endswith(".xml") or m.endswith(".csv") or m.endswith(".json")
                ]
                zf.extractall(tmpdir, members=members)
            unifier = NavVisDatasetUnifier(tmpdir)
            return unifier.export_unified_index(out_index_json)

    print(f"[Info] Bundle '{bundle_path}' is not a directory or standard zip archive; skipping pose index.")
    return None


def run_scan_pipeline(
    e57_path,
    bundle_path=None,
    project_name="2525_Belmont",
    out_dir=None,
    voxel_size=0.05,
    pano_source=None,
    enable_vision=True,
    vision_cache_path=None,
):
    t0 = time.time()
    if out_dir is None:
        out_dir = os.path.join(REPO_ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)

    slug = project_name.lower().replace(" ", "_")
    resolved_cloud = find_e57_in_directory(e57_path, hint=project_name)
    if not resolved_cloud or not os.path.isfile(resolved_cloud):
        raise FileNotFoundError(
            f"Could not find point cloud at '{e57_path}'. Pass the exact .e57 path or directory containing it."
        )

    print("================================================================================")
    print(f"  reisource_scan2bim — Automated Scan-to-BIM Pipeline: {project_name}")
    print("================================================================================")
    print(f"[1/4] Loading point cloud: {resolved_cloud}")
    cloud_data = load_point_cloud(resolved_cloud)
    print(f"      Loaded {len(cloud_data['xyz']):,} valid 3D points.")

    navvis_index = None
    index_path = None
    if bundle_path and os.path.exists(bundle_path):
        print(f"[2/4] Unifying NavVis Bundle: {bundle_path}")
        index_path = os.path.join(out_dir, f"{slug}_navvis_index.json")
        navvis_index = ingest_navvis_bundle(bundle_path, index_path)
        if navvis_index:
            print(
                f"      Unified {navvis_index['total_panoramas']} panoramas across {navvis_index['datasets_count']} walk(s)."
            )

    pano_views_with_dets = None
    resolved_pano = pano_source or (bundle_path if (bundle_path and os.path.exists(bundle_path)) else None)
    if enable_vision and not resolved_pano and resolved_cloud.lower().endswith(".e57"):
        try:
            from core.pano_vision_fusion import has_e57_images2d
            if has_e57_images2d(resolved_cloud):
                resolved_pano = resolved_cloud
        except Exception:
            pass
    if enable_vision and resolved_pano and os.path.exists(resolved_pano):
        try:
            from core.pano_vision_fusion import run_pano_vision_detection
            cache_fp = vision_cache_path or os.path.join(out_dir, f"{slug}_pano_detections.json")
            print(f"[2a/4] Running Tri-Modal Panorama Vision Detection: {os.path.basename(resolved_pano)}")
            pano_views_with_dets, pano_index = run_pano_vision_detection(
                resolved_pano,
                navvis_index=navvis_index,
                cache_json_path=cache_fp,
            )
            n_dets = sum(len(d) for _, d in pano_views_with_dets)
            print(f"      Detected {n_dets} architectural vision boxes across {len(pano_views_with_dets)} calibrated views.")
            if navvis_index is None and pano_index and pano_index.get("panos"):
                navvis_index = pano_index
        except Exception as exc:
            print(f"      [Info] Panorama vision detection skipped: {exc}")

    print(f"[2b/4] Running SpatialBIMExtractor (voxel_size={voxel_size}m, exact_as_built=True)...")
    extractor = SpatialBIMExtractor(target_lod=300, voxel_size=voxel_size, exact_as_built=True)
    manifest = extractor.extract_from_pointcloud(
        cloud_data,
        site_name=project_name,
        navvis_index=navvis_index,
        pano_views_with_dets=pano_views_with_dets,
    )
    manifest["source_point_cloud"] = os.path.abspath(resolved_cloud)

    if navvis_index:
        src_pano_path = bundle_path or resolved_pano
        manifest["navvis_bundle"] = {
            "bundle_path": os.path.abspath(src_pano_path) if src_pano_path else None,
            "datasets_count": navvis_index.get("datasets_count", 1),
            "total_panoramas": navvis_index.get("total_panoramas", 0),
            "index_json": index_path,
        }

    manifest_path = os.path.join(out_dir, f"{slug}_bim_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[3/4] Saved BIM Manifest: {manifest_path}")
    print(
        f"      Extracted: {len(manifest['levels'])} levels | {len(manifest['walls'])} walls | "
        f"{len(manifest.get('columns', []))} columns | {len(manifest.get('beams', []))} beams | "
        f"{len(manifest.get('mep_runs', []))} MEP runs ({len(manifest.get('mep_fittings', []))} fittings) | "
        f"{len(manifest.get('custom_elements', []))} custom elements | "
        f"{len(manifest['doors'])} doors | {len(manifest.get('windows', []))} windows | {len(manifest.get('spaces', []))} rooms"
    )
    for lname, qm in manifest.get("qa_metrics", {}).items():
        print(
            f"      QA [{lname}]: Z=[{qm['floor_z']:.2f}, {qm['ceiling_z']:.2f}]m | "
            f"W:{qm['walls']} C:{qm['columns']} B:{qm['beams']} | Recall@10cm={qm['wall_cloud_recall_10cm']*100:.1f}%"
        )

    try:
        from core.qa_visualizer import render_level_qa_overlays
        qa_dir = os.path.join(out_dir, "qa")
        qa_imgs = render_level_qa_overlays(cloud_data, manifest, qa_dir, project_slug=slug)
        if qa_imgs:
            print(f"      Saved {len(qa_imgs)} Per-Level QA Overlay PNG(s) in: {qa_dir}")
    except Exception as exc:
        print(f"      [Info] QA overlay rendering skipped: {exc}")

    revit_script_path = os.path.join(out_dir, f"build_{slug}_revit.py")
    BIMModelExporter(manifest).export_revit_script(revit_script_path)
    print(f"      Saved Native Revit 2024-2027 Generator: {revit_script_path}")

    ifc_path = os.path.join(out_dir, f"{slug}_BIM.ifc")
    try:
        from scripts.export_ifc import export_ifc
        print(f"[4/4] Exporting Native Editable IFC4 Model: {ifc_path}")
        export_ifc(manifest_path=manifest_path, out_ifc_path=ifc_path)
    except ImportError as exc:
        print(f"[4/4] Skipping live .ifc write (ifcopenshell not installed: {exc}).")

    elapsed = time.time() - t0
    print("================================================================================")
    print(f"  Completed {project_name} Scan-to-BIM in {elapsed:.2f}s")
    print("================================================================================")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end Scan2BIM on an E57 cloud and optional NavVis .bundle.")
    parser.add_argument(
        "--e57",
        default=r"C:\Users\ChristopherAllen\Downloads",
        help="Path to .e57/.las/.ply file or directory containing it",
    )
    parser.add_argument(
        "--bundle",
        default=r"C:\Users\ChristopherAllen\Downloads\261113_2525_Belmont_2026-11-18.bundle",
        help="Optional path to NavVis .bundle file or extracted folder",
    )
    parser.add_argument("--project", default="2525_Belmont", help="Project name")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data"), help="Output directory")
    parser.add_argument("--voxel-size", type=float, default=0.05, help="Voxel decimation grid size in meters")
    parser.add_argument("--pano-source", default=None, help="Optional .e57 (with images2D) or NavVis .bundle for panorama vision fusion")
    parser.add_argument("--no-vision", action="store_true", help="Disable GPU panorama vision detection")
    args = parser.parse_args()

    run_scan_pipeline(
        e57_path=args.e57,
        bundle_path=args.bundle,
        project_name=args.project,
        out_dir=args.out_dir,
        voxel_size=args.voxel_size,
        pano_source=args.pano_source,
        enable_vision=not args.no_vision,
    )


if __name__ == "__main__":
    main()
