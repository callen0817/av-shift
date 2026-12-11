# -*- coding: utf-8 -*-
"""
Unit & integration tests for reisource_scan2bim core modules.
"""

import math
import os
import sys
import tempfile
import time
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.bim_exporter import BIMModelExporter
from core.ifc_classification import get_classification
from core.navvis_fusion import NavVisPanoPose, TriModalFusionEngine
from core.navvis_unifier import _quaternion_multiply, _rotation_matrix_to_quaternion
from core.runs_engine import LinearRun, generate_fittings
from core.spatial_extractor import SpatialBIMExtractor
from core.walls_engine import AnalyticalWall, mitre_wall_network


def _sample_wall_box(p1, p2, base_z, height, thickness, density=400, door_gap=None, seed=0):
    rng = np.random.default_rng(seed)
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    v = p2 - p1
    L = float(np.linalg.norm(v))
    d = v / L
    n = np.array([-d[1], d[0]])
    ht = thickness * 0.5

    n_pts = int(L * height * density)
    u = rng.uniform(0.0, L, size=n_pts)
    z = rng.uniform(base_z, base_z + height, size=n_pts)
    side = rng.choice([-1.0, 1.0], size=n_pts)
    noise = rng.normal(0.0, 0.004, size=n_pts)

    if door_gap is not None:
        g_start, g_end, g_h = door_gap
        keep = ~((u >= g_start) & (u <= g_end) & (z <= base_z + g_h))
        u, z, side, noise = u[keep], z[keep], side[keep], noise[keep]

    xy = p1[None, :] + np.outer(u, d) + np.outer(side * ht + noise, n)
    return np.column_stack([xy, z])


class TestCorePipeline(unittest.TestCase):
    def test_spatial_extractor_multi_room_cloud(self):
        rng = np.random.default_rng(123)
        # 8m x 5m room, floor at z=0.0, ceiling at z=2.74
        floor_xy = rng.uniform([0.0, 0.0], [8.0, 5.0], size=(2500, 2))
        floor_pts = np.column_stack([floor_xy, rng.normal(0.0, 0.003, size=2500)])
        ceil_pts = np.column_stack([floor_xy, rng.normal(2.74, 0.003, size=2500)])

        w_south = _sample_wall_box([0.0, 0.0], [8.0, 0.0], 0.0, 2.74, 0.152, seed=1)
        w_north = _sample_wall_box([0.0, 5.0], [8.0, 5.0], 0.0, 2.74, 0.152, seed=2)
        w_west = _sample_wall_box([0.0, 0.0], [0.0, 5.0], 0.0, 2.74, 0.152, seed=3)
        w_east = _sample_wall_box([8.0, 0.0], [8.0, 5.0], 0.0, 2.74, 0.152, seed=4)
        # Interior partition at X=4.0 with 0.914m door gap
        w_part = _sample_wall_box([4.0, 0.0], [4.0, 5.0], 0.0, 2.74, 0.127, door_gap=(2.0, 2.95, 2.13), seed=5)

        xyz = np.vstack([floor_pts, ceil_pts, w_south, w_north, w_west, w_east, w_part])

        t0 = time.time()
        extractor = SpatialBIMExtractor(target_lod=300, voxel_size=0.05)
        manifest = extractor.extract_from_pointcloud({"xyz": xyz}, site_name="TestClinic")
        elapsed = time.time() - t0

        self.assertLess(elapsed, 3.0)
        self.assertAlmostEqual(manifest["levels"][0]["elevation"], 0.0, delta=0.04)
        self.assertAlmostEqual(manifest["levels"][1]["elevation"], 2.74, delta=0.05)
        self.assertGreaterEqual(len(manifest["walls"]), 5)
        self.assertGreaterEqual(len(manifest["doors"]), 1)
        self.assertGreaterEqual(len(manifest["spaces"]), 1)

    def test_wall_mitring_and_residuals(self):
        w1 = AnalyticalWall("W1", "North", [0.0, 5.0], [8.0, 5.0], 0.0, 2.74, 0.152, "Exterior")
        w2 = AnalyticalWall("W2", "East", [8.0, 5.0], [8.0, 0.0], 0.0, 2.74, 0.152, "Exterior")
        joins = mitre_wall_network([w1, w2])
        self.assertIsNotNone(joins["W1"][1])
        self.assertIsNotNone(joins["W2"][0])

        poly = w1.get_mitred_polygon(join_start=joins["W1"][0], join_end=joins["W1"][1])
        self.assertEqual(len(poly), 4)
        # Outer corner at x=8.076, y=5.076
        xs = [p[0] for p in poly]
        self.assertAlmostEqual(max(xs), 8.076, delta=0.01)

        pts = _sample_wall_box([0.0, 5.0], [8.0, 5.0], 0.0, 2.74, 0.152, seed=9)
        res = w1.compute_point_residuals(pts)
        self.assertGreater(res["count"], 100)
        self.assertLess(res["mean_abs_error_m"], 0.015)

    def test_navvis_6dof_roundtrip_and_occlusion(self):
        # 30 deg yaw, 10 deg pitch, -5 deg roll quaternion
        roll, pitch, yaw = math.radians(-5), math.radians(10), math.radians(30)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        pose = NavVisPanoPose(1, "pano-000001.jpg", 1000.0, [1.0, 2.0, 1.5], [qw, qx, qy, qz])
        target = np.array([5.0, 3.5, 2.2])
        u, v = pose.project_3d_point_to_equirectangular(target)
        ray = pose.unproject_equirectangular_to_ray(u, v)
        expected_ray = (target - pose.pos) / np.linalg.norm(target - pose.pos)
        self.assertGreater(float(np.dot(ray, expected_ray)), 0.9999)

        # Occlusion check: pose_near is closer but blocked by wall points; pose_clear is unobstructed
        pose_near = NavVisPanoPose(1, "p1.jpg", 1.0, [0.0, 0.0, 1.5], [1, 0, 0, 0])
        pose_clear = NavVisPanoPose(2, "p2.jpg", 2.0, [5.0, 3.0, 1.5], [1, 0, 0, 0])
        engine = TriModalFusionEngine()
        engine.poses = [pose_near, pose_clear]
        occluder = np.array([[2.0, 0.0, 1.5], [2.0, 0.1, 1.5]])
        best_p, _ = engine.find_best_viewing_pose([5.0, 0.0, 1.5], occluder_xyz=occluder)
        self.assertEqual(best_p.id, 2)

    def test_quaternion_alignment(self):
        # 90 deg rotation around Z
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        q_align = _rotation_matrix_to_quaternion(R)
        q_out = _quaternion_multiply(q_align, [1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(abs(q_out[0]), math.sqrt(0.5), delta=1e-5)
        self.assertAlmostEqual(abs(q_out[3]), math.sqrt(0.5), delta=1e-5)

    def test_runs_and_fittings(self):
        r1 = LinearRun("D1", "Main Duct 1", "duct", [0.0, 0.0, 3.0], [4.0, 0.0, 3.0], width=0.3, height=0.2)
        r2 = LinearRun("D2", "Branch Duct 2", "duct", [4.0, 0.0, 3.0], [4.0, 3.0, 3.0], width=0.25, height=0.2)
        fittings = generate_fittings([r1, r2])
        self.assertEqual(len(fittings), 1)
        self.assertEqual(fittings[0]["ifc_class"], "IfcDuctFitting")
        self.assertAlmostEqual(fittings[0]["angle_degrees"], 90.0, delta=0.1)

    def test_ifc_classification_and_revit_exporter(self):
        ext_spec = get_classification("Exterior")
        self.assertEqual(ext_spec["ifc_class"], "IfcWall")
        self.assertEqual(ext_spec["predefined_type"], "SOLIDWALL")

        cw_spec = get_classification("CurtainWall")
        self.assertEqual(cw_spec["ifc_class"], "IfcCurtainWall")

        manifest = {
            "project": "UnitTest",
            "levels": [{"name": "01_Ground", "elevation": 0.0}],
            "slabs": [{"id": "S1", "name": "Floor", "x_min": 0, "x_max": 5, "y_min": 0, "y_max": 4, "elevation_top": 0.0, "thickness": 0.15}],
            "walls": [{"id": "W1", "name": "Wall 1", "start": [0, 0], "end": [5, 0], "base_elevation": 0.0, "height": 3.0, "thickness": 0.152}],
            "doors": [],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_py = os.path.join(tmpdir, "revit_gen.py")
            BIMModelExporter(manifest).export_revit_script(out_py)
            with open(out_py, "r", encoding="utf-8") as f:
                code = f.read()
            compile(code, out_py, "exec")

    def test_process_scan_bundle_end_to_end(self):
        import zipfile
        from scripts.process_scan_bundle import run_scan_pipeline

        rng = np.random.default_rng(77)
        floor_xy = rng.uniform([0.0, 0.0], [6.0, 4.0], size=(1500, 2))
        floor_pts = np.column_stack([floor_xy, rng.normal(0.0, 0.003, size=1500)])
        ceil_pts = np.column_stack([floor_xy, rng.normal(2.74, 0.003, size=1500)])
        w_s = _sample_wall_box([0.0, 0.0], [6.0, 0.0], 0.0, 2.74, 0.152, seed=10)
        w_n = _sample_wall_box([0.0, 4.0], [6.0, 4.0], 0.0, 2.74, 0.152, seed=11)
        xyz = np.vstack([floor_pts, ceil_pts, w_s, w_n])

        with tempfile.TemporaryDirectory() as tmpdir:
            cloud_npz = os.path.join(tmpdir, "2525_Belmont.npz")
            np.savez(cloud_npz, xyz=xyz)

            bundle_zip = os.path.join(tmpdir, "261113_2525_Belmont_2026-11-18.bundle")
            with zipfile.ZipFile(bundle_zip, "w") as zf:
                zf.writestr(
                    "dataset_walk_01/poses.csv",
                    "timestamp;x;y;z;qx;qy;qz;qw\n1700000000.0;1.0;2.0;1.5;0.0;0.0;0.0;1.0\n",
                )

            manifest_path = run_scan_pipeline(
                e57_path=tmpdir,
                bundle_path=bundle_zip,
                project_name="2525_Belmont",
                out_dir=tmpdir,
            )
            self.assertTrue(os.path.isfile(manifest_path))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "build_2525_belmont_revit.py")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "2525_belmont_navvis_index.json")))

    def test_exact_as_built_and_archive_crawler(self):
        from scripts.crawl_project_archive import crawl_roots

        # Exact as-built preserves measured non-catalog thickness (e.g. 0.173m)
        w_exact = AnalyticalWall("WE", "Exact", [0.0, 0.0], [4.0, 0.0], 0.0, 2.74, 0.1734, "Interior", exact_as_built=True)
        self.assertAlmostEqual(w_exact.thickness, 0.173, places=3)

        # Catalog snap mode snaps 0.158m -> 0.152m
        w_snap = AnalyticalWall("WS", "Snap", [0.0, 0.0], [4.0, 0.0], 0.0, 2.74, 0.158, "Exterior", exact_as_built=False)
        self.assertAlmostEqual(w_snap.thickness, 0.152, places=3)

        # Crawler classifies paired, raw_only, and bim_only folders
        with tempfile.TemporaryDirectory() as tmpdir:
            p_dir = os.path.join(tmpdir, "Proj_Paired")
            r_dir = os.path.join(tmpdir, "Proj_Raw")
            b_dir = os.path.join(tmpdir, "Proj_BIM")
            for d in (p_dir, r_dir, b_dir):
                os.makedirs(d, exist_ok=True)
            open(os.path.join(p_dir, "scan.e57"), "w").close()
            open(os.path.join(p_dir, "model.rvt"), "w").close()
            open(os.path.join(r_dir, "walk.bundle"), "w").close()
            open(os.path.join(b_dir, "existing.ifc"), "w").close()

            inv = crawl_roots([tmpdir], max_depth=3)
            self.assertEqual(inv["summary"]["paired_scan_and_bim_count"], 1)
            self.assertEqual(inv["summary"]["raw_scans_only_count"], 1)
            self.assertEqual(inv["summary"]["bim_models_only_count"], 1)

    def test_cluttered_single_story_datums_and_window_detection(self):
        rng = np.random.default_rng(42)
        # 8m x 5m room rotated 35 deg, floor at -0.58m, ceiling at +2.25m, plus heavy desk clutter at +0.18m
        floor_xy = rng.uniform([0.0, 0.0], [8.0, 5.0], size=(2500, 2))
        floor_pts = np.column_stack([floor_xy, rng.normal(-0.58, 0.004, size=2500)])
        floor_nor = np.tile([0.0, 0.0, 1.0], (len(floor_pts), 1))

        desk_xy = rng.uniform([1.0, 1.0], [6.0, 3.5], size=(1200, 2))
        desk_pts = np.column_stack([desk_xy, rng.normal(0.18, 0.004, size=1200)])
        desk_nor = np.tile([0.0, 0.0, 1.0], (len(desk_pts), 1))

        ceil_pts = np.column_stack([floor_xy, rng.normal(2.25, 0.004, size=2500)])
        ceil_nor = np.tile([0.0, 0.0, -1.0], (len(ceil_pts), 1))

        # South wall with a 1.40m wide window (sill at floor+0.65m, head at floor+2.10m)
        w_s = _sample_wall_box([0.0, 0.0], [8.0, 0.0], -0.58, 2.83, 0.152, seed=21)
        win_mask = ~((w_s[:, 0] >= 3.3) & (w_s[:, 0] <= 4.7) & (w_s[:, 2] >= -0.58 + 0.65) & (w_s[:, 2] <= -0.58 + 2.15))
        w_s = w_s[win_mask]
        w_s_nor = np.where((w_s[:, 1:2] >= 0.0), [0.0, 1.0, 0.0], [0.0, -1.0, 0.0])

        w_n = _sample_wall_box([0.0, 5.0], [8.0, 5.0], -0.58, 2.83, 0.152, seed=22)
        w_n_nor = np.where((w_n[:, 1:2] <= 5.0), [0.0, -1.0, 0.0], [0.0, 1.0, 0.0])

        w_w = _sample_wall_box([0.0, 0.0], [0.0, 5.0], -0.58, 2.83, 0.152, seed=23)
        w_w_nor = np.where((w_w[:, 0:1] >= 0.0), [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0])

        w_e = _sample_wall_box([8.0, 0.0], [8.0, 5.0], -0.58, 2.83, 0.152, seed=24)
        w_e_nor = np.where((w_e[:, 0:1] <= 8.0), [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])

        xyz = np.vstack([floor_pts, desk_pts, ceil_pts, w_s, w_n, w_w, w_e])
        nor = np.vstack([floor_nor, desk_nor, ceil_nor, w_s_nor, w_n_nor, w_w_nor, w_e_nor])

        # Rotate the whole scene by 35 degrees to test BAC-aligned IfcSpace polygons
        ang = math.radians(35.0)
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        xyz = xyz @ R.T
        nor = nor @ R.T

        extractor = SpatialBIMExtractor(target_lod=300, voxel_size=0.05, exact_as_built=True)
        manifest = extractor.extract_from_pointcloud({"xyz": xyz, "normals": nor}, site_name="ClutteredRotatedRoom")

        # Must recover floor (-0.58) and ceiling (+2.25), NOT desk height (+0.18)!
        self.assertAlmostEqual(manifest["levels"][0]["elevation"], -0.58, delta=0.06)
        self.assertAlmostEqual(manifest["levels"][1]["elevation"], 2.25, delta=0.06)
        self.assertGreaterEqual(len(manifest["walls"]), 4)
        self.assertGreaterEqual(len(manifest["windows"]), 1)
        # Window width should preserve measured ~1.4m (not snapped to door catalog!)
        self.assertGreaterEqual(manifest["windows"][0]["width"], 1.1)

        # BAC-aligned space polygon area should closely match flood-fill area (ratio ~1.0, NOT ~2.0!)
        from core.benchmark_engine import evaluate_manifest_qa
        qa = evaluate_manifest_qa(manifest)
        self.assertGreaterEqual(len(manifest["spaces"]), 1)
        self.assertLess(qa["mean_space_poly_to_area_ratio"], 1.25)

    def test_learned_priors_and_opening_exact_mode(self):
        from core.learned_architectural_priors import get_beam_priors, get_door_width_catalog, get_wall_thickness_catalog, get_window_priors

        self.assertGreaterEqual(len(get_wall_thickness_catalog()), 6)
        self.assertGreaterEqual(len(get_door_width_catalog()), 5)
        wp = get_window_priors()
        self.assertLess(wp["sill_min"], wp["sill_max"])
        bp = get_beam_priors()
        self.assertLess(bp["width_min"], bp["width_max"])

        # Exact mode and Windows should not snap width to door catalog
        w = AnalyticalWall("WT", "Test", [0.0, 0.0], [5.0, 0.0], 0.0, 3.0, 0.152, exact_as_built=True)
        w.add_opening("WIN_1", "Window 1", 2.5, 1.372, 1.5, sill_z=0.72, opening_type="Window")
        self.assertAlmostEqual(w.openings[0]["width"], 1.372, places=3)

    def test_bridge_corner_doorways(self):
        from core.spatial_extractor import bridge_corner_doorways

        # Wall W1 runs along Y=0 from X=0..4.0, stopping 0.90m short of perpendicular wall W2 at X=4.9
        w1 = AnalyticalWall("W1", "Wall 1", [0.0, 0.0], [4.0, 0.0], 0.0, 2.74, 0.152, "Interior", exact_as_built=True)
        w2 = AnalyticalWall("W2", "Wall 2", [4.9, -1.0], [4.9, 3.0], 0.0, 2.74, 0.152, "Interior", exact_as_built=True)

        # Synthetic vertical-normal header points spanning X=4.0..4.9, Z=2.10..2.65
        rng = np.random.default_rng(7)
        xs = rng.uniform(4.02, 4.88, size=120)
        ys = rng.normal(0.0, 0.02, size=120)
        zs = rng.uniform(2.10, 2.62, size=120)
        hdr_xyz = np.column_stack([xs, ys, zs])
        hdr_nor = np.tile([0.0, 1.0, 0.0], (len(hdr_xyz), 1))

        bridge_corner_doorways([w1, w2], hdr_xyz, hdr_nor, floor_z=0.0, ceiling_z=2.74, exact_as_built=True)
        self.assertAlmostEqual(w1.length, 4.9, delta=0.05)
        self.assertEqual(len(w1.openings), 1)
        self.assertEqual(w1.openings[0]["type"], "Door")

    def test_ifc_ground_truth_benchmark_roundtrip(self):
        import json
        from core.benchmark_engine import benchmark_against_ifc
        from scripts.export_ifc import export_ifc

        manifest = {
            "project": "GT_Roundtrip",
            "levels": [{"id": "Level_00", "name": "L1", "elevation": 0.0}],
            "slabs": [],
            "walls": [
                {"id": "W1", "name": "North", "type": "Exterior", "start": [0.0, 0.0], "end": [6.0, 0.0], "length": 6.0, "base_z": 0.0, "height": 3.0, "thickness": 0.20},
                {"id": "W2", "name": "East", "type": "Interior", "start": [6.0, 0.0], "end": [6.0, 4.0], "length": 4.0, "base_z": 0.0, "height": 3.0, "thickness": 0.15},
            ],
            "doors": [{"id": "D1", "name": "Door 1", "host": "W1", "offset": 3.0, "width": 0.914, "height": 2.134, "sill_z": 0.0, "pos": [3.0, 0.0, 0.0]}],
            "windows": [],
            "columns": [{"id": "C1", "name": "Col 1", "center": [2.0, 2.0], "width": 0.30, "depth": 0.30, "base_z": 0.0, "height": 3.0}],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            m_path = os.path.join(tmpdir, "m.json")
            ifc_path = os.path.join(tmpdir, "gt.ifc")
            with open(m_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            export_ifc(manifest_path=m_path, out_ifc_path=ifc_path)
            rep = benchmark_against_ifc(ifc_path, m_path)
            self.assertGreaterEqual(rep["walls"]["f1"], 0.95)
            self.assertLess(rep["walls"]["mean_centerline_error_mm"], 5.0)
            self.assertEqual(rep["doors"]["f1"], 1.0)
            self.assertEqual(rep["columns"]["f1"], 1.0)

    def test_low_divider_parapet_wall_extraction(self):
        rng = np.random.default_rng(99)
        floor_xy = rng.uniform([0.0, 0.0], [6.0, 5.0], size=(2000, 2))
        floor_pts = np.column_stack([floor_xy, rng.normal(0.0, 0.003, size=2000)])
        floor_nor = np.tile([0.0, 0.0, 1.0], (len(floor_pts), 1))
        ceil_pts = np.column_stack([floor_xy, rng.normal(2.80, 0.003, size=2000)])
        ceil_nor = np.tile([0.0, 0.0, -1.0], (len(ceil_pts), 1))

        # Full-height north & west walls + half-height 1.15m parapet wall along Y=0
        w_n = _sample_wall_box([0.0, 5.0], [6.0, 5.0], 0.0, 2.80, 0.152, seed=31)
        w_n_nor = np.where((w_n[:, 1:2] <= 5.0), [0.0, -1.0, 0.0], [0.0, 1.0, 0.0])
        w_w = _sample_wall_box([0.0, 0.0], [0.0, 5.0], 0.0, 2.80, 0.152, seed=32)
        w_w_nor = np.where((w_w[:, 0:1] >= 0.0), [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0])
        w_par = _sample_wall_box([0.0, 0.0], [6.0, 0.0], 0.0, 1.15, 0.200, seed=33)
        w_par_nor = np.where((w_par[:, 1:2] >= 0.0), [0.0, 1.0, 0.0], [0.0, -1.0, 0.0])

        xyz = np.vstack([floor_pts, ceil_pts, w_n, w_w, w_par])
        nor = np.vstack([floor_nor, ceil_nor, w_n_nor, w_w_nor, w_par_nor])

        extractor = SpatialBIMExtractor(target_lod=300, voxel_size=0.05, exact_as_built=True)
        manifest = extractor.extract_from_pointcloud({"xyz": xyz, "normals": nor}, site_name="ParapetTest")
        low_walls = [w for w in manifest["walls"] if w["type"] == "LowDivider"]
        self.assertGreaterEqual(len(low_walls), 1)
        self.assertAlmostEqual(low_walls[0]["height"], 1.15, delta=0.12)

    def test_mep_priors_and_cloud_cache_safety(self):
        from core.learned_architectural_priors import get_mep_priors
        from scripts.process_scan_bundle import free_cloud_cache

        mp = get_mep_priors()
        self.assertGreater(mp["duct_dim_median"], 0.0)
        self.assertGreater(len(mp["duct_dim_modes"]), 0)

        # free_cloud_cache MUST NOT delete or modify regular local temp files
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"scan2bim-local-test")
            tmp_path = tf.name
        try:
            res = free_cloud_cache(tmp_path)
            self.assertFalse(res)
            self.assertTrue(os.path.isfile(tmp_path))
        finally:
            os.remove(tmp_path)

    def test_rvt_gt_json_priors_and_aligned_benchmark(self):
        import json
        from core.benchmark_engine import benchmark_against_rvt_gt
        from scripts.ingest_ifc_priors import extract_rvt_json_stats

        # GT Revit model aligned to Project North (axis-aligned), with linked PointCloudInstance rotated +90 deg and shifted (+10, +5)
        rvt_gt = {
            "project": "TestRVT",
            "levels": [{"name": "L1", "elevation": 0.0}, {"name": "L2", "elevation": 3.2}],
            "walls": [
                {"id": "1", "name": "Ext 8in", "start": [10.0, 5.0], "end": [10.0, 11.0], "base_z": 0.0, "length": 6.0, "thickness": 0.203, "height": 3.2, "is_external": True},
                {"id": "2", "name": "Int 5in", "start": [10.0, 11.0], "end": [6.0, 11.0], "base_z": 0.0, "length": 4.0, "thickness": 0.127, "height": 3.2, "is_external": False},
            ],
            "doors": [{"id": "3", "name": "36x84", "pos": [10.0, 8.0, 0.0], "width": 0.914, "height": 2.134}],
            "windows": [{"id": "4", "name": "48x60", "pos": [8.0, 11.0, 0.9], "width": 1.219, "height": 1.524, "sill_m": 0.9}],
            "columns": [],
            "beams": [],
            "floors": [{"id": "5", "thickness": 0.15}],
            "ducts": [{"id": "6", "width": 0.30, "height": 0.20}],
            "pipes": [{"id": "7", "diameter": 0.05}],
            "point_clouds": [
                # Real Revit PointCloudInstance transforms include meters-to-feet scale (~3.28084) in BasisX/BasisY
                {"name": "linked.rcs", "origin_m": [10.0, 5.0, 0.0], "basis_x": [0.0, 3.28084, 0.0], "basis_y": [-3.28084, 0.0, 0.0]}
            ],
        }
        # Auto manifest in raw point cloud frame (before +90 deg rot & (+10,+5) shift)
        auto_m = {
            "project": "TestAuto",
            "walls": [
                {"id": "W1", "start": [0.0, 0.0], "end": [6.0, 0.0], "length": 6.0, "thickness": 0.200},
                {"id": "W2", "start": [6.0, 0.0], "end": [6.0, 4.0], "length": 4.0, "thickness": 0.127},
            ],
            "doors": [{"id": "D1", "pos": [3.0, 0.0, 0.0]}],
            "windows": [{"id": "WIN1", "pos": [6.0, 2.0, 0.9]}],
            "columns": [],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            gt_p = os.path.join(tmpdir, "test_rvt_gt.json")
            au_p = os.path.join(tmpdir, "auto.json")
            with open(gt_p, "w", encoding="utf-8") as f:
                json.dump(rvt_gt, f)
            with open(au_p, "w", encoding="utf-8") as f:
                json.dump(auto_m, f)

            st = extract_rvt_json_stats(gt_p)
            self.assertEqual(st["counts"]["walls"], 2)
            self.assertEqual(len(st["raw"]["mep_duct_dim"]), 1)

            rep = benchmark_against_rvt_gt(gt_p, au_p)
            self.assertIn("PointCloudInstance", rep["alignment_used"])
            self.assertGreaterEqual(rep["walls"]["f1"], 0.99)
            self.assertGreaterEqual(rep["walls_in_gt_scope"]["f1"], 0.99)
            self.assertEqual(rep["doors"]["f1"], 1.0)
            self.assertEqual(rep["windows"]["f1"], 1.0)

    def test_zip_wrapped_acc_rvt_unwrapper(self):
        import zipfile
        from scripts.batch_ingest_rvt import OLE2_MAGIC, _unwrap_if_zip_rvt

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Valid ACC Cloud-Published ZIP container wrapping host + linked OLE2 .rvt files
            zip_rvt = os.path.join(tmpdir, "malibu_mep.rvt")
            with zipfile.ZipFile(zip_rvt, "w") as zf:
                zf.writestr("Malibu_MEP.rvt", OLE2_MAGIC + b"HOST_PAYLOAD_123456")
                zf.writestr("Malibu_STR.rvt", OLE2_MAGIC + b"LINKED")
            ok, note = _unwrap_if_zip_rvt(zip_rvt, "Malibu_MEP.rvt")
            self.assertTrue(ok)
            self.assertIn("UNWRAPPED_ZIP", note)
            with open(zip_rvt, "rb") as f:
                self.assertTrue(f.read().startswith(OLE2_MAGIC + b"HOST_PAYLOAD"))

            # 2. Invalid non-OLE2 / non-ZIP file is cleanly rejected
            bad_rvt = os.path.join(tmpdir, "corrupt.rvt")
            with open(bad_rvt, "wb") as f:
                f.write(b"NOT_A_REVIT_FILE")
            ok_bad, note_bad = _unwrap_if_zip_rvt(bad_rvt, "corrupt.rvt")
            self.assertFalse(ok_bad)
            self.assertIn("NOT_OLE2", note_bad)

    def test_discover_local_rvts_filters_project1_and_backups(self):
        from scripts.batch_ingest_rvt import discover_local_rvts

        with tempfile.TemporaryDirectory() as tmpdir:
            p_dir = os.path.join(tmpdir, "2022", "22030_SampleHouse")
            os.makedirs(os.path.join(p_dir, "220301"), exist_ok=True)
            os.makedirs(os.path.join(p_dir, "220501"), exist_ok=True)
            os.makedirs(os.path.join(p_dir, "Backup"), exist_ok=True)

            payload_small = b"X" * 1_200_000
            payload_large = b"Y" * 1_600_000
            # Should be skipped: Project1.rvt, .0001.rvt backup, Backup folder
            for rel, data in (
                (os.path.join(p_dir, "Project1.rvt"), payload_large),
                (os.path.join(p_dir, "House.0001.rvt"), payload_large),
                (os.path.join(p_dir, "Backup", "House_old.rvt"), payload_large),
                # Two dated revisions: should deduplicate to the larger/newer one
                (os.path.join(p_dir, "220301", "House.rvt"), payload_small),
                (os.path.join(p_dir, "220501", "House.rvt"), payload_large),
            ):
                with open(rel, "wb") as f:
                    f.write(data)

            found = discover_local_rvts(tmpdir, dedup_revisions=True)
            self.assertEqual(len(found), 1)
            self.assertTrue(found[0]["rvt"].endswith(os.path.join("220501", "House.rvt")))

    def test_recessed_window_and_closed_door_detection(self):
        from core.spatial_extractor import AnalyticalWall, _detect_wall_openings_2d

        rng = np.random.default_rng(123)
        wall = AnalyticalWall("W_REC", "Test Wall", [0.0, 0.0], [8.0, 0.0], base_z=0.0, height=2.8, raw_thickness=0.16, exact_as_built=True)
        # Sample dense wall points on front face y=+0.08m and back face y=-0.08m
        u_all = rng.uniform(0.0, 8.0, size=6000)
        z_all = rng.uniform(0.12, 2.72, size=6000)
        y_all = np.where(rng.random(6000) > 0.5, 0.08, -0.08) + rng.normal(0.0, 0.004, size=6000)

        # Window at u in [1.5, 2.3] (0.80m wide), z in [0.85, 2.05]: recessed glass/blinds at y=0.0m (8cm behind face!)
        in_win = (u_all >= 1.5) & (u_all <= 2.3) & (z_all >= 0.85) & (z_all <= 2.05)
        y_all[in_win] = rng.normal(0.0, 0.004, size=int(np.count_nonzero(in_win)))

        # Closed narrow door at u in [5.2, 5.9] (0.70m wide), z in [0.0, 2.05]: recessed door leaf at y=0.0m
        in_door = (u_all >= 5.2) & (u_all <= 5.9) & (z_all <= 2.05)
        y_all[in_door] = rng.normal(0.0, 0.004, size=int(np.count_nonzero(in_door)))

        pts = np.column_stack([u_all, y_all, z_all])
        _detect_wall_openings_2d(wall, pts, floor_z=0.0, ceiling_z=2.8)
        doors = [o for o in wall.openings if o["type"] == "Door"]
        wins = [o for o in wall.openings if o["type"] == "Window"]
        self.assertEqual(len(doors), 1)
        self.assertAlmostEqual(doors[0]["offset"], 5.55, delta=0.15)
        self.assertEqual(len(wins), 1)
        self.assertAlmostEqual(wins[0]["offset"], 1.90, delta=0.15)
        self.assertAlmostEqual(wins[0]["sill_z"], 0.85, delta=0.15)

    def test_mep_run_extraction_and_column_priors(self):
        from core.learned_architectural_priors import get_column_priors
        from core.runs_engine import extract_mep_runs

        cp = get_column_priors()
        self.assertLessEqual(cp["dim_min"], 0.11)
        self.assertGreaterEqual(cp["dim_max"], 1.20)

        # Synthetic overhead L-shaped 100mm pipe run in ceiling zone (Z=2.65m) -> 2 pipe segments + 1 bend fitting
        rng = np.random.default_rng(77)
        # Segment 1: X in [1.0, 4.0], Y=2.0, Z=2.65, radius=0.05m
        n1 = 400
        th1 = rng.uniform(0, 2 * np.pi, n1)
        x1 = rng.uniform(1.0, 4.0, n1)
        p1 = np.column_stack([x1, 2.0 + 0.05 * np.cos(th1), 2.65 + 0.05 * np.sin(th1)])
        # Segment 2 (offset by 0.25m so DBSCAN separates them into 2 connected runs meeting near (4.0, 2.0, 2.65)):
        n2 = 400
        th2 = rng.uniform(0, 2 * np.pi, n2)
        y2 = rng.uniform(2.15, 5.0, n2)
        p2 = np.column_stack([4.0 + 0.05 * np.cos(th2), y2, 2.65 + 0.05 * np.sin(th2)])
        # Overhead rectangular 350x250mm HVAC duct at X=1.5, Y in [1.0, 4.5], Z=2.75
        n3 = 600
        yd = rng.uniform(1.0, 4.5, n3)
        xd = 1.5 + rng.uniform(-0.175, 0.175, n3)
        zd = 2.75 + rng.uniform(-0.125, 0.125, n3)
        p3 = np.column_stack([xd, yd, zd])

        xyz = np.vstack([p1, p2, p3])
        nor = np.zeros_like(xyz)
        runs, fits = extract_mep_runs(
            xyz, nor, walls=[], columns=[], beams=[],
            floor_z=0.0, ceiling_z=3.0, next_floor_z=3.3,
        )
        cats = {r["category"] for r in runs}
        self.assertIn("pipe", cats)
        self.assertIn("duct", cats)
        self.assertGreaterEqual(len(runs), 2)

    def test_pano_vision_ray_projection_and_multiview_fusion(self):
        from core.pano_vision_fusion import (
            CalibratedPanoView,
            _equirect_to_rectilinear_views,
            fuse_pano_detections_to_walls,
        )
        from core.spatial_extractor import AnalyticalWall

        # Wall along Y=3.0 from X=0.0 to X=6.0 (normal=[0, -1] or [0, +1])
        w_front = AnalyticalWall("W_FRONT", "Front Wall", [0.0, 3.0], [6.0, 3.0], base_z=0.0, height=2.8, raw_thickness=0.15, exact_as_built=True)
        # Parallel occluded back wall at Y=5.0
        w_back = AnalyticalWall("W_BACK", "Back Wall", [0.0, 5.0], [6.0, 5.0], base_z=0.0, height=2.8, raw_thickness=0.15, exact_as_built=True)
        # Pre-existing LiDAR opening on W_FRONT at u=4.5m to test vision corroboration (no duplicate)
        w_front.add_opening("OP_LIDAR_1", "LiDAR Window", 4.5, 1.1, 1.2, 0.9, "Window")

        # Two ASTM E57 pinhole cameras looking along +Y (cam +X=+X_w, +Y=+Z_w, -Z=+Y_w => R col2=[0,-1,0])
        R_look_y = np.array([
            [1.0, 0.0,  0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0,  0.0],
        ], dtype=float)
        v1 = CalibratedPanoView("v1", "st1", np.array([2.0, 0.5, 1.5]), R_look_y, 1024, 1024, 512.0, 512.0, 512.0, 512.0)
        v2 = CalibratedPanoView("v2", "st2", np.array([3.2, 0.7, 1.5]), R_look_y, 1024, 1024, 512.0, 512.0, 512.0, 512.0)

        # Project a real closed door on W_FRONT at X in [1.55, 2.45], Z in [0.0, 2.05] into both cameras
        def _box_for_rect(view, x0, x1, y_wall, z0, z1, sem, conf):
            pts = [
                view.project_world_point([x0, y_wall, z1]),
                view.project_world_point([x1, y_wall, z0]),
            ]
            us = [p[0] for p in pts]
            vs = [p[1] for p in pts]
            return {"x1": min(us), "y1": min(vs), "x2": max(us), "y2": max(vs), "semantic": sem, "conf": conf}

        det_d1 = _box_for_rect(v1, 1.55, 2.45, 3.0, 0.0, 2.05, "Door", 0.24)
        det_d2 = _box_for_rect(v2, 1.55, 2.45, 3.0, 0.0, 2.05, "Door", 0.23)
        # Corroborate existing LiDAR window at u=4.5 (X in [3.95, 5.05], Z in [0.9, 2.1])
        det_w2 = _box_for_rect(v2, 3.95, 5.05, 3.0, 0.9, 2.1, "Window", 0.55)
        # Single weak false positive at u=0.8 (must be rejected)
        det_fp = _box_for_rect(v1, 0.5, 1.1, 3.0, 0.0, 2.0, "Door", 0.19)

        stats = fuse_pano_detections_to_walls(
            [w_front, w_back],
            [(v1, [det_d1, det_fp]), (v2, [det_d2, det_w2])],
            floor_z=0.0,
            ceiling_z=2.8,
        )
        self.assertEqual(stats["added_doors"], 1)
        self.assertEqual(stats["verified_lidar"], 1)
        self.assertEqual(len(w_back.openings), 0)  # Occluded back wall gets 0 leaks
        doors = [o for o in w_front.openings if o["type"] == "Door"]
        wins = [o for o in w_front.openings if o["type"] == "Window"]
        self.assertEqual(len(doors), 1)
        self.assertAlmostEqual(doors[0]["offset"], 2.00, delta=0.08)
        self.assertAlmostEqual(doors[0]["width"], 0.90, delta=0.08)
        self.assertEqual(len(wins), 1)  # Corroborated, not duplicated
        self.assertTrue(wins[0].get("vision_verified"))

        # Verify equirectangular -> rectilinear slicing preserves 6 valid horizontal views
        eq_dummy = np.zeros((256, 512, 3), dtype=np.uint8)
        crops = _equirect_to_rectilinear_views(eq_dummy, np.array([0.0, 0.0, 1.5]), np.eye(3), "eq0", n_yaw=6, out_size=128)
        self.assertEqual(len(crops), 6)
        self.assertTrue(all(v.is_horizontal_view() and img.shape == (128, 128, 3) for v, img in crops))

        # Verify native NavVis .nvr cubemap decoder + 24-bit depth decoder + 3D depth casework extraction
        import cv2
        from core.pano_vision_fusion import (
            decode_nvr_depth_faces,
            decode_nvr_horizontal_cubemap_faces,
            enrich_detections_with_depth,
            extract_casework_from_pano_detections,
        )

        tile = np.full((8, 16, 3), 128, dtype=np.uint8)
        ok, enc = cv2.imencode(".webp", tile)
        self.assertTrue(ok)
        # Encode exact 2500 mm = 2.500 m depth tile (R=196, G=9, B=0 -> BGR=[0, 9, 196])
        depth_tile = np.zeros((8, 16, 3), dtype=np.uint8)
        depth_tile[..., 2] = 196
        depth_tile[..., 1] = 9
        depth_tile[..., 0] = 0
        ok_d, enc_d = cv2.imencode(".png", depth_tile)
        self.assertTrue(ok_d)

        raw_nvr = b"NVR\x01" + (enc.tobytes() * 48) + (enc_d.tobytes() * 48)
        nvr_faces = decode_nvr_horizontal_cubemap_faces(
            raw_nvr, np.array([1.0, 2.0, 1.6]), np.eye(3), "nvr0", level=0, include_depth=True
        )
        self.assertEqual(len(nvr_faces), 4)
        expected_fwds = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
        for (vf, img_f, dm_f), efwd in zip(nvr_faces, expected_fwds):
            self.assertEqual(img_f.shape, (32, 32, 3))
            self.assertAlmostEqual(float(np.linalg.det(vf.R_cam_to_world)), 1.0, places=5)
            self.assertTrue(np.allclose(vf.forward_world, efwd, atol=1e-5))
            self.assertIsNotNone(dm_f)
            self.assertAlmostEqual(float(np.median(dm_f)), 2.500, delta=0.002)

        # Verify depth enrichment + 3D casework clustering
        vf0, _, dm0 = nvr_faces[0]
        cw_dets = [{"x1": 6.0, "y1": 12.0, "x2": 26.0, "y2": 28.0, "conf": 0.55, "raw_label": "cabinet", "semantic": "Casework"}]
        enrich_detections_with_depth(vf0, cw_dets, dm0)
        self.assertAlmostEqual(cw_dets[0]["optical_depth_m"], 2.500, delta=0.005)
        self.assertIn("pt3d", cw_dets[0])
        self.assertIn("bbox3d", cw_dets[0])
        cw_list = extract_casework_from_pano_detections([(vf0, cw_dets)], floor_z=0.0, ceiling_z=2.8)
        self.assertEqual(len(cw_list), 1)
        self.assertEqual(cw_list[0]["revit_category"], "OST_Casework")
        self.assertEqual(cw_list[0]["source"], "pano_depth_vision")

    def test_camera_guided_and_indoor_story_detection(self):
        from core.spatial_extractor import detect_building_stories

        rng = np.random.default_rng(123)
        # Huge exterior yard at Z=-1.4m (20,000 points, no ceiling above!)
        yard = np.column_stack([rng.uniform(-40, 40, 20000), rng.uniform(-40, 40, 20000), rng.normal(-1.4, 0.02, 20000)])
        yard_n = np.tile([0.0, 0.0, 1.0], (len(yard), 1))

        # 2-story indoor house inside X=[0,10], Y=[0,10]: L1 Z=0.0..2.5, L2 Z=2.7..5.2
        def _slab(z, nz, n=2500):
            p = np.column_stack([rng.uniform(0, 10, n), rng.uniform(0, 10, n), rng.normal(z, 0.015, n)])
            return p, np.tile([0.0, 0.0, nz], (n, 1))

        f1, f1n = _slab(0.0, 1.0)
        c1, c1n = _slab(2.5, -1.0)
        f2, f2n = _slab(2.7, 1.0)
        c2, c2n = _slab(5.2, -1.0)
        xyz = np.vstack([yard, f1, c1, f2, c2])
        nor = np.vstack([yard_n, f1n, c1n, f2n, c2n])

        # 1. Pure LiDAR (no cameras): indoor ceiling-covered filter must ignore exterior yard and find BOTH stories
        stories_lidar = detect_building_stories(xyz, normals=nor, navvis_index=None)
        self.assertEqual(len(stories_lidar), 2)
        self.assertAlmostEqual(stories_lidar[0]["floor_z"], 0.0, delta=0.15)
        self.assertAlmostEqual(stories_lidar[1]["floor_z"], 2.7, delta=0.15)

        # 2. Camera-guided (E57/NavVis tripod poses at Z=1.5m & Z=4.2m): must also recover BOTH stories
        cam_panos = (
            [{"global_pose": [float(x), 5.0, 1.50]} for x in np.linspace(1.5, 8.5, 8)]
            + [{"global_pose": [float(x), 5.0, 4.20]} for x in np.linspace(1.5, 8.5, 8)]
        )
        stories_cam = detect_building_stories(xyz, normals=nor, navvis_index={"panos": cam_panos, "site_floors": []})
        self.assertEqual(len(stories_cam), 2)
        self.assertAlmostEqual(stories_cam[0]["floor_z"], 0.0, delta=0.15)
        self.assertAlmostEqual(stories_cam[1]["floor_z"], 2.7, delta=0.15)

    def test_wall_graph_dedup_camera_doorway_and_mullion_bays(self):
        import cv2
        from core.pano_vision_fusion import estimate_window_mullion_bays
        from core.spatial_extractor import AnalyticalWall, refine_wall_graph_with_camera_rays

        # 1. Parallel split-wall deduplication + camera trajectory doorway carving
        w1 = AnalyticalWall("W1", "Main Wall", [0.0, 2.0], [6.0, 2.0], base_z=0.0, height=2.7, raw_thickness=0.12, exact_as_built=True)
        w2 = AnalyticalWall("W2", "Split Face", [0.5, 2.18], [5.5, 2.18], base_z=0.0, height=2.7, raw_thickness=0.10, exact_as_built=True)
        # Camera walks straight through wall at X=3.0 from Y=1.2 -> Y=2.8
        cam_xy = np.array([[3.0, 1.2], [3.0, 2.8]], dtype=float)
        refined = refine_wall_graph_with_camera_rays([w1, w2], story_camera_xy=cam_xy, floor_z=0.0, ceiling_z=2.7)
        self.assertEqual(len(refined), 1)
        self.assertGreater(refined[0].thickness, 0.15)
        t_doors = [o for o in refined[0].openings if o.get("source") == "camera_trajectory"]
        self.assertEqual(len(t_doors), 1)
        self.assertAlmostEqual(t_doors[0]["offset"], 3.0, delta=0.05)

        # 2. Synthetic 3-bay window with 2 interior vertical dark mullions -> must detect 3 bays!
        win_img = np.full((200, 300, 3), 230, dtype=np.uint8)
        win_img[:, 98:104] = 30
        win_img[:, 198:204] = 30
        bays = estimate_window_mullion_bays(win_img, 0, 0, 300, 200)
        self.assertEqual(bays, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
