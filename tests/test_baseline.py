"""Baseline unit tests for AV Shift."""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path
import numpy as np

from av_common.data import load_dataset
from av_common.exports import write_ply
from core.pipeline import ShiftConfig, export_shifted, run_shift


class TestShiftBaseline(unittest.TestCase):
    def test_config_validation(self):
        ShiftConfig(dx=1.0, dy=-2.0, dz=3.5, scale=0.3048).validate()
        with self.assertRaises(ValueError):
            ShiftConfig(scale=0.0).validate()
        with self.assertRaises(ValueError):
            ShiftConfig(dx=float("nan")).validate()

    def test_shift_and_export_roundtrip(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            src = root / "input.ply"
            pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
            write_ply(src, {"x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2]})

            data = load_dataset(src, root / "cache")
            cfg = ShiftConfig(dx=10.0, dy=-5.0, dz=2.0, scale=2.0, target_crs="EPSG:32618")
            result = run_shift(data, cfg, root / "run")

            expected = pts * 2.0 + np.array([10.0, -5.0, 2.0])
            np.testing.assert_allclose(result.dataset.points, expected, atol=1e-9)
            self.assertEqual(result.dataset.metadata.get("crs"), "EPSG:32618")

            out = root / "nested" / "shifted.ply"
            export_shifted(result, out)
            self.assertTrue(out.exists())
            reloaded = load_dataset(out, root / "cache2")
            np.testing.assert_allclose(reloaded.points, expected, atol=1e-9)
            del data, result, reloaded
            gc.collect()


if __name__ == "__main__":
    unittest.main()
