"""CLI and desktop GUI entrypoint for AV Shift."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from av_common.data import load_dataset
from core.pipeline import ShiftConfig, export_shifted, run_shift


def main(argv=None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "--io-worker":
        from av_common.e57 import main as e57_main

        return e57_main(args_list[1:])

    parser = argparse.ArgumentParser(description="AV Shift — Coordinate & Datum Transformation Studio")
    parser.add_argument("--input", type=Path, help="Input point cloud (PLY/XYZ/LAS/LAZ/E57)")
    parser.add_argument("--output", type=Path, help="Output PLY file path")
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--dz", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--target-crs", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(args_list)

    if args.input:
        if not args.output:
            parser.error("--output is required when using --input")
        cfg = ShiftConfig(dx=args.dx, dy=args.dy, dz=args.dz, scale=args.scale, target_crs=args.target_crs)
        with tempfile.TemporaryDirectory(prefix="av-shift-cli-") as tmp:
            workspace = Path(tmp)
            data = load_dataset(args.input, workspace / "cache")
            result = run_shift(data, cfg, workspace / "run")
            export_shifted(result, args.output)
        return 0

    from PySide6.QtWidgets import QApplication, QMessageBox
    from av_common.theme import BrandSplash, STYLE
    from ui.app import ShiftStudio

    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    splash = None
    headless = args.smoke_test or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    try:
        if not headless:
            splash = BrandSplash()
            splash.show()
            app.processEvents()
        window = ShiftStudio()
        window.show()
        if splash is not None:
            splash.finish(window)
        if args.smoke_test:
            app.processEvents()
            shot = os.environ.get("AV_SCREENSHOT", os.path.join(tempfile.gettempdir(), "av-shift-smoke.png"))
            window.grab().save(shot)
            window.close()
            return 0
        return app.exec()
    except Exception as exc:
        if splash is not None:
            splash.close()
        if headless:
            raise
        QMessageBox.critical(None, "AV Shift Startup Error", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
