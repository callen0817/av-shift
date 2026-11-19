"""Baseline PySide6 desktop studio shell for AV Shift."""

from __future__ import annotations

from pathlib import Path
from PySide6.QtWidgets import QDoubleSpinBox, QFileDialog, QFormLayout

from av_common.studio import Studio
from core.pipeline import ShiftConfig, export_shifted, run_shift


class ShiftStudio(Studio):
    def __init__(self):
        super().__init__("AV Shift", "Coordinate & Datum Transformation Studio")
        self.view_mode.addItems(["Original cloud", "Shifted cloud"])
        self._build_controls()
        self.refresh_actions()

    def _build_controls(self):
        form = QFormLayout()
        self.dx = QDoubleSpinBox()
        self.dy = QDoubleSpinBox()
        self.dz = QDoubleSpinBox()
        for spin in (self.dx, self.dy, self.dz):
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(4)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(1e-6, 1e6)
        self.scale.setDecimals(6)
        self.scale.setValue(1.0)
        form.addRow("Offset X", self.dx)
        form.addRow("Offset Y", self.dy)
        form.addRow("Offset Z", self.dz)
        form.addRow("Scale", self.scale)
        self.right.addLayout(form)
        self.right.addStretch()

    def process(self):
        if self.data is None:
            return
        cfg = ShiftConfig(
            dx=self.dx.value(),
            dy=self.dy.value(),
            dz=self.dz.value(),
            scale=self.scale.value(),
        )
        folder = self.fresh_folder("av-shift-run-")
        self.run_job(
            lambda cancel, progress: (
                folder,
                run_shift(self.data, cfg, folder, cancel=cancel, progress=lambda p: progress(f"Shifting... {p}%")),
            ),
            self.accept_result,
        )

    def accept_result(self, payload):
        folder, result = payload
        self._active_scratch = folder
        self.cleanup_scratch(keep=folder)
        self.result = result
        self.view_mode.setCurrentIndex(1)
        self.metrics.setText(f"Shifted {result.point_count:,} points.")
        self.update_view()
        self.refresh_actions()

    def update_view(self, *args):
        source = self.result.dataset if (self.result is not None and self.view_mode.currentIndex() == 1) else self.data
        if source is None:
            return
        ids = self.preview_ids()
        self.viewer.set_cloud(source.points[ids], source.colors[ids] if source.colors is not None else None)

    def export(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Shifted Cloud", "", "PLY (*.ply)")
        if not path:
            return
        if not path.lower().endswith(".ply"):
            path += ".ply"
        self.run_job(
            lambda cancel, _progress: export_shifted(self.result, Path(path), cancel=cancel),
            lambda out: self.log.append(f"Exported {out}"),
        )
