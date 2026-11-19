"""Baseline deterministic coordinate-shift pipeline for AV Shift."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np

from av_common.data import Dataset, allocate, check_cancel
from av_common.exports import cloud_fields, protect_source, write_ply


@dataclass
class ShiftConfig:
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    scale: float = 1.0
    target_crs: str | None = None

    def validate(self) -> ShiftConfig:
        values = (self.dx, self.dy, self.dz, self.scale)
        if not all(np.isfinite(values)):
            raise ValueError("Shift parameters must be finite.")
        if self.scale <= 0:
            raise ValueError("Scale factor must be strictly positive.")
        return self


@dataclass
class ShiftResult:
    dataset: Dataset
    config: ShiftConfig
    point_count: int


def run_shift(
    data: Dataset,
    config: ShiftConfig,
    workspace: Path,
    cancel=None,
    progress=None,
) -> ShiftResult:
    """Apply a deterministic scale + translation shift into a disk-backed Dataset."""
    config.validate()
    cancel = cancel or (lambda: False)
    n = len(data.points)
    out_points = allocate(workspace, "shifted_points", (n, 3), "float64")
    offset = np.array([config.dx, config.dy, config.dz], dtype=np.float64)

    chunk = 500_000
    for start in range(0, n, chunk):
        check_cancel(cancel)
        end = min(start + chunk, n)
        out_points[start:end] = data.points[start:end] * config.scale + offset
        if progress:
            progress(int(100 * end / max(n, 1)))

    out_points.flush()
    metadata = dict(data.metadata)
    metadata["shift"] = asdict(config)
    if config.target_crs:
        metadata["crs"] = config.target_crs
    shifted = Dataset(out_points, data.colors, dict(data.extras), metadata).validate()
    return ShiftResult(dataset=shifted, config=config, point_count=n)


def export_shifted(result: ShiftResult, destination: Path, cancel=None) -> Path:
    """Atomically export a shifted Dataset to binary PLY with read-back verification."""
    cancel = cancel or (lambda: False)
    path = Path(destination)
    protect_source(result.dataset, path)
    fields = cloud_fields(result.dataset)
    write_ply(path, fields, cancel=cancel)
    return path
