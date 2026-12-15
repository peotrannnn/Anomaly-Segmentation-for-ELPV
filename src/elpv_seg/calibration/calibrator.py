"""Per-(model, cell_type) quantile calibration of raw anomaly maps."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CalibrationStats:
    """Calibration statistics mapping raw anomaly scores to [0, 1]."""

    model: str
    cell_type: str
    n_val: int
    lo: float
    hi: float
    seed_threshold: float
    grow_threshold: float
    raw_max_mean: float
    raw_max_p50: float
    raw_max_p95: float

    def normalize(self, raw_map: np.ndarray) -> np.ndarray:
        """Normalize raw score map to [0, 1] using calibrated [lo, hi] anchors."""
        span = max(self.hi - self.lo, 1e-8)
        return np.clip((raw_map - self.lo) / span, 0.0, 1.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationStats:
        return cls(**data)


def fit_calibration(
    model_name: str,
    cell_type: str,
    val_raw_maps: np.ndarray,
    lo_percentile: float = 80.0,
    hi_percentile: float = 99.9,
    seed_percentile: float = 99.2,
    grow_percentile: float = 96.5,
) -> CalibrationStats:
    """Fit calibration statistics from normal validation heatmaps for one cell_type."""
    if val_raw_maps.ndim != 3 or len(val_raw_maps) == 0:
        raise ValueError(f"Expected (N, H, W) array, got {val_raw_maps.shape}")

    flat = val_raw_maps.reshape(-1)
    lo = float(np.percentile(flat, lo_percentile))
    hi = float(np.percentile(flat, hi_percentile))
    if hi <= lo + 1e-8:
        hi = lo + max(float(flat.std()), 1e-4)

    norm_flat = np.clip((flat - lo) / (hi - lo), 0.0, 1.0)
    seed_t = float(np.percentile(norm_flat, seed_percentile))
    grow_t = float(np.percentile(norm_flat, grow_percentile))
    grow_t = min(grow_t, seed_t)

    per_img_max = val_raw_maps.reshape(len(val_raw_maps), -1).max(axis=1)
    return CalibrationStats(
        model=model_name,
        cell_type=cell_type,
        n_val=int(len(val_raw_maps)),
        lo=lo,
        hi=hi,
        seed_threshold=max(seed_t, 1e-4),
        grow_threshold=max(grow_t, 1e-4),
        raw_max_mean=float(per_img_max.mean()),
        raw_max_p50=float(np.percentile(per_img_max, 50)),
        raw_max_p95=float(np.percentile(per_img_max, 95)),
    )


def save_calibrations(calibs: dict[tuple[str, str], CalibrationStats], path: Path) -> None:
    """Persist dictionary of (model, cell_type) -> CalibrationStats to JSON."""
    payload = [stats.to_dict() for stats in calibs.values()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_calibrations(path: Path) -> dict[tuple[str, str], CalibrationStats]:
    """Load calibration stats dictionary keyed by (model, cell_type)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], CalibrationStats] = {}
    for item in payload:
        stats = CalibrationStats.from_dict(item)
        out[(stats.model, stats.cell_type)] = stats
    return out
