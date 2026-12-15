"""Gentle, transparent preprocessing and dead-cell detection for ELPV."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class ELPVPreprocessor:
    """Apply gentle denoising and local contrast enhancement without global stretching.

    Unlike aggressive per-image min-max/homomorphic rescaling, this keeps global
    darkness intact and avoids amplifying background noise on dead/dark cells.
    """

    def __init__(
        self,
        denoise_method: str = "median",
        denoise_kernel: int = 3,
        use_clahe: bool = True,
        clahe_clip_limit: float = 1.0,
        clahe_tile_grid: tuple[int, int] = (8, 8),
    ) -> None:
        self.denoise_method = denoise_method
        self.denoise_kernel = int(denoise_kernel)
        self.use_clahe = bool(use_clahe)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid = tuple(int(v) for v in clahe_tile_grid)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ELPVPreprocessor:
        tile = cfg.get("clahe_tile_grid", [8, 8])
        return cls(
            denoise_method=str(cfg.get("denoise_method", "median")),
            denoise_kernel=int(cfg.get("denoise_kernel", 3)),
            use_clahe=bool(cfg.get("use_clahe", True)),
            clahe_clip_limit=float(cfg.get("clahe_clip_limit", 1.0)),
            clahe_tile_grid=(int(tile[0]), int(tile[1])),
        )

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Transform a uint8 grayscale image and return uint8."""
        out = image.astype(np.uint8, copy=True)

        if self.denoise_method == "median" and self.denoise_kernel >= 3:
            out = cv2.medianBlur(out, self.denoise_kernel)
        elif self.denoise_method == "gaussian" and self.denoise_kernel >= 3:
            k = self.denoise_kernel
            out = cv2.GaussianBlur(out, (k, k), 0)

        if self.use_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_tile_grid,
            )
            out = clahe.apply(out)

        return out


def compute_dead_cell_flag(
    raw_image: np.ndarray,
    max_p95_intensity: float = 40.0,
    max_mean_intensity: float = 25.0,
) -> bool:
    """Identify totally non-emitting (dead) cells from raw grayscale intensities."""
    p95 = float(np.percentile(raw_image, 95))
    mean_val = float(raw_image.mean())
    return p95 <= max_p95_intensity and mean_val <= max_mean_intensity
