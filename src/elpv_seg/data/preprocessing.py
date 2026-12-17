"""Gentle, transparent preprocessing and dead-cell detection for ELPV."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class ELPVPreprocessor:
    """Edge-preserving denoising, vignetting correction, CLAHE, and mild crack sharpening.

    Balances uneven exposure/vignetting across ELPV cells and sharpens blurry hairline
    cracks while keeping global darkness differences intact for anomaly detection.
    """

    def __init__(
        self,
        denoise_method: str = "bilateral",
        denoise_kernel: int = 5,
        bilateral_sigma_color: float = 22.0,
        bilateral_sigma_space: float = 22.0,
        use_illumination_norm: bool = False,
        illumination_sigma: float = 45.0,
        illumination_strength: float = 0.40,
        use_clahe: bool = True,
        clahe_clip_limit: float = 1.6,
        clahe_tile_grid: tuple[int, int] = (8, 8),
        use_sharpen: bool = False,
        sharpen_amount: float = 0.35,
        sharpen_sigma: float = 1.2,
    ) -> None:
        self.denoise_method = denoise_method
        self.denoise_kernel = int(denoise_kernel)
        self.bilateral_sigma_color = float(bilateral_sigma_color)
        self.bilateral_sigma_space = float(bilateral_sigma_space)
        self.use_illumination_norm = bool(use_illumination_norm)
        self.illumination_sigma = float(illumination_sigma)
        self.illumination_strength = float(illumination_strength)
        self.use_clahe = bool(use_clahe)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid = tuple(int(v) for v in clahe_tile_grid)
        self.use_sharpen = bool(use_sharpen)
        self.sharpen_amount = float(sharpen_amount)
        self.sharpen_sigma = float(sharpen_sigma)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ELPVPreprocessor:
        tile = cfg.get("clahe_tile_grid", [8, 8])
        return cls(
            denoise_method=str(cfg.get("denoise_method", "bilateral")),
            denoise_kernel=int(cfg.get("denoise_kernel", 5)),
            bilateral_sigma_color=float(cfg.get("bilateral_sigma_color", 22.0)),
            bilateral_sigma_space=float(cfg.get("bilateral_sigma_space", 22.0)),
            use_illumination_norm=bool(cfg.get("use_illumination_norm", False)),
            illumination_sigma=float(cfg.get("illumination_sigma", 45.0)),
            illumination_strength=float(cfg.get("illumination_strength", 0.40)),
            use_clahe=bool(cfg.get("use_clahe", True)),
            clahe_clip_limit=float(cfg.get("clahe_clip_limit", 1.6)),
            clahe_tile_grid=(int(tile[0]), int(tile[1])),
            use_sharpen=bool(cfg.get("use_sharpen", False)),
            sharpen_amount=float(cfg.get("sharpen_amount", 0.35)),
            sharpen_sigma=float(cfg.get("sharpen_sigma", 1.2)),
        )

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Transform a uint8 grayscale image and return uint8."""
        out = image.astype(np.uint8, copy=True)

        if self.denoise_method == "bilateral" and self.denoise_kernel >= 3:
            out = cv2.bilateralFilter(
                out,
                d=self.denoise_kernel,
                sigmaColor=self.bilateral_sigma_color,
                sigmaSpace=self.bilateral_sigma_space,
            )
        elif self.denoise_method == "median" and self.denoise_kernel >= 3:
            out = cv2.medianBlur(out, self.denoise_kernel)
        elif self.denoise_method == "gaussian" and self.denoise_kernel >= 3:
            k = self.denoise_kernel
            out = cv2.GaussianBlur(out, (k, k), 0)

        if self.use_illumination_norm and self.illumination_strength > 0:
            f = out.astype(np.float32)
            bg = cv2.GaussianBlur(f, (0, 0), sigmaX=self.illumination_sigma)
            # Gentle vignetting flattening + bounded brightness normalization
            p90 = float(np.percentile(f, 90))
            gain = float(np.clip(205.0 / max(p90, 40.0), 0.85, 1.30))
            flat = f * (float(np.median(bg)) / np.maximum(bg, 25.0)) * gain
            s = float(np.clip(self.illumination_strength, 0.0, 1.0))
            out = np.clip((1.0 - s) * f + s * flat, 0.0, 255.0).astype(np.uint8)

        if self.use_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_tile_grid,
            )
            out = clahe.apply(out)

        if self.use_sharpen and self.sharpen_amount > 0:
            f = out.astype(np.float32)
            blur = cv2.GaussianBlur(f, (0, 0), sigmaX=self.sharpen_sigma)
            sharp = f + self.sharpen_amount * (f - blur)
            out = np.clip(sharp, 0.0, 255.0).astype(np.uint8)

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
