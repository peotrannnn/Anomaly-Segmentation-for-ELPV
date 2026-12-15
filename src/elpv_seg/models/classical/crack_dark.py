"""Classical Multi-scale Crack (Black-Hat) & Local Dark-Region Anomaly Detector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


@register_model("crack_dark")
class CrackDarkDetector(BaseAnomalyModel):
    """Explainable classical detector for thin cracks and abnormal dark regions.

    Computes two complementary morphological maps per image:
      1. Multi-scale Black-Hat response (highlights thin dark cracks).
      2. Multi-scale local illumination residual max(0, blur - img) (highlights
         dark dead spots / broken-finger regions).
    During fitting on normal images, it learns the per-pixel baseline (mean, std)
    of both responses so fixed horizontal busbars and mono chamfered corners are
    automatically suppressed without hard-coded spatial masking.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._baselines: dict[str, dict[str, np.ndarray]] = {}

    def _compute_raw_branches(self, image_0_1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        img_u8 = np.clip(image_0_1 * 255.0, 0, 255).astype(np.uint8)

        # 1. Multi-scale Black-Hat for cracks, suppressing full-width horizontal busbars
        scales = [int(s) for s in self.params.get("crack_scales", [3, 5, 9, 15])]
        horiz_len = int(self.params.get("busbar_horiz_kernel", 39))
        horiz_kernel = np.ones((1, horiz_len), dtype=np.uint8)
        bh_maps = []
        for k in scales:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            bh = cv2.morphologyEx(img_u8, cv2.MORPH_BLACKHAT, kernel)
            busbar_band = cv2.morphologyEx(bh, cv2.MORPH_OPEN, horiz_kernel)
            bh_clean = cv2.subtract(bh, busbar_band).astype(np.float32) / 255.0
            bh_maps.append(bh_clean)
        crack_resp = np.max(np.stack(bh_maps, axis=0), axis=0)

        # 2. Multi-scale local background subtraction for dark regions
        sigmas = [float(s) for s in self.params.get("dark_blur_sigmas", [15.0, 35.0])]
        dark_maps = []
        for sigma in sigmas:
            bg = cv2.GaussianBlur(image_0_1, (0, 0), sigma)
            dark_maps.append(np.maximum(0.0, bg - image_0_1))
        dark_resp = np.mean(np.stack(dark_maps, axis=0), axis=0)

        return crack_resp.astype(np.float32), dark_resp.astype(np.float32)

    def _fit_domain(
        self,
        domain: str,
        train_images: np.ndarray,
        val_images: np.ndarray | None = None,
    ) -> dict[str, Any]:
        h, w = train_images.shape[1:]
        c_sum = np.zeros((h, w), dtype=np.float64)
        c_sq = np.zeros((h, w), dtype=np.float64)
        d_sum = np.zeros((h, w), dtype=np.float64)
        d_sq = np.zeros((h, w), dtype=np.float64)

        for img in train_images:
            cr, dk = self._compute_raw_branches(img)
            c_sum += cr
            c_sq += cr * cr
            d_sum += dk
            d_sq += dk * dk

        n = float(len(train_images))
        c_mean = (c_sum / n).astype(np.float32)
        c_std = np.sqrt(np.maximum(c_sq / n - c_mean * c_mean, 1e-6)).astype(np.float32)
        d_mean = (d_sum / n).astype(np.float32)
        d_std = np.sqrt(np.maximum(d_sq / n - d_mean * d_mean, 1e-6)).astype(np.float32)

        self._baselines[domain] = {
            "c_mean": c_mean,
            "c_std": c_std,
            "d_mean": d_mean,
            "d_std": d_std,
        }
        logger.info("[crack_dark:%s] Fitted spatial baseline from %d normal images", domain, int(n))
        return {"n_images": int(n)}

    def explain_domain(self, domain: str, image_0_1: np.ndarray) -> dict[str, np.ndarray]:
        """Return intermediate branches and baseline-subtracted z-maps for one image."""
        b = self._baselines[domain]
        cw = float(self.params.get("crack_weight", 0.6))
        dw = float(self.params.get("dark_weight", 0.4))
        smooth_sigma = float(self.params.get("smooth_sigma", 1.0))

        cr, dk = self._compute_raw_branches(image_0_1)
        cr_z = np.maximum(0.0, (cr - b["c_mean"]) / (b["c_std"] + 0.02)).astype(np.float32)
        dk_z = np.maximum(0.0, (dk - b["d_mean"]) / (b["d_std"] + 0.02)).astype(np.float32)
        # Preserve both thin cracks and smooth dark regions without cross-dilution
        w_cr = cw * cr_z
        w_dk = dw * dk_z
        combined = (np.maximum(w_cr, w_dk) + 0.25 * (w_cr + w_dk)).astype(np.float32)
        if smooth_sigma > 0:
            combined = cv2.GaussianBlur(combined, (0, 0), smooth_sigma)
        return {
            "crack_raw": cr,
            "dark_raw": dk,
            "crack_z": cr_z,
            "dark_z": dk_z,
            "combined": combined,
        }

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        out = np.empty_like(images, dtype=np.float32)
        for idx, img in enumerate(images):
            out[idx] = self.explain_domain(domain, img)["combined"]
        return out

    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        np.savez_compressed(domain_dir / "baseline.npz", **self._baselines[domain])

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        with np.load(domain_dir / "baseline.npz") as z:
            self._baselines[domain] = {k: z[k].astype(np.float32) for k in z.files}
