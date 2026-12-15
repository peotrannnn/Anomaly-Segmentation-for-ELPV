"""Position-wise Gaussian Naive Bayes anomaly detector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from elpv_seg.models.backbone import get_shared_extractor
from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


@register_model("spatial_nb")
class SpatialGaussianNB(BaseAnomalyModel):
    """Gaussian Naive Bayes modeled independently at every spatial patch location.

    Assumes feature channels at location (h, w) follow independent Gaussian
    distributions N(mu_{h,w,c}, var_{h,w,c}) across normal cells. Because solar
    cells are aligned (300x300) with fixed busbar positions, this cleanly captures
    both structural layout and localized deviations with fast CPU execution.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._stats: dict[str, dict[str, np.ndarray]] = {}

    def _extract_grid(self, images: np.ndarray) -> np.ndarray:
        backbone = str(self.params.get("backbone", "resnet18"))
        layers = tuple(self.params.get("layers", ["layer1", "layer2"]))
        grid_size = int(self.params.get("grid_size", 28))
        batch_size = int(self.params.get("batch_size", 16))
        ext = get_shared_extractor(backbone, layers, self.device)

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = torch.from_numpy(images[start : start + batch_size]).to(self.device)
                feats = ext(batch)
                if feats.shape[-1] != grid_size:
                    feats = F.adaptive_avg_pool2d(feats, (grid_size, grid_size))
                chunks.append(feats.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def _fit_domain(
        self,
        domain: str,
        train_images: np.ndarray,
        val_images: np.ndarray | None = None,
    ) -> dict[str, Any]:
        feats = self._extract_grid(train_images)  # (N, C, G, G)
        mu = feats.mean(axis=0).astype(np.float32)
        var = feats.var(axis=0).astype(np.float32)

        # Variance smoothing analogous to sklearn.naive_bayes.GaussianNB
        var_smoothing = float(self.params.get("var_smoothing", 0.02))
        global_var = float(np.maximum(var.mean(), 1e-6))
        var_safe = np.maximum(var, var_smoothing * global_var).astype(np.float32)

        self._stats[domain] = {"mu": mu, "var": var_safe}
        logger.info(
            "[spatial_nb:%s] Fitted Gaussian stats %s from %d normal images",
            domain,
            mu.shape,
            len(train_images),
        )
        return {"n_images": int(len(train_images)), "feature_shape": list(mu.shape)}

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        stats = self._stats[domain]
        mu = stats["mu"][None, ...]
        inv_var = (1.0 / stats["var"])[None, ...]
        smooth_sigma = float(self.params.get("smooth_sigma", 1.5))

        feats = self._extract_grid(images)  # (N, C, G, G)
        # Mean squared z-score across channels (proportional to Gaussian NLL)
        nll = np.mean(((feats - mu) ** 2) * inv_var, axis=1).astype(np.float32)

        _, h, w = images.shape
        out = np.empty((len(images), h, w), dtype=np.float32)
        for idx, low_map in enumerate(nll):
            up = cv2.resize(low_map, (w, h), interpolation=cv2.INTER_LINEAR)
            if smooth_sigma > 0:
                up = cv2.GaussianBlur(up, (0, 0), smooth_sigma)
            out[idx] = up
        return out

    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        np.savez_compressed(domain_dir / "gaussian_nb.npz", **self._stats[domain])

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        with np.load(domain_dir / "gaussian_nb.npz") as z:
            self._stats[domain] = {
                "mu": z["mu"].astype(np.float32),
                "var": z["var"].astype(np.float32),
            }
