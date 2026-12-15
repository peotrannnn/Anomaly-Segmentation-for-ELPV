"""K-Means Normal Patch Dictionary anomaly detector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

from elpv_seg.models.backbone import get_shared_extractor
from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


@register_model("kmeans_patch")
class KMeansPatchDetector(BaseAnomalyModel):
    """Learns a compact dictionary of K normal patch centroids via MiniBatchKMeans.

    At inference, each spatial patch is scored by its Euclidean distance to the
    nearest normal cluster center — fast on CPU and easy to interpret.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._centroids: dict[str, np.ndarray] = {}

    def _extract_patches(self, images: np.ndarray) -> tuple[np.ndarray, int, int]:
        backbone = str(self.params.get("backbone", "resnet18"))
        layers = tuple(self.params.get("layers", ["layer1", "layer2"]))
        batch_size = int(self.params.get("batch_size", 16))
        ext = get_shared_extractor(backbone, layers, self.device)

        chunks: list[np.ndarray] = []
        fh, fw = 0, 0
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = torch.from_numpy(images[start : start + batch_size]).to(self.device)
                feats = ext(batch)
                feats = F.normalize(feats, p=2, dim=1)
                fh, fw = feats.shape[-2:]
                chunks.append(feats.permute(0, 2, 3, 1).cpu().numpy())
        arr = np.concatenate(chunks, axis=0).astype(np.float32)  # (N, fh, fw, C)
        return arr, fh, fw

    def _extract_sampled_patches(
        self, images: np.ndarray, max_patches: int
    ) -> tuple[np.ndarray, int, int]:
        """Extract and subsample patches per batch to keep peak RAM tiny (~35 MB)."""
        backbone = str(self.params.get("backbone", "resnet18"))
        layers = tuple(self.params.get("layers", ["layer1", "layer2"]))
        batch_size = int(self.params.get("batch_size", 16))
        ext = get_shared_extractor(backbone, layers, self.device)
        rng = np.random.default_rng(self.seed)

        n_total = len(images)
        chunks: list[np.ndarray] = []
        fh, fw = 0, 0
        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                batch = torch.from_numpy(images[start : start + batch_size]).to(self.device)
                feats = F.normalize(ext(batch), p=2, dim=1)
                fh, fw = feats.shape[-2:]
                flat = feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1]).cpu().numpy()
                quota = max(1, int(np.ceil(max_patches * (len(batch) / n_total))))
                if len(flat) > quota:
                    idx = rng.choice(len(flat), size=quota, replace=False)
                    flat = flat[idx]
                chunks.append(flat.astype(np.float32))
        return np.concatenate(chunks, axis=0), fh, fw

    def _fit_domain(
        self,
        domain: str,
        train_images: np.ndarray,
        val_images: np.ndarray | None = None,
    ) -> dict[str, Any]:
        max_fit = int(self.params.get("max_patches_fit", 50000))
        flat, fh, fw = self._extract_sampled_patches(train_images, max_patches=max_fit)

        key = f"n_clusters_{domain}"
        n_clusters = int(self.params.get(key, self.params.get("n_clusters", 128)))
        n_clusters = min(n_clusters, len(flat))

        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=2048,
            n_init=3,
            random_state=self.seed,
        )
        km.fit(flat)
        centers = km.cluster_centers_.astype(np.float32)
        norms = np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8
        self._centroids[domain] = (centers / norms).astype(np.float32)

        logger.info(
            "[kmeans_patch:%s] Fitted %d centroids (dim=%d, grid=%dx%d)",
            domain,
            n_clusters,
            centers.shape[1],
            fh,
            fw,
        )
        return {"n_clusters": n_clusters, "feature_dim": int(centers.shape[1])}

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        patches, fh, fw = self._extract_patches(images)
        c_dim = patches.shape[-1]
        flat = torch.from_numpy(patches.reshape(-1, c_dim)).to(self.device)
        centers = torch.from_numpy(self._centroids[domain]).to(self.device)

        with torch.no_grad():
            f_sq = (flat**2).sum(dim=1, keepdim=True)
            c_sq = (centers**2).sum(dim=1).unsqueeze(0)
            dist_sq = (f_sq + c_sq - 2.0 * (flat @ centers.T)).clamp(min=0.0)
            min_dist = torch.sqrt(dist_sq.min(dim=1).values + 1e-12)

        maps_low = min_dist.cpu().numpy().reshape(len(images), fh, fw)
        smooth_sigma = float(self.params.get("smooth_sigma", 1.5))
        _, h, w = images.shape
        out = np.empty((len(images), h, w), dtype=np.float32)
        for idx, low_map in enumerate(maps_low):
            up = cv2.resize(low_map, (w, h), interpolation=cv2.INTER_LINEAR)
            if smooth_sigma > 0:
                up = cv2.GaussianBlur(up, (0, 0), smooth_sigma)
            out[idx] = up
        return out

    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        np.savez_compressed(domain_dir / "centroids.npz", centroids=self._centroids[domain])

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        with np.load(domain_dir / "centroids.npz") as z:
            self._centroids[domain] = z["centroids"].astype(np.float32)
