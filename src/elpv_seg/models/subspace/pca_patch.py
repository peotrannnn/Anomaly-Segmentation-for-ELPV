"""PCA Subspace Reconstruction anomaly detector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from elpv_seg.models.backbone import get_shared_extractor
from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


@register_model("pca_patch")
class PCAPatchDetector(BaseAnomalyModel):
    """Linear subspace reconstruction detector via Principal Component Analysis.

    Learns the top-K principal directions of normal CNN patch features (separately
    for mono and poly). Test patches are projected onto the normal subspace and
    reconstructed; the orthogonal residual norm ||f - f_hat||_2 scores anomalies.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._subspaces: dict[str, dict[str, np.ndarray]] = {}

    def _extract_sampled_patches(
        self, images: np.ndarray, max_patches: int
    ) -> tuple[np.ndarray, int, int]:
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

    def _extract_all_patches(self, images: np.ndarray) -> tuple[np.ndarray, int, int]:
        backbone = str(self.params.get("backbone", "resnet18"))
        layers = tuple(self.params.get("layers", ["layer1", "layer2"]))
        batch_size = int(self.params.get("batch_size", 16))
        ext = get_shared_extractor(backbone, layers, self.device)

        chunks: list[np.ndarray] = []
        fh, fw = 0, 0
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = torch.from_numpy(images[start : start + batch_size]).to(self.device)
                feats = F.normalize(ext(batch), p=2, dim=1)
                fh, fw = feats.shape[-2:]
                chunks.append(feats.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32), fh, fw

    def _fit_domain(
        self,
        domain: str,
        train_images: np.ndarray,
        val_images: np.ndarray | None = None,
    ) -> dict[str, Any]:
        max_fit = int(self.params.get("max_patches_fit", 40000))
        flat, fh, fw = self._extract_sampled_patches(train_images, max_patches=max_fit)

        n_comp_req = int(
            self.params.get(f"n_components_{domain}", self.params.get("n_components", 32))
        )
        n_comp = min(n_comp_req, flat.shape[0] - 1, flat.shape[1])
        n_comp = max(1, n_comp)

        pca = PCA(n_components=n_comp, random_state=self.seed)
        pca.fit(flat)
        self._subspaces[domain] = {
            "mean": pca.mean_.astype(np.float32),
            "components": pca.components_.astype(np.float32),
        }
        explained = float(pca.explained_variance_ratio_.sum())
        logger.info(
            "[pca_patch:%s] Fitted PCA (k=%d, explained=%.3f, grid=%dx%d)",
            domain,
            n_comp,
            explained,
            fh,
            fw,
        )
        return {"n_components": n_comp, "explained_variance": round(explained, 4)}

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        patches, fh, fw = self._extract_all_patches(images)
        sub = self._subspaces[domain]
        mean_t = torch.from_numpy(sub["mean"]).to(self.device)
        comp_t = torch.from_numpy(sub["components"]).to(self.device)  # (K, C)

        flat = torch.from_numpy(patches.reshape(-1, patches.shape[-1])).to(self.device)
        with torch.no_grad():
            centered = flat - mean_t
            proj = (centered @ comp_t.T) @ comp_t
            residual = torch.linalg.norm(centered - proj, dim=1)

        maps_low = residual.cpu().numpy().reshape(len(images), fh, fw)
        smooth_sigma = float(self.params.get("smooth_sigma", 0.8))
        _, h, w = images.shape
        out = np.empty((len(images), h, w), dtype=np.float32)
        for idx, low_map in enumerate(maps_low):
            up = cv2.resize(low_map, (w, h), interpolation=cv2.INTER_LINEAR)
            if smooth_sigma > 0:
                up = cv2.GaussianBlur(up, (0, 0), smooth_sigma)
            out[idx] = up
        return out

    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        np.savez_compressed(domain_dir / "pca.npz", **self._subspaces[domain])

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        with np.load(domain_dir / "pca.npz") as z:
            self._subspaces[domain] = {
                "mean": z["mean"].astype(np.float32),
                "components": z["components"].astype(np.float32),
            }
