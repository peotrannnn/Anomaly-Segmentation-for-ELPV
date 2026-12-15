"""PatchCore v2 with greedy k-center coreset selection and border-safe features."""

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


def _greedy_kcenter_coreset(
    features: np.ndarray,
    target_size: int,
    seed: int = 42,
    proj_dim: int = 64,
) -> np.ndarray:
    """Select diverse representative prototypes via fast greedy k-center coreset."""
    n, dim = features.shape
    if n <= target_size:
        return features.copy()

    rng = np.random.default_rng(seed)
    # Random Johnson-Lindenstrauss projection speeds up greedy selection on CPU
    if dim > proj_dim:
        proj = rng.normal(0.0, 1.0 / np.sqrt(proj_dim), size=(dim, proj_dim)).astype(np.float32)
        work = features @ proj
    else:
        work = features

    work_t = torch.from_numpy(work)
    selected: list[int] = [int(rng.integers(0, n))]
    min_dist = torch.full((n,), float("inf"), dtype=torch.float32)

    for _ in range(1, target_size):
        last = work_t[selected[-1]].unsqueeze(0)
        d = torch.sum((work_t - last) ** 2, dim=1)
        min_dist = torch.minimum(min_dist, d)
        selected.append(int(torch.argmax(min_dist).item()))

    return features[selected].astype(np.float32)


@register_model("patchcore")
class PatchCoreDetector(BaseAnomalyModel):
    """PatchCore anomaly detector using L2-normalized multi-scale patch memory bank.

    Improvements over legacy pipeline:
      - Separate memory banks for mono vs poly cells.
      - Reflect-padded CNN features eliminate artificial border halos.
      - True greedy k-center coreset replaces random per-batch subsampling.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._banks: dict[str, np.ndarray] = {}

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
        return np.concatenate(chunks, axis=0).astype(np.float32), fh, fw

    def _extract_sampled_patches(
        self, images: np.ndarray, max_patches: int
    ) -> tuple[np.ndarray, int, int]:
        """Extract and subsample candidate patches per batch to keep peak RAM tiny."""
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
        max_pool = int(self.params.get("max_candidate_pool", 40000))
        flat, fh, fw = self._extract_sampled_patches(train_images, max_patches=max_pool)

        key = f"coreset_size_{domain}"
        target_size = int(self.params.get(key, self.params.get("coreset_size", 2000)))
        bank = _greedy_kcenter_coreset(flat, target_size=target_size, seed=self.seed)
        self._banks[domain] = bank

        logger.info(
            "[patchcore:%s] Built greedy coreset bank %s (grid=%dx%d)",
            domain,
            bank.shape,
            fh,
            fw,
        )
        return {"memory_bank_size": int(bank.shape[0]), "feature_dim": int(bank.shape[1])}

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        patches, fh, fw = self._extract_patches(images)
        flat_np = patches.reshape(-1, patches.shape[-1])
        bank_t = torch.from_numpy(self._banks[domain]).to(self.device)
        m_sq = (bank_t**2).sum(dim=1).unsqueeze(0)

        knn_k = int(self.params.get("knn_k", 3))
        chunk_size = int(self.params.get("chunk_size", 1500))
        all_scores: list[torch.Tensor] = []

        with torch.no_grad():
            for start in range(0, len(flat_np), chunk_size):
                chunk = torch.from_numpy(flat_np[start : start + chunk_size]).to(self.device)
                c_sq = (chunk**2).sum(dim=1, keepdim=True)
                d_sq = (c_sq + m_sq - 2.0 * (chunk @ bank_t.T)).clamp(min=0.0)
                k = min(knn_k, d_sq.shape[1])
                top_d = torch.sqrt(d_sq.topk(k, dim=1, largest=False).values + 1e-12)
                all_scores.append(top_d.mean(dim=1).cpu())

        maps_low = torch.cat(all_scores).numpy().reshape(len(images), fh, fw)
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
        np.savez_compressed(domain_dir / "memory_bank.npz", features=self._banks[domain])

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        with np.load(domain_dir / "memory_bank.npz") as z:
            self._banks[domain] = z["features"].astype(np.float32)
