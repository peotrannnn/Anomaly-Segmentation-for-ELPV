"""Standard RBF One-Class SVM patch anomaly detector with StandardScaler."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from elpv_seg.models.backbone import get_shared_extractor
from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


@register_model("ocsvm_patch")
class OCSVMDetector(BaseAnomalyModel):
    """Standard RBF One-Class SVM boundary detector over standardized normal patches.

    Uses exact libsvm OneClassSVM (with StandardScaler) on a representative pool
    of normal CNN patches, avoiding SGD convergence failures on homogeneous mono cells.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._svms: dict[str, Any] = {}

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
        max_fit = int(self.params.get("max_patches_fit", 2500))
        flat, fh, fw = self._extract_sampled_patches(train_images, max_patches=max_fit)

        nu = float(self.params.get("nu", 0.05))
        gamma = self.params.get("gamma", "scale")
        pipe = make_pipeline(
            StandardScaler(),
            OneClassSVM(kernel="rbf", nu=nu, gamma=gamma),
        )
        pipe.fit(flat)
        self._svms[domain] = pipe
        n_sv = int(len(pipe.named_steps["oneclasssvm"].support_))
        logger.info(
            "[ocsvm_patch:%s] Fitted OneClassSVM(n=%d, nu=%.2f, SVs=%d, grid=%dx%d)",
            domain,
            len(flat),
            nu,
            n_sv,
            fh,
            fw,
        )
        return {"n_samples": int(len(flat)), "nu": nu, "n_support_vectors": n_sv}

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        patches, fh, fw = self._extract_all_patches(images)
        flat = patches.reshape(-1, patches.shape[-1])
        pipe = self._svms[domain]

        chunk_size = int(self.params.get("chunk_size", 4096))
        scores: list[np.ndarray] = []
        for start in range(0, len(flat), chunk_size):
            dec = pipe.decision_function(flat[start : start + chunk_size])
            scores.append((-dec).astype(np.float32))
        maps_low = np.concatenate(scores, axis=0).reshape(len(images), fh, fw)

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
        with (domain_dir / "ocsvm.pkl").open("wb") as f:
            pickle.dump(self._svms[domain], f)

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        with (domain_dir / "ocsvm.pkl").open("rb") as f:
            self._svms[domain] = pickle.load(f)
