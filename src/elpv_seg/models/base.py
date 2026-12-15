"""Base class for modular, cell-type-partitioned anomaly detection plugins."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch


class BaseAnomalyModel(ABC):
    """Abstract base for all unsupervised anomaly segmentation models.

    When ``split_by_cell_type=True`` (default), the base class automatically fits,
    routes inference, and persists separate domain sub-states for ``mono`` and
    ``poly`` solar cells so individual plugins stay concise and single-domain.
    """

    def __init__(
        self,
        name: str,
        tier: str = "cheap",
        family: str = "general",
        input_mode: str = "enhanced",
        split_by_cell_type: bool = True,
        device: torch.device | None = None,
        seed: int = 42,
        **params: Any,
    ) -> None:
        self.name = name
        self.tier = tier
        self.family = family
        self.input_mode = input_mode
        self.split_by_cell_type = split_by_cell_type
        self.device = device or torch.device("cpu")
        self.seed = seed
        self.params = params
        self.domains: list[str] = []

    def fit(
        self,
        images: np.ndarray,
        cell_types: list[str] | None = None,
        val_images: np.ndarray | None = None,
        val_cell_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fit model on normal training images, partitioned by cell_type if enabled."""
        if not self.split_by_cell_type or cell_types is None:
            self.domains = ["all"]
            info = self._fit_domain("all", images, val_images)
            return {"all": info}

        ct_arr = np.asarray(cell_types)
        val_ct_arr = np.asarray(val_cell_types) if val_cell_types is not None else None
        unique_domains = sorted(set(ct_arr.tolist()))
        self.domains = unique_domains

        report: dict[str, Any] = {}
        for domain in unique_domains:
            mask = ct_arr == domain
            sub_train = images[mask]
            sub_val = None
            if val_images is not None and val_ct_arr is not None:
                v_mask = val_ct_arr == domain
                if v_mask.any():
                    sub_val = val_images[v_mask]
            report[domain] = self._fit_domain(domain, sub_train, sub_val)
        return report

    def predict_map(
        self,
        images: np.ndarray,
        cell_types: list[str] | None = None,
    ) -> np.ndarray:
        """Predict raw (uncalibrated) anomaly maps of shape (N, H, W) float32."""
        n, h, w = images.shape
        if not self.split_by_cell_type or cell_types is None or self.domains == ["all"]:
            return self._predict_domain("all", images).astype(np.float32)

        ct_arr = np.asarray(cell_types)
        out = np.empty((n, h, w), dtype=np.float32)
        for domain in np.unique(ct_arr):
            idx = np.where(ct_arr == domain)[0]
            target_domain = domain if domain in self.domains else self.domains[0]
            out[idx] = self._predict_domain(target_domain, images[idx])
        return out

    def save(self, model_dir: Path) -> None:
        """Save metadata and per-domain artifacts to ``model_dir``."""
        model_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": self.name,
            "tier": self.tier,
            "family": self.family,
            "input_mode": self.input_mode,
            "split_by_cell_type": self.split_by_cell_type,
            "domains": self.domains,
            "params": self.params,
        }
        (model_dir / "meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        for domain in self.domains:
            dom_dir = model_dir / domain
            dom_dir.mkdir(parents=True, exist_ok=True)
            self._save_domain(domain, dom_dir)

    def load(self, model_dir: Path) -> BaseAnomalyModel:
        """Load metadata and per-domain artifacts from ``model_dir``."""
        meta_path = model_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.domains = list(meta["domains"])
        for domain in self.domains:
            self._load_domain(domain, model_dir / domain)
        return self

    @abstractmethod
    def _fit_domain(
        self,
        domain: str,
        train_images: np.ndarray,
        val_images: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fit model state for a single domain ('mono', 'poly', or 'all')."""

    @abstractmethod
    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        """Compute raw anomaly maps (N, H, W) float32 for a single domain."""

    @abstractmethod
    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        """Persist state for ``domain`` inside ``domain_dir``."""

    @abstractmethod
    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        """Restore state for ``domain`` from ``domain_dir``."""
