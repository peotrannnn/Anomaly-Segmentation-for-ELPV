"""Plugin registry for dynamically discovering and instantiating anomaly models."""

from __future__ import annotations

from typing import Type

import torch

from elpv_seg.config import ModelSpec
from elpv_seg.models.base import BaseAnomalyModel

MODEL_REGISTRY: dict[str, Type[BaseAnomalyModel]] = {}


def register_model(name: str):
    """Class decorator registering a BaseAnomalyModel subclass under ``name``."""

    def decorator(cls: Type[BaseAnomalyModel]) -> Type[BaseAnomalyModel]:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Duplicate model registration for '{name}'")
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def list_registered_models() -> list[str]:
    """Return sorted list of registered model plugin names."""
    return sorted(MODEL_REGISTRY)


def build_model(
    spec: ModelSpec,
    device: torch.device | None = None,
    seed: int = 42,
) -> BaseAnomalyModel:
    """Instantiate a registered model plugin from its ModelSpec."""
    if spec.name not in MODEL_REGISTRY:
        raise KeyError(
            f"Model '{spec.name}' is not registered. Registered: {list_registered_models()}"
        )
    cls = MODEL_REGISTRY[spec.name]
    return cls(
        name=spec.name,
        tier=spec.tier,
        family=spec.family,
        input_mode=spec.input_mode,
        split_by_cell_type=spec.split_by_cell_type,
        device=device,
        seed=seed,
        **spec.params,
    )
