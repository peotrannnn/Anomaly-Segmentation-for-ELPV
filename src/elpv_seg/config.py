"""Configuration loading and resolution for ELPV Anomaly Segmentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing pyproject.toml."""
    cur = (start or Path(__file__).resolve()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def resolve_device(device_cfg: str = "auto") -> torch.device:
    """Resolve torch.device from 'auto', 'cpu', 'cuda', or 'mps'."""
    name = device_cfg.lower().strip()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file safely as a dictionary."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


@dataclass
class ModelSpec:
    """Parsed configuration for a registered anomaly detection model."""

    name: str
    enabled: bool = True
    tier: str = "cheap"
    family: str = "classical"
    weight: float = 1.0
    split_by_cell_type: bool = True
    input_mode: str = "enhanced"  # "raw" | "enhanced"
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSpec:
        return cls(
            name=str(data["name"]),
            enabled=bool(data.get("enabled", True)),
            tier=str(data.get("tier", "cheap")),
            family=str(data.get("family", "general")),
            weight=float(data.get("weight", 1.0)),
            split_by_cell_type=bool(data.get("split_by_cell_type", True)),
            input_mode=str(data.get("input_mode", "enhanced")),
            params=dict(data.get("params", {})),
        )


@dataclass
class ProjectConfig:
    """Aggregated project, ensemble, and per-model configuration."""

    root: Path
    base: dict[str, Any]
    ensemble: dict[str, Any]
    models: dict[str, ModelSpec]

    @property
    def seed(self) -> int:
        return int(self.base["project"].get("seed", 42))

    @property
    def image_size(self) -> int:
        return int(self.base["project"].get("image_size", 224))

    @property
    def output_mask_size(self) -> int:
        return int(self.base["project"].get("output_mask_size", 300))

    @property
    def device(self) -> torch.device:
        return resolve_device(str(self.base["project"].get("device", "auto")))

    def path(self, key: str) -> Path:
        raw = Path(self.base["paths"][key])
        return raw if raw.is_absolute() else (self.root / raw)

    def enabled_models(self, override_names: list[str] | None = None) -> list[ModelSpec]:
        """Return active ModelSpecs, optionally filtered/enabled by explicit names."""
        if override_names:
            specs = []
            for name in override_names:
                if name not in self.models:
                    raise KeyError(
                        f"Unknown model '{name}'. Available: {sorted(self.models)}"
                    )
                specs.append(self.models[name])
            return specs
        return [spec for spec in self.models.values() if spec.enabled]


def load_config(config_dir: Path | None = None) -> ProjectConfig:
    """Load base.yaml, ensemble.yaml, and all configs/models/*.yaml."""
    root = find_project_root()
    cfg_dir = (config_dir or (root / "configs")).resolve()
    base = load_yaml(cfg_dir / "base.yaml")
    ensemble = load_yaml(cfg_dir / "ensemble.yaml")

    models: dict[str, ModelSpec] = {}
    models_dir = cfg_dir / "models"
    if models_dir.is_dir():
        for yaml_path in sorted(models_dir.glob("*.yaml")):
            spec = ModelSpec.from_dict(load_yaml(yaml_path))
            models[spec.name] = spec

    return ProjectConfig(root=root, base=base, ensemble=ensemble, models=models)
