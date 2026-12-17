"""Testable rendering and config-export helpers for the Streamlit tuning lab."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
import yaml

from elpv_seg.calibration import CalibrationStats
from elpv_seg.config import ProjectConfig, load_yaml


def adjust_calibration_stats(
    calibs: dict[str, CalibrationStats],
    offsets: dict[str, float] | None = None,
) -> dict[str, CalibrationStats]:
    """Return a copy of calibrations with optional per-model seed/grow threshold offsets."""
    if not offsets:
        return dict(calibs)
    out: dict[str, CalibrationStats] = {}
    for name, c in calibs.items():
        delta = float(offsets.get(name, 0.0))
        if abs(delta) < 1e-8:
            out[name] = c
            continue
        new_seed = float(np.clip(c.seed_threshold + delta, 0.01, 0.99))
        new_grow = float(np.clip(c.grow_threshold + delta, 0.01, new_seed))
        out[name] = replace(c, seed_threshold=new_seed, grow_threshold=new_grow)
    return out


def colorize_heatmap_rgb(hmap: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    """Convert a [0, 1] heatmap (H, W) into uint8 RGB (H, W, 3)."""
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(np.clip(hmap, 0.0, 1.0))
    return (rgba[..., :3] * 255.0).astype(np.uint8)


def build_hysteresis_rgb(
    raw_gray: np.ndarray,
    seed_mask: np.ndarray,
    grow_mask: np.ndarray,
    kept_mask: np.ndarray,
    alpha: float = 0.60,
) -> np.ndarray:
    """Render raw image overlaid with Seed (red), Kept Grow (yellow), Dropped Grow (blue)."""
    rgb = (np.clip(np.stack([raw_gray] * 3, axis=-1), 0, 1) * 255).astype(np.float32)
    dropped = grow_mask & ~kept_mask

    for mask, color in (
        (dropped, np.array([59.0, 130.0, 246.0])),
        (kept_mask, np.array([250.0, 204.0, 21.0])),
        (seed_mask, np.array([239.0, 68.0, 68.0])),
    ):
        if mask.any():
            rgb[mask] = (1.0 - alpha) * rgb[mask] + alpha * color
    return np.clip(rgb, 0, 255).astype(np.uint8)


def build_overlay_rgb(raw_gray: np.ndarray, final_mask: np.ndarray) -> np.ndarray:
    """Render raw image with semi-transparent red defect mask and green contour."""
    rgb = (np.clip(np.stack([raw_gray] * 3, axis=-1), 0, 1) * 255).astype(np.uint8)
    m = cv2.resize(
        (final_mask > 0).astype(np.uint8),
        (raw_gray.shape[1], raw_gray.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    if m.any():
        tint = 0.45 * rgb[m > 0].astype(np.float32) + 0.55 * np.array([235.0, 60.0, 50.0])
        rgb[m > 0] = np.clip(tint, 0, 255).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, (0, 230, 160), 1)
    return rgb


def save_tuned_configs(
    cfg: ProjectConfig,
    model_enabled: dict[str, bool],
    model_weights: dict[str, float],
    ensemble_cfg: dict[str, Any],
    config_dir: Path | None = None,
    domain_profile: str | None = None,
) -> list[Path]:
    """Persist interactively tuned model toggles/weights and ensemble.yaml to disk."""
    target_dir = (config_dir or (cfg.root / "configs")).resolve()
    written: list[Path] = []

    ens_path = target_dir / "ensemble.yaml"
    if domain_profile in ("mono", "poly"):
        base_ens = load_yaml(ens_path) if ens_path.is_file() else dict(cfg.ensemble)
        v_root = dict(base_ens.get("voting", {}))
        domains = dict(v_root.get("domains", {}))
        src_v = dict(ensemble_cfg.get("voting", {}))
        src_v.pop("domains", None)
        src_v["model_weights"] = {k: round(float(v), 3) for k, v in model_weights.items()}
        domains[domain_profile] = src_v
        v_root["domains"] = domains
        base_ens["voting"] = v_root
        base_ens["postprocess"] = ensemble_cfg.get("postprocess", base_ens.get("postprocess", {}))
        ens_payload = base_ens
    else:
        ens_payload = dict(ensemble_cfg)
        existing_domains = cfg.ensemble.get("voting", {}).get("domains")
        if existing_domains and "domains" not in ens_payload.get("voting", {}):
            ens_payload["voting"] = dict(ens_payload.get("voting", {}))
            ens_payload["voting"]["domains"] = existing_domains

    ens_path.write_text(
        yaml.safe_dump(ens_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    written.append(ens_path)

    if domain_profile not in ("mono", "poly"):
        models_dir = target_dir / "models"
        for name in cfg.models:
            m_path = models_dir / f"{name}.yaml"
            if not m_path.is_file():
                continue
            data = load_yaml(m_path)
            if name in model_enabled:
                data["enabled"] = bool(model_enabled[name])
            if name in model_weights:
                data["weight"] = round(float(model_weights[name]), 3)
            m_path.write_text(
                yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            written.append(m_path)

    return written


def sample_batch_ids(
    pool: pd.DataFrame,
    count: int,
    seed: int,
    stratified: bool = True,
) -> list[str]:
    """Sample a reproducible batch of image_ids from pool (optionally stratified by prob_group)."""
    if pool.empty or count <= 0:
        return []
    n = min(int(count), len(pool))
    rng = np.random.default_rng(int(seed))

    if not stratified or "prob_group" not in pool.columns:
        idx = rng.choice(len(pool), size=n, replace=False)
        return [str(x) for x in pool["image_id"].iloc[idx].tolist()]

    groups = [g for g in ("defect", "borderline", "normal") if (pool["prob_group"] == g).any()]
    if len(groups) <= 1:
        idx = rng.choice(len(pool), size=n, replace=False)
        return [str(x) for x in pool["image_id"].iloc[idx].tolist()]

    chosen: list[str] = []
    base_q, rem = divmod(n, len(groups))
    for i, grp in enumerate(groups):
        sub_ids = pool.loc[pool["prob_group"] == grp, "image_id"].astype(str).tolist()
        take = min(len(sub_ids), base_q + (1 if i < rem else 0))
        if take > 0:
            sel = rng.choice(len(sub_ids), size=take, replace=False)
            chosen.extend(sub_ids[j] for j in sel)

    if len(chosen) < n:
        chosen_set = set(chosen)
        rest = [str(x) for x in pool["image_id"].tolist() if str(x) not in chosen_set]
        need = min(n - len(chosen), len(rest))
        if need > 0:
            sel = rng.choice(len(rest), size=need, replace=False)
            chosen.extend(rest[j] for j in sel)

    return chosen


def summarize_batch_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate recall, normal false-positive rate, and area stats for a sampled batch."""
    defects = [r for r in records if r.get("prob_group") == "defect"]
    normals = [r for r in records if r.get("prob_group") == "normal"]
    return {
        "total": len(records),
        "defect_total": len(defects),
        "defect_detected": sum(1 for r in defects if float(r.get("area", 0.0)) > 0.0),
        "defect_mean_area": (
            float(np.mean([float(r.get("area", 0.0)) for r in defects])) if defects else 0.0
        ),
        "normal_total": len(normals),
        "normal_fp": sum(1 for r in normals if float(r.get("area", 0.0)) > 0.005),
        "normal_mean_area": (
            float(np.mean([float(r.get("area", 0.0)) for r in normals])) if normals else 0.0
        ),
        "fallback_count": sum(1 for r in records if "fallback" in str(r.get("status", ""))),
    }
