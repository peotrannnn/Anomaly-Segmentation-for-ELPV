"""Family-aware weighted ensemble fusion and Seed/Grow hysteresis consensus."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

import cv2
import numpy as np

from elpv_seg.calibration import CalibrationStats
from elpv_seg.config import ModelSpec
from elpv_seg.ensemble.postprocess import finalize_mask, keep_cc_touching_seed


def resolve_voting_config(
    ensemble_cfg: dict[str, Any],
    cell_type: str | None = None,
) -> dict[str, Any]:
    """Return effective voting config, applying optional per-domain overrides."""
    base = deepcopy(dict(ensemble_cfg.get("voting", {})))
    domains = base.pop("domains", None)
    if cell_type and isinstance(domains, dict) and cell_type in domains:
        override = domains[cell_type] or {}
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                merged = dict(base[k])
                merged.update(v)
                base[k] = merged
            else:
                base[k] = v
    return base


def resolve_domain_weights(
    specs: list[ModelSpec],
    ensemble_cfg: dict[str, Any],
    cell_type: str | None = None,
    weight_overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute effective weights, checking domain model_weights unless overridden."""
    v_cfg = resolve_voting_config(ensemble_cfg, cell_type=cell_type)
    norm_family = bool(v_cfg.get("normalize_by_family", True))
    domain_w = v_cfg.get("model_weights") if isinstance(v_cfg.get("model_weights"), dict) else {}
    merged: dict[str, float] = {}
    for s in specs:
        if weight_overrides and s.name in weight_overrides:
            merged[s.name] = float(weight_overrides[s.name])
        elif s.name in domain_w:
            merged[s.name] = float(domain_w[s.name])
        else:
            merged[s.name] = float(s.weight)
    return compute_effective_weights(
        specs, normalize_by_family=norm_family, weight_overrides=merged
    )


def compute_image_anomaly_score(weighted_map: np.ndarray, top_pct: float = 0.01) -> float:
    """Summarize an image-level anomaly score from top-k highest heatmap pixels."""
    flat = weighted_map.ravel()
    k = max(1, int(flat.size * float(top_pct)))
    return float(np.partition(flat, -k)[-k:].mean())


def compute_effective_weights(
    specs: list[ModelSpec],
    normalize_by_family: bool = True,
    weight_overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute normalized model weights summing to 1.0.

    When ``normalize_by_family=True``, models sharing the same family split their
    weight budget inversely by family count so adding similar models cannot
    unfairly outvote distinct model families.
    """
    if not specs:
        raise ValueError("No active models provided for weight computation.")

    family_counts = Counter(spec.family for spec in specs)
    raw: dict[str, float] = {}
    for spec in specs:
        base_w = (
            float(weight_overrides[spec.name])
            if weight_overrides and spec.name in weight_overrides
            else float(spec.weight)
        )
        if base_w < 0:
            raise ValueError(f"Negative weight for model '{spec.name}': {base_w}")
        divisor = family_counts[spec.family] if normalize_by_family else 1
        raw[spec.name] = base_w / float(divisor)

    total = sum(raw.values())
    if total <= 0:
        equal = 1.0 / len(specs)
        return {spec.name: equal for spec in specs}
    return {name: val / total for name, val in raw.items()}


def weighted_hysteresis_consensus(
    calibrated_maps: dict[str, np.ndarray],
    calibrations: dict[str, CalibrationStats],
    weights: dict[str, float],
    voting_cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Combine calibrated model heatmaps into a weighted map + Seed/Grow binary masks."""
    sample_map = next(iter(calibrated_maps.values()))
    shape = sample_map.shape

    weighted_map = np.zeros(shape, dtype=np.float32)
    seed_votes = np.zeros(shape, dtype=np.float32)
    grow_votes = np.zeros(shape, dtype=np.float32)

    rescue_name = str(voting_cfg.get("rescue_model", "")).strip()
    non_rescue_w = 0.0
    non_rescue_seed = np.zeros(shape, dtype=np.float32)
    non_rescue_grow = np.zeros(shape, dtype=np.float32)

    for name, w in weights.items():
        if w <= 0 or name not in calibrated_maps:
            continue
        hm = calibrated_maps[name]
        c = calibrations[name]
        weighted_map += w * hm
        s_hit = (hm >= c.seed_threshold).astype(np.float32)
        g_hit = (hm >= c.grow_threshold).astype(np.float32)
        seed_votes += w * s_hit
        grow_votes += w * g_hit
        if name != rescue_name:
            non_rescue_w += w
            non_rescue_seed += w * s_hit
            non_rescue_grow += w * g_hit

    g_cfg = voting_cfg.get("gating", {}) if isinstance(voting_cfg.get("gating"), dict) else {}
    img_score = compute_image_anomaly_score(weighted_map, top_pct=float(g_cfg.get("top_pct", 0.01)))
    normal_upper = float(g_cfg.get("normal_upper", 0.25))
    defect_lower = float(g_cfg.get("defect_lower", 0.42))
    if img_score < normal_upper:
        pred_grade = "normal"
    elif img_score >= defect_lower:
        pred_grade = "defect"
    else:
        pred_grade = "borderline"

    delta = 0.0
    if bool(g_cfg.get("enabled", False)):
        if pred_grade == "normal":
            delta = float(g_cfg.get("normal_strict_delta", 0.08))
        elif pred_grade == "defect":
            delta = -float(g_cfg.get("defect_relax_delta", 0.08))

    min_seed_w = float(np.clip(float(voting_cfg.get("min_seed_weight", 0.45)) + delta, 0.12, 0.95))
    min_grow_w = float(np.clip(float(voting_cfg.get("min_grow_weight", 0.45)) + delta, 0.10, 0.95))
    soft_seed_t = float(
        np.clip(float(voting_cfg.get("soft_seed_threshold", 0.60)) + delta, 0.15, 0.98)
    )
    soft_grow_t = float(
        np.clip(float(voting_cfg.get("soft_grow_threshold", 0.44)) + delta, 0.10, 0.95)
    )

    seed_mask = (seed_votes >= min_seed_w) | (weighted_map >= soft_seed_t)
    grow_mask = (grow_votes >= min_grow_w) | (weighted_map >= soft_grow_t)

    # Anti-veto branch: normalized consensus over feature/patch models
    feat_seed_min = float(voting_cfg.get("feature_min_seed_weight", 1.1))
    feat_grow_min = float(voting_cfg.get("feature_min_grow_weight", 1.1))
    if non_rescue_w > 1e-6 and feat_seed_min <= 1.0:
        eff_fs = float(np.clip(feat_seed_min + delta, 0.15, 0.98))
        eff_fg = float(np.clip(feat_grow_min + delta, 0.12, 0.98))
        seed_mask = seed_mask | ((non_rescue_seed / non_rescue_w) >= eff_fs)
        grow_mask = grow_mask | ((non_rescue_grow / non_rescue_w) >= eff_fg)

    # Conditional thin-crack rescue: high-confidence crack_dark + OTHER models' grow support
    if rescue_name and rescue_name in calibrated_maps:
        base_r = float(voting_cfg.get("rescue_seed_threshold", 0.85))
        r_thr = float(np.clip(base_r + 0.5 * delta, 0.50, 0.98))
        r_grow = float(voting_cfg.get("rescue_min_grow_weight", 0.25))
        hm_r = calibrated_maps[rescue_name]
        w_r = weights.get(rescue_name, 0.0)
        c_r = calibrations[rescue_name]
        other_grow = grow_votes - w_r * (hm_r >= c_r.grow_threshold).astype(np.float32)
        rescue_px = (hm_r >= r_thr) & (other_grow >= r_grow)
        seed_mask = seed_mask | rescue_px
        grow_mask = grow_mask | rescue_px

    # Bridge small 2-3 px gaps (e.g. busbars) so split defect regions stay connected to seed
    bridge_k = int(voting_cfg.get("grow_bridge_kernel", 0))
    if bridge_k >= 3:
        kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k))
        grow_mask = cv2.morphologyEx(grow_mask.astype(np.uint8), cv2.MORPH_CLOSE, kb) > 0

    kept_mask = keep_cc_touching_seed(grow_mask, seed_mask)

    return {
        "weighted_map": np.clip(weighted_map, 0.0, 1.0),
        "seed_votes": seed_votes,
        "grow_votes": grow_votes,
        "seed_mask": seed_mask,
        "grow_mask": grow_mask,
        "kept_mask": kept_mask,
        "image_score": img_score,
        "pred_grade": pred_grade,
    }


def vote_single_image(
    calibrated_maps: dict[str, np.ndarray],
    calibrations: dict[str, CalibrationStats],
    weights: dict[str, float],
    is_dead_cell: bool,
    ensemble_cfg: dict[str, Any],
    output_size: int = 300,
    cell_type: str | None = None,
) -> dict[str, Any]:
    """Run full weighted consensus voting + postprocessing for one image."""
    v_cfg = resolve_voting_config(ensemble_cfg, cell_type=cell_type)
    res = weighted_hysteresis_consensus(
        calibrated_maps=calibrated_maps,
        calibrations=calibrations,
        weights=weights,
        voting_cfg=v_cfg,
    )
    final_mask, used_fallback, status = finalize_mask(
        kept_mask=res["kept_mask"],
        seed_mask=res["seed_mask"],
        is_dead_cell=is_dead_cell,
        post_cfg=ensemble_cfg.get("postprocess", {}),
        output_size=output_size,
    )
    if is_dead_cell:
        res["image_score"] = 1.0
        res["pred_grade"] = "defect"
    return {
        **res,
        "final_mask": final_mask,
        "used_fallback": used_fallback,
        "status": status,
    }
