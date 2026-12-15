"""Family-aware weighted ensemble fusion and Seed/Grow hysteresis consensus."""

from __future__ import annotations

from collections import Counter
from typing import Any

import cv2
import numpy as np

from elpv_seg.calibration import CalibrationStats
from elpv_seg.config import ModelSpec
from elpv_seg.ensemble.postprocess import finalize_mask, keep_cc_touching_seed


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

    for name, w in weights.items():
        if w <= 0 or name not in calibrated_maps:
            continue
        hm = calibrated_maps[name]
        c = calibrations[name]
        weighted_map += w * hm
        seed_votes += w * (hm >= c.seed_threshold).astype(np.float32)
        grow_votes += w * (hm >= c.grow_threshold).astype(np.float32)

    min_seed_w = float(voting_cfg.get("min_seed_weight", 0.45))
    min_grow_w = float(voting_cfg.get("min_grow_weight", 0.45))
    soft_seed_t = float(voting_cfg.get("soft_seed_threshold", 0.60))
    soft_grow_t = float(voting_cfg.get("soft_grow_threshold", 0.44))

    seed_mask = (seed_votes >= min_seed_w) | (weighted_map >= soft_seed_t)
    grow_mask = (grow_votes >= min_grow_w) | (weighted_map >= soft_grow_t)

    # Conditional thin-crack rescue: high-confidence crack_dark + OTHER models' grow support
    rescue_name = str(voting_cfg.get("rescue_model", "")).strip()
    if rescue_name and rescue_name in calibrated_maps:
        r_thr = float(voting_cfg.get("rescue_seed_threshold", 0.85))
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
    }


def vote_single_image(
    calibrated_maps: dict[str, np.ndarray],
    calibrations: dict[str, CalibrationStats],
    weights: dict[str, float],
    is_dead_cell: bool,
    ensemble_cfg: dict[str, Any],
    output_size: int = 300,
) -> dict[str, Any]:
    """Run full weighted consensus voting + postprocessing for one image."""
    res = weighted_hysteresis_consensus(
        calibrated_maps=calibrated_maps,
        calibrations=calibrations,
        weights=weights,
        voting_cfg=ensemble_cfg.get("voting", {}),
    )
    final_mask, used_fallback, status = finalize_mask(
        kept_mask=res["kept_mask"],
        seed_mask=res["seed_mask"],
        is_dead_cell=is_dead_cell,
        post_cfg=ensemble_cfg.get("postprocess", {}),
        output_size=output_size,
    )
    return {
        **res,
        "final_mask": final_mask,
        "used_fallback": used_fallback,
        "status": status,
    }
