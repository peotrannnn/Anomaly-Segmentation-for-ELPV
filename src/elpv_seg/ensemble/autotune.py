"""Automated per-domain parameter search for ELPV weighted consensus voting."""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from elpv_seg.calibration import CalibrationStats, load_calibrations
from elpv_seg.config import ModelSpec, ProjectConfig
from elpv_seg.ensemble.voting import (
    compute_effective_weights,
    compute_image_anomaly_score,
    resolve_domain_weights,
    vote_single_image,
)
from elpv_seg.evaluation.metrics import safe_auroc

logger = logging.getLogger(__name__)


def _load_tune_cache(
    cfg: ProjectConfig,
    manifest: pd.DataFrame,
    specs: list[ModelSpec],
    calibs: dict[tuple[str, str], CalibrationStats],
    cell_type: str,
    max_per_group: int,
    eval_size: int = 112,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, CalibrationStats]]:
    """Load balanced tune and held-out image heatmaps into memory once for fast search."""
    out_dir = cfg.path("outputs_dir")
    train_df = pd.read_csv(out_dir / "splits" / "normal_train.csv")
    train_ids = set(train_df["image_id"].astype(str))

    sub = manifest[(manifest["cell_type"] == cell_type) & (~manifest["is_dead_cell"])].copy()
    rng = np.random.default_rng(cfg.seed + (11 if cell_type == "mono" else 29))

    tune_rows: list[pd.Series] = []
    held_rows: list[pd.Series] = []

    for grp in ("normal", "borderline", "defect"):
        g = sub[sub["prob_group"] == grp]
        if grp == "normal":
            g_tune_pool = g[g["image_id"].isin(train_ids)]
            g_held_pool = g[~g["image_id"].isin(train_ids)]
            n_t = min(max_per_group, len(g_tune_pool))
            n_h = min(max_per_group, len(g_held_pool))
            if n_t > 0:
                idx = rng.choice(len(g_tune_pool), size=n_t, replace=False)
                tune_rows.extend(g_tune_pool.iloc[idx].itertuples(index=False, name=None))
            if n_h > 0:
                idx = rng.choice(len(g_held_pool), size=n_h, replace=False)
                held_rows.extend(g_held_pool.iloc[idx].itertuples(index=False, name=None))
        else:
            perm = rng.permutation(len(g))
            mid = len(g) // 2
            t_idx = perm[: min(max_per_group, mid)]
            h_idx = perm[mid : mid + min(max_per_group, len(g) - mid)]
            tune_rows.extend(g.iloc[t_idx].itertuples(index=False, name=None))
            held_rows.extend(g.iloc[h_idx].itertuples(index=False, name=None))

    cols = list(sub.columns)
    split_ct = bool(cfg.ensemble.get("calibration", {}).get("split_by_cell_type", True))
    dom = cell_type if split_ct else "all"
    dom_calibs = {s.name: calibs[(s.name, dom)] for s in specs}

    def _materialize(raw_tuples: list[Any]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for tup in raw_tuples:
            rec = dict(zip(cols, tup, strict=False))
            stem = Path(str(rec["image_id"])).stem
            hms: dict[str, np.ndarray] = {}
            for s in specs:
                arr = np.load(out_dir / "heatmaps" / s.name / f"{stem}.npy").astype(np.float32)
                if eval_size > 0 and arr.shape[0] != eval_size:
                    arr = cv2.resize(arr, (eval_size, eval_size), interpolation=cv2.INTER_AREA)
                hms[s.name] = arr
            items.append(
                {
                    "image_id": str(rec["image_id"]),
                    "prob_group": str(rec["prob_group"]),
                    "maps": hms,
                }
            )
        return items

    return _materialize(tune_rows), _materialize(held_rows), dom_calibs


def _search_best_weights(
    tune_items: list[dict[str, Any]],
    specs: list[ModelSpec],
    norm_family: bool,
    n_weight_trials: int,
    seed: int,
) -> list[tuple[float, dict[str, float], float, float, float]]:
    """Stage 1: Fast vectorized search for weights maximizing Normal vs Defect AUROC."""
    rng = np.random.default_rng(seed)
    names = [s.name for s in specs]
    # Precompute top-1% score matrix (N, M) and map stack
    n_imgs = len(tune_items)
    n_models = len(names)
    top1_mat = np.zeros((n_imgs, n_models), dtype=np.float32)
    y_nd = []
    idx_nd = []
    idx_bord = [i for i, it in enumerate(tune_items) if it["prob_group"] == "borderline"]

    for i, it in enumerate(tune_items):
        if it["prob_group"] in ("normal", "defect"):
            idx_nd.append(i)
            y_nd.append(1 if it["prob_group"] == "defect" else 0)
        for j, m in enumerate(names):
            top1_mat[i, j] = compute_image_anomaly_score(it["maps"][m], top_pct=0.01)

    y_arr = np.array(y_nd, dtype=np.int32)
    # Also estimate per-model AUROC as smart prior
    model_aucs = np.array(
        [safe_auroc(y_arr, top1_mat[idx_nd, j]) or 0.5 for j in range(n_models)],
        dtype=np.float64,
    )
    prior_raw = np.clip(model_aucs - 0.55, 0.02, 1.0) ** 2

    candidates: list[dict[str, float]] = [
        {s.name: float(s.weight) for s in specs},
        {names[j]: float(round(prior_raw[j] * 4.0, 3)) for j in range(n_models)},
    ]
    for _ in range(max(10, n_weight_trials)):
        scale = rng.uniform(0.25, 2.5, size=n_models) * prior_raw
        # Randomly zero out weak noisy models with small probability
        drop = (rng.random(n_models) < 0.25) & (model_aucs < 0.72)
        scale[drop] = 0.0
        if scale.sum() <= 0:
            scale = prior_raw.copy()
        w_dict = {names[j]: round(float(scale[j] / scale.mean()), 2) for j in range(n_models)}
        candidates.append(w_dict)

    scored: list[tuple[float, dict[str, float], float, float, float]] = []
    for raw_w in candidates:
        eff = compute_effective_weights(
            specs, normalize_by_family=norm_family, weight_overrides=raw_w
        )
        w_vec = np.array([eff[m] for m in names], dtype=np.float32)
        # Fast proxy weighted image score and exact pixel-level weighted_map top-1% on subset
        img_scores = np.zeros(n_imgs, dtype=np.float32)
        for i, it in enumerate(tune_items):
            wmap = np.zeros_like(it["maps"][names[0]])
            for j, m in enumerate(names):
                if w_vec[j] > 0:
                    wmap += float(w_vec[j]) * it["maps"][m]
            img_scores[i] = compute_image_anomaly_score(wmap, top_pct=0.01)

        auc = safe_auroc(y_arr, img_scores[idx_nd]) or 0.5
        n_scores = img_scores[[i for i, y in zip(idx_nd, y_arr, strict=False) if y == 0]]
        d_scores = img_scores[[i for i, y in zip(idx_nd, y_arr, strict=False) if y == 1]]
        b_scores = img_scores[idx_bord] if idx_bord else 0.5 * (n_scores + d_scores)

        norm_up = float(np.percentile(n_scores, 72))
        def_lo = float(np.percentile(d_scores, 35))
        if def_lo <= norm_up:
            mid = 0.5 * (norm_up + def_lo)
            norm_up = mid - 0.02
            def_lo = mid + 0.02

        # Reward AUROC + clean separation + borderline ordering
        mono_bonus = 0.05 if (n_scores.mean() < b_scores.mean() < d_scores.mean()) else 0.0
        gap = float(d_scores.mean() - n_scores.mean())
        obj = auc + 0.35 * gap + mono_bonus
        scored.append((obj, raw_w, norm_up, def_lo, auc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:5]


def _score_ensemble_candidate(
    items: list[dict[str, Any]],
    dom_calibs: dict[str, CalibrationStats],
    weights: dict[str, float],
    ens_cfg: dict[str, Any],
    cell_type: str,
) -> dict[str, float]:
    """Evaluate a voting config on cached items across normal, borderline, defect."""
    def_areas: list[float] = []
    norm_areas: list[float] = []
    bord_areas: list[float] = []
    img_scores: list[float] = []
    y_nd: list[int] = []
    s_nd: list[float] = []
    fallbacks = 0

    for it in items:
        res = vote_single_image(
            calibrated_maps=it["maps"],
            calibrations=dom_calibs,
            weights=weights,
            is_dead_cell=False,
            ensemble_cfg=ens_cfg,
            output_size=it["maps"][next(iter(it["maps"]))].shape[0],
            cell_type=cell_type,
        )
        area = float((res["final_mask"] > 0).mean())
        iscore = float(res["image_score"])
        img_scores.append(iscore)
        if res["used_fallback"]:
            fallbacks += 1
        pg = it["prob_group"]
        if pg == "defect":
            def_areas.append(area)
            y_nd.append(1)
            s_nd.append(iscore)
        elif pg == "normal":
            norm_areas.append(area)
            y_nd.append(0)
            s_nd.append(iscore)
        else:
            bord_areas.append(area)

    def_recall = float(np.mean([a >= 0.004 for a in def_areas])) if def_areas else 0.0
    norm_clean = float(np.mean([a <= 0.005 for a in norm_areas])) if norm_areas else 1.0
    norm_mean = float(np.mean(norm_areas)) if norm_areas else 0.0
    def_mean = float(np.mean(def_areas)) if def_areas else 0.0
    bord_mean = float(np.mean(bord_areas)) if bord_areas else 0.0
    auroc = safe_auroc(np.array(y_nd), np.array(s_nd)) or 0.5
    fb_rate = fallbacks / max(len(items), 1)

    # Penalty if defect masks are either tiny (<2%) or runaway (>35%)
    area_health = 0.0
    if def_mean < 0.03:
        area_health -= (0.03 - def_mean) * 3.0
    elif def_mean > 0.35:
        area_health -= (def_mean - 0.35) * 1.5
    mono_order = 0.05 if (norm_mean < bord_mean < def_mean) else 0.0

    # Balanced score prioritizing high defect recall + high normal clean rate + strong AUROC
    score = (
        1.40 * def_recall
        + 1.35 * norm_clean
        + 0.60 * auroc
        - 8.0 * norm_mean
        - 1.5 * fb_rate
        + area_health
        + mono_order
    )
    return {
        "score": round(score, 4),
        "auroc": round(auroc, 4),
        "defect_recall": round(def_recall, 4),
        "normal_clean": round(norm_clean, 4),
        "normal_mean_area": round(norm_mean, 5),
        "borderline_mean_area": round(bord_mean, 4),
        "defect_mean_area": round(def_mean, 4),
        "fallback_rate": round(fb_rate, 4),
    }


def auto_tune_ensemble(
    cfg: ProjectConfig,
    n_trials: int = 75,
    max_per_group: int = 50,
    apply: bool = True,
) -> dict[str, Any]:
    """Auto-tune per-domain weights, voting thresholds, and gating using cached heatmaps."""
    out_dir = cfg.path("outputs_dir")
    manifest = pd.read_csv(out_dir / "splits" / "dataset_manifest.csv")
    calibs = load_calibrations(out_dir / "calibration" / "calibration.json")
    specs = cfg.enabled_models()
    norm_family = bool(cfg.ensemble.get("voting", {}).get("normalize_by_family", True))

    tuned_ensemble = deepcopy(cfg.ensemble)
    voting_root = tuned_ensemble.setdefault("voting", {})
    domains_cfg = voting_root.setdefault("domains", {})
    report: dict[str, Any] = {}

    for cell_type in ("mono", "poly"):
        logger.info("Auto-tuning domain [%s]...", cell_type)
        tune_items, held_items, dom_calibs = _load_tune_cache(
            cfg, manifest, specs, calibs, cell_type, max_per_group=max_per_group, eval_size=112
        )

        # Baseline evaluation on held-out
        base_w = resolve_domain_weights(specs, cfg.ensemble, cell_type=cell_type)
        base_held = _score_ensemble_candidate(
            held_items, dom_calibs, base_w, cfg.ensemble, cell_type
        )

        # Stage 1: Search weights for best image-level separation
        top_weights = _search_best_weights(
            tune_items,
            specs,
            norm_family=norm_family,
            n_weight_trials=max(80, n_trials * 2),
            seed=cfg.seed + (101 if cell_type == "mono" else 202),
        )

        # Stage 2: Search voting/anti-veto/gating parameters on tune split
        rng = np.random.default_rng(cfg.seed + (303 if cell_type == "mono" else 404))
        best_score = -1e9
        best_dom_cfg: dict[str, Any] = {}
        best_tune_stats: dict[str, float] = {}

        for trial in range(max(10, n_trials)):
            w_idx = min(trial % len(top_weights), len(top_weights) - 1)
            _, raw_w, est_norm_up, est_def_lo, _ = top_weights[w_idx]

            # Periodically vary gating bounds around Stage-1 quantiles
            up_j = float(np.clip(est_norm_up + rng.uniform(-0.05, 0.04), 0.15, 0.65))
            lo_j = float(np.clip(est_def_lo + rng.uniform(-0.06, 0.05), up_j + 0.03, 0.85))
            dom_cand = {
                "model_weights": raw_w,
                "min_seed_weight": round(float(rng.uniform(0.30, 0.48)), 3),
                "min_grow_weight": round(float(rng.uniform(0.22, 0.40)), 3),
                "soft_seed_threshold": round(float(rng.uniform(0.45, 0.65)), 3),
                "soft_grow_threshold": round(float(rng.uniform(0.25, 0.44)), 3),
                "feature_min_seed_weight": round(float(rng.uniform(0.45, 0.68)), 3),
                "feature_min_grow_weight": round(float(rng.uniform(0.35, 0.56)), 3),
                "rescue_seed_threshold": round(float(rng.uniform(0.76, 0.88)), 3),
                "rescue_min_grow_weight": round(float(rng.uniform(0.16, 0.28)), 3),
                "gating": {
                    "enabled": True,
                    "top_pct": 0.01,
                    "normal_upper": round(up_j, 3),
                    "defect_lower": round(lo_j, 3),
                    "normal_strict_delta": round(float(rng.uniform(0.05, 0.14)), 3),
                    "defect_relax_delta": round(float(rng.uniform(0.05, 0.14)), 3),
                },
            }
            cand_ens = deepcopy(tuned_ensemble)
            cand_ens["voting"]["domains"][cell_type] = dom_cand
            eff_w = compute_effective_weights(
                specs, normalize_by_family=norm_family, weight_overrides=raw_w
            )
            stats = _score_ensemble_candidate(tune_items, dom_calibs, eff_w, cand_ens, cell_type)
            if stats["score"] > best_score:
                best_score = stats["score"]
                best_dom_cfg = dom_cand
                best_tune_stats = stats

        domains_cfg[cell_type] = best_dom_cfg
        best_eff_w = compute_effective_weights(
            specs, normalize_by_family=norm_family, weight_overrides=best_dom_cfg["model_weights"]
        )
        best_held = _score_ensemble_candidate(
            held_items, dom_calibs, best_eff_w, tuned_ensemble, cell_type
        )
        logger.info("[%s] Baseline held-out: %s", cell_type, base_held)
        logger.info("[%s] Auto-tuned held-out: %s", cell_type, best_held)
        report[cell_type] = {
            "baseline_heldout": base_held,
            "tuned_train": best_tune_stats,
            "tuned_heldout": best_held,
            "domain_config": best_dom_cfg,
        }

    eval_dir = out_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "autotune_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    if apply:
        ens_path = (cfg.root / "configs" / "ensemble.yaml").resolve()
        ens_path.write_text(
            yaml.safe_dump(tuned_ensemble, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        logger.info("Saved auto-tuned per-domain voting parameters to %s", ens_path)

    return report
