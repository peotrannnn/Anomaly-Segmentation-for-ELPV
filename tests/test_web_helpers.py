"""Tests for interactive web tuning helpers and YAML config export."""

import shutil

import numpy as np
import pandas as pd

from elpv_seg.calibration import CalibrationStats
from elpv_seg.config import load_config
from elpv_seg.web import (
    adjust_calibration_stats,
    build_hysteresis_rgb,
    build_overlay_rgb,
    colorize_heatmap_rgb,
    sample_batch_ids,
    save_tuned_configs,
    summarize_batch_results,
)


def test_adjust_calibration_stats_clamps_safely():
    stats = CalibrationStats("patchcore", "mono", 10, 0.0, 1.0, 0.6, 0.4, 0.2, 0.2, 0.3)
    calibs = {"patchcore": stats}
    adj = adjust_calibration_stats(calibs, {"patchcore": 0.1})
    assert np.isclose(adj["patchcore"].seed_threshold, 0.7)
    assert np.isclose(adj["patchcore"].grow_threshold, 0.5)

    adj_hi = adjust_calibration_stats(calibs, {"patchcore": 0.8})
    assert adj_hi["patchcore"].seed_threshold == 0.99
    assert adj_hi["patchcore"].grow_threshold <= adj_hi["patchcore"].seed_threshold


def test_rgb_rendering_helpers_shapes():
    raw = np.full((64, 64), 0.5, dtype=np.float32)
    hm = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    seed = hm > 0.8
    grow = hm > 0.5
    kept = hm > 0.6
    mask = (kept.astype(np.uint8)) * 255

    assert colorize_heatmap_rgb(hm).shape == (64, 64, 3)
    assert build_hysteresis_rgb(raw, seed, grow, kept).shape == (64, 64, 3)
    assert build_overlay_rgb(raw, mask).shape == (64, 64, 3)


def test_save_tuned_configs_roundtrip(tmp_path):
    cfg = load_config()
    cfg_copy_dir = tmp_path / "configs"
    shutil.copytree(cfg.root / "configs", cfg_copy_dir)

    written = save_tuned_configs(
        cfg,
        model_enabled={"patchcore": True, "gan_ae": False},
        model_weights={"patchcore": 2.75, "gan_ae": 0.15},
        ensemble_cfg=cfg.ensemble,
        config_dir=cfg_copy_dir,
    )
    assert (cfg_copy_dir / "ensemble.yaml") in written
    reloaded = load_config(cfg_copy_dir)
    assert reloaded.models["patchcore"].weight == 2.75
    assert reloaded.models["gan_ae"].enabled is False


def test_sample_batch_ids_stratified_and_reproducible():
    rows = (
        [{"image_id": f"d_{i}.png", "prob_group": "defect"} for i in range(6)]
        + [{"image_id": f"b_{i}.png", "prob_group": "borderline"} for i in range(6)]
        + [{"image_id": f"n_{i}.png", "prob_group": "normal"} for i in range(6)]
    )
    df = pd.DataFrame(rows)
    b1 = sample_batch_ids(df, 9, seed=7, stratified=True)
    b2 = sample_batch_ids(df, 9, seed=7, stratified=True)
    b3 = sample_batch_ids(df, 9, seed=8, stratified=True)

    assert b1 == b2
    assert b1 != b3
    assert len(b1) == 9
    assert sum(x.startswith("d_") for x in b1) == 3
    assert sum(x.startswith("b_") for x in b1) == 3
    assert sum(x.startswith("n_") for x in b1) == 3


def test_summarize_batch_results():
    stats = summarize_batch_results(
        [
            {"prob_group": "defect", "area": 0.05, "status": "ok"},
            {"prob_group": "defect", "area": 0.0, "status": "ok"},
            {"prob_group": "normal", "area": 0.01, "status": "ok"},
            {"prob_group": "normal", "area": 0.0, "status": "fallback_empty"},
        ]
    )
    assert stats["total"] == 4
    assert stats["defect_total"] == 2
    assert stats["defect_detected"] == 1
    assert stats["normal_total"] == 2
    assert stats["normal_fp"] == 1
    assert stats["fallback_count"] == 1


def test_save_tuned_configs_domain_profile_preserves_other_domains(tmp_path):
    cfg = load_config()
    cfg_copy_dir = tmp_path / "configs"
    shutil.copytree(cfg.root / "configs", cfg_copy_dir)

    save_tuned_configs(
        cfg,
        model_enabled={"patchcore": True},
        model_weights={"patchcore": 2.4, "pca_patch": 2.1},
        ensemble_cfg=cfg.ensemble,
        config_dir=cfg_copy_dir,
        domain_profile="poly",
    )
    reloaded = load_config(cfg_copy_dir)
    poly_cfg = reloaded.ensemble["voting"]["domains"]["poly"]
    assert poly_cfg["model_weights"]["patchcore"] == 2.4
    assert poly_cfg["model_weights"]["pca_patch"] == 2.1
