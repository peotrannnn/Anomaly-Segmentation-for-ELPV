"""Tests for per-domain calibration, family-aware weights, and crack-preserving voting."""

import numpy as np

from elpv_seg.calibration import fit_calibration
from elpv_seg.config import ModelSpec
from elpv_seg.ensemble import (
    clean_pseudo_gt_mask,
    compute_effective_weights,
    vote_single_image,
)


def test_family_weight_normalization_prevents_double_voting():
    specs = [
        ModelSpec(name="m_rec1", family="reconstruction", weight=1.0),
        ModelSpec(name="m_rec2", family="reconstruction", weight=1.0),
        ModelSpec(name="m_knn", family="knn", weight=1.0),
    ]
    weights = compute_effective_weights(specs, normalize_by_family=True)
    assert np.isclose(weights["m_rec1"] + weights["m_rec2"], 0.5)
    assert np.isclose(weights["m_knn"], 0.5)


def test_clean_mask_preserves_thin_diagonal_crack():
    mask = np.zeros((100, 100), dtype=bool)
    # 1-pixel diagonal crack of length 25 px -> legacy MORPH_OPEN(3x3) would erase this!
    for i in range(20, 45):
        mask[i, i] = True
    # Tiny 2-pixel isolated noise speck
    mask[80, 80] = True
    mask[80, 81] = True

    cleaned = clean_pseudo_gt_mask(
        mask, close_kernel_size=3, close_iterations=1, min_component_pixels=20, min_crack_span=14
    )
    assert cleaned[25, 25] == 255
    assert cleaned[80, 80] == 0


def test_weighted_vote_handles_dead_cell_and_consensus():
    rng = np.random.default_rng(1)
    val_a = rng.uniform(0.0, 0.2, size=(10, 64, 64)).astype(np.float32)
    val_b = rng.uniform(0.0, 0.2, size=(10, 64, 64)).astype(np.float32)
    cal_a = fit_calibration("a", "mono", val_a)
    cal_b = fit_calibration("b", "mono", val_b)

    hm_a = np.zeros((64, 64), dtype=np.float32)
    hm_b = np.zeros((64, 64), dtype=np.float32)
    hm_a[20:32, 20:32] = 1.0
    hm_b[22:34, 22:34] = 1.0

    ens_cfg = {
        "voting": {
            "min_seed_weight": 0.4,
            "min_grow_weight": 0.4,
            "soft_seed_threshold": 0.8,
            "soft_grow_threshold": 0.5,
        },
        "postprocess": {
            "close_kernel_size": 3,
            "close_iterations": 1,
            "min_component_pixels": 15,
            "min_crack_span": 12,
            "max_area_pct": 0.65,
        },
    }
    res = vote_single_image(
        calibrated_maps={"a": hm_a, "b": hm_b},
        calibrations={"a": cal_a, "b": cal_b},
        weights={"a": 0.5, "b": 0.5},
        is_dead_cell=False,
        ensemble_cfg=ens_cfg,
        output_size=300,
    )
    assert res["final_mask"].shape == (300, 300)
    assert res["status"] == "ok"
    assert res["final_mask"].mean() > 0

    dead_res = vote_single_image(
        calibrated_maps={"a": hm_a, "b": hm_b},
        calibrations={"a": cal_a, "b": cal_b},
        weights={"a": 0.5, "b": 0.5},
        is_dead_cell=True,
        ensemble_cfg=ens_cfg,
        output_size=300,
    )
    assert dead_res["status"] == "dead_cell"
    assert (dead_res["final_mask"] == 255).all()


def test_thin_crack_rescue_requires_corroborating_grow():
    from elpv_seg.calibration import CalibrationStats

    cal_cd = CalibrationStats("crack_dark", "mono", 10, 0.0, 1.0, 0.70, 0.35, 0.2, 0.2, 0.3)
    cal_pc = CalibrationStats("patchcore", "mono", 10, 0.0, 1.0, 0.70, 0.35, 0.2, 0.2, 0.3)

    hm_cd = np.zeros((64, 64), dtype=np.float32)
    hm_pc = np.zeros((64, 64), dtype=np.float32)
    # Row 20: crack_dark high (0.95) + patchcore grow support (0.45 >= 0.35) -> rescued!
    hm_cd[20, 15:40] = 0.95
    hm_pc[19:22, 15:40] = 0.45
    # Row 45: crack_dark alone (0.95), patchcore zero -> NOT rescued (blocks single-model FP)
    hm_cd[45, 15:40] = 0.95

    ens_cfg = {
        "voting": {
            "min_seed_weight": 0.60,
            "min_grow_weight": 0.60,
            "soft_seed_threshold": 0.85,
            "soft_grow_threshold": 0.60,
            "rescue_model": "crack_dark",
            "rescue_seed_threshold": 0.85,
            "rescue_min_grow_weight": 0.25,
        },
        "postprocess": {
            "close_kernel_size": 3,
            "close_iterations": 1,
            "min_component_pixels": 10,
            "min_crack_span": 8,
            "max_area_pct": 0.65,
        },
    }
    res = vote_single_image(
        calibrated_maps={"crack_dark": hm_cd, "patchcore": hm_pc},
        calibrations={"crack_dark": cal_cd, "patchcore": cal_pc},
        weights={"crack_dark": 0.4, "patchcore": 0.6},
        is_dead_cell=False,
        ensemble_cfg=ens_cfg,
        output_size=64,
    )
    assert res["final_mask"][20, 25] == 255
    assert res["final_mask"][45, 25] == 0


def test_anti_veto_and_image_gating_with_domain_override():
    from elpv_seg.calibration import CalibrationStats

    cal_cd = CalibrationStats("crack_dark", "poly", 10, 0.0, 1.0, 0.72, 0.42, 0.2, 0.2, 0.3)
    cal_pc = CalibrationStats("patchcore", "poly", 10, 0.0, 1.0, 0.72, 0.42, 0.2, 0.2, 0.3)
    cal_pca = CalibrationStats("pca_patch", "poly", 10, 0.0, 1.0, 0.72, 0.42, 0.2, 0.2, 0.3)

    # Broad dark defect where crack_dark is 0.0, while patchcore & pca_patch strongly agree
    hms = {
        "crack_dark": np.zeros((64, 64), dtype=np.float32),
        "patchcore": np.zeros((64, 64), dtype=np.float32),
        "pca_patch": np.zeros((64, 64), dtype=np.float32),
    }
    hms["patchcore"][15:40, 15:40] = 0.90
    hms["pca_patch"][15:40, 15:40] = 0.90

    ens_cfg = {
        "voting": {
            "min_seed_weight": 0.80,
            "min_grow_weight": 0.80,
            "soft_seed_threshold": 0.90,
            "soft_grow_threshold": 0.85,
            "rescue_model": "crack_dark",
            "domains": {
                "poly": {
                    "feature_min_seed_weight": 0.60,
                    "feature_min_grow_weight": 0.50,
                    "gating": {
                        "enabled": True,
                        "normal_upper": 0.30,
                        "defect_lower": 0.45,
                        "normal_strict_delta": 0.10,
                        "defect_relax_delta": 0.10,
                    },
                }
            },
        },
        "postprocess": {
            "close_kernel_size": 3,
            "close_iterations": 1,
            "min_component_pixels": 10,
            "min_crack_span": 8,
            "max_area_pct": 0.65,
        },
    }
    res = vote_single_image(
        calibrated_maps=hms,
        calibrations={"crack_dark": cal_cd, "patchcore": cal_pc, "pca_patch": cal_pca},
        weights={"crack_dark": 0.34, "patchcore": 0.33, "pca_patch": 0.33},
        is_dead_cell=False,
        ensemble_cfg=ens_cfg,
        output_size=64,
        cell_type="poly",
    )
    assert res["pred_grade"] == "defect"
    assert res["final_mask"][25, 25] == 255
