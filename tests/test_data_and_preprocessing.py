"""Tests for preprocessing, dead-cell detection, and synthetic benchmark."""

import numpy as np

from elpv_seg.data import ELPVPreprocessor, assign_prob_group, compute_dead_cell_flag
from elpv_seg.evaluation import generate_synthetic_benchmark


def test_dead_cell_detection():
    dead = np.full((64, 64), 14, dtype=np.uint8)
    normal = np.full((64, 64), 155, dtype=np.uint8)
    assert compute_dead_cell_flag(dead) is True
    assert compute_dead_cell_flag(normal) is False


def test_gentle_preprocessor_preserves_shape_and_dtype():
    img = np.random.default_rng(0).integers(60, 220, size=(300, 300), dtype=np.uint8)
    pre = ELPVPreprocessor(denoise_method="median", denoise_kernel=3, use_clahe=True)
    out = pre(img)
    assert out.shape == (300, 300)
    assert out.dtype == np.uint8


def test_full_preprocessor_enhances_blurry_crack_and_vignetting():
    # Darkened corners + blurry horizontal crack
    y, x = np.mgrid[0:128, 0:128]
    vignette = 175.0 - 0.008 * ((x - 64) ** 2 + (y - 64) ** 2)
    vignette[62:65, 20:108] -= 25.0
    img = np.clip(vignette, 20, 240).astype(np.uint8)

    pre = ELPVPreprocessor(
        denoise_method="bilateral",
        denoise_kernel=5,
        use_illumination_norm=True,
        illumination_strength=0.4,
        use_clahe=True,
        clahe_clip_limit=1.6,
        use_sharpen=True,
        sharpen_amount=0.35,
    )
    out = pre(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    crack_contrast = float(out[55, 64]) - float(out[63, 64])
    raw_contrast = float(img[55, 64]) - float(img[63, 64])
    assert crack_contrast > raw_contrast


def test_prob_group_mapping():
    assert assign_prob_group(0.0) == "normal"
    assert assign_prob_group(1.0) == "defect"
    assert assign_prob_group(1 / 3) == "borderline"


def test_synthetic_benchmark_shapes():
    normals = np.full((6, 128, 128), 0.7, dtype=np.float32)
    cts = ["mono", "poly", "mono", "poly", "mono", "poly"]
    imgs, out_cts, gts, kinds = generate_synthetic_benchmark(normals, cts, seed=7)
    assert imgs.shape == (6, 128, 128)
    assert gts.shape == (6, 128, 128)
    assert out_cts == cts
    assert all(k == "normal" for k in kinds[:3])
    assert gts[:3].sum() == 0
    assert gts[3:].sum() > 0
