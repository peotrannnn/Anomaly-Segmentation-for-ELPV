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
