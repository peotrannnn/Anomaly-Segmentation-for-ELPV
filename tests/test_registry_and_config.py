"""Tests for config loading and plugin registry discovery."""

from elpv_seg.config import load_config
from elpv_seg.models import list_registered_models


def test_load_config_discovers_all_models():
    cfg = load_config()
    assert cfg.image_size == 224
    assert cfg.output_mask_size == 300
    assert {
        "crack_dark",
        "spatial_nb",
        "kmeans_patch",
        "patchcore",
        "conv_ae",
        "gan_ae",
        "pca_patch",
        "ocsvm_patch",
        "quantum_kernel",
    }.issubset(set(cfg.models))
    enabled = {m.name for m in cfg.enabled_models()}
    assert "crack_dark" in enabled
    assert "pca_patch" in enabled
    assert "ocsvm_patch" in enabled
    assert "quantum_kernel" in enabled


def test_registry_matches_config_models():
    cfg = load_config()
    registered = set(list_registered_models())
    for name in cfg.models:
        assert name in registered
