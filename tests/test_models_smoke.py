"""Smoke tests for model plugins (fit, predict, save, load) on synthetic tensors."""

import numpy as np
import pytest
import torch

from elpv_seg.config import ModelSpec
from elpv_seg.models import build_model


def _make_synthetic_cells(n: int = 8, size: int = 64) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(123)
    imgs = rng.uniform(0.6, 0.8, size=(n, size, size)).astype(np.float32)
    # Draw fixed horizontal busbar lines so spatial stats and crack_dark behave realistically
    imgs[:, 16:19, :] *= 0.45
    imgs[:, 46:49, :] *= 0.45
    cts = ["mono" if i % 2 == 0 else "poly" for i in range(n)]
    return imgs, cts


@pytest.mark.parametrize(
    "name,family,params",
    [
        ("crack_dark", "classical", {"crack_scales": [5], "dark_blur_sigmas": [9.0]}),
        ("spatial_nb", "statistical", {"grid_size": 8, "batch_size": 4}),
        (
            "kmeans_patch",
            "clustering",
            {"n_clusters_mono": 8, "n_clusters_poly": 8, "max_patches_fit": 200, "batch_size": 4},
        ),
        (
            "patchcore",
            "knn",
            {"coreset_size_mono": 16, "coreset_size_poly": 16, "knn_k": 2, "batch_size": 4},
        ),
        (
            "conv_ae",
            "reconstruction",
            {"base_channels": 8, "latent_channels": 8, "epochs": 2, "batch_size": 4},
        ),
        (
            "gan_ae",
            "adversarial",
            {"base_channels": 8, "latent_channels": 8, "epochs": 2, "batch_size": 4},
        ),
        (
            "pca_patch",
            "subspace",
            {"n_components_mono": 8, "n_components_poly": 8, "max_patches_fit": 200},
        ),
        (
            "ocsvm_patch",
            "one_class",
            {"nu": 0.1, "max_patches_fit": 200, "batch_size": 4},
        ),
        (
            "quantum_kernel",
            "quantum",
            {
                "n_qubits": 4,
                "n_layers": 2,
                "max_patches_fit": 100,
                "coreset_pool": 80,
                "n_prototypes_mono": 12,
                "n_prototypes_poly": 12,
                "batch_size": 4,
            },
        ),
    ],
)
def test_model_fit_predict_save_load(tmp_path, name, family, params):
    imgs, cts = _make_synthetic_cells()
    spec = ModelSpec(
        name=name,
        enabled=True,
        tier="cheap",
        family=family,
        split_by_cell_type=True,
        params=params,
    )
    model = build_model(spec, device=torch.device("cpu"), seed=42)
    model.fit(imgs, cell_types=cts, val_images=imgs[:4], val_cell_types=cts[:4])
    maps = model.predict_map(imgs[:4], cell_types=cts[:4])
    assert maps.shape == (4, 64, 64)
    assert np.isfinite(maps).all()

    save_dir = tmp_path / name
    model.save(save_dir)

    reloaded = build_model(spec, device=torch.device("cpu"), seed=42).load(save_dir)
    maps2 = reloaded.predict_map(imgs[:4], cell_types=cts[:4])
    assert np.allclose(maps, maps2, atol=1e-4)


def test_quantum_feature_map_unitarity_and_self_fidelity():
    from elpv_seg.models.quantum.quantum_kernel import quantum_feature_map

    angles = torch.tensor([[0.3, -1.1, 0.7, 2.0], [0.3, -1.1, 0.7, 2.0]], dtype=torch.float32)
    states = quantum_feature_map(angles, n_qubits=4, n_layers=2)
    assert states.shape == (2, 16)
    norms = torch.linalg.vector_norm(states, dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)
    overlap = torch.sum(states[0] * states[1].conj())
    self_fidelity = overlap.real**2 + overlap.imag**2
    assert torch.isclose(self_fidelity, torch.tensor(1.0), atol=1e-5)
