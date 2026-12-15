"""Tests for explain_domain helpers and diagnostic visualization outputs."""

import cv2
import numpy as np
import pandas as pd
import torch

from elpv_seg.calibration import fit_calibration, save_calibrations
from elpv_seg.config import ModelSpec, load_config
from elpv_seg.models import build_model
from elpv_seg.visualization import (
    plot_calibration_diagnostics,
    plot_model_internals,
    plot_model_masks_grid,
    plot_preprocessing_diagnostics,
    plot_voting_walkthrough,
)


def test_crack_dark_and_conv_ae_explain_domain():
    rng = np.random.default_rng(0)
    imgs = rng.uniform(0.6, 0.8, size=(4, 64, 64)).astype(np.float32)
    cts = ["mono", "mono", "poly", "poly"]

    cd = build_model(
        ModelSpec(name="crack_dark", family="classical", params={"crack_scales": [5]}),
        device=torch.device("cpu"),
    )
    cd.fit(imgs, cell_types=cts)
    exp_cd = cd.explain_domain("mono", imgs[0])
    assert set(exp_cd.keys()) == {"crack_raw", "dark_raw", "crack_z", "dark_z", "combined"}
    assert exp_cd["combined"].shape == (64, 64)

    ae = build_model(
        ModelSpec(
            name="conv_ae",
            family="reconstruction",
            params={"base_channels": 8, "latent_channels": 8, "epochs": 1, "batch_size": 2},
        ),
        device=torch.device("cpu"),
    )
    ae.fit(imgs, cell_types=cts)
    exp_ae = ae.explain_domain("mono", imgs[0])
    assert set(exp_ae.keys()) == {"recon", "l1_error", "ssim_error", "grad_error"}
    assert exp_ae["recon"].shape == (64, 64)
    cam = ae.gradcam_domain("mono", imgs[0])
    assert cam.shape == (64, 64)
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6


def test_visualization_stages_end_to_end(tmp_path):
    cfg = load_config()
    raw_dir = tmp_path / "raw" / "images"
    proc_dir = tmp_path / "proc"
    out_dir = tmp_path / "outputs"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    (out_dir / "splits").mkdir(parents=True)
    (out_dir / "heatmaps" / "crack_dark").mkdir(parents=True)

    cfg.base["paths"]["raw_dir"] = str(tmp_path / "raw")
    cfg.base["paths"]["processed_dir"] = str(proc_dir)
    cfg.base["paths"]["outputs_dir"] = str(out_dir)
    cfg.base["project"]["image_size"] = 64

    rows = []
    for idx, ct in enumerate(["mono", "poly"]):
        iid = f"ELPV_{idx:05d}.png"
        arr = np.full((64, 64), 160, dtype=np.uint8)
        cv2.imwrite(str(raw_dir / iid), arr)
        cv2.imwrite(str(proc_dir / iid), arr)
        np.save(
            out_dir / "heatmaps" / "crack_dark" / f"ELPV_{idx:05d}.npy",
            np.zeros((64, 64), np.float16),
        )
        rows.append(
            {
                "image_id": iid,
                "cell_type": ct,
                "defect_probability": 0.0 if idx == 0 else 1.0,
                "prob_group": "normal" if idx == 0 else "defect",
                "is_dead_cell": False,
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "splits" / "dataset_manifest.csv", index=False)

    val_maps = np.random.default_rng(42).uniform(0, 0.2, size=(5, 64, 64)).astype(np.float32)
    calibs = {
        ("crack_dark", "mono"): fit_calibration("crack_dark", "mono", val_maps),
        ("crack_dark", "poly"): fit_calibration("crack_dark", "poly", val_maps),
    }
    save_calibrations(calibs, out_dir / "calibration" / "calibration.json")

    # Fit minimal crack_dark model so plot_model_internals runs too
    cd = build_model(
        ModelSpec(name="crack_dark", family="classical", params={"crack_scales": [5]}),
        device=torch.device("cpu"),
    )
    cd.fit(np.full((4, 64, 64), 0.6, dtype=np.float32), cell_types=["mono", "mono", "poly", "poly"])
    cd.save(out_dir / "models" / "crack_dark")

    vis_dir = out_dir / "visualizations"
    assert len(plot_preprocessing_diagnostics(cfg, vis_dir / "prep", n_per_group=1)) >= 1
    assert len(plot_calibration_diagnostics(cfg, vis_dir / "cal", model_names=["crack_dark"])) == 1
    assert (
        len(plot_model_masks_grid(cfg, vis_dir / "m", model_names=["crack_dark"], n_per_group=1))
        == 2
    )
    assert (
        len(plot_model_internals(cfg, vis_dir / "mi", model_names=["crack_dark"], n_per_group=1))
        == 2
    )
    assert (
        len(plot_voting_walkthrough(cfg, vis_dir / "v", model_names=["crack_dark"], n_per_group=1))
        == 2
    )
