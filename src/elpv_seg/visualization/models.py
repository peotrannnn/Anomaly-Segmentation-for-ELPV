"""Per-model internal trace and individual mask visualizations."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from elpv_seg.calibration import load_calibrations
from elpv_seg.config import ProjectConfig
from elpv_seg.data import load_image_batch
from elpv_seg.evaluation import pick_representative_samples
from elpv_seg.models import build_model

logger = logging.getLogger(__name__)


def _resolve_vis_df(
    cfg: ProjectConfig,
    image_ids: list[str] | None,
    n_per_group: int,
) -> pd.DataFrame:
    manifest = pd.read_csv(cfg.path("outputs_dir") / "splits" / "dataset_manifest.csv")
    if image_ids:
        sub = manifest[manifest["image_id"].isin(image_ids)].copy()
        return sub.reset_index(drop=True)
    return pick_representative_samples(manifest, n_per_group=n_per_group, seed=cfg.seed)


def plot_model_masks_grid(
    cfg: ProjectConfig,
    out_dir: Path,
    image_ids: list[str] | None = None,
    model_names: list[str] | None = None,
    n_per_group: int = 2,
) -> list[Path]:
    """Plot each model's heatmap AND individual binary seed mask side-by-side."""
    out_root = cfg.path("outputs_dir")
    calib_file = out_root / "calibration" / "calibration.json"
    if not calib_file.is_file():
        logger.warning("Skipping per-model mask grids (missing %s; run infer first).", calib_file)
        return []

    calibs = load_calibrations(calib_file)
    specs = cfg.enabled_models(model_names)
    vis_df = _resolve_vis_df(cfg, image_ids, n_per_group=n_per_group)
    split_ct = bool(cfg.ensemble.get("calibration", {}).get("split_by_cell_type", True))

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for _, row in vis_df.iterrows():
        iid = str(row["image_id"])
        stem = Path(iid).stem
        ct = str(row["cell_type"])
        dom = ct if split_ct else "all"
        raw_img = load_image_batch(cfg, [iid], input_mode="raw")[0]

        n_m = len(specs)
        ncols = min(4, 1 + n_m)
        pair_rows = int(np.ceil((1 + n_m) / ncols))
        fig, axes = plt.subplots(
            2 * pair_rows,
            ncols,
            figsize=(3.4 * ncols, 3.2 * 2 * pair_rows),
            constrained_layout=True,
        )
        axes = np.atleast_2d(axes)

        axes[0, 0].imshow(raw_img, cmap="gray", vmin=0, vmax=1)
        axes[0, 0].set_title(
            f"Raw ({ct}, p={row['defect_probability']:.2f})", fontsize=9, fontweight="bold"
        )
        axes[1, 0].axis("off")

        for idx, spec in enumerate(specs, start=1):
            r_pair = idx // ncols
            c_idx = idx % ncols
            ax_hm = axes[2 * r_pair, c_idx]
            ax_mk = axes[2 * r_pair + 1, c_idx]
            hm_path = out_root / "heatmaps" / spec.name / f"{stem}.npy"
            if not hm_path.is_file():
                ax_hm.axis("off")
                ax_mk.axis("off")
                continue
            hm = np.load(hm_path).astype(np.float32)
            c_stats = calibs[(spec.name, dom)]
            seed_mask = hm >= c_stats.seed_threshold

            ax_hm.imshow(hm, cmap="inferno", vmin=0, vmax=1)
            ax_hm.set_title(f"{spec.name} heatmap", fontsize=9, fontweight="bold")
            ax_mk.imshow(seed_mask, cmap="gray", vmin=0, vmax=1)
            ax_mk.set_title(f"seed ({100.0 * seed_mask.mean():.1f}%)", fontsize=9)

        for idx in range(1 + n_m, pair_rows * ncols):
            r_pair = idx // ncols
            c_idx = idx % ncols
            axes[2 * r_pair, c_idx].axis("off")
            axes[2 * r_pair + 1, c_idx].axis("off")

        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(f"Per-Model Heatmaps & Masks | {iid}", fontweight="bold")
        out_path = out_dir / f"{stem}_models.png"
        fig.savefig(out_path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def plot_model_internals(
    cfg: ProjectConfig,
    out_dir: Path,
    image_ids: list[str] | None = None,
    model_names: list[str] | None = None,
    n_per_group: int = 1,
) -> list[Path]:
    """Plot internal intermediate steps for explainable models (crack_dark, conv_ae)."""
    out_root = cfg.path("outputs_dir")
    models_root = out_root / "models"
    if not models_root.is_dir():
        return []

    vis_df = _resolve_vis_df(cfg, image_ids, n_per_group=n_per_group)
    if vis_df.empty:
        return []

    specs = {s.name: s for s in cfg.enabled_models(model_names)}
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. crack_dark internal branches
    if "crack_dark" in specs and (models_root / "crack_dark" / "meta.json").is_file():
        spec = specs["crack_dark"]
        model = build_model(spec, device=cfg.device, seed=cfg.seed).load(models_root / "crack_dark")
        for _, row in vis_df.iterrows():
            iid = str(row["image_id"])
            ct = str(row["cell_type"])
            raw = load_image_batch(cfg, [iid], input_mode="raw")[0]
            dom = ct if ct in model.domains else model.domains[0]
            exp = model.explain_domain(dom, raw)

            fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.0), constrained_layout=True)
            axes_flat = axes.ravel()
            panels = [
                (raw, "Raw Input", "gray", (0, 1)),
                (exp["crack_raw"], "Black-Hat (Raw)", "inferno", (None, None)),
                (exp["dark_raw"], "Local Dark (Raw)", "inferno", (None, None)),
                (exp["crack_z"], "Crack - Baseline", "inferno", (0, None)),
                (exp["dark_z"], "Dark - Baseline", "inferno", (0, None)),
                (exp["combined"], "Combined Score", "inferno", (0, None)),
            ]
            for ax, (arr, title, cmap, (vmin, vmax)) in zip(axes_flat, panels):
                ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_title(title, fontsize=9.5, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(f"crack_dark Internal Steps | {iid} ({ct})", fontweight="bold")
            p = out_dir / f"{Path(iid).stem}_crack_dark_steps.png"
            fig.savefig(p, dpi=110, bbox_inches="tight")
            plt.close(fig)
            saved.append(p)

    # 2. conv_ae reconstruction & decomposed error maps
    if "conv_ae" in specs and (models_root / "conv_ae" / "meta.json").is_file():
        spec = specs["conv_ae"]
        model = build_model(spec, device=cfg.device, seed=cfg.seed).load(models_root / "conv_ae")
        for _, row in vis_df.iterrows():
            iid = str(row["image_id"])
            ct = str(row["cell_type"])
            enh = load_image_batch(cfg, [iid], input_mode="enhanced")[0]
            dom = ct if ct in model.domains else model.domains[0]
            exp = model.explain_domain(dom, enh)
            cam = model.gradcam_domain(dom, enh)

            fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.0), constrained_layout=True)
            axes_flat = axes.ravel()
            panels = [
                (enh, "Input (Enhanced)", "gray", (0, 1)),
                (exp["recon"], "AE Reconstruction", "gray", (0, 1)),
                (exp["l1_error"], "L1 Error", "inferno", (0, None)),
                (exp["ssim_error"], "1 - SSIM Error", "inferno", (0, None)),
                (exp["grad_error"], "Sobel Edge Error", "inferno", (0, None)),
            ]
            for ax, (arr, title, cmap, (vmin, vmax)) in zip(axes_flat[:5], panels):
                ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_title(title, fontsize=9.5, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
            axes_flat[5].imshow(enh, cmap="gray", vmin=0, vmax=1)
            axes_flat[5].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes_flat[5].set_title("Encoder Grad-CAM", fontsize=9.5, fontweight="bold")
            axes_flat[5].set_xticks([])
            axes_flat[5].set_yticks([])
            fig.suptitle(f"conv_ae Reconstruction Steps | {iid} ({ct})", fontweight="bold")
            p = out_dir / f"{Path(iid).stem}_conv_ae_steps.png"
            fig.savefig(p, dpi=110, bbox_inches="tight")
            plt.close(fig)
            saved.append(p)

    # 3. gan_ae reconstruction, discriminator feature error & Grad-CAM
    if "gan_ae" in specs and (models_root / "gan_ae" / "meta.json").is_file():
        spec = specs["gan_ae"]
        model = build_model(spec, device=cfg.device, seed=cfg.seed).load(models_root / "gan_ae")
        for _, row in vis_df.iterrows():
            iid = str(row["image_id"])
            ct = str(row["cell_type"])
            enh = load_image_batch(cfg, [iid], input_mode="enhanced")[0]
            dom = ct if ct in model.domains else model.domains[0]
            exp = model.explain_domain(dom, enh)
            cam = model.gradcam_domain(dom, enh)

            fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.0), constrained_layout=True)
            axes_flat = axes.ravel()
            panels = [
                (enh, "Input (Enhanced)", "gray", (0, 1)),
                (exp["recon"], "GAN Reconstruction", "gray", (0, 1)),
                (exp["rec_error"], "L1+SSIM Error", "inferno", (0, None)),
                (exp["feat_error"], "Disc Feature Error", "inferno", (0, None)),
            ]
            for ax, (arr, title, cmap, (vmin, vmax)) in zip(axes_flat[:4], panels):
                ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_title(title, fontsize=9.5, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
            axes_flat[4].imshow(enh, cmap="gray", vmin=0, vmax=1)
            axes_flat[4].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes_flat[4].set_title("GAN Grad-CAM", fontsize=9.5, fontweight="bold")
            axes_flat[4].set_xticks([])
            axes_flat[4].set_yticks([])
            axes_flat[5].axis("off")
            fig.suptitle(f"gan_ae Steps & Grad-CAM | {iid} ({ct})", fontweight="bold")
            p = out_dir / f"{Path(iid).stem}_gan_ae_steps.png"
            fig.savefig(p, dpi=110, bbox_inches="tight")
            plt.close(fig)
            saved.append(p)

    logger.info("Saved %d model internal figure(s) to %s", len(saved), out_dir)
    return saved
