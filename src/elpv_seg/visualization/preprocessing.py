"""Preprocessing stage visualizations (Raw -> Denoise -> CLAHE + histograms)."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from elpv_seg.config import ProjectConfig
from elpv_seg.data import ELPVPreprocessor, load_metadata

logger = logging.getLogger(__name__)


def _pick_ids(
    manifest: pd.DataFrame,
    image_ids: list[str] | None,
    n_per_group: int,
    seed: int,
) -> list[str]:
    if image_ids:
        return list(image_ids)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for (_, _), sub in manifest.groupby(["cell_type", "prob_group"]):
        k = min(max(1, n_per_group), len(sub))
        idx = rng.choice(len(sub), size=k, replace=False)
        chosen.extend(sub.iloc[idx]["image_id"].tolist())
    return chosen


def plot_preprocessing_diagnostics(
    cfg: ProjectConfig,
    out_dir: Path,
    image_ids: list[str] | None = None,
    n_per_group: int = 2,
) -> list[Path]:
    """Generate step-by-step preprocessing comparisons and intensity histograms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_manifest = cfg.path("outputs_dir") / "splits" / "dataset_manifest.csv"
    manifest = pd.read_csv(splits_manifest) if splits_manifest.is_file() else load_metadata(cfg)
    raw_dir = cfg.path("raw_dir") / "images"

    pre_cfg = cfg.base["preprocessing"]
    step_denoise = ELPVPreprocessor(
        denoise_method=str(pre_cfg.get("denoise_method", "median")),
        denoise_kernel=int(pre_cfg.get("denoise_kernel", 3)),
        use_clahe=False,
    )
    step_full = ELPVPreprocessor.from_config(pre_cfg)

    selected = _pick_ids(manifest, image_ids, n_per_group=n_per_group, seed=cfg.seed)
    saved: list[Path] = []

    # 1. Per-image step grid (up to 12 images in one summary figure, or per-group)
    n_show = min(len(selected), 12)
    if n_show > 0:
        fig, axes = plt.subplots(n_show, 4, figsize=(13, 3.0 * n_show))
        axes = np.atleast_2d(axes)
        for row_idx, iid in enumerate(selected[:n_show]):
            raw = cv2.imread(str(raw_dir / iid), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            den = step_denoise(raw)
            cla = step_full(raw)
            diff = np.abs(cla.astype(np.float32) - raw.astype(np.float32))

            row_meta = manifest[manifest["image_id"] == iid]
            ct = str(row_meta["cell_type"].iloc[0]) if not row_meta.empty else "?"
            pr = float(row_meta["defect_probability"].iloc[0]) if not row_meta.empty else -1.0

            axes[row_idx, 0].imshow(raw, cmap="gray", vmin=0, vmax=255)
            axes[row_idx, 0].set_title(f"{iid}\nRaw ({ct}, p={pr:.2f})", fontsize=9)
            axes[row_idx, 1].imshow(den, cmap="gray", vmin=0, vmax=255)
            axes[row_idx, 1].set_title("1. Denoise", fontsize=9)
            axes[row_idx, 2].imshow(cla, cmap="gray", vmin=0, vmax=255)
            axes[row_idx, 2].set_title("2. + Gentle CLAHE", fontsize=9)
            axes[row_idx, 3].imshow(diff, cmap="magma", vmin=0, vmax=40)
            axes[row_idx, 3].set_title("|CLAHE - Raw|", fontsize=9)

            for ax in axes[row_idx]:
                ax.set_xticks([])
                ax.set_yticks([])

        fig.suptitle("ELPV Preprocessing Steps: Raw -> Denoise -> Gentle CLAHE", fontweight="bold")
        fig.tight_layout()
        grid_path = out_dir / "preprocessing_steps.png"
        fig.savefig(grid_path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        saved.append(grid_path)

    # 2. Intensity histogram (Raw vs Preprocessed across sample of up to 300 images)
    sample_df = manifest.sample(n=min(300, len(manifest)), random_state=cfg.seed)
    raw_vals, proc_vals = [], []
    for iid in sample_df["image_id"]:
        raw = cv2.imread(str(raw_dir / iid), cv2.IMREAD_GRAYSCALE)
        if raw is not None:
            raw_vals.append(raw.ravel()[::16])
            proc_vals.append(step_full(raw).ravel()[::16])

    if raw_vals:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.hist(
            np.concatenate(raw_vals),
            bins=64,
            range=(0, 255),
            alpha=0.55,
            density=True,
            label="Raw",
            color="#3b82f6",
        )
        ax.hist(
            np.concatenate(proc_vals),
            bins=64,
            range=(0, 255),
            alpha=0.55,
            density=True,
            label="Preprocessed",
            color="#ef4444",
        )
        ax.set_xlabel("Pixel Intensity [0..255]")
        ax.set_ylabel("Density")
        ax.set_title("Intensity Distribution: Raw vs Preprocessed", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        hist_path = out_dir / "intensity_histogram.png"
        fig.savefig(hist_path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        saved.append(hist_path)

    logger.info("Saved %d preprocessing diagnostic figure(s) to %s", len(saved), out_dir)
    return saved
