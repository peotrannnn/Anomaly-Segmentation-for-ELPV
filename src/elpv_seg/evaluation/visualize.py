"""Diagnostic visualization panels for per-model heatmaps and weighted consensus."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_consensus_panel(
    image_id: str,
    cell_type: str,
    prob: float,
    raw_image: np.ndarray,
    calibrated_maps: dict[str, np.ndarray],
    ensemble_map: np.ndarray,
    final_mask: np.ndarray,
    weights: dict[str, float],
    out_path: Path,
) -> None:
    """Save a crisp single-row diagnostic panel comparing each model and final mask."""
    n_models = len(calibrated_maps)
    total = 3 + n_models
    ncols = min(4, total)
    nrows = int(np.ceil(total / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    axes_flat[0].imshow(raw_image, cmap="gray", vmin=0, vmax=1)
    axes_flat[0].set_title(f"Raw\n{cell_type} | p={prob:.2f}", fontsize=9, fontweight="bold")

    for idx, (name, hmap) in enumerate(calibrated_maps.items(), start=1):
        axes_flat[idx].imshow(hmap, cmap="inferno", vmin=0, vmax=1)
        w = weights.get(name, 0.0)
        axes_flat[idx].set_title(f"{name} (w={w:.2f})", fontsize=9, fontweight="bold")

    axes_flat[1 + n_models].imshow(ensemble_map, cmap="inferno", vmin=0, vmax=1)
    axes_flat[1 + n_models].set_title("Weighted Map", fontsize=9, fontweight="bold")

    # Overlay final mask contours on raw image
    rgb = np.stack([raw_image] * 3, axis=-1)
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    m_resized = cv2.resize(
        (final_mask > 0).astype(np.uint8),
        (raw_image.shape[1], raw_image.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    overlay = rgb.copy()
    tint = 0.45 * overlay[m_resized > 0] + 0.55 * np.array([235, 60, 50])
    overlay[m_resized > 0] = tint.astype(np.uint8)
    contours, _ = cv2.findContours(m_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (0, 230, 160), 1)
    axes_flat[2 + n_models].imshow(overlay)
    axes_flat[2 + n_models].set_title(
        f"Pseudo-GT ({100.0 * (final_mask > 0).mean():.1f}% area)",
        fontsize=9,
        fontweight="bold",
    )

    for idx, ax in enumerate(axes_flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if idx >= total:
            ax.axis("off")

    fig.suptitle(image_id, fontsize=11, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def pick_representative_samples(
    df: pd.DataFrame,
    n_per_group: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample balanced examples across (cell_type x prob_group)."""
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for (_, _), sub in df.groupby(["cell_type", "prob_group"]):
        k = min(n_per_group, len(sub))
        if k > 0:
            idx = rng.choice(len(sub), size=k, replace=False)
            parts.append(sub.iloc[idx])
    return pd.concat(parts, ignore_index=True) if parts else df.head(0)
