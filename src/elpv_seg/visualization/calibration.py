"""Calibration curve & score separation visualizations (mono vs poly)."""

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

logger = logging.getLogger(__name__)


def plot_calibration_diagnostics(
    cfg: ProjectConfig,
    out_dir: Path,
    model_names: list[str] | None = None,
) -> list[Path]:
    """Plot per-(model, cell_type) calibration thresholds and score distributions."""
    calib_file = cfg.path("outputs_dir") / "calibration" / "calibration.json"
    if not calib_file.is_file():
        logger.warning("Skipping calibration plots (missing %s; run infer first).", calib_file)
        return []

    calibs = load_calibrations(calib_file)
    specs = cfg.enabled_models(model_names)
    active = [s.name for s in specs]

    scores_csv = cfg.path("outputs_dir") / "pseudo_gt" / "inference_scores.csv"
    scores_df = pd.read_csv(scores_csv) if scores_csv.is_file() else None

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    domains = sorted({ct for (_, ct) in calibs.keys()})
    n_models = len(active)
    if n_models == 0 or not domains:
        return []

    # 1. Calibration mapping curves (wrapped into compact <=3-column grid)
    ncols = min(3, n_models)
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.8 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()
    colors = {"mono": "#2563eb", "poly": "#d97706", "all": "#059669"}

    for idx, name in enumerate(active):
        ax = axes_flat[idx]
        for dom in domains:
            c = calibs.get((name, dom))
            if c is None:
                continue
            span = max(c.hi - c.lo, 1e-4)
            xs = np.linspace(max(0.0, c.lo - 0.25 * span), c.hi + 0.15 * span, 200)
            ys = np.clip((xs - c.lo) / span, 0.0, 1.0)
            col = colors.get(dom, "#4b5563")
            ax.plot(xs, ys, lw=2.2, color=col, label=f"{dom} (lo={c.lo:.3g}, hi={c.hi:.3g})")
            ax.axhline(c.seed_threshold, color=col, ls="--", lw=1.0, alpha=0.8)
            ax.axhline(c.grow_threshold, color=col, ls=":", lw=1.0, alpha=0.8)
        ax.set_title(f"{name} | seed (--), grow (:)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Raw anomaly score")
        ax.set_ylabel("Calibrated [0, 1]")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(alpha=0.25)

    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Per-Domain Calibration Curves (mono vs poly)", fontweight="bold")
    curve_path = out_dir / "calibration_curves.png"
    fig.savefig(curve_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    saved.append(curve_path)

    # 2. Score distributions split into separate figures per cell_type (compact 2x3 grid)
    if scores_df is not None:
        grp_colors = {"normal": "#16a34a", "borderline": "#f59e0b", "defect": "#dc2626"}
        for dom in domains:
            sub_dom = scores_df if dom == "all" else scores_df[scores_df["cell_type"] == dom]
            fig, axes = plt.subplots(
                nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows), constrained_layout=True
            )
            axes_flat = np.atleast_1d(axes).ravel()
            for idx, name in enumerate(active):
                ax = axes_flat[idx]
                col_name = f"{name}_score"
                if col_name not in sub_dom.columns:
                    ax.axis("off")
                    continue
                for grp in ("normal", "borderline", "defect"):
                    vals = sub_dom.loc[sub_dom["prob_group"] == grp, col_name].dropna().to_numpy()
                    if len(vals) > 0:
                        hi_cap = np.percentile(sub_dom[col_name].dropna(), 99)
                        ax.hist(
                            np.clip(vals, 0, hi_cap),
                            bins=30,
                            alpha=0.45,
                            density=True,
                            label=grp,
                            color=grp_colors[grp],
                        )
                ax.set_title(f"{name} ({dom})", fontsize=9.5, fontweight="bold")
                if idx == 0:
                    ax.legend(fontsize=8)
            for idx in range(n_models, len(axes_flat)):
                axes_flat[idx].axis("off")
            fig.suptitle(f"Top-1% Score Distributions ({dom})", fontweight="bold")
            dist_path = out_dir / f"score_distributions_{dom}.png"
            fig.savefig(dist_path, dpi=110, bbox_inches="tight")
            plt.close(fig)
            saved.append(dist_path)

    logger.info("Saved %d calibration diagnostic figure(s) to %s", len(saved), out_dir)
    return saved
