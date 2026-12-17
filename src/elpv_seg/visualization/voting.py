"""Step-by-step weighted voting, Seed/Grow hysteresis, and edge-case visualizations."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from elpv_seg.calibration import CalibrationStats, load_calibrations
from elpv_seg.config import ProjectConfig
from elpv_seg.data import load_image_batch
from elpv_seg.ensemble import resolve_domain_weights, vote_single_image
from elpv_seg.evaluation import pick_representative_samples

logger = logging.getLogger(__name__)


def plot_voting_walkthrough(
    cfg: ProjectConfig,
    out_dir: Path,
    image_ids: list[str] | None = None,
    model_names: list[str] | None = None,
    n_per_group: int = 2,
) -> list[Path]:
    """Visualize Seed/Grow contours, weighted map, kept/dropped regions, and final mask."""
    out_root = cfg.path("outputs_dir")
    calib_file = out_root / "calibration" / "calibration.json"
    if not calib_file.is_file():
        logger.warning("Skipping voting walkthrough (missing %s; run infer first).", calib_file)
        return []

    calibs = load_calibrations(calib_file)
    specs = cfg.enabled_models(model_names)
    dom_weights = {
        ct_k: resolve_domain_weights(specs, cfg.ensemble, cell_type=ct_k)
        for ct_k in ("mono", "poly")
    }
    split_ct = bool(cfg.ensemble.get("calibration", {}).get("split_by_cell_type", True))

    manifest = pd.read_csv(out_root / "splits" / "dataset_manifest.csv")
    if image_ids:
        vis_df = manifest[manifest["image_id"].isin(image_ids)].reset_index(drop=True)
    else:
        vis_df = pick_representative_samples(manifest, n_per_group=n_per_group, seed=cfg.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    ncols = 4
    model_rows = int(np.ceil((1 + len(specs)) / ncols))
    total_rows = model_rows + 1

    for _, row in vis_df.iterrows():
        iid = str(row["image_id"])
        stem = Path(iid).stem
        ct = str(row["cell_type"])
        dom = ct if split_ct else "all"
        raw_img = load_image_batch(cfg, [iid], input_mode="raw")[0]

        cal_maps: dict[str, np.ndarray] = {}
        row_calibs: dict[str, CalibrationStats] = {}
        for spec in specs:
            p = out_root / "heatmaps" / spec.name / f"{stem}.npy"
            if not p.is_file():
                continue
            cal_maps[spec.name] = np.load(p).astype(np.float32)
            row_calibs[spec.name] = calibs[(spec.name, dom)]
        if not cal_maps:
            continue

        w_dom = dom_weights.get(ct, dom_weights["mono"])
        res = vote_single_image(
            calibrated_maps=cal_maps,
            calibrations=row_calibs,
            weights=w_dom,
            is_dead_cell=bool(row["is_dead_cell"]),
            ensemble_cfg=cfg.ensemble,
            output_size=cfg.image_size,
            cell_type=ct,
        )

        fig, axes = plt.subplots(
            total_rows, ncols, figsize=(3.6 * ncols, 3.6 * total_rows), constrained_layout=True
        )
        axes = np.atleast_2d(axes)

        # Top rows: Raw + each model's heatmap with grow (yellow) & seed (red) contours
        axes[0, 0].imshow(raw_img, cmap="gray", vmin=0, vmax=1)
        axes[0, 0].set_title(
            f"Raw ({ct}, p={row['defect_probability']:.2f})", fontsize=9, fontweight="bold"
        )
        for idx, spec in enumerate(specs, start=1):
            r_i, c_i = idx // ncols, idx % ncols
            ax = axes[r_i, c_i]
            if spec.name not in cal_maps:
                ax.axis("off")
                continue
            hm = cal_maps[spec.name]
            c = row_calibs[spec.name]
            ax.imshow(hm, cmap="inferno", vmin=0, vmax=1)
            ax.contour(hm >= c.grow_threshold, levels=[0.5], colors="#facc15", linewidths=1.0)
            ax.contour(hm >= c.seed_threshold, levels=[0.5], colors="#ef4444", linewidths=1.4)
            ax.set_title(
                f"{spec.name} (w={w_dom[spec.name]:.2f})\n"
                f"g={c.grow_threshold:.2f}, s={c.seed_threshold:.2f}",
                fontsize=8.5,
                fontweight="bold",
            )
        for idx in range(1 + len(specs), model_rows * ncols):
            axes[idx // ncols, idx % ncols].axis("off")

        # Bottom row: Weighted Map | Hysteresis Stages | Final Clean Mask | Overlay
        b_row = total_rows - 1
        axes[b_row, 0].imshow(res["weighted_map"], cmap="inferno", vmin=0, vmax=1)
        axes[b_row, 0].set_title("Weighted Map", fontsize=9, fontweight="bold")

        stage = np.zeros_like(res["seed_mask"], dtype=np.int32)
        stage[res["grow_mask"] & ~res["kept_mask"]] = 1  # dropped grow
        stage[res["kept_mask"]] = 2  # kept grow
        stage[res["seed_mask"]] = 3  # seed
        axes[b_row, 1].imshow(raw_img, cmap="gray", vmin=0, vmax=1)
        axes[b_row, 1].imshow(
            np.ma.masked_equal(stage, 0),
            cmap=ListedColormap(["#3b82f6", "#facc15", "#ef4444"]),
            vmin=1,
            vmax=3,
            alpha=0.65,
        )
        axes[b_row, 1].set_title("Hysteresis Stages", fontsize=9, fontweight="bold")

        axes[b_row, 2].imshow(res["final_mask"], cmap="gray", vmin=0, vmax=255)
        axes[b_row, 2].set_title(
            f"Final ({res['status']}, {100*(res['final_mask']>0).mean():.1f}%)",
            fontsize=9,
            fontweight="bold",
        )

        rgb = (np.clip(np.stack([raw_img] * 3, axis=-1), 0, 1) * 255).astype(np.uint8)
        m_u8 = (res["final_mask"] > 0).astype(np.uint8)
        ov = rgb.copy()
        ov[m_u8 > 0] = (0.45 * ov[m_u8 > 0] + 0.55 * np.array([235, 60, 50])).astype(np.uint8)
        cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, (0, 230, 160), 1)
        axes[b_row, 3].imshow(ov)
        axes[b_row, 3].set_title("Pseudo-GT Overlay", fontsize=9, fontweight="bold")

        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])

        handles = [
            Patch(color="#ef4444", label="Seed (high conf)"),
            Patch(color="#facc15", label="Grow kept"),
            Patch(color="#3b82f6", label="Grow dropped"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8.5, frameon=True)
        fig.suptitle(f"Weighted Consensus Walkthrough | {iid}", fontweight="bold")
        out_path = out_dir / f"{stem}_voting.png"
        fig.savefig(out_path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    logger.info("Saved %d voting walkthrough figure(s) to %s", len(saved), out_dir)
    return saved


def plot_edge_cases_summary(cfg: ProjectConfig, out_dir: Path) -> Path | None:
    """Plot notable edge cases (dead cells, fallbacks, missed defects, normal FPs)."""
    out_root = cfg.path("outputs_dir")
    summary_csv = out_root / "pseudo_gt" / "summary.csv"
    if not summary_csv.is_file():
        return None

    df = pd.read_csv(summary_csv)
    buckets = {
        "Dead cell": df[df["is_dead_cell"]].head(3),
        "Fallback": df[df["used_fallback"]].head(3),
        "Missed defect": df[(df["prob_group"] == "defect") & (df["final_area"] == 0)].head(3),
        "Normal FP (>1%)": df[(df["prob_group"] == "normal") & (df["final_area"] > 0.01)].head(3),
    }
    rows = [(label, sub) for label, sub in buckets.items() if not sub.empty]
    if not rows:
        return None

    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 3.2 * len(rows)))
    axes = np.atleast_2d(axes)
    for r_idx, (label, sub) in enumerate(rows):
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(sub):
                ax.axis("off")
                continue
            item = sub.iloc[c_idx]
            iid = str(item["image_id"])
            raw = load_image_batch(cfg, [iid], input_mode="raw")[0]
            mask_p = out_root / "pseudo_gt" / "masks" / f"{Path(iid).stem}.png"
            mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) if mask_p.is_file() else None
            rgb = (np.clip(np.stack([raw] * 3, axis=-1), 0, 1) * 255).astype(np.uint8)
            if mask is not None:
                m_rs = cv2.resize(
                    (mask > 0).astype(np.uint8),
                    (raw.shape[1], raw.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                rgb[m_rs > 0] = (0.45 * rgb[m_rs > 0] + 0.55 * np.array([235, 60, 50])).astype(
                    np.uint8
                )
            ax.imshow(rgb)
            ax.set_title(
                f"[{label}] {iid}\n{item['cell_type']} | area={100*item['final_area']:.1f}%",
                fontsize=8.5,
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "edge_cases_summary.png"
    fig.suptitle("Edge Cases Summary", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path
