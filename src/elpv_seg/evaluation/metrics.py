"""Evaluation metrics for image-level detection and pixel-level pseudo-GT quality."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute ROC-AUC if both classes are present; otherwise return None."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute Average Precision if both classes are present; otherwise return None."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def compute_pixel_metrics(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
    soft_maps: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute Dice, IoU, precision, recall, and optional pixel AUROC/AP."""
    pred = pred_masks > 0
    gt = gt_masks > 0

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())

    dice = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    # Per-defect-image mean IoU (only images with ground-truth defects)
    def_idx = gt.reshape(len(gt), -1).any(axis=1)
    per_img_ious = []
    for i in np.where(def_idx)[0]:
        inter = np.logical_and(pred[i], gt[i]).sum()
        union = np.logical_or(pred[i], gt[i]).sum()
        per_img_ious.append(float(inter / union) if union > 0 else 0.0)

    # Normal false-positive pixel rate
    norm_idx = ~def_idx
    norm_fp_area = float(pred[norm_idx].mean()) if norm_idx.any() else 0.0

    px_auroc = None
    px_ap = None
    if soft_maps is not None:
        flat_gt = gt.astype(np.uint8).ravel()
        flat_sc = soft_maps.astype(np.float32).ravel()
        # Subsample uniformly if huge to keep CPU evaluation fast
        if len(flat_gt) > 300_000:
            step = max(1, len(flat_gt) // 300_000)
            flat_gt = flat_gt[::step]
            flat_sc = flat_sc[::step]
        px_auroc = safe_auroc(flat_gt, flat_sc)
        px_ap = safe_ap(flat_gt, flat_sc)

    return {
        "pixel_dice": round(float(dice), 4),
        "pixel_iou": round(float(iou), 4),
        "defect_mean_iou": round(float(np.mean(per_img_ious)), 4) if per_img_ious else None,
        "pixel_precision": round(float(precision), 4),
        "pixel_recall": round(float(recall), 4),
        "normal_fp_area": round(norm_fp_area, 5),
        "pixel_auroc": round(px_auroc, 4) if px_auroc is not None else None,
        "pixel_ap": round(px_ap, 4) if px_ap is not None else None,
    }


def compute_image_auroc_table(
    scores_df: pd.DataFrame,
    val_image_ids: set[str],
    model_names: list[str],
    normal_thr: float = 0.05,
    defect_thr: float = 0.95,
) -> dict[str, dict[str, float | None]]:
    """Compute held-out image-level AUROC overall and per cell_type (mono / poly).

    Held-out uses unseen normal validation images (label=0) vs all clear defects (label=1),
    avoiding inflated scores from memorized training normals.
    """
    clear = scores_df[
        (scores_df["defect_probability"] <= normal_thr)
        | (scores_df["defect_probability"] >= defect_thr)
    ].copy()
    clear["y"] = (clear["defect_probability"] >= defect_thr).astype(int)
    held = clear[(clear["y"] == 1) | (clear["image_id"].isin(val_image_ids))].copy()

    results: dict[str, dict[str, float | None]] = {}
    for col_name in [*model_names, "ensemble"]:
        score_col = f"{col_name}_score"
        if score_col not in held.columns:
            continue
        entry: dict[str, float | None] = {
            "heldout_overall": safe_auroc(held["y"].to_numpy(), held[score_col].to_numpy()),
            "full_overall": safe_auroc(clear["y"].to_numpy(), clear[score_col].to_numpy()),
        }
        for ct in ("mono", "poly"):
            sub = held[held["cell_type"] == ct]
            entry[f"heldout_{ct}"] = safe_auroc(
                sub["y"].to_numpy(), sub[score_col].to_numpy()
            )
        results[col_name] = {
            k: (round(v, 4) if v is not None else None) for k, v in entry.items()
        }
    return results
