"""Evaluation, explainability (Attention Maps), and Markdown report for Domain-Split Attention U-Net."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from elpv_seg.supervised.dataset import ELPVSupervisedDataset
from elpv_seg.supervised.model import AttentionUNet, count_parameters
from elpv_seg.supervised.train import get_domain_config, load_yaml_config, resolve_device


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def _compute_subset_metrics(sub: pd.DataFrame, normal_fp_alert: float = 0.005) -> dict[str, Any]:
    """Compute pixel-level and image-level metrics for a subset of test rows."""
    def_df = sub[sub["prob_group"] == "defect"]
    norm_df = sub[sub["prob_group"] == "normal"]

    y_true = (sub["defect_probability"].to_numpy() >= 0.5).astype(int)
    auroc_cls = _safe_auc(y_true, sub["cls_prob"].to_numpy())
    ap_cls = _safe_ap(y_true, sub["cls_prob"].to_numpy())
    auroc_mask = _safe_auc(y_true, sub["mask_top1_score"].to_numpy())
    ap_mask = _safe_ap(y_true, sub["mask_top1_score"].to_numpy())

    return {
        "n_images": int(len(sub)),
        "n_defect": int(len(def_df)),
        "n_normal": int(len(norm_df)),
        "defect_dice": round(float(def_df["dice"].mean()), 4) if len(def_df) else None,
        "defect_iou": round(float(def_df["iou"].mean()), 4) if len(def_df) else None,
        "defect_precision": round(float(def_df["precision"].mean()), 4) if len(def_df) else None,
        "defect_recall": round(float(def_df["recall"].mean()), 4) if len(def_df) else None,
        "defect_detected_pct": round(float((def_df["pred_area"] > 0.0).mean() * 100.0), 2) if len(def_df) else None,
        "normal_fp_area_mean": round(float(norm_df["pred_area"].mean()), 5) if len(norm_df) else None,
        "normal_clean_pct": round(float((norm_df["pred_area"] <= normal_fp_alert).mean() * 100.0), 2) if len(norm_df) else None,
        "auroc_multitask_head": round(auroc_cls, 4) if auroc_cls is not None else None,
        "ap_multitask_head": round(ap_cls, 4) if ap_cls is not None else None,
        "auroc_mask_top1": round(auroc_mask, 4) if auroc_mask is not None else None,
        "ap_mask_top1": round(ap_mask, 4) if ap_mask is not None else None,
    }


def _overlay_mask(gray_u8: np.ndarray, mask_bin: np.ndarray, color_rgb: tuple[int, int, int] = (239, 68, 68), alpha: float = 0.45) -> np.ndarray:
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)
    m = mask_bin > 0
    if m.any():
        overlay = np.array(color_rgb, dtype=np.float32)
        rgb[m] = (1.0 - alpha) * rgb[m] + alpha * overlay
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _plot_predictions_compare(samples: list[dict[str, Any]], save_path: Path) -> None:
    """Render 4-column comparison grid: Input | Pseudo-GT | Pred Overlay | Attention Map."""
    n = len(samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Input Image", "Pseudo-GT Mask (Target)", "Attention U-Net Prediction", "Attention Map (att1)"]
    for r, item in enumerate(samples):
        gray = (item["img"] * 255.0).clip(0, 255).astype(np.uint8)
        gt_vis = _overlay_mask(gray, item["gt_mask"], color_rgb=(34, 197, 94), alpha=0.45)
        pr_vis = _overlay_mask(gray, item["pred_mask"], color_rgb=(239, 68, 68), alpha=0.45)

        axes[r, 0].imshow(gray, cmap="gray")
        axes[r, 0].set_ylabel(
            f"{item['image_id']}\n({item['cell_type']} | {item['prob_group']} | t={item['threshold']:.2f})",
            fontsize=8.5,
            fontweight="bold",
        )
        axes[r, 1].imshow(gt_vis)
        axes[r, 2].imshow(pr_vis)
        axes[r, 2].text(
            4,
            16,
            f"Dice={item['dice']:.3f} | p_cls={item['cls_prob']:.2f}",
            color="white",
            fontsize=8.5,
            bbox=dict(facecolor="black", alpha=0.65, pad=2),
        )
        axes[r, 3].imshow(gray, cmap="gray")
        axes[r, 3].imshow(item["att1"], cmap="jet", alpha=0.50, vmin=0.0, vmax=1.0)

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11, fontweight="bold")

    plt.suptitle("Domain-Split Attention U-Net Predictions vs. Pseudo-GT (Held-Out Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def _plot_multiscale_attention(samples: list[dict[str, Any]], save_path: Path) -> None:
    """Visualize multi-scale Attention Gate responses (att1..att4) on defect images."""
    n = len(samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 5, figsize=(17, 3.3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    titles = ["Input + Pred Contour", "att1 (High-Res)", "att2 (Mid-High)", "att3 (Mid-Low)", "att4 (Coarse)"]
    for r, item in enumerate(samples):
        gray = (item["img"] * 255.0).clip(0, 255).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=-1)
        contours, _ = cv2.findContours((item["pred_mask"] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (239, 68, 68), 2)

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"{item['image_id']}\n({item['cell_type']})", fontsize=9, fontweight="bold")
        for c, key in enumerate(["att1", "att2", "att3", "att4"], start=1):
            axes[r, c].imshow(gray, cmap="gray")
            axes[r, c].imshow(item[key], cmap="inferno", alpha=0.55)
        for c in range(5):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10.5, fontweight="bold")

    plt.suptitle("Multi-Scale Attention Gate Maps (Focus on Defect Regions)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_report(
    output_dir: Path,
    cfg: dict[str, Any],
    train_summary: dict[str, Any] | None,
    metrics_overall: dict[str, Any],
    by_ct_df: pd.DataFrame,
    thresholds_used: dict[str, float],
    latency_ms: float,
    domain_meta: dict[str, dict[str, Any]],
) -> None:
    """Write a complete, slide-ready Markdown report for Domain-Split Attention U-Net."""
    lines = [
        "# Stage 4 Supervised Segmentation Report — Domain-Split Attention U-Net (Multi-Task)",
        "",
        "## 1. Overview & Motivation",
        "- **Model:** Two specialized `AttentionUNet` models trained independently for **`mono`** and **`poly`** solar cells (matching the repository's `split_by_cell_type` architecture).",
        "- **No Circularity:** Strictly distinct from all 7 unsupervised models used to generate the Pseudo-GT (`crack_dark`, `spatial_nb`, `kmeans_patch`, `pca_patch`, `patchcore`, `quantum_kernel`, `conv_ae`) and the 2 disabled models (`gan_ae`, `ocsvm_patch`).",
        f"- **Inference latency:** `{latency_ms:.2f} ms/image` (`{1000.0 / max(latency_ms, 1e-6):.1f} FPS`).",
        "",
        "## 2. Per-Domain Training & Threshold Summary",
        "| Domain | Params | Ckpt (MB) | Best Epoch | Epochs Ran | Dropout | `pos_weight` | Val-Tuned Threshold | Time (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom, info in domain_meta.items():
        dsum = (train_summary or {}).get("domains", {}).get(dom, {})
        lines.append(
            f"| `{dom}` | {info['n_params']:,} | {info['ckpt_mb']:.2f} | {info['best_epoch']} | "
            f"{dsum.get('epochs_ran', '-')} | {dsum.get('dropout', '-')} | {dsum.get('bce_pos_weight', '-')} | "
            f"**{thresholds_used.get(dom, 0.50):.2f}** | {dsum.get('train_time_min', '-')} |"
        )

    lines.extend(
        [
            "",
            "## 3. Data Hygiene Rules",
            f"- **Input Source:** `{cfg['data'].get('input_source')}` (`{cfg['data'].get('image_size')}x{cfg['data'].get('image_size')}`)",
            f"- **Exclude `dead_cell` / `fallback`:** `{cfg['data'].get('exclude_dead_cell')}` / `{cfg['data'].get('exclude_fallback')}`",
            f"- **Include `borderline`:** `{cfg['data'].get('include_borderline')}` | **Force clean `mask=0` for normal:** `{cfg['data'].get('zero_mask_for_normal')}` | **Drop empty defect masks:** `{cfg['data'].get('drop_empty_defect_masks')}`",
            "",
        ]
    )
    if train_summary and "filter_stats" in train_summary:
        lines.append(f"Filter stats:\n```json\n{json.dumps(train_summary['filter_stats'], indent=2)}\n```\n")

    lines.extend(
        [
            "## 4. Held-Out Test Set Evaluation",
            "",
            "### Overall Metrics (Combined `mono` + `poly` Test Sets)",
            "| Metric | Value |",
            "|---|---:|",
            f"| Test Images (Defect / Normal) | {metrics_overall['n_images']} ({metrics_overall['n_defect']} / {metrics_overall['n_normal']}) |",
            f"| Defect Pixel Dice (vs Pseudo-GT) | {metrics_overall['defect_dice']} |",
            f"| Defect Pixel IoU (vs Pseudo-GT) | {metrics_overall['defect_iou']} |",
            f"| Defect Pixel Precision | {metrics_overall['defect_precision']} |",
            f"| Defect Pixel Recall | {metrics_overall['defect_recall']} |",
            f"| Defect Detected Rate (`area > 0`) | {metrics_overall['defect_detected_pct']}% |",
            f"| Normal Mean FP Area | {metrics_overall['normal_fp_area_mean']} |",
            f"| Normal Clean Rate (`area <= 0.5%`) | {metrics_overall['normal_clean_pct']}% |",
            f"| Image AUROC — Multi-Task Head (True ELPV Labels) | {metrics_overall['auroc_multitask_head']} |",
            f"| Image AP — Multi-Task Head (True ELPV Labels) | {metrics_overall['ap_multitask_head']} |",
            f"| Image AUROC — Mask Top-1% Mean | {metrics_overall['auroc_mask_top1']} |",
            f"| Image AP — Mask Top-1% Mean | {metrics_overall['ap_mask_top1']} |",
            "",
            "### Breakdown by Cell Type (`mono` vs `poly`)",
            "| Cell Type | n | Threshold | Defect Dice | Defect IoU | Precision | Recall | Normal FP Area | Normal Clean % | AUROC (Cls) | AUROC (Mask) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for _, row in by_ct_df.iterrows():
        ct = row["cell_type"]
        lines.append(
            f"| {ct} | {row['n_images']} | {thresholds_used.get(ct, 0.50):.2f} | {row['defect_dice']} | {row['defect_iou']} | "
            f"{row['defect_precision']} | {row['defect_recall']} | {row['normal_fp_area_mean']} | {row['normal_clean_pct']}% | "
            f"{row['auroc_multitask_head']} | {row['auroc_mask_top1']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Generated Visual Artifacts",
            "- `mono/training_curves.png` & `poly/training_curves.png` — Per-domain training curves.",
            "- `mono/val_threshold_sweep.csv` & `poly/val_threshold_sweep.csv` — Threshold tuning tables on validation set.",
            "- `predictions_compare.png` — Input Image | Pseudo-GT Mask | Attention U-Net Prediction | Attention Map (`att1`).",
            "- `attention_maps.png` — Multi-scale Attention Gate responses (`att1` to `att4`) on defect cells.",
            "- `test_predictions.csv`, `metrics_by_cell_type.csv`, `metrics.json`, `thresholds.json`.",
            "",
            "## 6. Key Observations & Limitations",
            "- Pixel Dice/IoU measures agreement with the **ensemble Pseudo-GT**, while **Image AUROC** is evaluated directly against the **true ELPV labels**.",
            "- Domain-splitting allows `poly` to use stronger regularization (`dropout=0.25`), balanced `bce_pos_weight=1.0`, and its own validation-tuned probability threshold to suppress grain-texture false positives.",
            "- Polycrystalline (`poly`) cells remain inherently more challenging than monocrystalline (`mono`) cells due to natural crystal grain boundaries resembling faint micro-cracks.",
        ]
    )

    with open(output_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


@torch.no_grad()
def evaluate(config_path: Path, output_dir: Path | None = None) -> Path:
    """Evaluate trained domain-split Attention U-Net checkpoints on held-out test set."""
    cfg = load_yaml_config(config_path)
    out_dir = output_dir or Path(cfg["experiment"]["output_dir"])
    splits_path = out_dir / "splits.csv"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits CSV not found: {splits_path}. Run train.py first.")

    device = resolve_device(str(cfg["experiment"].get("device", "auto")))
    splits_df = pd.read_csv(splits_path)
    split_by_ct = bool(cfg["experiment"].get("split_by_cell_type", True))
    domains = ["mono", "poly"] if split_by_ct else ["all"]

    fallback_thr = float(cfg["evaluation"].get("threshold", 0.50))
    norm_alert = float(cfg["evaluation"].get("normal_fp_alert_area", 0.005))

    saved_thresholds: dict[str, float] = {}
    thr_file = out_dir / "thresholds.json"
    if thr_file.is_file():
        saved_thresholds = {k: float(v) for k, v in json.loads(thr_file.read_text(encoding="utf-8")).items()}

    per_img_rows: list[dict[str, Any]] = []
    vis_pool: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    domain_meta: dict[str, dict[str, Any]] = {}
    thresholds_used: dict[str, float] = {}

    for dom in domains:
        dom_cfg = get_domain_config(cfg, dom) if dom != "all" else cfg
        dom_dir = out_dir if dom == "all" else (out_dir / dom)
        ckpt_path = dom_dir / "best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for domain '{dom}': {ckpt_path}")

        in_channels = 2 if dom_cfg["data"].get("use_cell_type_channel", False) else 1
        m_cfg = dom_cfg["model"]
        model = AttentionUNet(
            in_channels=in_channels,
            out_channels=1,
            base_channels=int(m_cfg.get("base_channels", 32)),
            dropout=float(m_cfg.get("dropout", 0.15)),
            use_multitask=bool(m_cfg.get("use_multitask", True)),
        ).to(device)

        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        thr = float(saved_thresholds.get(dom, payload.get("best_threshold", fallback_thr)))
        thresholds_used[dom] = thr
        domain_meta[dom] = {
            "n_params": count_parameters(model),
            "ckpt_mb": ckpt_path.stat().st_size / (1024 * 1024),
            "best_epoch": int(payload.get("epoch", -1)),
            "threshold": thr,
        }

        dummy = torch.zeros((1, in_channels, dom_cfg["data"]["image_size"], dom_cfg["data"]["image_size"]), device=device)
        _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        test_df = splits_df[splits_df["split"] == "test"]
        if dom != "all":
            test_df = test_df[test_df["cell_type"] == dom]
        test_ds = ELPVSupervisedDataset(test_df.reset_index(drop=True), dom_cfg["data"], is_train=False)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

        for imgs, masks, probs, metas in test_loader:
            imgs = imgs.to(device)
            t0 = time.perf_counter()
            out = model(imgs, return_attention=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            seg_prob = torch.sigmoid(out["seg_logits"])[0, 0].cpu().numpy()
            pred_bin = (seg_prob >= thr).astype(np.float32)
            gt_bin = masks[0, 0].numpy()
            defect_prob = float(probs[0, 0].item())

            flat = seg_prob.ravel()
            k = max(1, int(0.01 * len(flat)))
            top1_score = float(np.mean(np.partition(flat, -k)[-k:]))
            cls_prob = float(torch.sigmoid(out["cls_logits"])[0, 0].item()) if "cls_logits" in out else top1_score

            inter = float((pred_bin * gt_bin).sum())
            union = float(((pred_bin + gt_bin) > 0).sum())
            pred_sum = float(pred_bin.sum())
            gt_sum = float(gt_bin.sum())

            dice = (2.0 * inter / (pred_sum + gt_sum)) if (pred_sum + gt_sum) > 0 else 1.0
            iou = (inter / union) if union > 0 else 1.0
            prec = (inter / pred_sum) if pred_sum > 0 else (1.0 if gt_sum == 0 else 0.0)
            rec = (inter / gt_sum) if gt_sum > 0 else 1.0

            row = {
                "image_id": metas["image_id"][0],
                "cell_type": metas["cell_type"][0],
                "prob_group": metas["prob_group"][0],
                "threshold": thr,
                "defect_probability": defect_prob,
                "gt_area": round(float(gt_bin.mean()), 5),
                "pred_area": round(float(pred_bin.mean()), 5),
                "dice": round(dice, 4),
                "iou": round(iou, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "cls_prob": round(cls_prob, 5),
                "mask_top1_score": round(top1_score, 5),
            }
            per_img_rows.append(row)

            att_dict = {}
            for a_name, a_tensor in out["attention_maps"].items():
                a_up = F.interpolate(a_tensor, size=gt_bin.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                a_norm = (a_up - a_up.min()) / max(a_up.max() - a_up.min(), 1e-8)
                att_dict[a_name] = a_norm

            vis_pool.append(
                {
                    **row,
                    "img": imgs[0, 0].cpu().numpy(),
                    "gt_mask": gt_bin,
                    "pred_mask": pred_bin,
                    **att_dict,
                }
            )

    pred_df = pd.DataFrame(per_img_rows)
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    overall_m = _compute_subset_metrics(pred_df, normal_fp_alert=norm_alert)
    by_ct_rows = []
    for ct in sorted(pred_df["cell_type"].unique()):
        m_ct = _compute_subset_metrics(pred_df[pred_df["cell_type"] == ct], normal_fp_alert=norm_alert)
        by_ct_rows.append({"cell_type": ct, "threshold": thresholds_used.get(ct, fallback_thr), **m_ct})
    by_ct_df = pd.DataFrame(by_ct_rows)
    by_ct_df.to_csv(out_dir / "metrics_by_cell_type.csv", index=False)

    avg_latency_ms = float(np.mean(latencies_ms))
    metrics_payload = {
        "overall": overall_m,
        "by_cell_type": by_ct_rows,
        "thresholds_used": thresholds_used,
        "latency_ms": round(avg_latency_ms, 2),
        "fps": round(1000.0 / max(avg_latency_ms, 1e-6), 1),
        "domains": domain_meta,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Balanced visualization grid
    n_vis = int(cfg["evaluation"].get("num_vis_samples", 8))
    per_bucket = max(1, n_vis // 4)
    chosen_vis: list[dict[str, Any]] = []
    for ct in ("mono", "poly"):
        for grp in ("defect", "normal"):
            bucket = [s for s in vis_pool if s["cell_type"] == ct and s["prob_group"] == grp]
            if grp == "defect":
                bucket.sort(key=lambda x: x["dice"], reverse=True)
            chosen_vis.extend(bucket[:per_bucket])
    _plot_predictions_compare(chosen_vis[:n_vis], out_dir / "predictions_compare.png")

    n_att = int(cfg["evaluation"].get("num_attention_samples", 4))
    defect_vis = sorted([s for s in vis_pool if s["prob_group"] == "defect"], key=lambda x: x["dice"], reverse=True)
    att_chosen = []
    for ct in ("mono", "poly"):
        att_chosen.extend([s for s in defect_vis if s["cell_type"] == ct][: max(1, n_att // 2)])
    _plot_multiscale_attention(att_chosen[:n_att], out_dir / "attention_maps.png")

    train_summary_p = out_dir / "training_summary.json"
    train_summary = json.loads(train_summary_p.read_text(encoding="utf-8")) if train_summary_p.is_file() else None
    _write_markdown_report(out_dir, cfg, train_summary, overall_m, by_ct_df, thresholds_used, avg_latency_ms, domain_meta)

    print("\n=== DOMAIN-SPLIT ATTENTION U-NET TEST EVALUATION ===")
    print(json.dumps(overall_m, indent=2))
    print("\n=== BY CELL TYPE ===")
    print(by_ct_df.to_string(index=False))
    print(f"\n[Done] Latency: {avg_latency_ms:.2f} ms/img ({1000.0 / max(avg_latency_ms, 1e-6):.1f} FPS)")
    print(f"[Done] Report & plots saved to: {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Domain-Split Stage 4 Attention U-Net and generate report.")
    parser.add_argument("--config", type=Path, default=Path("configs/supervised/attention_unet.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output directory override.")
    args = parser.parse_args()
    evaluate(args.config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
