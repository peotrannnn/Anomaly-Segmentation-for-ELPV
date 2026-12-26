"""Training entry point for Domain-Split Stage 4 Supervised Attention U-Net (mono & poly)."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from elpv_seg.supervised.dataset import (
    ELPVSupervisedDataset,
    create_stratified_splits,
    load_and_filter_metadata,
)
from elpv_seg.supervised.losses import MultiTaskSegLoss
from elpv_seg.supervised.model import AttentionUNet, count_parameters


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducible splits, augmentation, and initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_cfg: str) -> torch.device:
    """Resolve training device from YAML string ('auto', 'cuda', 'cpu')."""
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Read YAML configuration file into dictionary."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_domain_config(cfg: dict[str, Any], domain: str) -> dict[str, Any]:
    """Merge base config with domain-specific overrides ('mono' or 'poly')."""
    merged = copy.deepcopy(cfg)
    domain_ov = cfg.get("domains", {}).get(domain, {})
    for section, values in domain_ov.items():
        if isinstance(values, dict) and section in merged and isinstance(merged[section], dict):
            merged[section].update(values)
        else:
            merged[section] = values
    return merged


@torch.no_grad()
def evaluate_epoch(
    model: AttentionUNet,
    loader: DataLoader,
    criterion: MultiTaskSegLoss,
    device: torch.device,
    threshold: float = 0.50,
    use_amp: bool = False,
    fp_penalty: float = 1.5,
) -> dict[str, float]:
    """Compute validation loss, pixel Dice/IoU, normal FP rate, and image-level AUROC."""
    model.eval()
    loss_sum = 0.0
    bce_sum = 0.0
    dice_loss_sum = 0.0
    cls_loss_sum = 0.0
    n_batches = 0

    defect_dices: list[float] = []
    defect_ious: list[float] = []
    normal_fp_areas: list[float] = []
    y_true_img: list[float] = []
    y_score_cls: list[float] = []
    y_score_mask: list[float] = []

    for imgs, masks, probs, metas in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)
        probs = probs.to(device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            out = model(imgs)
            seg_logits = out["seg_logits"]
            cls_logits = out.get("cls_logits")
            losses = criterion(seg_logits, masks, cls_logits, probs)

        loss_sum += float(losses["total"].item())
        bce_sum += float(losses["seg_bce"].item())
        dice_loss_sum += float(losses["seg_dice"].item())
        cls_loss_sum += float(losses["cls_loss"].item())
        n_batches += 1

        seg_prob = torch.sigmoid(seg_logits).cpu().numpy()
        seg_pred = (seg_prob >= threshold).astype(np.float32)
        gt_np = masks.cpu().numpy()
        prob_np = probs.squeeze(1).cpu().numpy()
        cls_prob = torch.sigmoid(cls_logits).squeeze(1).cpu().numpy() if cls_logits is not None else None

        groups = metas["prob_group"]
        for i in range(len(imgs)):
            gt_i = gt_np[i, 0]
            pr_i = seg_pred[i, 0]
            sp_i = seg_prob[i, 0]
            y_true_img.append(1.0 if float(prob_np[i]) >= 0.5 else 0.0)

            flat = sp_i.ravel()
            k = max(1, int(0.01 * len(flat)))
            top1_mean = float(np.mean(np.partition(flat, -k)[-k:]))
            y_score_mask.append(top1_mean)
            y_score_cls.append(float(cls_prob[i]) if cls_prob is not None else top1_mean)

            if groups[i] == "defect":
                inter = float((pr_i * gt_i).sum())
                union = float(((pr_i + gt_i) > 0).sum())
                denom = float(pr_i.sum() + gt_i.sum())
                defect_dices.append((2.0 * inter / denom) if denom > 0 else 1.0)
                defect_ious.append((inter / union) if union > 0 else 1.0)
            elif groups[i] == "normal":
                normal_fp_areas.append(float(pr_i.mean()))

    y_true_arr = np.array(y_true_img)
    has_both = len(np.unique(y_true_arr)) > 1
    auroc_cls = float(roc_auc_score(y_true_arr, y_score_cls)) if has_both else 0.0
    auroc_mask = float(roc_auc_score(y_true_arr, y_score_mask)) if has_both else 0.0

    defect_dice_mean = float(np.mean(defect_dices)) if defect_dices else 0.0
    defect_iou_mean = float(np.mean(defect_ious)) if defect_ious else 0.0
    normal_fp_mean = float(np.mean(normal_fp_areas)) if normal_fp_areas else 0.0
    combined = 0.55 * defect_dice_mean + 0.45 * max(auroc_cls, auroc_mask) - fp_penalty * normal_fp_mean

    return {
        "loss": loss_sum / max(n_batches, 1),
        "seg_bce": bce_sum / max(n_batches, 1),
        "seg_dice_loss": dice_loss_sum / max(n_batches, 1),
        "cls_loss": cls_loss_sum / max(n_batches, 1),
        "defect_dice": defect_dice_mean,
        "defect_iou": defect_iou_mean,
        "normal_fp_area": normal_fp_mean,
        "auroc_cls": auroc_cls,
        "auroc_mask": auroc_mask,
        "combined_score": combined,
    }


@torch.no_grad()
def tune_threshold_on_val(
    model: AttentionUNet,
    loader: DataLoader,
    device: torch.device,
    grid: list[float],
    fp_penalty: float = 2.0,
) -> tuple[float, list[dict[str, float]]]:
    """Sweep probability thresholds on validation set to maximize (defect_dice - penalty * normal_fp_area)."""
    model.eval()
    cached = []
    for imgs, masks, _, metas in loader:
        seg_prob = torch.sigmoid(model(imgs.to(device))["seg_logits"]).cpu().numpy()
        gt_np = masks.numpy()
        groups = metas["prob_group"]
        for i in range(len(imgs)):
            cached.append((seg_prob[i, 0], gt_np[i, 0], str(groups[i])))

    results = []
    best_thr = 0.50
    best_score = -float("inf")
    for thr in grid:
        dices, fp_areas = [], []
        for sp, gt, grp in cached:
            pr = (sp >= thr).astype(np.float32)
            if grp == "defect":
                denom = float(pr.sum() + gt.sum())
                dices.append((2.0 * float((pr * gt).sum()) / denom) if denom > 0 else 1.0)
            elif grp == "normal":
                fp_areas.append(float(pr.mean()))
        mean_dice = float(np.mean(dices)) if dices else 0.0
        mean_fp = float(np.mean(fp_areas)) if fp_areas else 0.0
        score = mean_dice - fp_penalty * mean_fp
        results.append(
            {
                "threshold": round(float(thr), 2),
                "val_defect_dice": round(mean_dice, 4),
                "val_normal_fp_area": round(mean_fp, 5),
                "score": round(score, 4),
            }
        )
        if score > best_score:
            best_score = score
            best_thr = float(thr)

    return best_thr, results


def save_training_curves(log_df: pd.DataFrame, save_path: Path, title_suffix: str = "") -> None:
    """Plot loss, Dice/IoU, AUROC, and normal false-positive area across epochs."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].plot(log_df["epoch"], log_df["train_loss"], label="Train Loss", linewidth=2)
    axes[0, 0].plot(log_df["epoch"], log_df["val_loss"], label="Val Loss", linewidth=2)
    axes[0, 0].set_title("Total Loss", fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(log_df["epoch"], log_df["val_defect_dice"], label="Val Defect Dice", linewidth=2)
    axes[0, 1].plot(log_df["epoch"], log_df["val_defect_iou"], label="Val Defect IoU", linewidth=2)
    axes[0, 1].set_title("Validation Segmentation Quality (Defect Only)", fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylim(0, 1.0)
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(log_df["epoch"], log_df["val_auroc_cls"], label="Multi-Task Head AUROC", linewidth=2)
    axes[1, 0].plot(log_df["epoch"], log_df["val_auroc_mask"], label="Mask Top-1% AUROC", linewidth=2)
    axes[1, 0].set_title("Validation Image-Level AUROC (True ELPV Labels)", fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylim(0.5, 1.02)
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(log_df["epoch"], log_df["val_normal_fp_area"] * 100.0, color="#ef4444", linewidth=2)
    axes[1, 1].set_title("Validation Normal False-Positive Area (%)", fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Mean % Area")
    axes[1, 1].grid(alpha=0.3)

    plt.suptitle(f"Attention U-Net (Multi-Task) Training Curves{title_suffix}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def train_domain(
    domain: str,
    domain_cfg: dict[str, Any],
    splits_df: pd.DataFrame,
    domain_dir: Path,
    device: torch.device,
    filter_stats: dict[str, int],
) -> dict[str, Any]:
    """Train one Attention U-Net model for a specific domain ('mono', 'poly', or 'all')."""
    seed = int(domain_cfg["experiment"].get("seed", 42))
    set_seed(seed)
    domain_dir.mkdir(parents=True, exist_ok=True)

    sub_df = splits_df if domain == "all" else splits_df[splits_df["cell_type"] == domain]
    train_df = sub_df[sub_df["split"] == "train"]
    val_df = sub_df[sub_df["split"] == "val"]
    test_df = sub_df[sub_df["split"] == "test"]

    print(f"\n{'=' * 72}")
    print(f"Training Domain: [{domain.upper()}] | Device: {device} | Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(
        f"Params: dropout={domain_cfg['model']['dropout']}, pos_weight={domain_cfg['loss']['bce_pos_weight']}, "
        f"lr={domain_cfg['training']['lr']}, epochs={domain_cfg['training']['epochs']}, patience={domain_cfg['training']['early_stop_patience']}"
    )
    print(f"{'=' * 72}")

    train_ds = ELPVSupervisedDataset(train_df, domain_cfg["data"], domain_cfg["augmentation"], is_train=True)
    val_ds = ELPVSupervisedDataset(val_df, domain_cfg["data"], is_train=False)

    t_cfg = domain_cfg["training"]
    batch_size = int(t_cfg.get("batch_size", 16))
    num_workers = int(t_cfg.get("num_workers", 0))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    m_cfg = domain_cfg["model"]
    in_channels = 2 if domain_cfg["data"].get("use_cell_type_channel", False) else 1
    model = AttentionUNet(
        in_channels=in_channels,
        out_channels=1,
        base_channels=int(m_cfg.get("base_channels", 32)),
        dropout=float(m_cfg.get("dropout", 0.15)),
        use_multitask=bool(m_cfg.get("use_multitask", True)),
    ).to(device)
    n_params = count_parameters(model)

    l_cfg = domain_cfg["loss"]
    criterion = MultiTaskSegLoss(
        bce_weight=float(l_cfg.get("bce_weight", 0.5)),
        dice_weight=float(l_cfg.get("dice_weight", 0.5)),
        bce_pos_weight=float(l_cfg.get("bce_pos_weight", 1.5)),
        multitask_cls_weight=float(l_cfg.get("multitask_cls_weight", 0.25)) if m_cfg.get("use_multitask", True) else 0.0,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg.get("lr", 1e-3)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(t_cfg.get("epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=float(t_cfg.get("min_lr", 1e-5)),
    )

    use_amp = bool(t_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    patience = int(t_cfg.get("early_stop_patience", 12))
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))
    best_metric_name = str(t_cfg.get("best_metric", "combined"))
    fp_penalty = float(t_cfg.get("normal_fp_penalty", 1.5))
    eval_thr = float(domain_cfg["evaluation"].get("threshold", 0.50))

    best_score = -float("inf") if best_metric_name != "val_loss" else float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = tr_bce = tr_dice = tr_cls = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"[{domain}] Epoch {epoch:02d}/{epochs}", leave=False)
        for imgs, masks, probs, _ in pbar:
            imgs = imgs.to(device)
            masks = masks.to(device)
            probs = probs.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(imgs)
                losses = criterion(out["seg_logits"], masks, out.get("cls_logits"), probs)
                loss = losses["total"]

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += float(loss.item())
            tr_bce += float(losses["seg_bce"].item())
            tr_dice += float(losses["seg_dice"].item())
            tr_cls += float(losses["cls_loss"].item())
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        val_m = evaluate_epoch(model, val_loader, criterion, device, threshold=eval_thr, use_amp=use_amp, fp_penalty=fp_penalty)

        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "lr": round(lr_now, 7),
            "train_loss": round(tr_loss / max(n_batches, 1), 5),
            "train_bce": round(tr_bce / max(n_batches, 1), 5),
            "train_dice_loss": round(tr_dice / max(n_batches, 1), 5),
            "train_cls_loss": round(tr_cls / max(n_batches, 1), 5),
            "val_loss": round(val_m["loss"], 5),
            "val_bce": round(val_m["seg_bce"], 5),
            "val_dice_loss": round(val_m["seg_dice_loss"], 5),
            "val_cls_loss": round(val_m["cls_loss"], 5),
            "val_defect_dice": round(val_m["defect_dice"], 5),
            "val_defect_iou": round(val_m["defect_iou"], 5),
            "val_normal_fp_area": round(val_m["normal_fp_area"], 6),
            "val_auroc_cls": round(val_m["auroc_cls"], 5),
            "val_auroc_mask": round(val_m["auroc_mask"], 5),
            "val_combined": round(val_m["combined_score"], 5),
        }
        history.append(row)

        if best_metric_name == "val_loss":
            improved = val_m["loss"] < best_score
            current_val = val_m["loss"]
        elif best_metric_name == "defect_dice":
            improved = val_m["defect_dice"] > best_score
            current_val = val_m["defect_dice"]
        else:
            improved = val_m["combined_score"] > best_score
            current_val = val_m["combined_score"]

        tag = ""
        if improved:
            best_score = current_val
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "domain": domain,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": domain_cfg,
                    "val_metrics": val_m,
                    "n_params": n_params,
                },
                domain_dir / "best.pt",
            )
            tag = " [BEST]"
        else:
            epochs_no_improve += 1

        print(
            f"[{domain}] Ep {epoch:02d}/{epochs} | "
            f"tr={row['train_loss']:.4f} | val={row['val_loss']:.4f} | "
            f"dice={row['val_defect_dice']:.4f} | iou={row['val_defect_iou']:.4f} | "
            f"auroc={row['val_auroc_cls']:.4f}/{row['val_auroc_mask']:.4f} | "
            f"norm_fp={row['val_normal_fp_area']*100:.2f}%{tag}"
        )

        if epochs_no_improve >= patience:
            print(f"[{domain} EarlyStopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.")
            break

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    torch.save({"domain": domain, "epoch": history[-1]["epoch"], "model_state_dict": model.state_dict(), "config": domain_cfg}, domain_dir / "last.pt")

    log_df = pd.DataFrame(history)
    log_df.to_csv(domain_dir / "training_log.csv", index=False)
    save_training_curves(log_df, domain_dir / "training_curves.png", title_suffix=f" ({domain.upper()})")

    # Auto-tune best threshold on validation set using best checkpoint
    best_thr = eval_thr
    thr_table: list[dict[str, float]] = []
    if domain_cfg["evaluation"].get("auto_tune_threshold", True):
        best_payload = torch.load(domain_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_payload["model_state_dict"])
        grid = [float(x) for x in domain_cfg["evaluation"].get("threshold_grid", [0.4, 0.5, 0.6, 0.7])]
        thr_pen = float(domain_cfg["evaluation"].get("threshold_fp_penalty", 2.0))
        best_thr, thr_table = tune_threshold_on_val(model, val_loader, device, grid=grid, fp_penalty=thr_pen)
        pd.DataFrame(thr_table).to_csv(domain_dir / "val_threshold_sweep.csv", index=False)
        best_payload["best_threshold"] = best_thr
        torch.save(best_payload, domain_dir / "best.pt")
        print(f"[{domain}] Optimal val threshold: {best_thr:.2f}")

    summary = {
        "domain": domain,
        "experiment_name": domain_cfg["experiment"]["name"],
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "n_params": n_params,
        "epochs_ran": int(len(history)),
        "best_epoch": best_epoch,
        "best_metric_name": best_metric_name,
        "best_metric_value": round(float(best_score), 5),
        "best_threshold": best_thr,
        "train_time_min": round(elapsed_min, 2),
        "dropout": float(domain_cfg["model"]["dropout"]),
        "bce_pos_weight": float(domain_cfg["loss"]["bce_pos_weight"]),
        "lr": float(domain_cfg["training"]["lr"]),
        "split_sizes": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "best_pt_size_mb": round((domain_dir / "best.pt").stat().st_size / (1024 * 1024), 2),
    }
    with open(domain_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Done:{domain}] {elapsed_min:.2f} min | Best ep={best_epoch} | Best thr={best_thr:.2f} | {domain_dir / 'best.pt'}")
    return summary


def train(config_path: Path, overrides: dict[str, Any] | None = None) -> Path:
    """Train domain-split Attention U-Net models from YAML config and save artifacts."""
    cfg = load_yaml_config(config_path)
    if overrides:
        if overrides.get("epochs") is not None:
            cfg["training"]["epochs"] = int(overrides["epochs"])
        if overrides.get("batch_size") is not None:
            cfg["training"]["batch_size"] = int(overrides["batch_size"])
        if overrides.get("lr") is not None:
            cfg["training"]["lr"] = float(overrides["lr"])
        if overrides.get("save_dir") is not None:
            cfg["experiment"]["output_dir"] = str(overrides["save_dir"])

    seed = int(cfg["experiment"].get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(cfg["experiment"].get("device", "auto")))

    output_dir = Path(cfg["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    filtered_df, filter_stats = load_and_filter_metadata(cfg["data"])
    splits_path = output_dir / "splits.csv"
    splits_df = create_stratified_splits(filtered_df, cfg["data"], seed=seed, save_path=splits_path)

    split_by_ct = bool(cfg["experiment"].get("split_by_cell_type", True))
    if overrides and overrides.get("domain"):
        domains_to_run = [str(overrides["domain"])]
    elif split_by_ct:
        domains_to_run = ["mono", "poly"]
    else:
        domains_to_run = ["all"]

    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Filter Stats: {filter_stats}")
    print(f"Domains to train: {domains_to_run}")

    summaries: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    for dom in domains_to_run:
        dom_cfg = get_domain_config(cfg, dom) if dom != "all" else copy.deepcopy(cfg)
        dom_dir = output_dir if dom == "all" else (output_dir / dom)
        s = train_domain(dom, dom_cfg, splits_df, dom_dir, device, filter_stats)
        summaries[dom] = s
        thresholds[dom] = float(s["best_threshold"])

    # Merge with existing thresholds/summary if running a single domain override
    thr_file = output_dir / "thresholds.json"
    if thr_file.is_file():
        old_thr = json.loads(thr_file.read_text(encoding="utf-8"))
        old_thr.update(thresholds)
        thresholds = old_thr
    with open(thr_file, "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    sum_file = output_dir / "training_summary.json"
    merged_summary = {
        "experiment_name": cfg["experiment"]["name"],
        "split_by_cell_type": split_by_ct,
        "filter_stats": filter_stats,
        "domains": summaries,
    }
    if sum_file.is_file() and overrides and overrides.get("domain"):
        old_sum = json.loads(sum_file.read_text(encoding="utf-8"))
        if "domains" in old_sum:
            old_sum["domains"].update(summaries)
            merged_summary = old_sum
    with open(sum_file, "w", encoding="utf-8") as f:
        json.dump(merged_summary, f, indent=2)

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Domain-Split Stage 4 Attention U-Net on ELPV Pseudo-GT.")
    parser.add_argument("--config", type=Path, default=Path("configs/supervised/attention_unet.yaml"))
    parser.add_argument("--domain", type=str, choices=["mono", "poly", "all"], default=None, help="Train only one domain.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional base override for number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Optional base override for learning rate.")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional override for output directory.")
    args = parser.parse_args()

    train(
        args.config,
        overrides={
            "domain": args.domain,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "save_dir": args.save_dir,
        },
    )


if __name__ == "__main__":
    main()
