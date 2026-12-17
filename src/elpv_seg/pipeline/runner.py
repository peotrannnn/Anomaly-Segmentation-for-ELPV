"""End-to-end pipeline orchestration for prepare, train, infer, vote, and eval."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from elpv_seg.calibration import (
    CalibrationStats,
    fit_calibration,
    load_calibrations,
    save_calibrations,
)
from elpv_seg.config import ModelSpec, ProjectConfig
from elpv_seg.data import load_image_batch, prepare_workspace_data
from elpv_seg.ensemble import resolve_domain_weights, vote_single_image
from elpv_seg.evaluation import (
    compute_image_auroc_table,
    compute_pixel_metrics,
    generate_synthetic_benchmark,
    pick_representative_samples,
    save_consensus_panel,
)
from elpv_seg.models import BaseAnomalyModel, build_model

logger = logging.getLogger(__name__)


def _outputs_paths(cfg: ProjectConfig) -> dict[str, Path]:
    out = cfg.path("outputs_dir")
    return {
        "root": out,
        "splits": out / "splits",
        "models": out / "models",
        "calib_file": out / "calibration" / "calibration.json",
        "heatmaps": out / "heatmaps",
        "masks": out / "pseudo_gt" / "masks",
        "vis": out / "pseudo_gt" / "visualizations",
        "pseudo_gt": out / "pseudo_gt",
        "eval": out / "evaluation",
    }


def _load_splits(cfg: ProjectConfig) -> dict[str, pd.DataFrame]:
    paths = _outputs_paths(cfg)
    req = [
        paths["splits"] / "dataset_manifest.csv",
        paths["splits"] / "normal_train.csv",
        paths["splits"] / "normal_val.csv",
    ]
    if not all(p.is_file() for p in req):
        return prepare_workspace_data(cfg)
    return {
        "manifest": pd.read_csv(req[0]),
        "train": pd.read_csv(req[1]),
        "val": pd.read_csv(req[2]),
    }


def _load_images_by_mode(
    cfg: ProjectConfig,
    df: pd.DataFrame,
    specs: list[ModelSpec],
) -> dict[str, np.ndarray]:
    modes = sorted({s.input_mode for s in specs})
    ids = df["image_id"].tolist()
    return {mode: load_image_batch(cfg, ids, input_mode=mode) for mode in modes}


def run_prepare(cfg: ProjectConfig, force: bool = False) -> dict[str, pd.DataFrame]:
    """Step 1: Verify raw ELPV, preprocess images, detect dead cells, split mono/poly."""
    return prepare_workspace_data(cfg, force=force)


def run_train(
    cfg: ProjectConfig,
    model_names: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Step 2: Train enabled anomaly plugins separately for mono and poly normal cells."""
    specs = cfg.enabled_models(model_names)
    splits = _load_splits(cfg)
    paths = _outputs_paths(cfg)
    train_df, val_df = splits["train"], splits["val"]

    train_cache = _load_images_by_mode(cfg, train_df, specs)
    val_cache = _load_images_by_mode(cfg, val_df, specs)
    train_cts = train_df["cell_type"].tolist()
    val_cts = val_df["cell_type"].tolist()

    report: dict[str, Any] = {
        "device": str(cfg.device),
        "train_images": int(len(train_df)),
        "val_images": int(len(val_df)),
        "models": {},
    }

    for spec in specs:
        model_dir = paths["models"] / spec.name
        meta_file = model_dir / "meta.json"
        if meta_file.is_file() and not force:
            logger.info("Model '%s' already exists -> skipping (--force to retrain).", spec.name)
            report["models"][spec.name] = {"status": "skipped_existing"}
            continue

        t0 = time.perf_counter()
        logger.info(
            "Training [%s] (tier=%s, family=%s, input=%s)...",
            spec.name,
            spec.tier,
            spec.family,
            spec.input_mode,
        )
        model = build_model(spec, device=cfg.device, seed=cfg.seed)
        fit_info = model.fit(
            train_cache[spec.input_mode],
            cell_types=train_cts,
            val_images=val_cache[spec.input_mode],
            val_cell_types=val_cts,
        )
        model.save(model_dir)
        elapsed = time.perf_counter() - t0
        logger.info("Finished [%s] in %.2fs", spec.name, elapsed)
        report["models"][spec.name] = {
            "status": "trained",
            "tier": spec.tier,
            "family": spec.family,
            "seconds": round(elapsed, 2),
            "domains": fit_info,
        }

    paths["models"].mkdir(parents=True, exist_ok=True)
    (paths["models"] / "training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def _load_trained_models(
    cfg: ProjectConfig,
    specs: list[ModelSpec],
) -> dict[str, BaseAnomalyModel]:
    paths = _outputs_paths(cfg)
    loaded: dict[str, BaseAnomalyModel] = {}
    for spec in specs:
        model_dir = paths["models"] / spec.name
        if not (model_dir / "meta.json").is_file():
            raise FileNotFoundError(
                f"Trained model not found for '{spec.name}' at {model_dir}. Run train first."
            )
        model = build_model(spec, device=cfg.device, seed=cfg.seed)
        model.load(model_dir)
        loaded[spec.name] = model
    return loaded


def run_infer_and_calibrate(
    cfg: ProjectConfig,
    model_names: list[str] | None = None,
    chunk_size: int = 256,
) -> tuple[dict[tuple[str, str], CalibrationStats], pd.DataFrame]:
    """Step 3: Calibrate per-(model, cell_type) on normal_val and infer calibrated heatmaps."""
    specs = cfg.enabled_models(model_names)
    splits = _load_splits(cfg)
    paths = _outputs_paths(cfg)
    manifest, val_df = splits["manifest"], splits["val"]
    models = _load_trained_models(cfg, specs)

    calib_cfg = cfg.ensemble.get("calibration", {})
    split_ct = bool(calib_cfg.get("split_by_cell_type", True))
    lo_pct = float(calib_cfg.get("lo_percentile", 80.0))
    hi_pct = float(calib_cfg.get("hi_percentile", 99.9))
    seed_pct = float(calib_cfg.get("seed_percentile", 99.2))
    grow_pct = float(calib_cfg.get("grow_percentile", 96.5))

    val_cache = _load_images_by_mode(cfg, val_df, specs)
    val_cts = val_df["cell_type"].tolist()

    calibs: dict[tuple[str, str], CalibrationStats] = {}
    for spec in specs:
        model = models[spec.name]
        raw_val = model.predict_map(val_cache[spec.input_mode], cell_types=val_cts)
        domains = sorted(set(val_cts)) if split_ct else ["all"]
        for dom in domains:
            mask = np.asarray(val_cts) == dom if split_ct else np.ones(len(val_df), dtype=bool)
            stats = fit_calibration(
                model_name=spec.name,
                cell_type=dom,
                val_raw_maps=raw_val[mask],
                lo_percentile=lo_pct,
                hi_percentile=hi_pct,
                seed_percentile=seed_pct,
                grow_percentile=grow_pct,
            )
            calibs[(spec.name, dom)] = stats
            logger.info(
                "Calibrated (%s, %s): lo=%.4f hi=%.4f seed=%.3f grow=%.3f",
                spec.name,
                dom,
                stats.lo,
                stats.hi,
                stats.seed_threshold,
                stats.grow_threshold,
            )
    save_calibrations(calibs, paths["calib_file"])

    # Stream inference over full manifest in memory-safe chunks
    for spec in specs:
        (paths["heatmaps"] / spec.name).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for start in tqdm(range(0, len(manifest), chunk_size), desc="Infer heatmaps", ncols=80):
        sub = manifest.iloc[start : start + chunk_size].reset_index(drop=True)
        sub_cts = sub["cell_type"].tolist()
        img_cache = _load_images_by_mode(cfg, sub, specs)

        per_model_raw: dict[str, np.ndarray] = {}
        for spec in specs:
            per_model_raw[spec.name] = models[spec.name].predict_map(
                img_cache[spec.input_mode], cell_types=sub_cts
            )

        for i, row in sub.iterrows():
            iid = str(row["image_id"])
            stem = Path(iid).stem
            ct = str(row["cell_type"])
            dom = ct if split_ct else "all"

            rec: dict[str, Any] = {
                "image_id": iid,
                "cell_type": ct,
                "defect_probability": float(row["defect_probability"]),
                "prob_group": str(row["prob_group"]),
                "is_dead_cell": bool(row["is_dead_cell"]),
            }
            for spec in specs:
                raw_map = per_model_raw[spec.name][i]
                c_stats = calibs[(spec.name, dom)]
                cal_map = c_stats.normalize(raw_map)
                np.save(
                    paths["heatmaps"] / spec.name / f"{stem}.npy",
                    cal_map.astype(np.float16),
                )
                k = max(1, int(raw_map.size * 0.01))
                top1 = float(np.partition(raw_map.ravel(), -k)[-k:].mean())
                rec[f"{spec.name}_score"] = top1
                rec[f"{spec.name}_cal_max"] = float(cal_map.max())
            rows.append(rec)

    infer_df = pd.DataFrame(rows)
    paths["pseudo_gt"].mkdir(parents=True, exist_ok=True)
    infer_df.to_csv(paths["pseudo_gt"] / "inference_scores.csv", index=False)
    logger.info("Inference complete on %d images in %.1fs", len(manifest), time.perf_counter() - t0)
    return calibs, infer_df


def run_vote(
    cfg: ProjectConfig,
    model_names: list[str] | None = None,
    weight_overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Step 4: Combine calibrated model heatmaps using family-aware weighted consensus."""
    specs = cfg.enabled_models(model_names)
    splits = _load_splits(cfg)
    paths = _outputs_paths(cfg)
    manifest = splits["manifest"]
    calibs = load_calibrations(paths["calib_file"])

    infer_csv = paths["pseudo_gt"] / "inference_scores.csv"
    infer_df = pd.read_csv(infer_csv) if infer_csv.is_file() else manifest.copy()

    dom_weights = {
        dom_k: resolve_domain_weights(
            specs, cfg.ensemble, cell_type=dom_k, weight_overrides=weight_overrides
        )
        for dom_k in ("mono", "poly")
    }
    for dom_k, dw in dom_weights.items():
        logger.info("Effective weights (%s): %s", dom_k, {k: round(v, 4) for k, v in dw.items()})

    split_ct = bool(cfg.ensemble.get("calibration", {}).get("split_by_cell_type", True))
    out_size = cfg.output_mask_size
    paths["masks"].mkdir(parents=True, exist_ok=True)
    paths["vis"].mkdir(parents=True, exist_ok=True)

    vis_ids = set(
        pick_representative_samples(
            manifest,
            n_per_group=int(cfg.ensemble.get("postprocess", {}).get("n_vis_per_group", 6)),
            seed=cfg.seed,
        )["image_id"].tolist()
    )

    records: list[dict[str, Any]] = []
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Weighted voting", ncols=80):
        iid = str(row["image_id"])
        stem = Path(iid).stem
        ct = str(row["cell_type"])
        dom = ct if split_ct else "all"
        weights = dom_weights.get(ct, dom_weights["mono"])

        cal_maps: dict[str, np.ndarray] = {}
        row_calibs: dict[str, CalibrationStats] = {}
        for spec in specs:
            hm_path = paths["heatmaps"] / spec.name / f"{stem}.npy"
            cal_maps[spec.name] = np.load(hm_path).astype(np.float32)
            row_calibs[spec.name] = calibs[(spec.name, dom)]

        res = vote_single_image(
            calibrated_maps=cal_maps,
            calibrations=row_calibs,
            weights=weights,
            is_dead_cell=bool(row["is_dead_cell"]),
            ensemble_cfg=cfg.ensemble,
            output_size=out_size,
            cell_type=ct,
        )
        final_mask = res["final_mask"]
        cv2.imwrite(str(paths["masks"] / f"{stem}.png"), final_mask)

        wmap = res["weighted_map"]
        ens_score = float(res["image_score"])
        records.append(
            {
                "image_id": iid,
                "cell_type": ct,
                "defect_probability": float(row["defect_probability"]),
                "prob_group": str(row["prob_group"]),
                "is_dead_cell": bool(row["is_dead_cell"]),
                "ensemble_score": ens_score,
                "pred_grade": str(res["pred_grade"]),
                "final_area": float((final_mask > 0).mean()),
                "used_fallback": bool(res["used_fallback"]),
                "status": str(res["status"]),
            }
        )

        if iid in vis_ids:
            raw_img = load_image_batch(cfg, [iid], input_mode="raw")[0]
            save_consensus_panel(
                image_id=iid,
                cell_type=ct,
                prob=float(row["defect_probability"]),
                raw_image=raw_img,
                calibrated_maps=cal_maps,
                ensemble_map=wmap,
                final_mask=final_mask,
                weights=weights,
                out_path=paths["vis"] / f"{stem}.png",
            )

    vote_df = pd.DataFrame(records)
    merged = infer_df.merge(
        vote_df[
            ["image_id", "ensemble_score", "pred_grade", "final_area", "used_fallback", "status"]
        ],
        on="image_id",
        how="left",
    )
    merged.to_csv(paths["pseudo_gt"] / "summary.csv", index=False)

    summary_meta = {
        "n_images": int(len(vote_df)),
        "weights_mono": {k: round(v, 4) for k, v in dom_weights["mono"].items()},
        "weights_poly": {k: round(v, 4) for k, v in dom_weights["poly"].items()},
        "dead_cell_count": int(vote_df["is_dead_cell"].sum()),
        "fallback_count": int(vote_df["used_fallback"].sum()),
    }
    (paths["pseudo_gt"] / "weights.json").write_text(
        json.dumps(summary_meta, indent=2), encoding="utf-8"
    )
    return merged


def run_evaluate(
    cfg: ProjectConfig,
    model_names: list[str] | None = None,
    run_synthetic: bool = True,
) -> dict[str, Any]:
    """Step 5: Evaluate image-level AUROC, group mask stats, and synthetic pixel IoU/Dice."""
    specs = cfg.enabled_models(model_names)
    splits = _load_splits(cfg)
    paths = _outputs_paths(cfg)
    val_df = splits["val"]
    summary_df = pd.read_csv(paths["pseudo_gt"] / "summary.csv")

    norm_thr = float(cfg.base["data"].get("normal_prob_threshold", 0.05))
    def_thr = float(cfg.base["data"].get("defect_prob_threshold", 0.95))
    val_ids = set(val_df["image_id"].astype(str))

    auroc_table = compute_image_auroc_table(
        summary_df,
        val_image_ids=val_ids,
        model_names=[s.name for s in specs],
        normal_thr=norm_thr,
        defect_thr=def_thr,
    )

    group_stats: dict[str, Any] = {}
    for (ct, pg), sub in summary_df.groupby(["cell_type", "prob_group"]):
        group_stats[f"{ct}_{pg}"] = {
            "n": int(len(sub)),
            "area_mean": round(float(sub["final_area"].mean()), 4),
            "empty_pct": round(float((sub["final_area"] == 0).mean()), 4),
            "fallback_count": int(sub["used_fallback"].sum()),
        }

    synthetic_report: dict[str, Any] = {}
    if run_synthetic:
        # Take clean val images, keep half untouched and inject synthetic cracks/dark spots on half
        n_bench = min(80, len(val_df))
        bench_df = val_df.sample(n=n_bench, random_state=cfg.seed).reset_index(drop=True)
        raw_val = load_image_batch(cfg, bench_df["image_id"].tolist(), input_mode="raw")
        synth_raw, synth_cts, gt_masks, kinds = generate_synthetic_benchmark(
            raw_val, bench_df["cell_type"].tolist(), seed=cfg.seed
        )

        # Build enhanced view for synthetic images using the same ELPVPreprocessor
        from elpv_seg.data import ELPVPreprocessor

        pre = ELPVPreprocessor.from_config(cfg.base["preprocessing"])
        synth_enh = np.empty_like(synth_raw, dtype=np.float32)
        for i in range(len(synth_raw)):
            u8 = np.clip(synth_raw[i] * 255.0, 0, 255).astype(np.uint8)
            synth_enh[i] = pre(u8).astype(np.float32) / 255.0

        models = _load_trained_models(cfg, specs)
        calibs = load_calibrations(paths["calib_file"])
        split_ct = bool(cfg.ensemble.get("calibration", {}).get("split_by_cell_type", True))
        dom_weights = {
            ct_k: resolve_domain_weights(specs, cfg.ensemble, cell_type=ct_k)
            for ct_k in ("mono", "poly")
        }

        per_model_cal: dict[str, np.ndarray] = {}
        for spec in specs:
            inp = synth_raw if spec.input_mode == "raw" else synth_enh
            raw_maps = models[spec.name].predict_map(inp, cell_types=synth_cts)
            cal_arr = np.empty_like(raw_maps, dtype=np.float32)
            for i, ct in enumerate(synth_cts):
                dom = ct if split_ct else "all"
                cal_arr[i] = calibs[(spec.name, dom)].normalize(raw_maps[i])
            per_model_cal[spec.name] = cal_arr

            # Single-model seed mask evaluation
            pred_masks = np.zeros_like(gt_masks, dtype=np.uint8)
            for i, ct in enumerate(synth_cts):
                dom = ct if split_ct else "all"
                thr = calibs[(spec.name, dom)].seed_threshold
                pred_masks[i] = ((cal_arr[i] >= thr).astype(np.uint8)) * 255
            synthetic_report[spec.name] = compute_pixel_metrics(
                pred_masks, gt_masks, soft_maps=cal_arr
            )

        # Ensemble evaluation at working size
        ens_masks = np.zeros_like(gt_masks, dtype=np.uint8)
        ens_soft = np.zeros_like(gt_masks, dtype=np.float32)
        for i, ct in enumerate(synth_cts):
            dom = ct if split_ct else "all"
            c_maps = {s.name: per_model_cal[s.name][i] for s in specs}
            c_stats = {s.name: calibs[(s.name, dom)] for s in specs}
            res = vote_single_image(
                calibrated_maps=c_maps,
                calibrations=c_stats,
                weights=dom_weights.get(ct, dom_weights["mono"]),
                is_dead_cell=False,
                ensemble_cfg=cfg.ensemble,
                output_size=cfg.image_size,
                cell_type=ct,
            )
            ens_masks[i] = res["final_mask"]
            ens_soft[i] = res["weighted_map"]
        synthetic_report["ensemble"] = compute_pixel_metrics(
            ens_masks, gt_masks, soft_maps=ens_soft
        )

    eval_payload = {
        "image_auroc": auroc_table,
        "pseudo_gt_groups": group_stats,
        "synthetic_pixel_benchmark": synthetic_report,
    }
    paths["eval"].mkdir(parents=True, exist_ok=True)
    (paths["eval"] / "evaluation_report.json").write_text(
        json.dumps(eval_payload, indent=2), encoding="utf-8"
    )
    _write_markdown_report(eval_payload, paths["eval"] / "report.md")
    logger.info("Evaluation report written to %s", paths["eval"] / "report.md")
    return eval_payload


def _write_markdown_report(payload: dict[str, Any], out_path: Path) -> None:
    lines = ["# ELPV Pseudo-GT Evaluation Report", "", "## 1. Held-out Image AUROC", ""]
    lines.append("| Model | Held-out Overall | Held-out Mono | Held-out Poly | Full Overall |")
    lines.append("|---|---:|---:|---:|---:|")
    for model, row in payload["image_auroc"].items():
        vals = [
            f"{row[k]:.4f}" if row.get(k) is not None else "—"
            for k in ("heldout_overall", "heldout_mono", "heldout_poly", "full_overall")
        ]
        lines.append(f"| {model} | {' | '.join(vals)} |")

    lines += ["", "## 2. Pseudo-GT Mask Coverage (by cell_type x group)", ""]
    lines.append("| Group | n | Mean Area | Empty % | Fallback |")
    lines.append("|---|---:|---:|---:|---:|")
    for key, g in payload["pseudo_gt_groups"].items():
        lines.append(
            f"| {key} | {g['n']} | {g['area_mean']:.4f} | "
            f"{g['empty_pct'] * 100:.1f}% | {g['fallback_count']} |"
        )

    synth = payload.get("synthetic_pixel_benchmark", {})
    if synth:
        lines += ["", "## 3. Synthetic Defect Pixel Benchmark", ""]
        lines.append("| Model | Pixel-Dice | Defect Mean IoU | Pixel-AUROC | Normal FP Area |")
        lines.append("|---|---:|---:|---:|---:|")
        for model, m in synth.items():
            px_auc = f"{m['pixel_auroc']:.4f}" if m.get("pixel_auroc") is not None else "—"
            d_iou = (
                f"{m['defect_mean_iou']:.4f}"
                if m.get("defect_mean_iou") is not None
                else "—"
            )
            lines.append(
                f"| {model} | {m['pixel_dice']:.4f} | {d_iou} | "
                f"{px_auc} | {m['normal_fp_area']:.5f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(
    cfg: ProjectConfig,
    model_names: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute full pipeline: prepare -> train -> infer -> vote -> evaluate."""
    run_prepare(cfg, force=force)
    run_train(cfg, model_names=model_names, force=force)
    run_infer_and_calibrate(cfg, model_names=model_names)
    run_vote(cfg, model_names=model_names)
    return run_evaluate(cfg, model_names=model_names)


def run_visualize(
    cfg: ProjectConfig,
    stage: str = "all",
    image_ids: list[str] | None = None,
    model_names: list[str] | None = None,
    n_per_group: int = 2,
) -> dict[str, list[Path]]:
    """Generate diagnostic visualizations for preprocessing, calibration, models, and voting."""
    from elpv_seg.visualization import (
        plot_calibration_diagnostics,
        plot_edge_cases_summary,
        plot_model_internals,
        plot_model_masks_grid,
        plot_preprocessing_diagnostics,
        plot_voting_walkthrough,
    )

    vis_root = cfg.path("outputs_dir") / "visualizations"
    results: dict[str, list[Path]] = {}

    if stage in ("all", "preprocessing"):
        results["preprocessing"] = plot_preprocessing_diagnostics(
            cfg, vis_root / "preprocessing", image_ids=image_ids, n_per_group=n_per_group
        )
    if stage in ("all", "calibration"):
        results["calibration"] = plot_calibration_diagnostics(
            cfg, vis_root / "calibration", model_names=model_names
        )
    if stage in ("all", "models"):
        m_dir = vis_root / "models"
        results["models"] = plot_model_masks_grid(
            cfg, m_dir, image_ids=image_ids, model_names=model_names, n_per_group=n_per_group
        ) + plot_model_internals(
            cfg, m_dir, image_ids=image_ids, model_names=model_names, n_per_group=1
        )
    if stage in ("all", "voting"):
        v_dir = vis_root / "voting"
        paths_v = plot_voting_walkthrough(
            cfg, v_dir, image_ids=image_ids, model_names=model_names, n_per_group=n_per_group
        )
        edge_p = plot_edge_cases_summary(cfg, v_dir)
        if edge_p is not None:
            paths_v.append(edge_p)
        results["voting"] = paths_v

    return results
