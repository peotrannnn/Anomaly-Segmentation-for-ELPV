"""Command-line entry point for ELPV Anomaly Segmentation."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from elpv_seg.config import load_config
from elpv_seg.ensemble import auto_tune_ensemble
from elpv_seg.models import list_registered_models
from elpv_seg.pipeline import (
    run_all,
    run_evaluate,
    run_infer_and_calibrate,
    run_prepare,
    run_train,
    run_visualize,
    run_vote,
)


def _setup_logging(log_dir: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_dir / "elpv.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def _parse_models(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [m.strip() for m in raw.split(",") if m.strip()]


def _parse_weights(items: list[str] | None) -> dict[str, float] | None:
    if not items:
        return None
    out: dict[str, float] = {}
    for item in items:
        name, val = item.split("=", 1)
        out[name.strip()] = float(val.strip())
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elpv",
        description="Explainable unsupervised anomaly segmentation & pseudo-GT pipeline.",
    )
    parser.add_argument("--config-dir", type=Path, default=None, help="Path to YAML configs.")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-models", help="List registered model plugins and config status.")

    p_prep = sub.add_parser("prepare", help="Prepare ELPV images and stratified mono/poly splits.")
    p_prep.add_argument("--force", action="store_true", help="Recompute preprocessed images.")

    p_train = sub.add_parser("train", help="Train enabled unsupervised models.")
    p_train.add_argument("--models", type=str, default=None, help="Comma-separated model names.")
    p_train.add_argument("--force", action="store_true", help="Force retrain existing models.")

    p_inf = sub.add_parser("infer", help="Calibrate on normal_val and generate heatmaps.")
    p_inf.add_argument("--models", type=str, default=None, help="Comma-separated model names.")
    p_inf.add_argument("--chunk-size", type=int, default=256)

    p_vote = sub.add_parser("vote", help="Run family-aware weighted consensus voting.")
    p_vote.add_argument("--models", type=str, default=None, help="Comma-separated model names.")
    p_vote.add_argument(
        "--weight",
        action="append",
        default=None,
        help="Override model weight, e.g. --weight patchcore=1.5 --weight crack_dark=1.0",
    )

    p_eval = sub.add_parser("eval", help="Evaluate AUROC and synthetic pixel benchmark.")
    p_eval.add_argument("--models", type=str, default=None, help="Comma-separated model names.")
    p_eval.add_argument("--no-synthetic", action="store_true", help="Skip synthetic benchmark.")

    p_all = sub.add_parser("run-all", help="Run full pipeline end-to-end.")
    p_all.add_argument("--models", type=str, default=None, help="Comma-separated model names.")
    p_all.add_argument("--force", action="store_true", help="Force recompute/retrain.")

    p_vis = sub.add_parser("visualize", help="Generate step-by-step diagnostic illustrations.")
    p_vis.add_argument(
        "--stage",
        choices=["all", "preprocessing", "calibration", "models", "voting"],
        default="all",
        help="Which stage to visualize.",
    )
    p_vis.add_argument("--ids", nargs="+", default=None, help="Specific image_ids to render.")
    p_vis.add_argument("--models", type=str, default=None, help="Comma-separated model names.")
    p_vis.add_argument("--n", type=int, default=2, help="Samples per group when --ids omitted.")

    p_web = sub.add_parser("web", help="Launch interactive Streamlit tuning web lab.")
    p_web.add_argument("--port", type=int, default=8501, help="Port for Streamlit server.")

    p_tune = sub.add_parser(
        "auto-tune",
        help="Automatically search per-domain (mono/poly) weights, voting, and gating params.",
    )
    p_tune.add_argument("--trials", type=int, default=75, help="Number of trials per domain.")
    p_tune.add_argument("--max-per-group", type=int, default=50, help="Images/group in search.")
    p_tune.add_argument("--dry-run", action="store_true", help="Report only without saving YAML.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config_dir)
    _setup_logging(cfg.path("outputs_dir"))

    if args.command == "list-models":
        registered = set(list_registered_models())
        print("Registered plugins & YAML configs:")
        for name in sorted(registered | set(cfg.models)):
            spec = cfg.models.get(name)
            if spec:
                print(
                    f"  - {name:14s} | enabled={str(spec.enabled):5s} | "
                    f"tier={spec.tier:6s} | family={spec.family:14s} | w={spec.weight}"
                )
            else:
                print(f"  - {name:14s} | (no YAML config in configs/models/)")
        return

    if args.command == "prepare":
        run_prepare(cfg, force=args.force)
    elif args.command == "train":
        run_train(cfg, model_names=_parse_models(args.models), force=args.force)
    elif args.command == "infer":
        run_infer_and_calibrate(
            cfg, model_names=_parse_models(args.models), chunk_size=args.chunk_size
        )
    elif args.command == "vote":
        run_vote(
            cfg,
            model_names=_parse_models(args.models),
            weight_overrides=_parse_weights(args.weight),
        )
    elif args.command == "eval":
        run_evaluate(
            cfg, model_names=_parse_models(args.models), run_synthetic=not args.no_synthetic
        )
    elif args.command == "run-all":
        run_all(cfg, model_names=_parse_models(args.models), force=args.force)
    elif args.command == "visualize":
        run_visualize(
            cfg,
            stage=args.stage,
            image_ids=args.ids,
            model_names=_parse_models(args.models),
            n_per_group=args.n,
        )
    elif args.command == "web":
        app_path = Path(__file__).resolve().parent / "web" / "app.py"
        cmd = [
            sys.executable, "-m", "streamlit", "run", str(app_path),
            "--server.port", str(args.port),
        ]
        subprocess.run(cmd, check=True)
    elif args.command == "auto-tune":
        auto_tune_ensemble(
            cfg,
            n_trials=args.trials,
            max_per_group=args.max_per_group,
            apply=not args.dry_run,
        )


if __name__ == "__main__":
    main()
