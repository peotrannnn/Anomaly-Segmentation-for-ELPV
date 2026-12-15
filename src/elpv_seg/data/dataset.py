"""Dataset verification, preprocessing cache, and stratified mono/poly splitting."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from elpv_seg.config import ProjectConfig
from elpv_seg.data.preprocessing import ELPVPreprocessor, compute_dead_cell_flag

logger = logging.getLogger(__name__)

CELL_TYPES: tuple[str, ...] = ("mono", "poly")


def assign_prob_group(
    prob: float,
    normal_thr: float = 0.05,
    defect_thr: float = 0.95,
) -> str:
    """Map continuous ELPV defect probability to normal / defect / borderline."""
    if prob <= normal_thr:
        return "normal"
    if prob >= defect_thr:
        return "defect"
    return "borderline"


def ensure_raw_dataset(raw_dir: Path) -> Path:
    """Ensure ELPV raw images and labels.csv exist; export via elpv_dataset if needed."""
    images_dir = raw_dir / "images"
    labels_csv = raw_dir / "labels.csv"
    if labels_csv.is_file() and images_dir.is_dir() and any(images_dir.glob("*.png")):
        return labels_csv

    from elpv_dataset.utils import load_dataset

    logger.info("Raw ELPV files missing in %s; exporting via elpv_dataset...", raw_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    images, probs, cell_types = load_dataset()
    records = []
    for idx in range(len(images)):
        fname = f"ELPV_{idx:05d}.png"
        arr = np.rint(np.asarray(images[idx])).clip(0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(images_dir / fname, format="PNG")
        records.append(
            {
                "image_id": fname,
                "image_index": idx,
                "defect_probability": float(probs[idx]),
                "cell_type": str(cell_types[idx]).lower(),
            }
        )
    pd.DataFrame(records).to_csv(labels_csv, index=False)
    logger.info("Exported %d raw images to %s", len(records), raw_dir)
    return labels_csv


def load_metadata(cfg: ProjectConfig) -> pd.DataFrame:
    """Load labels.csv with normalized columns and prob_group."""
    raw_dir = cfg.path("raw_dir")
    labels_csv = ensure_raw_dataset(raw_dir)
    df = pd.read_csv(labels_csv)
    df["image_id"] = df["image_id"].astype(str)
    df["cell_type"] = df["cell_type"].astype(str).str.lower().str.strip()
    df["defect_probability"] = pd.to_numeric(df["defect_probability"], errors="raise")

    data_cfg = cfg.base["data"]
    norm_thr = float(data_cfg.get("normal_prob_threshold", 0.05))
    def_thr = float(data_cfg.get("defect_prob_threshold", 0.95))
    df["prob_group"] = df["defect_probability"].apply(
        lambda p: assign_prob_group(float(p), norm_thr, def_thr)
    )
    return df


def _load_flagged_exclusions(cfg: ProjectConfig) -> set[str]:
    """Read optional manual_review.csv to exclude mislabeled normal images."""
    data_cfg = cfg.base["data"]
    if not data_cfg.get("exclude_flagged_normals", True):
        return set()
    review_csv = cfg.path("manual_review_csv")
    if not review_csv.is_file():
        return set()
    rev = pd.read_csv(review_csv)
    if "visual_review_status" not in rev.columns or "image_id" not in rev.columns:
        return set()
    flagged = rev[rev["visual_review_status"].isin(["defect_visible", "suspicious"])]
    return set(flagged["image_id"].astype(str))


def prepare_workspace_data(
    cfg: ProjectConfig,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Preprocess images, detect dead cells, and create stratified mono/poly splits."""
    df = load_metadata(cfg)
    raw_images_dir = cfg.path("raw_dir") / "images"
    proc_dir = cfg.path("processed_dir")
    proc_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = cfg.path("outputs_dir") / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    pre = ELPVPreprocessor.from_config(cfg.base["preprocessing"])
    dead_cfg = cfg.base["data"].get("dead_cell", {})
    dead_enabled = bool(dead_cfg.get("enabled", True))
    max_p95 = float(dead_cfg.get("max_p95_intensity", 40.0))
    max_mean = float(dead_cfg.get("max_mean_intensity", 25.0))

    dead_flags: list[bool] = []
    raw_means: list[float] = []
    raw_p95s: list[float] = []

    for image_id in tqdm(df["image_id"], desc="Preparing images", ncols=80):
        src = raw_images_dir / image_id
        dst = proc_dir / image_id
        raw = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f"Cannot read raw image: {src}")

        raw_means.append(float(raw.mean()))
        raw_p95s.append(float(np.percentile(raw, 95)))
        is_dead = dead_enabled and compute_dead_cell_flag(raw, max_p95, max_mean)
        dead_flags.append(is_dead)

        if force or not dst.is_file():
            # Keep dead cells untouched so downstream inspectors see true dark frame
            out_img = raw if is_dead else pre(raw)
            cv2.imwrite(str(dst), out_img)

    df["is_dead_cell"] = dead_flags
    df["raw_mean"] = raw_means
    df["raw_p95"] = raw_p95s

    flagged_ids = _load_flagged_exclusions(cfg)
    df["is_flagged_noise"] = df["image_id"].isin(flagged_ids)
    df.to_csv(splits_dir / "dataset_manifest.csv", index=False)

    # Stratified split on clean normal images per cell_type
    normal_mask = (
        (df["prob_group"] == "normal")
        & (~df["is_dead_cell"])
        & (~df["is_flagged_noise"])
    )
    normal_df = df[normal_mask].copy()

    val_fraction = float(cfg.base["data"].get("val_fraction", 0.15))
    rng = np.random.default_rng(cfg.seed)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []

    for ct in CELL_TYPES:
        sub = normal_df[normal_df["cell_type"] == ct].reset_index(drop=True)
        if len(sub) < 10:
            raise ValueError(f"Too few normal images for cell_type={ct}: {len(sub)}")
        perm = rng.permutation(len(sub))
        n_val = max(1, int(round(len(sub) * val_fraction)))
        val_parts.append(sub.iloc[perm[:n_val]])
        train_parts.append(sub.iloc[perm[n_val:]])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    train_df.to_csv(splits_dir / "normal_train.csv", index=False)
    val_df.to_csv(splits_dir / "normal_val.csv", index=False)

    logger.info(
        "Prepared %d images | dead=%d | flagged=%d | train=%d | val=%d",
        len(df),
        int(df["is_dead_cell"].sum()),
        int((df["prob_group"] == "normal").sum() - len(normal_df)),
        len(train_df),
        len(val_df),
    )
    return {"manifest": df, "train": train_df, "val": val_df}


def load_image_batch(
    cfg: ProjectConfig,
    image_ids: list[str],
    input_mode: str = "enhanced",
    size: int | None = None,
) -> np.ndarray:
    """Load a list of image IDs as float32 array of shape (N, H, W) in [0, 1]."""
    target_size = size or cfg.image_size
    base_dir = (
        cfg.path("raw_dir") / "images"
        if input_mode == "raw"
        else cfg.path("processed_dir")
    )
    arr = np.empty((len(image_ids), target_size, target_size), dtype=np.float32)
    for idx, image_id in enumerate(image_ids):
        p = base_dir / image_id
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found: {p}")
        if img.shape != (target_size, target_size):
            img = cv2.resize(
                img, (target_size, target_size), interpolation=cv2.INTER_AREA
            )
        arr[idx] = img.astype(np.float32) / 255.0
    return arr
