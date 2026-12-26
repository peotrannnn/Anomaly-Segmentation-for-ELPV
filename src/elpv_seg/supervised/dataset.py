"""Dataset loading, filtering, stratified splitting, and augmentation for Stage 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


def load_and_filter_metadata(data_cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read Pseudo-GT summary CSV and apply clean filtering rules for supervised training."""
    summary_csv = Path(data_cfg["summary_csv"])
    masks_dir = Path(data_cfg["masks_dir"])
    if not summary_csv.is_file():
        raise FileNotFoundError(f"Missing Pseudo-GT summary CSV: {summary_csv}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Missing Pseudo-GT masks directory: {masks_dir}")

    df = pd.read_csv(summary_csv)
    stats: dict[str, int] = {"raw_total": int(len(df))}

    # Ensure boolean columns exist cleanly
    is_dead = df["is_dead_cell"].astype(bool) | (df["status"].astype(str) == "dead_cell")
    is_fallback = df["used_fallback"].astype(bool) | (df["status"].astype(str) == "fallback")

    if data_cfg.get("exclude_dead_cell", True):
        stats["dropped_dead_cell"] = int(is_dead.sum())
        df = df[~is_dead].copy()
        is_fallback = is_fallback.loc[df.index]
    else:
        stats["dropped_dead_cell"] = 0

    if data_cfg.get("exclude_fallback", True):
        stats["dropped_fallback"] = int(is_fallback.sum())
        df = df[~is_fallback].copy()
    else:
        stats["dropped_fallback"] = 0

    if not data_cfg.get("include_borderline", False):
        border_mask = df["prob_group"].astype(str) == "borderline"
        stats["dropped_borderline"] = int(border_mask.sum())
        df = df[~border_mask].copy()
    else:
        stats["dropped_borderline"] = 0

    if data_cfg.get("drop_empty_defect_masks", True):
        empty_defect = (df["prob_group"].astype(str) == "defect") & (df["final_area"].astype(float) <= 0.0)
        stats["dropped_empty_defect"] = int(empty_defect.sum())
        df = df[~empty_defect].copy()
    else:
        stats["dropped_empty_defect"] = 0

    # Verify mask & image files exist
    img_dir = Path(
        data_cfg["processed_images_dir"]
        if data_cfg.get("input_source", "enhanced") == "enhanced"
        else data_cfg["raw_images_dir"]
    )
    exists_mask = df["image_id"].apply(lambda iid: (img_dir / str(iid)).is_file() and (masks_dir / str(iid)).is_file())
    stats["dropped_missing_files"] = int((~exists_mask).sum())
    df = df[exists_mask].reset_index(drop=True)

    df["strata"] = df["cell_type"].astype(str) + "_" + df["prob_group"].astype(str)
    stats["kept_total"] = int(len(df))
    stats["kept_normal"] = int((df["prob_group"] == "normal").sum())
    stats["kept_defect"] = int((df["prob_group"] == "defect").sum())
    stats["kept_borderline"] = int((df["prob_group"] == "borderline").sum())
    stats["kept_mono"] = int((df["cell_type"] == "mono").sum())
    stats["kept_poly"] = int((df["cell_type"] == "poly").sum())
    return df, stats


def create_stratified_splits(
    df: pd.DataFrame,
    data_cfg: dict[str, Any],
    seed: int = 42,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Create reproducible stratified train/val/test splits by (cell_type x prob_group)."""
    val_ratio = float(data_cfg.get("val_ratio", 0.15))
    test_ratio = float(data_cfg.get("test_ratio", 0.15))
    temp_ratio = val_ratio + test_ratio

    train_idx, temp_idx = train_test_split(
        df.index.to_numpy(),
        test_size=temp_ratio,
        random_state=seed,
        stratify=df["strata"],
    )

    rel_test = test_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        random_state=seed,
        stratify=df.loc[temp_idx, "strata"],
    )

    out = df.copy()
    out["split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(save_path, index=False)
    return out


class ELPVSupervisedDataset(Dataset):
    """PyTorch Dataset returning (image_tensor, mask_tensor, defect_prob_tensor, meta_dict)."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_cfg: dict[str, Any],
        aug_cfg: dict[str, Any] | None = None,
        is_train: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(
            data_cfg["processed_images_dir"]
            if data_cfg.get("input_source", "enhanced") == "enhanced"
            else data_cfg["raw_images_dir"]
        )
        self.masks_dir = Path(data_cfg["masks_dir"])
        self.image_size = int(data_cfg.get("image_size", 224))
        self.use_cell_type_channel = bool(data_cfg.get("use_cell_type_channel", True))
        self.zero_mask_for_normal = bool(data_cfg.get("zero_mask_for_normal", True))
        self.aug_cfg = aug_cfg or {}
        self.is_train = is_train and bool(self.aug_cfg.get("enabled", False))

    def __len__(self) -> int:
        return len(self.df)

    def _apply_augmentations(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply crack-preserving geometric and gentle photometric augmentations."""
        if np.random.rand() < float(self.aug_cfg.get("hflip_prob", 0.5)):
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        if np.random.rand() < float(self.aug_cfg.get("vflip_prob", 0.5)):
            img = np.ascontiguousarray(img[::-1, :])
            mask = np.ascontiguousarray(mask[::-1, :])

        if np.random.rand() < float(self.aug_cfg.get("rot90_prob", 0.5)):
            k = int(np.random.randint(1, 4))
            img = np.ascontiguousarray(np.rot90(img, k))
            mask = np.ascontiguousarray(np.rot90(mask, k))

        b_jit = float(self.aug_cfg.get("brightness_jitter", 0.0))
        c_jit = float(self.aug_cfg.get("contrast_jitter", 0.0))
        if b_jit > 0 or c_jit > 0:
            alpha = 1.0 + np.random.uniform(-c_jit, c_jit)
            beta = np.random.uniform(-b_jit, b_jit)
            img = np.clip(alpha * (img - 0.5) + 0.5 + beta, 0.0, 1.0).astype(np.float32)

        return img, mask

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        row = self.df.iloc[idx]
        image_id = str(row["image_id"])
        cell_type = str(row["cell_type"])
        prob_group = str(row["prob_group"])
        defect_prob = float(row["defect_probability"])

        img_raw = cv2.imread(str(self.img_dir / image_id), cv2.IMREAD_GRAYSCALE)
        if img_raw is None:
            raise FileNotFoundError(f"Failed to read image: {self.img_dir / image_id}")
        if img_raw.shape != (self.image_size, self.image_size):
            img_raw = cv2.resize(img_raw, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        img = img_raw.astype(np.float32) / 255.0

        if self.zero_mask_for_normal and prob_group == "normal":
            mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        else:
            mask_raw = cv2.imread(str(self.masks_dir / image_id), cv2.IMREAD_GRAYSCALE)
            if mask_raw is None:
                raise FileNotFoundError(f"Failed to read mask: {self.masks_dir / image_id}")
            if mask_raw.shape != (self.image_size, self.image_size):
                mask_raw = cv2.resize(mask_raw, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            mask = (mask_raw > 127).astype(np.float32)

        if self.is_train:
            img, mask = self._apply_augmentations(img, mask)

        if self.use_cell_type_channel:
            ct_val = 1.0 if cell_type == "poly" else 0.0
            ct_chan = np.full_like(img, ct_val, dtype=np.float32)
            img_stack = np.stack([img, ct_chan], axis=0)
        else:
            img_stack = img[None, ...]

        img_tensor = torch.from_numpy(img_stack)
        mask_tensor = torch.from_numpy(mask[None, ...])
        prob_tensor = torch.tensor([defect_prob], dtype=torch.float32)

        meta = {
            "image_id": image_id,
            "cell_type": cell_type,
            "prob_group": prob_group,
        }
        return img_tensor, mask_tensor, prob_tensor, meta
