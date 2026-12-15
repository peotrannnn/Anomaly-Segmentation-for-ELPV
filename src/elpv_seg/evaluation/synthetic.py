"""Synthetic defect benchmark for pixel-level evaluation without manual masks."""

from __future__ import annotations

import cv2
import numpy as np


def _draw_synthetic_crack(
    h: int,
    w: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a piecewise-linear thin dark crack mask + intensity multiplier."""
    mask = np.zeros((h, w), dtype=np.uint8)
    margin = int(0.12 * min(h, w))
    x, y = int(rng.integers(margin, w - margin)), int(rng.integers(margin, h - margin))
    angle = float(rng.uniform(0, 2 * np.pi))
    n_segments = int(rng.integers(4, 9))
    thickness = int(rng.integers(1, 3))

    for _ in range(n_segments):
        length = float(rng.uniform(0.06 * min(h, w), 0.14 * min(h, w)))
        angle += float(rng.uniform(-0.45, 0.45))
        nx = int(np.clip(round(x + length * np.cos(angle)), 2, w - 3))
        ny = int(np.clip(round(y + length * np.sin(angle)), 2, h - 3))
        cv2.line(mask, (x, y), (nx, ny), 255, thickness=thickness, lineType=cv2.LINE_AA)
        x, y = nx, ny

    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.7)
    drop = float(rng.uniform(0.45, 0.70))
    attenuation = 1.0 - drop * soft
    return (mask > 60).astype(np.uint8), attenuation


def _draw_synthetic_dark_region(
    h: int,
    w: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a localized dark dead spot or broken finger segment."""
    mask = np.zeros((h, w), dtype=np.uint8)
    margin = int(0.15 * min(h, w))
    cx = int(rng.integers(margin, w - margin))
    cy = int(rng.integers(margin, h - margin))

    if rng.random() < 0.5:
        # Localized dark blotch / inactive cell area
        ax1 = int(rng.integers(int(0.05 * w), int(0.14 * w)))
        ax2 = int(rng.integers(int(0.04 * h), int(0.12 * h)))
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (cx, cy), (ax1, ax2), ang, 0, 360, 255, -1)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (7, 7), 2.0)
    else:
        # Broken vertical finger streak
        half_len = int(rng.integers(int(0.08 * h), int(0.20 * h)))
        y1 = max(4, cy - half_len)
        y2 = min(h - 5, cy + half_len)
        cv2.line(mask, (cx, y1), (cx, y2), 255, thickness=int(rng.integers(2, 4)))
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.9)

    drop = float(rng.uniform(0.40, 0.65))
    attenuation = 1.0 - drop * soft
    return (mask > 80).astype(np.uint8), attenuation


def generate_synthetic_benchmark(
    normal_raw_images: np.ndarray,
    cell_types: list[str],
    seed: int = 42,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Create a balanced synthetic test set from clean normal images.

    First half stays untouched (negative controls); second half receives realistic
    synthetic cracks or dark regions with exact binary ground-truth masks.
    Returns (raw_float_images_0_1, cell_types, gt_masks_uint8, defect_kinds).
    """
    rng = np.random.default_rng(seed)
    n = len(normal_raw_images)
    out_imgs = normal_raw_images.astype(np.float32, copy=True)
    gt_masks = np.zeros_like(out_imgs, dtype=np.uint8)
    kinds = ["normal"] * n

    # Alternate/shuffle indices stratified across images
    for idx in range(n // 2, n):
        h, w = out_imgs[idx].shape
        if idx % 2 == 0:
            gt, atten = _draw_synthetic_crack(h, w, rng)
            kinds[idx] = "synthetic_crack"
        else:
            gt, atten = _draw_synthetic_dark_region(h, w, rng)
            kinds[idx] = "synthetic_dark"
        out_imgs[idx] = np.clip(out_imgs[idx] * atten, 0.0, 1.0)
        gt_masks[idx] = gt * 255

    return out_imgs, list(cell_types), gt_masks, kinds
