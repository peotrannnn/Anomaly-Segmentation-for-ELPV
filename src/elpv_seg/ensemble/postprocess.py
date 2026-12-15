"""Crack-preserving morphological cleanup and connected-component filtering."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def keep_cc_touching_seed(grow_mask: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    """Keep connected components in ``grow_mask`` containing at least one ``seed_mask`` pixel."""
    n_labels, labels = cv2.connectedComponents(grow_mask.astype(np.uint8), connectivity=8)
    if n_labels <= 1:
        return np.zeros_like(grow_mask, dtype=bool)
    touching = np.unique(labels[seed_mask & (labels > 0)])
    if len(touching) == 0:
        return np.zeros_like(grow_mask, dtype=bool)
    return np.isin(labels, touching)


def clean_pseudo_gt_mask(
    mask_bool: np.ndarray,
    close_kernel_size: int = 3,
    close_iterations: int = 1,
    min_component_pixels: int = 20,
    min_crack_span: int = 14,
) -> np.ndarray:
    """Clean binary mask while preserving thin elongated cracks.

    Applies morphological closing first to bridge 1-px breaks along thin cracks,
    then filters connected components by either pixel area or bounding-box span.
    Returns uint8 mask in {0, 255}.
    """
    m = mask_bool.astype(np.uint8) * 255
    if close_kernel_size >= 3 and close_iterations > 0:
        kc = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size)
        )
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc, iterations=close_iterations)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (m > 0).astype(np.uint8), connectivity=8
    )
    if n_labels <= 1:
        return m

    keep = np.zeros_like(m, dtype=np.uint8)
    for cid in range(1, n_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area >= min_component_pixels or max(bw, bh) >= min_crack_span:
            keep[labels == cid] = 255
    return keep


def finalize_mask(
    kept_mask: np.ndarray,
    seed_mask: np.ndarray,
    is_dead_cell: bool,
    post_cfg: dict[str, Any],
    output_size: int = 300,
) -> tuple[np.ndarray, bool, str]:
    """Produce final {0, 255} Pseudo-GT mask at ``output_size`` with dead-cell & area guards."""
    if is_dead_cell:
        full = np.full((output_size, output_size), 255, dtype=np.uint8)
        return full, False, "dead_cell"

    max_area_pct = float(post_cfg.get("max_area_pct", 0.65))
    used_fallback = False
    work = kept_mask
    if float(work.mean()) > max_area_pct:
        work = seed_mask
        used_fallback = True

    cleaned = clean_pseudo_gt_mask(
        work,
        close_kernel_size=int(post_cfg.get("close_kernel_size", 3)),
        close_iterations=int(post_cfg.get("close_iterations", 1)),
        min_component_pixels=int(post_cfg.get("min_component_pixels", 20)),
        min_crack_span=int(post_cfg.get("min_crack_span", 14)),
    )

    if cleaned.shape != (output_size, output_size):
        resized = cv2.resize(
            cleaned, (output_size, output_size), interpolation=cv2.INTER_NEAREST
        )
        cleaned = ((resized > 127).astype(np.uint8)) * 255

    status = "fallback" if used_fallback else "ok"
    return cleaned, used_fallback, status
