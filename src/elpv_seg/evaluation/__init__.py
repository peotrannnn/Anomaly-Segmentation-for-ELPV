"""Evaluation metrics, synthetic pixel benchmark, and visualization helpers."""

from .metrics import compute_image_auroc_table, compute_pixel_metrics, safe_ap, safe_auroc
from .synthetic import generate_synthetic_benchmark
from .visualize import pick_representative_samples, save_consensus_panel

__all__ = [
    "compute_image_auroc_table",
    "compute_pixel_metrics",
    "generate_synthetic_benchmark",
    "pick_representative_samples",
    "safe_ap",
    "safe_auroc",
    "save_consensus_panel",
]
