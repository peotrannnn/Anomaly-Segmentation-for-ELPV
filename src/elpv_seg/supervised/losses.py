"""Loss functions for imbalanced solar-cell defect segmentation and multi-task training."""

from __future__ import annotations

import torch
import torch.nn as nn


class SoftDiceLoss(nn.Module):
    """Batch-wise Soft Dice Loss with smooth term safe for empty normal masks."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class MultiTaskSegLoss(nn.Module):
    """Combined BCE + SoftDice segmentation loss with optional image-level classification loss."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        bce_pos_weight: float = 2.0,
        multitask_cls_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.multitask_cls_weight = multitask_cls_weight
        self.register_buffer("pos_weight_tensor", torch.tensor([bce_pos_weight], dtype=torch.float32))
        self.dice_loss = SoftDiceLoss()
        self.cls_bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        seg_logits: torch.Tensor,
        seg_targets: torch.Tensor,
        cls_logits: torch.Tensor | None = None,
        cls_targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        seg_bce = nn.functional.binary_cross_entropy_with_logits(
            seg_logits,
            seg_targets,
            pos_weight=self.pos_weight_tensor,
        )
        seg_dice = self.dice_loss(seg_logits, seg_targets)
        seg_total = self.bce_weight * seg_bce + self.dice_weight * seg_dice

        if cls_logits is not None and cls_targets is not None and self.multitask_cls_weight > 0.0:
            cls_loss = self.cls_bce(cls_logits, cls_targets)
        else:
            cls_loss = torch.zeros((), device=seg_logits.device, dtype=seg_logits.dtype)

        total = seg_total + self.multitask_cls_weight * cls_loss
        return {
            "total": total,
            "seg_bce": seg_bce,
            "seg_dice": seg_dice,
            "cls_loss": cls_loss,
        }
