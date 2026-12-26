"""Attention U-Net architecture with optional Multi-Task image classification head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks with optional dropout."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate(nn.Module):
    """Additive Attention Gate (Oktay et al., 2018) to filter irrelevant skip features."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        att = self.psi(self.relu(self.w_g(g) + self.w_x(x)))
        return x * att, att


class AttentionUNet(nn.Module):
    """Lightweight Attention U-Net for solar-cell crack/defect segmentation.

    Supports:
    - Extracting multi-scale Attention Gate maps (``return_attention=True``) for explainability.
    - An auxiliary image-level Multi-Task head predicting ELPV ``defect_probability``.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.15,
        use_multitask: bool = True,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.use_multitask = use_multitask

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3, dropout=dropout * 0.5)
        self.enc4 = DoubleConv(c3, c4, dropout=dropout)
        self.bottleneck = DoubleConv(c4, c5, dropout=dropout)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Attention Gates + Decoder
        self.att4 = AttentionGate(gate_ch=c5, skip_ch=c4, inter_ch=c4 // 2)
        self.dec4 = DoubleConv(c5 + c4, c4, dropout=dropout)

        self.att3 = AttentionGate(gate_ch=c4, skip_ch=c3, inter_ch=c3 // 2)
        self.dec3 = DoubleConv(c4 + c3, c3, dropout=dropout * 0.5)

        self.att2 = AttentionGate(gate_ch=c3, skip_ch=c2, inter_ch=c2 // 2)
        self.dec2 = DoubleConv(c3 + c2, c2)

        self.att1 = AttentionGate(gate_ch=c2, skip_ch=c1, inter_ch=c1 // 2)
        self.dec1 = DoubleConv(c2 + c1, c1)

        # Segmentation Head (pixel logits)
        self.seg_head = nn.Conv2d(c1, out_channels, kernel_size=1)

        # Optional Multi-Task classification head using Avg+Max pooled bottleneck features
        if self.use_multitask:
            self.cls_head = nn.Sequential(
                nn.Linear(c5 * 2, c3),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(c3, 1),
            )

    def _upsample_to(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        g4, a4 = self.att4(b, e4)
        d4 = self.dec4(torch.cat([self._upsample_to(b, e4), g4], dim=1))

        g3, a3 = self.att3(d4, e3)
        d3 = self.dec3(torch.cat([self._upsample_to(d4, e3), g3], dim=1))

        g2, a2 = self.att2(d3, e2)
        d2 = self.dec2(torch.cat([self._upsample_to(d3, e2), g2], dim=1))

        g1, a1 = self.att1(d2, e1)
        d1 = self.dec1(torch.cat([self._upsample_to(d2, e1), g1], dim=1))

        outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "seg_logits": self.seg_head(d1),
        }

        if self.use_multitask:
            b_avg = F.adaptive_avg_pool2d(b, 1).flatten(1)
            b_max = F.adaptive_max_pool2d(b, 1).flatten(1)
            outputs["cls_logits"] = self.cls_head(torch.cat([b_avg, b_max], dim=1))

        if return_attention:
            outputs["attention_maps"] = {
                "att1": a1,
                "att2": a2,
                "att3": a3,
                "att4": a4,
            }

        return outputs


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
