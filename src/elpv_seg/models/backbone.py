"""Shared frozen CNN feature extractor with reflect padding to avoid border halos."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_EXTRACTOR_CACHE: dict[tuple[str, tuple[str, ...], str], ResNetFeatureExtractor] = {}


def _build_backbone(name: str) -> nn.Module:
    if name == "resnet18":
        return tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    if name == "resnet34":
        return tvm.resnet34(weights=tvm.ResNet34_Weights.IMAGENET1K_V1)
    if name == "wide_resnet50_2":
        return tvm.wide_resnet50_2(weights=tvm.Wide_ResNet50_2_Weights.IMAGENET1K_V2)
    raise ValueError(f"Unsupported backbone '{name}'. Choose resnet18/resnet34/wide_resnet50_2.")


class ResNetFeatureExtractor(nn.Module):
    """Multi-scale frozen feature extractor with reflection padding for border safety.

    Padding the input image by 16 px with reflection before forwarding, then cropping
    the corresponding feature border eliminates artificial edge activations caused by
    standard zero-padded convolutions.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        layers: tuple[str, ...] = ("layer1", "layer2"),
        pad_px: int = 16,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = tuple(layers)
        self.pad_px = int(pad_px)

        net = _build_backbone(backbone_name)
        self._features: dict[str, torch.Tensor] = {}
        for layer_name in self.layers:
            getattr(net, layer_name).register_forward_hook(self._make_hook(layer_name))

        self.backbone = net.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.register_buffer(
            "mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    def _make_hook(self, name: str):
        def hook(_module, _inp, out):
            self._features[name] = out

        return hook

    @torch.no_grad()
    def forward(self, gray_0_1: torch.Tensor) -> torch.Tensor:
        """Extract smoothed, concatenated multi-scale feature map (B, C, H', W')."""
        if gray_0_1.ndim == 3:
            gray_0_1 = gray_0_1.unsqueeze(1)
        x = gray_0_1.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std

        _, _, h_in, w_in = x.shape
        if self.pad_px > 0:
            x = F.pad(x, (self.pad_px,) * 4, mode="reflect")

        self._features.clear()
        self.backbone(x)

        base_feat = self._features[self.layers[0]]
        stride = max(1, (h_in + 2 * self.pad_px) // base_feat.shape[-2])
        crop = self.pad_px // stride

        aligned: list[torch.Tensor] = []
        target_hw = base_feat.shape[-2:]
        for layer_name in self.layers:
            feat = self._features[layer_name]
            if feat.shape[-2:] != target_hw:
                feat = F.interpolate(
                    feat, size=target_hw, mode="bilinear", align_corners=False
                )
            if crop > 0:
                feat = feat[:, :, crop:-crop, crop:-crop]
            # Keep layer1 (56x56) sharp for thin cracks; smooth only deeper layers
            if layer_name != "layer1":
                feat = F.pad(feat, (1, 1, 1, 1), mode="replicate")
                feat = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=0)
            aligned.append(feat)

        return torch.cat(aligned, dim=1)


def get_shared_extractor(
    backbone_name: str,
    layers: tuple[str, ...],
    device: torch.device,
) -> ResNetFeatureExtractor:
    """Return a cached frozen feature extractor shared across models."""
    key = (backbone_name, tuple(layers), str(device))
    if key not in _EXTRACTOR_CACHE:
        ext = ResNetFeatureExtractor(backbone_name=backbone_name, layers=layers).to(device)
        ext.eval()
        _EXTRACTOR_CACHE[key] = ext
    return _EXTRACTOR_CACHE[key]
