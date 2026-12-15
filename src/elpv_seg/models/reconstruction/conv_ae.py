"""Lightweight Fully-Convolutional AutoEncoder trained with L1 + SSIM loss."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


def ssim_map_loss(x: torch.Tensor, y: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Compute per-pixel (1 - SSIM) map in [0, 1] using fast average pooling."""
    pad = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)

    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_x * mu_y

    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim = (num / (den + 1e-8)).clamp(-1.0, 1.0)
    return 0.5 * (1.0 - ssim)


def _sobel_mag_torch(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype)
    ky = kx.T
    kx = kx.view(1, 1, 3, 3)
    ky = ky.view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


class LightConvAutoEncoder(nn.Module):
    """Fully-convolutional AE (~200K params vs 27M in legacy FC-AE).

    Uses bilinear upsampling + conv instead of ConvTranspose2d to eliminate
    checkerboard artifacts, and ends with Sigmoid to match [0, 1] inputs.
    """

    def __init__(self, base_channels: int = 24, latent_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c1, 3, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c3, latent_channels, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(latent_channels, c3, 3, padding=1),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c3, c2, 3, padding=1),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c1, 3, padding=1),
            nn.BatchNorm2d(c1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@register_model("conv_ae")
class ConvAEDetector(BaseAnomalyModel):
    """Lightweight Convolutional AutoEncoder trained with L1 + SSIM loss."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._nets: dict[str, LightConvAutoEncoder] = {}

    def _build_net(self) -> LightConvAutoEncoder:
        return LightConvAutoEncoder(
            base_channels=int(self.params.get("base_channels", 24)),
            latent_channels=int(self.params.get("latent_channels", 32)),
        ).to(self.device)

    def _loss(self, recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        w_l1 = float(self.params.get("l1_weight", 0.5))
        w_ssim = float(self.params.get("ssim_weight", 0.5))
        return w_l1 * F.l1_loss(recon, x) + w_ssim * ssim_map_loss(recon, x).mean()

    def _fit_domain(
        self,
        domain: str,
        train_images: np.ndarray,
        val_images: np.ndarray | None = None,
    ) -> dict[str, Any]:
        torch.manual_seed(self.seed)
        if val_images is None or len(val_images) == 0:
            n_val = max(1, int(0.1 * len(train_images)))
            val_images = train_images[:n_val]
            train_images = train_images[n_val:]

        bs = int(self.params.get("batch_size", 16))
        epochs = int(self.params.get("epochs", 25))
        lr = float(self.params.get("lr", 1.5e-3))
        patience = int(self.params.get("early_stop_patience", 6))

        train_t = torch.from_numpy(train_images).unsqueeze(1)
        val_t = torch.from_numpy(val_images).unsqueeze(1)
        train_loader = DataLoader(TensorDataset(train_t), batch_size=bs, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_t), batch_size=bs, shuffle=False)

        net = self._build_net()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale = 0

        for epoch in range(1, epochs + 1):
            net.train()
            tr_losses: list[float] = []
            for (batch,) in train_loader:
                batch = batch.to(self.device)
                # Horizontal flip preserves horizontal busbars while doubling diversity
                if torch.rand(1).item() < 0.5:
                    batch = torch.flip(batch, dims=[3])
                loss = self._loss(net(batch), batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tr_losses.append(float(loss.item()))

            net.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for (batch,) in val_loader:
                    batch = batch.to(self.device)
                    val_losses.append(float(self._loss(net(batch), batch).item()))

            sched.step()
            tr_m = float(np.mean(tr_losses))
            val_m = float(np.mean(val_losses))
            logger.info(
                "[conv_ae:%s] Epoch %d/%d | train=%.5f | val=%.5f",
                domain,
                epoch,
                epochs,
                tr_m,
                val_m,
            )
            if val_m < best_val - 1e-5:
                best_val = val_m
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    logger.info(
                        "[conv_ae:%s] Early stop epoch %d/%d (best val=%.5f)",
                        domain,
                        epoch,
                        epochs,
                        best_val,
                    )
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self._nets[domain] = net
        n_params = sum(p.numel() for p in net.parameters())
        logger.info(
            "[conv_ae:%s] Done (%d params, best_val=%.5f)", domain, n_params, best_val
        )
        return {"best_val_loss": round(best_val, 6), "num_params": int(n_params)}

    def explain_domain(self, domain: str, image_0_1: np.ndarray) -> dict[str, np.ndarray]:
        """Return reconstruction and decomposed L1 / SSIM / Sobel error maps."""
        net = self._nets[domain]
        net.eval()
        with torch.no_grad():
            x = torch.from_numpy(image_0_1).unsqueeze(0).unsqueeze(0).to(self.device)
            recon = net(x)
            l1_err = torch.abs(recon - x).squeeze().cpu().numpy().astype(np.float32)
            ssim_err = ssim_map_loss(recon, x).squeeze().cpu().numpy().astype(np.float32)
            grad_err = (
                torch.abs(_sobel_mag_torch(recon) - _sobel_mag_torch(x))
                .squeeze()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            recon_np = recon.squeeze().cpu().numpy().astype(np.float32)
        return {
            "recon": recon_np,
            "l1_error": l1_err,
            "ssim_error": ssim_err,
            "grad_error": grad_err,
        }

    def gradcam_domain(self, domain: str, image_0_1: np.ndarray) -> np.ndarray:
        """Compute Encoder Grad-CAM heatmap highlighting regions driving recon loss."""
        net = self._nets[domain]
        net.eval()
        target_layer = net.encoder
        acts: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []

        fwd_handle = target_layer.register_forward_hook(lambda _m, _i, out: acts.append(out))
        bwd_handle = target_layer.register_full_backward_hook(
            lambda _m, _gi, go: grads.append(go[0])
        )
        try:
            x = torch.from_numpy(image_0_1).unsqueeze(0).unsqueeze(0).to(self.device)
            net.zero_grad()
            recon = net(x)
            err_map = 0.5 * torch.abs(recon - x) + 0.5 * ssim_map_loss(recon, x)
            # Focus gradient only on top-10% excess error pixels to suppress normal busbars
            thr = torch.quantile(err_map.detach(), 0.90)
            excess = torch.relu(err_map - thr)
            target = excess.sum() if excess.sum() > 0 else err_map.mean()
            target.backward()

            a = acts[0].detach()[0]
            g = grads[0].detach()[0]
            weights = g.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * a).sum(dim=0)).cpu().numpy().astype(np.float32)
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            net.zero_grad()

        h, w = image_0_1.shape
        cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        c_max = float(cam_up.max())
        return (cam_up / c_max).astype(np.float32) if c_max > 1e-8 else cam_up

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        net = self._nets[domain]
        net.eval()
        bs = int(self.params.get("batch_size", 16))
        w_l1 = float(self.params.get("l1_weight", 0.5))
        w_ssim = float(self.params.get("ssim_weight", 0.5))
        w_grad = float(self.params.get("grad_score_weight", 0.25))
        smooth_sigma = float(self.params.get("smooth_sigma", 1.0))

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), bs):
                batch = torch.from_numpy(images[start : start + bs]).unsqueeze(1).to(self.device)
                recon = net(batch)
                err = (
                    w_l1 * torch.abs(recon - batch)
                    + w_ssim * ssim_map_loss(recon, batch)
                    + w_grad * torch.abs(_sobel_mag_torch(recon) - _sobel_mag_torch(batch))
                )
                chunks.append(err.squeeze(1).cpu().numpy())

        out = np.concatenate(chunks, axis=0).astype(np.float32)
        if smooth_sigma > 0:
            for idx in range(len(out)):
                out[idx] = cv2.GaussianBlur(out[idx], (0, 0), smooth_sigma)
        return out

    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        torch.save(self._nets[domain].state_dict(), domain_dir / "model.pt")

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        net = self._build_net()
        net.load_state_dict(torch.load(domain_dir / "model.pt", map_location=self.device))
        net.eval()
        self._nets[domain] = net
