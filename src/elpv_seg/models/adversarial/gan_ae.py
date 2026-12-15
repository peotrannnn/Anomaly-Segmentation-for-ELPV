"""Optional Adversarial AutoEncoder (f-AnoGAN-lite) plugin."""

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
from elpv_seg.models.reconstruction.conv_ae import LightConvAutoEncoder, ssim_map_loss
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


class PatchDiscriminator(nn.Module):
    """Compact PatchGAN discriminator returning intermediate features + patch logits."""

    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.f1 = nn.Sequential(nn.Conv2d(1, c1, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True))
        self.f2 = nn.Sequential(
            nn.Conv2d(c1, c2, 4, 2, 1),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.f3 = nn.Sequential(
            nn.Conv2d(c2, c3, 4, 2, 1),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Conv2d(c3, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.f3(self.f2(self.f1(x)))
        return self.head(h), h


@register_model("gan_ae")
class GanAEDetector(BaseAnomalyModel):
    """Adversarial AutoEncoder combining L1+SSIM reconstruction with PatchGAN feature loss."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pairs: dict[str, tuple[LightConvAutoEncoder, PatchDiscriminator]] = {}

    def _build_pair(self) -> tuple[LightConvAutoEncoder, PatchDiscriminator]:
        gen = LightConvAutoEncoder(
            base_channels=int(self.params.get("base_channels", 24)),
            latent_channels=int(self.params.get("latent_channels", 32)),
        ).to(self.device)
        disc = PatchDiscriminator(base_channels=16).to(self.device)
        return gen, disc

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
        lr_g = float(self.params.get("lr_g", 1e-3))
        lr_d = float(self.params.get("lr_d", 4e-4))
        adv_w = float(self.params.get("adv_weight", 0.05))
        patience = int(self.params.get("early_stop_patience", 8))

        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_images).unsqueeze(1)),
            batch_size=bs,
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(val_images).unsqueeze(1)),
            batch_size=bs,
            shuffle=False,
        )

        gen, disc = self._build_pair()
        opt_g = torch.optim.AdamW(gen.parameters(), lr=lr_g, betas=(0.5, 0.999))
        opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=(0.5, 0.999))

        best_val = float("inf")
        best_g: dict[str, torch.Tensor] | None = None
        best_d: dict[str, torch.Tensor] | None = None
        stale = 0

        for epoch in range(1, epochs + 1):
            gen.train()
            disc.train()
            for (real,) in loader:
                real = real.to(self.device)
                if torch.rand(1).item() < 0.5:
                    real = torch.flip(real, dims=[3])
                fake = gen(real)

                # Discriminator hinge step
                real_logits, _ = disc(real)
                fake_logits, _ = disc(fake.detach())
                loss_d = 0.5 * (
                    F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()
                )
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

                # Generator reconstruction + adversarial + feature matching step
                fake_logits, fake_feat = disc(fake)
                with torch.no_grad():
                    _, real_feat = disc(real)
                rec_loss = 0.5 * F.l1_loss(fake, real) + 0.5 * ssim_map_loss(fake, real).mean()
                feat_loss = F.l1_loss(fake_feat, real_feat)
                loss_g = rec_loss + adv_w * (-fake_logits.mean() + feat_loss)
                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()

            gen.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for (batch,) in val_loader:
                    batch = batch.to(self.device)
                    rec = gen(batch)
                    val_losses.append(
                        float(
                            0.5 * F.l1_loss(rec, batch)
                            + 0.5 * ssim_map_loss(rec, batch).mean()
                        )
                    )
            val_m = float(np.mean(val_losses))
            logger.info("[gan_ae:%s] Epoch %d/%d | val_rec=%.5f", domain, epoch, epochs, val_m)
            if val_m < best_val - 1e-5:
                best_val = val_m
                best_g = {k: v.cpu().clone() for k, v in gen.state_dict().items()}
                best_d = {k: v.cpu().clone() for k, v in disc.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_g is not None and best_d is not None:
            gen.load_state_dict(best_g)
            disc.load_state_dict(best_d)
        gen.eval()
        disc.eval()
        self._pairs[domain] = (gen, disc)
        logger.info("[gan_ae:%s] Done (best_val_rec=%.5f)", domain, best_val)
        return {"best_val_rec": round(best_val, 6)}

    def explain_domain(self, domain: str, image_0_1: np.ndarray) -> dict[str, np.ndarray]:
        """Return GAN reconstruction, pixel rec error, and discriminator feature error."""
        gen, disc = self._pairs[domain]
        gen.eval()
        disc.eval()
        with torch.no_grad():
            x = torch.from_numpy(image_0_1).unsqueeze(0).unsqueeze(0).to(self.device)
            recon = gen(x)
            _, real_feat = disc(x)
            _, fake_feat = disc(recon)
            rec_err = (0.5 * torch.abs(recon - x) + 0.5 * ssim_map_loss(recon, x)).squeeze()
            feat_err = torch.mean(torch.abs(real_feat - fake_feat), dim=1, keepdim=True)
            feat_up = F.interpolate(
                feat_err, size=x.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze()
        return {
            "recon": recon.squeeze().cpu().numpy().astype(np.float32),
            "rec_error": rec_err.cpu().numpy().astype(np.float32),
            "feat_error": feat_up.cpu().numpy().astype(np.float32),
        }

    def gradcam_domain(self, domain: str, image_0_1: np.ndarray) -> np.ndarray:
        """Compute Generator Encoder Grad-CAM from reconstruction + feature loss."""
        gen, disc = self._pairs[domain]
        gen.eval()
        disc.eval()
        acts: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []

        fwd_handle = gen.encoder.register_forward_hook(lambda _m, _i, out: acts.append(out))
        bwd_handle = gen.encoder.register_full_backward_hook(
            lambda _m, _gi, go: grads.append(go[0])
        )
        try:
            x = torch.from_numpy(image_0_1).unsqueeze(0).unsqueeze(0).to(self.device)
            gen.zero_grad()
            recon = gen(x)
            with torch.no_grad():
                _, real_feat = disc(x)
            _, fake_feat = disc(recon)
            rec_map = 0.5 * torch.abs(recon - x) + 0.5 * ssim_map_loss(recon, x)
            feat_err = torch.mean(torch.abs(real_feat - fake_feat), dim=1, keepdim=True)
            feat_up = F.interpolate(
                feat_err, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
            err_map = rec_map + 0.25 * feat_up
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
            gen.zero_grad()

        h, w = image_0_1.shape
        cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        c_max = float(cam_up.max())
        return (cam_up / c_max).astype(np.float32) if c_max > 1e-8 else cam_up

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        gen, disc = self._pairs[domain]
        gen.eval()
        disc.eval()
        bs = int(self.params.get("batch_size", 16))
        smooth_sigma = float(self.params.get("smooth_sigma", 1.0))

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), bs):
                batch = torch.from_numpy(images[start : start + bs]).unsqueeze(1).to(self.device)
                recon = gen(batch)
                _, real_feat = disc(batch)
                _, fake_feat = disc(recon)
                rec_err = 0.5 * torch.abs(recon - batch) + 0.5 * ssim_map_loss(recon, batch)
                feat_err = torch.mean(torch.abs(real_feat - fake_feat), dim=1, keepdim=True)
                feat_up = F.interpolate(
                    feat_err, size=batch.shape[-2:], mode="bilinear", align_corners=False
                )
                combined = rec_err + 0.25 * feat_up
                chunks.append(combined.squeeze(1).cpu().numpy())

        out = np.concatenate(chunks, axis=0).astype(np.float32)
        if smooth_sigma > 0:
            for idx in range(len(out)):
                out[idx] = cv2.GaussianBlur(out[idx], (0, 0), smooth_sigma)
        return out

    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        gen, disc = self._pairs[domain]
        torch.save({"gen": gen.state_dict(), "disc": disc.state_dict()}, domain_dir / "gan.pt")

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        gen, disc = self._build_pair()
        ckpt = torch.load(domain_dir / "gan.pt", map_location=self.device)
        gen.load_state_dict(ckpt["gen"])
        disc.load_state_dict(ckpt["disc"])
        gen.eval()
        disc.eval()
        self._pairs[domain] = (gen, disc)
