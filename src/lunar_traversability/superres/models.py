"""SR model zoo (PyTorch, ×12 native regime; ×4 supported for scale-degradation curves).

Two learned families chosen to span the *scientific* axis of this project — fidelity-oriented
regression vs hallucination-prone adversarial — plus bicubic as the honest floor:

* :class:`SRResNetU` — residual CNN (SRResNet/EDSR-style) with a **heteroscedastic head**
  (per-pixel mean + log-variance → aleatoric uncertainty) and body dropout kept active at test
  time (MC-dropout → epistemic uncertainty). Trained with Gaussian NLL after an L1 warm-up.
  Ensembling several seeds gives a deep-ensemble epistemic estimate as well.
* :class:`RRDBNet` — ESRGAN-style Residual-in-Residual Dense Block generator (smaller: fewer
  blocks, 8 GB VRAM), optionally adversarially fine-tuned with :class:`SRDiscriminator`
  (relativistic average GAN). This is the model *expected* to hallucinate plausible detail — it
  exists to stress the reliability layer, not to win PSNR.

SwinIR / diffusion SR are deliberately out of scope for the local-only compute budget; the
regression-vs-GAN contrast covers the failure-mode axis the paper studies (documented limitation).

Upsampling: ×12 = PixelShuffle ×3 → ×2 → ×2; ×4 = ×2 → ×2. Inputs/outputs are 1-channel [0,1].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _upsample_stages(scale: int) -> list[int]:
    stages = {2: [2], 3: [3], 4: [2, 2], 6: [3, 2], 8: [2, 2, 2], 12: [3, 2, 2]}
    if scale not in stages:
        raise ValueError(f"unsupported scale {scale}; supported: {sorted(stages)}")
    return stages[scale]


class _ResBlock(nn.Module):
    def __init__(self, ch: int, p_drop: float):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.drop = nn.Dropout2d(p_drop)

    def forward(self, x):
        h = F.relu(self.c1(x), inplace=True)
        h = self.drop(h)
        return x + self.c2(h)


class SRResNetU(nn.Module):
    """Residual CNN SR with heteroscedastic (mu, log-var) output and MC-dropout body.

    ``forward`` returns ``(mu, logvar)``, both at HR resolution. ``logvar`` is clamped for
    numerical stability. The global bicubic skip makes the network learn the residual detail.
    """

    def __init__(self, scale: int = 12, ch: int = 64, n_blocks: int = 12, p_drop: float = 0.1):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(1, ch, 3, padding=1)
        self.body = nn.Sequential(*[_ResBlock(ch, p_drop) for _ in range(n_blocks)])
        self.body_out = nn.Conv2d(ch, ch, 3, padding=1)
        ups = []
        for s in _upsample_stages(scale):
            ups += [nn.Conv2d(ch, ch * s * s, 3, padding=1), nn.PixelShuffle(s),
                    nn.ReLU(inplace=True)]
        self.up = nn.Sequential(*ups)
        self.to_mu = nn.Conv2d(ch, 1, 3, padding=1)
        self.to_logvar = nn.Conv2d(ch, 1, 3, padding=1)
        nn.init.constant_(self.to_logvar.bias, -4.0)  # start confident, calibrate during training

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        h = F.relu(self.head(x), inplace=True)
        h = h + self.body_out(self.body(h))
        h = self.up(h)
        mu = base + self.to_mu(h)
        logvar = torch.clamp(self.to_logvar(h), -8.0, 4.0)
        return mu, logvar


class _DenseBlock(nn.Module):
    def __init__(self, ch: int, growth: int = 32):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(ch + i * growth, growth, 3, padding=1) for i in range(4)])
        self.fuse = nn.Conv2d(ch + 4 * growth, ch, 3, padding=1)

    def forward(self, x):
        feats = [x]
        for c in self.convs:
            feats.append(F.leaky_relu(c(torch.cat(feats, 1)), 0.2, inplace=True))
        return x + 0.2 * self.fuse(torch.cat(feats, 1))


class _RRDB(nn.Module):
    def __init__(self, ch: int, growth: int = 32):
        super().__init__()
        self.blocks = nn.Sequential(*[_DenseBlock(ch, growth) for _ in range(3)])

    def forward(self, x):
        return x + 0.2 * self.blocks(x)


class RRDBNet(nn.Module):
    """ESRGAN-style generator (reduced depth for 8 GB VRAM). Returns the SR image only."""

    def __init__(self, scale: int = 12, ch: int = 64, n_blocks: int = 8, growth: int = 32):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(1, ch, 3, padding=1)
        self.body = nn.Sequential(*[_RRDB(ch, growth) for _ in range(n_blocks)])
        self.body_out = nn.Conv2d(ch, ch, 3, padding=1)
        ups = []
        for s in _upsample_stages(scale):
            ups += [nn.Conv2d(ch, ch * s * s, 3, padding=1), nn.PixelShuffle(s),
                    nn.LeakyReLU(0.2, inplace=True)]
        self.up = nn.Sequential(*ups)
        self.tail = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        h = self.head(x)
        h = h + self.body_out(self.body(h))
        return base + self.tail(self.up(h))


class SRDiscriminator(nn.Module):
    """SRGAN-style conv discriminator on HR patches (strided, spectral-norm for stability)."""

    def __init__(self, ch: int = 64):
        super().__init__()
        sn = nn.utils.spectral_norm

        def blk(cin, cout, stride):
            return nn.Sequential(sn(nn.Conv2d(cin, cout, 3, stride, 1)),
                                 nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(
            blk(1, ch, 1), blk(ch, ch, 2),
            blk(ch, ch * 2, 1), blk(ch * 2, ch * 2, 2),
            blk(ch * 2, ch * 4, 1), blk(ch * 4, ch * 4, 2),
            blk(ch * 4, ch * 8, 1), blk(ch * 8, ch * 8, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), sn(nn.Linear(ch * 8, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-pixel Gaussian negative log-likelihood (Kendall & Gal heteroscedastic loss)."""
    return (0.5 * torch.exp(-logvar) * (target - mu) ** 2 + 0.5 * logvar).mean()
