"""Training loops for the SR zoo (local 8 GB GPU; AMP; cosine LR; checkpointed).

Two entry points:

* :func:`train_srresnet_u` — heteroscedastic SRResNetU. L1 warm-up epochs (stabilises the mean
  before the NLL can down-weight hard pixels), then Gaussian NLL. Different ``seed`` values give
  independent ensemble members.
* :func:`train_rrdb` — RRDBNet. Stage 1 (``gan_weight=0``) is plain L1 (PSNR-oriented ESRGAN
  "pretrain"); stage 2 resumes from a checkpoint with relativistic-average GAN loss added — the
  hallucination-prone configuration the reliability layer is meant to catch. No VGG perceptual
  term (torchvision unavailable locally); documented as a limitation, and irrelevant to the
  fidelity-vs-hallucination contrast the paper studies.

Checkpoints land in ``checkpoints/<name>/`` as ``last.pt`` (resumable) and ``best.pt`` (by val
PSNR of the mean prediction). Metrics stream to ``history.csv`` for the paper's training curves.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lunar_traversability.superres.dataset import OhrcSrDataset
from lunar_traversability.superres.models import RRDBNet, SRDiscriminator, SRResNetU, gaussian_nll


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a.clamp(0, 1), b.clamp(0, 1)).item()
    return 99.0 if mse == 0 else 10.0 * math.log10(1.0 / mse)


def _loaders(tiles_dir: str | Path, scale: int, hr_size: int, batch: int,
             workers: int, seed: int) -> tuple[DataLoader, DataLoader]:
    tr = OhrcSrDataset(tiles_dir, "train", scale=scale, hr_size=hr_size, seed=seed)
    va = OhrcSrDataset(tiles_dir, "val", scale=scale, hr_size=hr_size, augment=False, seed=0)
    return (
        DataLoader(tr, batch_size=batch, shuffle=True, num_workers=workers,
                   pin_memory=True, drop_last=True, persistent_workers=workers > 0),
        DataLoader(va, batch_size=batch, shuffle=False, num_workers=max(1, workers // 2),
                   pin_memory=True, persistent_workers=workers > 0),
    )


def _validate_mu(model, va, device) -> float:
    model.eval()
    scores = []
    with torch.no_grad():
        for lr, hr in va:
            lr, hr = lr.to(device), hr.to(device)
            out = model(lr)
            mu = out[0] if isinstance(out, tuple) else out
            scores.append(_psnr(mu, hr))
    return float(np.mean(scores))


def _ckpt_io(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = out_dir / "history.csv"
    if not hist.exists():
        hist.write_text("epoch,train_loss,val_psnr,lr,seconds\n")

    def log(epoch, loss, psnr, lr, secs):
        with hist.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{loss:.5f}", f"{psnr:.3f}", f"{lr:.2e}", int(secs)])
    return log


def train_srresnet_u(
    tiles_dir: str | Path, out_dir: str | Path, *, scale: int = 12, hr_size: int = 192,
    epochs: int = 60, warmup_l1_epochs: int = 10, batch: int = 16, lr: float = 2e-4,
    workers: int = 4, seed: int = 0, device: str = "cuda",
) -> Path:
    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    tr, va = _loaders(tiles_dir, scale, hr_size, batch, workers, seed)
    model = SRResNetU(scale=scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(device)
    log = _ckpt_io(out_dir)

    start_epoch, best = 0, -1.0
    last = out_dir / "last.pt"
    if last.exists():  # resume
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best = state["epoch"] + 1, state["best"]

    for epoch in range(start_epoch, epochs):
        model.train()
        t0, losses = time.time(), []
        for lr_t, hr_t in tr:
            lr_t, hr_t = lr_t.to(device, non_blocking=True), hr_t.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device):
                mu, logvar = model(lr_t)
                if epoch < warmup_l1_epochs:
                    loss = F.l1_loss(mu, hr_t)
                else:
                    loss = gaussian_nll(mu, logvar, hr_t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        psnr = _validate_mu(model, va, device)
        log(epoch, float(np.mean(losses)), psnr, sched.get_last_lr()[0], time.time() - t0)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                     scaler=scaler.state_dict(), epoch=epoch, best=best,
                     config=dict(arch="SRResNetU", scale=scale, seed=seed))
        torch.save(state, last)
        if psnr > best:
            best = psnr
            state["best"] = best
            torch.save(state, out_dir / "best.pt")
    return out_dir / "best.pt"


def train_rrdb(
    tiles_dir: str | Path, out_dir: str | Path, *, scale: int = 12, hr_size: int = 192,
    epochs: int = 40, batch: int = 8, lr: float = 1e-4, gan_weight: float = 0.0,
    init_from: str | Path | None = None, workers: int = 4, seed: int = 0,
    device: str = "cuda",
) -> Path:
    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    tr, va = _loaders(tiles_dir, scale, hr_size, batch, workers, seed)
    model = RRDBNet(scale=scale).to(device)
    if init_from:
        state = torch.load(init_from, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    disc = SRDiscriminator().to(device) if gan_weight > 0 else None
    opt_g = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr) if disc else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs)
    scaler = torch.amp.GradScaler(device)
    log = _ckpt_io(out_dir)
    bce = torch.nn.BCEWithLogitsLoss()

    start_epoch, best = 0, -1.0
    last = out_dir / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt_g.load_state_dict(state["opt_g"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        if disc and state.get("disc"):
            disc.load_state_dict(state["disc"])
            opt_d.load_state_dict(state["opt_d"])
        start_epoch, best = state["epoch"] + 1, state["best"]

    for epoch in range(start_epoch, epochs):
        model.train()
        t0, losses = time.time(), []
        for lr_t, hr_t in tr:
            lr_t, hr_t = lr_t.to(device, non_blocking=True), hr_t.to(device, non_blocking=True)
            # --- generator ---
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast(device):
                sr = model(lr_t)
                loss = F.l1_loss(sr, hr_t)
                if disc is not None:
                    d_real = disc(hr_t).detach()
                    d_fake = disc(sr)
                    # relativistic average GAN (ESRGAN) generator loss
                    loss_g_gan = 0.5 * (
                        bce(d_fake - d_real.mean(), torch.ones_like(d_fake))
                        + bce(d_real - d_fake.mean(), torch.zeros_like(d_real)))
                    loss = loss + gan_weight * loss_g_gan
            scaler.scale(loss).backward()
            scaler.step(opt_g)
            scaler.update()
            losses.append(loss.item())
            # --- discriminator ---
            if disc is not None:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast(device):
                    d_real = disc(hr_t)
                    d_fake = disc(sr.detach())
                    loss_d = 0.5 * (
                        bce(d_real - d_fake.mean(), torch.ones_like(d_real))
                        + bce(d_fake - d_real.mean(), torch.zeros_like(d_fake)))
                scaler.scale(loss_d).backward()
                scaler.step(opt_d)
                scaler.update()
        sched.step()
        psnr = _validate_mu(model, va, device)
        log(epoch, float(np.mean(losses)), psnr, sched.get_last_lr()[0], time.time() - t0)
        state = dict(model=model.state_dict(), opt_g=opt_g.state_dict(), sched=sched.state_dict(),
                     scaler=scaler.state_dict(), epoch=epoch, best=best,
                     disc=disc.state_dict() if disc else None,
                     opt_d=opt_d.state_dict() if opt_d else None,
                     config=dict(arch="RRDBNet", scale=scale, gan_weight=gan_weight, seed=seed))
        torch.save(state, last)
        if psnr > best:
            best = psnr
            state["best"] = best
            torch.save(state, out_dir / "best.pt")
    return out_dir / "best.pt"
