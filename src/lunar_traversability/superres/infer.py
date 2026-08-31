"""Inference with decomposed per-pixel uncertainty (the input to the reliability layer, C1).

:func:`sr_with_uncertainty` runs a heteroscedastic MC-dropout model K times with dropout active
(Kendall & Gal decomposition):

* **aleatoric** variance  = mean over samples of the predicted variance ``exp(logvar)``
  (irreducible: sensor noise, genuinely unresolvable sub-pixel detail);
* **epistemic** variance  = variance over samples of the predicted mean
  (model ignorance: exactly where hallucination lives);
* **total** = aleatoric + epistemic.

:func:`ensemble_sr_with_uncertainty` pools several independently trained members: epistemic then
also includes cross-seed disagreement (deep-ensemble term). For the GAN model (no uncertainty
head), only a point prediction exists — that asymmetry is part of the paper's story.

All functions take/return numpy float32 (H, W) in the stretched [0,1] domain and are tile-based;
callers stitch tiles (see hazard/ and scripts/).
"""
from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray


def _enable_dropout(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
            m.train()


@torch.no_grad()
def sr_with_uncertainty(
    model: torch.nn.Module, lr: NDArray, *, mc_samples: int = 16, device: str = "cuda",
) -> dict[str, NDArray]:
    """MC-dropout heteroscedastic inference on one LR tile → mean / aleatoric / epistemic maps."""
    model.eval()
    _enable_dropout(model)
    x = torch.from_numpy(lr.astype(np.float32)[None, None]).to(device)
    mus, alea = [], []
    for _ in range(mc_samples):
        mu, logvar = model(x)
        mus.append(mu[0, 0].float().cpu().numpy())
        alea.append(np.exp(logvar[0, 0].float().cpu().numpy()))
    mus = np.stack(mus)
    aleatoric = np.mean(alea, axis=0)
    epistemic = np.var(mus, axis=0)
    return dict(
        mean=mus.mean(axis=0).astype(np.float32),
        aleatoric_var=aleatoric.astype(np.float32),
        epistemic_var=epistemic.astype(np.float32),
        total_var=(aleatoric + epistemic).astype(np.float32),
    )


@torch.no_grad()
def ensemble_sr_with_uncertainty(
    models: list[torch.nn.Module], lr: NDArray, *, mc_samples: int = 8, device: str = "cuda",
) -> dict[str, NDArray]:
    """Deep-ensemble + MC-dropout inference: pools per-member MC estimates (mixture moments)."""
    member_means, member_alea, member_epi = [], [], []
    for m in models:
        out = sr_with_uncertainty(m, lr, mc_samples=mc_samples, device=device)
        member_means.append(out["mean"])
        member_alea.append(out["aleatoric_var"])
        member_epi.append(out["epistemic_var"])
    means = np.stack(member_means)
    grand = means.mean(axis=0)
    aleatoric = np.mean(member_alea, axis=0)
    # law of total variance across the mixture: within-member MC var + between-member disagreement
    epistemic = np.mean(member_epi, axis=0) + np.var(means, axis=0)
    return dict(
        mean=grand.astype(np.float32),
        aleatoric_var=aleatoric.astype(np.float32),
        epistemic_var=epistemic.astype(np.float32),
        total_var=(aleatoric + epistemic).astype(np.float32),
    )


@torch.no_grad()
def sr_point(model: torch.nn.Module, lr: NDArray, *, device: str = "cuda") -> NDArray:
    """Point prediction for models without an uncertainty head (RRDB / GAN)."""
    model.eval()
    x = torch.from_numpy(lr.astype(np.float32)[None, None]).to(device)
    out = model(x)
    sr = out[0] if isinstance(out, tuple) else out
    return sr[0, 0].float().cpu().numpy().astype(np.float32)
