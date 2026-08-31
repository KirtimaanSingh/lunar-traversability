"""C1 — conformal hazard-reliability: distribution-free tri-state hazard labels.

Setup. A hazard detector applied to a super-resolved image yields a per-cell hazard score
``s ∈ [0, 1]``; the SR model yields a per-cell reconstruction uncertainty ``u ≥ 0``; held-out
OHRC-derived ground truth gives binary labels ``y`` on a calibration set. We want per-cell output

    confirmed-hazard  /  uncertain (possible hallucination)  /  safe

with a *distribution-free* error guarantee, and we want the guarantee to be honest about where the
SR is untrustworthy.

Method: **class-conditional (Mondrian) split conformal prediction, additionally binned by SR
uncertainty.** For each uncertainty bin ``b`` and each class we compute a conformal quantile on
calibration cells of that class in that bin:

* hazard-side threshold ``q_haz[b]`` = the ⌈(n+1)(1−α)⌉/n quantile of ``1 − s`` over cells with
  ``y = 1`` in bin ``b``  → the prediction set contains "hazard" iff ``1 − s ≤ q_haz[b]``;
* safe-side threshold ``q_safe[b]`` similarly over ``s`` for cells with ``y = 0`` → the set
  contains "safe" iff ``s ≤ q_safe[b]``.

Under exchangeability of calibration and test cells within a (class, bin) stratum, each true class
is in the prediction set with probability ≥ 1 − α (standard split-conformal bound). Cells whose set
is {hazard} are *confirmed-hazard*; {safe} → *safe*; sets of size 2 or 0 → *uncertain*. Binning by
``u`` makes the guarantee conditional on SR trustworthiness: in high-uncertainty bins the
calibrated thresholds naturally widen until nearly everything is flagged uncertain — which is
exactly the honest behaviour a safety-critical map needs.

Caveats owned in the paper (not hidden here): neighbouring cells are spatially correlated, so
exchangeability is approximate; we therefore *empirically validate* realised coverage on held-out
strips (:func:`empirical_coverage`), and we measure coverage degradation under the synthetic→real
TMC distribution shift instead of assuming it away.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

SAFE, UNCERTAIN, HAZARD = 0, 1, 2  # tri-state output codes


def conformal_quantile(scores: NDArray, alpha: float) -> float:
    """Finite-sample split-conformal quantile: ⌈(n+1)(1−α)⌉/n empirical quantile of ``scores``.

    Returns ``inf`` when the stratum is too small for the requested level (n < ceil(1/α − 1)),
    which makes the corresponding class *always* enter the prediction set — the conservative,
    honest behaviour for under-populated strata.
    """
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


@dataclass
class MondrianConformalHazard:
    """Class-conditional split-conformal calibrator, stratified by SR-uncertainty bins."""

    alpha: float = 0.1
    n_bins: int = 3
    bin_edges: NDArray | None = None            # learned from calibration u (quantile bins)
    q_hazard: NDArray = field(default=None)     # per-bin hazard-side thresholds
    q_safe: NDArray = field(default=None)       # per-bin safe-side thresholds
    n_cal: NDArray = field(default=None)        # per-bin (n_hazard, n_safe) calibration counts

    def _bin(self, u: NDArray) -> NDArray:
        return np.clip(np.digitize(u, self.bin_edges), 0, self.n_bins - 1)

    def fit(self, scores: NDArray, unc: NDArray, labels: NDArray) -> "MondrianConformalHazard":
        """Calibrate thresholds. ``scores``/``unc``/``labels`` are flat arrays over cells."""
        s = np.asarray(scores, float).ravel()
        u = np.asarray(unc, float).ravel()
        y = np.asarray(labels).ravel().astype(bool)
        if not (s.size == u.size == y.size):
            raise ValueError("scores, unc, labels must have equal length")
        # interior edges of quantile bins over calibration uncertainty
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.bin_edges = np.quantile(u, qs) if self.n_bins > 1 else np.array([])
        b = self._bin(u)
        self.q_hazard = np.empty(self.n_bins)
        self.q_safe = np.empty(self.n_bins)
        self.n_cal = np.empty((self.n_bins, 2), dtype=int)
        for i in range(self.n_bins):
            in_bin = b == i
            self.q_hazard[i] = conformal_quantile(1.0 - s[in_bin & y], self.alpha)
            self.q_safe[i] = conformal_quantile(s[in_bin & ~y], self.alpha)
            self.n_cal[i] = [(in_bin & y).sum(), (in_bin & ~y).sum()]
        return self

    def prediction_sets(self, scores: NDArray, unc: NDArray) -> tuple[NDArray, NDArray]:
        """Boolean membership maps ``(hazard_in_set, safe_in_set)`` with input shape preserved."""
        s = np.asarray(scores, float)
        b = self._bin(np.asarray(unc, float))
        hazard_in = (1.0 - s) <= self.q_hazard[b]
        safe_in = s <= self.q_safe[b]
        return hazard_in, safe_in

    def classify(self, scores: NDArray, unc: NDArray) -> NDArray:
        """Tri-state map: HAZARD iff set=={hazard}, SAFE iff set=={safe}, else UNCERTAIN."""
        hazard_in, safe_in = self.prediction_sets(scores, unc)
        out = np.full(np.shape(scores), UNCERTAIN, dtype=np.int8)
        out[hazard_in & ~safe_in] = HAZARD
        out[safe_in & ~hazard_in] = SAFE
        return out


def empirical_coverage(
    calib: MondrianConformalHazard, scores: NDArray, unc: NDArray, labels: NDArray,
) -> dict:
    """Realised per-class coverage (overall and per uncertainty bin) on held-out data.

    Coverage of class c = fraction of true-class-c cells whose prediction set contains c. The
    paper's E4 compares these numbers to the nominal 1−α, in-domain and under domain shift.
    """
    s = np.asarray(scores, float).ravel()
    u = np.asarray(unc, float).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    hazard_in, safe_in = calib.prediction_sets(s, u)
    b = calib._bin(u)
    per_bin = []
    for i in range(calib.n_bins):
        ib = b == i
        per_bin.append(dict(
            bin=i,
            n_hazard=int((ib & y).sum()), n_safe=int((ib & ~y).sum()),
            cov_hazard=float(hazard_in[ib & y].mean()) if (ib & y).any() else np.nan,
            cov_safe=float(safe_in[ib & ~y].mean()) if (ib & ~y).any() else np.nan,
            frac_uncertain=float((hazard_in[ib] == safe_in[ib]).mean()) if ib.any() else np.nan,
        ))
    return dict(
        nominal=1.0 - calib.alpha,
        cov_hazard=float(hazard_in[y].mean()) if y.any() else np.nan,
        cov_safe=float(safe_in[~y].mean()) if (~y).any() else np.nan,
        frac_uncertain=float((hazard_in == safe_in).mean()),
        per_bin=per_bin,
    )
