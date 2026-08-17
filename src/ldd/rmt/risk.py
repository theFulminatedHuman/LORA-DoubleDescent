"""Closed-form prediction of the test risk of a rank-``r`` adapter.

Decomposition
-------------
Write the whitened estimate as the rank-``r`` truncation of ``M = S + N``. Each
direction falls into one of three buckets, and the asymptotic risk is the sum of
their contributions:

1. **Retained signal** (``k <= min(r, r*)``) -- the fitted direction is tilted
   away from the truth by the BBP overlaps, contributing
   ``sv_hat**2 + theta**2 - 2 sv_hat theta a b``. Below the BBP threshold the
   overlaps vanish and this degrades continuously to ``edge**2 + theta**2``:
   retaining an undetectable spike costs bulk energy *and* still misses the
   signal, so no special-casing is needed.
2. **Retained noise** (``r* < k <= r``) -- pure variance, contributing the square
   of the ``k``-th MP bulk singular value. This term punishes over-ranking.
3. **Dropped signal** (``r < k <= r*``) -- pure bias, contributing ``theta**2``.

Bucket 3 falls with ``r`` and bucket 2 rises with ``r``; their sum is the U-curve
that rank sweeps actually trace out.
"""

from __future__ import annotations

import numpy as np

from .mp import noise_singular_values
from .predict import noise_scale
from .spiked import (
    bbp_threshold,
    observed_singular_value,
    overlap_left,
    overlap_right,
)

__all__ = ["risk_curve", "risk_at_rank", "RiskTerms"]


class RiskTerms(dict):
    """Per-rank breakdown of the risk into bias / variance / distortion."""

    @property
    def total(self) -> np.ndarray:
        return self["total"]


def risk_curve(
    theta: np.ndarray,
    m: int,
    d: int,
    sigma: float,
    n: int,
    ranks: np.ndarray | None = None,
) -> RiskTerms:
    """Predicted excess test risk ``E_x || (dW_hat_r - dW_star) x ||**2`` vs rank.

    Parameters mirror the fine-tuning problem: ``theta`` are the singular values
    of the whitened true update ``dW_star Sigma**0.5``, ``m`` the output width,
    ``d`` the input width, ``sigma`` the label-noise scale and ``n`` the number of
    fine-tuning examples.
    """
    theta = np.sort(np.atleast_1d(np.asarray(theta, dtype=float)))[::-1]
    p = min(m, d)
    if ranks is None:
        ranks = np.arange(0, p + 1)
    ranks = np.asarray(ranks, dtype=int)

    s = noise_scale(sigma, n, d)
    tc = bbp_threshold(m, d, s)

    # Cost of retaining signal direction k, uniformly valid across the threshold.
    sv_hat = observed_singular_value(theta, m, d, s)
    a = np.sqrt(overlap_left(theta, m, d, s))
    b = np.sqrt(overlap_right(theta, m, d, s))
    retained_signal_cost = sv_hat**2 + theta**2 - 2.0 * sv_hat * theta * a * b

    # Cost of retaining a pure-noise direction: the MP bulk, decreasing order.
    bulk = noise_singular_values(m, d, s)

    r_star = len(theta)
    total = np.empty(len(ranks), dtype=float)
    bias = np.empty_like(total)
    var = np.empty_like(total)
    dist = np.empty_like(total)

    for i, r in enumerate(ranks):
        n_sig = int(min(r, r_star))
        n_noise = int(min(max(0, r - r_star), len(bulk)))
        bias[i] = float(np.sum(theta[n_sig:] ** 2))
        var[i] = float(np.sum(bulk[:n_noise] ** 2)) if n_noise > 0 else 0.0
        dist[i] = float(np.sum(retained_signal_cost[:n_sig]))
        total[i] = bias[i] + var[i] + dist[i]

    return RiskTerms(
        rank=ranks,
        total=total,
        bias=bias,
        variance=var,
        distortion=dist,
        theta_c=tc,
        noise_scale=s,
    )


def risk_at_rank(theta: np.ndarray, m: int, d: int, sigma: float, n: int, r: int) -> float:
    """Convenience scalar wrapper around :func:`risk_curve`."""
    return float(risk_curve(theta, m, d, sigma, n, ranks=np.array([r]))["total"][0])
