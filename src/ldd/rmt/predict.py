"""Rank-selection predictions: the practical output of the theory.

Three quantities, in increasing order of how much they surprise people:

``effective_dimension``
    ``d_eff = (tr Sigma)**2 / ||Sigma||_F**2``, the participation ratio of the
    base model's feature covariance. A base model whose features decay quickly
    has a small ``d_eff`` regardless of its nominal width.

``optimal_rank``
    The BBP rule: keep exactly the spikes that clear the detection threshold.
    Directions below it contribute pure variance, so the optimal rank *saturates*
    as ``n`` grows -- it does not keep climbing.

``interpolation_rank`` / ``peak_is_reachable``
    Where a genuine double-descent peak would have to sit, and the no-go result
    saying that for a single linear adapter it never sits in the interior.
"""

from __future__ import annotations

import numpy as np

from .spiked import bbp_threshold

__all__ = [
    "effective_dimension",
    "noise_scale",
    "optimal_rank",
    "critical_sample_size",
    "interpolation_rank",
    "peak_is_reachable",
    "equivalent_ridge",
]


def effective_dimension(sigma_eigs: np.ndarray) -> float:
    """Participation ratio ``(tr Sigma)**2 / ||Sigma||_F**2`` of the feature covariance.

    Equals ``d`` for isotropic features and collapses toward ``1`` for a spectrum
    dominated by a few directions. For a power law ``lambda_j ~ j**-alpha`` it
    tends to a *constant* independent of ``d`` once ``alpha > 1/2``, which is why
    widening the base model does not by itself change the rank at which the
    variance term turns on.
    """
    lam = np.asarray(sigma_eigs, dtype=float)
    if np.any(lam < 0):
        raise ValueError("covariance eigenvalues must be non-negative")
    fro_sq = float(np.sum(lam**2))
    if fro_sq == 0.0:
        return 0.0
    return float(np.sum(lam) ** 2 / fro_sq)


def noise_scale(sigma: float, n: int, d: int | None = None) -> float:
    """Effective noise level of the whitened OLS adapter.

    The naive scale is ``sigma / sqrt(n)``, but the OLS error matrix is
    ``N = E X^T (X X^T)^{-1}``, whose entries have variance
    ``sigma**2 * E[(X X^T)^{-1}_jj] = sigma**2 / (n - d - 1)`` by the inverse-Wishart
    mean. Ignoring this correction under-predicts the variance term by a factor
    ``n / (n - d - 1)`` -- fully a factor of two at ``n = 2d``. Verified to better
    than 1% in ``tests/test_rmt.py::test_ols_noise_scale``.

    Falls back to ``sigma / sqrt(n)`` when ``d`` is unknown or ``n <= d + 1``, where
    the fit is row-space determined and this expansion does not apply.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if d is None or n <= d + 1:
        return float(sigma) / np.sqrt(n)
    return float(sigma) / np.sqrt(n - d - 1)


def optimal_rank(theta: np.ndarray, m: int, d: int, sigma: float, n: int) -> int:
    """Number of adapter directions worth keeping: ``#{k : theta_k > theta_c}``.

    This is the headline rank-selection rule. Because ``theta_c`` shrinks like
    ``1/sqrt(n)``, the optimal rank is *monotone non-decreasing in the size of
    the fine-tuning set* and saturates at the true rank of the update.
    """
    tc = bbp_threshold(m, d, noise_scale(sigma, n, d))
    return int(np.sum(np.asarray(theta, dtype=float) > tc))


def critical_sample_size(theta_k: float, m: int, d: int, sigma: float) -> float:
    """Smallest ``n`` at which a spike of strength ``theta_k`` becomes detectable.

    Inverting the *corrected* threshold ``theta_k > sigma (m d)**0.25 / sqrt(n - d - 1)``
    gives

        n_c = sigma**2 sqrt(m d) / theta_k**2  +  d + 1.

    The first term is the statistical cost of resolving the direction -- halve a
    direction's strength and you need four times the data -- and the ``d + 1``
    offset is the price of estimating the regression itself. Inverting the naive
    ``sigma/sqrt(n)`` threshold instead drops that offset and disagrees with
    :func:`optimal_rank` near the boundary.
    """
    if theta_k <= 0:
        return float("inf")
    return float(sigma**2 * np.sqrt(m * d) / theta_k**2 + d + 1)


def interpolation_rank(n: int, m: int, d_eff: float) -> float | None:
    """Rank at which the adapter's degrees of freedom equal the constraint count.

    The rank-``r`` fit's image has dimension ``r (m + n_tilde - r)`` with
    ``n_tilde = min(n, d_eff)``; the fine-tuning set imposes ``n * m`` constraints.
    Solving ``r (m + n_tilde - r) = n m`` for the smaller root gives

        r* = [ (m + n_tilde) - sqrt((m + n_tilde)**2 - 4 m n) ] / 2.

    Returns ``None`` when the discriminant is negative, i.e. when the adapter
    cannot interpolate at any rank. Note the consistency check: for ``n <= d_eff``
    this collapses exactly to ``r* = min(m, n)``.
    """
    n_tilde = min(float(n), float(d_eff))
    disc = (m + n_tilde) ** 2 - 4.0 * m * n
    if disc < 0:
        return None
    return float(((m + n_tilde) - np.sqrt(disc)) / 2.0)


def peak_is_reachable(n: int, m: int, d_eff: float, r_max: int | None = None) -> bool:
    """Whether a double-descent peak can appear inside the rank sweep at all.

    For a *single* linear adapter the answer is essentially always ``False`` in
    the interior: ``max_r r(m + d - r) >= n m`` requires ``n <= d``, and in that
    regime the fit is already determined by the row space of the design, so the
    risk curve saturates at ``r = min(m, n)`` instead of descending again. A
    genuine interior peak therefore requires either many composed adapters or a
    non-linear model -- see ``docs/theory.md`` section 4.
    """
    r_star = interpolation_rank(n, m, d_eff)
    if r_star is None:
        return False
    cap = float(min(m, d_eff) if r_max is None else r_max)
    return 0.0 < r_star < cap


def equivalent_ridge(singular_values: np.ndarray, r: int) -> float:
    """Ridge penalty ``lambda`` whose effective d.o.f. matches a rank-``r`` truncation.

    Hard rank truncation and ridge are two points on the same shrinkage family.
    Matching effective degrees of freedom, ``sum_i sv_i**2 / (sv_i**2 + lambda) = r``,
    turns a rank budget into an interpretable regularisation strength: this is the
    precise sense in which "LoRA rank is a regulariser, not a model size".
    """
    sv = np.asarray(singular_values, dtype=float)
    sv2 = sv**2
    p = len(sv2)
    if r <= 0:
        return float("inf")
    if r >= p:
        return 0.0

    def dof(lam: float) -> float:
        return float(np.sum(sv2 / (sv2 + lam)))

    # Geometric bisection: each step halves the log-interval, so ~60 iterations
    # exhaust double precision over the ~55-decade bracket below. The relative
    # width check exits earlier still on easy targets -- this runs once per
    # (rank, seed) across every sweep, so the constant matters.
    lo, hi = 1e-18, max(1.0, float(sv2.max()) * 1e6)
    for _ in range(100):
        if hi / lo < 1.0 + 1e-12:
            break
        mid = np.sqrt(lo * hi)
        if dof(mid) > r:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))
