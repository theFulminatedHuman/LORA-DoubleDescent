"""Marchenko-Pastur law for the singular values of a rectangular noise matrix.

Convention used throughout this package
---------------------------------------
``N`` is an ``m x d`` matrix with i.i.d. mean-zero entries of variance ``s**2``.
Write ``beta = m / d <= 1`` (we always orient so that ``m <= d``).

The eigenvalues of ``(1 / (s**2 * d)) N N^T`` follow the Marchenko-Pastur law
with ratio ``beta``, supported on ``[(1 - sqrt(beta))**2, (1 + sqrt(beta))**2]``
with density

    p(x) = sqrt((b - x)(x - a)) / (2 * pi * beta * x).

Singular values of ``N`` are therefore ``sigma = s * sqrt(d) * sqrt(x)``, so the
bulk of the singular spectrum fills ``[s(sqrt(d) - sqrt(m)), s(sqrt(d) + sqrt(m))]``.
The upper edge ``s(sqrt(d) + sqrt(m))`` is the quantity that a fitted adapter
direction must exceed to carry any signal at all.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, optimize

__all__ = [
    "mp_edges",
    "mp_density",
    "bulk_edges_singular",
    "mp_quantile",
    "noise_singular_values",
]


def _beta(m: int, d: int) -> float:
    """Aspect ratio in [0, 1]."""
    return min(m, d) / max(m, d)


def mp_edges(beta: float) -> tuple[float, float]:
    """Support ``[a, b]`` of the MP law with ratio ``beta``."""
    rt = np.sqrt(beta)
    return (1.0 - rt) ** 2, (1.0 + rt) ** 2


def mp_density(x: np.ndarray, beta: float) -> np.ndarray:
    """MP density evaluated at ``x`` (zero outside the support)."""
    a, b = mp_edges(beta)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    inside = (x > a) & (x < b)
    xi = x[inside]
    out[inside] = np.sqrt((b - xi) * (xi - a)) / (2.0 * np.pi * beta * xi)
    return out


def bulk_edges_singular(m: int, d: int, s: float) -> tuple[float, float]:
    """Lower/upper edge of the *singular value* bulk of an ``m x d`` noise matrix.

    Equals ``s * (sqrt(d) -/+ sqrt(m))`` and is invariant to the orientation of
    ``m`` and ``d``.
    """
    lo, hi = min(m, d), max(m, d)
    return s * (np.sqrt(hi) - np.sqrt(lo)), s * (np.sqrt(hi) + np.sqrt(lo))


def mp_quantile(q: float | np.ndarray, beta: float) -> np.ndarray:
    """Upper quantile of the MP law: value ``x_q`` with ``P(X > x_q) = q``.

    Solved by bisection on the numerically integrated CDF. ``q`` may be an array.
    """
    a, b = mp_edges(beta)
    q_arr = np.atleast_1d(np.asarray(q, dtype=float))

    def upper_mass(x: float) -> float:
        if x <= a:
            return 1.0
        if x >= b:
            return 0.0
        val, _ = integrate.quad(lambda t: mp_density(np.array([t]), beta)[0], x, b, limit=200)
        return float(val)

    out = np.empty_like(q_arr)
    for i, qi in enumerate(q_arr):
        if qi <= 0.0:
            out[i] = b
        elif qi >= 1.0:
            out[i] = a
        else:
            out[i] = optimize.brentq(
                lambda x, target=qi: upper_mass(x) - target, a, b, xtol=1e-10
            )
    return out if np.ndim(q) else out[0]


def noise_singular_values(m: int, d: int, s: float) -> np.ndarray:
    """Deterministic MP prediction of the ordered singular values of pure noise.

    Returns ``min(m, d)`` values in decreasing order, obtained by evaluating the
    MP quantile function at the plotting positions ``(k - 0.5) / p``. These are
    the values a rank-``r`` fit picks up when it retains directions that contain
    no signal, and they drive the variance term of the risk curve.
    """
    p = min(m, d)
    beta = _beta(m, d)
    qs = (np.arange(1, p + 1) - 0.5) / p
    x = mp_quantile(qs, beta)
    return s * np.sqrt(max(m, d)) * np.sqrt(np.asarray(x))
