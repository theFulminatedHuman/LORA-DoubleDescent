"""Rectangular spiked model (BBP) for a low-rank adapter observed in noise.

The object of study is

    M = S + N,      S = sum_k theta_k u_k v_k^T   (rank r*, the true adapter),
                    N   an m x d matrix with i.i.d. entries of variance s**2.

Section 2 of ``docs/theory.md`` shows that the ordinary-least-squares estimate of
a LoRA update, whitened by the base model's feature covariance, is exactly of
this form with

    S = dW_star @ Sigma**0.5      and      s = sigma / sqrt(n),

where ``sigma`` is the label-noise scale and ``n`` the fine-tuning set size. The
covariance ``Sigma`` cancels out of the noise term, so it enters only through
the signal singular values ``theta_k`` -- which is what makes the resulting rank
selection rule depend on the base model's feature spectrum.

All formulas below are validated against Monte-Carlo in ``tests/test_rmt.py``.
"""

from __future__ import annotations

import numpy as np

from .mp import bulk_edges_singular

__all__ = [
    "bbp_threshold",
    "observed_singular_value",
    "overlap_left",
    "overlap_right",
    "is_detectable",
]


def bbp_threshold(m: int, d: int, s: float) -> float:
    """BBP detectability threshold ``theta_c = s * (m * d) ** 0.25``.

    A spike with ``theta <= theta_c`` is asymptotically indistinguishable from
    the noise bulk: its singular value sticks to the edge and its singular
    vectors carry zero overlap with the truth. Substituting ``s = sigma/sqrt(n)``
    gives the fine-tuning form ``theta_c = sigma * (m d)**0.25 / sqrt(n)``.
    """
    return float(s * (m * d) ** 0.25)


def observed_singular_value(theta: np.ndarray | float, m: int, d: int, s: float) -> np.ndarray:
    """Location of the outlier singular value produced by a spike ``theta``.

    Above threshold the top singular value of ``M`` converges to

        sqrt((theta**2 + s**2 d)(theta**2 + s**2 m)) / theta,

    and below threshold it sticks to the upper bulk edge ``s(sqrt(d)+sqrt(m))``.
    The two branches meet continuously at ``theta_c``.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    tc = bbp_threshold(m, d, s)
    _, edge = bulk_edges_singular(m, d, s)
    out = np.full_like(theta, edge)
    above = theta > tc
    t2 = theta[above] ** 2
    out[above] = np.sqrt((t2 + s**2 * d) * (t2 + s**2 * m)) / theta[above]
    return out


def _overlap_core(theta: np.ndarray, m: int, d: int, s: float) -> np.ndarray:
    """Shared numerator ``theta**4 - s**4 m d``, clipped at the threshold."""
    return np.clip(theta**4 - s**4 * m * d, 0.0, None)


def overlap_left(theta: np.ndarray | float, m: int, d: int, s: float) -> np.ndarray:
    """Squared overlap ``|<u_hat, u>|**2`` for the LEFT singular vector (in R^m).

        (theta**4 - s**4 m d) / (theta**2 (theta**2 + s**2 * m))

    Note the pairing: the *left* vector lives in ``R^m`` and pairs with ``s**2 m``.
    Getting this backwards is a silent error that only shows up when ``m != d``;
    ``tests/test_rmt.py::test_overlaps_match_monte_carlo`` pins the orientation.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    num = _overlap_core(theta, m, d, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(num > 0, num / (theta**2 * (theta**2 + s**2 * m)), 0.0)
    return np.nan_to_num(out)


def overlap_right(theta: np.ndarray | float, m: int, d: int, s: float) -> np.ndarray:
    """Squared overlap ``|<v_hat, v>|**2`` for the RIGHT singular vector (in R^d).

        (theta**4 - s**4 m d) / (theta**2 (theta**2 + s**2 * d))

    The right vector lives in the larger space when ``d > m`` and is therefore
    the *harder* of the two to recover: ``overlap_right <= overlap_left``.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    num = _overlap_core(theta, m, d, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(num > 0, num / (theta**2 * (theta**2 + s**2 * d)), 0.0)
    return np.nan_to_num(out)


def is_detectable(theta: np.ndarray | float, m: int, d: int, s: float) -> np.ndarray:
    """Boolean mask of which spikes rise above the BBP threshold."""
    return np.atleast_1d(np.asarray(theta, dtype=float)) > bbp_threshold(m, d, s)
