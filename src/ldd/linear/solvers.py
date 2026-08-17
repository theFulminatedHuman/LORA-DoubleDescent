"""Exact global solver for rank-constrained adapter fitting.

The estimator
-------------
LoRA trained to convergence on a frozen-feature linear task solves

    min over dW with rank(dW) <= r   of   || Z - dW X ||_F**2,

with ``X`` (d x n) the frozen features, ``Z`` (m x n) the residual targets. This
is a *non-convex* problem, but it has a closed-form global optimum. Writing the
thin SVD ``X = Ux Sx Vx^T`` of rank ``k``:

* only the component of ``dW`` on ``range(Ux)`` affects the fit, so write
  ``dW = Theta Ux^T``;
* the objective becomes ``|| Z Vx - Theta Sx ||_F**2`` plus a constant;
* substituting ``Psi = Theta Sx`` (``Sx`` invertible on the range) leaves an
  unconstrained best-rank-``r`` approximation, solved by truncated SVD.

Hence the global optimum is

    dW_hat_r = TSVD_r(Z Vx) Sx^{-1} Ux^T.

Two sanity checks that this is the right object:

* when ``n > d`` it reduces exactly to classical reduced-rank regression, i.e.
  the best rank-``r`` approximation of the OLS solution in the ``Sigma``-weighted
  norm;
* when ``n < d`` it interpolates precisely when ``r >= rank(Z) = min(m, n)``,
  which is the interpolation threshold the theory predicts.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

__all__ = ["fit_rank_constrained", "rank_r_solution", "training_error", "min_norm_rank"]


def _thin_svd(X: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD of ``X`` truncated at numerical rank."""
    Ux, Sx, Vxt = np.linalg.svd(X, full_matrices=False)
    if Sx.size == 0:
        return Ux, Sx, Vxt
    k = int(np.sum(Sx > Sx[0] * tol))
    k = max(k, 1)
    return Ux[:, :k], Sx[:k], Vxt[:k]


def fit_rank_constrained(
    X: np.ndarray,
    Z: np.ndarray,
    ranks: Sequence[int] | Iterable[int],
) -> dict[int, np.ndarray]:
    """Global optima of the rank-constrained least-squares fit, for several ranks.

    Computing all ranks in one pass shares the two SVDs, which is what makes a
    full rank sweep cheap: the marginal cost per additional rank is one
    matrix product rather than a refit.

    Parameters
    ----------
    X : (d, n) frozen base-model features.
    Z : (m, n) residual targets the adapter must explain.
    ranks : iterable of non-negative ranks to evaluate.

    Returns
    -------
    dict mapping each requested rank to its ``(m, d)`` optimal update.
    """
    if X.ndim != 2 or Z.ndim != 2:
        raise ValueError("X and Z must be 2-D")
    if X.shape[1] != Z.shape[1]:
        raise ValueError(f"sample-count mismatch: X has {X.shape[1]}, Z has {Z.shape[1]}")

    Ux, Sx, Vxt = _thin_svd(X)
    Zt = Z @ Vxt.T                       # (m, k) -- the identifiable part of Z
    Uz, Sz, Vzt = np.linalg.svd(Zt, full_matrices=False)

    out: dict[int, np.ndarray] = {}
    for r in ranks:
        if r < 0:
            raise ValueError("rank must be non-negative")
        rr = int(min(r, len(Sz)))
        if rr == 0:
            out[r] = np.zeros((Z.shape[0], X.shape[0]))
            continue
        Psi = (Uz[:, :rr] * Sz[:rr]) @ Vzt[:rr]
        out[r] = (Psi / Sx) @ Ux.T
    return out


def rank_r_solution(X: np.ndarray, Z: np.ndarray, r: int) -> np.ndarray:
    """Single-rank convenience wrapper around :func:`fit_rank_constrained`."""
    return fit_rank_constrained(X, Z, [r])[r]


def training_error(dW: np.ndarray, X: np.ndarray, Z: np.ndarray) -> float:
    """Mean squared training residual ``|| Z - dW X ||_F**2 / n``."""
    return float(np.mean(np.sum((dW @ X - Z) ** 2, axis=0)))


def min_norm_rank(Z: np.ndarray, X: np.ndarray, tol: float = 1e-8) -> int:
    """Smallest rank at which the adapter can interpolate the fine-tuning set.

    Equals ``rank(Z Vx)``. When ``n <= d`` this is ``min(m, n)`` almost surely,
    which is the exact interpolation threshold used by the theory.
    """
    Ux, Sx, Vxt = _thin_svd(X)
    Zt = Z @ Vxt.T
    sv = np.linalg.svd(Zt, compute_uv=False)
    if sv.size == 0:
        return 0
    return int(np.sum(sv > sv[0] * tol))
