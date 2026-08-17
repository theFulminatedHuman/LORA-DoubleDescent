"""Synthetic spiked fine-tuning task with a controllable feature covariance.

The generator is built so that the *theoretical* spike strengths are exactly the
quantities the theory talks about. Given a target spectrum ``theta``, we build

    S = sum_k theta_k u_k v_k^T           (orthonormal u_k in R^m, v_k in R^d)
    dW_star = S Sigma^{-1/2}

so that the whitened true update satisfies ``dW_star Sigma**0.5 == S`` by
construction and its singular values are exactly ``theta``. Without this step the
spikes would depend on the random draw and every theory-vs-experiment comparison
would be blurred by an uncontrolled nuisance parameter.

Test risk is evaluated **in closed form** as ``|| (dW_hat - dW_star) Sigma**0.5 ||_F**2``
rather than by sampling a test set, removing Monte-Carlo noise from the curves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["CovarianceSpec", "TeacherSpec", "SpikedTask", "make_task", "power_law_spectrum"]


def power_law_spectrum(d: int, alpha: float, normalize: bool = True) -> np.ndarray:
    """Eigenvalues ``lambda_j ~ j**-alpha`` of the base model's feature covariance.

    ``alpha = 0`` gives isotropic features (``d_eff = d``); larger ``alpha`` means a
    faster-decaying feature spectrum and a smaller effective dimension. When
    ``normalize`` the trace is set to ``d`` so that total feature energy is held
    fixed as ``alpha`` varies -- otherwise changing ``alpha`` would silently change
    the signal-to-noise ratio and confound the comparison.
    """
    if d <= 0:
        raise ValueError("d must be positive")
    lam = np.arange(1, d + 1, dtype=float) ** (-float(alpha))
    if normalize:
        lam = lam * (d / lam.sum())
    return lam


@dataclass(frozen=True)
class CovarianceSpec:
    """Feature covariance of the frozen base model."""

    d: int
    alpha: float = 0.0

    def eigenvalues(self) -> np.ndarray:
        return power_law_spectrum(self.d, self.alpha)


@dataclass(frozen=True)
class TeacherSpec:
    """The true low-rank update the fine-tuning task requires.

    ``whitened`` selects *which* spectrum is held fixed, and the choice decides
    what a sweep over the feature decay ``alpha`` can possibly measure:

    ``True`` (default)
        Prescribe the spectrum of the **whitened** update ``dW_star Sigma^{1/2}``.
        The whitened problem is then literally independent of ``alpha``, which
        makes theory-vs-experiment comparisons sharp -- and makes an ``alpha``
        sweep a *falsification test* of the claim that ``Sigma`` cancels from the
        noise term (§2): if it does, the risk must not move at all.

    ``False``
        Prescribe the spectrum of the raw update ``dW_star`` instead. Now the
        whitened spikes ``theta_k = sigma_k(dW_star Sigma^{1/2})`` genuinely
        depend on ``alpha``, which is the practically relevant question: for a
        *fixed required update*, does a faster-decaying base spectrum change the
        rank you should use?
    """

    m: int
    rank: int = 5
    theta: tuple[float, ...] | None = None
    theta_top: float = 3.0
    decay: float = 1.0
    whitened: bool = True

    def spectrum(self) -> np.ndarray:
        """Prescribed spike strengths, either given explicitly or a geometric ladder."""
        if self.theta is not None:
            return np.asarray(self.theta, dtype=float)
        return self.theta_top * (float(self.decay) ** np.arange(self.rank))


@dataclass
class SpikedTask:
    """A drawn instance of the synthetic fine-tuning problem."""

    dW_star: np.ndarray
    theta: np.ndarray
    sigma_eigs: np.ndarray
    sigma_noise: float
    m: int
    d: int
    _sqrt_lam: np.ndarray = field(repr=False)
    _rng: np.random.Generator = field(repr=False)

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``n`` fine-tuning pairs ``(X, Z)`` with ``X`` (d, n), ``Z`` (m, n)."""
        X = self._rng.normal(size=(self.d, n)) * self._sqrt_lam[:, None]
        Z = self.dW_star @ X + self.sigma_noise * self._rng.normal(size=(self.m, n))
        return X, Z

    def excess_risk(self, dW_hat: np.ndarray) -> float:
        """Exact population excess risk ``E_x || (dW_hat - dW_star) x ||**2``.

        Computed analytically as ``|| (dW_hat - dW_star) Sigma**0.5 ||_F**2``.
        """
        diff = (dW_hat - self.dW_star) * self._sqrt_lam[None, :]
        return float(np.sum(diff**2))

    def whitened_spectrum(self, k: int | None = None) -> np.ndarray:
        """Singular values of ``dW_star Sigma**0.5`` -- the ``theta`` the theory uses.

        Always measured from the realised task rather than assumed, so it stays
        correct under ``TeacherSpec(whitened=False)`` where the whitened spikes
        are induced by the covariance instead of prescribed.
        """
        sv = np.linalg.svd(self.dW_star * self._sqrt_lam[None, :], compute_uv=False)
        k = len(self.theta) if k is None else k
        return sv[:k]


def make_task(
    cov: CovarianceSpec,
    teacher: TeacherSpec,
    sigma_noise: float = 1.0,
    seed: int = 0,
) -> SpikedTask:
    """Construct a spiked fine-tuning task with prescribed whitened spectrum."""
    rng = np.random.default_rng(seed)
    d, m = cov.d, teacher.m
    lam = cov.eigenvalues()
    sqrt_lam = np.sqrt(lam)
    theta = teacher.spectrum()
    r0 = len(theta)
    if r0 > min(m, d):
        raise ValueError(f"teacher rank {r0} exceeds min(m, d) = {min(m, d)}")

    # Orthonormal spike bases, so that svd(S) == theta exactly.
    U = np.linalg.qr(rng.normal(size=(m, r0)))[0]
    V = np.linalg.qr(rng.normal(size=(d, r0)))[0]
    S = (U * theta) @ V.T
    # whitened: dW_star = S @ Sigma^{-1/2}, so the whitened spikes are exactly theta.
    # otherwise: the raw spikes are theta and the whitened ones are induced by Sigma.
    dW_star = S / sqrt_lam[None, :] if teacher.whitened else S

    return SpikedTask(
        dW_star=dW_star,
        theta=theta,
        sigma_eigs=lam,
        sigma_noise=float(sigma_noise),
        m=m,
        d=d,
        _sqrt_lam=sqrt_lam,
        _rng=rng,
    )
