"""Experiment drivers: rank sweeps, sample-size phase diagrams, spectrum sweeps.

Every driver returns a tidy :class:`pandas.DataFrame` so that analysis and
plotting never need to know how a result was produced.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..linear.solvers import fit_rank_constrained, min_norm_rank, training_error
from ..linear.teacher import CovarianceSpec, TeacherSpec, make_task
from ..rmt.predict import (
    effective_dimension,
    equivalent_ridge,
    interpolation_rank,
    optimal_rank,
    peak_is_reachable,
)
from ..rmt.risk import risk_curve

__all__ = ["SweepConfig", "rank_sweep", "sample_size_phase", "spectrum_sweep"]


@dataclass
class SweepConfig:
    """Configuration for a rank sweep on the synthetic spiked task."""

    n: int = 400
    d: int = 200
    m: int = 100
    alpha: float = 0.0
    sigma: float = 1.0
    teacher_rank: int = 5
    theta_top: float = 3.0
    decay: float = 0.8
    seeds: int = 8
    max_rank: int | None = None
    whitened: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


def _ranks(cfg: SweepConfig) -> np.ndarray:
    cap = min(cfg.m, cfg.d) if cfg.max_rank is None else min(cfg.max_rank, cfg.m, cfg.d)
    return np.arange(0, cap + 1)


def rank_sweep(cfg: SweepConfig) -> pd.DataFrame:
    """Measured vs predicted excess risk as a function of adapter rank.

    Averages the exactly-computed population risk over ``cfg.seeds`` draws of the
    task and fine-tuning set, and pairs each rank with the RMT prediction and the
    ridge penalty of matching effective degrees of freedom.
    """
    cov = CovarianceSpec(d=cfg.d, alpha=cfg.alpha)
    teacher = TeacherSpec(
        m=cfg.m, rank=cfg.teacher_rank, theta_top=cfg.theta_top, decay=cfg.decay,
        whitened=cfg.whitened,
    )
    ranks = _ranks(cfg)

    risks = np.zeros((cfg.seeds, len(ranks)))
    train = np.zeros_like(risks)
    ridge = np.zeros_like(risks)
    interp_ranks = np.empty(cfg.seeds)
    thetas = np.zeros((cfg.seeds, cfg.teacher_rank))

    for si in range(cfg.seeds):
        task = make_task(cov, teacher, sigma_noise=cfg.sigma, seed=si)
        thetas[si] = task.whitened_spectrum(cfg.teacher_rank)
        X, Z = task.sample(cfg.n)
        fits = fit_rank_constrained(X, Z, ranks)
        interp_ranks[si] = min_norm_rank(Z, X)
        # Spectrum of the whitened fit, used for the rank <-> ridge dictionary.
        sv = np.linalg.svd(Z @ np.linalg.pinv(X) * np.sqrt(task.sigma_eigs)[None, :],
                           compute_uv=False)
        for ri, r in enumerate(ranks):
            risks[si, ri] = task.excess_risk(fits[r])
            train[si, ri] = training_error(fits[r], X, Z)
            ridge[si, ri] = equivalent_ridge(sv, int(r))

    # Use the *realised* whitened spectrum, not the prescribed one: under
    # TeacherSpec(whitened=False) the two differ, and the theory is stated in
    # terms of the whitened spikes.
    theta = thetas.mean(axis=0)
    pred = risk_curve(theta, cfg.m, cfg.d, cfg.sigma, cfg.n, ranks=ranks)
    d_eff = effective_dimension(cov.eigenvalues())

    return pd.DataFrame(
        {
            "rank": ranks,
            "risk_mean": risks.mean(axis=0),
            "risk_std": risks.std(axis=0, ddof=1) if cfg.seeds > 1 else 0.0,
            "risk_sem": (
                risks.std(axis=0, ddof=1) / np.sqrt(cfg.seeds) if cfg.seeds > 1 else 0.0
            ),
            "train_error": train.mean(axis=0),
            "risk_pred": pred["total"],
            "pred_bias": pred["bias"],
            "pred_variance": pred["variance"],
            "pred_distortion": pred["distortion"],
            "equivalent_ridge": ridge.mean(axis=0),
            "n": cfg.n,
            "d": cfg.d,
            "m": cfg.m,
            "alpha": cfg.alpha,
            "sigma": cfg.sigma,
            "d_eff": d_eff,
            "theta_c": pred["theta_c"],
            "r_opt_pred": optimal_rank(theta, cfg.m, cfg.d, cfg.sigma, cfg.n),
            "theta_top_eff": float(theta[0]),
            "theta_min_eff": float(theta[-1]),
            "r_interp_pred": interpolation_rank(cfg.n, cfg.m, d_eff),
            "r_interp_emp": interp_ranks.mean(),
            "peak_reachable": peak_is_reachable(cfg.n, cfg.m, d_eff),
        }
    )


def sample_size_phase(
    cfg: SweepConfig, n_values: list[int] | None = None
) -> pd.DataFrame:
    """Sweep the fine-tuning set size and record how the optimal rank moves.

    This is the test of the central practical claim: the BBP rule predicts that
    the best rank *climbs with ``n`` and then saturates* at the true rank, rather
    than tracking a parameter-counting interpolation threshold.
    """
    n_values = n_values or [25, 50, 100, 200, 400, 800, 1600, 3200]
    rows = []
    for n in n_values:
        sub = rank_sweep(SweepConfig(**{**cfg.as_dict(), "n": n}))
        best = int(sub.loc[sub["risk_mean"].idxmin(), "rank"])
        best_pred = int(sub.loc[sub["risk_pred"].idxmin(), "rank"])
        rows.append(
            {
                "n": n,
                "d": cfg.d,
                "m": cfg.m,
                "n_over_d": n / cfg.d,
                "r_opt_emp": best,
                "r_opt_pred_curve": best_pred,
                "r_opt_pred_bbp": int(sub["r_opt_pred"].iloc[0]),
                "r_interp_pred": sub["r_interp_pred"].iloc[0],
                "r_interp_emp": sub["r_interp_emp"].iloc[0],
                "risk_at_best": float(sub["risk_mean"].min()),
                "d_eff": float(sub["d_eff"].iloc[0]),
                "peak_reachable": bool(sub["peak_reachable"].iloc[0]),
                # The BBP derivation assumes a determined design (n > d). Near and
                # below n = d the ridgeless fit is catastrophically ill-conditioned
                # and the optimal rank collapses toward 0 regardless of the spikes.
                "theory_applicable": bool(n > 2 * cfg.d),
            }
        )
    return pd.DataFrame(rows)


def spectrum_sweep(cfg: SweepConfig, alphas: list[float] | None = None) -> pd.DataFrame:
    """Sweep the base model's feature-spectrum decay ``alpha``.

    Tests the prediction that the effective dimension -- not the nominal width --
    is what sets the variance term, so a base model with fast-decaying features
    behaves like a much narrower one.
    """
    alphas = alphas if alphas is not None else [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    rows = []
    for a in alphas:
        sub = rank_sweep(SweepConfig(**{**cfg.as_dict(), "alpha": a}))
        rows.append(
            {
                "alpha": a,
                "d_eff": float(sub["d_eff"].iloc[0]),
                "r_opt_emp": int(sub.loc[sub["risk_mean"].idxmin(), "rank"]),
                "r_opt_pred_bbp": int(sub["r_opt_pred"].iloc[0]),
                "risk_at_best": float(sub["risk_mean"].min()),
                "r_interp_pred": sub["r_interp_pred"].iloc[0],
                "theta_top_eff": float(sub["theta_top_eff"].iloc[0]),
                "theta_min_eff": float(sub["theta_min_eff"].iloc[0]),
                "theta_c": float(sub["theta_c"].iloc[0]),
                "whitened": cfg.whitened,
            }
        )
    return pd.DataFrame(rows)
