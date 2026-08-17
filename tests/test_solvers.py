"""The rank-constrained solver must actually attain the global optimum."""

from __future__ import annotations

import numpy as np
import pytest

from ldd.linear.solvers import (
    fit_rank_constrained,
    min_norm_rank,
    rank_r_solution,
    training_error,
)
from ldd.linear.teacher import CovarianceSpec, TeacherSpec, make_task


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_rank_constraint_is_respected():
    rng = _rng()
    X, Z = rng.normal(size=(30, 80)), rng.normal(size=(20, 80))
    for r, dW in fit_rank_constrained(X, Z, [0, 1, 3, 7]).items():
        assert np.linalg.matrix_rank(dW, tol=1e-8) <= max(r, 0)


def test_full_rank_reduces_to_least_squares():
    rng = _rng(1)
    X, Z = rng.normal(size=(20, 100)), rng.normal(size=(12, 100))
    full = rank_r_solution(X, Z, 12)
    ols = Z @ np.linalg.pinv(X)
    assert np.allclose(full, ols, atol=1e-8)


def test_beats_alternating_minimisation():
    """Global optimality check against a strong iterative baseline."""
    rng = _rng(2)
    d, m, n, r = 25, 15, 120, 4
    X, Z = rng.normal(size=(d, n)), rng.normal(size=(m, n))
    closed = training_error(rank_r_solution(X, Z, r), X, Z)

    best = np.inf
    for trial in range(5):
        g = _rng(100 + trial)
        A = g.normal(size=(r, d))
        for _ in range(400):
            B = Z @ np.linalg.pinv(A @ X)          # solve for B given A
            A = np.linalg.pinv(B) @ Z @ np.linalg.pinv(X)  # solve for A given B
        best = min(best, training_error(B @ A, X, Z))
    assert closed <= best + 1e-6


def test_training_error_is_nonincreasing_in_rank():
    rng = _rng(3)
    X, Z = rng.normal(size=(30, 200)), rng.normal(size=(18, 200))
    fits = fit_rank_constrained(X, Z, range(0, 19))
    errs = [training_error(fits[r], X, Z) for r in range(0, 19)]
    assert np.all(np.diff(errs) <= 1e-9)


@pytest.mark.parametrize("n,d,m", [(40, 200, 100), (60, 300, 25)])
def test_interpolation_threshold_is_min_m_n(n, d, m):
    """With n <= d the adapter interpolates exactly at r = min(m, n)."""
    rng = _rng(4)
    X, Z = rng.normal(size=(d, n)), rng.normal(size=(m, n))
    r_star = min(m, n)
    assert min_norm_rank(Z, X) == r_star
    assert training_error(rank_r_solution(X, Z, r_star), X, Z) < 1e-16
    assert training_error(rank_r_solution(X, Z, r_star - 1), X, Z) > 1e-10


def test_shared_svd_matches_per_rank_solve():
    rng = _rng(5)
    X, Z = rng.normal(size=(20, 90)), rng.normal(size=(14, 90))
    batch = fit_rank_constrained(X, Z, [2, 5, 9])
    for r, dW in batch.items():
        assert np.allclose(dW, rank_r_solution(X, Z, r), atol=1e-10)


def test_excess_risk_is_zero_for_the_truth():
    task = make_task(CovarianceSpec(d=40, alpha=0.5), TeacherSpec(m=20, rank=3), seed=7)
    assert task.excess_risk(task.dW_star) == pytest.approx(0.0, abs=1e-18)


def test_teacher_has_prescribed_whitened_spectrum():
    """make_task must produce exactly the theta the theory is told about."""
    teacher = TeacherSpec(m=30, rank=4, theta_top=2.0, decay=0.7)
    task = make_task(CovarianceSpec(d=60, alpha=1.2), teacher, seed=1)
    whitened = task.dW_star * np.sqrt(task.sigma_eigs)[None, :]
    sv = np.linalg.svd(whitened, compute_uv=False)[: teacher.rank]
    assert np.allclose(np.sort(sv)[::-1], np.sort(teacher.spectrum())[::-1], rtol=1e-8)


def test_sample_shapes_and_mismatch_guard():
    task = make_task(CovarianceSpec(d=30), TeacherSpec(m=10, rank=2), seed=0)
    X, Z = task.sample(50)
    assert X.shape == (30, 50) and Z.shape == (10, 50)
    with pytest.raises(ValueError, match="sample-count mismatch"):
        fit_rank_constrained(X, Z[:, :10], [1])


def test_sigma_cancels_from_the_noise_when_whitened_spectrum_is_fixed():
    """Falsification test for section 2: with theta fixed, the decay must do nothing.

    d_eff varies by ~80x across these alphas. If Sigma leaked into the noise
    term, the risk would move; it must not.
    """
    from ldd.experiments.sweeps import SweepConfig, rank_sweep

    best = []
    for alpha in (0.0, 1.0, 2.0):
        df = rank_sweep(
            SweepConfig(n=400, d=100, m=50, alpha=alpha, seeds=2,
                        max_rank=12, whitened=True)
        )
        best.append(float(df["risk_mean"].min()))
    assert np.allclose(best, best[0], rtol=1e-9)


def test_raw_teacher_makes_spikes_depend_on_the_feature_decay():
    """With the *raw* update fixed, the decay acts on the signal, not the threshold."""
    from ldd.experiments.sweeps import SweepConfig, rank_sweep

    rows = [
        rank_sweep(SweepConfig(n=400, d=100, m=50, alpha=a, seeds=2,
                               max_rank=12, whitened=False))
        for a in (0.0, 2.0)
    ]
    theta_c = [float(r["theta_c"].iloc[0]) for r in rows]
    theta_min = [float(r["theta_min_eff"].iloc[0]) for r in rows]
    assert theta_c[0] == pytest.approx(theta_c[1], rel=1e-12)   # threshold is flat
    assert theta_min[1] < theta_min[0]                          # weak spike compressed
