"""Monte-Carlo validation of the random-matrix formulas.

These are the tests that keep the theory honest: every closed form in
``ldd.rmt`` is checked against simulation rather than against itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from ldd.rmt.mp import bulk_edges_singular, mp_edges, mp_quantile, noise_singular_values
from ldd.rmt.predict import noise_scale
from ldd.rmt.spiked import (
    bbp_threshold,
    observed_singular_value,
    overlap_left,
    overlap_right,
)

M, D = 200, 400
S = 1.0 / np.sqrt(300)


def _spiked_draw(theta: float, rng: np.random.Generator, m: int = M, d: int = D, s: float = S):
    u = rng.normal(size=m)
    u /= np.linalg.norm(u)
    v = rng.normal(size=d)
    v /= np.linalg.norm(v)
    M_ = theta * np.outer(u, v) + s * rng.normal(size=(m, d))
    U, sv, Vt = np.linalg.svd(M_, full_matrices=False)
    return sv[0], (U[:, 0] @ u) ** 2, (Vt[0] @ v) ** 2


def test_bulk_edge_matches_simulation():
    rng = np.random.default_rng(0)
    top = [np.linalg.svd(S * rng.normal(size=(M, D)), compute_uv=False)[0] for _ in range(6)]
    _, edge = bulk_edges_singular(M, D, S)
    assert np.isclose(np.mean(top), edge, rtol=0.02)


def test_bulk_edge_orientation_invariant():
    assert bulk_edges_singular(M, D, S) == bulk_edges_singular(D, M, S)


def test_mp_edges_and_quantiles_are_ordered():
    a, b = mp_edges(0.5)
    assert 0 < a < b
    qs = mp_quantile(np.array([0.1, 0.5, 0.9]), 0.5)
    assert np.all(np.diff(qs) < 0)          # upper quantiles decrease with q
    assert np.all((qs > a) & (qs < b))


def test_noise_singular_values_span_the_bulk():
    sv = noise_singular_values(M, D, S)
    lo, hi = bulk_edges_singular(M, D, S)
    assert len(sv) == min(M, D)
    assert np.all(np.diff(sv) <= 1e-12)     # decreasing
    assert lo * 0.9 <= sv[-1] and sv[0] <= hi * 1.05


@pytest.mark.parametrize("ratio", [1.3, 2.0, 3.0])
def test_observed_singular_value_matches_monte_carlo(ratio):
    rng = np.random.default_rng(1)
    theta = ratio * bbp_threshold(M, D, S)
    emp = np.mean([_spiked_draw(theta, rng)[0] for _ in range(8)])
    pred = float(observed_singular_value(theta, M, D, S)[0])
    assert np.isclose(emp, pred, rtol=0.03)


@pytest.mark.parametrize("ratio", [1.6, 2.0, 3.0, 4.0])
def test_overlaps_match_monte_carlo(ratio):
    """Pins the left/right orientation -- swapping them silently breaks when m != d."""
    rng = np.random.default_rng(2)
    theta = ratio * bbp_threshold(M, D, S)
    draws = [_spiked_draw(theta, rng) for _ in range(10)]
    a2_emp = np.mean([d[1] for d in draws])
    b2_emp = np.mean([d[2] for d in draws])
    assert np.isclose(a2_emp, float(overlap_left(theta, M, D, S)[0]), atol=0.03)
    assert np.isclose(b2_emp, float(overlap_right(theta, M, D, S)[0]), atol=0.03)


def test_left_overlap_dominates_when_d_exceeds_m():
    """The vector living in the larger space is the harder one to recover."""
    theta = 2.5 * bbp_threshold(M, D, S)
    assert overlap_left(theta, M, D, S)[0] > overlap_right(theta, M, D, S)[0]


def test_below_threshold_overlaps_vanish():
    theta = 0.6 * bbp_threshold(M, D, S)
    assert overlap_left(theta, M, D, S)[0] == 0.0
    assert overlap_right(theta, M, D, S)[0] == 0.0


def test_singular_value_branches_meet_at_threshold():
    tc = bbp_threshold(M, D, S)
    _, edge = bulk_edges_singular(M, D, S)
    just_above = float(observed_singular_value(tc * (1 + 1e-9), M, D, S)[0])
    assert np.isclose(just_above, edge, rtol=1e-6)


def test_ols_noise_scale_matches_inverse_wishart():
    """``s = sigma / sqrt(n - d - 1)``: ignoring this under-predicts variance ~2x at n=2d."""
    rng = np.random.default_rng(3)
    n, d, m = 400, 200, 60
    emp = []
    for _ in range(4):
        X = rng.normal(size=(d, n))
        E = rng.normal(size=(m, n))
        N = E @ X.T @ np.linalg.inv(X @ X.T)
        emp.append(np.mean(N**2))
    assert np.isclose(np.sqrt(np.mean(emp)), noise_scale(1.0, n, d), rtol=0.05)
    # and the naive scale is badly wrong in this regime
    assert not np.isclose(np.sqrt(np.mean(emp)), noise_scale(1.0, n, None), rtol=0.2)


def test_noise_scale_reduces_to_naive_for_large_n():
    assert np.isclose(noise_scale(1.0, 10**6, 10), 1.0 / np.sqrt(10**6), rtol=1e-4)
