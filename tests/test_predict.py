"""Rank-selection predictions, the no-go theorem, and the rank/ridge dictionary."""

from __future__ import annotations

import numpy as np
import pytest

from ldd.linear.teacher import power_law_spectrum
from ldd.rmt.predict import (
    critical_sample_size,
    effective_dimension,
    equivalent_ridge,
    interpolation_rank,
    optimal_rank,
    peak_is_reachable,
)


def test_effective_dimension_of_isotropic_features_is_d():
    assert effective_dimension(np.ones(120)) == pytest.approx(120.0)


def test_effective_dimension_shrinks_with_faster_decay():
    d_effs = [effective_dimension(power_law_spectrum(500, a)) for a in (0.0, 0.5, 1.0, 2.0)]
    assert np.all(np.diff(d_effs) < 0)
    assert d_effs[0] == pytest.approx(500.0)


def test_effective_dimension_saturates_in_width_for_steep_spectra():
    """For alpha > 1/2 the participation ratio stops growing with nominal width."""
    wide = effective_dimension(power_law_spectrum(4000, 1.5))
    narrow = effective_dimension(power_law_spectrum(500, 1.5))
    assert wide == pytest.approx(narrow, rel=0.05)


def test_effective_dimension_rejects_negative_eigenvalues():
    with pytest.raises(ValueError):
        effective_dimension(np.array([1.0, -0.5]))


def test_optimal_rank_counts_detectable_spikes():
    theta = np.array([4.0, 2.0, 1.0, 0.05])
    r = optimal_rank(theta, m=100, d=200, sigma=1.0, n=4000)
    assert r == int(np.sum(theta > 1.0 * (100 * 200) ** 0.25 / np.sqrt(4000 - 200 - 1)))
    assert 0 <= r <= len(theta)


def test_optimal_rank_is_monotone_in_n():
    theta = np.array([3.0, 2.0, 1.2, 0.6, 0.3])
    rs = [optimal_rank(theta, 100, 200, 1.0, n) for n in (400, 800, 1600, 6400, 25600)]
    assert np.all(np.diff(rs) >= 0)
    assert rs[-1] <= len(theta)          # saturates at the true rank


def test_critical_sample_size_scales_inverse_square():
    n1 = critical_sample_size(1.0, 100, 200, 1.0)
    n2 = critical_sample_size(0.5, 100, 200, 1.0)
    assert n2 == pytest.approx(4 * n1, rel=1e-9)


def test_interpolation_rank_collapses_to_min_m_n():
    """The master formula must reproduce the exact combinatorial answer for n <= d_eff."""
    for m, n in [(100, 40), (30, 80), (50, 50)]:
        r = interpolation_rank(n, m, d_eff=500.0)
        assert r == pytest.approx(float(min(m, n)), rel=1e-9)


def test_interpolation_rank_unreachable_when_data_exceeds_capacity():
    assert interpolation_rank(n=100000, m=100, d_eff=200.0) is None


def test_max_adapter_dof_equals_m_times_d():
    """Since r <= min(m,d) <= (m+d)/2, the max of r(m+d-r) sits at r=min(m,d) and is exactly m*d."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = int(rng.integers(2, 400))
        d = int(rng.integers(2, 400))
        r = np.arange(0, min(m, d) + 1)
        assert (r * (m + d - r)).max() == m * d


def test_no_go_single_linear_adapter_has_no_interior_peak():
    """Interpolation (max DOF >= n*m) is reachable if and only if n <= d.

    In that regime the fit is already determined by the row space of the design,
    so the risk curve saturates at r = min(m, n) rather than descending again --
    which is why a single linear adapter can never show an interior peak.
    """
    rng = np.random.default_rng(0)
    for _ in range(300):
        m = int(rng.integers(2, 400))
        d = int(rng.integers(2, 400))
        n = int(rng.integers(2, 2000))
        r = np.arange(0, min(m, d) + 1)
        reachable = bool((r * (m + d - r)).max() >= n * m)
        assert reachable is bool(n <= d)


def test_peak_reachability_flags_the_interior_case():
    assert not peak_is_reachable(n=4000, m=100, d_eff=200.0)


def test_equivalent_ridge_matches_target_dof():
    sv = np.sort(np.random.default_rng(1).gamma(2.0, 1.0, size=60))[::-1]
    for r in (5, 15, 40):
        lam = equivalent_ridge(sv, r)
        dof = float(np.sum(sv**2 / (sv**2 + lam)))
        assert dof == pytest.approx(r, rel=1e-6)


def test_equivalent_ridge_is_decreasing_in_rank():
    sv = np.sort(np.random.default_rng(2).gamma(2.0, 1.0, size=40))[::-1]
    lams = [equivalent_ridge(sv, r) for r in range(1, 40)]
    assert np.all(np.diff(lams) < 0)
    assert equivalent_ridge(sv, 40) == 0.0
    assert np.isinf(equivalent_ridge(sv, 0))
