"""Peak detection, caching, and the CLI surface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ldd.analysis.peaks import detect_peak, monotonicity
from ldd.cache import ResultCache, config_hash
from ldd.cli import build_parser, main


def test_detects_a_clear_double_descent_peak():
    r = np.arange(0, 21)
    risk = np.array([5, 4, 3, 4, 6, 9, 12, 9, 6, 4, 3, 2.5, 2.2, 2.1, 2.0,
                     1.9, 1.85, 1.8, 1.78, 1.76, 1.75])
    rep = detect_peak(r, risk, sem=np.full_like(risk, 0.05))
    assert rep.has_peak
    assert rep.peak_rank == pytest.approx(6.0)


def test_rejects_a_curve_that_rises_to_a_plateau():
    """The single-adapter linear case: U-shape then saturation is NOT double descent."""
    r = np.arange(0, 15)
    risk = np.array([9, 6, 4, 3.5, 4, 5, 6, 7, 7.8, 8.3, 8.6, 8.8, 8.9, 8.95, 8.97])
    rep = detect_peak(r, risk, sem=np.full_like(risk, 0.02))
    assert not rep.has_peak
    assert "monotone" in rep.reason or "plateau" in rep.reason


def test_rejects_noise_driven_wiggle():
    rng = np.random.default_rng(0)
    r = np.arange(0, 20)
    risk = np.linspace(5, 1, 20) + rng.normal(scale=0.01, size=20)
    rep = detect_peak(r, risk, sem=np.full_like(risk, 0.5))
    assert not rep.has_peak


def test_short_curve_is_handled():
    assert not detect_peak(np.array([0, 1]), np.array([1.0, 2.0])).has_peak


def test_monotonicity_signs():
    assert monotonicity(np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
    assert monotonicity(np.array([3.0, 2.0, 1.0])) == pytest.approx(-1.0)


def test_config_hash_is_order_invariant_and_sensitive():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_cache_roundtrip_and_recompute(tmp_path):
    cache = ResultCache(tmp_path)
    cfg = {"kind": "demo", "n": 10}
    calls = {"n": 0}

    def compute() -> pd.DataFrame:
        calls["n"] += 1
        return pd.DataFrame({"x": [1, 2, 3]})

    first = cache.load_or_compute(cfg, compute)
    second = cache.load_or_compute(cfg, compute)
    assert calls["n"] == 1                       # second call served from cache
    pd.testing.assert_frame_equal(first, second)
    cache.load_or_compute(cfg, compute, force=True)
    assert calls["n"] == 2


def test_cache_miss_returns_none(tmp_path):
    assert ResultCache(tmp_path).get({"kind": "absent"}) is None


def test_parser_exposes_all_subcommands():
    parser = build_parser()
    for cmd in ("theory", "sweep", "phase", "spectrum", "real", "figures"):
        assert parser.parse_args([cmd] if cmd in ("figures",) else [cmd]).command == cmd


def test_theory_command_runs(capsys):
    assert main(["theory", "--n", "800", "--d", "100", "--m", "50"]) == 0
    out = capsys.readouterr().out
    assert "BBP threshold" in out and "optimal rank" in out


def test_sweep_command_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["sweep", "--n", "300", "--d", "60", "--m", "40",
                 "--seeds", "2", "--max-rank", "12"]) == 0
    assert "optimal rank" in capsys.readouterr().out


def _fake_real_sweep(test_losses):
    n = len(test_losses)
    return pd.DataFrame({
        "rank": [2**i for i in range(n)],
        "test_loss": test_losses,
        "test_loss_sem": [0.01] * n,
        "train_loss": np.linspace(3.0, 0.1, n),
        "r_interp_pred": [3.4] * n,
        "params_over_tokens": np.linspace(0.3, 20.0, n),
        "bayes_b": [3.09] * n,
    })


def test_real_sweep_summary_reports_no_second_descent():
    from ldd.analysis.report import summarise_real_sweep
    s = summarise_real_sweep(_fake_real_sweep([3.6, 3.4, 3.5, 3.9, 4.3, 4.7]))
    assert s["best_rank"] == 2
    assert not s["has_peak"]
    assert s["monotonicity_after_best"] == pytest.approx(1.0)   # strictly rising


def test_real_sweep_summary_detects_a_real_peak():
    from ldd.analysis.report import summarise_real_sweep
    s = summarise_real_sweep(_fake_real_sweep([3.6, 3.4, 5.0, 4.0, 3.2, 3.0]))
    assert s["has_peak"]
    assert s["rank_at_worst"] == 4


def test_format_real_sweep_mentions_the_threshold():
    from ldd.analysis.report import format_real_sweep
    out = format_real_sweep(_fake_real_sweep([3.6, 3.4, 3.5, 3.9, 4.3, 4.7]))
    assert "P(r)=N" in out and "peak test" in out


def test_readme_theory_block_matches_actual_output(capsys):
    """Guards against the README drifting from the code it quotes."""
    from pathlib import Path
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    main(["theory", "--n", "800", "--d", "200", "--m", "100"])
    out = capsys.readouterr().out
    for line in out.strip().splitlines():
        line = line.strip()
        if line and not line.startswith("per-spike"):
            assert line in readme, f"README is stale, missing: {line!r}"
