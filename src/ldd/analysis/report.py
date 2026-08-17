"""Turn a finished sweep into the numbers that go in the write-up.

Keeps the reported claims and the measured data in one place, so a figure
caption or a README table can never drift from the CSV it came from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .peaks import detect_peak, monotonicity

__all__ = ["summarise_real_sweep", "format_real_sweep"]


def summarise_real_sweep(df: pd.DataFrame) -> dict:
    """Extract the verdict from a gradient-trained LoRA rank sweep."""
    ranks = df["rank"].to_numpy(dtype=float)
    test = df["test_loss"].to_numpy(dtype=float)
    sem = df.get("test_loss_sem", pd.Series(np.zeros(len(df)))).to_numpy(dtype=float)
    train = df["train_loss"].to_numpy(dtype=float)

    rep = detect_peak(ranks, test, sem)
    best_i = int(np.argmin(test))
    r_interp = float(df["r_interp_pred"].iloc[0])

    # Where does the sweep cross the interpolation threshold?
    over = df["params_over_tokens"].to_numpy(dtype=float)
    crossed = np.flatnonzero(over >= 1.0)
    first_over = int(ranks[crossed[0]]) if crossed.size else None

    return {
        "has_peak": rep.has_peak,
        "peak_report": str(rep),
        "best_rank": int(ranks[best_i]),
        "best_test_loss": float(test[best_i]),
        "worst_test_loss": float(test.max()),
        "rank_at_worst": int(ranks[int(np.argmax(test))]),
        "r_interp_pred": r_interp,
        "first_rank_over_threshold": first_over,
        "train_loss_at_max_rank": float(train[-1]),
        "test_loss_at_max_rank": float(test[-1]),
        "monotonicity_after_best": monotonicity(test[best_i:]),
        "bayes": float(df["bayes_b"].iloc[0]) if "bayes_b" in df else float("nan"),
        "max_params_over_tokens": float(over.max()),
    }


def format_real_sweep(df: pd.DataFrame) -> str:
    """Human-readable verdict for the CLI and the write-up."""
    s = summarise_real_sweep(df)
    lines = [
        f"interpolation threshold P(r)=N at r = {s['r_interp_pred']:.2f}"
        f"  (first swept rank at or above it: {s['first_rank_over_threshold']})",
        f"reachable P(r)/N range           up to {s['max_params_over_tokens']:.1f}x",
        f"best rank                        r = {s['best_rank']}"
        f"  (test {s['best_test_loss']:.4f}, Bayes {s['bayes']:.4f})",
        f"worst rank                       r = {s['rank_at_worst']}"
        f"  (test {s['worst_test_loss']:.4f})",
        f"at max rank                      train {s['train_loss_at_max_rank']:.4f}"
        f"  test {s['test_loss_at_max_rank']:.4f}",
        f"monotonicity after best          {s['monotonicity_after_best']:+.2f}"
        "  (+1 = strictly rising, so no second descent)",
        f"peak test                        {s['peak_report']}",
    ]
    return "\n".join(lines)
