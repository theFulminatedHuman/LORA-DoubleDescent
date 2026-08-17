"""Detecting whether a rank sweep is genuinely non-monotonic.

The whole project turns on one empirical question -- "is there a peak?" -- so the
answer must not be eyeballed off a plot. A double-descent signature requires a
local maximum that is *statistically* separated from the later minimum, not just
a wiggle inside the seed-to-seed noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PeakReport", "detect_peak", "monotonicity"]


@dataclass
class PeakReport:
    """Outcome of a non-monotonicity test on a risk-vs-rank curve."""

    has_peak: bool
    peak_index: int | None
    peak_rank: float | None
    left_min_rank: float | None
    right_min_rank: float | None
    prominence: float
    n_sigma: float
    reason: str

    def __str__(self) -> str:
        if not self.has_peak:
            return f"no peak ({self.reason})"
        return (
            f"peak at r={self.peak_rank:g} "
            f"(prominence {self.prominence:.4g}, {self.n_sigma:.1f} sigma; "
            f"minima at r={self.left_min_rank:g} and r={self.right_min_rank:g})"
        )


def detect_peak(
    ranks: np.ndarray,
    risk: np.ndarray,
    sem: np.ndarray | None = None,
    min_sigma: float = 2.0,
) -> PeakReport:
    """Test for an interior local maximum flanked by a lower minimum on each side.

    A double-descent signature needs the curve to come back *down* after the
    peak. We therefore require an interior maximum whose prominence relative to
    the *right-hand* minimum exceeds ``min_sigma`` combined standard errors --
    a curve that merely rises and plateaus is correctly reported as "no peak".
    """
    ranks = np.asarray(ranks, dtype=float)
    risk = np.asarray(risk, dtype=float)
    sem = np.zeros_like(risk) if sem is None else np.asarray(sem, dtype=float)
    if len(risk) < 3:
        return PeakReport(False, None, None, None, None, 0.0, 0.0, "curve too short")

    best: PeakReport | None = None
    for i in range(1, len(risk) - 1):
        left = risk[:i]
        right = risk[i + 1 :]
        if left.size == 0 or right.size == 0:
            continue
        li, ri = int(np.argmin(left)), int(np.argmin(right)) + i + 1
        # Must be a local max relative to both flanking minima.
        drop_right = risk[i] - risk[ri]
        drop_left = risk[i] - risk[li]
        if drop_right <= 0 or drop_left <= 0:
            continue
        prominence = float(min(drop_left, drop_right))
        noise = float(np.sqrt(sem[i] ** 2 + sem[ri] ** 2)) or 1e-12
        n_sigma = drop_right / noise
        cand = PeakReport(
            has_peak=n_sigma >= min_sigma,
            peak_index=i,
            peak_rank=float(ranks[i]),
            left_min_rank=float(ranks[li]),
            right_min_rank=float(ranks[ri]),
            prominence=prominence,
            n_sigma=float(n_sigma),
            reason="significant interior maximum"
            if n_sigma >= min_sigma
            else f"interior maximum only {n_sigma:.1f} sigma",
        )
        if best is None or cand.prominence > best.prominence:
            best = cand

    if best is None:
        return PeakReport(
            False, None, None, None, None, 0.0, 0.0,
            "curve is monotone or rises to a plateau (no second descent)",
        )
    return best


def monotonicity(risk: np.ndarray) -> float:
    """Spearman-like monotonicity score in ``[-1, 1]`` (1 = strictly increasing)."""
    risk = np.asarray(risk, dtype=float)
    if len(risk) < 2:
        return 0.0
    diffs = np.sign(np.diff(risk))
    return float(diffs.mean())
