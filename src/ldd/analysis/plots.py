"""Figure generation.

Palette is the Okabe-Ito colourblind-safe set, ordered so that every adjacent
pair clears a deuteranopia/tritanopia separation of dE >= 10 (OKLab x100). Series
are additionally direct-labelled so identity is never carried by colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

__all__ = ["PALETTE", "plot_rank_sweep", "plot_sample_size", "plot_spectrum", "plot_real_lora"]

# Fixed order, never cycled. Validated for CVD separation.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#dcdcdc"


def _style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, color=INK, pad=10, loc="left")
    ax.set_xlabel(xlabel, fontsize=9.5, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9.5, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def _save(fig: plt.Figure, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def plot_rank_sweep(df: pd.DataFrame, path: Path | str, title: str | None = None) -> Path:
    """Measured vs RMT-predicted risk, plus the bias/variance decomposition."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    r = df["rank"].to_numpy()

    ax.plot(r, df["risk_mean"], color=PALETTE[0], lw=2, label="measured")
    if "risk_sem" in df:
        ax.fill_between(
            r,
            df["risk_mean"] - 2 * df["risk_sem"],
            df["risk_mean"] + 2 * df["risk_sem"],
            color=PALETTE[0], alpha=0.18, lw=0,
        )
    ax.plot(r, df["risk_pred"], color=PALETTE[1], lw=2, ls="--", label="RMT prediction")

    r_opt = int(df["r_opt_pred"].iloc[0])
    ax.axvline(r_opt, color=MUTED, lw=1.2, ls=":")
    ax.annotate(
        f"BBP rank {r_opt}",
        xy=(r_opt, ax.get_ylim()[1]), xytext=(4, -12),
        textcoords="offset points", fontsize=8.5, color=MUTED,
    )
    n, d, m = (int(df[k].iloc[0]) for k in ("n", "d", "m"))
    _style(
        ax,
        title or f"Excess risk vs LoRA rank  (n={n}, d={d}, m={m})",
        "adapter rank r", "excess test risk",
    )
    ax.legend(frameon=False, fontsize=9)

    ax2.plot(r, df["pred_bias"], color=PALETTE[2], lw=2, label="bias (dropped signal)")
    ax2.plot(r, df["pred_variance"], color=PALETTE[3], lw=2, label="variance (retained noise)")
    ax2.plot(r, df["pred_distortion"], color=PALETTE[4], lw=2, label="distortion (BBP tilt)")
    _style(ax2, "Predicted decomposition", "adapter rank r", "risk contribution")
    ax2.legend(frameon=False, fontsize=9)
    return _save(fig, path)


def plot_sample_size(df: pd.DataFrame, path: Path | str) -> Path:
    """Optimal rank vs fine-tuning set size: BBP rule against measurement.

    Shades the ``n <= d`` region, where the BBP derivation does not apply: there
    the ridgeless fit is ill-conditioned and the measured optimum collapses
    toward zero for reasons that have nothing to do with the spike spectrum.
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(df["n"], df["r_opt_emp"], color=PALETTE[0], lw=2, marker="o", ms=6,
            label="measured optimal rank")
    ax.plot(df["n"], df["r_opt_pred_bbp"], color=PALETTE[1], lw=2, ls="--", marker="s", ms=5,
            label="BBP prediction")

    if "d" in df:
        d = float(df["d"].iloc[0])
        lo = float(min(df["n"]))
        if lo < d:
            ax.axvspan(lo * 0.9, d, color=MUTED, alpha=0.10, lw=0)
            ax.annotate("n ≤ d: ridgeless regime,\nBBP assumptions void",
                        xy=(lo * 0.95, ax.get_ylim()[1] * 0.55), fontsize=8,
                        color=MUTED, ha="left", va="top")
        ax.axvline(d, color=MUTED, lw=1.2, ls=":")
        ax.annotate(f"n = d = {d:.0f}", xy=(d, ax.get_ylim()[1]), xytext=(4, -12),
                    textcoords="offset points", fontsize=8.5, color=MUTED)

    ax.set_xscale("log")
    _style(ax, "Optimal rank tracks the BBP rule once the design is determined",
           "fine-tuning examples n (log)", "optimal rank r*")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    return _save(fig, path)


def plot_spectrum(df: pd.DataFrame, path: Path | str) -> Path:
    """How the base model's feature decay changes the optimal rank, and why.

    Left: optimal rank vs decay. Right: the mechanism -- the detection threshold
    is *flat* in ``alpha`` (``Sigma`` cancels from the noise), so the entire effect
    runs through the signal, whose weakest spike is compressed below threshold.
    """
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax.plot(df["alpha"], df["r_opt_emp"], color=PALETTE[0], lw=2, marker="o", ms=6,
            label="measured optimal rank")
    ax.plot(df["alpha"], df["r_opt_pred_bbp"], color=PALETTE[1], lw=2, ls="--", marker="s", ms=5,
            label="BBP prediction")
    for _, row in df.iterrows():
        ax.annotate(f"$d_{{eff}}$={row['d_eff']:.0f}", xy=(row["alpha"], row["r_opt_emp"]),
                    xytext=(0, 9), textcoords="offset points", fontsize=7.5,
                    color=MUTED, ha="center")
    _style(ax, "Faster-decaying base features need less rank",
           r"feature spectrum decay $\alpha$  ($\lambda_j \propto j^{-\alpha}$)", "optimal rank r*")
    ax.legend(frameon=False, fontsize=9)

    if "theta_min_eff" in df:
        ax2.plot(df["alpha"], df["theta_min_eff"], color=PALETTE[2], lw=2, marker="o", ms=6,
                 label=r"weakest spike $\theta_{r^*}$")
        ax2.plot(df["alpha"], df["theta_c"], color=PALETTE[3], lw=2, ls="--",
                 label=r"detection threshold $\theta_c$")
        ax2.annotate(r"$\theta_c$ is flat: $\Sigma$ cancels from the noise",
                     xy=(float(df["alpha"].iloc[len(df) // 2]), float(df["theta_c"].iloc[0])),
                     xytext=(0, 10), textcoords="offset points", fontsize=8, color=MUTED)
        _style(ax2, "Mechanism: the signal moves, the threshold does not",
               r"feature spectrum decay $\alpha$", "singular value")
        ax2.legend(frameon=False, fontsize=9)
    return _save(fig, path)


def plot_real_lora(df: pd.DataFrame, path: Path | str) -> Path:
    """Gradient-trained LoRA: train/test loss vs rank against the P(r)=N threshold."""
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    r = df["rank"].to_numpy()
    ax.plot(r, df["test_loss"], color=PALETTE[0], lw=2, marker="o", ms=5, label="test loss")
    if "test_loss_sem" in df:
        ax.fill_between(r, df["test_loss"] - 2 * df["test_loss_sem"],
                        df["test_loss"] + 2 * df["test_loss_sem"],
                        color=PALETTE[0], alpha=0.18, lw=0)
    ax.plot(r, df["train_loss"], color=PALETTE[1], lw=2, ls="--", marker="s", ms=4,
            label="train loss")
    if "bayes_b" in df:
        ax.axhline(float(df["bayes_b"].iloc[0]), color=PALETTE[2], lw=1.4, ls="-.",
                   label="Bayes error")

    r_int = float(df["r_interp_pred"].iloc[0])
    ax.axvline(r_int, color=MUTED, lw=1.2, ls=":")
    ax.annotate(f"$P(r)=N$ at r={r_int:.1f}", xy=(r_int, ax.get_ylim()[1]),
                xytext=(5, -12), textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_xticks(r)
    ax.set_xticklabels([str(int(v)) for v in r])
    _style(ax, "Gradient-trained LoRA on a small transformer",
           "adapter rank r (log$_2$)", "cross-entropy (nats/token)")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, path)
