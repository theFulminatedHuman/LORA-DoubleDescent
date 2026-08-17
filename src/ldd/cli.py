"""``ldd`` command-line interface.

Subcommands
-----------
``theory``    print the rank-selection predictions for a configuration
``sweep``     rank sweep on the synthetic spiked task (theory vs measurement)
``phase``     optimal rank as a function of fine-tuning set size
``spectrum``  effect of the base model's feature-spectrum decay
``real``      gradient-trained LoRA rank sweep on a small transformer
``figures``   regenerate every figure from cached results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis.peaks import detect_peak
from .cache import ResultCache
from .config import apply_config, load_config
from .experiments.sweeps import SweepConfig, rank_sweep, sample_size_phase, spectrum_sweep
from .linear.teacher import CovarianceSpec, TeacherSpec
from .rmt.predict import (
    critical_sample_size,
    effective_dimension,
    interpolation_rank,
    noise_scale,
    optimal_rank,
    peak_is_reachable,
)
from .rmt.spiked import bbp_threshold

FIG_DIR = Path("docs/figures")


def _sweep_config(args: argparse.Namespace) -> SweepConfig:
    """Build a sweep config: dataclass defaults < YAML file < explicit CLI flags."""
    cfg = SweepConfig()
    if getattr(args, "config", None):
        cfg = apply_config(cfg, load_config(args.config))
    explicit = {
        name: getattr(args, name)
        for name in (
            "n", "d", "m", "alpha", "sigma", "teacher_rank",
            "theta_top", "decay", "seeds", "max_rank",
        )
        if getattr(args, name, None) is not None
    }
    return apply_config(cfg, explicit)


def _add_common(p: argparse.ArgumentParser) -> None:
    """Flags default to ``None`` so that "unset" is distinguishable from "set to the default".

    Precedence is dataclass defaults < ``--config`` file < explicit flags.
    """
    p.add_argument("--config", type=str, default=None, help="YAML config file")
    p.add_argument("--n", type=int, default=None, help="fine-tuning set size")
    p.add_argument("--d", type=int, default=None, help="input width")
    p.add_argument("--m", type=int, default=None, help="output width")
    p.add_argument("--alpha", type=float, default=None, help="feature spectrum decay")
    p.add_argument("--sigma", type=float, default=None, help="label-noise scale")
    p.add_argument("--teacher-rank", type=int, default=None, dest="teacher_rank")
    p.add_argument("--theta-top", type=float, default=None, dest="theta_top")
    p.add_argument("--decay", type=float, default=None, help="spike decay ratio")
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--max-rank", type=int, default=None, dest="max_rank")
    p.add_argument("--force", action="store_true", help="ignore cached results")


def cmd_theory(args: argparse.Namespace) -> int:
    cfg = _sweep_config(args)
    cov = CovarianceSpec(d=cfg.d, alpha=cfg.alpha)
    teacher = TeacherSpec(m=cfg.m, rank=cfg.teacher_rank,
                          theta_top=cfg.theta_top, decay=cfg.decay)
    theta = teacher.spectrum()
    d_eff = effective_dimension(cov.eigenvalues())
    s = noise_scale(cfg.sigma, cfg.n, cfg.d)
    tc = bbp_threshold(cfg.m, cfg.d, s)
    r_int = interpolation_rank(cfg.n, cfg.m, d_eff)

    print(f"configuration      n={cfg.n}  d={cfg.d}  m={cfg.m}  "
          f"alpha={cfg.alpha}  sigma={cfg.sigma}")
    print(f"effective dim      d_eff = {d_eff:.1f}  (nominal d = {cfg.d})")
    print(f"noise scale        s = {s:.5f}   (naive sigma/sqrt(n) = "
          f"{cfg.sigma / np.sqrt(cfg.n):.5f})")
    print(f"BBP threshold      theta_c = {tc:.4f}")
    print(f"spike spectrum     {np.array2string(theta, precision=3)}")
    print(f"optimal rank       r_opt = {optimal_rank(theta, cfg.m, cfg.d, cfg.sigma, cfg.n)}")
    print(f"interp. rank       r_interp = {r_int if r_int is not None else 'unreachable'}")
    print(f"peak reachable     {peak_is_reachable(cfg.n, cfg.m, d_eff)}")
    print("\nper-spike detectability (needs n >= n_c):")
    for k, th in enumerate(theta):
        nc = critical_sample_size(float(th), cfg.m, cfg.d, cfg.sigma)
        mark = "detected" if th > tc else "below threshold"
        print(f"  spike {k + 1}: theta={th:.3f}  n_c={nc:8.1f}   {mark}")
    return 0


def _report_curve(df: pd.DataFrame) -> None:
    rep = detect_peak(df["rank"].to_numpy(), df["risk_mean"].to_numpy(),
                      df.get("risk_sem", pd.Series(np.zeros(len(df)))).to_numpy())
    emp = int(df.loc[df["risk_mean"].idxmin(), "rank"])
    pred = int(df["r_opt_pred"].iloc[0])
    e, p = df["risk_mean"].to_numpy(), df["risk_pred"].to_numpy()
    rel = np.median(np.abs(e - p) / np.maximum(e, 1e-12))
    print(f"  optimal rank   measured {emp}   BBP predicted {pred}")
    print(f"  theory error   median relative {rel:.1%}")
    print(f"  peak test      {rep}")


def cmd_sweep(args: argparse.Namespace) -> int:
    cfg = _sweep_config(args)
    cache = ResultCache()
    df = cache.load_or_compute({"kind": "rank_sweep", **cfg.as_dict()},
                               lambda: rank_sweep(cfg), force=args.force)
    _report_curve(df)
    if args.plot:
        from .analysis.plots import plot_rank_sweep
        print("  figure         ", plot_rank_sweep(df, FIG_DIR / "rank_sweep.png"))
    return 0


def cmd_phase(args: argparse.Namespace) -> int:
    cfg = _sweep_config(args)
    ns = args.n_values or [25, 50, 100, 200, 400, 800, 1600, 3200]
    cache = ResultCache()
    df = cache.load_or_compute({"kind": "phase", "n_values": ns, **cfg.as_dict()},
                               lambda: sample_size_phase(cfg, ns), force=args.force)
    print(df.to_string(index=False))
    if args.plot:
        from .analysis.plots import plot_sample_size
        print("figure:", plot_sample_size(df, FIG_DIR / "optimal_rank_vs_n.png"))
    return 0


def cmd_spectrum(args: argparse.Namespace) -> int:
    cfg = _sweep_config(args)
    alphas = args.alphas or [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    cache = ResultCache()
    df = cache.load_or_compute({"kind": "spectrum", "alphas": alphas, **cfg.as_dict()},
                               lambda: spectrum_sweep(cfg, alphas), force=args.force)
    print(df.to_string(index=False))
    if args.plot:
        from .analysis.plots import plot_spectrum
        print("figure:", plot_spectrum(df, FIG_DIR / "optimal_rank_vs_alpha.png"))
    return 0


def cmd_real(args: argparse.Namespace) -> int:
    try:
        from .experiments.real_lora import RealLoRAConfig, real_rank_sweep
    except ImportError:
        print("pytorch is required: pip install -e '.[nn]'", file=sys.stderr)
        return 2

    cfg = RealLoRAConfig()
    if args.config:
        cfg = apply_config(cfg, load_config(args.config))
    explicit = {
        k: v
        for k, v in {
            "n_finetune": args.n_finetune, "label_noise": args.label_noise,
            "seeds": args.seeds, "finetune_steps": args.finetune_steps,
            "pretrain_steps": args.pretrain_steps,
            "targets": tuple(args.targets) if args.targets else None,
        }.items()
        if v is not None
    }
    cfg = apply_config(cfg, explicit)
    cache = ResultCache()
    df = cache.load_or_compute({"kind": "real_lora", **cfg.as_dict()},
                               lambda: real_rank_sweep(cfg), force=args.force)
    print(df.to_string(index=False))
    rep = detect_peak(df["rank"].to_numpy(), df["test_loss"].to_numpy(),
                      df["test_loss_sem"].to_numpy())
    print(f"\ninterpolation threshold P(r)=N at r = {df['r_interp_pred'].iloc[0]:.2f}")
    print(f"peak test: {rep}")
    if args.plot:
        from .analysis.plots import plot_real_lora
        print("figure:", plot_real_lora(df, FIG_DIR / "real_lora_sweep.png"))
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    """Regenerate all figures, running any sweep that is not yet cached."""
    from .analysis.plots import (
        plot_rank_sweep,
        plot_sample_size,
        plot_spectrum,
    )
    cache = ResultCache()
    cfg = SweepConfig(n=800, d=200, m=100, seeds=6)
    made = []
    df = cache.load_or_compute({"kind": "rank_sweep", **cfg.as_dict()},
                               lambda: rank_sweep(cfg), force=args.force)
    made.append(plot_rank_sweep(df, FIG_DIR / "rank_sweep.png"))
    ns = [25, 50, 100, 200, 400, 800, 1600, 3200]
    dfp = cache.load_or_compute({"kind": "phase", "n_values": ns, **cfg.as_dict()},
                                lambda: sample_size_phase(cfg, ns), force=args.force)
    made.append(plot_sample_size(dfp, FIG_DIR / "optimal_rank_vs_n.png"))
    alphas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    dfs = cache.load_or_compute({"kind": "spectrum", "alphas": alphas, **cfg.as_dict()},
                                lambda: spectrum_sweep(cfg, alphas), force=args.force)
    made.append(plot_spectrum(dfs, FIG_DIR / "optimal_rank_vs_alpha.png"))
    real_csv = Path("results/real_lora_sweep.csv")
    if real_csv.exists():
        from .analysis.plots import plot_real_lora
        made.append(plot_real_lora(pd.read_csv(real_csv), FIG_DIR / "real_lora_sweep.png"))
    for pth in made:
        print("wrote", pth)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ldd", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    for name, fn, helptext in [
        ("theory", cmd_theory, "print rank-selection predictions"),
        ("sweep", cmd_sweep, "rank sweep: theory vs measurement"),
        ("phase", cmd_phase, "optimal rank vs fine-tuning set size"),
        ("spectrum", cmd_spectrum, "optimal rank vs feature-spectrum decay"),
    ]:
        sp = sub.add_parser(name, help=helptext)
        _add_common(sp)
        sp.add_argument("--plot", action="store_true")
        sp.set_defaults(func=fn)
        if name == "phase":
            sp.add_argument("--n-values", type=int, nargs="+", default=None, dest="n_values")
        if name == "spectrum":
            sp.add_argument("--alphas", type=float, nargs="+", default=None)

    sr = sub.add_parser("real", help="gradient-trained LoRA rank sweep")
    sr.add_argument("--config", type=str, default=None, help="YAML config file")
    sr.add_argument("--n-finetune", type=int, default=None, dest="n_finetune")
    sr.add_argument("--label-noise", type=float, default=None, dest="label_noise")
    sr.add_argument("--seeds", type=int, default=None)
    sr.add_argument("--finetune-steps", type=int, default=None, dest="finetune_steps")
    sr.add_argument("--pretrain-steps", type=int, default=None, dest="pretrain_steps")
    sr.add_argument("--targets", nargs="+", default=None)
    sr.add_argument("--plot", action="store_true")
    sr.add_argument("--force", action="store_true")
    sr.set_defaults(func=cmd_real)

    sf = sub.add_parser("figures", help="regenerate all figures")
    sf.add_argument("--force", action="store_true")
    sf.set_defaults(func=cmd_figures)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
