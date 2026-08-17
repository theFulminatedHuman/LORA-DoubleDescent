# Does LoRA rank play the role of "model size"?

A random-matrix-theory study of **rank-wise double descent** in parameter-efficient
fine-tuning — with an exactly-solvable model, a closed-form rank-selection rule,
and a gradient-trained transformer experiment that tests where the theory stops.

Classical double descent varies width, depth, or epochs. LoRA rank is the obvious
fourth axis, and "what rank should I use?" is a question practitioners actually
have to answer. This repository asks whether rank behaves like model size — and
finds that, in the exactly-solvable case, **it provably does not**.

---

## The headline

**No.** Rank does not play the role of model size — and the search for a
rank-wise double-descent peak comes up empty on both fronts tested here:

| setting | result |
|---|---|
| Single linear adapter, exact global optimum | **Provably** no interior peak (a theorem, §4.2) |
| 2-layer transformer, LoRA on 4 matrices, GD-trained, 25% label noise, out to `P(r)/N = 18.7` | **Strictly increasing** test loss at all 12 rank steps — no peak |

In the transformer sweep the optimal rank is **`r = 1`**, and pushing to `r = 64`
costs **+1.47 nats/token** while *training* loss falls from 3.33 to 0.21. The
interpolation threshold is real — train loss crosses the Bayes error near the
predicted `r = N/C` — but crossing it produces monotone degradation, not a peak.

The peak does exist, just on a different axis: sweeping `n` at fixed rank, the
optimal rank collapses to **0 at `n = d`**. Rank and width are not
interchangeable, and that conflation is exactly what the question invites.

## The theory in one paragraph

For a single linear adapter fit to the global optimum, the rank-`r` matrix
manifold has `max_r DOF(r) = m·d` degrees of freedom against `n·m` constraints, so
interpolation is reachable **if and only if `n ≤ d`** — and in exactly that regime
the fit is already pinned by the row space of the design, so the risk curve
*saturates* rather than descending a second time. Both branches rule out an
interior peak. Rank is therefore not a model-size axis but a **spectral
regulariser**, equivalent to a ridge penalty via a computable dictionary
`λ_eff(r)`. What *does* govern rank selection is the BBP phase transition of a
spiked rectangular random matrix, in which the adapter itself is the spike:

```
                    σ (m d)^{1/4}
r_opt(n)  =  # { k : θ_k  >  ───────────── }
                              √(n − d − 1)
```

Keep exactly the adapter directions whose signal strength clears the noise bulk.

---

## Why this is worth reading

- **A negative result with teeth.** Rather than assuming the peak exists and
  tuning until one appears, the no-go theorem says precisely when it cannot,
  and the transformer experiment then tests every escape hatch the theorem
  leaves open — composed adapters, non-linearity, GD training, label noise —
  and still finds no peak. The escape hatches are necessary but not sufficient.
- **A result you can act on Monday.** With a small, noisy fine-tuning set the
  optimal rank was **1**, and the usual `r ∈ [8,64]` default was 0.8–1.5
  nats/token worse. Training loss was *monotonically improving* the whole time,
  so it could not have told you.
- **A rank-selection rule you can actually use**, with data-scaling
  `n_c(θ) = σ²√(md)/θ² + d + 1` — halve a direction's strength, quadruple the data.
- **A falsifiable structural claim, tested in both directions.** `Σ` cancels from
  the noise term, so the detection threshold contains no `Σ` at all. Holding the
  whitened spectrum fixed, `d_eff` moves by 80× and the risk is *identical to six
  decimals*. Holding the raw update fixed instead, the threshold stays flat while
  the weakest spike is compressed past it. So a faster-decaying base spectrum does
  not act like a narrower model in any variance sense — it compresses weak update
  directions below a **fixed** threshold.
- **Everything is validated, not asserted.** Each closed form is checked against
  Monte-Carlo; the theory-vs-experiment error is *reported*, including where it
  degrades and why.

---

## Quickstart

```bash
pip install -e ".[dev,nn]"       # or: make setup

ldd theory  --n 800 --d 200 --m 100          # rank-selection predictions
ldd sweep   --n 800 --d 200 --m 100 --plot   # theory vs measurement
ldd phase   --plot                           # optimal rank vs dataset size
ldd spectrum --plot                          # optimal rank vs feature decay
ldd real    --plot                           # gradient-trained LoRA sweep
make test                                    # full suite
```

`ldd theory` output:

```
configuration      n=800  d=200  m=100  alpha=0.0  sigma=1.0
effective dim      d_eff = 200.0  (nominal d = 200)
noise scale        s = 0.04086   (naive sigma/sqrt(n) = 0.03536)
BBP threshold      theta_c = 0.4859
spike spectrum     [3.    2.4   1.92  1.536 1.229]
optimal rank       r_opt = 5
interp. rank       r_interp = unreachable
peak reachable     False

per-spike detectability (needs n >= n_c):
  spike 1: theta=3.000  n_c=   216.7   detected
  spike 2: theta=2.400  n_c=   225.6   detected
  spike 3: theta=1.920  n_c=   239.4   detected
  spike 4: theta=1.536  n_c=   260.9   detected
  spike 5: theta=1.229  n_c=   294.7   detected
```

---

## What the theory predicts, and what was measured

| prediction | status |
|---|---|
| BBP threshold `θ_c = s(md)^{1/4}`, outlier location, both overlap formulas | matches Monte-Carlo to **< 1.5%** |
| OLS noise scale `s = σ/√(n−d−1)` (not `σ/√n`) | matches to **< 1%**; the naive form is off by `n/(n−d−1)` — 2× at `n=2d` |
| Closed-form risk curve vs the exact solver | median relative error **3.4%** (`n/d=20`), **5.9%** (`n/d=5`), **11.3%** (`n/d=2`); argmin matches exactly in all three |
| `r_opt` = count of spikes above threshold | measured argmin matches the BBP count **once `n ≳ 4d`** |
| No interior peak for a single linear adapter | verified over 300 random `(n,d,m)`; every measured curve is a U rising to a plateau |
| `r_interp` collapses to `min(m,n)` when `n ≤ d_eff` | exact |

**Where the theory stops, and why that matters.** The BBP rule assumes a
determined design. Sweeping `n` at fixed rank, the measured optimum collapses to
**zero at exactly `n = d`** — the best adapter is no adapter — because the
ridgeless fit is catastrophically ill-conditioned there. That is a genuine
double-descent peak, but it lives on the **`n/d` axis, not the rank axis**.
Sweeping rank at fixed `n` never produces one. The two axes are not
interchangeable, and treating rank as a stand-in for width is exactly the error
the headline question invites.

The residual error at `n = 2d` is honest and explained: the OLS noise is
`(σ/√n)·G·W⁻¹` with `W` a sample covariance, so its spectrum is a free
multiplicative convolution rather than exactly Marchenko-Pastur. The scale
correction fixes the second moment but not the full shape.

### Figures

| | |
|---|---|
| ![rank sweep](docs/figures/rank_sweep.png) | Measured vs predicted risk, and the bias/variance/distortion split. |
| ![optimal rank vs n](docs/figures/optimal_rank_vs_n.png) | Optimal rank climbs with data, then **saturates** at the true rank. |
| ![optimal rank vs alpha](docs/figures/optimal_rank_vs_alpha.png) | Faster-decaying base features need less rank — and the mechanism: the threshold is flat, the signal moves. |
| ![real lora](docs/figures/real_lora_sweep.png) | Gradient-trained LoRA: train loss dives past the Bayes floor at the `P(r)=N` threshold while test loss rises monotonically — no peak, no second descent. |

---

## Repository layout

```
src/ldd/
  rmt/          Marchenko-Pastur, rectangular BBP, risk curve, rank predictions
  linear/       exact global rank-constrained solver + spiked task generator
  nn/           LoRA layer & injection, tiny causal transformer, Markov task
  experiments/  rank sweeps, sample-size phase, feature-spectrum sweep, real LoRA
  analysis/     peak detection with significance testing, figures
  cache.py      content-addressed result cache
  cli.py        `ldd` command line
docs/theory.md  full derivation
tests/          Monte-Carlo validation of every closed form
```

**Engineering notes.** The rank sweep shares two SVDs across all ranks, so the
marginal cost of an extra rank is one matrix product rather than a refit. Results
are content-addressed by config hash, so changing one parameter reuses everything
else and the whole figure pipeline re-runs in seconds. Peak detection is a
significance test, not an eyeball: it requires an interior maximum with a lower
minimum on **both** sides, so a curve that rises to a plateau is correctly
reported as "no peak". CI runs lint, mypy, the test suite, and an end-to-end
smoke sweep on Python 3.10 and 3.12.

---

## Reproducing

```bash
make all          # lint, test, and rebuild every figure from scratch
make real         # the gradient-trained LoRA sweep (a few minutes on CPU)
```

Everything runs on CPU; no GPU is required.

## Further reading

`docs/theory.md` carries the full derivation, including the cancellation of `Σ`
from the noise term, the inverse-Wishart scale correction, the risk
decomposition, the no-go theorem, and the rank↔ridge dictionary.
