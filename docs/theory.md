# Does LoRA rank play the role of model size?

A random-matrix analysis of rank-constrained fine-tuning.

Every formula below is validated against Monte-Carlo simulation in `tests/test_rmt.py`
and against the exact solver in `tests/test_solvers.py`. Where a prediction is only
asymptotic, the measured discrepancy is stated rather than hidden.

---

## 1. Setup: LoRA as rank-constrained regression

Freeze a base model and write its penultimate features as `x ∈ R^d`, drawn with
covariance `Σ = E[x xᵀ]`. A LoRA adapter on a weight matrix `W₀ ∈ R^{m×d}` produces

```
W = W₀ + ΔW,        ΔW = (α/r) B A,      B ∈ R^{m×r},  A ∈ R^{r×d}.
```

The image of the adapter family is exactly `{ΔW : rank(ΔW) ≤ r}`. Collecting the
`n` fine-tuning examples into `X ∈ R^{d×n}` and the residual targets
`Z = Y − W₀X ∈ R^{m×n}`, training to convergence solves

```
minimise ‖Z − ΔW X‖_F²      subject to    rank(ΔW) ≤ r.                     (1)
```

This is non-convex, but it has a closed-form global optimum. With the thin SVD
`X = Uₓ Sₓ Vₓᵀ` of rank `k`:

* only the component of `ΔW` on `range(Uₓ)` affects the fit, so put `ΔW = Θ Uₓᵀ`;
* the objective becomes `‖Z Vₓ − Θ Sₓ‖_F²` plus a constant;
* substituting `Ψ = Θ Sₓ` (with `Sₓ` invertible on its range) leaves an
  unconstrained best-rank-`r` approximation, solved by truncated SVD.

Hence

```
ΔŴ_r = TSVD_r(Z Vₓ) Sₓ⁻¹ Uₓᵀ.                                              (2)
```

`ldd.linear.solvers.fit_rank_constrained` implements (2), and
`test_beats_alternating_minimisation` checks it against a strong iterative
baseline — the closed form is never worse.

---

## 2. The whitened adapter is a spiked rectangular random matrix

Take `n > d` so the design is determined, and let `Z = ΔW⋆ X + E` with i.i.d.
noise of scale `σ`. The unconstrained solution is `ΔŴ_OLS = ΔW⋆ + E Xᵀ(XXᵀ)⁻¹`.
Risk is measured in the `Σ`-weighted norm, so define the **whitened** estimate
`M = ΔŴ_OLS Σ^{1/2}`. Writing `X = Σ^{1/2} X̃`:

```
E Xᵀ(XXᵀ)⁻¹ Σ^{1/2}
  = E X̃ᵀ Σ^{1/2} · Σ^{−1/2}(X̃X̃ᵀ)⁻¹Σ^{−1/2} · Σ^{1/2}
  = E X̃ᵀ (X̃X̃ᵀ)⁻¹.
```

**`Σ` cancels out of the noise term entirely.** This is the structural fact that
makes the problem tractable, and it says something concrete: the base model's
feature covariance does not change how much noise the adapter absorbs — it enters
*only* through the signal. So

```
M = S + N,     S = ΔW⋆ Σ^{1/2}  (rank r⋆, singular values θ₁ ≥ … ≥ θ_{r⋆}),
               N = E X̃ᵀ(X̃X̃ᵀ)⁻¹.
```

### 2.1 The noise scale (a correction that matters)

Conditional on `X̃`, the rows of `N` have covariance `σ²(X̃X̃ᵀ)⁻¹`. By the
inverse-Wishart mean, the per-entry variance is

```
s² = σ² · E[(X̃X̃ᵀ)⁻¹_jj] = σ² / (n − d − 1),        s = σ / √(n − d − 1).    (3)
```

The naive `σ/√n` **under-predicts the variance term by a factor `n/(n−d−1)`** —
a full factor of two at `n = 2d`. Measured entry variances agree with (3) to
better than 1% (`test_ols_noise_scale_matches_inverse_wishart`). This correction
is what took the theory-vs-experiment error from ~40% down to a few percent.

So `M` is a rank-`r⋆` spike plus an `m × d` noise matrix of scale `s`: exactly the
**rectangular spiked model**, with the adapter itself playing the role of the spike.

---

## 3. BBP: which adapter directions are visible at all

For `M = S + N` with `N` of entry-scale `s`, the Benaych-Georges–Nadakuditi
results give, with `β = m/d`:

**Detection threshold.**
```
θ_c = s (m d)^{1/4} = σ (m d)^{1/4} / √(n − d − 1).                          (4)
```

**Outlier location.** For `θ > θ_c` the corresponding singular value of `M` sits at
```
σ̂(θ) = √( (θ² + s²d)(θ² + s²m) ) / θ,                                        (5)
```
and for `θ ≤ θ_c` it sticks to the bulk edge `s(√d + √m)`. The two branches meet
continuously at `θ_c` (`test_singular_value_branches_meet_at_threshold`).

**Singular-vector overlaps.** With `û, v̂` the estimated directions,
```
|⟨û, u⟩|² = (θ⁴ − s⁴ m d) / (θ²(θ² + s² m))      (left,  in R^m)
|⟨v̂, v⟩|² = (θ⁴ − s⁴ m d) / (θ²(θ² + s² d))      (right, in R^d)             (6)
```
Note the pairing — the *left* vector lives in `R^m` and pairs with `s²m`. Getting
this backwards is a silent error that only appears when `m ≠ d`; the orientation
is pinned by `test_overlaps_match_monte_carlo`, and it implies
`|⟨û,u⟩| ≥ |⟨v̂,v⟩|`: the direction living in the larger space is harder to recover.

### 3.1 The rank-selection rule

A direction below `θ_c` contributes no signal and full bulk variance. Therefore

> **Keep exactly the adapter directions that clear the BBP threshold:**
> ```
> r_opt(n) = #{ k : θ_k > σ (m d)^{1/4} / √(n − d − 1) }.                     (7)
> ```

Two consequences that are directly useful in practice:

* **Optimal rank grows with data and then stops.** `θ_c ∝ n^{-1/2}`, so `r_opt`
  climbs as the fine-tuning set grows and saturates at the true rank `r⋆`. Rank
  is not something to scale indefinitely with data.
* **Halving a direction's strength quadruples the data needed to see it:**
  ```
  n_c(θ) = σ² √(m d) / θ²  + d + 1.                                          (8)
  ```

### 3.2 Where the base model's feature spectrum enters

Since `Σ` cancels from the noise (§2), it acts **only** through the spikes
`θ_k = σ_k(ΔW⋆ Σ^{1/2})`. The threshold `θ_c` in (4) contains no `Σ` at all.
This is a sharp, falsifiable claim, and it is tested in both directions.

**Direction 1 — hold the whitened spectrum fixed; `α` must do nothing.** Fixing
`θ` by construction (`TeacherSpec(whitened=True)`) and sweeping the decay:

| `α` | 0.0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| `d_eff` | 200.0 | 122.7 | 21.1 | 5.1 | **2.5** |
| best risk | 2.551324 | 2.551324 | 2.551324 | 2.551324 | 2.551324 |

The effective dimension moves by a factor of 80 and the risk is identical to six
decimals. `Σ` really does cancel.

**Direction 2 — hold the raw update fixed; now `α` acts, through the signal
alone.** With `TeacherSpec(whitened=False)` the spikes become
`θ_k = σ_k(ΔW⋆ Σ^{1/2})` and depend on the decay:

| `α` | 0.0 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|
| weakest spike `θ_{r⋆}` | 1.229 | 1.025 | 0.711 | **0.445** |
| threshold `θ_c` | 0.4859 | 0.4859 | 0.4859 | 0.4859 |
| optimal rank (measured) | 5 | 5 | 4 | 3 |

The threshold is **flat** while the weakest spike is compressed past it. So the
correct statement is not "fast-decaying features act like a narrower model" in
any variance sense — the noise is untouched — but rather:

> A faster-decaying base spectrum **compresses the weak directions of the
> required update below a fixed detection threshold**, so fewer ranks are worth
> keeping.

The participation ratio
```
d_eff = (tr Σ)² / ‖Σ‖_F²                                                      (9)
```
remains the right summary of how many feature directions are usable — for a
power law `λ_j ∝ j^{-α}` with `α > 1/2` it converges to a constant independent of
`d` (`test_effective_dimension_saturates_in_width_for_steep_spectra`) — but it
enters the *interpolation* count (11), not the detection threshold.

---

## 4. Risk curve, and the no-go theorem

### 4.1 Decomposition

Each direction of the rank-`r` fit falls into one of three buckets:

| bucket | condition | contribution |
|---|---|---|
| retained signal | `k ≤ min(r, r⋆)` | `σ̂_k² + θ_k² − 2σ̂_k θ_k·a_k·b_k` |
| retained noise | `r⋆ < k ≤ r` | `(k-th MP bulk singular value)²` |
| dropped signal | `r < k ≤ r⋆` | `θ_k²` |

with `a, b` the overlaps (6). Below threshold the overlaps vanish and the first
row degrades continuously to `edge² + θ²` — retaining an undetectable direction
costs bulk energy *and* still misses the signal, so no special-casing is needed.
Bucket 3 falls with `r`, bucket 2 rises with `r`: their sum is a **U-curve**.

Measured agreement with (2): median relative error **3.4%** at `n/d = 20`, **5.9%**
at `n/d = 5`, **11.3%** at `n/d = 2`, with the predicted and measured argmin
coinciding in all three. The residual at `n = 2d` is the separable-covariance
shape distortion — `N = (σ/√n)·G·W⁻¹` with `W` a sample covariance, whose spectrum
is a free multiplicative convolution rather than exactly Marchenko-Pastur. The
scale correction (3) captures its second moment but not its full shape.

### 4.1b Regime of validity — and a peak that *is* real

The derivation in §2 assumes a determined design (`n > d`), and the measured
optimal rank tracks the BBP rule (7) closely once `n ≳ 4d`. It does **not** hold
near or below `n = d`, and the way it fails is itself informative:

| `n/d` | measured `r_opt` | BBP `r_opt` |
|---|---|---|
| 0.125 – 0.5 | 1 – 2 | 2 – 5 |
| **1.0** | **0** | 5 |
| 2.0 | 4 | 5 |
| ≥ 4.0 | 5 | 5 |

At exactly `n = d` the measured optimum **collapses to zero** — the best adapter
is no adapter at all. This is the classical ridgeless catastrophe: the design's
smallest singular value approaches zero, the fitted update explodes in norm, and
every rank is worse than doing nothing.

The important reading is that **this is a double-descent peak on the `n/d` axis,
not on the rank axis.** Sweeping `n` at fixed rank produces the textbook
divergence at the interpolation threshold; sweeping rank at fixed `n` never does
(§4.2). The two axes are not interchangeable, and conflating them is precisely
the error the headline question invites. Below `n = d` the fit is row-space
determined and the BBP formulas — derived from an inverse-Wishart expansion that
requires `n > d + 1` — simply do not apply; `noise_scale` falls back to `σ/√n`
and is flagged rather than silently trusted.

### 4.2 The no-go theorem

Does the U-curve ever become a *double descent* curve — a peak followed by a
second descent? For a single linear adapter, no. The manifold of `m×d` matrices of
rank `≤ r` has dimension `r(m + d − r)`, and since `r ≤ min(m,d) ≤ (m+d)/2` the
maximum over the admissible range sits at `r = min(m,d)`, giving

```
max_r DOF(r) = min(m,d) · max(m,d) = m·d.                                    (10)
```

The fine-tuning set imposes `n·m` constraints, so

> **Interpolation is reachable if and only if `n ≤ d`.**
> (`test_no_go_single_linear_adapter_has_no_interior_peak`, 300 random configurations.)

And when `n ≤ d` the fit is already determined by the row space of the design:
the identifiable part of `Z` has rank `min(m, n)`, so `ΔŴ_r` **stops changing** once
`r ≥ min(m, n)`. The risk curve saturates at a plateau instead of descending again.

Both branches therefore rule out an interior peak, and the master formula
```
r_interp = [ (m + ñ) − √( (m + ñ)² − 4mn ) ] / 2,      ñ = min(n, d_eff),     (11)
```
collapses to exactly `min(m, n)` whenever `n ≤ d_eff`
(`test_interpolation_rank_collapses_to_min_m_n`), and has no real solution at all
when `4mn > (m + ñ)²`.

**Conclusion: for a single linear adapter, rank is not a model-size axis.** It is a
*spectral regulariser*. The right mental model is not "width" but "how many
principal directions of the update do I keep", and the correct setting is (7).

### 4.3 Rank is a ridge penalty

Making that precise: hard rank truncation and ridge are two points on the same
shrinkage family. Matching effective degrees of freedom,

```
Σ_i  ŝ_i² / (ŝ_i² + λ)  =  r                                                 (12)
```

defines `λ_eff(r)`, strictly decreasing in `r`
(`test_equivalent_ridge_is_decreasing_in_rank`). This converts a rank budget into
an interpretable regularisation strength, and is the sense in which "LoRA rank is
a regulariser, not a model size" is a theorem rather than a slogan.

---

## 5. Where rank-wise double descent *can* live

The obstruction in §4.2 is specific to a **single** adapter whose image is a set of
rank-`r` linear maps. It does not apply when:

1. **Adapters are composed across layers.** With `L` adapted matrices the trainable
   count is `P(r) = C·r`, `C = Σ_l (d_in^l + d_out^l)`, but the induced function
   class is not a rank-`r` linear map — the DOF bound (10) simply does not apply.
   `P(r)` can cross the constraint count `N` while the model is still genuinely
   underdetermined, which is the configuration classical double descent needs.
2. **The model is non-linear** and trained by gradient descent, so that above the
   threshold there are *many* interpolating solutions and the optimiser's implicit
   bias selects a low-norm one — the mechanism behind the second descent.
3. **The fine-tuning labels are noisy.** Without label noise the training set is
   realisable and there is nothing costly to memorise at the threshold.

This yields the prediction tested in `ldd.experiments.real_lora`:

> If a rank-wise peak exists, it sits at **`r_interp = N / C`**, where `N` is the
> number of fine-tuning target tokens and `C` the per-unit-rank parameter cost.

### 5.1 The experiment, and its answer: still no peak

A 2-layer causal transformer (`d_model=64`) is pretrained on Markov chain `A`,
then LoRA-fine-tuned on chain `B` with `n = 256` sequences (`N = 6144` target
tokens) and **25% label noise**. Adapters sit on `q_proj, v_proj, fc_in, fc_out`,
giving `C = 1792` and a predicted threshold `r_interp = 3.43`. Rank is swept
`1 … 64`, three seeds, base model shared across ranks within a seed.

Every condition from §5 is satisfied — composed adapters, a non-linear
GD-trained model, and label noise — and the sweep runs to **`P(r)/N = 18.7`**,
far past the threshold, with the adapter genuinely interpolating (train loss
`3.334 → 0.207`). The result:

| `r` | 1 | 3 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| `P(r)/N` | 0.29 | 0.88 | 1.17 | 2.33 | 4.67 | 9.33 | 18.67 |
| train | 3.334 | 2.976 | 2.724 | 1.803 | 0.832 | 0.330 | 0.207 |
| **test** | **3.397** | 3.601 | 3.787 | 4.231 | 4.525 | 4.682 | **4.868** |

**Test loss is strictly increasing at every one of the 12 steps.** The peak test
reports `no peak`; monotonicity after the minimum is `+1.00`. The optimum is
`r = 1`, the smallest non-trivial rank (and `r = 0`, the un-adapted base, is
worse at `≈3.81` — so adapting genuinely helps, just barely).

Two things are worth separating here:

* **The threshold is real.** Train loss crosses the Bayes error (3.077) at
  `r ≈ 2.5` against the predicted `r_interp = 3.43` — a ~27% miss, which is the
  right ballpark for a parameter-counting estimate. Beyond that point the
  adapter is fitting label noise, exactly as the counting argument says.
* **Crossing it produces no peak.** The classical picture predicts test error
  rising to a maximum near `P/N ≈ 1` and then *descending* as capacity grows.
  Here it rises through `P/N = 1` and keeps rising to `P/N = 18.7`, ending
  `+1.471` nats/token worse than `r = 1` — an excess-over-Bayes 5.6× larger.

So the §5 escape hatches are **necessary but not sufficient**. Depth,
non-linearity, GD training and label noise together still do not produce
rank-wise double descent.

The natural reading — offered as interpretation, not as something this
experiment proves — is that the second descent in width-wise double descent
comes from the optimiser gaining access to *lower-complexity* interpolants as
capacity grows. Increasing LoRA rank does not do that: it strictly enlarges a
perturbation set around a frozen base, adding room to memorise noise without
supplying any competing pressure toward a simpler solution. That is precisely
the behaviour of a regularisation knob (§4.3), now observed in the non-linear
regime where the §4.2 no-go theorem does not apply.

`ldd.analysis.peaks.detect_peak` requires a statistically significant interior
maximum *with a lower minimum on both sides*, so a curve that merely rises to a
plateau is correctly reported as "no peak" rather than talked into one.

---

## 6. Practical summary

| question | answer |
|---|---|
| Is LoRA rank a model-size axis? | No, for a single linear adapter — provably (§4.2). It is a spectral regulariser (§4.3). |
| Then how do I pick rank? | Count the directions clearing the BBP threshold, eq. (7). |
| How does the answer scale with data? | `r_opt` grows like the count of `θ_k > σ(md)^{1/4}/√n` and saturates at `r⋆`. |
| Does a wider base model need more rank? | Not by itself. `Σ` cancels from the noise, so the threshold is unmoved; a faster-decaying spectrum reduces the useful rank by compressing weak update directions below it (§3.2). |
| Does the answer depend on `n` vs `d`? | Yes, and sharply. The BBP rule holds for `n ≳ 4d`; at `n = d` the ridgeless catastrophe drives the optimal rank to **0** (§4.1b). |
| Can I ever see a double-descent peak in rank? | Not in anything tested here. The single-adapter case is ruled out provably (§4.2); the deep, non-linear, GD-trained, label-noise case shows a strictly increasing curve out to `P/N = 18.7` (§5.1). |
| Why do practitioners rarely report one? | Because on this evidence there is none to report on the rank axis. Rank traverses only the regularisation branch. |
| What is the practical cost of over-ranking? | In §5.1, going from the optimal `r=1` to `r=64` costs **+1.47 nats/token** — 5.6× the excess over Bayes — with training loss falling to 0.21 the whole way. Training loss cannot tell you this. |

## References

- Baik, Ben Arous & Péché (2005), *Phase transition of the largest eigenvalue for non-null complex sample covariance matrices*.
- Benaych-Georges & Nadakuditi (2012), *The singular values and vectors of low rank perturbations of large rectangular random matrices*.
- Marchenko & Pastur (1967), *Distribution of eigenvalues for some sets of random matrices*.
- Anderson (1951), *Estimating linear restrictions on regression coefficients for multivariate normal distributions* (reduced-rank regression).
- Belkin, Hsu, Ma & Mandal (2019), *Reconciling modern machine-learning practice and the classical bias–variance trade-off*.
- Nakkiran et al. (2021), *Deep double descent: where bigger models and more data hurt*.
- Hu et al. (2021), *LoRA: Low-rank adaptation of large language models*.
