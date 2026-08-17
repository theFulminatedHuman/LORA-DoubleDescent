"""Build the summary artifact with the real figures inlined as data URIs."""
import base64
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "summary.html"


def img(name: str) -> str:
    b = (ROOT / "docs" / "figures" / f"{name}.png").read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode()


HEAD = """<title>Does LoRA Rank Act Like Model Size?</title>
<style>
:root{
  --paper:#f6f8fb; --card:#ffffff; --ink:#131922; --body:#2c3644; --muted:#5d6b7c;
  --rule:#dde3eb; --rule-strong:#c3ccd8;
  --accent:#0060a0; --accent-soft:#e7f0f8; --cost:#c2500a; --cost-soft:#fbeee4;
  --good:#0f7a5a; --shadow:0 1px 2px rgba(19,25,34,.05),0 8px 24px -12px rgba(19,25,34,.12);
  --display:ui-serif,"Iowan Old Style","Source Serif 4",Palatino,Georgia,serif;
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --paper:#0d1219; --card:#141b25; --ink:#e8eef6; --body:#c2ccd9; --muted:#8b98a8;
    --rule:#242e3b; --rule-strong:#33404f;
    --accent:#5aa9e0; --accent-soft:#152532; --cost:#f0904e; --cost-soft:#2a1d13;
    --good:#4cbf98; --shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px -12px rgba(0,0,0,.6);
  }
}
:root[data-theme="dark"]{
  --paper:#0d1219; --card:#141b25; --ink:#e8eef6; --body:#c2ccd9; --muted:#8b98a8;
  --rule:#242e3b; --rule-strong:#33404f;
  --accent:#5aa9e0; --accent-soft:#152532; --cost:#f0904e; --cost-soft:#2a1d13;
  --good:#4cbf98; --shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px -12px rgba(0,0,0,.6);
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--paper); color:var(--body);
  font-family:var(--sans); font-size:17px; line-height:1.65;
  -webkit-font-smoothing:antialiased;
}
.wrap{max-width:760px; margin:0 auto; padding:64px 24px 96px; display:flex; flex-direction:column; gap:56px}
h1,h2,h3{font-family:var(--display); color:var(--ink); text-wrap:balance; margin:0; font-weight:600}
h1{font-size:clamp(2rem,5.2vw,3rem); line-height:1.12; letter-spacing:-.018em}
h2{font-size:1.5rem; line-height:1.25; letter-spacing:-.01em}
h3{font-size:1.075rem}
p{margin:0}
a{color:var(--accent)}
.eyebrow{
  font-family:var(--mono); font-size:.72rem; letter-spacing:.14em; text-transform:uppercase;
  color:var(--muted); margin:0;
}
.stack{display:flex; flex-direction:column; gap:16px}
.stack-sm{display:flex; flex-direction:column; gap:10px}
.lede{font-size:1.14rem; color:var(--body)}
mark{background:var(--accent-soft); color:var(--ink); padding:.06em .3em; border-radius:3px}

/* the threshold motif: a labelled rule, echoing the BBP boundary */
.threshold{display:flex; align-items:center; gap:14px}
.threshold::before,.threshold::after{content:""; height:1px; background:var(--rule-strong); flex:1}
.threshold span{
  font-family:var(--mono); font-size:.7rem; letter-spacing:.13em; text-transform:uppercase;
  color:var(--muted); white-space:nowrap;
}

.verdict{
  background:var(--card); border:1px solid var(--rule); border-left:3px solid var(--accent);
  border-radius:4px; padding:26px 28px; box-shadow:var(--shadow);
  display:flex; flex-direction:column; gap:14px;
}
.verdict .answer{font-family:var(--display); font-size:2.4rem; line-height:1; color:var(--accent); font-weight:600}

.cases{display:grid; gap:14px}
@media(min-width:660px){.cases{grid-template-columns:1fr 1fr}}
.case{
  background:var(--card); border:1px solid var(--rule); border-radius:4px;
  padding:20px 22px; display:flex; flex-direction:column; gap:10px;
}
.case .tag{
  font-family:var(--mono); font-size:.68rem; letter-spacing:.12em; text-transform:uppercase;
  color:var(--muted);
}
.case .out{font-family:var(--mono); font-size:.9rem; color:var(--cost); font-weight:600}
.case p{font-size:.94rem}

.tiles{display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(148px,1fr))}
.tile{background:var(--card); border:1px solid var(--rule); border-radius:4px; padding:16px 18px}
.tile .n{
  font-family:var(--mono); font-size:1.5rem; color:var(--ink); font-weight:600;
  font-variant-numeric:tabular-nums; line-height:1.15; display:block;
}
.tile .n.cost{color:var(--cost)}
.tile .k{font-size:.8rem; color:var(--muted); display:block; margin-top:5px; line-height:1.4}

.math{
  background:var(--card); border:1px solid var(--rule); border-radius:4px;
  padding:18px 20px; font-family:var(--mono); font-size:.92rem; color:var(--ink);
  overflow-x:auto; line-height:1.7;
}
.math .cmt{color:var(--muted)}

figure{margin:0; display:flex; flex-direction:column; gap:10px}
figure img{width:100%; height:auto; display:block; border:1px solid var(--rule); border-radius:4px; background:#fff}
figcaption{font-size:.86rem; color:var(--muted); line-height:1.5}

.tablewrap{overflow-x:auto; border:1px solid var(--rule); border-radius:4px; background:var(--card)}
table{border-collapse:collapse; width:100%; font-family:var(--mono); font-size:.83rem;
  font-variant-numeric:tabular-nums}
th,td{padding:9px 13px; text-align:right; white-space:nowrap; border-bottom:1px solid var(--rule)}
th:first-child,td:first-child{text-align:left}
thead th{color:var(--muted); font-weight:600; font-size:.72rem; letter-spacing:.07em; text-transform:uppercase}
tbody tr:last-child td{border-bottom:none}
td.up{color:var(--cost)} td.dn{color:var(--good)} td.best{color:var(--accent); font-weight:600}

ul{margin:0; padding-left:1.1rem; display:flex; flex-direction:column; gap:9px}
li::marker{color:var(--muted)}
.fix{font-size:.95rem}
.fix b{color:var(--ink); font-weight:600}
footer{border-top:1px solid var(--rule); padding-top:22px; font-size:.87rem; color:var(--muted);
  display:flex; flex-direction:column; gap:8px}
code{font-family:var(--mono); font-size:.88em; background:var(--accent-soft); color:var(--ink);
  padding:.08em .34em; border-radius:3px}
.sr-only{position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden;
  clip:rect(0,0,0,0); white-space:nowrap; border:0}
:focus-visible{outline:2px solid var(--accent); outline-offset:2px}
@media(prefers-reduced-motion:reduce){*{animation:none!important; transition:none!important}}
</style>
"""

SWEEP = [
    (1, "0.29", "3.334", "3.397", "best"),
    (2, "0.58", "3.174", "3.476", ""),
    (3, "0.88", "2.976", "3.601", ""),
    (4, "1.17", "2.724", "3.787", ""),
    (6, "1.75", "2.266", "4.017", ""),
    (8, "2.33", "1.803", "4.231", ""),
    (12, "3.50", "1.195", "4.427", ""),
    (16, "4.67", "0.832", "4.525", ""),
    (24, "7.00", "0.483", "4.602", ""),
    (32, "9.33", "0.330", "4.682", ""),
    (48, "14.00", "0.241", "4.788", ""),
    (64, "18.67", "0.207", "4.868", "worst"),
]

rows = "\n".join(
    f'<tr><td>{r}</td><td>{pn}</td><td class="dn">{tr}</td>'
    f'<td class="{"best" if f=="best" else "up"}">{te}</td></tr>'
    for r, pn, tr, te, f in SWEEP
)

BODY = f"""
<div class="wrap">

<header class="stack">
  <p class="eyebrow">Random matrix theory &middot; parameter-efficient fine-tuning</p>
  <h1>Does LoRA rank act like model size?</h1>
  <p class="lede">Classical double descent varies width, depth, or epochs. LoRA rank is the
  obvious fourth axis, and &ldquo;what rank should I use?&rdquo; is a question practitioners
  actually have to answer. I looked for a rank-wise double-descent peak in two settings.
  It is not there &mdash; and in one of them it provably cannot be.</p>
</header>

<div class="verdict">
  <p class="eyebrow">The answer</p>
  <p class="answer">No.</p>
  <p>Rank is not a model-size axis. It behaves as a <strong>spectral regulariser</strong> &mdash;
  formally equivalent to a ridge penalty through a computable dictionary
  <code>&lambda;_eff(r)</code>. The double-descent peak is real, but it lives on the
  <mark>n/d axis, not the rank axis</mark>. Conflating the two is exactly what the
  question invites.</p>
</div>

<section class="stack">
  <div class="threshold"><span>Two settings tested</span></div>
  <div class="cases">
    <div class="case">
      <span class="tag">Case A &middot; exactly solvable</span>
      <h3>Single linear adapter</h3>
      <p>Fit to the global optimum in closed form. The rank-<em>r</em> manifold has
      <code>max DOF = m&middot;d</code>, so interpolation is reachable <em>iff</em>
      <code>n &le; d</code> &mdash; and in exactly that regime the fit is already pinned by the
      design&rsquo;s row space and saturates.</p>
      <p class="out">No interior peak &mdash; provably</p>
    </div>
    <div class="case">
      <span class="tag">Case B &middot; measured</span>
      <h3>GD-trained transformer</h3>
      <p>2-layer causal transformer, LoRA on four matrices, 25% label noise, swept to
      <code>P(r)/N = 18.7</code> with the adapter fully interpolating. Every escape hatch the
      theorem leaves open is satisfied.</p>
      <p class="out">Test loss strictly rising, all 12 steps</p>
    </div>
  </div>
</section>

<section class="stack">
  <div class="threshold"><span>What over-ranking costs</span></div>
  <div class="tiles">
    <div class="tile"><span class="n">r = 1</span><span class="k">optimal rank on a small,
      noisy fine-tuning set</span></div>
    <div class="tile"><span class="n cost">+1.47</span><span class="k">nats/token penalty at
      r = 64 vs r = 1</span></div>
    <div class="tile"><span class="n cost">5.6&times;</span><span class="k">growth in excess
      error over Bayes</span></div>
    <div class="tile"><span class="n">0.21</span><span class="k">training loss at r = 64 &mdash;
      still improving</span></div>
  </div>
  <p>That last tile is the practical trap: across the entire sweep the <em>training</em> loss
  falls monotonically, from 3.33 to 0.21. It never signals the problem. Only held-out loss
  does, and it moves the other way the whole time.</p>
</section>

<section class="stack">
  <div class="threshold"><span>The rank-selection rule</span></div>
  <p>The adapter, whitened by the base model&rsquo;s feature covariance, is a rectangular
  spiked random matrix &mdash; the adapter itself is the spike. The covariance cancels out of
  the noise term entirely, so it enters only through the signal. What survives is a
  Baik&ndash;Ben&nbsp;Arous&ndash;P&eacute;ch&eacute; threshold:</p>
  <div class="math">
r_opt(n) = #{{ k : &theta;_k &gt; &sigma; (m&middot;d)^(1/4) / sqrt(n &minus; d &minus; 1) }}

<span class="cmt">keep exactly the adapter directions that clear the noise bulk</span>
  </div>
  <p>Two consequences worth having: the optimal rank <strong>climbs with data and then
  saturates</strong> at the true rank of the update &mdash; it is not something to scale
  indefinitely; and halving a direction&rsquo;s strength <strong>quadruples</strong> the data
  needed to resolve it, via <code>n_c = &sigma;&sup2;&radic;(md)/&theta;&sup2; + d + 1</code>.</p>
</section>

<section class="stack">
  <figure>
    <img src="{img('real_lora_sweep')}" alt="Train and test cross-entropy versus LoRA rank on a
      small transformer. Training loss falls monotonically past the Bayes error while test loss
      rises monotonically across every rank.">
    <figcaption>Case B. Training loss dives below the Bayes floor near the predicted
      <code>P(r)=N</code> threshold &mdash; so the threshold is real &mdash; but crossing it
      produces monotone degradation, not a peak followed by recovery.</figcaption>
  </figure>
  <div class="tablewrap">
    <table>
      <caption class="sr-only">LoRA rank sweep results</caption>
      <thead><tr><th>rank</th><th>P(r)/N</th><th>train</th><th>test</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
  <p style="font-size:.9rem;color:var(--muted)">Three seeds; base model shared across ranks
  within a seed so differences are attributable to rank alone. Bayes error 3.077.</p>
</section>

<section class="stack">
  <div class="threshold"><span>A mechanism, not a correlation</span></div>
  <figure>
    <img src="{img('optimal_rank_vs_alpha')}" alt="Left: optimal rank falls as the base
      model's feature spectrum decays faster. Right: the detection threshold is a flat line
      while the weakest spike descends onto it.">
    <figcaption>Because the covariance cancels from the noise, the detection threshold is
      <em>exactly flat</em> in the feature decay. The entire effect runs through the signal:
      the weakest spike descends and touches the threshold at
      <code>&alpha;=2</code> (0.485290 vs 0.485897) &mdash; precisely where the predicted
      optimal rank steps down.</figcaption>
  </figure>
  <p>So a faster-decaying base spectrum does not act like a narrower model in any variance
  sense. It compresses weak update directions below a <strong>fixed</strong> threshold. That
  is a sharper claim than the one I started with, and it is testable in both directions:
  holding the whitened spectrum fixed instead, the effective dimension moves 80&times; and the
  risk is <em>identical to six decimals</em>.</p>
</section>

<section class="stack">
  <div class="threshold"><span>Where the peak actually is</span></div>
  <figure>
    <img src="{img('optimal_rank_vs_n')}" alt="Optimal rank versus fine-tuning set size. The
      measured optimum collapses to zero at n equal to d, then recovers and tracks the
      prediction for larger n.">
    <figcaption>Sweeping dataset size at fixed rank, the measured optimum collapses to
      <strong>zero at n = d</strong>: the best adapter is no adapter. That is the classical
      ridgeless catastrophe &mdash; a genuine double-descent peak, on the axis where one
      belongs.</figcaption>
  </figure>
</section>

<section class="stack">
  <div class="threshold"><span>Three errors the tests caught</span></div>
  <p>Every closed form is checked against Monte-Carlo rather than against itself. Three things
  were quietly wrong until it was:</p>
  <ul>
    <li class="fix"><b>The two BBP overlap formulas were swapped.</b> Invisible whenever
      <code>m = d</code>, wrong otherwise. Now pinned by a test that fails on the swap.</li>
    <li class="fix"><b>The noise scale is &sigma;/&radic;(n&minus;d&minus;1), not
      &sigma;/&radic;n.</b> A 2&times; variance error at <code>n = 2d</code>. Fixing it took
      theory-vs-experiment error from ~40% down to 3&ndash;11%.</li>
    <li class="fix"><b>One sweep was measuring nothing.</b> The generator fixed the whitened
      spectrum by construction, making the result independent of the variable being swept &mdash;
      best risk was byte-identical across the range. Rebuilt as a two-directional test, which
      produced the sharper result above.</li>
  </ul>
</section>

<footer>
  <p>Python package with a CLI, closed-form solver sharing two SVDs across a whole rank sweep,
  content-addressed result cache, 82 tests, ruff + mypy clean, CI on 3.10/3.12. Figures use a
  colourblind-safe palette validated for deuteranopia and tritanopia separation.</p>
  <p>Full derivation &mdash; the covariance cancellation, the inverse-Wishart correction, the
  risk decomposition, the no-go theorem and the rank&harr;ridge dictionary &mdash; is in
  <code>docs/theory.md</code>.</p>
</footer>

</div>
"""

OUT.write_text(HEAD + BODY)
print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
