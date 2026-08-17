"""A small causal transformer and a controllable synthetic pretrain/finetune task.

The task is a pair of random Markov chains. The base model is pretrained on
chain ``A``; fine-tuning moves it to chain ``B``, which is a controlled
perturbation of ``A``. This gives three properties the real experiment needs:

* the required update is genuinely low-rank-ish and its size is a knob
  (``shift`` interpolates between "no change" and "unrelated task");
* the Bayes error is known exactly (the entropy of the true chain), so we can
  tell overfitting apart from irreducible loss;
* label noise is injected explicitly, which is the ingredient classical double
  descent needs in order to show a peak at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TinyLMConfig", "TinyTransformer", "MarkovTask", "make_markov_pair"]


@dataclass
class TinyLMConfig:
    vocab_size: int = 32
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 2
    seq_len: int = 24
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyLMConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class Block(nn.Module):
    def __init__(self, cfg: TinyLMConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc_in = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc_out = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        return x + self.fc_out(F.gelu(self.fc_in(h)))


class TinyTransformer(nn.Module):
    """Decoder-only transformer sized to run a full rank sweep on a laptop CPU."""

    def __init__(self, cfg: TinyLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(mod: nn.Module) -> None:
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))

    def loss(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self(idx)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


@dataclass
class MarkovTask:
    """A first-order Markov chain over ``vocab_size`` states."""

    transition: torch.Tensor          # (V, V) row-stochastic

    def sample(self, n: int, seq_len: int, generator: torch.Generator) -> torch.Tensor:
        V = self.transition.shape[0]
        out = torch.empty(n, seq_len + 1, dtype=torch.long)
        out[:, 0] = torch.randint(0, V, (n,), generator=generator)
        for t in range(seq_len):
            probs = self.transition[out[:, t]]
            out[:, t + 1] = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        return out

    def entropy(self) -> float:
        """Bayes-optimal next-token cross-entropy under the stationary distribution."""
        T = self.transition
        evals, evecs = torch.linalg.eig(T.T.double())
        idx = int(torch.argmin(torch.abs(evals - 1.0)))
        pi = torch.abs(evecs[:, idx].real)
        pi = pi / pi.sum()
        h = -(T.double() * torch.log(T.double().clamp_min(1e-12))).sum(dim=1)
        return float((pi * h).sum())


def make_markov_pair(
    vocab_size: int, shift: float, concentration: float = 0.5, seed: int = 0
) -> tuple[MarkovTask, MarkovTask]:
    """Pretraining chain ``A`` and fine-tuning chain ``B = (1 - shift) A + shift A'``.

    ``shift`` controls how much of the fine-tuning task is genuinely new, i.e. how
    large the required adapter update is.
    """
    g = torch.Generator().manual_seed(seed)
    alpha = torch.full((vocab_size,), float(concentration))
    A = torch._standard_gamma(alpha.expand(vocab_size, -1), generator=g)
    A = A / A.sum(dim=1, keepdim=True)
    Ap = torch._standard_gamma(alpha.expand(vocab_size, -1), generator=g)
    Ap = Ap / Ap.sum(dim=1, keepdim=True)
    B = (1.0 - shift) * A + shift * Ap
    B = B / B.sum(dim=1, keepdim=True)
    return MarkovTask(A), MarkovTask(B)


def corrupt_labels(seqs: torch.Tensor, p: float, vocab_size: int, generator: torch.Generator):
    """Replace a fraction ``p`` of target tokens with uniform noise.

    Label noise is what creates a genuine interpolation peak: without it the
    training set is realisable and there is nothing costly to memorise.
    """
    if p <= 0:
        return seqs
    out = seqs.clone()
    tgt = out[:, 1:]
    mask = torch.rand(tgt.shape, generator=generator) < p
    rand = torch.randint(0, vocab_size, tgt.shape, generator=generator)
    tgt[mask] = rand[mask]
    out[:, 1:] = tgt
    return out


def bits_per_token(loss: float) -> float:
    return loss / math.log(2.0)
