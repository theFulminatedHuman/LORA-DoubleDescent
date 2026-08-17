"""Rank sweep for real, gradient-trained LoRA on a small transformer.

This is the experiment the linear theory cannot settle. Section 4 of
``docs/theory.md`` proves that a *single* linear adapter can never place the
interpolation threshold in the interior of a rank sweep. A deep model with
adapters on several layers is not subject to that obstruction: the composed
update is no longer a rank-``r`` linear map, so the trainable degrees of freedom
``P(r) = C * r`` can cross the token count ``N`` while the model is still
genuinely underdetermined -- the configuration in which classical double descent
appears.

The sweep therefore reports ``P(r) / N`` alongside test loss, so the peak (if
any) can be located relative to the predicted threshold ``r_interp = N / C``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from ..nn.lora import adapter_cost, count_lora_params, inject_lora, lora_parameters
from ..nn.tinylm import (
    TinyLMConfig,
    TinyTransformer,
    corrupt_labels,
    make_markov_pair,
)

__all__ = ["RealLoRAConfig", "pretrain_base", "finetune_at_rank", "real_rank_sweep"]


@dataclass
class RealLoRAConfig:
    """Configuration for the gradient-trained LoRA rank sweep."""

    vocab_size: int = 32
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 2
    seq_len: int = 24
    # task
    shift: float = 0.6
    label_noise: float = 0.25
    n_finetune: int = 256
    n_test: int = 2048
    n_pretrain: int = 8192
    # optimisation
    pretrain_steps: int = 1500
    finetune_steps: int = 1200
    batch_size: int = 64
    lr_pretrain: float = 3e-3
    lr_finetune: float = 5e-3
    weight_decay: float = 0.0
    # sweep
    ranks: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    targets: tuple[str, ...] = ("q_proj", "v_proj")
    seeds: int = 3
    seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)

    def lm_config(self) -> TinyLMConfig:
        return TinyLMConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            seq_len=self.seq_len,
        )


def _batches(data: torch.Tensor, batch_size: int, steps: int, generator: torch.Generator):
    n = data.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=generator)
        chunk = data[idx]
        yield chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def _eval_loss(model: TinyTransformer, data: torch.Tensor, batch_size: int = 256) -> float:
    model.eval()
    total, count = 0.0, 0
    for i in range(0, data.shape[0], batch_size):
        chunk = data[i : i + batch_size]
        loss = model.loss(chunk[:, :-1], chunk[:, 1:])
        total += float(loss) * chunk.shape[0]
        count += chunk.shape[0]
    model.train()
    return total / max(count, 1)


def pretrain_base(cfg: RealLoRAConfig, seed: int = 0) -> tuple[TinyTransformer, dict]:
    """Pretrain the frozen base model on chain ``A``."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    task_a, _ = make_markov_pair(cfg.vocab_size, cfg.shift, seed=seed)
    data = task_a.sample(cfg.n_pretrain, cfg.seq_len, g)

    model = TinyTransformer(cfg.lm_config())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr_pretrain, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.pretrain_steps)
    for xb, yb in _batches(data, cfg.batch_size, cfg.pretrain_steps, g):
        loss = model.loss(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model, {"pretrain_loss": _eval_loss(model, data), "bayes_a": task_a.entropy()}


def finetune_at_rank(
    base_state: dict,
    cfg: RealLoRAConfig,
    rank: int,
    train_data: torch.Tensor,
    test_data: torch.Tensor,
    seed: int,
) -> dict:
    """Fine-tune a freshly injected rank-``r`` adapter and report train/test loss."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 9973)

    model = TinyTransformer(cfg.lm_config())
    model.load_state_dict(base_state)
    inject_lora(model, cfg.targets, r=rank, alpha=float(max(rank, 1)))
    params = list(lora_parameters(model))
    n_params = count_lora_params(model)

    opt = torch.optim.AdamW(params, lr=cfg.lr_finetune, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.finetune_steps)
    for xb, yb in _batches(train_data, cfg.batch_size, cfg.finetune_steps, g):
        loss = model.loss(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    return {
        "rank": rank,
        "n_params": n_params,
        "train_loss": _eval_loss(model, train_data),
        "test_loss": _eval_loss(model, test_data),
        "seed": seed,
    }


def real_rank_sweep(cfg: RealLoRAConfig, progress: bool = True) -> pd.DataFrame:
    """Full rank sweep, averaged over seeds, with the predicted threshold attached.

    The base model is pretrained **once per seed** and shared across ranks, so
    that differences along the sweep are attributable to adapter rank alone.
    """
    rows: list[dict] = []
    probe = TinyTransformer(cfg.lm_config())
    cost_per_rank = adapter_cost(probe, cfg.targets)
    n_tokens = cfg.n_finetune * cfg.seq_len
    r_interp = n_tokens / cost_per_rank

    for si in range(cfg.seeds):
        seed = cfg.seed + si
        base, base_info = pretrain_base(cfg, seed=seed)
        base_state = {k: v.clone() for k, v in base.state_dict().items()}

        g = torch.Generator().manual_seed(seed + 555)
        _, task_b = make_markov_pair(cfg.vocab_size, cfg.shift, seed=seed)
        train_data = task_b.sample(cfg.n_finetune, cfg.seq_len, g)
        train_data = corrupt_labels(train_data, cfg.label_noise, cfg.vocab_size, g)
        test_data = task_b.sample(cfg.n_test, cfg.seq_len, g)
        bayes_b = task_b.entropy()

        for rank in cfg.ranks:
            res = finetune_at_rank(base_state, cfg, rank, train_data, test_data, seed)
            res.update(
                {
                    "params_over_tokens": res["n_params"] / n_tokens,
                    "cost_per_rank": cost_per_rank,
                    "n_tokens": n_tokens,
                    "r_interp_pred": r_interp,
                    "bayes_b": bayes_b,
                    "base_loss": base_info["pretrain_loss"],
                    "excess_test_loss": res["test_loss"] - bayes_b,
                }
            )
            rows.append(res)
            if progress:
                print(
                    f"  seed {seed} r={rank:3d}  P={res['n_params']:6d} "
                    f"P/N={res['params_over_tokens']:.2f}  "
                    f"train={res['train_loss']:.4f}  test={res['test_loss']:.4f}",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    agg = (
        df.groupby("rank")
        .agg(
            test_loss=("test_loss", "mean"),
            test_loss_sem=("test_loss", lambda s: s.std(ddof=1) / np.sqrt(max(len(s), 1))),
            train_loss=("train_loss", "mean"),
            excess_test_loss=("excess_test_loss", "mean"),
            n_params=("n_params", "first"),
            params_over_tokens=("params_over_tokens", "first"),
            r_interp_pred=("r_interp_pred", "first"),
            n_tokens=("n_tokens", "first"),
            bayes_b=("bayes_b", "mean"),
        )
        .reset_index()
    )
    return agg
