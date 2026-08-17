"""Minimal, dependency-free LoRA implementation with injection into any module.

Deliberately mirrors the reference formulation so that parameter counts line up
with what practitioners actually train:

    h = W_0 x + (alpha / r) * B (A x),     A ~ N(0, 1/r),  B = 0 at init.

``B = 0`` means the adapter starts as an exact no-op, so rank changes the
*capacity* of the fine-tune without perturbing the base model's initial
predictions -- essential when the whole experiment is a rank sweep.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["LoRALinear", "inject_lora", "lora_parameters", "count_lora_params", "adapter_cost"]


class LoRALinear(nn.Module):
    """Wraps a frozen ``nn.Linear`` with a trainable rank-``r`` update."""

    def __init__(self, base: nn.Linear, r: int, alpha: float | None = None) -> None:
        super().__init__()
        if r < 0:
            raise ValueError("rank must be non-negative")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha if alpha is not None else r)
        self.scaling = (self.alpha / r) if r > 0 else 0.0

        if r > 0:
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
            nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(r))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.r > 0:
            out = out + self.scaling * ((x @ self.lora_A.T) @ self.lora_B.T)
        return out

    def delta_w(self) -> torch.Tensor:
        """The effective update ``scaling * B @ A`` as a dense matrix."""
        if self.r == 0:
            return torch.zeros_like(self.base.weight)
        return self.scaling * (self.lora_B @ self.lora_A)

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha}"


def inject_lora(
    model: nn.Module,
    target_suffixes: tuple[str, ...],
    r: int,
    alpha: float | None = None,
) -> nn.Module:
    """Replace every ``nn.Linear`` whose qualified name ends in a target suffix.

    Freezes all base parameters first, so the only trainable tensors afterwards
    are the adapters. Mutates and returns ``model``.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    targets = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name.endswith(target_suffixes)
    ]
    if not targets:
        raise ValueError(f"no nn.Linear matched suffixes {target_suffixes}")

    for name in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        base = getattr(parent, attr)
        setattr(parent, attr, LoRALinear(base, r=r, alpha=alpha))
    return model


def lora_parameters(model: nn.Module):
    """Iterator over trainable adapter parameters."""
    return (p for p in model.parameters() if p.requires_grad)


def count_lora_params(model: nn.Module) -> int:
    """Total number of trainable adapter parameters ``P(r)``."""
    return sum(p.numel() for p in lora_parameters(model))


def adapter_cost(model: nn.Module, target_suffixes: tuple[str, ...]) -> int:
    """Per-unit-rank parameter cost ``C``, so that ``P(r) = C * r``.

    Reported separately because the predicted interpolation threshold is
    ``r_interp = N_tokens / C``; having ``C`` explicit makes that prediction
    checkable without re-instantiating the model at every rank.
    """
    total = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.endswith(target_suffixes):
            total += mod.in_features + mod.out_features
        elif isinstance(mod, LoRALinear):
            total += mod.base.in_features + mod.base.out_features
    return total
