"""LoRA layer semantics and parameter accounting.

The parameter count ``P(r) = C * r`` is what the interpolation-threshold
prediction ``r_interp = N / C`` is built on, so it is checked directly rather
than assumed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from ldd.nn.lora import (  # noqa: E402
    LoRALinear,
    adapter_cost,
    count_lora_params,
    inject_lora,
)
from ldd.nn.tinylm import (  # noqa: E402
    TinyLMConfig,
    TinyTransformer,
    corrupt_labels,
    make_markov_pair,
)


def _model(**kw):
    return TinyTransformer(TinyLMConfig(vocab_size=16, d_model=32, n_layers=2,
                                        n_heads=2, seq_len=8, **kw))


def test_adapter_is_identity_at_init():
    """B = 0 means rank changes capacity without perturbing base predictions."""
    torch.manual_seed(0)
    x = torch.randint(0, 16, (4, 8))
    model = _model()
    before = model(x)
    inject_lora(model, ("q_proj", "v_proj"), r=8)
    assert torch.allclose(before, model(x), atol=1e-6)


def test_only_adapters_are_trainable():
    model = inject_lora(_model(), ("q_proj", "v_proj"), r=4)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)


def test_param_count_is_linear_in_rank():
    cost = adapter_cost(_model(), ("q_proj", "v_proj"))
    for r in (1, 2, 8, 16):
        assert count_lora_params(inject_lora(_model(), ("q_proj", "v_proj"), r=r)) == cost * r


def test_adapter_cost_is_stable_after_injection():
    """Cost must be computable before and after injection, and agree."""
    targets = ("q_proj", "v_proj")
    plain = _model()
    before = adapter_cost(plain, targets)
    assert adapter_cost(inject_lora(plain, targets, r=4), targets) == before


def test_mlp_targets_cost_more_per_rank():
    """Why the real sweep adapts the MLP: q/v alone cannot reach P(r)=N."""
    qv = adapter_cost(_model(), ("q_proj", "v_proj"))
    full = adapter_cost(_model(), ("q_proj", "v_proj", "fc_in", "fc_out"))
    assert full > qv


def test_delta_w_has_the_requested_rank():
    layer = LoRALinear(torch.nn.Linear(20, 12, bias=False), r=3)
    torch.nn.init.normal_(layer.lora_B)
    assert torch.linalg.matrix_rank(layer.delta_w()).item() == 3


def test_rank_zero_is_a_noop():
    base = torch.nn.Linear(10, 6, bias=False)
    layer = LoRALinear(base, r=0)
    x = torch.randn(5, 10)
    assert torch.allclose(layer(x), base(x))
    assert torch.count_nonzero(layer.delta_w()) == 0


def test_injection_rejects_unmatched_targets():
    with pytest.raises(ValueError, match="no nn.Linear matched"):
        inject_lora(_model(), ("does_not_exist",), r=4)


def test_negative_rank_rejected():
    with pytest.raises(ValueError):
        LoRALinear(torch.nn.Linear(4, 4), r=-1)


def test_adapter_gradients_flow():
    model = inject_lora(_model(), ("q_proj",), r=4)
    x = torch.randint(0, 16, (3, 8))
    model.loss(x[:, :-1], x[:, 1:]).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)
    assert any(torch.count_nonzero(g) > 0 for g in grads)


def test_markov_pair_shift_controls_task_distance():
    a, b_near = make_markov_pair(12, shift=0.0, seed=0)
    _, b_far = make_markov_pair(12, shift=1.0, seed=0)
    assert torch.allclose(a.transition, b_near.transition, atol=1e-6)
    assert not torch.allclose(a.transition, b_far.transition, atol=1e-3)


def test_markov_entropy_is_below_uniform():
    import math
    task, _ = make_markov_pair(16, shift=0.5, concentration=0.4, seed=1)
    assert 0.0 < task.entropy() < math.log(16)


def test_transition_rows_are_normalised():
    a, b = make_markov_pair(10, shift=0.4, seed=2)
    for t in (a.transition, b.transition):
        assert torch.allclose(t.sum(dim=1), torch.ones(10), atol=1e-6)


def test_corrupt_labels_changes_roughly_the_requested_fraction():
    g = torch.Generator().manual_seed(0)
    task, _ = make_markov_pair(32, shift=0.5, seed=0)
    seqs = task.sample(400, 16, g)
    noisy = corrupt_labels(seqs, 0.3, 32, g)
    changed = (noisy[:, 1:] != seqs[:, 1:]).float().mean().item()
    # a corrupted token coincides with the original 1/V of the time
    assert changed == pytest.approx(0.3 * (1 - 1 / 32), abs=0.05)
    assert torch.equal(noisy[:, 0], seqs[:, 0])


def test_corrupt_labels_zero_is_identity():
    g = torch.Generator().manual_seed(0)
    task, _ = make_markov_pair(8, shift=0.5, seed=0)
    seqs = task.sample(10, 6, g)
    assert torch.equal(corrupt_labels(seqs, 0.0, 8, g), seqs)
