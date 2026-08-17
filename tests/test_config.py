"""Config loading, validation, and CLI precedence."""

from __future__ import annotations

import pytest

from ldd.config import ConfigError, apply_config, load_config
from ldd.experiments.sweeps import SweepConfig


def _write(tmp_path, text: str):
    p = tmp_path / "cfg.yaml"
    p.write_text(text)
    return p


def test_load_and_apply(tmp_path):
    path = _write(tmp_path, "n: 1234\nd: 77\nalpha: 1.5\n")
    cfg = apply_config(SweepConfig(), load_config(path))
    assert (cfg.n, cfg.d, cfg.alpha) == (1234, 77, 1.5)
    assert cfg.m == SweepConfig().m          # untouched fields keep defaults


def test_unknown_key_is_rejected(tmp_path):
    """A typo must fail loudly rather than silently run the wrong experiment."""
    path = _write(tmp_path, "n: 100\nnn: 200\n")
    with pytest.raises(ConfigError, match="unknown config keys"):
        apply_config(SweepConfig(), load_config(path))


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_non_mapping_raises(tmp_path):
    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(_write(tmp_path, "- 1\n- 2\n"))


def test_empty_file_is_empty_dict(tmp_path):
    assert load_config(_write(tmp_path, "")) == {}


def test_apply_config_requires_dataclass():
    with pytest.raises(ConfigError, match="dataclass"):
        apply_config(object(), {"a": 1})


def test_shipped_configs_are_valid():
    """Every config committed to configs/ must load against its dataclass."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    paths = sorted((root / "configs").glob("*.yaml"))
    assert paths, "no configs found"
    for path in paths:
        data = load_config(path)
        if "n_finetune" in data:
            pytest.importorskip("torch")
            from ldd.experiments.real_lora import RealLoRAConfig
            apply_config(RealLoRAConfig(), data)
        else:
            apply_config(SweepConfig(), data)


def test_cli_flag_overrides_config_file(tmp_path):
    from ldd.cli import _sweep_config, build_parser

    path = _write(tmp_path, "n: 111\nd: 222\n")
    args = build_parser().parse_args(["sweep", "--config", str(path), "--n", "999"])
    cfg = _sweep_config(args)
    assert cfg.n == 999          # explicit flag wins
    assert cfg.d == 222          # file value survives where no flag was given


def test_list_fields_coerce_to_tuple(tmp_path):
    pytest.importorskip("torch")
    from ldd.experiments.real_lora import RealLoRAConfig
    path = _write(tmp_path, "targets: [q_proj, v_proj]\nranks: [1, 2, 4]\n")
    cfg = apply_config(RealLoRAConfig(), load_config(path))
    assert cfg.targets == ("q_proj", "v_proj")
    assert cfg.ranks == (1, 2, 4)
