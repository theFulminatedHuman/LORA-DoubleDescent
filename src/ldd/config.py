"""YAML experiment configs with validation.

Keeps published results reproducible: a run is fully described by a file that
can be committed next to the figure it produced, rather than by a shell command
that scrolls out of history. CLI flags override file values, so a config is a
set of defaults rather than a straitjacket.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml

__all__ = ["load_config", "apply_config", "ConfigError"]

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised when a config file does not match the target dataclass."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config into a plain dict."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def apply_config(dc: T, data: dict[str, Any]) -> T:
    """Return a copy of dataclass ``dc`` with ``data`` applied on top.

    Unknown keys are rejected rather than silently ignored -- a typo in a config
    file should fail loudly instead of quietly running the wrong experiment.
    """
    if not dataclasses.is_dataclass(dc):
        raise ConfigError("target must be a dataclass instance")
    valid = {f.name for f in dataclasses.fields(dc)}
    unknown = set(data) - valid
    if unknown:
        raise ConfigError(
            f"unknown config keys: {sorted(unknown)}; valid keys are {sorted(valid)}"
        )
    coerced: dict[str, Any] = {}
    by_name = {f.name: f for f in dataclasses.fields(dc)}
    for key, value in data.items():
        field = by_name[key]
        # Tuple-typed fields (e.g. ranks, targets) arrive from YAML as lists.
        if isinstance(value, list) and "tuple" in str(field.type).lower():
            value = tuple(value)
        coerced[key] = value
    return cast(T, dataclasses.replace(cast(Any, dc), **coerced))
