"""Content-addressed result cache.

Sweeps are deterministic functions of their config, so results are keyed by a
hash of the config dict. Re-running a sweep with one changed parameter reuses
everything else, which keeps the full figure pipeline re-runnable in seconds
instead of minutes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = ["config_hash", "ResultCache"]

DEFAULT_CACHE_DIR = Path("results")


def config_hash(config: dict[str, Any], length: int = 12) -> str:
    """Stable short hash of a JSON-serialisable config."""
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:length]


class ResultCache:
    """Parquet-or-CSV backed cache of sweep dataframes."""

    def __init__(self, root: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.root / f"{key}.csv", self.root / f"{key}.meta.json"

    def get(self, config: dict[str, Any]) -> pd.DataFrame | None:
        """Return the cached frame for ``config``, or ``None`` on a miss."""
        data_path, _ = self._paths(config_hash(config))
        if data_path.exists():
            return pd.read_csv(data_path)
        return None

    def put(self, config: dict[str, Any], df: pd.DataFrame) -> Path:
        """Store ``df`` under ``config`` and return the data path."""
        key = config_hash(config)
        data_path, meta_path = self._paths(key)
        df.to_csv(data_path, index=False)
        meta_path.write_text(json.dumps(config, indent=2, sort_keys=True, default=str))
        return data_path

    def load_or_compute(self, config: dict[str, Any], fn, force: bool = False) -> pd.DataFrame:
        """Return cached results, computing and storing them on a miss."""
        if not force:
            hit = self.get(config)
            if hit is not None:
                return hit
        df = fn()
        self.put(config, df)
        return df
