"""Dataset adapters translate a dataset's own folder layout into manifest rows."""

from __future__ import annotations

from pathlib import Path

from .base import DatasetAdapter, DiscoveryResult
from .datasets import NTHUDDDAdapter, UTARLDDAdapter, YawDDAdapter

ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "generic": DatasetAdapter,
    "uta_rldd": UTARLDDAdapter,
    "yawdd": YawDDAdapter,
    "nthu_ddd": NTHUDDDAdapter,
}


def get_adapter(ds_cfg: dict, root: Path, supported_extensions: list[str]) -> DatasetAdapter:
    name = ds_cfg.get("adapter", "generic")
    if name not in ADAPTERS:
        raise ValueError(f"Unknown adapter {name!r}; available: {sorted(ADAPTERS)}")
    return ADAPTERS[name](ds_cfg, root, supported_extensions)


__all__ = ["ADAPTERS", "DatasetAdapter", "DiscoveryResult", "get_adapter"]
