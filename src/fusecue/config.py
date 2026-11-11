"""Configuration loading: defaults + dataset config + CLI overrides.

Settings live in YAML (``configs/``) so that behaviour changes never require
editing source code. Relative paths are resolved against the repository root.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"
DATASET_CONFIG_DIR = CONFIG_DIR / "datasets"

ENV_OVERRIDES = {
    "FUSECUE_DATA_ROOT": ("paths", "data_root"),
    "FUSECUE_FACE_LANDMARKER_MODEL": ("paths", "model_path"),
}


class ConfigError(ValueError):
    """Raised for missing or invalid configuration."""


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    return data


def parse_overrides(pairs: Iterable[str] | None) -> dict:
    """Turn ``["a.b=1", "c=[1,2]"]`` into a nested dict (values parsed as YAML)."""
    result: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ConfigError(f"Override must look like key.path=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        node = result
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return result


def resolve_path(value: str | os.PathLike | None, root: Path = PROJECT_ROOT) -> Path | None:
    if value in (None, ""):
        return None
    p = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return p if p.is_absolute() else (root / p)


def dataset_config_path(dataset: str) -> Path:
    path = DATASET_CONFIG_DIR / f"{dataset}.yaml"
    if not path.is_file():
        known = sorted(p.stem for p in DATASET_CONFIG_DIR.glob("*.yaml"))
        raise ConfigError(f"Unknown dataset {dataset!r}. Known: {known}")
    return path


def load_config(
    config_path: str | Path | None = None,
    dataset: str | None = None,
    overrides: Iterable[str] | None = None,
    project_root: Path | None = None,
) -> dict:
    """Load the merged configuration.

    Order (later wins): default.yaml -> --config file -> dataset yaml ->
    environment variables -> ``--set`` overrides.
    """
    root = Path(project_root) if project_root else PROJECT_ROOT
    cfg = load_yaml(DEFAULT_CONFIG)
    if config_path:
        cfg = deep_merge(cfg, load_yaml(Path(config_path)))
    if dataset:
        cfg = deep_merge(cfg, load_yaml(dataset_config_path(dataset)))
    for env, (section, key) in ENV_OVERRIDES.items():
        if os.environ.get(env):
            cfg.setdefault(section, {})[key] = os.environ[env]
    cfg = deep_merge(cfg, parse_overrides(overrides))
    cfg["_project_root"] = str(root)
    return cfg


def get_path(cfg: dict, key: str) -> Path:
    """Resolve ``cfg['paths'][key]`` against the project root."""
    root = Path(cfg.get("_project_root", PROJECT_ROOT))
    try:
        value = cfg["paths"][key]
    except KeyError as exc:
        raise ConfigError(f"paths.{key} missing from config") from exc
    path = resolve_path(value, root)
    assert path is not None
    return path


def dataset_root(cfg: dict) -> Path:
    ds = cfg.get("dataset") or {}
    if "root" not in ds:
        raise ConfigError("No dataset selected (use --dataset).")
    root = Path(ds["root"])
    return root if root.is_absolute() else get_path(cfg, "data_root") / root


def config_hash(section: Any) -> str:
    """Stable short hash of a config section (used to detect stale outputs)."""
    blob = json.dumps(section, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]
