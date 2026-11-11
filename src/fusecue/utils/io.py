"""Safe, non-destructive file I/O helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


class OutputExistsError(FileExistsError):
    """Raised instead of silently overwriting an existing output."""


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_replace(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)  # atomic on POSIX and Windows (same volume)


def guard_overwrite(path: Path, overwrite: bool) -> None:
    if Path(path).exists() and not overwrite:
        raise OutputExistsError(
            f"{path} already exists. Re-run with --overwrite to replace it."
        )


def write_csv_atomic(df: pd.DataFrame, path: Path, overwrite: bool = False) -> Path:
    path = Path(path)
    guard_overwrite(path, overwrite)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        _atomic_replace(Path(tmp), path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def write_json_atomic(obj: Any, path: Path, overwrite: bool = False) -> Path:
    path = Path(path)
    guard_overwrite(path, overwrite)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=_json_default)
    _atomic_replace(Path(tmp), path)
    return path


def write_text_atomic(text: str, path: Path, overwrite: bool = False) -> Path:
    path = Path(path)
    guard_overwrite(path, overwrite)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    _atomic_replace(Path(tmp), path)
    return path


def save_npz_atomic(path: Path, overwrite: bool = False, **arrays: Any) -> Path:
    """Write a compressed .npz atomically (no half-written files on crash)."""
    path = Path(path)
    guard_overwrite(path, overwrite)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz.tmp")
    os.close(fd)
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        _atomic_replace(Path(tmp), path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def append_jsonl(records: Iterable[dict], path: Path) -> None:
    ensure_dir(Path(path).parent)
    with Path(path).open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, default=_json_default) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def stable_seed(*parts: Any) -> int:
    """Derive a reproducible 32-bit seed from arbitrary identifiers."""
    blob = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "little")


def to_posix_relative(path: Path, root: Path) -> str:
    """Portable (Windows/Linux/WSL) relative path string."""
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Not JSON serialisable: {type(obj)}")
