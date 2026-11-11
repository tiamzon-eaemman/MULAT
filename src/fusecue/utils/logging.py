"""Logging and optional progress-bar helpers."""

from __future__ import annotations

import logging
from typing import Iterable, Iterator, TypeVar

T = TypeVar("T")


def get_logger(name: str = "fusecue") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers and not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def progress(items: Iterable[T], desc: str = "", total: int | None = None, enabled: bool = True) -> Iterator[T]:
    """Wrap with tqdm when installed; plain iteration otherwise."""
    if enabled:
        try:
            from tqdm import tqdm  # type: ignore

            yield from tqdm(items, desc=desc, total=total)
            return
        except ImportError:
            pass
    yield from items
