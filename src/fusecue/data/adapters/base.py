"""Config-driven base adapter.

Each dataset YAML provides a ``path_pattern`` regex with named groups. The
regex runs on the video path relative to the dataset root (POSIX separators).
Named groups become fields; ``subject_id_template`` and ``video_id_template``
build identifiers from them. Dataset-specific subclasses override small hooks
only where the layout really differs, so most fixes happen in YAML.

Adapters are read-only: they never move, rename or modify dataset files.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..schema import Issue

RESERVED_FIELDS = {"subject_id", "original_label", "camera_position", "fold_id"}


class _FormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "na"


@dataclass
class DiscoveryResult:
    records: list[dict] = field(default_factory=list)
    unmatched_videos: list[str] = field(default_factory=list)   # supported ext, regex did not match
    unsupported_files: list[str] = field(default_factory=list)  # files with other extensions
    issues: list[Issue] = field(default_factory=list)


class DatasetAdapter:
    """Generic regex/template adapter (also the base class for dataset adapters)."""

    def __init__(self, ds_cfg: dict, root: Path, supported_extensions: list[str]):
        self.cfg = ds_cfg
        self.root = Path(root)
        self.name: str = ds_cfg["name"]
        self.supported = {e.lower() for e in supported_extensions}
        pattern = ds_cfg.get("path_pattern")
        if not pattern:
            raise ValueError(f"Dataset {self.name}: 'path_pattern' must be configured.")
        self.regex = re.compile(pattern)
        self.label_map: dict[str, Any] = {str(k).lower(): v for k, v in (ds_cfg.get("label_map") or {}).items()}

    # -- discovery ---------------------------------------------------------
    def iter_files(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        files = [p for p in self.root.rglob("*") if p.is_file() and not any(
            part.startswith(".") for part in p.relative_to(self.root).parts)]
        return sorted(files, key=lambda p: p.relative_to(self.root).as_posix())

    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult()
        if not self.root.is_dir():
            result.issues.append(Issue("error", "dataset_root_missing", f"Dataset root not found: {self.root}"))
            return result
        for path in self.iter_files():
            rel = path.relative_to(self.root).as_posix()
            if path.suffix.lower() not in self.supported:
                if path.suffix.lower() not in {".txt", ".md", ".csv", ".json", ".xml", ".gitkeep", ""}:
                    result.unsupported_files.append(rel)
                continue
            match = self.regex.search(rel)
            if not match:
                result.unmatched_videos.append(rel)
                continue
            groups = {k: v for k, v in match.groupdict().items()}
            result.records.append(self.build_record(groups, rel, path))
        return result

    # -- hooks ---------------------------------------------------------------
    def normalise_label(self, raw: str | None) -> str:
        if raw in (None, ""):
            return str(self.cfg.get("missing_label_value", "unlabeled"))
        return str(raw)

    def map_label(self, original: str) -> Any:
        return self.label_map.get(str(original).lower())

    def find_annotations(self, groups: dict, video_path: Path) -> list[str]:
        out: list[str] = []
        for pattern in self.cfg.get("annotation_globs") or []:
            glob = pattern.format_map(_FormatDict(groups))
            for candidate in sorted(video_path.parent.glob(glob)) + sorted(video_path.parent.parent.glob(glob)):
                rel = candidate.relative_to(self.root).as_posix()
                if rel not in out:
                    out.append(rel)
        return out

    def build_record(self, groups: dict, rel: str, path: Path) -> dict:
        groups = dict(groups)
        groups["original_label"] = self.normalise_label(groups.get("original_label"))
        if groups.get("camera_position"):
            groups["camera_position"] = str(groups["camera_position"]).lower()
        fmt = _FormatDict({k: ("" if v is None else v) for k, v in groups.items()})
        subject_tpl = self.cfg.get("subject_id_template", "{subject_id}")
        video_tpl = self.cfg.get("video_id_template", "{subject_id}_{original_label}")
        subject_id = subject_tpl.format_map(fmt) if groups.get("subject_id") or "{subject_id" not in subject_tpl else None
        video_id = video_tpl.format_map(fmt)
        annotations = self.find_annotations(fmt, path)
        extras = {k: v for k, v in groups.items() if k not in RESERVED_FIELDS and v is not None}
        fold = groups.get("fold_id")
        return {
            "dataset_name": self.name,
            "video_id": video_id,
            "subject_id": subject_id or None,
            "video_path": rel,
            "original_label": groups["original_label"],
            "mapped_label": self.map_label(groups["original_label"]),
            "camera_position": groups.get("camera_position") or self.cfg.get("default_camera_position"),
            "fold_id": int(fold) if fold not in (None, "") else None,
            "fold_source": "official" if fold not in (None, "") else "none",
            "annotation_source": self.cfg.get("annotation_source"),
            "annotation_paths": ";".join(annotations) if annotations else None,
            "file_size_bytes": path.stat().st_size,
            "is_synthetic": bool(self.cfg.get("is_synthetic", False)),
            "metadata_json": json.dumps(extras, sort_keys=True) if extras else None,
        }
