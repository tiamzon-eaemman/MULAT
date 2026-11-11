"""Standard manifest schema shared by every dataset.

One row = one source video. Paths are stored RELATIVE to the dataset root
with POSIX separators so manifests are portable across Windows, Linux and WSL.
Optional fields may be empty; they are never filled with invented values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "dataset_name",
    "video_id",
    "subject_id",
    "video_path",        # relative to the dataset root, POSIX style
    "original_label",
    "mapped_label",
]

OPTIONAL_COLUMNS: list[str] = [
    "camera_position",
    "frame_rate",
    "frame_count",       # container-reported (may be approximate)
    "duration_seconds",
    "width",
    "height",
    "fold_id",
    "fold_source",       # official | provisional | none
    "split",             # filled only in per-round split manifests
    "annotation_source",
    "annotation_paths",  # ';'-separated relative paths of sidecar annotation files
    "file_size_bytes",
    "readable",
    "probe_error",
    "is_synthetic",
    "metadata_json",     # extra regex fields (e.g. scenario, gender) as JSON
]

ALL_COLUMNS: list[str] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

NUMERIC_COLUMNS = ["frame_rate", "frame_count", "duration_seconds", "width", "height", "file_size_bytes"]

SPLIT_VALUES = {"train", "val", "test"}


@dataclass
class Issue:
    severity: str          # "error" | "warning"
    code: str
    message: str
    video_id: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def empty_manifest() -> pd.DataFrame:
    return pd.DataFrame(columns=ALL_COLUMNS)


def normalise_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing optional columns, order columns, sort rows deterministically."""
    out = df.copy()
    for col in ALL_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    extra = [c for c in out.columns if c not in ALL_COLUMNS]
    out = out[ALL_COLUMNS + extra]
    if len(out):
        out = out.sort_values(["dataset_name", "subject_id", "video_id"], kind="stable").reset_index(drop=True)
    return out


def check_schema(df: pd.DataFrame) -> list[Issue]:
    issues: list[Issue] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    for col in missing:
        issues.append(Issue("error", "missing_column", f"Required column '{col}' is missing."))
    if missing:
        return issues
    for col in ("dataset_name", "video_id", "video_path"):
        blank = df[col].isna() | (df[col].astype(str).str.strip() == "")
        for idx in df.index[blank]:
            issues.append(Issue("error", f"missing_{col}", f"Row {idx} has an empty {col}.",
                                str(df.at[idx, "video_id"]) if col != "video_id" else None))
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad = df[col].notna() & coerced.isna()
            for idx in df.index[bad]:
                issues.append(Issue("error", "non_numeric", f"{col}={df.at[idx, col]!r} is not numeric.",
                                    str(df.at[idx, "video_id"])))
    if "split" in df.columns:
        bad = df["split"].notna() & ~df["split"].isin(SPLIT_VALUES)
        for idx in df.index[bad]:
            issues.append(Issue("error", "invalid_split", f"split={df.at[idx, 'split']!r}", str(df.at[idx, "video_id"])))
    return issues
