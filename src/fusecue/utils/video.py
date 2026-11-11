"""Video probing and writing with OpenCV."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2


@dataclass
class VideoProbe:
    readable: bool
    frame_rate: float | None = None
    frame_count: int | None = None        # container-reported; may be approximate
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def probe_video(path: Path) -> VideoProbe:
    """Read container metadata and decode the first frame to confirm readability.

    ``frame_count`` comes from ``CAP_PROP_FRAME_COUNT`` and can be inaccurate
    for some containers (e.g. variable-frame-rate phone .mov files). The
    landmark extractor records the true number of decoded frames.
    """
    path = Path(path)
    if not path.is_file():
        return VideoProbe(readable=False, error="file_not_found")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return VideoProbe(readable=False, error="open_failed")
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
        ok, frame = cap.read()
        if not ok or frame is None:
            return VideoProbe(False, fps, count, width, height, None, "first_frame_decode_failed")
        if fps and fps > 0 and count:
            duration = count / fps
        else:
            duration = None
        return VideoProbe(True, float(fps) if fps else None, count, width, height, duration)
    finally:
        cap.release()


def open_writer(path: Path, fps: float, size_wh: tuple[int, int], fourcc: str = "mp4v") -> cv2.VideoWriter:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), size_wh)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path} (fourcc={fourcc}).")
    return writer
