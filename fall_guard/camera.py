"""Camera opening utilities (USB webcam auto-detection on KNEO Pi, video files, RTSP).

Adapted from example/kneo-line-bidirectional/kneo_alert/camera.py so USB webcams
automatically skip KNEO Pi's built-in `vpl_voc` video output nodes.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import cv2

from .config import CameraConfig

log = logging.getLogger(__name__)

SYS_V4L = Path("/sys/class/video4linux")
SKIP_NAMES = ("vpl_voc",)


def find_webcam_index(sys_dir: Path = SYS_V4L) -> int | None:
    """Return the first USB capture /dev/videoN index (metadata nodes & vpl_voc skipped)."""
    if not sys_dir.is_dir():
        return 0
    candidates: list[tuple[int, str]] = []
    for d in sys_dir.glob("video*"):
        m = re.fullmatch(r"video(\d+)", d.name)
        if not m:
            continue
        name = (d / "name").read_text(errors="replace").strip() if (d / "name").exists() else ""
        index = (d / "index").read_text().strip() if (d / "index").exists() else "0"
        if index != "0" or name.startswith(SKIP_NAMES):
            continue
        candidates.append((int(m.group(1)), name))
    if not candidates:
        return None
    num, name = min(candidates)
    log.info("camera.source auto -> /dev/video%d (%s)", num, name)
    return num


def resolve_source(source: Any) -> Any:
    if isinstance(source, str):
        if source.lower() == "auto":
            idx = find_webcam_index()
            if idx is None:
                raise RuntimeError("camera.source: auto found no USB camera in /sys/class/video4linux")
            return idx
        if source.isdigit():
            return int(source)
        if source.startswith("/dev/"):
            real = os.path.realpath(source)
            m = re.fullmatch(r"/dev/video(\d+)", real)
            if not m:
                raise RuntimeError(f"camera.source {source!r} -> {real!r} is not a /dev/videoN device")
            return int(m.group(1))
    return source


def open_camera(cfg: CameraConfig) -> cv2.VideoCapture:
    source = resolve_source(cfg.source)
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2) if hasattr(cv2, "CAP_V4L2") else None
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    if cfg.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    if cfg.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    return cap
