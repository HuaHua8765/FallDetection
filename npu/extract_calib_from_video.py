"""Extract evenly spaced calibration JPG frames from a local video file.

Usage:
    python npu/extract_calib_from_video.py calib/test.mp4 --out calib --count 80
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract evenly spaced calibration frames from a video")
    ap.add_argument("video", help="Input video path (e.g. calib/test.mp4)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "calib"))
    ap.add_argument("--count", type=int, default=80, help="Target number of calibration frames")
    args = ap.parse_args()

    src = Path(args.video)
    if not src.is_file():
        raise SystemExit(f"Video not found: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {src}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[calib] Video: {src.name} | {w}x{h} | {fps:.1f} fps | ~{total} frames ({total / max(fps, 1.0):.1f}s)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Remove previous calib_*.jpg so count stays clean
    for old in out.glob("calib_*.jpg"):
        old.unlink()

    step = max(1, total // max(1, args.count)) if total > 0 else 5
    idx = 0
    saved = 0
    try:
        while saved < args.count:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                cv2.imwrite(str(out / f"calib_{saved:03d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved += 1
            idx += 1
    finally:
        cap.release()
    print(f"[calib] Extracted {saved} frames (step={step}) into {out}/")


if __name__ == "__main__":
    main()
