"""Capture local calibration frames for KL730 INT8 quantization.

Privacy notice:
    Only capture frames of consenting participants (e.g., yourself).
    The output folder `calib/` is listed in `.gitignore` and must NEVER be committed to Git.

Usage:
    python npu/capture_calib.py --source 0 --count 100 --interval 0.8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture calibration images for KL730 quantization")
    ap.add_argument("--source", default="0", help="Camera index (e.g. 0) or video path")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--interval", type=float, default=0.8, help="Seconds between saved frames")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "calib"))
    ap.add_argument("--show", action="store_true", help="Show preview window while capturing")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera/video source: {args.source}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    saved, last = 0, 0.0
    print(f"[calib] Capturing {args.count} frames into {out}/ every {args.interval}s.")
    print("[calib] Include standing, sitting, bending, lying down, hand-raising, and empty background.")
    try:
        while saved < args.count:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            now = time.monotonic()
            if now - last >= args.interval:
                cv2.imwrite(str(out / f"calib_{saved:03d}.jpg"), frame)
                saved += 1
                last = now
                print(f"\r[calib] Saved {saved}/{args.count}", end="", flush=True)
            if args.show:
                vis = frame.copy()
                cv2.putText(vis, f"Calib: {saved}/{args.count}", (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow("capture_calib (q to quit)", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
    print(f"\n[calib] Done: {saved} images saved to {out}/ (git-ignored).")


if __name__ == "__main__":
    main()
