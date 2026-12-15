"""Export Ultralytics YOLOv8n-pose (.pt) to static-shape ONNX for KL730 cutting/compilation.

Usage (on PC):
    python npu/export_pose_onnx.py --imgsz 320 --opset 11
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export YOLOv8n-pose to static ONNX")
    ap.add_argument("--weights", default="yolov8n-pose.pt", help="Ultralytics weights name or local .pt path")
    ap.add_argument("--imgsz", type=int, default=320, help="Square input size divisible by 32 (e.g. 320 or 416)")
    ap.add_argument("--opset", type=int, default=11, help="ONNX opset version (11 recommended for Kneron KL730)")
    ap.add_argument("--out", default="", help="Destination .onnx path (default: models/yolov8n_pose_<imgsz>.onnx)")
    args = ap.parse_args()

    if args.imgsz % 32 != 0:
        raise SystemExit(f"--imgsz must be divisible by 32, got {args.imgsz}")

    from ultralytics import YOLO  # lazy import so --help works without ultralytics

    root = Path(__file__).resolve().parent.parent
    dst = Path(args.out) if args.out else root / "models" / f"yolov8n_pose_{args.imgsz}.onnx"
    dst.parent.mkdir(parents=True, exist_ok=True)

    weights_arg = args.weights
    if weights_arg == "yolov8n-pose.pt":
        weights_arg = str(root / "models" / "yolov8n-pose.pt")

    print(f"[export] Loading {weights_arg} ...")
    model = YOLO(weights_arg)
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=False,
        simplify=False,  # Keep raw /model.22/cv2|cv3|cv4 node names intact for cutting
    )
    exported_path = Path(str(exported)).resolve()
    if exported_path != dst.resolve():
        shutil.copy2(exported_path, dst)
    print(f"[export] Saved ONNX: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
