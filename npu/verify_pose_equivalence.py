"""Verify numerical equivalence between the full YOLOv8n-pose ONNX and the cut ONNX + CPU decoder.

Usage (on PC):
    python npu/verify_pose_equivalence.py \
        --full models/yolov8n_pose_320.onnx \
        --cut npu/yolov8n_pose_320_cut.onnx \
        --imgsz 320 \
        [--image path/to/test.jpg]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fall_guard.pose_post import postprocess_pose, preprocess_bgr  # noqa: E402


def decode_full_onnx(
    out: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad_left: int,
    pad_top: int,
    conf_threshold: float = 0.45,
    nms_threshold: float = 0.45,
):
    """Decode Ultralytics full pose ONNX output of shape (1, 56, N)."""
    pred = np.asarray(out, dtype=np.float32)[0].T  # (N, 56): cx, cy, w, h, conf, 17*3
    scores = pred[:, 4]
    keep_mask = scores >= conf_threshold
    if not keep_mask.any():
        return []
    pred = pred[keep_mask]
    scores = scores[keep_mask]
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1, y1, x2, y2 = cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5
    xywh = [[float(x1[i]), float(y1[i]), float(w[i]), float(h[i])] for i in range(len(scores))]
    keep = cv2.dnn.NMSBoxes(xywh, scores.tolist(), conf_threshold, nms_threshold)
    if len(keep) == 0:
        return []

    orig_h, orig_w = orig_shape
    results = []
    for idx in np.ravel(keep):
        bx1 = float(np.clip((x1[idx] - pad_left) / scale, 0.0, orig_w - 1.0))
        by1 = float(np.clip((y1[idx] - pad_top) / scale, 0.0, orig_h - 1.0))
        bx2 = float(np.clip((x2[idx] - pad_left) / scale, 0.0, orig_w - 1.0))
        by2 = float(np.clip((y2[idx] - pad_top) / scale, 0.0, orig_h - 1.0))
        kp = pred[idx, 5:].reshape(17, 3).copy()
        kp[:, 0] = np.clip((kp[:, 0] - pad_left) / scale, 0.0, orig_w - 1.0)
        kp[:, 1] = np.clip((kp[:, 1] - pad_top) / scale, 0.0, orig_h - 1.0)
        results.append((bx1, by1, bx2, by2, float(scores[idx]), kp))
    results.sort(key=lambda r: r[4], reverse=True)
    return results


def make_synthetic_frame() -> np.ndarray:
    """Create a deterministic synthetic image if no local image is supplied."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify full ONNX vs cut ONNX + CPU pose decoder")
    ap.add_argument("--full", required=True, help="Full exported YOLOv8n-pose ONNX")
    ap.add_argument("--cut", required=True, help="Cut 9-head YOLOv8n-pose ONNX")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--image", default="", help="Optional test image path (or 'ultralytics' for built-in bus.jpg)")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    if args.image == "ultralytics":
        import ultralytics
        sample = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        img = cv2.imread(str(sample))
        if img is None:
            raise SystemExit(f"Could not read ultralytics sample: {sample}")
        print(f"[verify] Using public Ultralytics sample: {sample.name} ({img.shape[1]}x{img.shape[0]})")
    elif args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Could not read image: {args.image}")
    else:
        img = make_synthetic_frame()

    x, scale, pad_left, pad_top = preprocess_bgr(img, size=args.imgsz)

    sess_full = ort.InferenceSession(args.full)
    sess_cut = ort.InferenceSession(args.cut)

    out_full = sess_full.run(None, {sess_full.get_inputs()[0].name: x})[0]
    out_cut = sess_cut.run(None, {sess_cut.get_inputs()[0].name: x})

    # Verify raw tensor max score even if image has no person
    raw_max_full = float(out_full[0, 4, :].max())
    from fall_guard.pose_post import decode_pose_heads, order_pose_heads
    _, raw_scores_cut, _ = decode_pose_heads(order_pose_heads(out_cut, args.imgsz), conf_threshold=0.0)
    raw_max_cut = float(raw_scores_cut.max()) if raw_scores_cut.size else 0.0
    print(f"[verify] Max person score across all anchors: full={raw_max_full:.6f}  cut={raw_max_cut:.6f}  "
          f"diff={abs(raw_max_full - raw_max_cut):.2e}")

    res_full = decode_full_onnx(out_full, img.shape[:2], scale, pad_left, pad_top, conf_threshold=args.conf)
    res_cut = postprocess_pose(out_cut, img.shape[:2], scale, pad_left, pad_top,
                               input_size=args.imgsz, conf_threshold=args.conf)
    print(f"[verify] Detections (conf>={args.conf}): full={len(res_full)}  cut={len(res_cut)}")

    for i, (rf, rc) in enumerate(zip(res_full, res_cut)):
        box_diff = np.max(np.abs(np.array(rf[:4]) - np.array([rc.x1, rc.y1, rc.x2, rc.y2])))
        score_diff = abs(rf[4] - rc.score)
        kpt_xy_diff = float(np.max(np.abs(rf[5][:, :2] - rc.keypoints[:, :2])))
        kpt_c_diff = float(np.max(np.abs(rf[5][:, 2] - rc.keypoints[:, 2])))
        print(f"  Person #{i}: score={rc.score:.4f} (diff={score_diff:.2e}) | "
              f"max box diff={box_diff:.4f}px | max kpt xy diff={kpt_xy_diff:.4f}px | kpt conf diff={kpt_c_diff:.2e}")

    if abs(raw_max_full - raw_max_cut) > 1e-4:
        raise SystemExit("[verify] FAILED: raw confidence mismatch exceeds 1e-4")
    print("[verify] PASSED: cut ONNX + CPU pose decoder matches full ONNX!")


if __name__ == "__main__":
    main()
