"""CPU post-processing for a YOLOv8-pose ONNX/NEF cut before DFL/Sigmoid/kpt-decode.

For each stride s in (8, 16, 32) on an input of size S x S (H = W = S // s),
the NPU outputs 3 raw convolution tensors (9 tensors total):
    box_s : (64, H, W)  -> 4 box sides x 16 DFL bins (raw logits)
    cls_s : (1,  H, W)  -> person class raw logit (before sigmoid)
    kpt_s : (51, H, W)  -> 17 COCO keypoints x 3 (dx, dy, vis_logit)

Because every (C, H, W) shape among the 9 heads is unique for any square input
divisible by 32 (e.g. 320, 416, 480, 640), outputs from Kneron NEF or OpenCV DNN
can be aligned reliably by shape alone regardless of node ordering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

REG_MAX = 16
NUM_KEYPOINTS = 17
STRIDES = (8, 16, 32)

# Standard COCO-17 keypoint indices
NOSE = 0
LEFT_EYE, RIGHT_EYE = 1, 2
LEFT_EAR, RIGHT_EAR = 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (NOSE, LEFT_EYE), (NOSE, RIGHT_EYE),
    (LEFT_EYE, LEFT_EAR), (RIGHT_EYE, RIGHT_EAR),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE), (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE), (RIGHT_KNEE, RIGHT_ANKLE),
)


@dataclass
class PoseDetection:
    """Single detected person in original image pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    keypoints: np.ndarray  # shape (17, 3): [x, y, conf]

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


def expected_head_shapes(input_size: int = 320, strides: Sequence[int] = STRIDES) -> list[tuple[int, int, int]]:
    """Return the 9 expected (C, H, W) head shapes in (box, cls, kpt) order per stride."""
    if input_size % 32 != 0:
        raise ValueError(f"input_size must be divisible by 32, got {input_size}")
    shapes: list[tuple[int, int, int]] = []
    for s in strides:
        h = w = input_size // s
        shapes.extend([
            (4 * REG_MAX, h, w),          # 64: DFL box logits
            (1, h, w),                    # 1:  person class logit
            (NUM_KEYPOINTS * 3, h, w),    # 51: 17 keypoints x (dx, dy, vis_logit)
        ])
    return shapes


def order_pose_heads(outputs: Sequence[np.ndarray], input_size: int = 320,
                     strides: Sequence[int] = STRIDES) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Align raw NPU/ONNX outputs into [(box, cls, kpt), ...] per stride using unique (C, H, W) shapes."""
    order = expected_head_shapes(input_size, strides)
    by_shape: dict[tuple[int, int, int], np.ndarray] = {}
    for o in outputs:
        arr = np.asarray(o)
        if arr.ndim < 3:
            raise RuntimeError(f"Expected >=3D tensor output, got shape {arr.shape}")
        chw = tuple(int(d) for d in arr.shape[-3:])
        by_shape[chw] = arr.reshape(chw)
    missing = [s for s in order if s not in by_shape]
    if missing:
        raise RuntimeError(
            f"Unexpected YOLOv8-pose outputs {sorted(by_shape)}; missing expected shapes {missing}"
        )
    ordered = [by_shape[s] for s in order]
    return [(ordered[3 * i], ordered[3 * i + 1], ordered[3 * i + 2]) for i in range(len(strides))]


def letterbox(frame_bgr: np.ndarray, size: int = 320,
              pad_value: int = 114) -> tuple[np.ndarray, float, int, int]:
    """Resize BGR image preserving aspect ratio into a square (size x size) canvas.

    Returns (canvas_bgr, scale_ratio, pad_left, pad_top).
    MUST match the preprocessing in npu/compile_pose_nef.py.
    """
    import cv2

    h, w = frame_bgr.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, left, top


def preprocess_bgr(frame_bgr: np.ndarray, size: int = 320) -> tuple[np.ndarray, float, int, int]:
    """BGR image -> NCHW float32 RGB / 255.0 tensor (1, 3, size, size) + letterbox metadata."""
    import cv2

    canvas, r, left, top = letterbox(frame_bgr, size=size)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    return nchw, r, left, top


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def decode_pose_heads(
    heads: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    strides: Sequence[int] = STRIDES,
    conf_threshold: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw YOLOv8-pose heads into model-input coordinates (before NMS).

    Args:
        heads: [(box (64,H,W), cls (1,H,W), kpt (51,H,W)) per stride]
        strides: feature map strides, default (8, 16, 32)
        conf_threshold: minimum person confidence after sigmoid

    Returns:
        boxes: (N, 4) float32 xyxy in model input pixels
        scores: (N,) float32 person confidence
        keypoints: (N, 17, 3) float32 [x, y, conf] in model input pixels
    """
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_kpts: list[np.ndarray] = []
    bins = np.arange(REG_MAX, dtype=np.float32)

    for (box, cls, kpt), stride in zip(heads, strides):
        cls_arr = np.asarray(cls, dtype=np.float32)
        h, w = cls_arr.shape[-2:]
        person_scores = _sigmoid(cls_arr.reshape(-1))
        keep = np.nonzero(person_scores >= conf_threshold)[0]
        if keep.size == 0:
            continue

        # 1) Decode DFL bounding boxes: (64, H*W) -> (4, 16, K)
        box_flat = np.asarray(box, dtype=np.float32).reshape(4 * REG_MAX, -1)[:, keep]
        dfl = _softmax(box_flat.reshape(4, REG_MAX, -1), axis=1)
        dist = (dfl * bins[None, :, None]).sum(axis=1)  # (4, K): l, t, r, b

        ys, xs = np.divmod(keep, w)
        xs_f = xs.astype(np.float32)
        ys_f = ys.astype(np.float32)
        cx, cy = xs_f + 0.5, ys_f + 0.5
        x1 = (cx - dist[0]) * stride
        y1 = (cy - dist[1]) * stride
        x2 = (cx + dist[2]) * stride
        y2 = (cy + dist[3]) * stride
        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
        all_scores.append(person_scores[keep])

        # 2) Decode 17 keypoints: (51, H*W) -> (K, 17, 3)
        # Matches Ultralytics Pose.kpts_decode:
        #   kx = (dx * 2.0 + (cx - 0.5)) * stride = (dx * 2.0 + xs) * stride
        #   ky = (dy * 2.0 + (cy - 0.5)) * stride = (dy * 2.0 + ys) * stride
        #   kv = sigmoid(vis_logit)
        kpt_flat = np.asarray(kpt, dtype=np.float32).reshape(NUM_KEYPOINTS, 3, -1)[:, :, keep]
        kpt_k = np.transpose(kpt_flat, (2, 0, 1))  # (K, 17, 3)
        kx = (kpt_k[:, :, 0] * 2.0 + xs_f[:, None]) * stride
        ky = (kpt_k[:, :, 1] * 2.0 + ys_f[:, None]) * stride
        kv = _sigmoid(kpt_k[:, :, 2])
        all_kpts.append(np.stack([kx, ky, kv], axis=2))

    if not all_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, NUM_KEYPOINTS, 3), dtype=np.float32),
        )
    return (
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_kpts, axis=0),
    )


def postprocess_pose(
    raw_outputs: Sequence[np.ndarray],
    orig_shape: tuple[int, int],
    scale: float,
    pad_left: int,
    pad_top: int,
    input_size: int = 320,
    conf_threshold: float = 0.45,
    nms_threshold: float = 0.45,
) -> list[PoseDetection]:
    """Full CPU post-processing: shape alignment -> decode -> NMS -> un-letterbox."""
    import cv2

    heads = order_pose_heads(raw_outputs, input_size=input_size)
    boxes, scores, kpts = decode_pose_heads(heads, conf_threshold=conf_threshold)
    if len(boxes) == 0:
        return []

    xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    keep = cv2.dnn.NMSBoxes(xywh, scores.tolist(), conf_threshold, nms_threshold)
    if len(keep) == 0:
        return []

    orig_h, orig_w = orig_shape
    detections: list[PoseDetection] = []
    for idx in np.ravel(keep):
        bx1, by1, bx2, by2 = boxes[idx]
        x1 = float(np.clip((bx1 - pad_left) / scale, 0.0, orig_w - 1.0))
        y1 = float(np.clip((by1 - pad_top) / scale, 0.0, orig_h - 1.0))
        x2 = float(np.clip((bx2 - pad_left) / scale, 0.0, orig_w - 1.0))
        y2 = float(np.clip((by2 - pad_top) / scale, 0.0, orig_h - 1.0))

        kp = kpts[idx].copy()
        kp[:, 0] = np.clip((kp[:, 0] - pad_left) / scale, 0.0, orig_w - 1.0)
        kp[:, 1] = np.clip((kp[:, 1] - pad_top) / scale, 0.0, orig_h - 1.0)
        detections.append(PoseDetection(x1=x1, y1=y1, x2=x2, y2=y2, score=float(scores[idx]), keypoints=kp))

    detections.sort(key=lambda d: d.score, reverse=True)
    return detections
