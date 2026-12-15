"""Unit tests for YOLOv8n-pose CPU post-processing (fall_guard/pose_post.py)."""

from __future__ import annotations

import numpy as np
import pytest

from fall_guard.pose_post import (
    NUM_KEYPOINTS,
    REG_MAX,
    decode_pose_heads,
    expected_head_shapes,
    order_pose_heads,
    postprocess_pose,
    preprocess_bgr,
)


def _make_empty_heads(input_size: int = 320):
    heads = []
    for s in (8, 16, 32):
        h = w = input_size // s
        box = np.zeros((4 * REG_MAX, h, w), dtype=np.float32)
        cls = np.full((1, h, w), -10.0, dtype=np.float32)  # sigmoid(-10) ~ 4.5e-5
        kpt = np.zeros((NUM_KEYPOINTS * 3, h, w), dtype=np.float32)
        heads.append((box, cls, kpt))
    return heads


def test_expected_head_shapes_320():
    shapes = expected_head_shapes(320)
    assert shapes == [
        (64, 40, 40), (1, 40, 40), (51, 40, 40),
        (64, 20, 20), (1, 20, 20), (51, 20, 20),
        (64, 10, 10), (1, 10, 10), (51, 10, 10),
    ]
    assert len(set(shapes)) == 9


def test_order_pose_heads_handles_shuffled_npu_outputs():
    heads = _make_empty_heads(320)
    flat = [t[None] for triple in heads for t in triple]  # add batch dim (1, C, H, W)
    shuffled = flat[::-1]
    aligned = order_pose_heads(shuffled, input_size=320)
    assert len(aligned) == 3
    assert aligned[0][0].shape == (64, 40, 40)
    assert aligned[0][1].shape == (1, 40, 40)
    assert aligned[0][2].shape == (51, 40, 40)
    assert aligned[2][2].shape == (51, 10, 10)


def test_decode_single_synthetic_person_and_keypoints():
    heads = _make_empty_heads(320)
    # Place one confident person on stride=16 (20x20 grid) at cell (gx=8, gy=10)
    box, cls, kpt = heads[1]
    gx, gy, stride = 8, 10, 16
    cls[0, gy, gx] = 3.0  # sigmoid(3.0) ~= 0.9526

    # Set DFL logits so bin 2 dominates left/top (dist=2) and bin 3 dominates right/bottom (dist=3)
    box[0 * REG_MAX + 2, gy, gx] = 20.0  # l = 2
    box[1 * REG_MAX + 2, gy, gx] = 20.0  # t = 2
    box[2 * REG_MAX + 3, gy, gx] = 20.0  # r = 3
    box[3 * REG_MAX + 3, gy, gx] = 20.0  # b = 3

    # Set keypoint 0 (nose) to dx=0.5, dy=-0.25, vis_logit=4.0
    kpt[0 * 3 + 0, gy, gx] = 0.5
    kpt[0 * 3 + 1, gy, gx] = -0.25
    kpt[0 * 3 + 2, gy, gx] = 4.0

    boxes, scores, kpts = decode_pose_heads(heads, conf_threshold=0.5)
    assert boxes.shape == (1, 4)
    assert scores.shape == (1,)
    assert kpts.shape == (1, 17, 3)

    # Expected box: cx=8.5, cy=10.5 => x1=(8.5-2)*16=104, y1=(10.5-2)*16=136, x2=(8.5+3)*16=184, y2=(10.5+3)*16=216
    np.testing.assert_allclose(boxes[0], [104.0, 136.0, 184.0, 216.0], atol=1e-2)
    assert scores[0] == pytest.approx(1.0 / (1.0 + np.exp(-3.0)), abs=1e-4)

    # Expected keypoint 0: kx = (0.5*2 + 8)*16 = 144, ky = (-0.25*2 + 10)*16 = 152
    assert kpts[0, 0, 0] == pytest.approx(144.0, abs=1e-2)
    assert kpts[0, 0, 1] == pytest.approx(152.0, abs=1e-2)
    assert kpts[0, 0, 2] == pytest.approx(1.0 / (1.0 + np.exp(-4.0)), abs=1e-4)


def test_postprocess_unletterbox_640x480():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    nchw, scale, pad_left, pad_top = preprocess_bgr(frame, size=320)
    assert nchw.shape == (1, 3, 320, 320)
    assert scale == pytest.approx(0.5)
    assert pad_left == 0
    assert pad_top == 40  # (320 - 240) // 2

    heads = _make_empty_heads(320)
    box, cls, kpt = heads[2]  # stride 32, 10x10
    cls[0, 5, 5] = 4.0
    box[0 * REG_MAX + 1, 5, 5] = 20.0
    box[1 * REG_MAX + 1, 5, 5] = 20.0
    box[2 * REG_MAX + 1, 5, 5] = 20.0
    box[3 * REG_MAX + 1, 5, 5] = 20.0
    kpt[9 * 3 + 0, 5, 5] = 0.0   # left wrist at gx=5 -> model x = 160 -> orig x = 320
    kpt[9 * 3 + 1, 5, 5] = 0.0   # gy=5 -> model y = 160 -> (160 - 40)/0.5 = 240
    kpt[9 * 3 + 2, 5, 5] = 5.0

    raw = [t[None] for triple in heads for t in triple]
    dets = postprocess_pose(raw, (480, 640), scale, pad_left, pad_top, input_size=320, conf_threshold=0.5)
    assert len(dets) == 1
    assert dets[0].keypoints[9, 0] == pytest.approx(320.0, abs=1.0)
    assert dets[0].keypoints[9, 1] == pytest.approx(240.0, abs=1.0)
