"""OpenCV overlay drawing for 17 COCO keypoints, skeleton, fall state banner, and countdown."""

from __future__ import annotations

import cv2
import numpy as np

from .fall_logic import FallState, FallStatus
from .pose_post import LEFT_WRIST, RIGHT_WRIST, SKELETON_EDGES, PoseDetection

STATE_COLORS_BGR: dict[FallState, tuple[int, int, int]] = {
    FallState.NORMAL: (60, 180, 75),          # green
    FallState.SUSPECTED_FALL: (0, 185, 255),  # amber
    FallState.COUNTDOWN: (45, 45, 235),       # red
    FallState.CANCELLED: (180, 210, 60),      # teal/green
    FallState.ALERT_SENT: (30, 30, 220),      # deep red
    FallState.COOLDOWN: (220, 140, 40),       # blue-orange
}


def draw_skeleton(
    frame: np.ndarray,
    det: PoseDetection,
    box_color: tuple[int, int, int],
    kpt_conf: float = 0.35,
    highlight_wrists: bool = False,
) -> None:
    cv2.rectangle(frame, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), box_color, 2)
    cv2.putText(
        frame,
        f"person {det.score:.2f}",
        (int(det.x1), max(18, int(det.y1) - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        box_color,
        2,
        cv2.LINE_AA,
    )

    kpts = det.keypoints
    for i, j in SKELETON_EDGES:
        if kpts[i, 2] >= kpt_conf and kpts[j, 2] >= kpt_conf:
            p1 = (int(kpts[i, 0]), int(kpts[i, 1]))
            p2 = (int(kpts[j, 0]), int(kpts[j, 1]))
            cv2.line(frame, p1, p2, (255, 220, 90), 2, cv2.LINE_AA)

    for idx in range(len(kpts)):
        if kpts[idx, 2] < kpt_conf:
            continue
        pt = (int(kpts[idx, 0]), int(kpts[idx, 1]))
        is_wrist = idx in (LEFT_WRIST, RIGHT_WRIST)
        color = (0, 255, 255) if (highlight_wrists and is_wrist) else (0, 255, 128)
        radius = 6 if (highlight_wrists and is_wrist) else 4
        cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)


def annotate_frame(
    frame: np.ndarray,
    detections: list[PoseDetection],
    status: FallStatus,
    fps: float = 0.0,
    infer_ms: float = 0.0,
    kpt_conf: float = 0.35,
) -> np.ndarray:
    """Draw detections, torso line, status banner, and countdown overlay in-place and return frame."""
    h, w = frame.shape[:2]
    state_color = STATE_COLORS_BGR.get(status.state, (200, 200, 200))

    for det in detections:
        is_target = status.target is not None and det is status.target
        color = state_color if is_target else (140, 140, 140)
        draw_skeleton(
            frame,
            det,
            box_color=color,
            kpt_conf=kpt_conf,
            highlight_wrists=(is_target and status.metrics.hand_raised),
        )

    # Draw torso angle line for the tracked target
    if status.metrics.shoulder_center and status.metrics.hip_center:
        sh = (int(status.metrics.shoulder_center[0]), int(status.metrics.shoulder_center[1]))
        hip = (int(status.metrics.hip_center[0]), int(status.metrics.hip_center[1]))
        cv2.line(frame, sh, hip, (0, 100, 255), 3, cv2.LINE_AA)

    # Top status bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (20, 20, 25), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (0, 0), (8, 40), state_color, -1)

    angle_txt = f"{status.metrics.torso_angle_deg:.0f}deg" if status.metrics.torso_angle_deg is not None else "--"
    banner = f"{status.state.value} | angle:{angle_txt} wh:{status.metrics.aspect_ratio:.2f}"
    if status.state == FallState.COUNTDOWN:
        banner = f"FALL DETECTED! SOS in {status.countdown_remaining_sec:4.1f}s (Raise Hand to Cancel)"
    elif status.state == FallState.COOLDOWN:
        banner = f"COOLDOWN ({status.cooldown_remaining_sec:4.0f}s) | LINE Alert Sent"
    elif status.state == FallState.CANCELLED:
        banner = f"SOS CANCELLED ({status.cancel_reason or 'OK'})"

    cv2.putText(frame, banner, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
    perf_txt = f"{fps:.1f} fps | {infer_ms:.0f} ms"
    (tw, _), _ = cv2.getTextSize(perf_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(frame, perf_txt, (max(10, w - tw - 12), 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 1, cv2.LINE_AA)

    # Bottom countdown + cancel progress bar during COUNTDOWN
    if status.state == FallState.COUNTDOWN:
        bar_h = 26
        y0 = h - bar_h - 10
        cv2.rectangle(frame, (12, y0), (w - 12, y0 + bar_h), (30, 30, 40), -1)
        frac = min(1.0, max(0.0, status.countdown_remaining_sec / max(0.1, status.countdown_total_sec)))
        fill_w = int((w - 24) * frac)
        cv2.rectangle(frame, (12, y0), (12 + fill_w, y0 + bar_h), (45, 45, 235), -1)
        cv2.putText(
            frame,
            f"SOS COUNTDOWN: {status.countdown_remaining_sec:.1f}s",
            (20, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if status.cancel_progress_sec > 0.05:
            c_frac = min(1.0, status.cancel_progress_sec / max(0.1, status.cancel_target_sec))
            cy0 = y0 - 24
            cv2.rectangle(frame, (12, cy0), (w - 12, cy0 + 18), (30, 30, 40), -1)
            cv2.rectangle(frame, (12, cy0), (12 + int((w - 24) * c_frac), cy0 + 18), (60, 210, 90), -1)
            cv2.putText(
                frame,
                f"CANCEL HOLD: {int(c_frac * 100)}%",
                (20, cy0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return frame
