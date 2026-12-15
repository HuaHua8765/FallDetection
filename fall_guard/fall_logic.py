"""CPU fall-detection algorithm, 15-second countdown state machine, and cancellation logic.

Matches docs/FALL_ALGORITHM.md:
- Multi-feature fall detection: torso angle + bbox aspect ratio + height compression + vertical drop.
- Dynamic fall path (drop impulse + sustained lying) and optional static lying fallback.
- 15-second COUNTDOWN with two cancellation mechanisms:
    1) Hand raised clearly above shoulder/head held for `hand_raise_hold_sec` (default 1.8s).
    2) Self-recovery to upright standing posture held for `stand_recover_sec` (default 1.5s).
- Occlusion grace during COUNTDOWN so losing keypoints while on the ground never aborts help.
- Post-alert COOLDOWN (`cooldown_sec`) to avoid spamming LINE Messaging API.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable

import numpy as np

from .config import FallDetectionConfig
from .pose_post import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseDetection,
)


class FallState(str, Enum):
    NORMAL = "NORMAL"
    SUSPECTED_FALL = "SUSPECTED_FALL"
    COUNTDOWN = "COUNTDOWN"
    CANCELLED = "CANCELLED"
    ALERT_SENT = "ALERT_SENT"
    COOLDOWN = "COOLDOWN"


@dataclass
class PoseMetrics:
    torso_angle_deg: float | None = None
    aspect_ratio: float = 0.0
    height_ratio: float | None = None
    drop_delta_norm: float = 0.0
    lying: bool = False
    standing_upright: bool = False
    hand_raised: bool = False
    shoulder_center: tuple[float, float] | None = None
    hip_center: tuple[float, float] | None = None

    def to_dict(self) -> dict:
        return {
            "torso_angle_deg": round(self.torso_angle_deg, 1) if self.torso_angle_deg is not None else None,
            "aspect_ratio": round(self.aspect_ratio, 2),
            "height_ratio": round(self.height_ratio, 2) if self.height_ratio is not None else None,
            "drop_delta_norm": round(self.drop_delta_norm, 2),
            "hand_raised": self.hand_raised,
        }


@dataclass
class FallStatus:
    state: FallState
    event_id: int
    trigger_alert: bool = False
    countdown_total_sec: float = 15.0
    countdown_remaining_sec: float = 0.0
    cancel_progress_sec: float = 0.0
    cancel_target_sec: float = 1.8
    cancel_reason: str | None = None
    cooldown_remaining_sec: float = 0.0
    person_detected: bool = False
    target: PoseDetection | None = None
    metrics: PoseMetrics = field(default_factory=PoseMetrics)
    recent_events: list[dict[str, str]] = field(default_factory=list)


def _valid_pt(kpts: np.ndarray, idx: int, thr: float) -> tuple[float, float] | None:
    if kpts[idx, 2] >= thr:
        return (float(kpts[idx, 0]), float(kpts[idx, 1]))
    return None


def _pair_center(kpts: np.ndarray, i1: int, i2: int, thr: float) -> tuple[float, float] | None:
    p1 = _valid_pt(kpts, i1, thr)
    p2 = _valid_pt(kpts, i2, thr)
    if p1 is not None and p2 is not None:
        return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
    return p1 if p1 is not None else p2


def compute_pose_metrics(
    det: PoseDetection,
    cfg: FallDetectionConfig,
    ref_height: float | None = None,
    drop_delta_norm: float = 0.0,
) -> PoseMetrics:
    """Compute geometric fall & hand-raise metrics from a single PoseDetection."""
    kpts = det.keypoints
    thr = cfg.kpt_conf_threshold
    sh = _pair_center(kpts, LEFT_SHOULDER, RIGHT_SHOULDER, thr)
    hip = _pair_center(kpts, LEFT_HIP, RIGHT_HIP, thr)
    nose = _valid_pt(kpts, NOSE, thr)

    w, h = det.width, det.height
    aspect = w / (h + 1e-6)

    torso_angle: float | None = None
    torso_len: float | None = None
    if sh is not None and hip is not None:
        dx = sh[0] - hip[0]
        dy = hip[1] - sh[1]  # positive when shoulders are above hips (image y grows downward)
        torso_len = math.hypot(dx, dy)
        if torso_len > 1e-3:
            cos_theta = max(-1.0, min(1.0, dy / torso_len))
            torso_angle = math.degrees(math.acos(cos_theta))

    effective_ref_h = ref_height
    if effective_ref_h is None and torso_len is not None and torso_len > 1.0:
        effective_ref_h = torso_len * 2.8
    height_ratio = (h / effective_ref_h) if (effective_ref_h and effective_ref_h > 1.0) else None

    # Lying posture: Path A (torso horizontal + wide/low) OR Path B (very wide & compressed)
    lying_a = (
        torso_angle is not None
        and torso_angle >= cfg.fall_angle_deg
        and (
            aspect >= cfg.aspect_ratio_thresh
            or (height_ratio is not None and height_ratio <= cfg.height_ratio_thresh)
        )
    )
    lying_b = (
        aspect >= cfg.static_aspect_ratio_thresh
        and (height_ratio is None or height_ratio <= 0.55)
    )
    lying = bool(lying_a or lying_b)

    standing_upright = bool(
        torso_angle is not None
        and torso_angle <= cfg.stand_angle_deg
        and aspect <= cfg.stand_aspect_ratio
    )

    # Hand-raise detection: either wrist clearly above shoulder (+ above elbow if elbow visible)
    body_scale = max(
        torso_len or 0.0,
        (effective_ref_h * 0.25) if effective_ref_h else 0.0,
        max(w, h) * 0.20,
        20.0,
    )
    margin = cfg.hand_raise_margin * body_scale
    hand_raised = False
    for sh_i, el_i, wr_i in ((LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)):
        wr = _valid_pt(kpts, wr_i, thr)
        if wr is None:
            continue
        ref_sh = _valid_pt(kpts, sh_i, thr) or sh
        if ref_sh is None:
            continue
        above_shoulder = wr[1] < (ref_sh[1] - margin)
        el = _valid_pt(kpts, el_i, thr)
        above_elbow = True if el is None else (wr[1] < el[1])
        near_or_above_nose = True if nose is None else (wr[1] <= nose[1] + 0.15 * body_scale)
        if above_shoulder and above_elbow and near_or_above_nose:
            hand_raised = True
            break

    return PoseMetrics(
        torso_angle_deg=torso_angle,
        aspect_ratio=aspect,
        height_ratio=height_ratio,
        drop_delta_norm=drop_delta_norm,
        lying=lying,
        standing_upright=standing_upright,
        hand_raised=hand_raised,
        shoulder_center=sh,
        hip_center=hip,
    )


class FallDetectorEngine:
    """Stateful fall detection engine with 15s countdown, hand-raise/stand-up cancel, and cooldown."""

    def __init__(
        self,
        cfg: FallDetectionConfig,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = datetime.now,
    ):
        self.cfg = cfg
        self.clock = clock
        self.wall_clock = wall_clock

        self.state = FallState.NORMAL
        self.event_id = 0
        self._last_ts: float | None = None

        self._ref_height: float | None = None
        self._y_history: deque[tuple[float, float]] = deque()
        self._last_drop_ts: float | None = None
        self._last_drop_norm: float = 0.0

        self._suspect_since: float | None = None
        self._missing_since: float | None = None
        self._countdown_start: float | None = None
        self._cancel_banner_until: float | None = None
        self._cancel_reason: str | None = None
        self._cooldown_until: float | None = None

        self._hand_raise_accum: float = 0.0
        self._stand_recover_accum: float = 0.0
        self._target_center: tuple[float, float] | None = None

        self._recent_events: deque[dict[str, str]] = deque(maxlen=12)

    def _log_event(self, kind: str, message: str) -> None:
        self._recent_events.appendleft({
            "time": self.wall_clock().strftime("%H:%M:%S"),
            "type": kind,
            "message": message,
        })

    def reset(self, reason: str = "手動重置狀態") -> None:
        """Reset state machine back to NORMAL (handy between live Demo runs)."""
        self.state = FallState.NORMAL
        self._suspect_since = None
        self._missing_since = None
        self._countdown_start = None
        self._cancel_banner_until = None
        self._cancel_reason = None
        self._cooldown_until = None
        self._hand_raise_accum = 0.0
        self._stand_recover_accum = 0.0
        self._last_drop_ts = None
        self._last_drop_norm = 0.0
        self._y_history.clear()
        self._target_center = None
        self._log_event("RESET", reason)

    def _select_target(self, detections: list[PoseDetection]) -> PoseDetection | None:
        if not detections:
            return None
        if len(detections) == 1:
            return detections[0]

        # When tracking an active fall/countdown, lock onto the nearest detection to prior target center
        if self.state in (FallState.SUSPECTED_FALL, FallState.COUNTDOWN) and self._target_center is not None:
            tx, ty = self._target_center
            best = min(detections, key=lambda d: math.hypot(d.center[0] - tx, d.center[1] - ty))
            dist = math.hypot(best.center[0] - tx, best.center[1] - ty)
            # Only accept if reasonably close to the fallen person; otherwise treat target as occluded
            if dist <= max(220.0, max(best.width, best.height) * 1.8):
                return best
            return None

        # In NORMAL state, prioritize any person already showing lying posture; otherwise largest bbox area
        lying_candidates = [d for d in detections if compute_pose_metrics(d, self.cfg, self._ref_height).lying]
        pool = lying_candidates if lying_candidates else detections
        return max(pool, key=lambda d: d.width * d.height)

    def _update_drop_history(self, now: float, y_val: float) -> float:
        self._y_history.append((now, y_val))
        cutoff = now - self.cfg.drop_window_sec
        while self._y_history and self._y_history[0][0] < cutoff:
            self._y_history.popleft()
        if not self._y_history or not self._ref_height or self._ref_height <= 1.0:
            return 0.0
        min_y = min(v for _, v in self._y_history)
        drop_norm = max(0.0, (y_val - min_y) / self._ref_height)
        if drop_norm >= self.cfg.drop_delta_norm:
            self._last_drop_ts = now
            self._last_drop_norm = drop_norm
        return drop_norm

    def update(self, detections: list[PoseDetection]) -> FallStatus:
        now = self.clock()
        dt = 0.0 if self._last_ts is None else max(0.0, min(0.5, now - self._last_ts))
        self._last_ts = now

        target = self._select_target(detections)
        metrics = PoseMetrics()

        if target is not None:
            self._missing_since = None
            self._target_center = target.center
            prelim = compute_pose_metrics(target, self.cfg, self._ref_height)

            # Update reference standing height EMA only while standing normally
            if prelim.standing_upright and target.height > 20.0:
                if self._ref_height is None:
                    self._ref_height = target.height
                else:
                    self._ref_height = 0.9 * self._ref_height + 0.1 * target.height

            # Track vertical center of hips (or bbox center fallback) for drop detection
            track_y = prelim.hip_center[1] if prelim.hip_center is not None else target.center[1]
            drop_norm = self._update_drop_history(now, track_y)
            metrics = compute_pose_metrics(target, self.cfg, self._ref_height, drop_delta_norm=drop_norm)
        else:
            if self._missing_since is None:
                self._missing_since = now

        trigger_alert = False

        # --- State transitions ---
        if self.state == FallState.COOLDOWN:
            assert self._cooldown_until is not None
            if now >= self._cooldown_until:
                self.state = FallState.NORMAL
                self._cooldown_until = None
                self._suspect_since = None
                self._last_drop_ts = None
                self._y_history.clear()
                self._log_event("COOLDOWN_END", "冷卻結束，恢復監控")

        elif self.state == FallState.CANCELLED:
            assert self._cancel_banner_until is not None
            if now >= self._cancel_banner_until:
                self.state = FallState.NORMAL
                self._cancel_banner_until = None
                self._cancel_reason = None
                self._suspect_since = None
                self._last_drop_ts = None
                self._y_history.clear()

        elif self.state == FallState.NORMAL:
            if target is not None and metrics.lying:
                self.state = FallState.SUSPECTED_FALL
                self._suspect_since = now

        elif self.state == FallState.SUSPECTED_FALL:
            if target is None:
                if self._missing_since is not None and (now - self._missing_since) > 1.0:
                    self.state = FallState.NORMAL
                    self._suspect_since = None
            elif not metrics.lying:
                self.state = FallState.NORMAL
                self._suspect_since = None
            else:
                assert self._suspect_since is not None
                held = now - self._suspect_since
                recent_drop = self._last_drop_ts is not None and (now - self._last_drop_ts) <= 2.5
                dynamic_ok = recent_drop and held >= self.cfg.fall_confirm_sec
                static_ok = (
                    self.cfg.allow_static_fall
                    and held >= self.cfg.static_fall_confirm_sec
                    and (
                        (metrics.torso_angle_deg is not None and metrics.torso_angle_deg >= self.cfg.fall_angle_deg + 5.0)
                        or metrics.aspect_ratio >= self.cfg.static_aspect_ratio_thresh
                    )
                )
                if dynamic_ok or static_ok:
                    self.event_id += 1
                    self.state = FallState.COUNTDOWN
                    self._countdown_start = now
                    self._hand_raise_accum = 0.0
                    self._stand_recover_accum = 0.0
                    self._cancel_reason = None
                    kind = "動態跌倒" if dynamic_ok else "持續倒地"
                    self._log_event("FALL_DETECTED", f"偵測到{kind}，啟動 {self.cfg.countdown_sec:.0f} 秒求救倒數")

        elif self.state == FallState.COUNTDOWN:
            assert self._countdown_start is not None
            # Check cancellation signals (if target visible); if occluded, keep counting down!
            if target is not None:
                if metrics.hand_raised:
                    self._hand_raise_accum += dt
                else:
                    self._hand_raise_accum = max(0.0, self._hand_raise_accum - 0.5 * dt)

                if metrics.standing_upright:
                    self._stand_recover_accum += dt
                else:
                    self._stand_recover_accum = max(0.0, self._stand_recover_accum - 0.5 * dt)

            if self._hand_raise_accum >= self.cfg.hand_raise_hold_sec:
                self.state = FallState.CANCELLED
                self._cancel_reason = "HAND_RAISE"
                self._cancel_banner_until = now + self.cfg.cancel_banner_sec
                self._countdown_start = None
                self._log_event("CANCELLED", "偵測到舉手示意，已取消求救")
            elif self._stand_recover_accum >= self.cfg.stand_recover_sec:
                self.state = FallState.CANCELLED
                self._cancel_reason = "STAND_UP"
                self._cancel_banner_until = now + self.cfg.cancel_banner_sec
                self._countdown_start = None
                self._log_event("CANCELLED", "偵測到自行起身，已取消求救")
            elif (now - self._countdown_start) >= self.cfg.countdown_sec:
                trigger_alert = True
                self._countdown_start = None
                self._cooldown_until = now + self.cfg.cooldown_sec
                self.state = FallState.COOLDOWN
                self._log_event("ALERT_SENT", f"倒數 {self.cfg.countdown_sec:.0f} 秒結束，已發送 LINE 求救通知")

        countdown_rem = 0.0
        if self.state == FallState.COUNTDOWN and self._countdown_start is not None:
            countdown_rem = max(0.0, self.cfg.countdown_sec - (now - self._countdown_start))

        cooldown_rem = 0.0
        if self.state == FallState.COOLDOWN and self._cooldown_until is not None:
            cooldown_rem = max(0.0, self._cooldown_until - now)

        cancel_progress = max(self._hand_raise_accum, self._stand_recover_accum) if self.state == FallState.COUNTDOWN else 0.0
        cancel_target = (
            self.cfg.hand_raise_hold_sec
            if self._hand_raise_accum >= self._stand_recover_accum
            else self.cfg.stand_recover_sec
        )

        # Report ALERT_SENT for this exact tick so downstream UI/logs can observe the transition
        reported_state = FallState.ALERT_SENT if trigger_alert else self.state

        return FallStatus(
            state=reported_state,
            event_id=self.event_id,
            trigger_alert=trigger_alert,
            countdown_total_sec=self.cfg.countdown_sec,
            countdown_remaining_sec=countdown_rem,
            cancel_progress_sec=cancel_progress,
            cancel_target_sec=cancel_target,
            cancel_reason=self._cancel_reason,
            cooldown_remaining_sec=cooldown_rem,
            person_detected=target is not None,
            target=target,
            metrics=metrics,
            recent_events=list(self._recent_events),
        )
