"""Comprehensive unit tests for FallDetectorEngine (fall_guard/fall_logic.py)."""

from __future__ import annotations

import numpy as np

from fall_guard.config import FallDetectionConfig
from fall_guard.fall_logic import FallDetectorEngine, FallState
from fall_guard.pose_post import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseDetection,
)


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _make_standing(cx: float = 320.0, top_y: float = 100.0, height: float = 280.0) -> PoseDetection:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[NOSE] = [cx, top_y + 20, 0.95]
    kpts[LEFT_SHOULDER] = [cx - 25, top_y + 60, 0.95]
    kpts[RIGHT_SHOULDER] = [cx + 25, top_y + 60, 0.95]
    kpts[LEFT_ELBOW] = [cx - 32, top_y + 110, 0.9]
    kpts[RIGHT_ELBOW] = [cx + 32, top_y + 110, 0.9]
    kpts[LEFT_WRIST] = [cx - 35, top_y + 150, 0.9]
    kpts[RIGHT_WRIST] = [cx + 35, top_y + 150, 0.9]
    kpts[LEFT_HIP] = [cx - 20, top_y + 155, 0.95]
    kpts[RIGHT_HIP] = [cx + 20, top_y + 155, 0.95]
    kpts[LEFT_KNEE] = [cx - 20, top_y + 220, 0.9]
    kpts[RIGHT_KNEE] = [cx + 20, top_y + 220, 0.9]
    kpts[LEFT_ANKLE] = [cx - 20, top_y + height - 5, 0.9]
    kpts[RIGHT_ANKLE] = [cx + 20, top_y + height - 5, 0.9]
    return PoseDetection(cx - 50, top_y, cx + 50, top_y + height, 0.92, kpts)


def _make_lying(cx: float = 320.0, ground_y: float = 390.0, hand_raised: bool = False) -> PoseDetection:
    """Horizontal fallen posture near bottom of frame."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[NOSE] = [cx - 95, ground_y - 10, 0.9]
    kpts[LEFT_SHOULDER] = [cx - 65, ground_y - 12, 0.95]
    kpts[RIGHT_SHOULDER] = [cx - 60, ground_y + 8, 0.95]
    kpts[LEFT_HIP] = [cx + 25, ground_y - 5, 0.95]
    kpts[RIGHT_HIP] = [cx + 25, ground_y + 10, 0.95]
    kpts[LEFT_KNEE] = [cx + 80, ground_y, 0.85]
    kpts[RIGHT_KNEE] = [cx + 80, ground_y + 12, 0.85]
    kpts[LEFT_ANKLE] = [cx + 125, ground_y + 2, 0.85]
    kpts[RIGHT_ANKLE] = [cx + 125, ground_y + 14, 0.85]

    if hand_raised:
        # Left arm clearly raised upward above shoulder & nose
        kpts[LEFT_ELBOW] = [cx - 65, ground_y - 55, 0.9]
        kpts[LEFT_WRIST] = [cx - 65, ground_y - 105, 0.92]
        top_y = ground_y - 110
    else:
        kpts[LEFT_ELBOW] = [cx - 45, ground_y + 12, 0.85]
        kpts[LEFT_WRIST] = [cx - 25, ground_y + 18, 0.85]
        top_y = ground_y - 30
    kpts[RIGHT_ELBOW] = [cx - 40, ground_y + 20, 0.85]
    kpts[RIGHT_WRIST] = [cx - 20, ground_y + 22, 0.85]

    return PoseDetection(cx - 120, top_y, cx + 130, ground_y + 30, 0.88, kpts)


def _step(engine: FallDetectorEngine, clock: FakeClock, dets: list[PoseDetection], duration: float, dt: float = 0.1):
    steps = max(1, int(round(duration / dt)))
    last = None
    alerts = 0
    for _ in range(steps):
        clock.advance(dt)
        last = engine.update(dets)
        if last.trigger_alert:
            alerts += 1
    return last, alerts


def test_normal_standing_never_triggers():
    clock = FakeClock()
    engine = FallDetectorEngine(FallDetectionConfig(), clock=clock)
    st, alerts = _step(engine, clock, [_make_standing()], duration=5.0)
    assert st.state == FallState.NORMAL
    assert alerts == 0


def test_brief_bend_recovers_without_countdown():
    clock = FakeClock()
    engine = FallDetectorEngine(FallDetectionConfig(), clock=clock)
    _step(engine, clock, [_make_standing()], duration=1.5)
    # Lie/bend briefly for 0.6s (< fall_confirm_sec 1.2s), then stand up
    st, _ = _step(engine, clock, [_make_lying()], duration=0.6)
    assert st.state == FallState.SUSPECTED_FALL
    st, alerts = _step(engine, clock, [_make_standing()], duration=1.0)
    assert st.state == FallState.NORMAL
    assert alerts == 0


def test_dynamic_fall_15s_timeout_sends_alert_and_enters_cooldown():
    cfg = FallDetectionConfig(countdown_sec=15.0, cooldown_sec=60.0)
    clock = FakeClock()
    engine = FallDetectorEngine(cfg, clock=clock)

    # 1) Stand normally to establish reference standing height
    _step(engine, clock, [_make_standing()], duration=2.0)

    # 2) Sudden fall to floor and hold > fall_confirm_sec (1.2s)
    st, alerts = _step(engine, clock, [_make_lying()], duration=1.4)
    assert st.state == FallState.COUNTDOWN
    assert alerts == 0
    assert 14.0 <= st.countdown_remaining_sec <= 15.0

    # 3) Stay fallen for 14 seconds -> still counting down, no alert yet
    st, alerts = _step(engine, clock, [_make_lying()], duration=14.0)
    assert st.state == FallState.COUNTDOWN
    assert alerts == 0

    # 4) Cross the 15s mark -> triggers exactly ONE alert and enters COOLDOWN
    st, alerts = _step(engine, clock, [_make_lying()], duration=1.5)
    assert alerts == 1
    assert st.state == FallState.COOLDOWN
    assert st.cooldown_remaining_sec > 50.0

    # 5) Remain on floor during cooldown -> ZERO extra alerts
    st, extra_alerts = _step(engine, clock, [_make_lying()], duration=30.0)
    assert extra_alerts == 0
    assert st.state == FallState.COOLDOWN


def test_fall_cancelled_by_hand_raise_with_flicker_tolerance():
    cfg = FallDetectionConfig(countdown_sec=15.0, hand_raise_hold_sec=1.8)
    clock = FakeClock()
    engine = FallDetectorEngine(cfg, clock=clock)

    _step(engine, clock, [_make_standing()], duration=1.5)
    st, _ = _step(engine, clock, [_make_lying()], duration=1.4)
    assert st.state == FallState.COUNTDOWN

    # Raise hand for 1.0s, flicker down for 0.2s, then raise again for 1.0s -> should cancel!
    _step(engine, clock, [_make_lying(hand_raised=True)], duration=1.0)
    _step(engine, clock, [_make_lying(hand_raised=False)], duration=0.2)
    st, alerts = _step(engine, clock, [_make_lying(hand_raised=True)], duration=1.1)

    assert alerts == 0
    assert st.state == FallState.CANCELLED
    assert st.cancel_reason == "HAND_RAISE"

    # After cancel banner expires -> returns to NORMAL
    st, _ = _step(engine, clock, [_make_standing()], duration=3.5)
    assert st.state == FallState.NORMAL


def test_fall_cancelled_by_standing_up():
    cfg = FallDetectionConfig(countdown_sec=15.0, stand_recover_sec=1.5)
    clock = FakeClock()
    engine = FallDetectorEngine(cfg, clock=clock)

    _step(engine, clock, [_make_standing()], duration=1.5)
    st, _ = _step(engine, clock, [_make_lying()], duration=1.4)
    assert st.state == FallState.COUNTDOWN

    st, alerts = _step(engine, clock, [_make_standing()], duration=1.7)
    assert alerts == 0
    assert st.state == FallState.CANCELLED
    assert st.cancel_reason == "STAND_UP"


def test_occlusion_during_countdown_still_sends_sos():
    cfg = FallDetectionConfig(countdown_sec=5.0, cooldown_sec=30.0)
    clock = FakeClock()
    engine = FallDetectorEngine(cfg, clock=clock)

    _step(engine, clock, [_make_standing()], duration=1.5)
    st, _ = _step(engine, clock, [_make_lying()], duration=1.4)
    assert st.state == FallState.COUNTDOWN

    # Person disappears from view after falling -> must NOT abort countdown!
    st, alerts = _step(engine, clock, [], duration=5.5)
    assert alerts == 1
    assert st.state == FallState.COOLDOWN


def test_background_standing_passerby_does_not_cancel_fallen_target():
    cfg = FallDetectionConfig(countdown_sec=5.0, stand_recover_sec=1.5)
    clock = FakeClock()
    engine = FallDetectorEngine(cfg, clock=clock)

    # Person A stands on left (x=150) and falls there
    _step(engine, clock, [_make_standing(cx=150.0)], duration=1.5)
    st, _ = _step(engine, clock, [_make_lying(cx=150.0)], duration=1.4)
    assert st.state == FallState.COUNTDOWN

    # Person B stands on the right (x=540) while Person A stays fallen on the left
    st, alerts = _step(engine, clock, [_make_lying(cx=150.0), _make_standing(cx=540.0)], duration=5.5)
    assert alerts == 1
    assert st.state == FallState.COOLDOWN


def test_static_lying_fallback_and_manual_reset():
    cfg = FallDetectionConfig(allow_static_fall=True, static_fall_confirm_sec=3.0, countdown_sec=5.0)
    clock = FakeClock()
    engine = FallDetectorEngine(cfg, clock=clock)

    # Person already lying on floor from frame 1 (no prior standing drop)
    st, _ = _step(engine, clock, [_make_lying()], duration=3.3)
    assert st.state == FallState.COUNTDOWN

    st, alerts = _step(engine, clock, [_make_lying()], duration=5.5)
    assert alerts == 1
    assert st.state == FallState.COOLDOWN

    engine.reset()
    assert engine.state == FallState.NORMAL
