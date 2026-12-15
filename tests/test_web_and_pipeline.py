"""Integration tests for DemoWebServer, config loading, and end-to-end cut_onnx pose pipeline."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import cv2
import pytest

from fall_guard.config import DetectorConfig, FallDetectionConfig, load_config
from fall_guard.detector import PoseDetector
from fall_guard.fall_logic import FallDetectorEngine, FallState
from fall_guard.visualizer import annotate_frame
from fall_guard.web_server import DemoWebServer

ROOT = Path(__file__).resolve().parent.parent


def test_load_config_from_example_and_env(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LINE_CHANNEL_ACCESS_TOKEN=tok_demo\nLINE_TO=U0001,U0002\nIMGBB_API_KEY=img_demo\n",
        encoding="utf-8",
    )
    cfg = load_config(ROOT / "config.example.yaml", env_file)
    assert cfg.detector.input_size == 320
    assert cfg.fall_detection.countdown_sec == 15.0
    assert cfg.line.channel_access_token == "tok_demo"
    assert cfg.line.to == ["U0001", "U0002"]
    assert cfg.imgbb_api_key == "img_demo"


def test_demo_web_server_endpoints():
    reset_called = {"n": 0}
    audio_path = ROOT / "assets" / "Alarm10.wav"
    server = DemoWebServer(
        port=0,  # OS assigns an ephemeral free port
        host="127.0.0.1",
        alarm_audio_path=audio_path,
        get_status=lambda: {"state": "COUNTDOWN", "countdown_remaining_sec": 12.3, "event_id": 1},
        on_reset=lambda: reset_called.__setitem__("n", reset_called["n"] + 1),
    ).start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert r.status == 200
            assert "Alarm10.wav" in html
            assert "/api/status" in html

        with urllib.request.urlopen(f"{base}/api/status") as r:
            data = json.loads(r.read().decode("utf-8"))
            assert data["state"] == "COUNTDOWN"
            assert data["countdown_remaining_sec"] == 12.3

        with urllib.request.urlopen(f"{base}/audio/Alarm10.wav") as r:
            wav = r.read()
            assert r.status == 200
            assert wav[:4] == b"RIFF"
            assert len(wav) == audio_path.stat().st_size

        req = urllib.request.Request(f"{base}/api/reset", data=b"", method="POST")
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
        assert reset_called["n"] == 1
    finally:
        server.stop()


def test_end_to_end_cut_onnx_detector_and_visualizer():
    cut_onnx = ROOT / "npu" / "yolov8n_pose_320_cut.onnx"
    if not cut_onnx.is_file():
        pytest.skip("Cut ONNX model not yet generated")
    import ultralytics

    sample = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    img = cv2.imread(str(sample))
    assert img is not None

    detector = PoseDetector(DetectorConfig(type="cut_onnx", onnx_path=str(cut_onnx), input_size=320, conf_threshold=0.35))
    try:
        dets = detector.detect(img)
        assert len(dets) >= 3
        assert detector.last_infer_ms > 0.0

        engine = FallDetectorEngine(FallDetectionConfig())
        status = engine.update(dets)
        assert status.state == FallState.NORMAL
        assert status.person_detected is True
        assert status.metrics.torso_angle_deg is not None
        assert status.metrics.torso_angle_deg < 40.0  # people in bus.jpg are standing

        vis = annotate_frame(img.copy(), dets, status, fps=15.0, infer_ms=detector.last_infer_ms)
        assert vis.shape == img.shape
    finally:
        detector.close()
