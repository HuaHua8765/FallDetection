"""Configuration dataclasses and YAML + .env loader for fall_guard."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CameraConfig:
    source: Any = "auto"  # "auto", /dev/v4l/by-id/..., int index, video file, or RTSP URL
    width: int | None = 640
    height: int | None = 480
    process_every_n_frames: int = 1
    reconnect_delay_sec: float = 3.0


@dataclass
class DetectorConfig:
    type: str = "cut_onnx"  # "kneron_nef" (board) or "cut_onnx" (PC/CPU)
    input_size: int = 320
    nef_path: str = "models/pose_730.nef"
    firmware_path: str = "models/kp_firmware.tar"
    pose_model_id: int = 32769
    onnx_path: str = "npu/yolov8n_pose_320_cut.onnx"
    conf_threshold: float = 0.45
    nms_threshold: float = 0.45


@dataclass
class FallDetectionConfig:
    kpt_conf_threshold: float = 0.35
    fall_angle_deg: float = 55.0
    aspect_ratio_thresh: float = 0.95
    static_aspect_ratio_thresh: float = 1.25
    height_ratio_thresh: float = 0.65
    drop_window_sec: float = 0.8
    drop_delta_norm: float = 0.22
    fall_confirm_sec: float = 1.2
    allow_static_fall: bool = True
    static_fall_confirm_sec: float = 3.0

    countdown_sec: float = 15.0
    hand_raise_margin: float = 0.25
    hand_raise_hold_sec: float = 1.8
    stand_angle_deg: float = 35.0
    stand_aspect_ratio: float = 0.80
    stand_recover_sec: float = 1.5
    cancel_banner_sec: float = 3.0
    cooldown_sec: float = 60.0


@dataclass
class AlertConfig:
    message: str = (
        "🚨【緊急跌倒求救通知】\n"
        "偵測時間：{time}\n"
        "事件狀態：偵測到人員跌倒且持續 {countdown:.0f} 秒未舉手／未起身\n"
        "請儘速確認現場人員安全！"
    )
    save_snapshot: bool = False
    snapshot_dir: str = "snapshots"
    attach_image: bool = False
    image_expiration_sec: int = 3600


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    jpeg_quality: int = 75
    alarm_audio_path: str = "assets/Alarm10.wav"


@dataclass
class LineConfig:
    channel_access_token: str = ""
    to: list[str] = field(default_factory=list)
    timeout_sec: float = 10.0


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    fall_detection: FallDetectionConfig = field(default_factory=FallDetectionConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    web: WebConfig = field(default_factory=WebConfig)
    line: LineConfig = field(default_factory=LineConfig)
    imgbb_api_key: str = ""
    path: Path | None = None


def load_dotenv_file(env_path: str | Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without overwriting existing process env vars."""
    values: dict[str, str] = {}
    p = Path(env_path)
    if not p.is_file():
        return values
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            values[k] = v
    return values


def _apply_section(dc: Any, data: dict[str, Any] | None) -> None:
    if not isinstance(data, dict):
        return
    for key, val in data.items():
        if hasattr(dc, key):
            setattr(dc, key, val)


def load_config(config_path: str | Path = "config.yaml", env_path: str | Path = ".env") -> AppConfig:
    """Load YAML config (falling back to config.example.yaml if absent) + .env secrets."""
    cfg = AppConfig()
    cfg_p = Path(config_path)
    if not cfg_p.is_file():
        fallback = cfg_p.parent / "config.example.yaml"
        if fallback.is_file():
            cfg_p = fallback
    if cfg_p.is_file():
        raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            _apply_section(cfg.camera, raw.get("camera"))
            _apply_section(cfg.detector, raw.get("detector"))
            _apply_section(cfg.fall_detection, raw.get("fall_detection"))
            _apply_section(cfg.alert, raw.get("alert"))
            _apply_section(cfg.web, raw.get("web"))
        cfg.path = cfg_p

    file_env = load_dotenv_file(env_path)

    def get_env(name: str) -> str:
        return (os.environ.get(name) or file_env.get(name) or "").strip()

    cfg.line.channel_access_token = get_env("LINE_CHANNEL_ACCESS_TOKEN")
    raw_to = get_env("LINE_TO")
    cfg.line.to = [item.strip() for item in raw_to.split(",") if item.strip()]
    cfg.imgbb_api_key = get_env("IMGBB_API_KEY")
    return cfg
