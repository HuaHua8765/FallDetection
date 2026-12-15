"""Main runtime loop: camera -> pose inference -> fall state machine -> web dashboard & LINE alert."""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from .camera import open_camera
from .config import AppConfig, load_config
from .detector import PoseDetector
from .fall_logic import FallDetectorEngine, FallState, FallStatus
from .notifier import AsyncNotifier, DryRunNotifier, ImgbbUploader, LineMessagingNotifier
from .pose_post import PoseDetection
from .visualizer import annotate_frame
from .web_server import DemoWebServer

log = logging.getLogger("fall_guard")


def format_alert_message(template: str, countdown_sec: float) -> str:
    return template.format(
        time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        countdown=countdown_sec,
    )


class PoseFallWorker:
    """Runs pose inference + fall state machine (async on live camera, sync on video files)."""

    def __init__(
        self,
        cfg: AppConfig,
        detector: PoseDetector,
        engine: FallDetectorEngine,
        notifier: AsyncNotifier,
        snapshot_dir: Path | None,
        sync: bool,
    ):
        self.cfg = cfg
        self.detector = detector
        self.engine = engine
        self.notifier = notifier
        self.snapshot_dir = snapshot_dir
        self.sync = sync

        self.processed = 0
        self.alerts = 0
        self.last_alert_time: str | None = None
        self.detections: list[PoseDetection] = []
        self.status: FallStatus = FallStatus(
            state=FallState.NORMAL,
            event_id=0,
            countdown_total_sec=cfg.fall_detection.countdown_sec,
            cancel_target_sec=cfg.fall_detection.hand_raise_hold_sec,
        )

        self._lock = threading.Lock()
        self._pending = None
        self._wake = threading.Event()
        self._stop = False
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

        if not sync:
            self._thread = threading.Thread(target=self._loop, name="pose-worker", daemon=True)
            self._thread.start()

    def submit(self, frame) -> None:
        if self._error is not None:
            raise RuntimeError("Pose detection worker failed") from self._error
        if self.sync:
            self._process(frame)
            return
        with self._lock:
            self._pending = frame
        self._wake.set()

    def latest(self) -> tuple[list[PoseDetection], FallStatus]:
        with self._lock:
            return list(self.detections), self.status

    def reset_state(self) -> None:
        with self._lock:
            self.engine.reset()
            self.status = FallStatus(
                state=self.engine.state,
                event_id=self.engine.event_id,
                countdown_total_sec=self.cfg.fall_detection.countdown_sec,
                cancel_target_sec=self.cfg.fall_detection.hand_raise_hold_sec,
                recent_events=list(self.engine._recent_events),
            )

    def close(self) -> None:
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        try:
            while not self._stop:
                self._wake.wait()
                self._wake.clear()
                with self._lock:
                    frame, self._pending = self._pending, None
                if frame is not None and not self._stop:
                    self._process(frame)
        except BaseException as e:  # noqa: BLE001
            log.exception("Pose worker crashed")
            self._error = e

    def _process(self, frame) -> None:
        dets = self.detector.detect(frame)
        with self._lock:
            status = self.engine.update(dets)
            self.detections = dets
            self.status = status
            self.processed += 1

        if status.trigger_alert:
            self._dispatch_alert(frame, dets, status)

    def _dispatch_alert(self, frame, dets: list[PoseDetection], status: FallStatus) -> None:
        self.alerts += 1
        self.last_alert_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        msg = format_alert_message(self.cfg.alert.message, self.cfg.fall_detection.countdown_sec)
        log.warning("SOS ALERT #%d triggered -> queuing LINE push", self.alerts)

        jpegs: list[bytes] = []
        if self.snapshot_dir is not None or self.cfg.alert.attach_image:
            snap = frame.copy()
            annotate_frame(
                snap,
                dets,
                status,
                infer_ms=self.detector.last_infer_ms,
                kpt_conf=self.cfg.fall_detection.kpt_conf_threshold,
            )
            ok, buf = cv2.imencode(".jpg", snap, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                raw = buf.tobytes()
                if self.cfg.alert.attach_image:
                    jpegs.append(raw)
                if self.snapshot_dir is not None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = self.snapshot_dir / f"fall_{stamp}.jpg"
                    path.write_bytes(raw)
                    log.info("Saved fall snapshot: %s", path)

        self.notifier.send(msg, jpegs)


def run(
    cfg: AppConfig,
    dry_run: bool = False,
    show: bool = False,
    max_frames: int | None = None,
    stream_port: int | None = None,
    stream_host: str | None = None,
    save_video: str | None = None,
) -> int:
    detector = PoseDetector(cfg.detector)
    engine = FallDetectorEngine(cfg.fall_detection)

    inner = DryRunNotifier() if dry_run else LineMessagingNotifier(cfg.line)
    uploader = None
    if cfg.alert.attach_image and not dry_run:
        if cfg.imgbb_api_key:
            uploader = ImgbbUploader(cfg.imgbb_api_key, expiration_sec=cfg.alert.image_expiration_sec)
        else:
            log.warning("alert.attach_image is enabled but IMGBB_API_KEY is missing in .env; sending text only")
    notifier = AsyncNotifier(inner, uploader=uploader)

    snapshot_dir = None
    if cfg.alert.save_snapshot:
        snapshot_dir = Path(cfg.alert.snapshot_dir)
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    stop = False

    def _on_sig(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    cap = open_camera(cfg.camera)
    if not cap.isOpened():
        detector.close()
        notifier.close()
        raise RuntimeError(f"Could not open camera/video source: {cfg.camera.source!r}")

    is_file = isinstance(cfg.camera.source, str) and Path(cfg.camera.source).is_file()
    frame_idx = 0
    if is_file:
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        engine.clock = lambda: frame_idx / video_fps

    worker = PoseFallWorker(cfg, detector, engine, notifier, snapshot_dir, sync=is_file)

    fps = 0.0
    fps_t0, fps_n = time.monotonic(), 0

    def status_payload() -> dict:
        _, st = worker.latest()
        return {
            "state": st.state.value,
            "event_id": st.event_id,
            "countdown_total_sec": round(st.countdown_total_sec, 1),
            "countdown_remaining_sec": round(st.countdown_remaining_sec, 1),
            "cancel_progress_sec": round(st.cancel_progress_sec, 2),
            "cancel_target_sec": round(st.cancel_target_sec, 2),
            "cancel_reason": st.cancel_reason,
            "cooldown_remaining_sec": round(st.cooldown_remaining_sec, 1),
            "person_detected": st.person_detected,
            "metrics": st.metrics.to_dict(),
            "fps": round(fps, 1),
            "infer_ms": round(detector.last_infer_ms, 1),
            "backend": detector.backend_name,
            "dry_run": dry_run,
            "last_alert_time": worker.last_alert_time,
            "recent_events": st.recent_events,
        }

    web_server: DemoWebServer | None = None
    if stream_port is not None:
        web_server = DemoWebServer(
            port=stream_port,
            host=stream_host or cfg.web.host,
            jpeg_quality=cfg.web.jpeg_quality,
            alarm_audio_path=cfg.web.alarm_audio_path,
            get_status=status_payload,
            on_reset=worker.reset_state,
        ).start()

    writer: cv2.VideoWriter | None = None
    log.info("Started fall_guard (backend=%s, dry_run=%s, source=%s)",
             detector.backend_name, dry_run, cfg.camera.source)

    try:
        while not stop:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    log.info("End of video file")
                    break
                log.warning("Camera read failed; reconnecting in %.1fs", cfg.camera.reconnect_delay_sec)
                cap.release()
                time.sleep(cfg.camera.reconnect_delay_sec)
                cap = open_camera(cfg.camera)
                continue

            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            if frame_idx % max(1, cfg.camera.process_every_n_frames) == 0:
                worker.submit(frame if worker.sync else frame.copy())

            need_draw = show or save_video is not None or (web_server is not None and web_server.has_clients)
            if need_draw:
                fps_n += 1
                now = time.monotonic()
                if now - fps_t0 >= 1.0:
                    fps = fps_n / (now - fps_t0)
                    fps_t0, fps_n = now, 0

                dets, st = worker.latest()
                vis = frame.copy()
                annotate_frame(
                    vis,
                    dets,
                    st,
                    fps=fps,
                    infer_ms=detector.last_infer_ms,
                    kpt_conf=cfg.fall_detection.kpt_conf_threshold,
                )
                if web_server is not None:
                    web_server.update_frame(vis)
                if save_video is not None:
                    if writer is None:
                        h, w = vis.shape[:2]
                        out_fps = (cap.get(cv2.CAP_PROP_FPS) or 15.0) if is_file else 15.0
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        Path(save_video).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(save_video, fourcc, out_fps, (w, h))
                    writer.write(vis)
                if show:
                    cv2.imshow("KNEO Pi Fall Guard", vis)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
    finally:
        worker.close()
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        if web_server is not None:
            web_server.stop()
        detector.close()
        notifier.close()
        log.info("Stopped after %d frames (%d processed), %d SOS alert(s)",
                 frame_idx, worker.processed, worker.alerts)
    return worker.alerts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="KNEO Pi Edge Fall Detection & LINE Alert System")
    ap.add_argument("-c", "--config", default="config.yaml", help="YAML config path")
    ap.add_argument("--env", default=".env", help=".env file holding LINE credentials")
    ap.add_argument("--backend", choices=["kneron_nef", "cut_onnx"], help="Override detector.type")
    ap.add_argument("--source", help="Override camera.source (auto, camera index, video file, or RTSP)")
    ap.add_argument("--dry-run", action="store_true", help="Log LINE messages instead of sending")
    ap.add_argument("--stream", type=int, metavar="PORT", nargs="?", const=8080,
                    help="Serve the Laptop Demo Dashboard & MJPEG stream on PORT (default 8080)")
    ap.add_argument("--host", default=None, help="Bind host for web server (default 0.0.0.0)")
    ap.add_argument("--show", action="store_true", help="Show local OpenCV preview window")
    ap.add_argument("--save-video", default=None, help="Save annotated output video to MP4 (offline testing)")
    ap.add_argument("--max-frames", type=int, help="Stop after N frames (for automated testing)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config, args.env)
    if args.backend:
        cfg.detector.type = args.backend
    if args.source is not None:
        cfg.camera.source = int(args.source) if args.source.isdigit() else args.source

    run(
        cfg,
        dry_run=args.dry_run,
        show=args.show,
        max_frames=args.max_frames,
        stream_port=args.stream,
        stream_host=args.host,
        save_video=args.save_video,
    )
