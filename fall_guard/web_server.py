"""Lightweight HTTP Demo Dashboard + MJPEG stream + Status API + Alarm10.wav server.

Zero external web framework dependencies (uses Python stdlib ThreadingHTTPServer).
Binds to 0.0.0.0 so dynamic KNEO_PI_IP changes work seamlessly; prints detected LAN IP(s) on startup.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)


def detect_lan_ips() -> list[str]:
    """Best-effort detection of non-loopback LAN IPv4 addresses without sending packets."""
    ips: set[str] = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
        finally:
            s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    return sorted(ips)


DASHBOARD_HTML = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KNEO Pi 邊緣跌倒偵測 Demo 儀表板</title>
<style>
  :root {
    --bg: #0f141e; --card: #182030; --border: #2a354d; --text: #eef2f8; --muted: #93a3bd;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444; --blue: #38bdf8; --teal: #14b8a6;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font-family: "Segoe UI", "Microsoft JhengHei", sans-serif; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 14px 20px; background: #131a28; border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 1.25rem; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button {
    border: 0; border-radius: 8px; padding: 9px 14px; font-size: 0.95rem; font-weight: 600;
    cursor: pointer; transition: transform .08s, opacity .15s;
  }
  button:active { transform: scale(0.98); }
  #btnAudio { background: var(--amber); color: #111; }
  #btnAudio.ready { background: var(--green); color: #09130c; }
  #btnTest { background: #2c3a57; color: var(--text); }
  #btnReset { background: #3b2d4a; color: #f5d0fe; }
  .grid {
    display: grid; grid-template-columns: minmax(0, 1.85fr) minmax(300px, 1fr);
    gap: 16px; padding: 16px 20px; max-width: 1480px; margin: 0 auto;
  }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
  }
  .video-wrap { position: relative; overflow: hidden; border-radius: 10px; background: #000; }
  .video-wrap img { display: block; width: 100%; height: auto; }
  .alarm-flash { animation: pulseBorder 0.7s infinite alternate; }
  @keyframes pulseBorder {
    from { box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.35); }
    to   { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0.95); }
  }
  .state-banner {
    border-radius: 10px; padding: 16px; text-align: center; margin-bottom: 12px;
    background: #1f2a3e; border: 2px solid var(--border);
  }
  .state-label { font-size: 1.55rem; font-weight: 800; letter-spacing: 0.5px; }
  .state-sub { margin-top: 6px; color: var(--muted); font-size: 0.95rem; }
  .state-NORMAL { border-color: var(--green); }
  .state-SUSPECTED_FALL { border-color: var(--amber); background: rgba(245,158,11,0.14); }
  .state-COUNTDOWN { border-color: var(--red); background: rgba(239,68,68,0.22); }
  .state-CANCELLED { border-color: var(--teal); background: rgba(20,184,166,0.18); }
  .state-ALERT_SENT, .state-COOLDOWN { border-color: var(--blue); background: rgba(56,189,248,0.14); }
  .big-timer { font-size: 2.8rem; font-weight: 900; color: #fecaca; margin: 4px 0; font-variant-numeric: tabular-nums; }
  .bar-bg { height: 14px; border-radius: 999px; background: #0c111b; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; width: 0%; transition: width 0.15s linear; }
  .bar-red { background: linear-gradient(90deg, #f97316, #ef4444); }
  .bar-green { background: linear-gradient(90deg, #10b981, #22c55e); }
  .metrics { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
  .metric { background: #121826; border-radius: 8px; padding: 8px 10px; }
  .metric .k { font-size: 0.78rem; color: var(--muted); }
  .metric .v { font-size: 1.08rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .events { margin-top: 12px; max-height: 220px; overflow-y: auto; font-size: 0.88rem; }
  .ev { padding: 6px 8px; border-bottom: 1px solid #222c42; display: flex; gap: 8px; }
  .ev .t { color: var(--blue); font-family: monospace; flex-shrink: 0; }
  .pill { font-size: 0.8rem; padding: 3px 8px; border-radius: 999px; background: #24304a; color: #cbd5e1; }
</style>
</head>
<body>
<header>
  <div>
    <h1>KNEO Pi 跌倒偵測與 LINE 求救系統 <span id="badgeBackend" class="pill">--</span> <span id="badgeMode" class="pill">--</span></h1>
  </div>
  <div class="toolbar">
    <button id="btnAudio">🔊 點此啟用警報音效與中文語音</button>
    <button id="btnTest">▶ 測試 Alarm10.wav</button>
    <button id="btnReset">🔄 重置狀態／冷卻</button>
  </div>
</header>

<main class="grid">
  <section class="card">
    <div id="videoWrap" class="video-wrap">
      <img id="streamImg" src="/stream" alt="KNEO Pi 即時骨架辨識畫面">
    </div>
  </section>

  <aside class="card">
    <div id="stateBox" class="state-banner state-NORMAL">
      <div id="stateLabel" class="state-label">連線中…</div>
      <div id="bigTimer" class="big-timer" style="display:none;">15.0s</div>
      <div id="stateSub" class="state-sub">等待 KNEO Pi 狀態資料</div>
      <div id="cdBarWrap" style="display:none;">
        <div class="bar-bg"><div id="cdBar" class="bar-fill bar-red"></div></div>
      </div>
      <div id="cancelBarWrap" style="display:none; margin-top:10px;">
        <div style="font-size:0.85rem;color:#86efac;">偵測到舉手／起身取消進度</div>
        <div class="bar-bg"><div id="cancelBar" class="bar-fill bar-green"></div></div>
      </div>
    </div>

    <div class="metrics">
      <div class="metric"><div class="k">軀幹傾角</div><div id="mAngle" class="v">--</div></div>
      <div class="metric"><div class="k">人物寬高比 (W/H)</div><div id="mWh" class="v">--</div></div>
      <div class="metric"><div class="k">重心下墜幅度</div><div id="mDrop" class="v">--</div></div>
      <div class="metric"><div class="k">舉手偵測</div><div id="mHand" class="v">--</div></div>
      <div class="metric"><div class="k">畫面 FPS</div><div id="mFps" class="v">--</div></div>
      <div class="metric"><div class="k">單幀推論耗時</div><div id="mMs" class="v">--</div></div>
    </div>

    <h3 style="margin:14px 0 6px;font-size:0.95rem;color:var(--muted);">最近事件紀錄</h3>
    <div id="events" class="events"></div>
  </aside>
</main>

<audio id="alarmAudio" src="/audio/Alarm10.wav" preload="auto"></audio>

<script>
const alarmAudio = document.getElementById('alarmAudio');
const btnAudio = document.getElementById('btnAudio');
const btnTest = document.getElementById('btnTest');
const btnReset = document.getElementById('btnReset');
const videoWrap = document.getElementById('videoWrap');
const stateBox = document.getElementById('stateBox');
const stateLabel = document.getElementById('stateLabel');
const stateSub = document.getElementById('stateSub');
const bigTimer = document.getElementById('bigTimer');
const cdBarWrap = document.getElementById('cdBarWrap');
const cdBar = document.getElementById('cdBar');
const cancelBarWrap = document.getElementById('cancelBarWrap');
const cancelBar = document.getElementById('cancelBar');

let audioUnlocked = false;
let prevState = null;
let prevEventId = -1;
let lastSpokenSec = -1;
let lastChimeSec = -1;

function speakZh(text, interrupt=true) {
  if (!audioUnlocked || !('speechSynthesis' in window)) return;
  if (interrupt) window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'zh-TW';
  u.rate = 1.05;
  window.speechSynthesis.speak(u);
}

function playAlarmOnce() {
  if (!audioUnlocked) return;
  try {
    alarmAudio.currentTime = 0;
    alarmAudio.play().catch(() => {});
  } catch (e) {}
}

function stopAlarm() {
  try {
    alarmAudio.pause();
    alarmAudio.currentTime = 0;
  } catch (e) {}
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
}

btnAudio.onclick = async () => {
  try {
    alarmAudio.muted = true;
    await alarmAudio.play();
    alarmAudio.pause();
    alarmAudio.currentTime = 0;
    alarmAudio.muted = false;
  } catch (e) {}
  audioUnlocked = true;
  btnAudio.classList.add('ready');
  btnAudio.textContent = '✅ 警報音效與語音已啟用';
  speakZh('警報音效與中文語音已就緒');
};

btnTest.onclick = () => {
  if (!audioUnlocked) {
    audioUnlocked = true;
    btnAudio.classList.add('ready');
    btnAudio.textContent = '✅ 警報音效與語音已啟用';
  }
  playAlarmOnce();
  speakZh('測試警報音，發現跌倒，開始倒數十五秒');
};

btnReset.onclick = async () => {
  stopAlarm();
  await fetch('/api/reset', { method: 'POST' }).catch(() => {});
};

const STATE_NAMES = {
  NORMAL: '✅ 正常監控中',
  SUSPECTED_FALL: '⚠️ 疑似跌倒（確認中）',
  COUNTDOWN: '🚨 發現跌倒！求救倒數中',
  CANCELLED: '💚 已取消求救',
  ALERT_SENT: '📨 已發送 LINE 求救！',
  COOLDOWN: '⏳ 求救後冷卻中',
};

function handleAudioTransitions(s) {
  const st = s.state;
  const enteredCountdown = (st === 'COUNTDOWN') && (prevState !== 'COUNTDOWN' || s.event_id !== prevEventId);
  if (enteredCountdown) {
    lastSpokenSec = -1;
    lastChimeSec = Math.ceil(s.countdown_remaining_sec);
    playAlarmOnce();
    const total = Math.round(s.countdown_total_sec || 15);
    speakZh(`發現跌倒，${total}秒後自動發送求救訊息，若無礙請舉手或起身取消`, true);
  } else if (st === 'COUNTDOWN') {
    const sec = Math.ceil(s.countdown_remaining_sec);
    if ((sec === 10 || sec === 5 || sec === 4 || sec === 3 || sec === 2 || sec === 1) && sec !== lastSpokenSec) {
      lastSpokenSec = sec;
      if (sec === 10 || sec === 5) playAlarmOnce();
      speakZh(`${sec}`, false);
    }
  } else if (st === 'CANCELLED' && prevState !== 'CANCELLED') {
    stopAlarm();
    const why = s.cancel_reason === 'STAND_UP' ? '已偵測到起身，取消求救' : '已偵測到舉手，取消求救';
    speakZh(why, true);
  } else if ((st === 'ALERT_SENT' || st === 'COOLDOWN') && prevState === 'COUNTDOWN') {
    stopAlarm();
    speakZh('倒數結束，已透過 LINE 發送求救通知', true);
  } else if (st === 'NORMAL' && prevState === 'COUNTDOWN') {
    stopAlarm();
  }
  prevState = st;
  prevEventId = s.event_id;
}

function render(s) {
  handleAudioTransitions(s);

  document.getElementById('badgeBackend').textContent = s.backend || '--';
  document.getElementById('badgeMode').textContent = s.dry_run ? 'DRY-RUN（不發 LINE）' : 'LINE 正式推播';

  stateBox.className = 'state-banner state-' + s.state;
  stateLabel.textContent = STATE_NAMES[s.state] || s.state;

  if (s.state === 'COUNTDOWN') {
    videoWrap.classList.add('alarm-flash');
    bigTimer.style.display = 'block';
    bigTimer.textContent = s.countdown_remaining_sec.toFixed(1) + 's';
    stateSub.textContent = '請舉手維持約 1.8 秒或自行起身以取消求救';
    cdBarWrap.style.display = 'block';
    const pct = Math.max(0, Math.min(100, (s.countdown_remaining_sec / Math.max(0.1, s.countdown_total_sec)) * 100));
    cdBar.style.width = pct + '%';
    if (s.cancel_progress_sec > 0.05) {
      cancelBarWrap.style.display = 'block';
      const cp = Math.max(0, Math.min(100, (s.cancel_progress_sec / Math.max(0.1, s.cancel_target_sec)) * 100));
      cancelBar.style.width = cp + '%';
    } else {
      cancelBarWrap.style.display = 'none';
    }
  } else {
    videoWrap.classList.remove('alarm-flash');
    bigTimer.style.display = 'none';
    cdBarWrap.style.display = 'none';
    cancelBarWrap.style.display = 'none';
    if (s.state === 'COOLDOWN') {
      stateSub.textContent = `已送出求救，剩餘冷卻時間 ${Math.ceil(s.cooldown_remaining_sec)} 秒`;
    } else if (s.state === 'CANCELLED') {
      stateSub.textContent = s.cancel_reason === 'STAND_UP' ? '偵測到自行起身，已解除警報' : '偵測到舉手回應，已解除警報';
    } else if (s.state === 'SUSPECTED_FALL') {
      stateSub.textContent = '偵測到人員水平姿態，持續確認中…';
    } else {
      stateSub.textContent = s.person_detected ? '已偵測到人員，即時追蹤關鍵點中' : '畫面中尚無人員';
    }
  }

  const m = s.metrics || {};
  document.getElementById('mAngle').textContent = m.torso_angle_deg != null ? `${m.torso_angle_deg}°` : '--';
  document.getElementById('mWh').textContent = m.aspect_ratio != null ? m.aspect_ratio.toFixed(2) : '--';
  document.getElementById('mDrop').textContent = m.drop_delta_norm != null ? m.drop_delta_norm.toFixed(2) : '--';
  document.getElementById('mHand').textContent = m.hand_raised ? '✋ 舉手中' : '否';
  document.getElementById('mFps').textContent = (s.fps || 0).toFixed(1);
  document.getElementById('mMs').textContent = `${(s.infer_ms || 0).toFixed(1)} ms`;

  const evBox = document.getElementById('events');
  evBox.innerHTML = (s.recent_events || []).map(e =>
    `<div class="ev"><span class="t">${e.time}</span><span>${e.message}</span></div>`
  ).join('') || '<div class="ev" style="color:var(--muted);">尚無事件</div>';
}

async function poll() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    if (r.ok) render(await r.json());
  } catch (e) {
    stateSub.textContent = '與 KNEO Pi 連線中斷，重新嘗試中…';
  }
  setTimeout(poll, 220);
}
poll();
</script>
</body>
</html>
""".encode("utf-8")


class DemoWebServer:
    """Serves the Laptop Demo Dashboard, MJPEG /stream, /api/status, /audio/Alarm10.wav, and /api/reset."""

    def __init__(
        self,
        port: int = 8080,
        host: str = "0.0.0.0",
        jpeg_quality: int = 75,
        alarm_audio_path: str | Path = "assets/Alarm10.wav",
        get_status: Callable[[], dict] | None = None,
        on_reset: Callable[[], None] | None = None,
    ):
        self.host = host
        self.jpeg_quality = jpeg_quality
        self.alarm_audio_path = Path(alarm_audio_path)
        self.get_status = get_status or (lambda: {"state": "NORMAL"})
        self.on_reset = on_reset

        self._jpeg: bytes | None = None
        self._seq = 0
        self._clients = 0
        self._stopped = False
        self._cond = threading.Condition()

        self.httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="demo-web", daemon=True)

    def start(self) -> "DemoWebServer":
        self.thread.start()
        ips = detect_lan_ips()
        if ips:
            urls = ", ".join(f"http://{ip}:{self.port}/" for ip in ips)
            log.info("Demo Dashboard ready -> %s (bound on %s:%d)", urls, self.host, self.port)
        else:
            log.info("Demo Dashboard ready -> http://<KNEO_PI_IP>:%d/ (bound on %s:%d)", self.port, self.host, self.port)
        return self

    @property
    def has_clients(self) -> bool:
        return self._clients > 0

    def update_frame(self, frame_bgr: np.ndarray) -> None:
        if not self.has_clients:
            return
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self.httpd.shutdown()
        self.httpd.server_close()

    def _make_handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send(200, DASHBOARD_HTML, "text/html; charset=utf-8")
                elif path == "/api/status":
                    payload = json.dumps(server.get_status(), ensure_ascii=False).encode("utf-8")
                    self._send(200, payload, "application/json; charset=utf-8")
                elif path == "/audio/Alarm10.wav":
                    if server.alarm_audio_path.is_file():
                        self._send(200, server.alarm_audio_path.read_bytes(), "audio/wav")
                    else:
                        self.send_error(404, "Alarm10.wav not found")
                elif path == "/stream":
                    self._stream()
                else:
                    self.send_error(404)

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                if path == "/api/reset":
                    if server.on_reset is not None:
                        server.on_reset()
                    self._send(200, b'{"ok": true}', "application/json; charset=utf-8")
                else:
                    self.send_error(404)

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with server._cond:
                    server._clients += 1
                last_seq = -1
                try:
                    while True:
                        with server._cond:
                            server._cond.wait_for(
                                lambda: server._stopped or server._seq != last_seq,
                                timeout=5.0,
                            )
                            if server._stopped:
                                return
                            if server._seq == last_seq or server._jpeg is None:
                                continue
                            last_seq, jpeg = server._seq, server._jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                finally:
                    with server._cond:
                        server._clients -= 1

        return Handler
