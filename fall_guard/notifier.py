"""LINE Messaging API push notifier with async background queue and optional imgbb snapshot.

Follows example/kneo-line-bidirectional/kneo_alert/notifier.py:
- Uses LINE Messaging API /v2/bot/message/push (LINE Notify was retired 2025-03-31).
- Sends X-Line-Retry-Key (UUIDv4) so retries never duplicate messages.
- Supports --dry-run mode so development never wastes monthly LINE message quota.
- Sanitizes network exceptions so API tokens / keys are never written to logs.
"""

from __future__ import annotations

import base64
import logging
import queue
import threading
import time
import uuid

import requests

from .config import LineConfig

log = logging.getLogger(__name__)

PUSH_URL = "https://api.line.me/v2/bot/message/push"
IMGBB_URL = "https://api.imgbb.com/1/upload"
MAX_TEXT_LEN = 5000
MAX_IMAGES = 4


class LineNotifyError(RuntimeError):
    pass


class LineMessagingNotifier:
    def __init__(self, cfg: LineConfig, session: requests.Session | None = None, max_retries: int = 3):
        if not cfg.channel_access_token:
            raise LineNotifyError("LINE_CHANNEL_ACCESS_TOKEN is not set (configure it in .env)")
        if not cfg.to:
            raise LineNotifyError("LINE_TO is not set (put U... or C... recipient ID in .env)")
        self.cfg = cfg
        self.session = session or requests.Session()
        self.max_retries = max_retries

    def push_text(self, text: str) -> None:
        self.push(text)

    def push(self, text: str, image_urls: list[str] | None = None) -> None:
        messages = [{"type": "text", "text": text[:MAX_TEXT_LEN]}]
        for url in (image_urls or [])[:MAX_IMAGES]:
            messages.append({"type": "image", "originalContentUrl": url, "previewImageUrl": url})
        errors: list[str] = []
        for to in self.cfg.to:
            try:
                self._push(to, messages)
            except LineNotifyError as e:
                errors.append(f"{to[:4]}***: {e}")
        if errors:
            raise LineNotifyError("; ".join(errors))

    def _push(self, to: str, messages: list[dict]) -> None:
        retry_key = str(uuid.uuid4())
        headers = {
            "Authorization": f"Bearer {self.cfg.channel_access_token}",
            "Content-Type": "application/json",
            "X-Line-Retry-Key": retry_key,
        }
        body = {"to": to, "messages": messages}
        last_err = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.post(PUSH_URL, json=body, headers=headers, timeout=self.cfg.timeout_sec)
            except requests.RequestException as e:
                last_err = f"network error ({type(e).__name__})"
            else:
                if resp.status_code in (200, 409):  # 409 = already accepted with same retry key
                    return
                last_err = f"HTTP {resp.status_code}"
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    break
            if attempt < self.max_retries:
                time.sleep(2 ** (attempt - 1))
        raise LineNotifyError(last_err)


class ImgbbUploader:
    """Optional JPEG uploader for LINE image messages (requires public HTTPS URL)."""

    def __init__(
        self,
        api_key: str,
        expiration_sec: int = 3600,
        timeout_sec: float = 20.0,
        session: requests.Session | None = None,
    ):
        if not api_key:
            raise LineNotifyError("IMGBB_API_KEY is not set (configure it in .env)")
        self.api_key = api_key
        self.expiration_sec = expiration_sec
        self.timeout_sec = timeout_sec
        self.session = session or requests.Session()

    def upload(self, jpeg: bytes) -> str:
        params = {"key": self.api_key}
        if self.expiration_sec:
            params["expiration"] = str(min(max(int(self.expiration_sec), 60), 15552000))
        try:
            resp = self.session.post(
                IMGBB_URL,
                params=params,
                data={"image": base64.b64encode(jpeg).decode("ascii")},
                timeout=self.timeout_sec,
            )
        except requests.RequestException as e:
            # Never propagate raw RequestException because its message may include ?key=...
            raise LineNotifyError(f"imgbb network error ({type(e).__name__})") from None
        if resp.status_code != 200:
            raise LineNotifyError(f"imgbb HTTP {resp.status_code}")
        try:
            url = resp.json()["data"]["url"]
        except (ValueError, KeyError, TypeError):
            raise LineNotifyError("imgbb unexpected JSON response") from None
        if not isinstance(url, str) or not url.startswith("https://"):
            raise LineNotifyError("imgbb returned non-HTTPS URL")
        return url


class DryRunNotifier:
    """Logs outgoing LINE alerts without sending real HTTP requests."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, list[str]]] = []

    def push_text(self, text: str) -> None:
        self.push(text)

    def push(self, text: str, image_urls: list[str] | None = None) -> None:
        self.sent.append((text, list(image_urls or [])))
        log.info("[DRY RUN] LINE message:\n%s", text)


class AsyncNotifier:
    """Dispatches LINE alerts on a daemon thread so network I/O never stalls detection."""

    def __init__(self, inner, uploader: ImgbbUploader | None = None, maxsize: int = 16):
        self.inner = inner
        self.uploader = uploader
        self.q: queue.Queue[tuple[str, list[bytes]] | None] = queue.Queue(maxsize=maxsize)
        self.thread = threading.Thread(target=self._run, name="line-notifier", daemon=True)
        self.thread.start()

    def send(self, text: str, images: list[bytes] | None = None) -> None:
        try:
            self.q.put_nowait((text, list(images or [])[:MAX_IMAGES]))
        except queue.Full:
            log.warning("Notification queue full; dropping message")

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            text, images = item
            urls: list[str] = []
            if images:
                if self.uploader is not None:
                    for jpeg in images:
                        try:
                            urls.append(self.uploader.upload(jpeg))
                            log.info("Snapshot uploaded to imgbb")
                        except Exception as e:  # noqa: BLE001
                            log.error("Snapshot upload failed: %s", e)
                elif isinstance(self.inner, DryRunNotifier):
                    log.info("[DRY RUN] %d snapshot(s) would be attached", len(images))
            try:
                self.inner.push(text, urls)
                if not isinstance(self.inner, DryRunNotifier):
                    log.info("LINE SOS push sent successfully")
            except Exception as e:  # noqa: BLE001
                log.error("LINE push failed: %s", e)

    def close(self, timeout: float = 10.0) -> None:
        self.q.put(None)
        self.thread.join(timeout)
