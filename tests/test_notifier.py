"""Unit tests for LINE Messaging API notifier & privacy-safe error handling."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from fall_guard.config import LineConfig
from fall_guard.notifier import (
    AsyncNotifier,
    DryRunNotifier,
    ImgbbUploader,
    LineMessagingNotifier,
    LineNotifyError,
)


def _mock_response(status: int, json_data: dict | None = None, text: str = ""):
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    resp.json.return_value = json_data or {}
    return resp


def test_line_push_retries_with_same_retry_key(monkeypatch):
    monkeypatch.setattr("fall_guard.notifier.time.sleep", lambda _: None)
    sess = MagicMock()
    sess.post.side_effect = [_mock_response(500, text="err"), _mock_response(200)]

    notifier = LineMessagingNotifier(
        LineConfig(channel_access_token="SECRET_TOKEN_XYZ", to=["U1234567890abcdef"]),
        session=sess,
        max_retries=3,
    )
    notifier.push_text("Fall SOS!")

    assert sess.post.call_count == 2
    h1 = sess.post.call_args_list[0].kwargs["headers"]
    h2 = sess.post.call_args_list[1].kwargs["headers"]
    assert h1["Authorization"] == "Bearer SECRET_TOKEN_XYZ"
    assert h1["X-Line-Retry-Key"] == h2["X-Line-Retry-Key"]
    body = sess.post.call_args_list[0].kwargs["json"]
    assert body["to"] == "U1234567890abcdef"
    assert body["messages"][0]["text"] == "Fall SOS!"


def test_line_push_409_counts_as_delivered():
    sess = MagicMock()
    sess.post.return_value = _mock_response(409)
    notifier = LineMessagingNotifier(LineConfig(channel_access_token="TOK", to=["U111"]), session=sess)
    notifier.push_text("SOS")
    assert sess.post.call_count == 1


def test_line_push_401_does_not_retry_and_hides_token():
    sess = MagicMock()
    sess.post.return_value = _mock_response(401, text="invalid token")
    notifier = LineMessagingNotifier(
        LineConfig(channel_access_token="SUPER_SECRET_TOKEN", to=["U1234567890"]),
        session=sess,
        max_retries=3,
    )
    with pytest.raises(LineNotifyError) as exc:
        notifier.push_text("SOS")
    assert sess.post.call_count == 1
    assert "SUPER_SECRET_TOKEN" not in str(exc.value)
    assert "HTTP 401" in str(exc.value)


def test_imgbb_error_never_leaks_api_key():
    sess = MagicMock()
    sess.post.side_effect = requests.ConnectionError("https://api.imgbb.com/1/upload?key=MY_SECRET_KEY")
    uploader = ImgbbUploader("MY_SECRET_KEY", session=sess)
    with pytest.raises(LineNotifyError) as exc:
        uploader.upload(b"\xff\xd8\xff\xd9")
    assert "MY_SECRET_KEY" not in str(exc.value)


def test_async_dry_run_notifier():
    dry = DryRunNotifier()
    async_n = AsyncNotifier(dry)
    async_n.send("Test SOS alert", images=[b"fakejpeg"])
    async_n.close()
    assert len(dry.sent) == 1
    assert dry.sent[0][0] == "Test SOS alert"
