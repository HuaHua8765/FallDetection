"""Standalone test script to verify LINE Messaging API credentials in .env.

Usage:
    python tools/send_test_message.py [--dry-run] [--message "自訂測試訊息"]
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fall_guard.config import load_config  # noqa: E402
from fall_guard.notifier import DryRunNotifier, LineMessagingNotifier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Send one test message via LINE Messaging API")
    ap.add_argument("--env", default=str(ROOT / ".env"))
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="Print message without calling LINE API")
    ap.add_argument("--message", default="", help="Custom message body")
    args = ap.parse_args()

    cfg = load_config(args.config, args.env)
    msg = args.message or (
        f"✅ KNEO Pi 跌倒偵測系統 LINE Messaging API 連線測試成功\n"
        f"時間：{datetime.now():%Y-%m-%d %H:%M:%S}"
    )

    notifier = DryRunNotifier() if args.dry_run else LineMessagingNotifier(cfg.line)
    notifier.push_text(msg)
    print("OK (dry-run)" if args.dry_run else "OK: LINE test message sent.")


if __name__ == "__main__":
    main()
