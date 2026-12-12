#!/usr/bin/env python3
"""Refresh seth.yaml as WatchTrace events and source transcripts arrive."""

from __future__ import annotations

import argparse
import hmac
import json
import math
import re
import secrets
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.analyzer.local_extract import LocalQwenError
from scripts.preferences.build_content_profile import DEFAULT_ARCHIVES, DEFAULT_OUTPUT, build_content_profile
from scripts.preferences.watch_events import DEFAULT_EVENTS, EVENT_SCHEMA_VERSION, atomic_write, event_time, store_events

RUN_ROOT = Path.home() / ".watchbrief" / "profile-learning-weekly" / "profile-catchup-service"
WATCHTRACE_PORT = 17862
WATCHTRACE_PATH = "/watchtrace/events"
PAIRING_PATH = "/watchtrace/pair"
PAIRING_WINDOW_SECONDS = 120
MAX_REQUEST_BYTES = 16_384
RETRY_SECONDS = 300


def normalize_playback_event(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get("schema_version") != EVENT_SCHEMA_VERSION or raw.get("source") != "history":
        raise ValueError("expected a WatchTrace playback event")
    bvid = str(raw.get("video_id") or "")
    if raw.get("platform") != "bilibili" or not re.fullmatch(r"(?:BV[A-Za-z0-9]{10}|av[0-9]+)", bvid):
        raise ValueError("invalid Bilibili video ID")
    event_id = str(raw.get("event_id") or "")
    if not re.fullmatch(r"[A-Za-z0-9-]{12,80}", event_id):
        raise ValueError("invalid WatchTrace playback event ID")
    watched_at = event_time(raw.get("watched_at"))
    title = " ".join(str(raw.get("title") or "").split())
    if not watched_at or not title or len(title) > 500:
        raise ValueError("missing WatchTrace viewing time or video title")
    duration, seconds, ratio = (raw.get(key) for key in ("duration_seconds", "watched_seconds", "watch_ratio"))
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (duration, seconds, ratio)):
        raise ValueError("invalid playback measurement")
    if not 0 < seconds <= duration <= 86_400 or not 0 <= ratio <= 1:
        raise ValueError("playback measurement out of range")
    return {
        "schema_version": EVENT_SCHEMA_VERSION,
        "platform": "bilibili",
        "source": "history",
        "event_id": event_id,
        "video_id": bvid,
        "bvid": bvid,
        "url": f"https://www.bilibili.com/video/{bvid}",
        "title": title,
        "channel": " ".join(str(raw.get("channel") or "").split())[:200],
        "duration_seconds": duration,
        "watched_seconds": seconds,
        "watch_ratio": ratio,
        "watched_at": watched_at.isoformat(),
    }


def start_receiver(events: Path, token_path: Path, port: int) -> ThreadingHTTPServer:
    if not token_path.exists():
        atomic_write(token_path, secrets.token_urlsafe(32) + "\n")
    token = token_path.read_text(encoding="utf-8").strip().encode("ascii")
    if not token:
        raise ValueError("WatchTrace pairing token is empty")

    class Receiver(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != PAIRING_PATH or self.headers.get("X-WatchTrace-Pair") != "1":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            # Browser pages cannot read this response cross-origin. Pairing is enabled
            # for one request only when the local user opens the time window.
            window = token_path.with_suffix(".pair")
            claimed = window.with_suffix(".claimed")
            try:
                window.replace(claimed)
            except FileNotFoundError:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            try:
                if time.time() - claimed.stat().st_mtime > PAIRING_WINDOW_SECONDS:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                body = json.dumps({"token": token.decode("ascii")}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            finally:
                claimed.unlink(missing_ok=True)

        def do_POST(self) -> None:
            if self.path != WATCHTRACE_PATH:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            provided = self.headers.get("X-WatchTrace-Token", "").encode("utf-8")
            if not hmac.compare_digest(token, provided):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError("invalid WatchTrace request size")
                event = normalize_playback_event(json.loads(self.rfile.read(length)))
            except (TypeError, ValueError) as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
                return
            try:
                store_events(events, [event])
            except OSError:
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "could not save WatchTrace event")
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()

        def log_message(self, *_args: Any) -> None:
            # The event itself is the durable record.
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Receiver)
    threading.Thread(target=server.serve_forever, name="watchtrace-receiver", daemon=True).start()
    return server


def signature(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--listen-port", type=int)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--open-pairing", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=2)
    args = parser.parse_args(argv)
    if args.listen_port is not None and not args.watch:
        parser.error("--listen-port requires --watch")
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    events = args.events.expanduser()
    output = args.output.expanduser()
    token_path = (args.token_file or output.with_name("playback.token")).expanduser()
    if args.open_pairing:
        atomic_write(token_path.with_suffix(".pair"), "pairing enabled\n")
        return 0
    transcripts = output.with_name("source-transcripts")
    status_path = args.run_root.expanduser() / "service-status.json"
    server = (
        start_receiver(events, token_path, args.listen_port)
        if args.listen_port is not None else None
    )
    previous = None
    retry_at = float("inf")
    try:
        while True:
            current = signature(events), signature(transcripts)
            if current != previous or time.monotonic() >= retry_at:
                status: dict[str, Any] = {"state": "updating", "started_at": time.time()}
                atomic_write(status_path, json.dumps(status) + "\n")
                code = 0
                try:
                    profile = build_content_profile(
                        events,
                        output,
                        transcript_roots=(transcripts, *DEFAULT_ARCHIVES),
                        backup_dir=output.parent / "backups",
                    )
                    summary = profile["behavior_summary"]
                    retry_at = time.monotonic() + RETRY_SECONDS if summary["pending_qwen_retries"] else float("inf")
                    status.update(state="completed", profile_behavior_summary=summary)
                except (OSError, ValueError, LocalQwenError) as exc:
                    code = 1
                    status.update(state="failed", error=str(exc))
                    retry_at = time.monotonic() + RETRY_SECONDS
                status["finished_at"] = time.time()
                atomic_write(status_path, json.dumps(status, ensure_ascii=False, indent=2) + "\n")
                previous = current
                if not args.watch:
                    return code
            time.sleep(args.poll_seconds)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
