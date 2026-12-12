"""WatchTrace event identities, timestamps, and atomic writes shared by collectors."""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .interest_topics import source_excerpt, video_key

DEFAULT_EVENTS = Path.home() / ".watchbrief" / "preferences" / "events.jsonl"
EVENT_SCHEMA_VERSION = "watchbefore.event.v2"
LEGACY_EVENT_SCHEMAS = {"watchbefore.event.v1", "watchfilter.event.v1"}
WATCH_EVENT_SOURCES = {"history", "watch_later"}


def event_time(value: Any) -> dt.datetime | None:
    if not value or isinstance(value, bool):
        return None
    try:
        if isinstance(value, (str, int, float)) and str(value).isdigit():
            return dt.datetime.fromtimestamp(int(value), dt.timezone.utc)
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return None
        return parsed.astimezone(dt.timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None


def load_events(path: Path) -> list[dict[str, Any]]:
    result = []
    with path.expanduser().open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid WatchTrace event at {path}:{number}") from exc
            if isinstance(event, dict) and event.get("schema_version") in {EVENT_SCHEMA_VERSION, *LEGACY_EVENT_SCHEMAS}:
                result.append(event)
    return result


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def event_key(event: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(event.get("source") or ""),
        video_key(event),
        str(event.get("event_id") or ""),
    )


def merge_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    for event in events:
        key = event_key(event)
        previous = merged.get(key)
        if previous is not None:
            previous_watch = event_time(previous.get("watched_at") or previous.get("view_at"))
            current_watch = event_time(event.get("watched_at") or event.get("view_at"))
            if previous_watch and (not current_watch or previous_watch > current_watch):
                continue
            if not key[2] and not previous_watch and not current_watch:
                # Re‑exporting a legacy history row does not make the viewing recent.
                event = {**event, "observed_at": previous.get("observed_at") or event.get("observed_at")}
        merged[key] = event
    return list(merged.values())


def store_events(path: Path, events: list[dict[str, Any]], *, replace: bool = False) -> tuple[list[dict[str, Any]], int]:
    with file_lock(path.with_suffix(".lock")):
        prior = load_events(path) if path.exists() else []
        if replace:
            prior = [event for event in prior if event.get("event_id")]
        merged = merge_events(prior + events)
        if merged != prior or replace or not path.exists():
            atomic_write(path, "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in merged))
        return merged, max(0, len(merged) - len(prior))


def transcript_path(root: Path, video: dict[str, Any]) -> Path:
    return root / (hashlib.sha256(video_key(video).encode("utf-8")).hexdigest() + ".json")


def store_source_transcript(root: Path, video: dict[str, Any], transcript: Any) -> None:
    key = video_key(video)
    excerpt = source_excerpt(transcript)
    if key and excerpt:
        path = transcript_path(root, video)
        atomic_write(path, json.dumps({"video_key": key, "excerpt": excerpt}, ensure_ascii=False) + "\n")
