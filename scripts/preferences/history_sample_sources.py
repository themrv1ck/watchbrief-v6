"""Read old review artifacts for the standalone audio-coverage sampler."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Any

ANALYSIS_SOURCE_PRIORITY = {
    "normalized_payload": 3,
    "local_extract": 2,
    "chunked_local_extract": 1,
}


def url_key(value: Any) -> str:
    return str(value or "").strip().split("#", 1)[0]


def load_report_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    for pattern in patterns:
        expanded = [Path(item) for item in glob.glob(str(Path(pattern).expanduser()), recursive=True)]
        direct = Path(pattern).expanduser()
        if direct.exists():
            expanded.append(direct)
        for path in expanded:
            if path.is_dir():
                expanded.extend(path.rglob("*.json"))
                continue
            if path.suffix.lower() != ".json":
                continue
            key = str(path.resolve())
            if key not in seen:
                paths.append(path)
                seen.add(key)
    return paths


def load_reports(paths: list[Path]) -> list[dict[str, Any]]:
    reports_by_url: dict[str, dict[str, Any]] = {}
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        candidate = report_candidate(payload, path=path)
        if not candidate:
            continue
        key = url_key(candidate.get("url"))
        existing = reports_by_url.get(key)
        if not existing or int(candidate.get("_source_priority", 0)) > int(existing.get("_source_priority", 0)):
            reports_by_url[key] = candidate
    return list(reports_by_url.values())


def report_candidate(payload: Any, *, path: Path | None = None) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    if isinstance(payload.get("normalized_payload"), dict):
        payload = payload["normalized_payload"]
    if isinstance(payload, dict) and payload.get("url") and payload.get("topic"):
        return {
            **payload,
            "_analysis_source": "normalized_payload",
            "_source_priority": ANALYSIS_SOURCE_PRIORITY["normalized_payload"],
        }

    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    qwen_extract = payload.get("qwen_extract") if isinstance(payload.get("qwen_extract"), dict) else {}
    url = metadata.get("url")
    main_axis = " ".join(str(qwen_extract.get("main_axis") or "").split()).strip()
    raw_terms = qwen_extract.get("important_terms", [])
    if not isinstance(raw_terms, list):
        raw_terms = []
    important_terms = [
        " ".join(str(item or "").split()).strip()
        for item in raw_terms
        if " ".join(str(item or "").split()).strip()
    ]
    topic_parts = [item for item in [main_axis, *important_terms] if item]
    if url and topic_parts:
        return {
            "url": url,
            "topic": " / ".join(topic_parts),
            "_analysis_source": "local_extract",
            "_source_priority": ANALYSIS_SOURCE_PRIORITY["local_extract"],
        }

    if payload.get("item_manifest_version") == "watchbrief_v5.pipeline_item.v1" and payload.get("url") and path:
        chunk_topic = chunked_topic_from_payload_dir(path.parent)
        if chunk_topic:
            return {
                "url": payload["url"],
                "topic": chunk_topic,
                "_analysis_source": "chunked_local_extract",
                "_source_priority": ANALYSIS_SOURCE_PRIORITY["chunked_local_extract"],
            }
    return None


def chunked_topic_from_payload_dir(payload_dir: Path) -> str:
    chunk_dir = payload_dir / "local_extract_chunks"
    if not chunk_dir.exists():
        return ""
    themes: list[str] = []
    terms: list[str] = []
    seen: set[str] = set()
    for path in sorted(chunk_dir.glob("chunk_*_adapted.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for value in [payload.get("core_theme")]:
            text = " ".join(str(value or "").split()).strip()
            key = normalize_topic(text)
            if text and key not in seen:
                themes.append(text)
                seen.add(key)
        raw_terms = payload.get("important_terms", [])
        if not isinstance(raw_terms, list):
            raw_terms = []
        for value in raw_terms:
            text = " ".join(str(value or "").split()).strip()
            key = normalize_topic(text)
            if text and key not in seen:
                terms.append(text)
                seen.add(key)
    return " / ".join([*themes[:8], *terms[:12]])


def normalize_topic(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip()).casefold()


def _number(value: Any) -> float:
    try:
        return max(0.0, float(value or 0))
    except (TypeError, ValueError):
        return 0.0


def history_observations_by_url(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate real watch time and watch count per URL; exclude watch-later rows."""
    observations: dict[str, dict[str, Any]] = {}
    for event in events:
        if str(event.get("source") or "") != "history":
            continue
        key = url_key(event.get("url"))
        if not key:
            continue
        watched_seconds = int(_number(event.get("watched_seconds")))
        row = observations.setdefault(
            key,
            {
                "watch_ratio": 0.0,
                "watched_seconds": 0,
                "duration_seconds": 0,
                "watch_count": 0,
            },
        )
        row["watch_ratio"] = max(
            float(row["watch_ratio"]),
            min(1.0, _number(event.get("watch_ratio"))),
        )
        row["watched_seconds"] = int(row["watched_seconds"]) + watched_seconds
        row["duration_seconds"] = max(
            int(row["duration_seconds"]),
            int(_number(event.get("duration_seconds"))),
        )
        if watched_seconds > 0:
            row["watch_count"] = int(row["watch_count"]) + 1
    return observations
