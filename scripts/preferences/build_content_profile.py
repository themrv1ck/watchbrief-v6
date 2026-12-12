#!/usr/bin/env python3
"""Build the WatchBefore profile from actual viewing events and source transcripts."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.analyzer.local_extract import LocalQwenError
from scripts.preference_profile import (
    MAX_TOPIC_INTEREST_SCORE,
    MIN_DOMAIN_VIDEOS,
    PROFILE_SCHEMA_VERSION,
    WATCH_HALF_LIFE_DAYS,
    topic_interest_for_weighted_seconds,
)
from scripts.preferences.interest_topics import (
    CLASSIFICATION_BATCH_SIZE,
    classifier_key,
    classify_topics,
    clean_domains,
    discover_domains,
    keyword_match,
    qwen_options,
    source_excerpt,
    video_key,
)
from scripts.preferences.watch_events import DEFAULT_EVENTS, atomic_write, event_time, file_lock, load_events, merge_events
from scripts.stability import stable_sha256

DEFAULT_OUTPUT = DEFAULT_EVENTS.with_name("seth.yaml")
DEFAULT_TRANSCRIPT_ROOT = DEFAULT_EVENTS.with_name("source-transcripts")
DEFAULT_ARCHIVES = (ROOT / "outputs", ROOT / "work", Path.home() / ".watchbrief" / "profile-learning-weekly")
MIN_WATCH_RATIO = 0.50
MIN_WATCH_SECONDS = 300
DISCOVERY_SAMPLE = 140
NOVELTY_MIN_VIDEOS = 16
MAX_DOMAINS = 30
STATE_VERSION = "watchbefore.interest_state.v1"


def number(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, parsed) if not isinstance(value, bool) and math.isfinite(parsed) else 0.0


def watch_events(events: list[dict[str, Any]], now: dt.datetime) -> list[dict[str, Any]]:
    eligible = []
    for event in merge_events(events):
        if event.get("source") != "history":
            continue
        title = " ".join(str(event.get("title") or "").split())
        key = video_key(event)
        seconds = number(event.get("watched_seconds"))
        duration = number(event.get("duration_seconds"))
        if duration:
            seconds = min(seconds, duration)
        ratio = min(1.0, number(event.get("watch_ratio"))) if "watch_ratio" in event else (seconds / duration if duration else 0.0)
        if not key or not title or seconds <= 0 or (ratio < MIN_WATCH_RATIO and seconds < MIN_WATCH_SECONDS):
            continue
        watched_at = event_time(event.get("watched_at") or event.get("view_at"))
        observed_at = event_time(event.get("observed_at"))
        timestamp = watched_at or observed_at
        age_days = max(0.0, (now - timestamp).total_seconds() / 86400) if timestamp else 0.0
        if not watched_at:
            # Import time is only an upper bound. Discount it by an extra half-life.
            age_days += WATCH_HALF_LIFE_DAYS * (1 if observed_at else 2)
        eligible.append({
            "key": key,
            "title": title,
            "watched_at": timestamp,
            "actual_watch_time_known": watched_at is not None,
            "measured": bool(event.get("event_id")),
            "watched_seconds": seconds,
            "weighted_watch_seconds": seconds * max(MIN_WATCH_RATIO, ratio) * 2 ** (-age_days / WATCH_HALF_LIFE_DAYS),
            "excerpt": source_excerpt(event.get("transcript") or event.get("subtitle")),
        })

    # The history API can export a playback already recorded by the player.
    playback_times: dict[str, list[dt.datetime]] = {}
    for row in eligible:
        if row["measured"] and row["watched_at"]:
            playback_times.setdefault(row["key"], []).append(row["watched_at"])
    return [
        row for row in eligible
        if row["measured"] or not row["actual_watch_time_known"] or not any(
            abs((row["watched_at"] - measured).total_seconds()) <= 3600
            for measured in playback_times.get(row["key"], [])
        )
    ]


def load_source_transcripts(roots: tuple[Path, ...], keys: set[str]) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for root in roots:
        if not root.exists():
            continue
        paths = [root] if root.is_file() else root.rglob("*.json") if root == DEFAULT_TRANSCRIPT_ROOT else (
            path for name in ("local_extract.json", "transcript_material.json", "transcript.json")
            for path in root.rglob(name)
        )
        for path in paths:
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(row, dict):
                continue
            if row.get("video_key") and isinstance(row.get("excerpt"), str):
                key, transcript = str(row["video_key"]), row["excerpt"]
            else:
                metadata = row.get("metadata")
                if not isinstance(metadata, dict):
                    continue
                key, transcript = video_key(metadata), row.get("transcript") or row.get("segments")
            if key in keys and (excerpt := source_excerpt(transcript)) and len(excerpt) > len(transcripts.get(key, "")):
                transcripts[key] = excerpt
    return transcripts


def watched_videos(events: list[dict[str, Any]], roots: tuple[Path, ...]) -> dict[str, dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for event in events:
        row = by_key.setdefault(event["key"], {
            "title": event["title"],
            "excerpt": "",
            "watched_seconds": 0,
            "weighted_watch_seconds": 0.0,
            "watch_count": 0,
        })
        row["watched_seconds"] += event["watched_seconds"]
        row["weighted_watch_seconds"] += event["weighted_watch_seconds"]
        row["watch_count"] += 1
        if len(event["excerpt"]) > len(row["excerpt"]):
            row["excerpt"] = event["excerpt"]
    for key, excerpt in load_source_transcripts(roots, set(by_key)).items():
        if len(excerpt) > len(by_key[key]["excerpt"]):
            by_key[key]["excerpt"] = excerpt
    return by_key


def sample_videos(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = sorted(videos, key=lambda item: item["weighted_watch_seconds"], reverse=True)
    if len(ranked) <= DISCOVERY_SAMPLE:
        return ranked
    leading = ranked[:40]
    remainder = ranked[40:]
    return leading + [remainder[i * len(remainder) // (DISCOVERY_SAMPLE - 40)] for i in range(DISCOVERY_SAMPLE - 40)]


def update_matches(
    videos: dict[str, dict[str, Any]],
    state: dict[str, Any],
    options: tuple[str, str],
    timeout: int,
    save_state: Any,
) -> None:
    domains = state["domains"]
    assignments = state["assignments"]
    for key in set(assignments) - set(videos):
        del assignments[key]
    pending = []
    for key, row in videos.items():
        fingerprint = stable_sha256([row["title"], row["excerpt"]])
        previous = assignments.get(key, {})
        if (
            previous.get("source_sha256") == fingerprint and not previous.get("retry")
            and (previous.get("domain") or previous.get("domain_count") == len(domains))
        ):
            continue
        pending.append((key, row, fingerprint))

    if pending:
        print(f"Classifying {len(pending)} video topics across {len(domains)} domains.", flush=True)
    qwen_offline = False
    for start in range(0, len(pending), CLASSIFICATION_BATCH_SIZE):
        batch = pending[start : start + CLASSIFICATION_BATCH_SIZE]
        failed = qwen_offline
        semantic = [0] * len(batch)
        if not qwen_offline:
            try:
                semantic = classify_topics([row for _key, row, _fingerprint in batch], domains, options, timeout)
            except (LocalQwenError, ValueError) as exc:
                failed = True
                qwen_offline = isinstance(exc, LocalQwenError) and exc.reason_code == "local_qwen_unavailable"
                print(f"Local Qwen classification fallback: {exc}", file=sys.stderr, flush=True)
        for (key, row, fingerprint), domain in zip(batch, semantic):
            method = "local_qwen" if domain else "none"
            if not domain:
                domain, _ = keyword_match(row["title"], row["excerpt"], domains)
                if domain:
                    method = "keyword"
            assignments[key] = {
                "domain": domain, "domain_count": len(domains), "source_sha256": fingerprint,
                "method": method, "retry": failed,
            }
        save_state()


def make_profile(
    events: list[dict[str, Any]],
    eligible: list[dict[str, Any]],
    videos: dict[str, dict[str, Any]],
    state: dict[str, Any],
    now: dt.datetime,
) -> dict[str, Any]:
    assignments = state["assignments"]
    domains = []
    watched_seconds = sum(row["watched_seconds"] for row in eligible)
    for index, domain in enumerate(state["domains"], start=1):
        matched = [row for key, row in videos.items() if assignments[key]["domain"] == index]
        if len(matched) < MIN_DOMAIN_VIDEOS:
            continue
        weighted = round(sum(row["weighted_watch_seconds"] for row in matched), 3)
        domains.append({
            **domain,
            "video_count": len(matched),
            "watch_count": sum(row["watch_count"] for row in matched),
            "watched_seconds": int(sum(row["watched_seconds"] for row in matched)),
            "weighted_watch_seconds": weighted,
            "topic_interest_score": topic_interest_for_weighted_seconds(weighted),
        })
    domains.sort(key=lambda row: (-row["watched_seconds"], -row["watch_count"], row["name"]))
    classified = [key for key, row in assignments.items() if row["domain"]]
    actual_times = sum(row["actual_watch_time_known"] for row in eligible)
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "source": "watchtrace_events",
        "scored_at": now.isoformat(),
        "behavior_summary": {
            "total_events": len(events),
            "watch_later_events_excluded": sum(event.get("source") == "watch_later" for event in events),
            "eligible_events": len(eligible),
            "eligible_videos": len(videos),
            "eligible_watched_seconds": int(watched_seconds),
            "videos_with_source_transcript": sum(bool(row["excerpt"]) for row in videos.values()),
            "events_with_actual_watch_time": actual_times,
            "events_with_approximate_watch_time": len(eligible) - actual_times,
            "classified_videos": len(classified),
            "unclassified_videos": len(videos) - len(classified),
            "semantic_matches": sum(row["method"] == "local_qwen" for row in assignments.values()),
            "keyword_matches": sum(row["method"] == "keyword" for row in assignments.values()),
            "pending_qwen_retries": sum(row["retry"] for row in assignments.values()),
        },
        "interest_profile": {"status": "ready" if domains else "insufficient_watch_history", "domains": domains},
        "scoring": {
            "minimum_topic_interest": 5.0,
            "maximum_topic_interest": MAX_TOPIC_INTEREST_SCORE,
            "watch_half_life_days": WATCH_HALF_LIFE_DAYS,
            "minimum_distinct_videos_per_domain": MIN_DOMAIN_VIDEOS,
        },
    }


def default_state_path(output: Path) -> Path:
    return output.with_suffix(".interest-state.json")


def build_content_profile(
    events_path: Path,
    output: Path,
    *,
    transcript_roots: tuple[Path, ...] = (DEFAULT_TRANSCRIPT_ROOT, *DEFAULT_ARCHIVES),
    state_path: Path | None = None,
    api_base: str | None = None,
    model: str | None = None,
    timeout: int = 120,
    now: dt.datetime | None = None,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    options = qwen_options(api_base, model)
    output = output.expanduser()
    state_path = (state_path or default_state_path(output)).expanduser()
    now = now or dt.datetime.now(dt.timezone.utc)
    with file_lock(state_path.with_suffix(".lock")):
        events = load_events(events_path)
        eligible = watch_events(events, now)
        videos = watched_videos(eligible, transcript_roots)
        if len(videos) < MIN_DOMAIN_VIDEOS:
            raise ValueError(f"interest_profile_failed: fewer than {MIN_DOMAIN_VIDEOS} eligible watched videos")
        classifier = classifier_key(options, [])
        previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        had_taxonomy = (
            previous.get("schema_version") == STATE_VERSION and previous.get("classifier") == classifier
            and bool(clean_domains(previous.get("domains")))
        )
        if had_taxonomy:
            state = previous
        else:
            domains = discover_domains(sample_videos(list(videos.values())), options, timeout, [])
            if not domains:
                raise ValueError("interest_profile_failed: local Qwen returned no domains from viewing evidence")
            state = {
                "schema_version": STATE_VERSION, "classifier": classifier, "domains": domains,
                "assignments": {}, "last_discovery": [],
            }

        def save_state() -> None:
            atomic_write(state_path, json.dumps(state, ensure_ascii=False, separators=(",", ":")) + "\n")

        update_matches(videos, state, options, timeout, save_state)
        unmatched = [
            key for key, match in state["assignments"].items() if not match["domain"] and not match["retry"]
        ]
        initial_discovery_done = state.get("initialized", bool(state["last_discovery"]))
        if initial_discovery_done and len(set(unmatched) - set(state["last_discovery"])) >= NOVELTY_MIN_VIDEOS and len(state["domains"]) < MAX_DOMAINS:
            try:
                additions = discover_domains(sample_videos([videos[key] for key in unmatched]), options, timeout, state["domains"])
            except (LocalQwenError, ValueError) as exc:
                print(f"Local Qwen domain discovery will retry: {exc}", file=sys.stderr, flush=True)
            else:
                existing_names = {domain["name"].casefold() for domain in state["domains"]}
                state["domains"].extend([row for row in additions if row["name"].casefold() not in existing_names][: MAX_DOMAINS - len(state["domains"])])
                update_matches(videos, state, options, timeout, save_state)
                state["last_discovery"] = unmatched
        elif not initial_discovery_done:
            state["last_discovery"] = unmatched
        state["initialized"] = True
        save_state()
        profile = make_profile(events, eligible, videos, state, now)
        if profile["interest_profile"]["status"] != "ready":
            raise ValueError("interest_profile_failed: no topic has three eligible distinct videos")
        if backup_dir and output.exists():
            old_schema = json.loads(output.read_text(encoding="utf-8")).get("schema_version")
            if old_schema != PROFILE_SCHEMA_VERSION:
                backup_dir.mkdir(parents=True, exist_ok=True)
                backup = backup_dir / f"{output.stem}.pre-watch-events-{now:%Y%m%d-%H%M%S-%f}.yaml"
                shutil.copy2(output, backup)
        atomic_write(output, json.dumps(profile, ensure_ascii=False, indent=2) + "\n")
        return profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the interest profile from WatchTrace viewing events.")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--transcripts", nargs="+", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--qwen-api-base")
    parser.add_argument("--qwen-model")
    parser.add_argument("--qwen-timeout", type=int, default=120)
    args = parser.parse_args(argv)
    try:
        profile = build_content_profile(
            args.events,
            args.output,
            transcript_roots=tuple(path.expanduser() for path in args.transcripts) if args.transcripts else (DEFAULT_TRANSCRIPT_ROOT, *DEFAULT_ARCHIVES),
            state_path=args.state,
            api_base=args.qwen_api_base,
            model=args.qwen_model,
            timeout=args.qwen_timeout,
            backup_dir=DEFAULT_OUTPUT.parent / "backups" if args.output.expanduser() == DEFAULT_OUTPUT else None,
        )
    except (OSError, ValueError, LocalQwenError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(profile["behavior_summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
