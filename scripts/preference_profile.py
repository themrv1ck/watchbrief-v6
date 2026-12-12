#!/usr/bin/env python3
"""Load the WatchTrace profile and match original video titles and transcripts."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

try:
    from .preferences.interest_topics import classify_topics, clean_domains, keyword_match, qwen_options, source_excerpt
    from .preferences.watch_events import event_time
    from .scoring import round_score
except ImportError:  # pragma: no cover - direct script execution
    from preferences.interest_topics import classify_topics, clean_domains, keyword_match, qwen_options, source_excerpt
    from preferences.watch_events import event_time
    from scoring import round_score

PROFILE_SCHEMA_VERSION = "watchbefore.profile.v3"
PERSONAL_RELEVANCE_BASIS = "watchtrace_events"
NEUTRAL_TOPIC_INTEREST_SCORE = 5.0
MAX_TOPIC_INTEREST_SCORE = 8.5
WATCH_HALF_LIFE_DAYS = 90
INTEREST_SCORE_SCALE_HOURS = 6
MIN_DOMAIN_VIDEOS = 3


def topic_interest_for_weighted_seconds(seconds: float) -> float:
    hours = max(0.0, seconds) / 3600
    fraction = hours / (hours + INTEREST_SCORE_SCALE_HOURS)
    return round_score(NEUTRAL_TOPIC_INTEREST_SCORE + (MAX_TOPIC_INTEREST_SCORE - NEUTRAL_TOPIC_INTEREST_SCORE) * fraction)


def load_preference_profile(profile_path: Path) -> dict[str, Any]:
    path = profile_path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"preference profile not found: {path}")
    content = path.read_bytes()
    try:
        parsed = json.loads(content)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"preference profile must use the canonical {PROFILE_SCHEMA_VERSION} JSON/YAML encoding") from exc
    if not isinstance(parsed, dict):
        raise ValueError("preference profile must be an object")
    if parsed.get("schema_version") != PROFILE_SCHEMA_VERSION:
        raise ValueError(f"unsupported preference profile schema: {parsed.get('schema_version') or '<missing>'}; expected {PROFILE_SCHEMA_VERSION}")
    raw = parsed.get("interest_profile")
    domains = clean_domains(raw.get("domains")) if isinstance(raw, dict) else []
    if (
        parsed.get("source") != PERSONAL_RELEVANCE_BASIS or not event_time(parsed.get("scored_at"))
        or not domains or raw.get("status") != "ready" or len(domains) != len(raw["domains"])
    ):
        raise ValueError(f"preference profile has no verified viewing domains: {path}")
    for domain in domains:
        watched = domain.get("weighted_watch_seconds")
        count = domain.get("video_count")
        if (
            type(watched) not in (float, int) or not math.isfinite(watched) or watched < 0
            or type(count) is not int or count < MIN_DOMAIN_VIDEOS
            or domain.get("topic_interest_score") != topic_interest_for_weighted_seconds(watched)
        ):
            raise ValueError(f"invalid viewing evidence for preference domain: {domain['name']}")
    return {
        "path": str(path),
        "schema_version": PROFILE_SCHEMA_VERSION,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "scored_at": parsed["scored_at"],
        "behavior_summary": parsed.get("behavior_summary", {}),
        "interest_profile": {"status": "ready", "domains": domains},
    }


def build_personal_relevance(
    video: dict[str, Any],
    profile: dict[str, Any],
    *,
    transcript: Any = None,
    qwen_api_base: str | None = None,
    qwen_model: str | None = None,
    qwen_timeout: int = 12,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    interest = profile.get("interest_profile", {})
    domains = clean_domains(interest.get("domains"))
    title = " ".join(str(video.get("title") or "").split())
    excerpt = source_excerpt(transcript)
    method = "none"
    score = NEUTRAL_TOPIC_INTEREST_SCORE

    if interest.get("status") != "ready" or not domains:
        status = "insufficient_profile"
        level = "insufficient_interest_profile"
        summary = "观看记录尚未积累出可用的兴趣领域。"
        evidence = ["当前没有足够的观看行为证据。"]
    else:
        try:
            from .analyzer.local_extract import LocalQwenError
        except ImportError:  # pragma: no cover - direct script execution
            from analyzer.local_extract import LocalQwenError

        semantic_evidence = "本地 Qwen 没有找到明确匹配"
        index = 0
        if title or excerpt:
            try:
                options = qwen_options(qwen_api_base, qwen_model)
                index = classify_topics([{"title": title, "excerpt": excerpt}], domains, options, qwen_timeout)[0]
            except (LocalQwenError, ValueError) as exc:
                semantic_evidence = f"本地 Qwen 匹配未成功（{getattr(exc, 'reason_code', 'invalid_match')}）"
        if index:
            method = "local_qwen"
            evidence = [f"本地 Qwen 根据{'标题和原始转写' if excerpt else '原始标题'}匹配到该领域。"]
        else:
            index, terms = keyword_match(title, excerpt, domains)
            method = "keyword" if index else "none"
            evidence = [
                f"{semantic_evidence}，关键词命中{'、'.join(terms[:3])}。"
                if index else f"{semantic_evidence}，也没有命中领域关键词。"
            ]

        if index:
            domain = domains[index - 1]
            status = "matched"
            level = "interest_domain_match"
            scored_at = event_time(profile.get("scored_at"))
            current = now or dt.datetime.now(dt.timezone.utc)
            days = max(0.0, (current - scored_at).total_seconds() / 86400) if scored_at else 0.0
            weight = float(domain["weighted_watch_seconds"]) * 2 ** (-days / WATCH_HALF_LIFE_DAYS)
            score = topic_interest_for_weighted_seconds(weight)
            summary = f"话题命中「{domain['name']}」，该领域有 {domain['video_count']} 部符合条件的历史观看视频。"
            evidence.append(f"该领域累计观看 {domain['watched_seconds'] / 3600:.2f} 小时，折算为 {weight / 3600:.2f} 加权小时。")
        else:
            status = "no_match"
            level = "no_interest_domain_match"
            summary = "当前视频未命中观看画像中的兴趣领域，话题兴趣按中性分计算。"

    return {
        "status": status,
        "basis": PERSONAL_RELEVANCE_BASIS,
        "match_level": level,
        "match_method": method,
        "topic_interest_score": score,
        "summary": summary,
        "evidence": evidence,
        "caveat": "画像基于实际观看记录和视频主题，排除稍后再看和作者级推断。",
        "profile_schema_version": PROFILE_SCHEMA_VERSION,
        "profile_sha256": str(profile.get("sha256") or ""),
    }
