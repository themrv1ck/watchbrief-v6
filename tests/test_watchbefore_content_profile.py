import importlib.util
import json
import tempfile
import datetime as dt
from unittest.mock import patch
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "scripts" / "preferences" / "select_history_audio_sample.py"

import helpers  # noqa: F401
from scripts.preferences import history_sample_sources as profile
from scripts.preferences.build_content_profile import build_content_profile, watch_events
from scripts.preferences.watch_events import EVENT_SCHEMA_VERSION, store_events

sample_spec = importlib.util.spec_from_file_location("select_history_audio_sample", SAMPLE_PATH)
sample = importlib.util.module_from_spec(sample_spec)
assert sample_spec.loader is not None
sample_spec.loader.exec_module(sample)


class WatchBeforeContentProfileTest(unittest.TestCase):
    def test_incremental_profile_uses_eligible_events_without_reports(self):
        now = dt.datetime(2026, 12, 11, tzinfo=dt.timezone.utc)
        domains = [{"name": "专注训练", "description": "任务结构和专注训练", "keywords": ["心流", "任务结构"]}]

        def event(key, watched, ratio, days=0, source="history"):
            return {
                "schema_version": EVENT_SCHEMA_VERSION, "platform": "bilibili", "video_id": key,
                "title": f"心流练习 {key}", "source": source, "watched_seconds": watched,
                "watch_ratio": ratio, "duration_seconds": 800,
                "watched_at": (now - dt.timedelta(days=days)).isoformat(),
            }

        first = [event("video-a", 400, .50), event("video-b", 300, .375, days=180), event("video-c", 800, 1.0)]
        excluded = [event("low", 10, .0125), event("later", 800, 1.0, source="watch_later")]
        weighted = watch_events(first + excluded, now)
        self.assertEqual(len(weighted), 3)
        self.assertLess(weighted[1]["weighted_watch_seconds"], weighted[0]["weighted_watch_seconds"])
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            events_path = directory / "events.jsonl"
            output = directory / "seth.yaml"
            store_events(events_path, first + excluded)
            with (
                patch("scripts.preferences.build_content_profile.discover_domains", return_value=domains) as discovery,
                patch("scripts.preferences.build_content_profile.classify_topics", side_effect=lambda videos, *args: [1] * len(videos)) as classify,
            ):
                before = build_content_profile(events_path, output, now=now, transcript_roots=())
                store_events(events_path, [event("video-d", 800, 1.0)])
                after = build_content_profile(events_path, output, now=now, transcript_roots=())
            self.assertEqual([len(call.args[0]) for call in classify.call_args_list], [3, 1])
            discovery.assert_called_once()
            self.assertEqual(before["behavior_summary"]["watch_later_events_excluded"], 1)
            self.assertEqual(after["interest_profile"]["domains"][0]["video_count"], 4)

    def test_load_reports_accepts_report_cache_envelope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cached.json"
            path.write_text(json.dumps({
                "cache_version": "watchbrief_v5.report_cache.v2",
                "normalized_payload": {
                    "url": "https://www.bilibili.com/video/BV1done",
                    "topic": "效率 / 心流",
                },
            }, ensure_ascii=False), encoding="utf-8")

            reports = profile.load_reports([path])

        self.assertEqual(reports, [{
            "url": "https://www.bilibili.com/video/BV1done",
            "topic": "效率 / 心流",
            "_analysis_source": "normalized_payload",
            "_source_priority": 3,
        }])

    def test_load_reports_uses_local_extract_when_report_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local_extract.json"
            path.write_text(json.dumps({
                "metadata": {
                    "url": "https://www.bilibili.com/video/BV1done",
                },
                "qwen_extract": {
                    "main_axis": "讲解心流状态如何由任务结构和反馈形成。",
                    "important_terms": ["心流", "任务结构"],
                },
            }, ensure_ascii=False), encoding="utf-8")

            reports = profile.load_reports([path])

        self.assertEqual(reports, [{
            "url": "https://www.bilibili.com/video/BV1done",
            "topic": "讲解心流状态如何由任务结构和反馈形成。 / 心流 / 任务结构",
            "_analysis_source": "local_extract",
            "_source_priority": 2,
        }])

    def test_load_reports_prefers_normalized_payload_over_local_extract_for_same_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            extract_path = Path(tmp) / "local_extract.json"
            report_path = Path(tmp) / "normalized_payload.json"
            extract_path.write_text(json.dumps({
                "metadata": {"url": "https://www.bilibili.com/video/BV1done"},
                "qwen_extract": {
                    "main_axis": "讲解心流状态如何由任务结构和反馈形成。",
                    "important_terms": ["心流"],
                },
            }, ensure_ascii=False), encoding="utf-8")
            report_path.write_text(json.dumps({
                "url": "https://www.bilibili.com/video/BV1done",
                "topic": "效率 / 心流",
            }, ensure_ascii=False), encoding="utf-8")

            reports = profile.load_reports([extract_path, report_path])

        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["topic"], "效率 / 心流")
        self.assertEqual(reports[0]["_analysis_source"], "normalized_payload")

    def test_history_observation_aggregates_watch_time_and_watch_count_for_same_url(self):
        events = [
            {
                "schema_version": "watchbefore.event.v1",
                "source": "history",
                "url": "https://www.bilibili.com/video/BV1same",
                "watch_ratio": 0.0,
                "watched_seconds": 0,
                "duration_seconds": 600,
            },
            {
                "schema_version": "watchbefore.event.v1",
                "source": "history",
                "url": "https://www.bilibili.com/video/BV1same",
                "watch_ratio": 1.0,
                "watched_seconds": 600,
                "duration_seconds": 600,
            },
        ]

        self.assertEqual(
            profile.history_observations_by_url(events)["https://www.bilibili.com/video/BV1same"],
            {
                "watch_ratio": 1.0,
                "watched_seconds": 600,
                "duration_seconds": 600,
                "watch_count": 1,
            },
        )

    def test_audio_sample_selects_smallest_watch_time_ranked_prefix(self):
        events = [
            {
                "schema_version": "watchbefore.event.v1",
                "source": "history",
                "url": f"https://www.bilibili.com/video/BV{i}",
                "watched_seconds": seconds,
                "watch_ratio": 1.0,
                "duration_seconds": seconds,
            }
            for i, seconds in enumerate((500, 300, 150, 50), start=1)
        ]
        reports = [{"url": "https://www.bilibili.com/video/BV1", "topic": "已有正文"}]

        selected = sample.select_missing_history_sample(
            events,
            reports,
            target_watch_time_coverage=0.9,
        )

        self.assertEqual(
            [item["url"] for item in selected["selected"]],
            [
                "https://www.bilibili.com/video/BV2",
                "https://www.bilibili.com/video/BV3",
            ],
        )
        self.assertEqual(selected["projected_watch_time_coverage"], 0.95)

    def test_audio_sample_excludes_ambiguous_bangumi_season_url(self):
        events = [
            {
                "schema_version": "watchbefore.event.v1",
                "source": "history",
                "url": "https://www.bilibili.com/bangumi/play/ss44175",
                "watched_seconds": 800,
                "watch_ratio": 0.5,
                "duration_seconds": 1600,
            },
            {
                "schema_version": "watchbefore.event.v1",
                "source": "history",
                "url": "https://www.bilibili.com/video/BV1safe",
                "watched_seconds": 200,
                "watch_ratio": 1.0,
                "duration_seconds": 200,
            },
        ]

        selected = sample.select_missing_history_sample(
            events,
            [],
            target_watch_time_coverage=0.9,
        )

        self.assertEqual(
            [item["url"] for item in selected["selected"]],
            ["https://www.bilibili.com/video/BV1safe"],
        )
        self.assertEqual(selected["unsupported_missing_video_count"], 1)
        self.assertEqual(selected["unsupported_missing_watched_seconds"], 800)

    def test_audio_sample_keeps_terminal_failures_in_denominator_but_not_selection(self):
        events = [
            {
                "schema_version": "watchbefore.event.v1",
                "source": "history",
                "url": "https://www.bilibili.com/video/BV1gone",
                "watched_seconds": 800,
                "watch_ratio": 1.0,
                "duration_seconds": 800,
            },
            {
                "schema_version": "watchbefore.event.v1",
                "source": "history",
                "url": "https://www.bilibili.com/video/BV1safe",
                "watched_seconds": 200,
                "watch_ratio": 1.0,
                "duration_seconds": 200,
            },
        ]

        selected = sample.select_missing_history_sample(
            events,
            [],
            target_watch_time_coverage=0.9,
            excluded_urls={"https://www.bilibili.com/video/BV1gone"},
        )

        self.assertEqual(
            [item["url"] for item in selected["selected"]],
            ["https://www.bilibili.com/video/BV1safe"],
        )
        self.assertEqual(selected["excluded_missing_video_count"], 1)
        self.assertEqual(selected["excluded_missing_watched_seconds"], 800)
        self.assertEqual(selected["projected_watch_time_coverage"], 0.2)

    def test_load_reports_uses_completed_chunk_themes_when_reduce_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload_dir = Path(tmp) / "payloads" / "01-video"
            chunk_dir = payload_dir / "local_extract_chunks"
            chunk_dir.mkdir(parents=True)
            (payload_dir / "item_manifest.json").write_text(json.dumps({
                "item_manifest_version": "watchbrief_v5.pipeline_item.v1",
                "url": "https://www.bilibili.com/video/BV1chunk",
            }, ensure_ascii=False), encoding="utf-8")
            (chunk_dir / "chunk_001_adapted.json").write_text(json.dumps({
                "core_theme": "用人生故事讲解如何坚持长期梦想。",
                "important_terms": ["Randy Pausch", "童年梦想"],
            }, ensure_ascii=False), encoding="utf-8")

            reports = profile.load_reports([payload_dir / "item_manifest.json"])

        self.assertEqual(reports, [{
            "url": "https://www.bilibili.com/video/BV1chunk",
            "topic": "用人生故事讲解如何坚持长期梦想。 / Randy Pausch / 童年梦想",
            "_analysis_source": "chunked_local_extract",
            "_source_priority": 1,
        }])


if __name__ == "__main__":
    unittest.main()
