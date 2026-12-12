from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import helpers  # noqa: F401
from scripts.preference_profile import build_personal_relevance, load_preference_profile, topic_interest_for_weighted_seconds


def ready_profile():
    return {
        "schema_version": "watchbefore.profile.v3",
        "source": "watchtrace_events",
        "sha256": "a" * 64,
        "scored_at": "2099-01-01T00:00:00+00:00",
        "behavior_summary": {},
        "interest_profile": {
            "status": "ready",
            "domains": [{
                "name": "个人效率",
                "description": "心流、任务结构和工作流",
                "keywords": ["flow", "心流", "任务设计"],
                "video_count": 3,
                "watched_seconds": 32000,
                "weighted_watch_seconds": 21600,
                "topic_interest_score": 6.8,
            }],
        },
    }


class PreferenceProfileTest(unittest.TestCase):
    def test_load_profile_accepts_verified_viewing_domains(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "seth.yaml"
            path.write_text(json.dumps(ready_profile()), encoding="utf-8")
            loaded = load_preference_profile(path)
        self.assertEqual(loaded["schema_version"], "watchbefore.profile.v3")
        self.assertEqual(loaded["interest_profile"]["domains"][0]["topic_interest_score"], 6.8)

    def test_load_profile_rejects_legacy_report_profile(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "seth.yaml"
            path.write_text('{"schema_version":"watchbefore.profile.v2"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected watchbefore.profile.v3"):
                load_preference_profile(path)

    @patch("scripts.preference_profile.classify_topics", return_value=[1])
    def test_semantic_match_uses_title_and_transcript(self, model):
        video = {"title": "写作经验", "channel": "测试频道", "topic": "报告生成的话题", "replacement_score": 9}
        result = build_personal_relevance(video, ready_profile(), transcript=[{"text": "把写作任务拆小并保持即时反馈。"}])
        self.assertEqual(result["match_method"], "local_qwen")
        self.assertEqual(result["topic_interest_score"], 6.8)
        self.assertEqual(model.call_args.args[0], [{"title": "写作经验", "excerpt": "把写作任务拆小并保持即时反馈。"}])

    @patch("scripts.preference_profile.classify_topics", return_value=[0])
    def test_keyword_fallback_uses_word_boundaries_and_ignores_author(self, _model):
        self.assertEqual(build_personal_relevance({"title": "flow训练"}, ready_profile())["match_method"], "keyword")
        result = build_personal_relevance({"title": "workflow", "author": "flow", "topic": "心流"}, ready_profile())
        self.assertEqual(result["match_method"], "none")
        self.assertEqual(result["topic_interest_score"], 5.0)

    def test_continuous_interest_score_increases_with_evidence(self):
        scores = [topic_interest_for_weighted_seconds(seconds) for seconds in (0, 3600, 10800, 21600, 72000)]
        self.assertEqual(scores, sorted(set(scores)))
        self.assertEqual(scores[0], 5.0)
        self.assertLessEqual(scores[-1], 8.5)
