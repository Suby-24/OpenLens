"""Verify batching, caching of unavailable videos, key loading, and description cleanup."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from openlens.topic_clusters import TopicVideo, build_texts
from openlens.youtube_metadata import boilerplate_lines, clean_description, fetch_metadata, read_api_key


def fake_request(ids, key):
    # Pretend every ID except "gone" exists.
    return {"items": [{"id": i, "snippet": {"title": f"t{i}", "description": f"d{i}"}}
                      for i in ids if i != "gone"]}


class YouTubeMetadataTests(TestCase):
    def test_batches_and_cache_prevent_repeat_calls(self):
        ids = [f"v{i}" for i in range(120)] + ["gone"]
        with TemporaryDirectory() as temp:
            cache = Path(temp) / "meta.jsonl"
            metadata, calls = fetch_metadata(ids, "k", cache, request=fake_request)
            self.assertEqual(calls, 3)  # 121 IDs in batches of 50
            self.assertFalse(metadata["gone"]["available"])
            self.assertEqual(metadata["v7"]["description"], "dv7")
            _, again = fetch_metadata(ids, "k", cache, request=fake_request)
            self.assertEqual(again, 0)

    def test_key_from_env_file(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            env = Path(temp) / ".env"
            env.write_text("OTHER=1\nYOUTUBE_API_KEY='abc'\n", encoding="utf-8")
            self.assertEqual(read_api_key(env), "abc")
            env.write_text("OTHER=1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_api_key(env)

    def test_clean_description_drops_links_and_hashtags(self):
        text = "스쿼트 무릎 통증 원인을 설명합니다.\nhttps://example.org\n#헬스 #운동\n문의: a"
        self.assertEqual(clean_description(text), "스쿼트 무릎 통증 원인을 설명합니다. 문의: a")

    def test_texts_fall_back_to_title(self):
        videos = [TopicVideo("a", "제목A", "s", "proposed", "", 1),
                  TopicVideo("b", "제목B", "s", "proposed", "", 1)]
        texts = build_texts(videos, "title+description", {"a": {"description": "설명 문장입니다"}})
        self.assertEqual(texts, ["제목A\n설명 문장입니다", "제목B"])

    def test_repeated_lines_are_removed_as_boilerplate(self):
        sponsor = "추천인 코드 입력 시 할인"
        descriptions = [f"영상 {i}의 내용 설명\n{sponsor}" for i in range(3)]
        drop = boilerplate_lines(descriptions)
        self.assertEqual(drop, {sponsor})
        self.assertEqual(clean_description(descriptions[0], drop=drop), "영상 0의 내용 설명")
