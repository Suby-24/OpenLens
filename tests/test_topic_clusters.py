"""Verify topic filtering, embedding cache reuse, and cluster summaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from openlens.topic_clusters import (
    claim_markers,
    cluster_topic,
    distinctive_terms,
    embed_with_cache,
    format_report,
    load_topic_videos,
)

HEADER = "video_id,title,watch_count,category_label,primary_label,upper_label_status,author\n"


class TopicClusterTests(TestCase):
    def test_load_keeps_one_category_and_skips_unresolved(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "labels.csv"
            path.write_text(HEADER
                            + "b,스쿼트 자세,2,Health & Wellness,운동·피트니스,proposed,채널A\n"
                            + "a,단백질 섭취,1,Health & Wellness,,verified,\n"
                            + "c,모호한 영상,1,Health & Wellness,수면,unresolved,\n"
                            + "d,축구 하이라이트,1,Sports,축구,verified,\n", encoding="utf-8")
            videos = load_topic_videos(path, "Health & Wellness")
        self.assertEqual([v.video_id for v in videos], ["a", "b"])
        self.assertEqual(videos[0].subcategory, "미분류")
        self.assertEqual(videos[1].watch_count, 2)

    def test_cache_reuses_vectors_only_for_identical_texts(self):
        with TemporaryDirectory() as temp, patch("openlens.topic_clusters.embed_titles",
                                                 side_effect=lambda t: np.ones((len(t), 2))) as embed:
            cache = Path(temp) / "v.npz"
            embed_with_cache(["a", "b"], cache)
            embed_with_cache(["a", "b"], cache)
            self.assertEqual(embed.call_count, 1)
            embed_with_cache(["a", "c"], cache)
            self.assertEqual(embed.call_count, 2)

    def test_distinctive_terms_prefer_cluster_specific_words(self):
        tokens = [["스쿼트", "운동"], ["스쿼트", "운동"], ["단백질", "운동"], ["단백질", "운동"]]
        terms = distinctive_terms(tokens, np.array([0, 0, 1, 1]), 2)
        self.assertEqual(terms[0][0], "스쿼트")
        self.assertEqual(terms[1][0], "단백질")

    def test_cluster_summary_counts_and_representatives(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "labels.csv"
            rows = [("a", "스쿼트 자세 교정", 3), ("b", "스쿼트 무릎 통증", 1), ("c", "스쿼트 깊이", 1),
                    ("d", "단백질 섭취량", 1), ("e", "단백질 보충제", 2), ("f", "단백질 식단", 1)]
            path.write_text(HEADER + "".join(f"{v},{t},{n},Health & Wellness,운동·피트니스,proposed,\n"
                                             for v, t, n in rows), encoding="utf-8")
            videos = load_topic_videos(path, "Health & Wellness")
        matrix = np.array([[1, 0], [0.95, 0.05], [0.9, 0.1], [0, 1], [0.05, 0.95], [0.1, 0.9]])
        result = cluster_topic(videos, matrix, 2)
        self.assertEqual(sorted(c.unique_videos for c in result.clusters), [3, 3])
        self.assertEqual(sorted(c.watch_events for c in result.clusters), [4, 5])
        squat = next(c for c in result.clusters if "스쿼트" in c.terms)
        # The center is the mean (0.95, 0.05), so "b" is the closest title.
        self.assertEqual(squat.representative_titles[0], "스쿼트 무릎 통증")
        self.assertIn("k = 2", format_report("Health & Wellness", videos, {}, result))

    def test_invalid_k_is_rejected(self):
        with self.assertRaises(ValueError):
            cluster_topic([], np.zeros((0, 2)), 2)

    def test_claim_markers_find_comparisons_and_rebuttals(self):
        self.assertEqual(claim_markers("웨이트 먼저 vs 유산소 먼저"), ("비교",))
        self.assertEqual(claim_markers("복근운동 말고 코어운동"), ("대안",))
        self.assertEqual(claim_markers("광배근이 정답이 아닙니다"), ("반박",))
        self.assertEqual(claim_markers("최고의 등 운동 꿀팁"), ())
        self.assertEqual(claim_markers("후면 삼각근 운동 루틴"), ())

    def test_decomposed_hangul_titles_are_normalized(self):
        import unicodedata
        with TemporaryDirectory() as temp:
            path = Path(temp) / "labels.csv"
            title = unicodedata.normalize("NFD", "헬스 VS 맨몸운동")
            path.write_text(HEADER + f"a,{title},1,Health & Wellness,운동·피트니스,proposed,\n",
                            encoding="utf-8")
            video = load_topic_videos(path, "Health & Wellness")[0]
        self.assertEqual(video.title, "헬스 VS 맨몸운동")
        self.assertEqual(claim_markers(video.title), ("비교",))
