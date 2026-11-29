import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from openlens.compare_baseline import compare, format_report, read_examples


def fake_embed(titles: list[str]) -> np.ndarray:
    # 제목에 "축구"가 들어가면 한쪽, 아니면 다른 쪽 방향의 벡터를 준다.
    return np.asarray([[1.0, 0.0] if "축구" in title else [0.0, 1.0] for title in titles])


class CompareBaselineTests(TestCase):
    def write_training(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("video_id", "title", "category_label", "source", "label_status"))
            for i in range(6):
                writer.writerow((f"s{i}", f"축구 경기 {i}", "Sports", "personal", "verified"))
                writer.writerow((f"m{i}", f"음악 공연 {i}", "Entertainment", "personal", "verified"))
            writer.writerow(("p0", "축구 하이라이트", "Sports", "personal", "proposed"))
            writer.writerow(("e0", "축구 뉴스", "Sports", "external", "verified"))

    def test_external_rows_train_only_and_proposed_rows_are_skipped(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.csv"
            self.write_training(path)
            personal, external = read_examples(path)
        self.assertEqual(len(personal), 12)
        self.assertEqual([ex.title for ex in external], ["축구 뉴스"])

    def test_all_models_share_folds_and_report_has_no_titles(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.csv"
            self.write_training(path)
            personal, external = read_examples(path)
        scores = compare(personal, external, fake_embed, folds=3, repeats=2)
        by_name = {s.name: s for s in scores}
        self.assertEqual({len(s.macro_f1) for s in scores}, {6})
        self.assertAlmostEqual(np.mean(by_name["EmbeddingGemma + LR"].macro_f1), 1.0)
        report = format_report(scores, personal, external, folds=3, repeats=2)
        self.assertIn("Macro-F1", report)
        self.assertNotIn("축구", report)
