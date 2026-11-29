"""Compare TF-IDF baselines with the EmbeddingGemma classifier on the same folds.

평가는 확인된 개인 레이블에서만 한다. 외부 학습 영상은 각 fold의 학습 데이터에만
추가하고 평가에는 쓰지 않는다. 모든 모델이 같은 fold 분할을 공유하므로
점수 차이는 텍스트 표현(TF-IDF vs 임베딩)의 차이로 볼 수 있다.
"""

from __future__ import annotations

import argparse
import csv
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .classify import read_training_data

Embedder = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Example:
    title: str
    label: str


@dataclass(frozen=True)
class ModelScores:
    name: str
    accuracy: list[float]
    macro_f1: list[float]
    weighted_f1: list[float]
    per_class_f1: dict[str, float]


def read_examples(path: Path, *, allow_proposed_external: bool = False) -> tuple[list[Example], list[Example]]:
    """Return (personal, external) examples with titles, keeping origins separate."""
    personal_labels, external_rows = read_training_data(path, allow_proposed=allow_proposed_external)
    titles: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            titles[row["video_id"].strip()] = row["title"].strip()
    personal = [Example(titles[vid], label) for vid, label in sorted(personal_labels.items())
                if titles.get(vid)]
    external = [Example(title, label) for _, title, label in external_rows]
    return personal, external


def _logistic() -> LogisticRegression:
    # classify.py와 같은 분류기 설정을 써서 표현 방식만 다르게 비교한다.
    return LogisticRegression(max_iter=1000, class_weight="balanced")


def _tfidf_model(analyzer: str, ngram_range: tuple[int, int]):
    def fit_predict(train_titles, y_train, test_titles, *_):
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, sublinear_tf=True)
        model = _logistic().fit(vectorizer.fit_transform(train_titles), y_train)
        return model.predict(vectorizer.transform(test_titles))
    return fit_predict


def _majority(train_titles, y_train, test_titles, *_):
    model = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    return model.predict(np.zeros((len(test_titles), 1)))


def _embedding(_train_titles, y_train, _test_titles, x_train, x_test):
    return _logistic().fit(x_train, y_train).predict(x_test)


MODELS = {
    "majority (최빈 클래스)": _majority,
    "TF-IDF word 1-2gram + LR": _tfidf_model("word", (1, 2)),
    "TF-IDF char 2-4gram + LR": _tfidf_model("char_wb", (2, 4)),
    "EmbeddingGemma + LR": _embedding,
}


def compare(personal: list[Example], external: list[Example], embed: Embedder, *,
            folds: int = 5, repeats: int = 3, seed: int = 42) -> list[ModelScores]:
    """Run repeated stratified k-fold on personal labels for every model."""
    if len({ex.label for ex in personal}) < 2:
        raise ValueError("At least two personal categories are needed")
    titles = [ex.title for ex in personal] + [ex.title for ex in external]
    vectors = embed(titles)  # 한 번만 임베딩하고 모든 fold에서 재사용한다.
    personal_x, external_x = vectors[:len(personal)], vectors[len(personal):]
    y = np.asarray([ex.label for ex in personal])
    personal_titles = np.asarray([ex.title for ex in personal], dtype=object)
    external_titles = [ex.title for ex in external]
    external_y = [ex.label for ex in external]
    labels = sorted(set(y))

    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    results = {name: {"acc": [], "macro": [], "weighted": [], "oof": [np.empty(len(y), dtype=object)
                                                                      for _ in range(repeats)]}
               for name in MODELS}
    with warnings.catch_warnings():
        # 개인 데이터에서 아주 작은 카테고리는 fold 수보다 적을 수 있다.
        warnings.filterwarnings("ignore", message="The least populated class")
        for split_index, (train, test) in enumerate(splitter.split(personal_x, y)):
            train_titles = list(personal_titles[train]) + external_titles
            y_train = list(y[train]) + external_y
            x_train = np.concatenate((personal_x[train], external_x)) if external else personal_x[train]
            for name, fit_predict in MODELS.items():
                predicted = fit_predict(train_titles, y_train, list(personal_titles[test]),
                                        x_train, personal_x[test])
                record = results[name]
                record["acc"].append(accuracy_score(y[test], predicted))
                record["macro"].append(f1_score(y[test], predicted, labels=labels,
                                                average="macro", zero_division=0))
                record["weighted"].append(f1_score(y[test], predicted, labels=labels,
                                                   average="weighted", zero_division=0))
                record["oof"][split_index // folds][test] = predicted

    scores = []
    for name, record in results.items():
        # 카테고리별 F1은 반복마다 전체 out-of-fold 예측으로 계산한 뒤 평균한다.
        per_class = np.mean([f1_score(y, oof, labels=labels, average=None, zero_division=0)
                             for oof in record["oof"]], axis=0)
        scores.append(ModelScores(name, record["acc"], record["macro"], record["weighted"],
                                  dict(zip(labels, map(float, per_class)))))
    return scores


def format_report(scores: list[ModelScores], personal: list[Example], external: list[Example],
                  *, folds: int, repeats: int) -> str:
    """Render a Markdown summary that contains aggregate numbers only, no titles."""
    support: dict[str, int] = {}
    for ex in personal:
        support[ex.label] = support.get(ex.label, 0) + 1
    lines = [
        "# 상위 카테고리 분류: 기준 모델 vs 임베딩 모델",
        "",
        f"- 평가: 확인된 개인 레이블 {len(personal)}개, {folds}-fold × {repeats}회 반복 (층화 분할)",
        f"- 학습 시 추가: 확인된 외부 영상 {len(external)}개 (평가에는 사용하지 않음)",
        "- 분류기: Logistic Regression(class_weight=balanced) 동일, 텍스트 표현만 다름",
        "",
        "| 모델 | Macro-F1 | Weighted-F1 | Accuracy |",
        "|---|---|---|---|",
    ]
    for s in scores:
        lines.append(f"| {s.name} | {np.mean(s.macro_f1):.3f} ± {np.std(s.macro_f1):.3f} "
                     f"| {np.mean(s.weighted_f1):.3f} ± {np.std(s.weighted_f1):.3f} "
                     f"| {np.mean(s.accuracy):.3f} ± {np.std(s.accuracy):.3f} |")
    embedding = next((s for s in scores if s.name.startswith("EmbeddingGemma")), None)
    baselines = [s for s in scores if s.name.startswith("TF-IDF")]
    if embedding and baselines:
        best = max(baselines, key=lambda s: np.mean(s.macro_f1))
        wins = sum(e > b for e, b in zip(embedding.macro_f1, best.macro_f1))
        lines += ["", f"임베딩 모델이 가장 좋은 기준 모델({best.name})보다 Macro-F1이 높았던 fold: "
                      f"{wins}/{len(best.macro_f1)}"]
    labels = sorted(support, key=lambda label: -support[label])
    lines += ["", "## 카테고리별 F1", "",
              "| 카테고리 | 개인 표본 | " + " | ".join(s.name for s in scores if not s.name.startswith("majority")) + " |",
              "|---|---|" + "---|" * sum(not s.name.startswith("majority") for s in scores)]
    for label in labels:
        cells = [f"{s.per_class_f1[label]:.2f}" for s in scores if not s.name.startswith("majority")]
        lines.append(f"| {label} | {support[label]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare TF-IDF baselines with EmbeddingGemma")
    parser.add_argument("training_data", type=Path,
                        help="Combined training CSV with source and label_status columns")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-external", action="store_true", help="Train on personal labels only")
    parser.add_argument("--allow-proposed-external", action="store_true")
    parser.add_argument("--report", type=Path, help="Optional Markdown output path")
    args = parser.parse_args()
    if args.folds < 2 or args.repeats < 1:
        parser.error("--folds must be >= 2 and --repeats >= 1")
    try:
        personal, external = read_examples(args.training_data,
                                           allow_proposed_external=args.allow_proposed_external)
        if args.no_external:
            external = []
        from .cluster import embed_titles
        scores = compare(personal, external, embed_titles, folds=args.folds, repeats=args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
    report = format_report(scores, personal, external, folds=args.folds, repeats=args.repeats)
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
        print(f"보고서: {args.report}")


if __name__ == "__main__":
    main()
