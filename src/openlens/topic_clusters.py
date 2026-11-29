"""Cluster the videos of one upper category to look for recurring points of discussion.

This is the first step toward argument (논점) clusters: group titles inside a single
topic, show representative titles and distinctive words, and leave naming to the user.
Clusters describe which content groups were consumed, not what the viewer believes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .cluster import embed_titles

TOKEN_PATTERN = re.compile(r"[0-9A-Za-z가-힣]{2,}")
REPRESENTATIVES = 6

# Title phrasings that usually carry a claim or a comparison rather than plain tips.
# "최고의/최적의" is left out: in this data it is mostly promotional wording.
CLAIM_MARKERS = {
    "비교": r"\bvs\.?\b|차이|비교|뭐가\s*(더|좋)|어떤\s*게",
    "대안": r"말고|대신",
    "금지": r"하지\s*마|하면\s*안\s*(되|돼)|피해야|금지",
    "당위": r"꼭\s*해야|해야\s*(하는|되는|할)\s*이유|무조건|반드시",
    "무용론": r"필요\s*(없|X)|소용\s*없|효과\s*없|의미\s*없|쓸모\s*없",
    "반박": r"오해|착각|진실|사실은|거짓|속지|틀린|틀렸|잘못된|헛짓|낭비|망치|최악|정답",
    "실수": r"실수",
}
_CLAIM_PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in CLAIM_MARKERS.items()}


def claim_markers(title: str) -> tuple[str, ...]:
    """Names of claim-like phrasings found in a title; empty for plain titles."""
    return tuple(name for name, pattern in _CLAIM_PATTERNS.items() if pattern.search(title))
DISTINCT_TERMS = 8


@dataclass(frozen=True)
class TopicVideo:
    video_id: str
    title: str
    subcategory: str
    label_status: str
    channel: str
    watch_count: int


@dataclass(frozen=True)
class TopicCluster:
    cluster_id: int
    unique_videos: int
    watch_events: int
    subcategories: tuple[tuple[str, int], ...]
    channels: tuple[tuple[str, int], ...]
    terms: tuple[str, ...]
    representative_titles: tuple[str, ...]


@dataclass(frozen=True)
class TopicClustering:
    k: int
    silhouette: float
    assignments: tuple[int, ...]
    distances: tuple[float, ...]
    clusters: tuple[TopicCluster, ...]


def load_topic_videos(labels_csv: Path, category: str) -> list[TopicVideo]:
    """Read one category from the assisted label table, skipping unresolved upper labels."""
    videos = []
    with labels_csv.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row.get("category_label") != category or row.get("upper_label_status") == "unresolved":
                continue
            # Some Takeout titles are stored as decomposed Hangul (NFD); compose them.
            title = unicodedata.normalize("NFC", row.get("title") or "").strip()
            if not title:
                continue
            videos.append(TopicVideo(
                video_id=row["video_id"],
                title=title,
                subcategory=(row.get("primary_label") or "").strip() or "미분류",
                label_status=row.get("upper_label_status", ""),
                channel=(row.get("author") or "").strip(),
                watch_count=int(row.get("watch_count") or 1),
            ))
    videos.sort(key=lambda video: video.video_id)
    return videos


def embed_with_cache(texts: list[str], cache_path: Path | None) -> np.ndarray:
    """Reuse saved vectors when the exact same texts were embedded before."""
    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if str(cached["digest"]) == digest:
            return cached["vectors"]
    vectors = embed_titles(texts)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, digest=digest, vectors=vectors)
    return vectors


def silhouette_by_k(matrix: np.ndarray, k_values: range) -> dict[int, float]:
    """Cosine silhouette for each candidate k; higher means better-separated groups."""
    scores = {}
    for k in k_values:
        if not 2 <= k < len(matrix):
            continue
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(matrix)
        scores[k] = float(silhouette_score(matrix, labels, metric="cosine"))
    return scores


def tokenize(title: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(title)]


def distinctive_terms(token_lists: list[list[str]], labels: np.ndarray, k: int,
                      top: int = DISTINCT_TERMS) -> list[tuple[str, ...]]:
    """Class-based TF-IDF: words frequent in one cluster but rare across clusters."""
    per_cluster = [Counter() for _ in range(k)]
    for tokens, label in zip(token_lists, labels):
        # Count a word once per title so one repetitive title cannot dominate.
        per_cluster[label].update(set(tokens))
    spread = Counter(word for counter in per_cluster for word in counter)
    result = []
    for counter in per_cluster:
        total = sum(counter.values()) or 1
        scored = {word: (n / total) * np.log(1 + k / spread[word])
                  for word, n in counter.items() if n >= 2}
        result.append(tuple(sorted(scored, key=lambda word: (-scored[word], word))[:top]))
    return result


def build_texts(videos: list[TopicVideo], mode: str,
                metadata: dict[str, dict] | None = None) -> list[str]:
    """Text to embed per video; videos without a usable description fall back to the title."""
    if mode == "title":
        return [video.title for video in videos]
    if mode != "title+description":
        raise ValueError(f"Unknown text mode: {mode}")
    from .youtube_metadata import boilerplate_lines, clean_description

    metadata = metadata or {}
    descriptions = [metadata.get(video.video_id, {}).get("description", "") for video in videos]
    drop = boilerplate_lines(descriptions)
    texts = []
    for video, raw in zip(videos, descriptions):
        description = clean_description(raw, drop=drop)
        texts.append(f"{video.title}\n{description}" if description else video.title)
    return texts


def cluster_topic(videos: list[TopicVideo], matrix: np.ndarray, k: int,
                  texts: list[str] | None = None) -> TopicClustering:
    if len(videos) != len(matrix):
        raise ValueError("Each video needs exactly one vector")
    if not 2 <= k < len(videos):
        raise ValueError("k must be at least 2 and smaller than the number of videos")

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(matrix)
    distances = model.transform(matrix)
    texts = texts or [video.title for video in videos]
    terms = distinctive_terms([tokenize(text) for text in texts], labels, k)

    clusters = []
    for cluster_id in range(k):
        members = [i for i, label in enumerate(labels) if label == cluster_id]
        nearest = sorted(members, key=lambda i: distances[i, cluster_id])[:REPRESENTATIVES]
        subcategories = Counter(videos[i].subcategory for i in members)
        channels = Counter(videos[i].channel for i in members if videos[i].channel)
        clusters.append(TopicCluster(
            cluster_id=cluster_id,
            unique_videos=len(members),
            watch_events=sum(videos[i].watch_count for i in members),
            subcategories=tuple(subcategories.most_common(3)),
            channels=tuple(channels.most_common(3)),
            terms=terms[cluster_id],
            representative_titles=tuple(videos[i].title for i in nearest),
        ))
    clusters.sort(key=lambda cluster: -cluster.unique_videos)
    return TopicClustering(
        k=k,
        silhouette=float(silhouette_score(matrix, labels, metric="cosine")),
        assignments=tuple(int(label) for label in labels),
        distances=tuple(float(distances[i, label]) for i, label in enumerate(labels)),
        clusters=tuple(clusters),
    )


def write_assignments(path: Path, videos: list[TopicVideo], result: TopicClustering) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cluster_id", "distance_to_center", "video_id", "title", "subcategory",
                         "label_status", "channel", "watch_count", "claim_markers", "cluster_name"])
        rows = sorted(zip(result.assignments, result.distances, videos), key=lambda r: (r[0], r[1]))
        for cluster_id, distance, video in rows:
            writer.writerow([cluster_id, f"{distance:.4f}", video.video_id, video.title,
                             video.subcategory, video.label_status, video.channel,
                             video.watch_count, "|".join(claim_markers(video.title)), ""])


def format_report(category: str, videos: list[TopicVideo], scores: dict[int, float],
                  result: TopicClustering, mode: str = "title", described: int = 0) -> str:
    def counts(pairs):
        return ", ".join(f"{name} {n}" for name, n in pairs) or "—"

    verified = sum(video.label_status == "verified" for video in videos)
    basis = "제목" if mode == "title" else "제목+설명"
    if videos and all(claim_markers(video.title) for video in videos):
        basis += ", 주장형 제목만"
    lines = [f"# {category} 논점 클러스터 ({basis} 기준)", "",
             f"- 영상 {len(videos):,}개 (검토된 레이블 {verified:,}개, 나머지는 자동 제안)",
             f"- 시청 {sum(video.watch_count for video in videos):,}회",
             f"- k = {result.k}, 실루엣 점수 {result.silhouette:.3f}"]
    if mode != "title":
        lines.append(f"- 설명이 붙은 영상 {described:,}개, 나머지는 제목만 사용")
    if scores:
        lines.append("- k별 실루엣: " + ", ".join(f"{k}={s:.3f}" for k, s in scores.items()))
    for cluster in result.clusters:
        lines += ["", f"## 클러스터 {cluster.cluster_id} · 영상 {cluster.unique_videos}개 · "
                      f"시청 {cluster.watch_events}회",
                  f"- 특징 단어: {', '.join(cluster.terms) or '—'}",
                  f"- 하위 카테고리: {counts(cluster.subcategories)}",
                  f"- 주요 채널: {counts(cluster.channels)}"]
        lines += [f"  - {title}" + (f" [{', '.join(claim_markers(title))}]" if claim_markers(title) else "")
                  for title in cluster.representative_titles]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster one topic's videos into discussion groups")
    parser.add_argument("labels", type=Path, help="all-videos-assisted.csv")
    parser.add_argument("--category", default="Health & Wellness")
    parser.add_argument("--k", type=int, help="Number of clusters (default: best silhouette)")
    parser.add_argument("--k-min", type=int, default=4)
    parser.add_argument("--k-max", type=int, default=12)
    parser.add_argument("--text", choices=("title", "title+description"), default="title")
    parser.add_argument("--metadata", type=Path, default=Path("data/records/youtube-metadata.jsonl"))
    parser.add_argument("--claims-only", action="store_true",
                        help="Keep only titles phrased as a claim or comparison")
    parser.add_argument("--output-dir", type=Path, default=Path("data/clusters/topics"))
    args = parser.parse_args()

    videos = load_topic_videos(args.labels, args.category)
    if args.claims_only:
        videos = [video for video in videos if claim_markers(video.title)]
    if len(videos) < 10:
        parser.error(f"'{args.category}' has only {len(videos)} usable videos")

    slug = re.sub(r"[^0-9a-z]+", "-", args.category.lower()).strip("-")
    metadata = None
    if args.text != "title":
        from .youtube_metadata import load_cache

        metadata = load_cache(args.metadata)
        if not metadata:
            parser.error(f"No metadata at {args.metadata}; run openlens.youtube_metadata first")
    texts = build_texts(videos, args.text, metadata)
    described = sum(text != video.title for text, video in zip(texts, videos))
    tag = ("title" if args.text == "title" else "title-desc") + ("-claims" if args.claims_only else "")
    matrix = embed_with_cache(texts, args.output_dir / f"{slug}-{tag}-vectors.npz")
    scores = silhouette_by_k(matrix, range(args.k_min, args.k_max + 1))
    k = args.k or max(scores, key=scores.get)
    try:
        result = cluster_topic(videos, matrix, k, texts)
    except ValueError as exc:
        parser.error(str(exc))

    stem = args.output_dir / f"{slug}-{tag}-k{k}"
    write_assignments(stem.with_suffix(".csv"), videos, result)
    report = format_report(args.category, videos, scores, result, args.text, described)
    stem.with_suffix(".md").write_text(report, encoding="utf-8")
    print(report)
    print(f"결과: {stem.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
