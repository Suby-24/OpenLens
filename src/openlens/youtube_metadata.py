"""Fetch public video metadata (description, tags, category) with the YouTube Data API.

Only `videos.list` is used: 1 quota unit per 50 videos. Every answered ID is cached
locally, including deleted or private videos, so re-running never spends quota twice.
The API key is read from the environment or a local .env file and sent as a header.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
import urllib.parse
import urllib.request
from pathlib import Path

API_URL = "https://www.googleapis.com/youtube/v3/videos"
BATCH = 50
DEFAULT_CACHE = Path("data/records/youtube-metadata.jsonl")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")


def read_api_key(env_file: Path = Path(".env")) -> str:
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "YOUTUBE_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise ValueError("YOUTUBE_API_KEY is not set in the environment or .env")
    return key


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return {record["video_id"]: record for record in map(json.loads, file) if record}


def _request(ids: list[str], key: str) -> dict:
    query = urllib.parse.urlencode({"part": "snippet", "id": ",".join(ids), "maxResults": BATCH})
    request = urllib.request.Request(f"{API_URL}?{query}", headers={"X-Goog-Api-Key": key})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_metadata(video_ids: list[str], key: str, cache_path: Path = DEFAULT_CACHE,
                   request=_request) -> tuple[dict[str, dict], int]:
    """Return metadata for every ID and the number of API calls (quota units) spent."""
    cache = load_cache(cache_path)
    missing = [video_id for video_id in dict.fromkeys(video_ids) if video_id not in cache]
    calls = 0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as file:
        for start in range(0, len(missing), BATCH):
            batch = missing[start:start + BATCH]
            found = {item["id"]: item["snippet"] for item in _items(request(batch, key))}
            calls += 1
            for video_id in batch:
                snippet = found.get(video_id)
                record = {"video_id": video_id, "available": snippet is not None}
                if snippet:
                    record.update(
                        title=snippet.get("title", ""),
                        description=snippet.get("description", ""),
                        tags=snippet.get("tags", []),
                        category_id=snippet.get("categoryId", ""),
                        channel=snippet.get("channelTitle", ""),
                        channel_id=snippet.get("channelId", ""),
                        language=snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage", ""),
                    )
                cache[video_id] = record
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
    return {video_id: cache[video_id] for video_id in video_ids}, calls


def _items(response: dict) -> list[dict]:
    return response.get("items", [])


def description_lines(text: str) -> list[str]:
    """Drop links, hashtag-only and very short lines."""
    kept = []
    for line in text.splitlines():
        line = URL_PATTERN.sub("", line).strip()
        words = line.split()
        if len(line) < 4 or (words and all(word.startswith("#") for word in words)):
            continue
        kept.append(line)
    return kept


def boilerplate_lines(descriptions: list[str], min_videos: int = 3) -> set[str]:
    """Lines repeated across several videos: sponsor codes, contact info, channel intros."""
    counts = Counter(line for text in descriptions for line in set(description_lines(text)))
    return {line for line, n in counts.items() if n >= min_videos}


def clean_description(text: str, limit: int = 400, drop: set[str] = frozenset()) -> str:
    """Keep the opening prose after removing links, hashtags and repeated boilerplate."""
    return " ".join(line for line in description_lines(text) if line not in drop)[:limit].strip()


def main() -> None:
    from .topic_clusters import load_topic_videos

    parser = argparse.ArgumentParser(description="Fetch YouTube descriptions for one category")
    parser.add_argument("labels", type=Path, help="all-videos-assisted.csv")
    parser.add_argument("--category", default="Health & Wellness")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()

    try:
        key = read_api_key()
    except ValueError as exc:
        parser.error(str(exc))
    ids = [video.video_id for video in load_topic_videos(args.labels, args.category)]
    metadata, calls = fetch_metadata(ids, key, args.cache)
    available = [m for m in metadata.values() if m["available"]]
    drop = boilerplate_lines([m.get("description", "") for m in available])
    with_text = sum(bool(clean_description(m.get("description", ""), drop=drop)) for m in available)
    print(f"대상 영상: {len(ids):,}개 / 이번 API 호출: {calls}회 (할당량 {calls}유닛)")
    print(f"조회 가능: {len(available):,}개 / 삭제·비공개: {len(ids) - len(available):,}개")
    print(f"정리 후 설명이 남은 영상: {with_text:,}개")
    print(f"저장: {args.cache}")


if __name__ == "__main__":
    main()
