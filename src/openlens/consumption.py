"""Aggregate personal watch events for the offline consumption dashboard."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo


TOP_CHANNELS = 8
TOP_REPEATS = 5


def source_metrics(counter: Counter, channels: dict[str, tuple[str, str]], titles: dict[str, str]) -> dict:
    """Channel concentration and repeat viewing for one set of video → watch counts.

    집중도는 채널이 확인된 시청만으로 계산하고, 연결률(coverage)을 함께 남긴다.
    effective_channels는 1/Σp²(허핀달 지수의 역수)로, 시청이 고르게 퍼진 채널이 몇 개인 것과
    같은지를 뜻한다.
    """
    watches = sum(counter.values())
    by_channel: dict[str, list] = {}
    for video_id, count in counter.items():
        if video_id in channels:
            channel_id, name = channels[video_id]
            entry = by_channel.setdefault(channel_id, [name, 0, 0])
            entry[1] += count
            entry[2] += 1
    known = sum(entry[1] for entry in by_channel.values())
    ranked = sorted(by_channel.values(), key=lambda entry: (-entry[1], entry[0]))
    shares = [entry[1] / known for entry in ranked] if known else []
    half, running = 0, 0.0
    for share in shares:
        half += 1
        running += share
        if running >= 0.5:
            break
    repeated = [(video_id, count) for video_id, count in counter.items() if count > 1]
    repeated.sort(key=lambda item: (-item[1], titles.get(item[0], "")))
    return {
        "watches": watches,
        "known_watches": known,
        "channels": len(ranked),
        "top1_share": shares[0] if shares else 0.0,
        "top5_share": sum(shares[:5]),
        "effective_channels": 1 / sum(share * share for share in shares) if shares else 0.0,
        "channels_for_half": half,
        "top_channels": [{"name": name, "watches": n, "unique": u} for name, n, u in ranked[:TOP_CHANNELS]],
        "repeat_watches": watches - len(counter),
        "repeated_videos": len(repeated),
        "top_repeats": [{"title": titles.get(video_id, video_id), "watches": count,
                         "channel": channels.get(video_id, ("", ""))[1]}
                        for video_id, count in repeated[:TOP_REPEATS]],
    }


def build_consumption(directory: dict, records: Path, timezone_name: str = "Asia/Dubai",
                      channels: dict[str, tuple[str, str]] | None = None) -> dict:
    """Count distinct timestamped events and unique videos, globally and by month."""
    zone = ZoneInfo(timezone_name)
    assignments = {v["video_id"]: (parent, child)
                   for parent, children in directory.items()
                   for child, videos in children.items() for v in videos}
    counts = defaultdict(Counter)
    seen = set()
    titles: dict[str, str] = {}
    with records.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"video_id", "watched_at"} <= set(reader.fieldnames or []):
            raise ValueError("Watch records need video_id and watched_at columns")
        for line, row in enumerate(reader, 2):
            video_id = row["video_id"].strip()
            stamp = datetime.fromisoformat(row["watched_at"].replace("Z", "+00:00"))
            if not video_id or stamp.tzinfo is None:
                raise ValueError(f"Invalid video ID or timezone at watch-record line {line}")
            # Duplicate exports must not inflate consumption counts.
            key = (video_id, stamp.astimezone(timezone.utc))
            if key in seen:
                continue
            seen.add(key)
            if row.get("title"):
                titles[video_id] = row["title"].strip()
            counts[stamp.astimezone(zone).strftime("%Y-%m")][video_id] += 1

    def summarize(counter):
        groups = defaultdict(lambda: [0, 0])
        for video_id, count in counter.items():
            parent, child = assignments.get(video_id, ("상위 미분류", "하위 미분류"))
            groups[(parent, child)][0] += count
            groups[(parent, child)][1] += 1
        return [{"parent": p, "child": c, "watches": n[0], "unique": n[1]}
                for (p, c), n in sorted(groups.items())]

    total = Counter()
    for counter in counts.values():
        total.update(counter)
    def sources_for(counter):
        # 전체 카테고리("")와 상위 카테고리별로 출처 집중도·반복 지표를 계산한다.
        by_parent = defaultdict(Counter)
        for video_id, count in counter.items():
            by_parent[assignments.get(video_id, ("상위 미분류", ""))[0]][video_id] = count
        result = {"": source_metrics(counter, channels, titles)}
        result.update({parent: source_metrics(sub, channels, titles) for parent, sub in by_parent.items()})
        return result

    # Overall unique counts are recomputed rather than summed across months.
    data = {"timezone": timezone_name, "all": summarize(total),
            "months": {month: summarize(counts[month]) for month in sorted(counts)},
            "unmatched_unique": len(set(total) - assignments.keys()),
            "watches": sum(total.values()), "unique": len(total)}
    if channels is not None:
        data["sources"] = {"all": sources_for(total),
                           **{month: sources_for(counts[month]) for month in sorted(counts)}}
    return data


def render_consumption(data: dict) -> str:
    """Embed aggregate numbers only; use DOM text nodes for category labels."""
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return DASHBOARD.replace("__DATA__", payload).replace("__ZONE__", escape(data["timezone"]))


# Keep presentation assets separate from aggregation code.
_ASSETS = Path(__file__).with_name("assets")
DASHBOARD = (_ASSETS / "dashboard.html").read_text(encoding="utf-8")
DASHBOARD = DASHBOARD.replace("__STYLE__", (_ASSETS / "dashboard.css").read_text(encoding="utf-8"))
DASHBOARD = DASHBOARD.replace("__SCRIPT__", (_ASSETS / "dashboard.js").read_text(encoding="utf-8"))
