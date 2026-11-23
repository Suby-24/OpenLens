"""Aggregate personal watch events for the offline consumption dashboard."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo


def build_consumption(directory: dict, records: Path, timezone_name: str = "Asia/Dubai") -> dict:
    """Count distinct timestamped events and unique videos, globally and by month."""
    zone = ZoneInfo(timezone_name)
    assignments = {v["video_id"]: (parent, child)
                   for parent, children in directory.items()
                   for child, videos in children.items() for v in videos}
    counts = defaultdict(Counter)
    seen = set()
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
    # Overall unique counts are recomputed rather than summed across months.
    return {"timezone": timezone_name, "all": summarize(total),
            "months": {month: summarize(counts[month]) for month in sorted(counts)},
            "unmatched_unique": len(set(total) - assignments.keys()),
            "watches": sum(total.values()), "unique": len(total)}


def render_consumption(data: dict) -> str:
    """Embed aggregate numbers only; use DOM text nodes for category labels."""
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return DASHBOARD.replace("__DATA__", payload).replace("__ZONE__", escape(data["timezone"]))


# Keep presentation assets separate from aggregation code.
_ASSETS = Path(__file__).with_name("assets")
DASHBOARD = (_ASSETS / "dashboard.html").read_text(encoding="utf-8")
DASHBOARD = DASHBOARD.replace("__STYLE__", (_ASSETS / "dashboard.css").read_text(encoding="utf-8"))
DASHBOARD = DASHBOARD.replace("__SCRIPT__", (_ASSETS / "dashboard.js").read_text(encoding="utf-8"))
