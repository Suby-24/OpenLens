"""Build a private video → channel lookup from Takeout exports and oEmbed evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .takeout import channel_id_from_url, read_watch_events

CHANNEL_FIELDS = ("video_id", "channel_id", "channel", "channel_source")


def collect_channels(sources: list[Path], evidence: Path | None = None) -> dict[str, tuple[str, str, str]]:
    """Return video_id → (channel_id, channel, source); Takeout wins over oEmbed evidence."""
    channels: dict[str, tuple[str, str, str]] = {}
    for source in sources:
        try:
            events = read_watch_events(source)
        except ValueError as exc:
            # Chrome만 담긴 Takeout처럼 시청 기록이 없는 파일은 건너뛴다.
            print(f"건너뜀: {source.name} ({exc})")
            continue
        # 최신 내보내기의 채널 이름이 마지막에 덮어쓰도록 시간순으로 처리한다.
        for event in sorted(events, key=lambda e: e.watched_at):
            if event.channel_id:
                channels[event.video_id] = (event.channel_id, event.channel or event.channel_id, "takeout")
    if evidence and evidence.exists():
        with evidence.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                video_id = record.get("video_id", "")
                author_url = record.get("author_url") or ""
                channel_id = channel_id_from_url(author_url)
                if video_id and channel_id and video_id not in channels:
                    channels[video_id] = (channel_id, record.get("author") or channel_id, "oembed")
    return channels


def write_channels(channels: dict[str, tuple[str, str, str]], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CHANNEL_FIELDS)
        for video_id in sorted(channels):
            writer.writerow((video_id, *channels[video_id]))
    return output


def read_channels(path: Path) -> dict[str, tuple[str, str]]:
    """Read video_id → (channel_id, channel) written by write_channels."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"video_id", "channel_id", "channel"} <= set(reader.fieldnames):
            raise ValueError("Channel CSV needs video_id, channel_id and channel columns")
        return {row["video_id"]: (row["channel_id"], row["channel"]) for row in reader
                if row["video_id"] and row["channel_id"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a private video-to-channel lookup")
    parser.add_argument("sources", nargs="+", type=Path,
                        help="YouTube Takeout ZIPs or extracted watch-history HTML files")
    parser.add_argument("--evidence", type=Path, help="Optional oEmbed evidence JSONL used as fallback")
    parser.add_argument("--records", type=Path, help="Watch-event CSV used to report coverage")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        channels = collect_channels(args.sources, args.evidence)
    except ValueError as exc:
        parser.error(str(exc))
    write_channels(channels, args.output)
    by_source = {"takeout": 0, "oembed": 0}
    for _, _, source in channels.values():
        by_source[source] += 1
    print(f"채널 연결 영상: {len(channels):,}개 (Takeout {by_source['takeout']:,} · oEmbed {by_source['oembed']:,})")
    if args.records:
        events = read_watch_events(args.records)
        matched = sum(event.video_id in channels for event in events)
        print(f"시청 기록 연결률: {matched:,}/{len(events):,}회 ({matched / max(len(events), 1):.1%})")
    print(f"로컬 파일: {args.output} (개인 기록이므로 공유하지 마세요)")


if __name__ == "__main__":
    main()
