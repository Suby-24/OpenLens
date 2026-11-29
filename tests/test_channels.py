import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from openlens.channels import collect_channels, read_channels, write_channels
from openlens.takeout import channel_id_from_url

ENTRY = """<div class="outer-cell"><div class="content-cell mdl-typography--body-1">
Watched <a href="https://www.youtube.com/watch?v={vid}">제목</a><br>
<a href="https://www.youtube.com/channel/{cid}">{name}</a><br>
Jan 1, 2020, 9:00:00 AM GMT+00:00<br></div></div>"""


class ChannelTests(TestCase):
    def test_channel_ids_from_urls(self) -> None:
        self.assertEqual(channel_id_from_url("https://www.youtube.com/channel/UC1"), "UC1")
        self.assertEqual(channel_id_from_url("https://www.youtube.com/@handle"), "@handle")
        self.assertEqual(channel_id_from_url("https://example.org/channel/UC1"), "")

    def test_takeout_wins_and_oembed_fills_gaps(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            html = root / "watch-history.html"
            html.write_text(ENTRY.format(vid="a", cid="UC1", name="채널1"), encoding="utf-8")
            evidence = root / "evidence.jsonl"
            evidence.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
                {"video_id": "a", "author": "다른 이름", "author_url": "https://www.youtube.com/@other"},
                {"video_id": "b", "author": "채널2", "author_url": "https://www.youtube.com/@two"},
                {"video_id": "c", "author": "", "author_url": ""},
            ]), encoding="utf-8")
            channels = collect_channels([html], evidence)
            self.assertEqual(channels, {"a": ("UC1", "채널1", "takeout"), "b": ("@two", "채널2", "oembed")})
            output = write_channels(channels, root / "channels.csv")
            self.assertEqual(read_channels(output), {"a": ("UC1", "채널1"), "b": ("@two", "채널2")})
