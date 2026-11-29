"""Verify event weighting, monthly boundaries, and unmatched-record coverage."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from openlens.consumption import build_consumption, render_consumption


class ConsumptionTests(TestCase):
    def test_repeats_months_duplicates_and_unclassified(self):
        tree = {'Entertainment': {'음악': [{'video_id': 'a'}]},
                'Sports': {'축구': [{'video_id': 'b'}]}}
        with TemporaryDirectory() as temp:
            records = Path(temp) / 'events.csv'
            records.write_text('video_id,watched_at\n'
                              'a,2026-01-31T20:30:00+00:00\n'
                              'a,2026-02-01T00:30:00+04:00\n'
                              'a,2026-02-02T00:30:00+04:00\n'
                              'a,2026-03-01T00:00:00+04:00\n'
                              'b,2026-02-03T00:00:00+04:00\n'
                              'unknown,2026-02-04T00:00:00+04:00\n')
            data = build_consumption(tree, records)
            self.assertEqual(data['watches'], 5)
            self.assertEqual(data['unique'], 3)
            self.assertEqual(data['unmatched_unique'], 1)
            self.assertEqual(list(data['months']), ['2026-02', '2026-03'])
            music = next(r for r in data['all'] if r['child'] == '음악')
            self.assertEqual((music['watches'], music['unique']), (3, 1))
            self.assertEqual(sum(r['unique'] for rows in data['months'].values() for r in rows), 4)

    def test_channel_concentration_and_repeats(self):
        tree = {'Entertainment': {'음악': [{'video_id': 'a'}, {'video_id': 'b'}]},
                'Sports': {'축구': [{'video_id': 'c'}]}}
        channels = {'a': ('UC1', '채널1'), 'b': ('UC1', '채널1'), 'c': ('UC2', '채널2')}
        with TemporaryDirectory() as temp:
            records = Path(temp) / 'events.csv'
            records.write_text('video_id,title,watched_at\n'
                              'a,노래 A,2026-02-01T00:00:00+04:00\n'
                              'a,노래 A,2026-02-02T00:00:00+04:00\n'
                              'a,노래 A,2026-02-03T00:00:00+04:00\n'
                              'b,노래 B,2026-02-04T00:00:00+04:00\n'
                              'c,경기 C,2026-02-05T00:00:00+04:00\n'
                              'x,모름,2026-02-06T00:00:00+04:00\n')
            data = build_consumption(tree, records, channels=channels)
            self.assertNotIn('sources', build_consumption(tree, records))
        overall = data['sources']['all']['']
        self.assertEqual((overall['watches'], overall['known_watches'], overall['channels']), (6, 5, 2))
        self.assertAlmostEqual(overall['top1_share'], 0.8)
        self.assertAlmostEqual(overall['effective_channels'], 1 / (0.8 ** 2 + 0.2 ** 2))
        self.assertEqual(overall['channels_for_half'], 1)
        self.assertEqual((overall['repeat_watches'], overall['repeated_videos']), (2, 1))
        self.assertEqual(overall['top_repeats'], [{'title': '노래 A', 'watches': 3, 'channel': '채널1'}])
        sports = data['sources']['2026-02']['Sports']
        self.assertEqual((sports['watches'], sports['top1_share'], sports['repeat_watches']), (1, 1.0, 0))

    def test_payload_cannot_close_script(self):
        html = render_consumption({'timezone': 'UTC', 'all': [{'parent': '</script><script>bad'}]})
        self.assertNotIn('</script><script>bad', html)
        self.assertIn('\\u003c/script>', html)
