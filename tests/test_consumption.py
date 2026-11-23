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

    def test_payload_cannot_close_script(self):
        html = render_consumption({'timezone': 'UTC', 'all': [{'parent': '</script><script>bad'}]})
        self.assertNotIn('</script><script>bad', html)
        self.assertIn('\\u003c/script>', html)
