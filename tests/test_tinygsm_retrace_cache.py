"""Exercise process snapshot boundaries without touching the actual raw cache."""
from contextlib import nullcontext
import os
from unittest import TestCase
from unittest.mock import patch

from scripts.data_audit import tinygsm_retrace_overlay as overlay


def doc(q, response):
    return {'messages': [{'content': q}, {'content': response}]}


class ElectionCacheTests(TestCase):
    def setUp(self):
        overlay._elections.cache_clear()
        self.addCleanup(overlay._elections.cache_clear)

    def test_custom_bases_keep_separate_winners_no_warm_metadata(self):
        row_a, row_b = doc('same task', 'A'), doc('same task', 'B')
        base = overlay.base
        with (patch.object(base, '_raw_path', side_effect=lambda path: path),
              patch.object(base, '_identity', return_value=(1,)) as stat,
              patch.object(overlay.pq, 'ParquetFile', side_effect=nullcontext) as open_raw,
              patch.object(base, '_repeated', return_value=(set(), {})),
              patch.object(base, '_raw_documents', side_effect=lambda path, _: [(0, row_a if path.endswith('/a') else row_b)]),
              patch.object(base, 'unpack', side_effect=lambda d: tuple(m['content'] for m in d['messages'])),
              patch.object(overlay, 'quality', return_value=('example', 'unresolved'))):
            for path, keep in (('/test/a', True), ('/test/b', False), ('/test/a', True)):
                with patch.dict(os.environ, NANOCHAT_BASE_DIR=path):
                    for _ in range(4):
                        self.assertEqual(overlay.decision(row_a), ('example', 'unresolved', keep))
                        self.assertEqual(overlay.keep_complement(row_a, None), keep)
                        self.assertFalse(overlay.keep_affirmative(row_a, None))
            self.assertEqual(open_raw.call_count, 2)
            self.assertEqual(stat.call_count, 4)

    def test_relative_base_is_cwd_isolated_and_default_is_shared(self):
        row = doc('task', 'answer')
        with (patch.object(overlay, '_elections', return_value={}) as elections,
              patch.object(overlay.base, 'unpack', return_value=('task','answer')),
              patch.object(overlay, 'quality', return_value=('example','unresolved'))):
            with patch.dict(os.environ, NANOCHAT_BASE_DIR='nested/../data'):
                for cwd in ('/test/a','/test/b'):
                    with patch.object(os, 'getcwd', return_value=cwd):
                        self.assertTrue(overlay.decision(row)[2])
            with patch.dict(os.environ, NANOCHAT_BASE_DIR=''):
                self.assertTrue(overlay.decision(row)[2])
                del os.environ['NANOCHAT_BASE_DIR']
                self.assertTrue(overlay.decision(row)[2])
            self.assertEqual([c.args[0] for c in elections.call_args_list],
                             ['/test/a/nested/../data','/test/b/nested/../data',None,None])

    def test_changed_during_scan_is_not_cached(self):
        base = overlay.base
        with (patch.object(base, '_raw_path', return_value='/fake/raw'),
              patch.object(base, '_identity', side_effect=[(1,), (2,), (3,), (3,)]) as stat,
              patch.object(overlay.pq, 'ParquetFile', side_effect=nullcontext),
              patch.object(base, '_repeated', return_value=(set(), {})),
              patch.object(base, '_raw_documents', return_value=[])):
            with self.assertRaisesRegex(RuntimeError, 'source changed'):
                overlay._elections('/test/cache')
            self.assertEqual(overlay._elections('/test/cache'), {})
            self.assertEqual(overlay._elections('/test/cache'), {})
            self.assertEqual(stat.call_count, 4)
