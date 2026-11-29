"""Exercise process snapshot boundaries without touching the actual raw cache."""
from contextlib import nullcontext
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.data_audit import tinygsm_retrace_overlay as overlay
from tasks.eval_suite import render_python_math_question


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
            with patch.dict(os.environ, HOME='/test/default', NANOCHAT_BASE_DIR=''):
                self.assertTrue(overlay.decision(row)[2])
                del os.environ['NANOCHAT_BASE_DIR']
                self.assertTrue(overlay.decision(row)[2])
            self.assertEqual([c.args[0] for c in elections.call_args_list],
                             ['/test/a/nested/../data', '/test/b/nested/../data',
                              '/test/default/.cache/nanochat', '/test/default/.cache/nanochat'])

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

    def test_default_home_switch_elects_the_first_top_grade_in_each_shard(self):
        question = 'If a train has 7 cars and each car has 31 seats, how many seats are on the train?'
        first, second = '7 * 31', '31 * 7'
        rows = tuple(doc(render_python_math_question(question),
                         f'```python\ndef solution():\n    return {value}\n```')
                     for value in (first, second, '217'))
        with TemporaryDirectory() as tmp:
            homes = [Path(tmp) / name for name in ('a', 'b')]
            for index, home in enumerate(homes):
                shard = home / '.cache/nanochat/task_data/TinyGSM--TinyGSM/00000.parquet'
                shard.parent.mkdir(parents=True)
                candidates = (first, second) if index == 0 else (second, first)
                values = ('12', '217', *candidates)
                pq.write_table(pa.table({
                    'question': [question] * len(values),
                    'code': [f'def simple_math_problem():\n    return {value}' for value in values],
                }), shard, row_group_size=2)
            # A lexical collapse of link/.. would miss the second shard.
            target = homes[1] / '.cache' / 'target'
            target.mkdir()
            link = homes[0] / 'link'
            link.symlink_to(target, target_is_directory=True)
            for selector in (overlay.base, overlay):
                for index in (0, 1, 0):
                    with (self.subTest(selector=selector.__name__, index=index),
                          patch.dict(os.environ, HOME=str(homes[index]), NANOCHAT_BASE_DIR='')):
                        self.assertTrue(selector.keep_affirmative(rows[index], None))
                        self.assertFalse(selector.keep_affirmative(rows[1 - index], None))
                        self.assertFalse(selector.keep_complement(rows[index], None))
                        self.assertFalse(selector.keep_complement(rows[2], None))
                with patch.dict(os.environ, NANOCHAT_BASE_DIR=f'{link}/../nanochat'):
                    self.assertTrue(selector.keep_affirmative(rows[1], None))
                    self.assertFalse(selector.keep_affirmative(rows[0], None))

    def test_v9_uses_retraced_route_evidence_before_electing_originals(self):
        question = ('Leila drove 270 miles at 30 miles per hour but returned the same distance at 45 miles an hour. '
                    'What is her average speed (in mph) over the entire trip?')
        first = '2 * 270 / (270 / 30 + 270 / 45)'
        expressions = ('(30 + 45) / 2', '36', first, '270 * 2 / (270 / 30 + 270 / 45)', first)
        expected = (('reject', False), ('literal_agreement', False), ('computed_agreement', True),
                    ('computed_agreement', False), ('computed_agreement', True))
        with TemporaryDirectory() as tmp, patch.dict(os.environ, NANOCHAT_BASE_DIR=tmp):
            shard = Path(tmp) / 'task_data/TinyGSM--TinyGSM/00000.parquet'
            shard.parent.mkdir(parents=True)
            pq.write_table(pa.table({
                'question': [question] * len(expressions),
                'code': [f'def simple_math_problem():\n    return {value}' for value in expressions],
            }), shard, row_group_size=2)
            with pq.ParquetFile(shard) as raw:
                rows = [document for _, document in overlay.base._raw_documents(raw)]
            for row, (grade, keep) in zip(rows, expected, strict=True):
                self.assertEqual(overlay.v8.quality(row), ('no_closed_contract', 'unresolved'))
                self.assertEqual(overlay.decision(row), ('other_retrace_average_speed', grade, keep))
                self.assertEqual(overlay.keep_affirmative(row, row), keep)
                self.assertFalse(overlay.keep_complement(row, row))
