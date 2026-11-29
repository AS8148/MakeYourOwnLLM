import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken

from nanochat.datapipe import _doc_digest
from scripts.data_audit import pretrain_quality
from scripts.data_audit.pretrain_filters import keep_finemath_provenance_v4
from scripts.data_audit.pretrain_quality import keep_codeparrot_examples_v4, keep_finemath_worked_v2
import catalog_pt_full_capacity as cap
import catalog_pt_code_election as election


class FullCapacityTest(unittest.TestCase):
    def test_exact_bos_row_boundary_and_complements(self):
        arithmetic='A worked example of addition.\n3 + 4 = 7\n'
        python='def f(x):\n    return x + 1\n'
        with (patch.object(cap, 'get_base_dir', return_value='/unused'),
              patch.object(cap, '_nonrepresentative_code_copies', return_value=frozenset()),
              patch.object(cap,'_tokenizer') as make):
            tok=Mock(); make.return_value=tok
            for ordinary, expected in ((1023,True),(1024,True),(1025,False)):
                tok.encode.return_value=range(ordinary)
                self.assertEqual(cap._fits_stock_row(arithmetic), expected)
                self.assertEqual(cap.keep_finemath_fit_exact(arithmetic,{}),expected)
                self.assertEqual(cap.keep_finemath_other(arithmetic,{}),not expected)
                self.assertEqual(cap.keep_codeparrot_fit_logic(python,{}),expected)
                self.assertEqual(cap.keep_codeparrot_other(python,{}),not expected)

    def test_existing_positive_lanes_do_not_enter_complement(self):
        worked='To solve the problem, do these numerical steps.\n3 + 4 = 7\n10 - 8 = 2\n'
        illustrated='def f(x):\n    return x + 1\n\nassert f(1) == 2\n'
        self.assertTrue(keep_finemath_worked_v2(worked,{}))
        self.assertTrue(keep_codeparrot_examples_v4(illustrated,{}))
        self.assertFalse(cap.keep_finemath_fit_exact(worked,{}))
        self.assertFalse(cap.keep_finemath_other(worked,{}))
        self.assertFalse(cap.keep_codeparrot_fit_logic(illustrated,{}))
        self.assertFalse(cap.keep_codeparrot_other(illustrated,{}))

    def test_worked_pair_respects_both_windows_and_unicode_line_boundaries(self):
        prose = 'We use these different values for the worked proof.'
        first, second = '2 + 3 = 5', '7 + 2 = 9'
        for separator in ('\r\n', '\x85', '\u2028'):
            cases = (
                (separator.join([first, *([''] * 12), prose, second]), True),
                (separator.join([first, *([''] * 13), prose, second]), False),
                (separator.join([first, *([second] * 9), prose]), True),
                (separator.join([first, *([second] * 10), prose]), False),
            )
            with patch.object(cap, '_fits_stock_row', return_value=True):
                for document, worked in cases:
                    with self.subTest(separator=separator, document=document):
                        self.assertEqual(keep_finemath_worked_v2(document, {}), worked)
                        self.assertEqual(cap.keep_finemath_fit_exact(document, {}), not worked)
                        self.assertFalse(cap.keep_finemath_other(document, {}))

    def test_url_prefilters_preserve_original_case_insensitive_provenance(self):
        aizu = ('https://judge.u-aızu.ac.jp/OnlineJudge/description.jsp?id=012'
                '\n# Solution\n\ndef solve(x):\n    return x + 1')
        self.assertFalse(keep_finemath_provenance_v4(aizu, {}))
        code = ('"""HTTP://PROJECTEULER.NET/problem=14\n\n'
                'Find the first positive integer for which the sum equals 33.\n"""\n'
                'def solve(x):\n    return x + 1\nassert solve(1) == 2\n')
        self.assertFalse(keep_codeparrot_examples_v4(code, {}))

    def test_code_aliases_share_ast_evidence_but_not_token_fit_or_copy_exclusion(self):
        document = 'def reuse_evidence(x):\n    return x + 1\n# assert is just a cue here\n'
        exclusion = frozenset({sha256(document.encode()).digest()})
        for examples_first in (False, True):
            with (self.subTest(examples_first=examples_first),
                  patch.object(pretrain_quality, '_CODE_EVIDENCE', {}),
                  patch.object(ast, 'parse', wraps=ast.parse) as parse,
                  patch.object(cap, '_fits_stock_row', side_effect=(True, False, False)) as fits,
                  patch.object(cap, '_nonrepresentative_code_copies',
                               side_effect=(frozenset(), exclusion, frozenset())) as copies):
                if examples_first:
                    self.assertFalse(keep_codeparrot_examples_v4(document, {}))
                    fits.assert_not_called()
                    copies.assert_not_called()
                self.assertTrue(cap.keep_codeparrot_fit_logic(document, {}))
                self.assertFalse(keep_codeparrot_examples_v4(document, {}))
                self.assertFalse(cap.keep_codeparrot_other(document, {}))
                self.assertTrue(cap.keep_codeparrot_other(document, {}))
                self.assertEqual(parse.call_count, 2 if examples_first else 1)
                self.assertEqual((fits.call_count, copies.call_count), (3, 3))

    def test_python_whitespace_is_not_substance_identity(self):
        inside='def f():\n    x = 1\n    y = 1 + 2\n'
        outside='def f():\n    x = 1\ny = 1 + 2\n'
        self.assertEqual(_doc_digest(inside),_doc_digest(outside))
        self.assertNotEqual(sha256(inside.encode()).digest(),sha256(outside.encode()).digest())
        self.assertNotEqual(ast.dump(ast.parse(inside)),ast.dump(ast.parse(outside)))
        with (patch.object(cap, '_fits_stock_row', return_value=True),
              patch.object(cap, '_nonrepresentative_code_copies', return_value=frozenset()),
              patch.object(cap, 'get_base_dir', return_value='/unused')):
            self.assertTrue(cap.keep_codeparrot_fit_logic(inside,{}))
            self.assertTrue(cap.keep_codeparrot_other(outside,{}))
            self.assertFalse(cap.keep_codeparrot_other(inside,{}))
            self.assertFalse(cap.keep_codeparrot_fit_logic(outside,{}))

    def test_relative_cache_keys_follow_the_working_directory(self):
        code = 'def f(x):\n    return x + 1\n'
        copy = {'exact_sha256': sha256(code.encode()).hexdigest()}
        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ('first', 'second')]
            for root, groups in zip(roots, ([], [{'other_copies': [copy]}])):
                cache = root / 'cache'
                cache.mkdir(parents=True)
                (cache / election.FILENAME).write_text(json.dumps({
                    'cross_route_equivalent': groups, 'invalid_indentation_mates': [],
                }))
            with (patch.dict(os.environ, {'NANOCHAT_BASE_DIR': 'cache'}),
                  patch.object(cap, '_fits_stock_row', return_value=True)):
                try:
                    os.chdir(roots[0])
                    self.assertTrue(cap.keep_codeparrot_fit_logic(code, {}))
                    os.chdir(roots[1])
                    self.assertFalse(cap.keep_codeparrot_fit_logic(code, {}))
                finally:
                    os.chdir(cwd)
                    cap._nonrepresentative_code_copies.cache_clear()

    def test_relative_symlink_parent_uses_stock_cache(self):
        code = 'def f(x):\n    return x + 1\n'
        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = root / 'physical' / 'child'
            child.mkdir(parents=True)
            (root / 'link').symlink_to(child, target_is_directory=True)
            cache = child.parent / 'cache'
            encoding = tiktoken.Encoding(
                name='relative-cache-test',
                pat_str='(?s).',
                mergeable_ranks={bytes([i]): i for i in range(256)},
                special_tokens={'<|bos|>': 256},
            )
            cap.RustBPETokenizer(encoding, '<|bos|>').save(cache / 'tokenizer')
            (cache / election.FILENAME).write_text(json.dumps({
                'cross_route_equivalent': [
                    {'other_copies': [{'exact_sha256': sha256(code.encode()).hexdigest()}]}
                ],
                'invalid_indentation_mates': [],
            }))
            with patch.dict(os.environ, {'NANOCHAT_BASE_DIR': 'link/../cache'}):
                try:
                    os.chdir(root)
                    self.assertTrue(Path(cap.get_base_dir()).samefile(cache))
                    self.assertTrue(cap._fits_stock_row(code))
                    self.assertFalse(cap.keep_codeparrot_fit_logic(code, {}))
                    self.assertTrue(cap.keep_codeparrot_fit_logic(code.replace('x', 'y'), {}))
                finally:
                    os.chdir(cwd)
                    cap._tokenizer.cache_clear()
                    cap._nonrepresentative_code_copies.cache_clear()

    def test_source_election_requires_same_full_ast(self):
        residual='def f(x):\n    return x + 1\n'
        fit='def f(x):\n\treturn x + 1\n'
        inside='def g():\n    x = 1\n    y = 1 + 2\n'
        outside='def g():\n    x = 1\ny = 1 + 2\n'
        raw=[[residual,inside],[fit,outside]]
        with (patch.object(election, '_docs', side_effect=lambda n: iter(raw[n])),
              patch.object(election, '_selected_docs', side_effect=lambda n, rows: ((r, raw[n][r]) for r in rows)),
              patch.object(cap, '_fit_logic', side_effect=lambda text: text in (fit, inside))):
            result=election.elect([0,1])
        self.assertEqual(result['normalized_variant_groups'],2)
        row,=result['cross_route_equivalent']
        self.assertEqual(row['elected']['exact_sha256'],sha256(fit.encode()).hexdigest())
        self.assertEqual([r['exact_sha256'] for r in row['other_copies']],[sha256(residual.encode()).hexdigest()])
        self.assertNotEqual(election.ast_identity(inside),election.ast_identity(outside))

    def test_source_election_rejects_a_changed_row_between_passes(self):
        first = 'def f(x):\n    return x + 1\n'
        copy = 'def f(x):\n\treturn x + 1\n'
        changed = 'def f(x):\n    return x + 2\n'
        with (patch.object(election, '_docs', side_effect=[iter([first]), iter([copy])]),
              patch.object(election, '_selected_docs', return_value=iter([(0, changed)]))):
            with self.assertRaisesRegex(ValueError, 'raw shard changed during election at first:0'):
                election.elect(['first', 'second'])

    def test_source_election_keeps_physical_rows_and_serialization_order(self):
        blocked = 'def f(x):\n    return x + 1\n'
        illustrated = blocked + '\n'
        illustrated_later = blocked + '\n \n'
        fit = blocked.replace('    ', '\t')
        residual = blocked.replace('x +', 'x  +')
        valid = 'def g(x):\n    if x:\n        return x + 1\n    return x + 2\n'
        bad = 'def g(x):\n\tif x:\n\t\treturn x + 1\n        return x + 2\n'
        bad_later = bad + '\n'
        off = 'only = 1\n'
        off_blocked = 'only = 1  \n'
        same = 'same = 1\n'
        other_valid = valid.replace('g(', 'h(')
        wrong_witness = bad.replace('g(', 'h(').replace('x + 1', 'x  + 1')
        rows = [None] * 270
        rows[0], rows[254], rows[255], rows[256], rows[269] = blocked, residual, illustrated, fit, bad
        shards = [
            [[None] * 13, rows, [None] * 7, [fit, valid, same, off, off_blocked, other_valid]],
            [[illustrated_later, illustrated, bad_later, same + '\n', wrong_witness]],
        ]
        schema = pa.schema([('content', pa.string())])
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f'{i}.parquet' for i in range(len(shards))]
            for path, groups in zip(paths, shards):
                with pq.ParquetWriter(path, schema) as output:
                    for group in groups:
                        output.write_table(pa.table({'content': group}, schema=schema))
            with (patch.object(election, 'keep_codeparrot_source_v4',
                               side_effect=lambda text, record: text not in (blocked, off_blocked)),
                  patch.object(election, '_has_local_example',
                               side_effect=lambda text: text in (illustrated, illustrated_later)),
                  patch.object(cap, '_fit_logic', side_effect=lambda text: text in (fit, valid, other_valid))):
                result = election.elect(paths)

        def entry(index, row, text, role):
            return dict(index=index, row=row, exact_sha256=sha256(text.encode()).hexdigest(), role=role,
                        lexical_sha256=election.syntax_identity(text))

        def malformed(index, row, text):
            return dict(index=index, row=row, exact_sha256=sha256(text.encode()).hexdigest(), role='residual',
                        tab_error_line=4)

        expected = dict(
            normalized_variant_groups=4,
            cross_route_equivalent=[
                dict(normal_sha1=_doc_digest(illustrated).hex(), typed_ast_sha256=election.ast_identity(illustrated),
                     elected=entry(0, 268, illustrated, 'illustrated'),
                     other_copies=[entry(0, 269, fit, 'fit'), entry(0, 267, residual, 'residual')]),
            ],
            invalid_indentation_mates=[
                dict(normal_sha1=_doc_digest(valid).hex(), typed_ast_sha256=election.ast_identity(valid),
                     indentation_witness_sha256=election._indentation_witness(valid, election._syntax_tokens(valid)),
                     elected=entry(0, 291, valid, 'fit'),
                     other_copies=[malformed(0, 282, bad), malformed(1, 2, bad_later)]),
            ],
        )
        self.assertEqual(json.dumps(result, indent=2) + '\n', json.dumps(expected, indent=2) + '\n')


if __name__=='__main__': unittest.main()
