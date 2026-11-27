import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import tiktoken

from nanochat.datapipe import _doc_digest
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
        with (patch.object(election, '_docs', side_effect=lambda n:iter(raw[n])),
              patch.object(cap, '_fit_logic', side_effect=lambda text:text in (fit,inside))):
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
        reads = [iter([first]), iter([copy]), iter([changed])]
        with patch.object(election, '_docs', side_effect=reads):
            with self.assertRaisesRegex(ValueError, 'raw shard changed during election at first:0'):
                election.elect(['first', 'second'])


if __name__=='__main__': unittest.main()
