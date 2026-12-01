import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import catalog_pt_code_election as election
import catalog_pt_full_capacity as capacity
from nanochat.datapipe import NGRAM, NGRAM_SHORT, PIPELINE_VERSION
from scripts.data_audit.built import _release_pins
from scripts.data_audit.recipe import _exposure, _input_files, _pretrain_inputs


class TestRecipeRawPrefixes(unittest.TestCase):
    stem = 'https://huggingface.co/api/datasets/HuggingFaceTB/finemath/parquet/finemath-4plus/train/'
    base = Path('/an-unused-cache')
    narrow = ('pretrain', 'finemath_broad_test'), {'registry': 'finemath', 'num_shards': 2}
    wide = ('pretrain', 'finemath_worked_test'), {'registry': 'finemath', 'num_shards': 4}

    def pins(self, count=4):
        return {'pretrain': {'finemath': [
            {'url': f'{self.stem}{i}.parquet', 'sha256': f'{i:064x}'} for i in range(count)
        ]}, 'sft': {}}

    def test_mixed_caps_pin_one_ordered_registry_prefix(self):
        for selected in (dict([self.narrow, self.wide]), dict([self.wide, self.narrow])):
            with self.subTest(selected=selected):
                observed = _input_files(self.base, selected, self.pins())
                self.assertEqual([p.name for p in observed], [f'{i:05}.parquet' for i in range(4)])
                self.assertEqual(list(observed.values()), [
                    {'catalog_url': f'{self.stem}{i}.parquet', 'sha256': f'{i:064x}'} for i in range(4)
                ])

    def test_rejects_incomplete_and_surplus_registry_pins(self):
        for count in (3, 5):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, 'largest configured num_shards'):
                    _input_files(self.base, dict([self.narrow, self.wide]), self.pins(count))

    def test_validates_new_suffix_urls_and_sha(self):
        selected = dict([self.narrow, self.wide])
        for field, value in [('url', f'{self.stem}1.parquet'), ('sha256', 'missing')]:
            with self.subTest(field=field):
                pins = self.pins()
                pins['pretrain']['finemath'][-1][field] = value
                with self.assertRaises(ValueError):
                    _input_files(self.base, selected, pins)

    def test_manifest_uses_its_exact_ordered_prefix(self):
        pins = self.pins()['pretrain']['finemath']
        alias = self.narrow[0][1]
        spec = self.narrow[1]
        _pretrain_inputs(alias, spec, {'inputs': pins[:2]}, pins)
        for inputs in (pins[1:3], pins[:2][::-1], pins):
            with self.subTest(inputs=inputs):
                with self.assertRaisesRegex(ValueError, 'input URL order'):
                    _pretrain_inputs(alias, spec, {'inputs': inputs}, pins)

    def test_exposure_rejects_a_same_size_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            tokenizer = base / 'tokenizer'
            tokenizer.mkdir()
            (tokenizer / 'tokenizer.pkl').write_bytes(b'expected-tokenizer')
            (tokenizer / 'token_bytes.pt').write_bytes(b'xbc')
            tokenizer_pin = hashlib.sha256(b'expected-tokenizer').hexdigest()
            byte_pin = hashlib.sha256(b'abc').hexdigest()
            with self.assertRaisesRegex(ValueError, 'token bytes SHA-256 mismatch'):
                _exposure(SimpleNamespace(base_dir=base), {}, {}, tokenizer_pin, byte_pin, {}, [], [])

    def test_exposure_rejects_duplicate_output_declarations(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            tokenizer = base / 'tokenizer'
            tokenizer.mkdir()
            (tokenizer / 'tokenizer.pkl').touch()
            (tokenizer / 'token_bytes.pt').touch()
            digest = hashlib.sha256(b'').hexdigest()
            root = base / 'data' / 'sft' / 'fixture'
            root.mkdir(parents=True)
            (root / 'train.jsonl').touch()
            spec = {'registry': 'gsm8k'}
            output = {'file': 'train.jsonl', 'bytes': 0, 'content_sha256': digest}
            (root / 'manifest.json').write_text(json.dumps({
                'name': 'fixture', 'kind': 'sft', 'spec': spec, 'fingerprint': digest,
                'pipeline_version': PIPELINE_VERSION,
                'decontamination': {'suites': [], 'ngram': NGRAM, 'ngram_short': NGRAM_SHORT},
                'outputs': [output, output],
            }))
            with self.assertRaisesRegex(ValueError, 'duplicate output file entries'):
                _exposure(SimpleNamespace(base_dir=base), {('sft', 'fixture'): spec}, {},
                          digest, digest, {('sft', 'fixture'): digest}, [], [])

    def test_election_rejects_acquired_urls_in_the_wrong_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / 'lock.json'
            pins = [{'url': f'{self.stem}{i}.parquet', 'sha256': f'{i:064x}'} for i in range(2)]
            lock_path.write_text(json.dumps({
                'raw_inputs': {'pretrain': {'codeparrot': pins}},
                'codeparrot_election_sha256': '0' * 64,
            }))
            parts = [({'url': pin['url']}, None) for pin in reversed(pins)]
            with (patch.object(election, 'get_base_dir', return_value=tmp),
                  patch.object(election.prepare_data, 'pretrain_parts', return_value=(parts, None))):
                with self.assertRaisesRegex(ValueError, 'Acquired CodeParrot URL order'):
                    election.build(lock_path)

    def _election_lock(self, base, pins):
        tokenizer = base / 'tokenizer'
        tokenizer.mkdir()
        (tokenizer / 'tokenizer.pkl').write_bytes(b'tokenizer')
        (tokenizer / 'token_bytes.pt').write_bytes(b'bytes')
        return {'raw_inputs': {'pretrain': {'codeparrot': pins}},
                'tokenizer_sha256': hashlib.sha256(b'tokenizer').hexdigest(),
                'token_bytes_sha256': hashlib.sha256(b'bytes').hexdigest()}

    def test_election_rejects_finalist_changed_before_token_read(self):
        residual = 'def f(x):\n    return x + 1\n'
        fit = 'def f(x):\n\treturn x + 1\n'
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / 'raw/codeparrot--codeparrot-clean/default/train/00000.parquet'
            raw.parent.mkdir(parents=True)
            pq.write_table(pa.table({'content': [residual, fit]}), raw)
            replacement = base / 'replacement.parquet'
            # The extra blank line changes the raw digest, but not the AST or significant tokens.
            pq.write_table(pa.table({'content': [residual, fit + '\n']}), replacement)
            pins = [{'url': 'fixture/00000.parquet', 'sha256': hashlib.sha256(raw.read_bytes()).hexdigest()}]
            lock = self._election_lock(base, pins)
            sidecar, lock_path = base / election.FILENAME, base / 'lock.json'
            selected_docs = election._selected_docs

            def replace_after_classification(path, rows):
                yield from selected_docs(path, rows)
                if replacement.exists():
                    replacement.replace(path)

            with (patch.object(election, 'get_base_dir', return_value=tmp),
                  patch.object(capacity, '_fit_logic', side_effect=lambda text: text == fit)):
                original = {'raw_inputs': pins, 'tokenizer_sha256': lock['tokenizer_sha256'], **election.elect([raw])}
                payload = (json.dumps(original, indent=2) + '\n').encode('utf-8')
                sidecar.write_bytes(payload)
                lock['codeparrot_election_sha256'] = hashlib.sha256(payload).hexdigest()
                lock_path.write_text(json.dumps(lock))
                with (patch.object(election, '_selected_docs', side_effect=replace_after_classification),
                      self.assertRaisesRegex(ValueError, r'CodeParrot raw shard changed during election at .*00000\.parquet:1$')):
                    election.build(lock_path, acquire=False)
            self.assertEqual(sidecar.read_bytes(), payload)

    def test_codeparrot_election_pin_across_producer_recipe_and_consumer(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            alias = 'codeparrot_fixture'
            spec = {'registry': 'codeparrot', 'num_shards': 0}
            digest = lambda payload: hashlib.sha256(payload).hexdigest()
            computed = {'normalized_variant_groups': 0, 'cross_route_equivalent': [],
                        'invalid_indentation_mates': []}
            lock = self._election_lock(base, [])
            lock['sft_mixture'] = {'spec': 'fixture', 'train_occurrences': 1, 'validation_rows': 1}
            good = {'raw_inputs': [], 'tokenizer_sha256': lock['tokenizer_sha256'], **computed}
            payload = (json.dumps(good, indent=2) + '\n').encode('utf-8')
            lock['codeparrot_election_sha256'] = digest(payload)
            release_pins = {'tokenizer_sha256': lock['tokenizer_sha256'], 'sources': {},
                            'codeparrot_election_sha256': digest(payload)}
            self.assertEqual(_release_pins(release_pins, {}), (lock['tokenizer_sha256'], None, {}))
            with self.assertRaisesRegex(ValueError, 'codeparrot_election_sha256'):
                _release_pins({**release_pins, 'codeparrot_election_sha256': 'not-a-pin'}, {})
            lock_path = base / 'lock.json'
            lock_path.write_text(json.dumps(lock))
            sidecar = base / election.FILENAME
            manifests = base / 'data' / alias
            manifests.mkdir(parents=True)
            (manifests / 'manifest.json').write_text(json.dumps({
                'name': alias, 'kind': 'pretrain', 'spec': spec, 'fingerprint': 'fixture',
                'pipeline_version': PIPELINE_VERSION, 'inputs': [], 'outputs': [],
                'decontamination': {'suites': [], 'ngram': NGRAM, 'ngram_short': NGRAM_SHORT},
            }))

            def exposure():
                return _exposure(SimpleNamespace(base_dir=base, pretrain_mixture='unused'),
                                 {('pretrain', alias): spec}, lock, lock['tokenizer_sha256'],
                                 lock['token_bytes_sha256'], {('pretrain', alias): 'fixture'}, [], [])

            with self.assertRaisesRegex(ValueError, 'missing locked CodeParrot election'):
                exposure()
            with patch.object(election, 'get_base_dir', return_value=tmp), patch.object(election, 'elect', return_value=computed):
                self.assertEqual(election.build(lock_path, acquire=False), good)
            with (patch('nanochat.dataset.load_mixture', return_value=[(alias, 1)]),
                  patch('tasks.registry.build_sft_mixture', return_value=([None], [None], None))):
                self.assertEqual(exposure()['codeparrot_election_sha256'], digest(payload))
            with (patch.object(election, 'get_base_dir', return_value=tmp),
                  patch.object(election, 'elect', return_value={**computed, 'normalized_variant_groups': 1})):
                with self.assertRaisesRegex(ValueError, 'Generated CodeParrot election SHA-256'):
                    election.build(lock_path, acquire=False)
            self.assertEqual(sidecar.read_bytes(), payload)
            del good['invalid_indentation_mates']
            sidecar.write_text(json.dumps(good))
            with self.assertRaisesRegex(ValueError, 'CodeParrot election SHA-256 mismatch'):
                exposure()
            with self.assertRaisesRegex(KeyError, 'invalid_indentation_mates'):
                capacity._nonrepresentative_code_copies(base)
            with patch.object(election, 'get_base_dir', return_value=tmp), patch.object(election, 'elect', return_value=computed):
                election.build(lock_path, acquire=False)
            self.assertEqual(sidecar.read_bytes(), payload)

    def test_stage_preserves_existing_sidecar_and_requires_pinned_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lock = self._election_lock(base, [])
            lock['codeparrot_election_sha256'] = '0' * 64
            lock_path = base / 'lock.json'
            lock_path.write_text(json.dumps(lock))
            computed = {'normalized_variant_groups': 0, 'cross_route_equivalent': [],
                        'invalid_indentation_mates': []}
            sidecar = base / election.FILENAME
            with patch.object(election, 'get_base_dir', return_value=tmp), patch.object(election, 'elect', return_value=computed):
                with self.assertRaisesRegex(ValueError, 'does not match the release lock'):
                    election.build(lock_path, acquire=False)
                election.build(lock_path, acquire=False, workers=1, stage=True)
                original = sidecar.read_bytes()
                self.assertEqual(json.loads(original), {'raw_inputs': [], 'tokenizer_sha256': lock['tokenizer_sha256'], **computed})
                with self.assertRaises(FileExistsError):
                    election.build(lock_path, acquire=False, workers=1, stage=True)
                self.assertEqual(sidecar.read_bytes(), original)
                sidecar.unlink()
                (base / 'tokenizer' / 'tokenizer.pkl').write_bytes(b'not the pinned tokenizer')
                with self.assertRaisesRegex(ValueError, 'Fixed tokenizer pin mismatch'):
                    election.build(lock_path, acquire=False, workers=1, stage=True)
                self.assertFalse(sidecar.exists())

    def test_stage_never_publishes_a_partial_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lock_path = base / 'lock.json'
            lock_path.write_text(json.dumps(self._election_lock(base, [])))
            sidecar = base / election.FILENAME
            write_bytes = Path.write_bytes

            def partial_write(path, payload):
                write_bytes(path, payload[:5])
                raise OSError('simulated disk full')

            with (patch.object(election, 'get_base_dir', return_value=tmp),
                  patch.object(election, 'elect', return_value={}),
                  patch.object(Path, 'write_bytes', partial_write)):
                with self.assertRaisesRegex(OSError, 'simulated disk full'):
                    election.build(lock_path, acquire=False, workers=1, stage=True)
            self.assertFalse(sidecar.exists())
            with (patch.object(election, 'get_base_dir', return_value=tmp),
                  patch.object(election, 'elect', return_value={})):
                election.build(lock_path, acquire=False, workers=1, stage=True)
            self.assertEqual(json.loads(sidecar.read_text())['raw_inputs'], [])

    def test_stage_never_overwrites_an_output_published_during_election(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lock_path = base / 'lock.json'
            lock_path.write_text(json.dumps(self._election_lock(base, [])))
            sidecar = base / election.FILENAME

            def concurrent_election(paths):
                sidecar.write_bytes(b'already published')
                return {}

            with (patch.object(election, 'get_base_dir', return_value=tmp),
                  patch.object(election, 'elect', side_effect=concurrent_election)):
                with self.assertRaises(FileExistsError):
                    election.build(lock_path, acquire=False, workers=1, stage=True)
            self.assertEqual(sidecar.read_bytes(), b'already published')
