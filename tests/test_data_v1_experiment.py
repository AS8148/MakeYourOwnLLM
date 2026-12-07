import copy
import json
import os
import shutil
import tempfile
import unittest
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from nanochat.datapipe import PIPELINE_VERSION, content_sha256, source_root
from nanochat.dataloader import ordered_data_identity
from nanochat.dataset import write_parquet_docs
from nanochat.gpt import build_model_config

from scripts import data_v1_experiment as run


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def manifest(cache, kind, name, count=50_000):
    with patch.dict(os.environ, {'NANOCHAT_BASE_DIR': str(cache)}):
        root = Path(source_root(name, kind))
    if kind == 'pretrain':
        output = root / 'train' / 'part_00000.parquet'
        write_parquet_docs(['small local fixture only'], str(output))
    else:
        output = root / 'train.jsonl'
        write(output, {'messages': []})
    spec = run.source_spec(cache, kind, name)
    declared = {'file': output.relative_to(root).as_posix(), 'bytes': output.stat().st_size,
                'content_sha256': content_sha256(str(output))}
    fingerprint_input = {'spec': spec, 'version': PIPELINE_VERSION,
                         'outputs': [(declared['file'], declared['content_sha256'])]}
    write(root / 'manifest.json', {
        'name': name, 'kind': kind, 'pipeline_version': PIPELINE_VERSION,
        'counts': {'train': count}, 'spec': spec, 'outputs': [declared],
        'inputs': [{} for _ in range(spec.get('num_shards', 1))],
        'decontamination': {'suites': [{'file': src, 'dir': 'val', 'sha256': pin}
                                       for src, pin in sorted(run.decision.RELEASED_SHA256.items())]},
        'fingerprint': sha256(json.dumps(fingerprint_input, sort_keys=True).encode()).hexdigest(),
    })


class PlanTests(unittest.TestCase):
    def test_two_by_two_and_fresh_confirmation_seeds(self):
        design = {('web', 'stock'), ('web', 'core'), ('balanced', 'stock'), ('balanced', 'core')}
        seed_sets = []
        for phase, count in [('screen', 2), ('confirm', 5)]:
            arms = run.plan('factorial', phase, 'test')
            by_seed = defaultdict(set)
            for arm in arms:
                by_seed[arm.seed].add((arm.pt, arm.sft))
                self.assertLess(arm.flops, run.CAP)
            self.assertEqual(len(by_seed), count)
            self.assertEqual(len({a.base for a in arms}), 2 * count)
            self.assertTrue(all(cells == design for cells in by_seed.values()))
            seed_sets.append(set(by_seed))
        self.assertFalse(seed_sets[0] & seed_sets[1])

    def test_sweep_aliases_and_matched_magicoder_controls(self):
        for axis, kind, recipes in [('pt', 'pretrain', run.PT), ('sft', 'sft', run.SFT)]:
            aliases = set().union(*(run.read_json(Path(config))[kind].keys() for config in (run.DATA, run.BASELINE)))
            self.assertFalse(set().union(*(run.aliases(recipe) for recipe in recipes.values())) - aliases, axis)
        core = run.SFT['core'].split(',')
        lower = run.SFT['mbpp4'].split(',')
        self.assertEqual(set(core) - set(lower), {'v1_mbpp:8'})
        self.assertEqual(set(lower) - set(core), {'v1_mbpp:4'})
        added = [set(run.SFT[name].split(',')) - set(lower) for name in ('magicoder', 'magicoder-broad')]
        self.assertEqual([len(rows) for rows in added], [1, 1])
        self.assertEqual(len({next(iter(rows)).split(':')[1] for rows in added}), 1)

    def test_safe_plan_refuses_other_recipes_and_over_budget(self):
        with self.assertRaisesRegex(ValueError, 'safe recipe'):
            run.plan('factorial', 'safe', 'test', 'web')
        with patch.dict(run.STEPS, {'safe': (8000, 128)}):
            with self.assertRaisesRegex(ValueError, 'exceeds the course budget'):
                run.plan('factorial', 'safe', 'test')

    def test_calculator_roster_is_matched_on_non_divisor_lane_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            for name in run.aliases(run.GSM_SPLIT):
                manifest(cache, 'sft', name, {run.CALC_SHORT: 301, run.CALC_OTHER: 703}.get(name, 50_000))
            control = run.expected_roster(cache, run.GSM_SPLIT)
            enriched = run.expected_roster(cache, run.calculator_mixture(301, 703))
            self.assertEqual(sum(enriched.values()), sum(control.values()))
            self.assertGreater(enriched[run.CALC_SHORT], control[run.CALC_SHORT])
            self.assertLess(enriched[run.CALC_OTHER], control[run.CALC_OTHER])

    def test_calculator_rejects_unmatched_paid_placements_or_no_enrichment(self):
        def receipt(short, other):
            return {'planned': {'lane_rows': {run.CALC_SHORT: 50, run.CALC_OTHER: 50}},
                    'consumed': {'lanes': {run.CALC_SHORT: {'placed_conversations': short},
                                           run.CALC_OTHER: {'placed_conversations': other}}}}
        control = receipt(40, 60)
        run.calculator_control(receipt(45, 55), control)
        with self.assertRaisesRegex(ValueError, 'unmatched'):
            run.calculator_control(receipt(56, 50), control)
        with self.assertRaisesRegex(ValueError, 'raise the paid short-calculator share'):
            run.calculator_control(receipt(44, 56), control)

    def test_build_cannot_claim_an_existing_unowned_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            with patch.dict(os.environ, {'NANOCHAT_BASE_DIR': str(cache)}):
                prior = Path(source_root('fineweb', 'pretrain')) / 'manifest.json'
            write(prior, {'untouched': 'existing'})
            with self.assertRaisesRegex(ValueError, 'unowned cache'):
                run.claim_build_cache(cache)
            self.assertEqual(run.read_json(prior), {'untouched': 'existing'})


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / 'cache'
        self.output = Path(tmp.name) / 'results'
        self.panel = run.partitions()[0]['panels']['development']
        for recipe in run.PT.values():
            for alias in run.aliases(recipe):
                manifest(self.cache, 'pretrain', alias)
        for recipe in (run.SFT['core'], run.SFT['stock']):
            for alias in run.aliases(recipe):
                manifest(self.cache, 'sft', alias)
        tok = self.cache / 'tokenizer'
        tok.mkdir()
        identity = {'fineweb': run.fingerprints(self.cache, 'pretrain', ('fineweb',))['fineweb']}
        for name in ('tokenizer.pkl', 'token_bytes.pt'):
            (tok / name).write_text(name)
            identity[name] = run.file_digest(tok / name)
        write(tok / 'data-v1.json', identity)

    def test_native_pt_manifest_build_path_and_loader_roster(self):
        with patch.dict(os.environ, {'NANOCHAT_BASE_DIR': str(self.cache)}):
            source = Path(source_root('fineweb', 'pretrain'))
        native = run.read_json(source / 'manifest.json')
        self.assertEqual(run.fingerprints(self.cache, 'pretrain', ['fineweb']), {'fineweb': native['fingerprint']})
        shard = source / 'train' / 'part_00000.parquet'
        data = shard.read_bytes()
        shard.write_bytes(data + b'\n')
        with self.assertRaisesRegex(ValueError, 'compiled output size'):
            run.source_manifest(self.cache, 'pretrain', 'fineweb')
        shard.write_bytes(data)
        write_parquet_docs(['an undeclared train shard'], str(shard.with_name('extra.parquet')))
        with self.assertRaisesRegex(ValueError, 'loader file rosters'):
            run.source_manifest(self.cache, 'pretrain', 'fineweb')

    def test_manifest_rejects_unregistered_suite_and_incomplete_raw_build(self):
        source = self.cache / 'data' / 'v1_finemath' / 'manifest.json'
        meta = run.read_json(source)
        write(source, {**meta, 'decontamination': {'suites': []}})
        with self.assertRaisesRegex(ValueError, 'decontamination: suites'):
            run.source_manifest(self.cache, 'pretrain', 'v1_finemath')
        write(source, {**meta, 'inputs': meta['inputs'][:-1]})
        with self.assertRaisesRegex(ValueError, 'registered raw shard count'):
            run.source_manifest(self.cache, 'pretrain', 'v1_finemath')

    def test_warm_start_preflight_requires_the_complete_readable_rank_roster(self):
        import torch

        self.cache.mkdir(exist_ok=True)
        first = self.cache / 'optim_000100_rank0.pt'
        second = self.cache / 'optim_000100_rank1.pt'
        extra = self.cache / 'optim_000100_rank2.pt'
        optimizer = {'param_groups': [{'params': [0]}], 'state': {0: {'step': torch.tensor(100)}}}
        torch.save(optimizer, first)
        with self.assertRaisesRegex(ValueError, 'missing.*rank1'):
            run.check_optimizer_shards(self.cache, 100, 2)
        torch.save(optimizer, second)
        torch.save(optimizer, extra)
        with self.assertRaisesRegex(ValueError, 'extra.*rank2'):
            run.check_optimizer_shards(self.cache, 100, 2)
        extra.unlink()
        run.check_optimizer_shards(self.cache, 100, 2)
        second.write_bytes(b'not a PT optimizer checkpoint')
        with self.assertRaisesRegex(ValueError, 'unreadable PT optimizer shard'):
            run.check_optimizer_shards(self.cache, 100, 2)

    def test_stale_selector_and_magicoder_tokenizer_inputs_are_rejected(self):
        alias = 'v1_gsm8k'
        path = self.cache / 'data' / 'sft' / alias / 'manifest.json'
        old = run.read_json(path)
        old['spec']['selection_sha256'] = 'f' * 64
        write(path, old)
        with self.assertRaisesRegex(ValueError, 'stale or unstamped build'):
            run.source_manifest(self.cache, 'sft', alias)
        magic = 'v1_magicoder_compact'
        manifest(self.cache, 'sft', magic)
        run.source_manifest(self.cache, 'sft', magic)
        tokenizer = self.cache / 'tokenizer' / 'tokenizer.pkl'
        tokenizer.write_text('different fixed-tokenizer bytes')
        metadata = tokenizer.parent / 'data-v1.json'
        identity = run.read_json(metadata)
        write(metadata, {**identity, 'tokenizer.pkl': run.file_digest(tokenizer)})
        with self.assertRaisesRegex(ValueError, 'stale or unstamped build'):
            run.source_manifest(self.cache, 'sft', magic)

    def checkpoint_fixture(self, stage, tag, step, meta):
        root = self.cache / stage / tag
        path = root / f'meta_{step:06d}.json'
        write(path, {'step': step, **meta})
        (root / f'model_{step:06d}.pt').touch()
        return path

    def training_fixture(self, arm):
        pt = arm.pt_steps * run.PT_BATCH * run.CONTEXT
        sft = arm.sft_steps * run.SFT_BATCH * run.CONTEXT
        mix = run.SFT[arm.sft]
        roster = run.expected_roster(self.cache, mix)
        names = [part.split(':')[0] for part in run.PT[arm.pt].split(',')]
        pt_sources = run.fingerprints(self.cache, 'pretrain', names)
        sft_sources = run.fingerprints(self.cache, 'sft', roster)
        base_stage = {'stage': 'base_train', 'model_tag': arm.base, 'step': arm.pt_steps, 'tokens': pt,
                      'flops': float(pt * run.D12_FLOPS_PER_POSITION), 'data': {'pretrain': pt_sources},
                      'init_from': None, 'uid': arm.base}
        tuned_stage = {'stage': 'sft', 'model_tag': arm.tuned, 'step': arm.sft_steps, 'tokens': sft,
                       'flops': float(sft * run.D12_FLOPS_PER_POSITION), 'data': {'sft': sft_sources},
                       'parent': f'base:{arm.base}:{arm.pt_steps}', 'mixture': mix, 'uid': arm.tuned}
        shape = asdict(build_model_config(depth=12, max_seq_len=run.CONTEXT, window_pattern='L'))
        common = {'device_batch_size': run.MICRO, 'max_seq_len': run.CONTEXT, 'model_config': shape}
        counts = {key: pt * weight // 100 for key, weight in
                  {'fineweb': 100 if arm.pt == 'web' else 45, 'v1_finemath': 30, 'v1_code_parse': 25}.items()
                  if key in pt_sources}
        counts['fineweb'] += pt - sum(counts.values())
        with patch.dict(os.environ, {'NANOCHAT_BASE_DIR': str(self.cache)}):
            paths = {name: sorted((Path(source_root(name, 'pretrain')) / 'train').glob('*.parquet')) for name in names}
        identity = ordered_data_identity(paths, self.cache / 'tokenizer' / 'tokenizer.pkl')
        parent_path = self.checkpoint_fixture('base_checkpoints', arm.base, arm.pt_steps, {
            **common, 'batch_size': run.PT_BATCH, 'total_batch_size': run.PT_BATCH * run.CONTEXT, 'world_size': 1,
            'user_config': {'seed': arm.seed, 'data_seed': arm.seed, 'lossless_packing': True,
                            'num_iterations': arm.pt_steps, 'mixture': run.PT[arm.pt],
                            'fp8': False, 'eval_every': -1, **run.PT_SCHEDULE},
            'matrix_optimizer': 'muon', 'matrix_weight_decay': None, 'matrix_initial_lr': 0.02,
            'dataloader_state_dict': {'identity': identity},
            'compute_ledger': {'stages': [base_stage], 'train_flops': base_stage['flops']},
            'loop_state': {'min_val_bpb': float('inf')},  # native --eval-every=-1
            'lossless_packing': {'target_tokens': counts, 'wraps': dict.fromkeys(counts, 0)},
        })
        tuned_path = self.checkpoint_fixture('chatsft_checkpoints', arm.tuned, arm.sft_steps, {
            **common, 'batch_size': run.SFT_BATCH, 'total_batch_size': run.SFT_BATCH * run.CONTEXT,
            'user_config': {'data_seed': arm.seed, 'mixture': mix, 'require_exact_steps': True,
                            'num_iterations': arm.sft_steps, 'model_tag': arm.base, 'model_step': arm.pt_steps,
                            'load_optimizer': 1, 'require_optimizer_state': True, 'source': 'base',
                            'val_every': -1, 'eval_every': -1, **run.SFT_SCHEDULE},
            'compute_ledger': {'stages': [base_stage, tuned_stage], 'train_flops': float(arm.flops)},
        })
        lanes = {name: {'charged_positions': sft // len(roster), 'assistant_targets': 5,
                        'placed_conversations': 3, 'complete_conversations': 2, 'truncated_conversations': 1,
                        'unique_conversations': 2, 'repeated_conversations': 1} for name in roster}
        report = {'schema_version': 2, 'mode': 'preflight', 'mixture': mix, 'data_seed': arm.seed,
                  'requested_steps': arm.sft_steps, 'completed_steps': arm.sft_steps, 'source_fingerprints': sft_sources,
                  'layout': {'seq_len': run.CONTEXT, 'microbatch': run.MICRO, 'batch_size': run.SFT_BATCH,
                             'world_size': 1, 'accumulation': run.SFT_BATCH // run.MICRO},
                  'planned': {'charged_positions': sft, 'lane_rows': roster},
                  'consumed': {'charged_positions': sft, 'assistant_targets': 5 * len(roster),
                               'padding_positions': sft % len(roster), 'lanes': lanes,
                               'paid_batch_sha256_by_rank': {'0': run.decision.digest_json([arm.seed, mix])}}}
        root = self.output / arm.tuned
        write(root / 'training-preflight.json', report)
        write(root / 'training-inputs.json',
              run.training_inputs(self.cache, parent_path, root / 'training-preflight.json'))
        write(root / 'sft-exposure.json', {**report, 'mode': 'training',
                                          'checkpoint_meta_sha256': run.file_digest(tuned_path)})
        return root, tuned_path

    def test_parent_pt_schedule_tokenizer_and_parquet_identity_are_verified(self):
        arm = run.Arm('web', 'core', 42, 'screen', 'test')
        self.training_fixture(arm)
        _, meta = run.checkpoint(self.cache, 'base', arm.base, arm.pt_steps)
        run.check_pt(arm, self.cache, meta, 1)
        for path, value, error in [
            (('user_config', 'warmdown_ratio'), 0.85, 'warmdown_ratio'),
            (('dataloader_state_dict', 'identity', 'tokenizer_sha256'), '0' * 64, 'checkpoint tokenizer'),
            (('dataloader_state_dict', 'identity', 'parquet_layout_sha256'), '0' * 64, 'ordered data layout'),
        ]:
            with self.subTest(error=error):
                modified = copy.deepcopy(meta)
                node = modified
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.assertRaisesRegex(ValueError, error):
                    run.check_pt(arm, self.cache, modified, 1)

    def package_fixture(self):
        arm = run.Arm('balanced', 'core', 42, 'safe', 'test')
        root, meta = self.training_fixture(arm)
        evidence = run.evaluation_inputs(arm, self.cache, 1, root, self.panel)
        submission = self.output / 'submission'
        write(submission / 'submission.json', {'models': {'policy': 'policy'}, 'data_card': 'data_card.json',
                                               'data_manifest': 'data_manifest.json'})
        sources = [{'kind': kind, 'name': name, 'fingerprint': fingerprint, 'data_flops': 0}
                   for kind, cohort in (('pretrain', evidence['pt_stage']['data']['pretrain']),
                                        ('sft', evidence['sft_receipt']['source_fingerprints']))
                   for name, fingerprint in cohort.items()]
        write(submission / 'data_manifest.json', {'problems': [], 'sources': sources})
        write(submission / 'data_card.json', {'data_flops': 0})
        policy = submission / 'policy'
        shutil.copytree(self.cache / 'tokenizer', policy / 'tokenizer')
        shutil.copy2(meta, policy / meta.name)
        name = f'model_{arm.sft_steps:06d}.pt'
        original = meta.parent / name
        original.write_bytes(b'fixture weights')
        shutil.copy2(original, policy / name)
        return arm, evidence, submission, original

    def test_package_acceptance_pins_the_copied_model_not_just_its_metadata(self):
        arm, evidence, submission, original = self.package_fixture()
        policy = submission / 'policy'
        packaged = policy / original.name
        self.assertEqual(run.packaged_policy(arm, self.cache, submission, evidence),
                         (policy, run.file_digest(original)))
        packaged.write_bytes(b'changed weights')
        with self.assertRaisesRegex(ValueError, 'packaged model digest mismatch'):
            run.packaged_policy(arm, self.cache, submission, evidence)

    def test_package_acceptance_rejects_missing_extra_duplicate_or_stale_sources(self):
        arm, evidence, submission, _ = self.package_fixture()
        manifest_path = submission / 'data_manifest.json'
        lineage = run.read_json(manifest_path)
        sources = lineage['sources']
        for altered, error in [
            (sources[1:], 'missing.*pretrain'),
            ([*sources, {**sources[0], 'name': 'unexpected'}], 'extra.*unexpected'),
            ([*sources, sources[0]], 'duplicate sources'),
            ([*sources[:-1], {**sources[-1], 'fingerprint': '0' * 64}], 'fingerprint mismatch.*sft'),
        ]:
            with self.subTest(error=error):
                write(manifest_path, {**lineage, 'sources': altered})
                with self.assertRaisesRegex(ValueError, error):
                    run.packaged_policy(arm, self.cache, submission, evidence)
        write(manifest_path, {**lineage, 'problems': ['build changed']})
        with self.assertRaisesRegex(ValueError, 'packaged source lineage: problems'):
            run.packaged_policy(arm, self.cache, submission, evidence)
        write(manifest_path, lineage)
        write(submission / 'data_card.json', {'data_flops': 1})
        with self.assertRaisesRegex(ValueError, 'packaged data budget: data_flops'):
            run.packaged_policy(arm, self.cache, submission, evidence)

    def evaluation_fixture(self, arm, success):
        root, _ = self.training_fixture(arm)
        directory = root / 'evaluation'
        directory.mkdir()
        rows = []
        rates = {}
        for subset, ids in self.panel['membership'].items():
            family, task = subset.split('/')
            hits = len(ids) * success if isinstance(success, bool) else success.get(subset, 0)
            rates[subset] = hits / len(ids)
            rows.extend({'id': row_id, 'family': family, 'subset': task, 'correct': i < hits, 'tokens': 3,
                         'over_allowance': False, 'flops': 2.0, 'extracted': '', 'output': ''}
                        for i, row_id in enumerate(ids))
        path = directory / 'rows.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        write(directory / 'score.json', {
            'model': arm.spec(), 'config': run.decision.OFFICIAL_CONFIG,
            'budget': {'budget_flops': run.CAP, 'within_budget': True, 'total_flops': float(arm.flops), 'rl_flops': 0,
                       'pretrain_flops': float(arm.pt_steps * run.PT_BATCH * run.CONTEXT * run.D12_FLOPS_PER_POSITION),
                       'sft_flops': float(arm.sft_steps * run.SFT_BATCH * run.CONTEXT * run.D12_FLOPS_PER_POSITION)},
            'summary': {'num_problems': len(rows), 'final_score': sum(rates.values()) / len(rates),
                        'inference_flops_per_problem': 2.0,
                        'families': {family: sum(rate for key, rate in rates.items() if key.startswith(family)) / 2
                                     for family in ('math', 'code')},
                        'subsets': {key: {'n': len(ids), 'accuracy': rates[key]}
                                    for key, ids in self.panel['membership'].items()},
                        'inference_tokens_per_problem': {'mean': 3, 'max': 3, 'allowance': run.decision.ALLOWANCE,
                                                         'over_allowance': 0}},
        })
        write(directory / 'evaluation.json', {**run.evaluation_inputs(arm, self.cache, 1, root, self.panel),
             'layout': {'world_size': 1, 'batch_size': 256, 'device_type': 'cuda', 'dtype': 'torch.bfloat16',
                        'device': 'test CUDA', 'backend': 'test'},
             'rows_sha256': run.file_digest(path), 'summary_sha256': run.file_digest(directory / 'score.json')})
        return directory

    def test_standalone_preflight_is_not_training_evidence(self):
        arm = run.Arm('web', 'core', 42, 'screen', 'test')
        root, meta = self.training_fixture(arm)
        write(root / 'standalone-preflight.json', {'stale': 'observational only'})
        run.checked_training(arm, self.cache, 1, root)
        parent_meta = self.cache / 'base_checkpoints' / arm.base / f'meta_{arm.pt_steps:06d}.json'
        original = parent_meta.read_bytes()
        parent_meta.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'SFT input binding: pt_metadata_sha256'):
            run.checked_training(arm, self.cache, 1, root)
        parent_meta.write_bytes(original)
        report = run.read_json(root / 'sft-exposure.json')
        modified = copy.deepcopy(report)
        modified['completed_steps'] -= 1
        write(root / 'sft-exposure.json', modified)
        with self.assertRaisesRegex(ValueError, 'completed_steps'):
            run.checked_training(arm, self.cache, 1, root)
        modified = copy.deepcopy(report)
        modified['consumed']['paid_batch_sha256_by_rank']['0'] = 'e' * 64
        write(root / 'sft-exposure.json', modified)
        with self.assertRaisesRegex(ValueError, 'preflight SFT exposure'):
            run.checked_training(arm, self.cache, 1, root)
        write(root / 'sft-exposure.json', report)
        contents = run.read_json(meta)
        contents['compute_ledger']['stages'][-1]['flops'] *= 2
        contents['compute_ledger']['train_flops'] = 2 * run.CAP
        write(meta, contents)
        with self.assertRaisesRegex(ValueError, 'metadata digest mismatch'):
            run.checked_training(arm, self.cache, 1, root)
        write(root / 'sft-exposure.json', {**report, 'checkpoint_meta_sha256': run.file_digest(meta)})
        with self.assertRaisesRegex(ValueError, 'checkpoint stage: flops'):
            run.checked_training(arm, self.cache, 1, root)

    def test_score_refuses_full_panel_and_detects_mismatched_artifacts(self):
        with self.assertRaisesRegex(ValueError, 'registered development'):
            run.suite_digest(run.RELEASED, 'development')
        arm = run.Arm('web', 'core', 42, 'screen', 'test')
        directory = self.evaluation_fixture(arm, False)
        receipt_path = directory / 'evaluation.json'
        receipt = run.read_json(receipt_path)
        write(receipt_path, {**receipt, 'panel_sha256': '0' * 64})
        with self.assertRaisesRegex(ValueError, 'panel_sha256'):
            run.scores(arm, self.cache, 1, self.output)
        write(receipt_path, receipt)
        summary_path = directory / 'score.json'
        summary = run.read_json(summary_path)
        off_budget = copy.deepcopy(summary)
        off_budget['budget']['total_flops'] = 2 * run.CAP
        write(summary_path, off_budget)
        write(receipt_path, {**receipt, 'summary_sha256': run.file_digest(summary_path)})
        with self.assertRaisesRegex(ValueError, 'evaluation budget: total_flops'):
            run.scores(arm, self.cache, 1, self.output)
        write(summary_path, summary)
        write(receipt_path, receipt)
        rows = directory / 'rows.jsonl'
        rows.write_bytes(rows.read_bytes().split(b'\n', 1)[1])
        with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
            run.scores(arm, self.cache, 1, self.output)
        write(receipt_path, {**receipt, 'rows_sha256': run.file_digest(rows)})
        with self.assertRaisesRegex(ValueError, 'missing.*frozen items'):
            run.scores(arm, self.cache, 1, self.output)

    def test_paired_factorial_reports_task_effects_and_interaction(self):
        arms = run.plan('factorial', 'screen', 'test')
        for arm in arms:
            self.evaluation_fixture(arm, (arm.pt, arm.sft) == ('balanced', 'core'))
        result = run.paired(arms, None, 'factorial', self.cache, 1, self.output)
        self.assertEqual(result['panel_sha256'], self.panel['panel_sha256'])
        self.assertEqual(result['interaction_points']['means'], dict.fromkeys((*run.SUBSETS, 'macro'), 100))
        contrast = next(row for row in result['paired_results'] if row['candidate'] == ('balanced', 'core')
                        and row['reference'] == ('balanced', 'stock'))
        self.assertEqual(contrast['paired_seeds'][42]['candidate_points'], dict.fromkeys(run.SUBSETS, 100))
        self.assertEqual(contrast['paired_seeds'][42]['reference_points'], dict.fromkeys(run.SUBSETS, 0))
        self.assertFalse(contrast['passes_development_confirmation_rule'])

    def test_exact_paired_macro_credits_zero_wins_for_equal_count_swaps(self):
        arms = run.plan('pt', 'screen', 'tie', pt='balanced')
        for arm in arms:
            control = run.Arm('web', arm.sft, arm.seed, arm.phase, arm.run)
            self.evaluation_fixture(arm, {'math/arithmetic': 1, 'code/python_math': 75})
            self.evaluation_fixture(control, {'math/arithmetic': 0, 'code/python_math': 76})
        result, = run.paired(arms, None, 'pt', self.cache, 1, self.output)['paired_results']
        self.assertEqual(result['mean_delta_points']['macro'], 0)
        self.assertEqual(result['positive_macro_pairs'], 0)

    def test_one_axis_sweeps_reject_cross_treatment_references(self):
        for axis, pt, sft, ref, fixed in [('pt', 'code-broad', 'core', ('balanced', 'stock'), 'SFT'),
                                           ('sft', 'balanced', 'mbpp4', ('web', 'core'), 'PT')]:
            with self.subTest(axis=axis):
                arms = run.plan(axis, 'screen', 'test', pt=pt, sft=sft)
                with self.assertRaisesRegex(ValueError, f'keep the {fixed} recipe fixed'):
                    run.paired(arms, ref, axis, self.cache, 1, self.output)


if __name__ == '__main__':
    unittest.main()
