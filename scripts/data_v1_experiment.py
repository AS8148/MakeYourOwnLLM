"""Opt-in paired data experiments; the fixed safe run does not select on audit scores."""
import argparse
import json
import os
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from scripts.diagnostics import decision

DATA = 'configs/data/data_v1.json'
BASELINE = 'configs/data/baseline.json'
RUN_ID = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,59}')
KINDS = ('pretrain', 'sft')
SEED_SETS = {'screen': (42, 137), 'confirm': (271, 389, 557, 631, 797), 'safe': (42,)}
SUBSETS = tuple(decision.SUBSETS)
PT = {
    'web': 'fineweb:1',
    'balanced': 'fineweb:45,v1_finemath:30,v1_code_parse:25',
    'web-rich': 'fineweb:60,v1_finemath:25,v1_code_parse:15',
    'math-rich': 'fineweb:35,v1_finemath:40,v1_code_parse:25',
    'code-rich': 'fineweb:35,v1_finemath:30,v1_code_parse:35',
    'code-broad': 'fineweb:45,v1_finemath:30,v1_code_broad:25',
}
CORE_MATH = 'v1_gsm8k:8'
CORE_TINY = 'v1_tiny_linear:@30000,v1_tiny_broader:@10000'
CORE = f'{CORE_MATH},v1_mbpp:8,{CORE_TINY}'
LOW_MBPP = CORE.replace('v1_mbpp:8', 'v1_mbpp:4')
CALC_SHORT, CALC_OTHER = 'v1_gsm8k_short', 'v1_gsm8k_other'
GSM_SPLIT = CORE.replace(CORE_MATH, f'{CALC_SHORT}:8,{CALC_OTHER}:8')
MAGICODER_ROWS = 500
SFT = {
    'stock': 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1',
    'core': CORE,
    'gsm4': CORE.replace(CORE_MATH, 'v1_gsm8k:4'),
    'gsm-split': GSM_SPLIT,
    'calculator': GSM_SPLIT,  # source aliases only; passes are resolved after building
    'tiny-random': f'{CORE_MATH},v1_mbpp:8,v1_tiny_random:@40000',
    'tiny-linear': f'{CORE_MATH},v1_mbpp:8,v1_tiny_linear:@40000',
    'mbpp4': LOW_MBPP,
    'magicoder': LOW_MBPP + f',v1_magicoder_compact:@{MAGICODER_ROWS}',
    'magicoder-broad': LOW_MBPP + f',v1_magicoder_broad:@{MAGICODER_ROWS}',
}
SFT_CONTRASTS = {
    'stock': 'The causal stock-roster control uses the patched PT packer, explicit data order, and fixed SFT steps. '
             'Against core this changes GSM8K repetitions/eligibility, MBPP eligibility, TinyGSM selection/count '
             'and removes SmolTalk; not a component attribution.',
    'gsm4': 'Halves the GSM8K roster repetitions at unchanged SFT step count; other sources can fill freed positions.',
    'gsm-split': 'Uses the two alias-local train sets at equal repetitions to control for splitting the broad lane.',
    'calculator': 'Enriches exact one-/two-call GSM8K versus gsm-split at the same combined roster size. '
                  'Admissibility: combined paid GSM8K placements within 5%, and at least a 5-point gain in '
                  'the short lane share of those placements. These are design tolerances, not optimized cutoffs.',
    'tiny-random': 'Replaces selected TinyGSM cohorts with an equally sized catalog-only uniform draw.',
    'tiny-linear': 'Replaces the 10K broader TinyGSM allocation with additional linear rows at equal headcount.',
    'mbpp4': 'Halves the MBPP roster repetitions with no Magicoder; isolates lowering MBPP.',
    'magicoder': f'Adds {MAGICODER_ROWS} distinct compact Magicoder rows versus mbpp4 at a fixed paid cap; '
                 'displaces some paid exposure.',
    'magicoder-broad': f'Adds {MAGICODER_ROWS} distinct broad Magicoder rows versus mbpp4 at the same cap; '
                      'both Magicoder pools use the same native-token fit gate. Compare directly with magicoder '
                      'for the effect of adding the compact-selection gate.',
}
WIN_CRITERIA = {'confirm_seeds': 5, 'mean_macro_gain_points': 1,
                'max_mean_loss_points_per_task': 1, 'positive_seed_pairs': 4}
AXES = {
    'factorial': (('web', 'stock'), ('web', 'core'), ('balanced', 'stock'), ('balanced', 'core')),
    'pt': tuple((arm, 'core') for arm in PT),
    'sft': tuple(('balanced', arm) for arm in SFT),
}
# Paired arms share length, model shape and optimizer schedules. Safe is a
# separately budgeted submission candidate, not another screening replicate.
STEPS = {'screen': (2520, 80), 'confirm': (7300, 128), 'safe': (7300, 128)}
CONTEXT = 1024
PT_BATCH = 512
SFT_BATCH = 128
MICRO = 8
D12_FLOPS_PER_POSITION = 773_851_824
CAP = decision.CAP
RELEASED = Path('data/val')
PT_SCHEDULE = {'matrix_optimizer': 'muon', 'embedding_lr': 0.3, 'unembedding_lr': 0.008, 'matrix_lr': 0.02,
               'scalar_lr': 0.5, 'weight_decay': 0.28, 'warmup_steps': 40, 'muon_momentum_warmup_steps': 400,
               'warmdown_ratio': 0.65, 'final_lr_frac': 0.05}
SFT_SCHEDULE = {'embedding_lr': 0.3, 'unembedding_lr': 0.008, 'matrix_lr': 0.02, 'init_lr_frac': 0.8,
                'warmup_ratio': 0.0, 'warmdown_ratio': 0.5, 'final_lr_frac': 0.0}


def option_args(options):
    return [f'--{name.replace("_", "-")}={value}' for name, value in options.items()]


@dataclass(frozen=True)
class Arm:
    pt: str
    sft: str
    seed: int
    phase: str
    run: str

    @property
    def pt_steps(self):
        return STEPS[self.phase][0]

    @property
    def sft_steps(self):
        return STEPS[self.phase][1]

    @property
    def base(self):
        return f'{self.run}-{self.phase}-{self.pt}-{self.seed}'

    @property
    def tuned(self):
        return f'{self.base}-{self.sft}'

    @property
    def flops(self):
        return (self.pt_steps * PT_BATCH + self.sft_steps * SFT_BATCH) * CONTEXT * D12_FLOPS_PER_POSITION

    def pt_args(self):
        return [f'--seed={self.seed}', f'--data-seed={self.seed}', '--lossless-packing',
                '--depth=12', f'--max-seq-len={CONTEXT}', '--window-pattern=L', '--device-type=cuda',
                f'--mixture={PT[self.pt]}', f'--batch-size={PT_BATCH}', f'--device-batch-size={MICRO}',
                f'--num-iterations={self.pt_steps}', '--eval-every=-1', '--sample-every=-1',
                f'--model-tag={self.base}', f'--save-every={-1 if self.phase == "safe" else 1000}',
                *option_args(PT_SCHEDULE)]

    def sft_args(self, exposure, mixture):
        return [f'--model-tag={self.base}', f'--model-step={self.pt_steps}', f'--output-tag={self.tuned}',
                f'--mixture={mixture}', f'--data-seed={self.seed}', f'--max-seq-len={CONTEXT}',
                f'--batch-size={SFT_BATCH}', f'--device-batch-size={MICRO}', '--device-type=cuda',
                f'--num-iterations={self.sft_steps}', '--require-exact-steps',
                '--load-optimizer=1', '--require-optimizer-state', f'--sft-exposure={exposure}',
                '--val-every=-1', '--eval-every=-1', *option_args(SFT_SCHEDULE)]

    def spec(self):
        return f'sft:{self.tuned}:{self.sft_steps}'


def aliases(mixture):
    return {entry.partition(':')[0] for entry in mixture.split(',')}


def plan(axis, phase, run, pt=None, sft=None):
    if phase == 'safe':
        require(pt in (None, 'balanced') and sft in (None, 'core'),
                'the safe recipe is balanced/core; compare alternatives in screen or confirm')
        pairs = (('balanced', 'core'),)
    else:
        base = pt or 'balanced'
        if axis == 'sft':
            pairs = tuple((base, recipe) for recipe in SFT if sft is None or recipe == sft)
        else:
            pairs = tuple((p, s) for p, s in AXES[axis] if (pt is None or pt == p) and (sft is None or sft == s))
    if not pairs:
        raise ValueError('no arms match the selected axis and recipes')
    arms = [Arm(p, s, seed, phase, run) for p, s in pairs for seed in SEED_SETS[phase]]
    for arm in arms:
        require_budget(arm)
    return arms


def module(name, args, nproc=1):
    launcher = [sys.executable, '-m'] if nproc == 1 else [
        sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc-per-node={nproc}', '-m',
    ]
    subprocess.run([*launcher, 'scripts.' + name, *args], check=True)


require = decision.require
read_json = decision.read_object
file_digest = decision.sha256


def require_budget(arm):
    require(arm.flops <= CAP, 'planned training exceeds the course budget')


def check_ranks(ranks):
    require(ranks > 0 and SFT_BATCH % (MICRO * ranks) == 0 and MICRO * ranks * 2 <= SFT_BATCH,
            'ranks must divide the fixed batch layout and allow at least two accumulation steps')


def runtime(ranks, arm):
    import torch
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.gpt import GPT, build_model_config

    check_ranks(ranks)
    require_budget(arm)
    require(torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.device_count() >= ranks,
            f'{ranks} visible CUDA devices are required')
    require(ranks == 1 or torch.distributed.is_nccl_available(), 'distributed CUDA training requires NCCL')
    require(COMPUTE_DTYPE == torch.bfloat16
            and all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(ranks)),
            'native CUDA BF16 (Ampere or newer) is required')
    layout = decision._official_layout('cuda', ranks)
    with torch.device('meta'):
        model = GPT(build_model_config(depth=12, max_seq_len=CONTEXT, window_pattern='L'))
    require(model.estimate_flops() == D12_FLOPS_PER_POSITION, 'native d12 FLOP estimate differs from the registered plan')
    return layout


def fields(mapping, expected, what):
    for key, value in expected.items():
        require(mapping.get(key) == value, f'{what}: {key} differs from the planned value')


def digest_pin(path, expected, what):
    require(decision.digest(expected) and file_digest(path) == expected, f'{what} digest mismatch: {path}')


def integer_fields(mapping, names):
    return set(mapping) == set(names) and all(decision.count(v) for v in mapping.values())


def stamped_source(cache, kind, spec):
    if 'filter' not in spec:
        return spec
    module_name, _, _ = spec['filter'].partition(':')
    module_file = Path(*module_name.split('.')).with_suffix('.py')
    inputs = {module_file.as_posix(): file_digest(module_file)}
    if kind == 'sft':
        for path in (Path('nanochat/rl_exclude.json'), Path('tasks/eval_suite.py'),
                     Path('tasks') / f'{spec["registry"]}.py'):
            inputs[path.as_posix()] = file_digest(path)
        if spec['registry'] == 'magicoder':
            tokenizer_file = Path('nanochat/tokenizer.py')
            inputs[tokenizer_file.as_posix()] = file_digest(tokenizer_file)
            inputs['fixed_tokenizer.pkl'] = tokenizer_identity(cache)['tokenizer.pkl']
    return {**spec, 'selection_inputs': inputs, 'selection_sha256': decision.digest_json(inputs)}


def source_spec(cache, kind, alias):
    spec = read_json(Path(DATA))[kind].get(alias)
    if spec is None:
        return read_json(Path(BASELINE))[kind][alias]
    return stamped_source(cache, kind, spec)


def source_path(cache, kind, alias):
    root = cache / 'data'
    return root / alias if kind == 'pretrain' else root / kind / alias


def source_manifest(cache, kind, alias):
    from nanochat.datapipe import PIPELINE_VERSION

    source = source_path(cache, kind, alias)
    manifest = read_json(source / 'manifest.json')
    require(manifest.get('spec') == source_spec(cache, kind, alias),
            f'{kind}/{alias} has a stale or unstamped build; run build --execute in its dedicated cache')
    suites = [{'file': name, 'dir': RELEASED.name, 'sha256': pin}
              for name, pin in sorted(decision.RELEASED_SHA256.items())]
    fields(manifest['decontamination'], {'suites': suites}, f'{kind}/{alias} decontamination')
    fields(manifest, {'name': alias, 'kind': kind, 'pipeline_version': PIPELINE_VERSION}, 'compiled source')
    if kind == 'pretrain':
        require(len(manifest['inputs']) == manifest['spec']['num_shards'],
                f'{alias} did not build from its registered raw shard count')
        actual = {f'{split}/{path.name}': path for split in ('train', 'val')
                  for path in (source / split).glob('*.parquet')}
        require(any(name.startswith('train/') for name in actual), f'{alias} has no native PT train shards')
    else:
        actual = {name: source / name for name in ('train.jsonl', 'val.jsonl') if (source / name).exists()}
        require('train.jsonl' in actual, f'{alias} has no native SFT train file')
    declared = {entry['file']: entry for entry in manifest['outputs']}
    require(len(declared) == len(manifest['outputs']) and declared.keys() == actual.keys(),
            f'{kind}/{alias} manifest and loader file rosters differ')
    for name, path in actual.items():
        entry = declared[name]
        require(path.is_file() and path.stat().st_size == entry['bytes'] and decision.digest(entry['content_sha256']),
                f'{kind}/{alias} compiled output size or digest metadata is invalid: {name}')
    # The native manifest binds declared document hashes, independent of encoding;
    # do not re-decode the full corpus to check its recorded fingerprint.
    pin = {'spec': manifest['spec'], 'version': PIPELINE_VERSION,
           'outputs': [(entry['file'], entry['content_sha256']) for entry in manifest['outputs']]}
    require(manifest['fingerprint'] == sha256(json.dumps(pin, sort_keys=True).encode()).hexdigest(),
            f'{kind}/{alias} manifest fingerprint does not bind its recorded files')
    return manifest


def fingerprints(cache, kind, names):
    found = {name: source_manifest(cache, kind, name)['fingerprint'] for name in names}
    require(all(decision.digest(value) for value in found.values()), f'invalid {kind} source fingerprints')
    return found


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as out:
        json.dump(value, out, allow_nan=False, indent=2)
        out.write('\n')


def cache_dir():
    root = os.environ.get('NANOCHAT_BASE_DIR')
    if not root:
        raise ValueError('set NANOCHAT_BASE_DIR to a dedicated experiment cache')
    return Path(root).resolve()


def checkpoint(cache, kind, tag, step):
    folder = 'base_checkpoints' if kind == 'base' else 'chatsft_checkpoints'
    directory = cache / folder / tag
    require((directory / f'model_{step:06d}.pt').is_file(), f'missing {kind} checkpoint {tag}:{step}')
    path = directory / f'meta_{step:06d}.json'
    # Native PT writes Infinity for the untouched minimum validation loss
    # when evaluation is disabled. The stage counters below are still exact.
    meta = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=decision._unique_object)
    fields(meta, {'step': step}, f'{kind} checkpoint {tag}')
    return path, meta


def check_optimizer_shards(directory, step, ranks):
    prefix = f'optim_{step:06d}_rank'
    expected = {f'{prefix}{rank}.pt' for rank in range(ranks)}
    found = {path.name for path in directory.glob(f'{prefix}*.pt')}
    require(found == expected,
            f'PT optimizer shard roster differs: missing {sorted(expected - found)}, extra {sorted(found - expected)}')
    import torch

    for name in sorted(expected):
        path = directory / name
        require(path.is_file(), f'PT optimizer shard is not a regular file: {path}')
        try:
            # Inspect archive/optimizer structure without materializing tensor
            # payloads. The native warm start actually loads and applies them.
            state = torch.load(path, map_location='meta', weights_only=True, mmap=True)
        except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f'unreadable PT optimizer shard: {path}') from exc
        require(isinstance(state, dict) and isinstance(state.get('state'), dict)
                and isinstance(state.get('param_groups'), list) and state['param_groups'],
                f'invalid PT optimizer shard: {path}')


def tokenizer_identity(cache):
    path = cache / 'tokenizer' / 'data-v1.json'
    identity = read_json(path)
    fields(identity, {'fineweb': fingerprints(cache, 'pretrain', ('fineweb',))['fineweb']}, 'tokenizer origin')
    for name in ('tokenizer.pkl', 'token_bytes.pt'):
        digest_pin(path.parent / name, identity[name], 'tokenizer')
    return identity


def claim_build_cache(cache):
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / '.data-v1-build.json'
    owner = {'profile': 'data-v1'}
    if marker.exists():
        fields(read_json(marker), owner, 'experiment cache ownership')
    else:
        existing = {path.name for path in cache.iterdir()}
        require(existing <= {'raw', 'task_data'},
                'refusing to build in a nonempty unowned cache; use a fresh data-v1 cache')
        write_json(marker, owner)


def build(arms, workers):
    cache = cache_dir()
    partitions()  # validate the immutable decontamination suite before building
    remaining = set().union(*(aliases(PT[a.pt]) | aliases(SFT[a.sft]) for a in arms))
    specs = {path: read_json(Path(path)) for path in (BASELINE, DATA)}
    available = set().union(*(spec['pretrain'].keys() | spec['sft'].keys() for spec in specs.values()))
    require(remaining <= available, f'arm sources absent from both configs: {sorted(remaining - available)}')
    claim_build_cache(cache)
    if (cache / 'tokenizer').exists():
        tokenizer_identity(cache)
    module('prepare_data', [f'--config={DATA}', '--only=fineweb', f'--num-workers={workers}'])
    remaining.remove('fineweb')
    tokenizer = cache / 'tokenizer'
    if tokenizer.exists():
        tokenizer_identity(cache)
    else:
        tokenizer.mkdir()
        module('tok_train', [])
        write_json(tokenizer / 'data-v1.json', {
            'fineweb': fingerprints(cache, 'pretrain', ('fineweb',))['fineweb'],
            **{name: file_digest(tokenizer / name) for name in ('tokenizer.pkl', 'token_bytes.pt')},
        })
    for config, spec in specs.items():
        names = remaining & (spec['pretrain'].keys() | spec['sft'].keys())
        if not names:
            continue
        command = ['--only=' + ','.join(sorted(names)), f'--num-workers={workers}']
        if config == DATA:
            stamped = {kind: {name: stamped_source(cache, kind, source) for name, source in spec[kind].items()
                              if name in names} for kind in KINDS}
            with tempfile.TemporaryDirectory(prefix='data-v1-catalog-') as directory:
                resolved = Path(directory) / 'config.json'
                write_json(resolved, stamped)
                module('prepare_data', [f'--config={resolved}', *command])
        else:
            module('prepare_data', [f'--config={config}', *command])
        for kind in KINDS:
            for name in names & spec[kind].keys():
                source_manifest(cache, kind, name)
        remaining -= names


def check_stage(stage, kind, tag, step, batch, data, **extra):
    positions = step * batch * CONTEXT
    fields(stage, {'stage': kind, 'model_tag': tag, 'step': step, 'tokens': positions, 'data': data,
                   'flops': float(positions * D12_FLOPS_PER_POSITION), **extra}, 'checkpoint stage')
    require(bool(stage.get('uid')), 'checkpoint stage has no identity')


def check_pt(arm, cache, meta, ranks, step=None):
    step = arm.pt_steps if step is None else step
    fields(meta['user_config'], {'seed': arm.seed, 'data_seed': arm.seed, 'lossless_packing': True,
                                 'num_iterations': arm.pt_steps, 'mixture': PT[arm.pt],
                                 'fp8': False, 'eval_every': -1, **PT_SCHEDULE}, 'PT checkpoint options')
    fields(meta, {'batch_size': PT_BATCH, 'device_batch_size': MICRO, 'max_seq_len': CONTEXT,
                  'world_size': ranks, 'total_batch_size': PT_BATCH * CONTEXT}, 'PT checkpoint layout')
    fields(meta.get('dataloader_state_dict', {}).get('identity', {}),
           {'tokenizer_sha256': tokenizer_identity(cache)['tokenizer.pkl']}, 'PT checkpoint tokenizer')
    fields(meta['model_config'], {'n_layer': 12, 'sequence_len': CONTEXT, 'vocab_size': 32768,
                                 'window_pattern': 'L', 'n_embd': 768, 'n_head': 6, 'n_kv_head': 6,
                                 'mlp_type': 'relu2', 'shared_depth': False, 'full_depth_cycle': False,
                                 'mid_depth_read': False, 'laplacian_heads': 0, 'rope_base': 100000.0,
                                 'qk_norm': True, 'qk_scale': 1.2, 'attn_output_init_std': 0.0,
                                 'mlp_output_init_std': 0.0, 'logit_softcap': 15.0}, 'PT model shape')
    fields(meta, {'matrix_optimizer': PT_SCHEDULE['matrix_optimizer'], 'matrix_weight_decay': None,
                  'matrix_initial_lr': PT_SCHEDULE['matrix_lr']}, 'resolved PT optimizer')
    weights = {name: int(weight) for name, weight in (part.split(':') for part in PT[arm.pt].split(','))}
    from nanochat.dataloader import ordered_data_identity

    manifests = {name: source_manifest(cache, 'pretrain', name) for name in weights}
    paths = {name: sorted(source_path(cache, 'pretrain', name) / entry['file'] for entry in manifest['outputs']
                          if entry['file'].startswith('train/')) for name, manifest in manifests.items()}
    layout = ordered_data_identity(paths, cache / 'tokenizer' / 'tokenizer.pkl')
    fields(meta['dataloader_state_dict']['identity'], layout, 'PT checkpoint ordered data layout')
    counts = meta['lossless_packing']['target_tokens']
    total = step * PT_BATCH * CONTEXT
    require(integer_fields(counts, weights) and sum(counts.values()) == total,
            'PT checkpoint did not record every delivered target')
    require(integer_fields(meta['lossless_packing']['wraps'], weights), 'PT wraps were not recorded by lane')
    require(all(abs(counts[name] / total - weight / sum(weights.values())) <= 0.01 for name, weight in weights.items()),
            'delivered PT mixture was more than one percentage point from its target')
    ledger = meta['compute_ledger']
    require(len(ledger['stages']) == 1, 'PT must be a fresh training stage')
    stage = ledger['stages'][0]
    check_stage(stage, 'base_train', arm.base, step, PT_BATCH,
                {'pretrain': {name: manifest['fingerprint'] for name, manifest in manifests.items()}}, init_from=None)
    fields(ledger, {'train_flops': stage['flops']}, 'PT ledger')
    return stage


def train_pt(arm, cache, ranks, resume):
    require_budget(arm)
    tokenizer_identity(cache)
    fingerprints(cache, 'pretrain', aliases(PT[arm.pt]))
    directory = cache / 'base_checkpoints' / arm.base
    if resume is None:
        directory.mkdir(parents=True)
    else:
        require(0 < resume < arm.pt_steps, 'resume step must be between zero and the planned endpoint')
        _, meta = checkpoint(cache, 'base', arm.base, resume)
        check_pt(arm, cache, meta, ranks, resume)
        for path in directory.iterdir():
            numbered = re.match(r'(?:model|meta|optim)_(\d+)', path.name)
            require(not numbered or int(numbered[1]) <= resume, f'resume would replace existing files: {path}')
    module('base_train', arm.pt_args() + ([f'--resume-from-step={resume}'] if resume is not None else []), ranks)
    _, meta = checkpoint(cache, 'base', arm.base, arm.pt_steps)
    check_pt(arm, cache, meta, ranks)


def calculator_mixture(short, other):
    require(short > 0 and other > 0, 'both calculator train lanes must have eligible rows')
    # Move half the gap to all-short, or increase short exposure by 50%,
    # whichever is smaller. Keep the total number of GSM8K occurrences fixed.
    extra = min(4 * short, 4 * other)

    def passes(occurrences, size):
        copies, rem = divmod(occurrences, size)
        return str(copies) if not rem else repr(copies + (rem + 0.5) / size)

    return CORE.replace(CORE_MATH, f'{CALC_SHORT}:{passes(8 * short + extra, short)},'
                        f'{CALC_OTHER}:{passes(8 * other - extra, other)}')


def resolved_mixture(arm, cache):
    if arm.sft != 'calculator':
        return SFT[arm.sft]
    return calculator_mixture(*(source_manifest(cache, 'sft', name)['counts']['train']
                                for name in (CALC_SHORT, CALC_OTHER)))


def expected_roster(cache, mixture):
    counts = {}
    for part in mixture.split(','):
        name, weight = part.split(':')
        rows = source_manifest(cache, 'sft', name)['counts']['train']
        if weight.startswith('@'):
            count = int(weight[1:])
            require(rows >= count, f'{name} has {rows:,} eligible rows; the recipe needs {count:,} distinct rows')
        else:
            epochs = float(weight)
            full = int(epochs)
            count = rows * full
            if epochs > full:
                count += max(1, int((epochs - full) * rows))
        require(count > 0, f'{name} has no eligible roster rows')
        counts[name] = count
    return counts


def check_exposure(arm, cache, ranks, report, mode):
    mixture = resolved_mixture(arm, cache)
    positions = arm.sft_steps * SFT_BATCH * CONTEXT
    roster = expected_roster(cache, mixture)
    fields(report, {
        'schema_version': 2, 'mode': mode, 'mixture': mixture, 'data_seed': arm.seed,
        'requested_steps': arm.sft_steps, 'completed_steps': arm.sft_steps,
        'layout': dict(seq_len=CONTEXT, microbatch=MICRO, batch_size=SFT_BATCH, world_size=ranks,
                       accumulation=SFT_BATCH // (MICRO * ranks)),
        'source_fingerprints': fingerprints(cache, 'sft', roster),
        'planned': {'charged_positions': positions, 'lane_rows': roster},
    }, 'SFT exposure')
    paid = report['consumed']
    digests = paid.get('paid_batch_sha256_by_rank')
    require(isinstance(digests, dict) and set(digests) == {str(rank) for rank in range(ranks)}
            and all(decision.digest(d) for d in digests.values()),
            'SFT exposure must bind the ordered paid batches for every rank')
    lanes = paid['lanes']
    require(set(lanes) == set(roster), 'paid SFT receipt has the wrong source lanes')
    for name, lane in lanes.items():
        require(integer_fields(lane, ('charged_positions', 'assistant_targets', 'placed_conversations',
                                       'complete_conversations', 'truncated_conversations', 'unique_conversations',
                                       'repeated_conversations')), f'invalid SFT counters for {name}')
        placed = lane['placed_conversations']
        require(0 < lane['assistant_targets'] <= lane['charged_positions']
                and 0 < lane['unique_conversations'] <= min(placed, roster[name])
                and lane['complete_conversations'] + lane['truncated_conversations'] == placed
                and lane['unique_conversations'] + lane['repeated_conversations'] == placed,
                f'inconsistent or absent paid SFT exposure for {name}')
    require(decision.count(paid['padding_positions']), 'invalid SFT padding count')
    fields(paid, {'charged_positions': positions,
                  'assistant_targets': sum(lane['assistant_targets'] for lane in lanes.values())}, 'paid SFT total')
    require(sum(lane['charged_positions'] for lane in lanes.values()) + paid['padding_positions'] == positions,
            'SFT lanes and padding do not sum to all charged positions')


def sft_preflight(arm, cache, ranks, path):
    mixture = resolved_mixture(arm, cache)
    expected_roster(cache, mixture)  # fail fast before tokenizing any rows
    require(not path.exists(), f'preflight output already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    module('data_v1_sft', [arg for arg in arm.sft_args(path, mixture)
                           if arg.startswith(('--mixture=', '--data-seed=', '--max-seq-len=',
                                              '--batch-size=', '--device-batch-size=', '--num-iterations=',
                                              '--sft-exposure='))] + [f'--world-size={ranks}'])
    report = read_json(path)
    check_exposure(arm, cache, ranks, report, 'preflight')
    return report


def calculator_control(candidate, control):
    calc_lanes = (CALC_SHORT, CALC_OTHER)
    planned = [sum(r['planned']['lane_rows'][name] for name in calc_lanes) for r in (candidate, control)]
    require(planned[0] == planned[1], 'calculator contrast changed the GSM8K roster size')
    a, a_other, b, b_other = (r['consumed']['lanes'][name]['placed_conversations']
                              for r in (candidate, control) for name in calc_lanes)
    total, baseline = a + a_other, b + b_other
    require(total > 0 and baseline > 0 and 100 * abs(total - baseline) <= 5 * baseline,
            'calculator contrast has materially unmatched paid GSM8K rows (over 5%)')
    require(20 * (a * baseline - b * total) >= total * baseline,
            'calculator contrast did not raise the paid short-calculator share by at least 5 points')


def checked_training(arm, cache, ranks, output):
    path, meta = checkpoint(cache, 'sft', arm.tuned, arm.sft_steps)
    preflight = read_json(output / 'training-preflight.json')
    measured = read_json(output / 'sft-exposure.json')
    check_exposure(arm, cache, ranks, preflight, 'preflight')
    check_exposure(arm, cache, ranks, measured, 'training')
    fields(measured, {key: preflight[key] for key in ('planned', 'consumed', 'source_fingerprints')},
           'training and preflight SFT exposure')
    digest_pin(path, measured['checkpoint_meta_sha256'], 'training receipt checkpoint metadata')
    ledger = meta['compute_ledger']
    require(len(ledger['stages']) == 2, 'experiment needs exactly one fresh PT stage and one SFT stage')
    base, tuned = ledger['stages']
    suffix = f'-{arm.phase}-{arm.pt}-{arm.seed}'
    require(base['model_tag'].endswith(suffix), 'SFT checkpoint has an incompatible PT parent')
    source = Arm(arm.pt, arm.sft, arm.seed, arm.phase, base['model_tag'][:-len(suffix)])
    require(RUN_ID.fullmatch(source.run) is not None, 'invalid PT parent run ID in SFT checkpoint')
    parent_path, parent_meta = checkpoint(cache, 'base', source.base, arm.pt_steps)
    require(check_pt(source, cache, parent_meta, ranks) == base, 'SFT ledger does not match the PT checkpoint')
    fields(read_json(output / 'training-inputs.json'),
           training_inputs(cache, parent_path, output / 'training-preflight.json'), 'SFT input binding')
    fields(meta, {'batch_size': SFT_BATCH, 'device_batch_size': MICRO, 'max_seq_len': CONTEXT,
                  'total_batch_size': SFT_BATCH * CONTEXT, 'model_config': parent_meta['model_config']},
           'SFT checkpoint layout')
    fields(meta['user_config'], {'data_seed': arm.seed, 'mixture': measured['mixture'], 'require_exact_steps': True,
                                 'num_iterations': arm.sft_steps, 'model_tag': source.base,
                                 'model_step': arm.pt_steps, 'load_optimizer': 1, 'require_optimizer_state': True,
                                 'source': 'base', 'val_every': -1, 'eval_every': -1, **SFT_SCHEDULE},
           'SFT checkpoint options')
    check_stage(tuned, 'sft', arm.tuned, arm.sft_steps, SFT_BATCH, {'sft': measured['source_fingerprints']},
                mixture=measured['mixture'], parent=f'base:{source.base}:{arm.pt_steps}')
    fields(ledger, {'train_flops': float(arm.flops)}, 'SFT ledger')
    require_budget(arm)
    return path, measured, parent_path, parent_meta


def training_inputs(cache, parent_path, preflight_path):
    return {'pt_metadata_sha256': file_digest(parent_path), 'preflight_sha256': file_digest(preflight_path),
            'tokenizer': tokenizer_identity(cache)}


def train_sft(arm, cache, ranks, output, parent_run=None):
    source = Arm(arm.pt, arm.sft, arm.seed, arm.phase, parent_run or arm.run)
    parent_path, parent_meta = checkpoint(cache, 'base', source.base, arm.pt_steps)
    check_pt(source, cache, parent_meta, ranks)
    check_optimizer_shards(parent_path.parent, arm.pt_steps, ranks)
    destination = cache / 'chatsft_checkpoints' / arm.tuned
    require(not destination.exists(), f'{destination} already exists')
    exposure_path = output / 'sft-exposure.json'
    require(not exposure_path.exists(), f'{exposure_path} already exists')
    preflight_path = output / 'training-preflight.json'
    expected = sft_preflight(arm, cache, ranks, preflight_path)
    if arm.sft == 'calculator':
        split = Arm(arm.pt, 'gsm-split', arm.seed, arm.phase, arm.run)
        control = sft_preflight(split, cache, ranks, output / 'calculator-control-preflight.json')
        calculator_control(expected, control)
    destination.mkdir(parents=True)
    write_json(output / 'training-inputs.json', training_inputs(cache, parent_path, preflight_path))
    args = arm.sft_args(exposure_path, expected['mixture'])
    args[0] = f'--model-tag={source.base}'
    module('chat_sft', args, ranks)
    checked_training(arm, cache, ranks, output)


@lru_cache(maxsize=1)
def partitions():
    return decision.build_partitions(RELEASED)


def development_panel(output):
    manifest, bodies = partitions()
    output.mkdir(parents=True)
    for name, data in bodies['development'].items():
        with (output / name).open('xb') as stream:
            stream.write(data)
    write_json(output / 'panel.json', manifest['panels']['development'])


def suite_digest(suite, panel_name):
    panel = partitions()[0]['panels'][panel_name]
    actual = {p.name: file_digest(p) for p in suite.iterdir()
              if p.match('math_*.jsonl') or p.match('code_*.jsonl')}
    require(actual == panel['file_sha256'], f'evaluation must use the registered {panel_name} panel')
    return panel


def validate_eval(arm, panel, directory, rows_pin=None, *, model=None):
    summary = read_json(directory / 'score.json')
    fields(summary, {'model': model or arm.spec()}, 'evaluation checkpoint')
    budget = summary['budget']
    fields(budget, {'budget_flops': CAP, 'pretrain_flops': float(arm.pt_steps * PT_BATCH * CONTEXT * D12_FLOPS_PER_POSITION),
                    'sft_flops': float(arm.sft_steps * SFT_BATCH * CONTEXT * D12_FLOPS_PER_POSITION),
                    'rl_flops': 0, 'total_flops': float(arm.flops), 'within_budget': True}, 'evaluation budget')
    rows = decision.read_official_rows(directory / 'rows.jsonl', panel,
                                      **({'sha256_pin': rows_pin} if rows_pin is not None else {}))
    return decision.validate_official(summary, rows)


def evaluation_inputs(arm, cache, ranks, output, panel):
    meta_path, measured, pt_path, pt = checked_training(arm, cache, ranks, output)
    return {
        'checkpoint': arm.spec(), 'metadata_sha256': file_digest(meta_path), 'tokenizer': tokenizer_identity(cache),
        'pt_metadata_sha256': file_digest(pt_path),
        'preflight_sha256': file_digest(output / 'training-preflight.json'),
        'training_inputs_sha256': file_digest(output / 'training-inputs.json'),
        'sft_exposure_sha256': file_digest(output / 'sft-exposure.json'),
        'suite_files': panel['file_sha256'], 'panel_sha256': panel['panel_sha256'],
        'train_flops': arm.flops, 'pt_stage': pt['compute_ledger']['stages'][0],
        'pt_delivered': pt['lossless_packing'], 'sft_receipt': measured, 'ranks': ranks,
    }


def check_packaged_data(submission, pretrain, sft):
    lineage = read_json(submission / 'data_manifest.json')
    fields(lineage, {'problems': []}, 'packaged source lineage')
    sources = lineage['sources']
    actual = {(source['kind'], source['name']): source['fingerprint'] for source in sources}
    require(len(actual) == len(sources), 'packaged source lineage has duplicate sources')
    expected = {(kind, name): pin for kind, cohort in (('pretrain', pretrain), ('sft', sft))
                for name, pin in cohort.items()}
    missing, extra = expected.keys() - actual.keys(), actual.keys() - expected.keys()
    require(not missing and not extra,
            f'packaged source lineage roster differs: missing {sorted(missing)}, extra {sorted(extra)}')
    mismatched = sorted(key for key, pin in expected.items() if actual[key] != pin)
    require(not mismatched, f'packaged source lineage fingerprint mismatch: {mismatched}')
    card = read_json(submission / 'data_card.json')
    fields(card, {'data_flops': sum(source['data_flops'] for source in sources)}, 'packaged data budget')


def packaged_policy(arm, cache, submission, prepared):
    fields(read_json(submission / 'submission.json'), {'models': {'policy': 'policy'},
           'data_card': 'data_card.json', 'data_manifest': 'data_manifest.json'}, 'safe submission')
    check_packaged_data(submission, prepared['pt_stage']['data']['pretrain'],
                         prepared['sft_receipt']['source_fingerprints'])
    policy = submission / 'policy'
    model = f'model_{arm.sft_steps:06d}.pt'
    require({path.name for path in policy.glob('model_*.pt')} == {model}, 'package must have its exact SFT checkpoint')
    metadata = policy / f'meta_{arm.sft_steps:06d}.json'
    digest_pin(metadata, prepared['metadata_sha256'], 'packaged metadata')
    for file in ('tokenizer.pkl', 'token_bytes.pt'):
        digest_pin(policy / 'tokenizer' / file, prepared['tokenizer'][file], 'packaged tokenizer')
    model_hash = file_digest(cache / 'chatsft_checkpoints' / arm.tuned / model)
    digest_pin(policy / model, model_hash, 'packaged model')
    return policy, model_hash


def score(arm, cache, ranks, output, suite, panel_name, *, submission=None):
    decision.check_course_files(decision.EVALUATOR_COURSE_PATHS)
    panel = suite_digest(suite, panel_name)
    prepared = evaluation_inputs(arm, cache, ranks, output, panel)
    model = arm.spec()
    selector = [f'--model={model}']
    eval_ranks = ranks
    subject = {}
    if submission is not None:
        policy, model_hash = packaged_policy(arm, cache, submission, prepared)
        model = str(policy)
        subject = {'submission': str(submission), 'packaged_model_sha256': model_hash}
        selector = [f'--submission={submission}']
        eval_ranks = 1
    layout = runtime(eval_ranks, arm)
    directory = output / ('acceptance' if panel_name == 'full' else 'evaluation')
    directory.mkdir()
    module('evaluate', [*selector, f'--suite={suite}', '--device-type=cuda', '--batch-size=256',
                        f'--output={directory / "score.json"}', f'--save-outputs={directory / "rows.jsonl"}'], eval_ranks)
    suite_digest(suite, panel_name)
    require(prepared == evaluation_inputs(arm, cache, ranks, output, panel), 'evaluation inputs changed during scoring')
    counts = validate_eval(arm, panel, directory, model=model)
    write_json(directory / 'evaluation.json', {
        **prepared, **subject, 'evaluated_model': model, 'layout': layout,
        'summary_sha256': file_digest(directory / 'score.json'),
        'rows_sha256': file_digest(directory / 'rows.jsonl'),
    })
    print(json.dumps({'checkpoint': model, 'layout': layout, 'panel_sha256': panel['panel_sha256'],
                      'scores': counts}, indent=2))


def scores(arm, cache, ranks, output):
    panel = partitions()[0]['panels']['development']
    root = output / arm.tuned
    directory = root / 'evaluation'
    receipt = read_json(directory / 'evaluation.json')
    digests = evaluation_inputs(arm, cache, ranks, root, panel)
    fields(receipt, digests, 'evaluation input receipt')
    fields(receipt['layout'], {'world_size': ranks, 'batch_size': 256, 'device_type': 'cuda'}, 'evaluation layout')
    require(decision.digest(receipt['rows_sha256']), 'invalid evaluation rows digest')
    digest_pin(directory / 'score.json', receipt['summary_sha256'], 'evaluation summary')
    counts = validate_eval(arm, panel, directory, receipt['rows_sha256'])
    return {task: Fraction(100 * row['correct'], row['n']) for task, row in counts.items()}, receipt


def paired(arms, reference, axis, cache, ranks, output):
    @lru_cache(maxsize=None)
    def result(pt, sft, seed):
        return scores(Arm(pt, sft, seed, arms[0].phase, arms[0].run), cache, ranks, output)

    def contrast(candidate, control, seed):
        scores_a, a = result(*candidate, seed)
        scores_b, b = result(*control, seed)
        fields(a, {k: b[k] for k in ('panel_sha256', 'layout', 'tokenizer', 'train_flops')}, 'paired evaluation')
        for first, second in ((a['pt_stage']['data']['pretrain'], b['pt_stage']['data']['pretrain']),
                              (a['sft_receipt']['source_fingerprints'], b['sft_receipt']['source_fingerprints'])):
            require(all(first[k] == second[k] for k in first.keys() & second.keys()),
                    'paired arms used different builds of a shared source')
        require(candidate[0] != control[0] or
                (a['pt_stage'], a['pt_metadata_sha256']) == (b['pt_stage'], b['pt_metadata_sha256']),
                'an SFT-only contrast must share the exact PT checkpoint')
        if candidate[1] == control[1]:
            fields(a['sft_receipt'], {key: b['sft_receipt'][key] for key in ('planned', 'consumed')},
                   'PT-only contrast SFT exposure')
        if candidate[1] == 'calculator':
            require(control[1] == 'gsm-split' and candidate[0] == control[0],
                    'calculator enrichment must use the matching gsm-split reference')
            calculator_control(a['sft_receipt'], b['sft_receipt'])
        delta = {k: scores_a[k] - scores_b[k] for k in SUBSETS}
        return {'candidate_points': scores_a, 'reference_points': scores_b,
                'delta_points': {**delta, 'macro': statistics.mean(delta.values())},
                'candidate_exposure': {'pretrain': a['pt_delivered'], 'sft': a['sft_receipt']['consumed']},
                'reference_exposure': {'pretrain': b['pt_delivered'], 'sft': b['sft_receipt']['consumed']}}

    seeds = SEED_SETS[arms[0].phase]
    candidates = list(dict.fromkeys((a.pt, a.sft) for a in arms))
    factorial = reference is None and axis == 'factorial' and set(candidates) == set(AXES['factorial'])
    if factorial:
        pairs = [(('web', 'core'), ('web', 'stock')), (('balanced', 'core'), ('balanced', 'stock')),
                 (('balanced', 'stock'), ('web', 'stock')), (('balanced', 'core'), ('web', 'core')),
                 (('balanced', 'core'), ('web', 'stock'))]
    else:
        pairs = []
        for pt, sft in candidates:
            if axis == 'pt':
                default = ('balanced' if pt in ('web-rich', 'math-rich', 'code-rich', 'code-broad') else 'web', sft)
            elif axis == 'sft':
                default = (pt, {'magicoder': 'mbpp4', 'magicoder-broad': 'mbpp4',
                                'calculator': 'gsm-split'}.get(sft, 'core'))
            else:
                default = ('web', 'stock')
            control = reference or default
            if (pt, sft) != control:
                pairs.append(((pt, sft), control))
            if reference is None and axis == 'sft' and sft == 'magicoder' and (pt, 'magicoder-broad') in candidates:
                pairs.append(((pt, sft), (pt, 'magicoder-broad')))
    require(pairs, 'no nontrivial paired contrasts')
    results = []
    for candidate, control in pairs:
        require(axis != 'pt' or candidate[1] == control[1], 'a PT sweep reference must keep the SFT recipe fixed')
        require(axis != 'sft' or candidate[0] == control[0], 'an SFT sweep reference must keep the PT recipe fixed')
        data = {seed: contrast(candidate, control, seed) for seed in seeds}
        means = {k: statistics.mean(v['delta_points'][k] for v in data.values()) for k in (*SUBSETS, 'macro')}
        macro = [v['delta_points']['macro'] for v in data.values()]
        criteria = WIN_CRITERIA
        results.append({'candidate': candidate, 'reference': control, 'paired_seeds': data, 'mean_delta_points': means,
                        'contrast_scope': ('combined_recipe' if candidate[0] != control[0] and candidate[1] != control[1]
                                           else 'single_stage'),
                        'macro_seed_sd': statistics.stdev(macro), 'positive_macro_pairs': sum(x > 0 for x in macro),
                        'passes_development_confirmation_rule': len(seeds) == criteria['confirm_seeds']
                        and means['macro'] >= criteria['mean_macro_gain_points']
                        and all(means[k] >= -criteria['max_mean_loss_points_per_task'] for k in SUBSETS)
                        and sum(x > 0 for x in macro) >= criteria['positive_seed_pairs']})
    report = {
        'panel_sha256': partitions()[0]['panels']['development']['panel_sha256'], 'paired_results': results,
        'sft_contrasts': SFT_CONTRASTS,
        'win_criteria': WIN_CRITERIA,
        'scope': 'Development evidence only. Screened on two seeds, confirmed on five different seeds. '
                 'Does not certify audit or out-of-sample results.',
    }
    if factorial:
        left, right = (result['paired_seeds'] for result in results[:2])
        effects = {seed: {task: right[seed]['delta_points'][task] - left[seed]['delta_points'][task]
                          for task in (*SUBSETS, 'macro')} for seed in seeds}
        report['interaction_points'] = {
            'balanced_minus_web_sft_effect': effects,
            'means': {task: statistics.mean(row[task] for row in effects.values()) for task in (*SUBSETS, 'macro')},
        }
    return report


def package(arm, cache, ranks, output, submission, team):
    decision.check_course_files(decision.EVALUATOR_COURSE_PATHS)
    _, measured, _, pt = checked_training(arm, cache, ranks, output)
    tokenizer_identity(cache)
    submission.mkdir(parents=True)
    delivered = pt['lossless_packing']['target_tokens']
    wraps = pt['lossless_packing']['wraps']
    weights = {name: int(weight) for name, weight in (part.split(':') for part in PT[arm.pt].split(','))}
    sources = []
    for name, weight in weights.items():
        sources.append({'name': name, 'how_used': f'PT target {weight / sum(weights.values()):.0%}; '
                        f'delivered {delivered[name]:,} target tokens and {wraps[name]:,} source wraps.'})
    for name, weight in (part.split(':') for part in measured['mixture'].split(',')):
        roster = f'{weight[1:]} distinct rows' if weight.startswith('@') else f'{weight} roster passes'
        lane = measured['consumed']['lanes'][name]
        sources.append({'name': name, 'how_used': f'Planned {roster}; paid {lane["placed_conversations"]:,} '
                        f'placements ({lane["unique_conversations"]:,} distinct, {lane["truncated_conversations"]:,} '
                        f'truncated), {lane["assistant_targets"]:,} supervised targets and '
                        f'{lane["charged_positions"]:,} nonpadding positions.'})
    card = output / 'resolved-data-card.json'
    write_json(card, {'team': team, 'sources': sources, 'notes':
                      'Catalog-only training with deterministic filtering/selection and course decontamination. '
                      'FineWeb also trains the fixed tokenizer. FineMath uses no body-quality gate. CodeParrot '
                      'uses an AST-parse gate. TinyGSM uses separate linear and broader cohorts; GSM8K keeps native '
                      'calculator formatting, and MBPP keeps eligible native rows. No new text generation or rewriting. '
                      'Roster weights are not claims about paid exposure. Model rebuilt with seed 42; no audit score '
                      'is required to produce this package.'})
    module('make_submission', [f'--model={arm.spec()}', '--runner=runs/experiment.sh',
                              f'--data-card={card}', f'--out={submission}'])
    check_packaged_data(submission, pt['compute_ledger']['stages'][0]['data']['pretrain'],
                         measured['source_fingerprints'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Use one dedicated cache (NANOCHAT_BASE_DIR) for all arms in a sweep:
  plan --axis factorial [--phase screen|confirm]
  build --axis factorial --execute    # materialize all requested recipes
  panel --output results/dev         # derive only the registered development panel
  preflight --pt balanced --sft core --seed 42
  pt --pt balanced --seed 42 --execute  # once per PT recipe/seed
  sft --pt balanced --sft core --seed 42 --execute
  score --pt balanced --sft core --seed 42 --suite results/dev --execute --isolated-evaluator
  compare --axis factorial            # after all contrasts' arms are scored

The exact unchanged stock run is separate: bash runs/baseline.sh.
The fixed seed-42 build and package is runs/experiment.sh, without scoring.
`accept --phase safe --submission PATH --selection-closed --execute
--isolated-evaluator` evaluates the package on the full released suite with one
GPU after selection. Set --ranks to the training rank count to verify lineage.
Compare never consumes these results.
The official evaluator executes generated Python. Only attest evaluator isolation
in a dedicated execution environment without network, secrets or writable host assets.
""")
    parser.add_argument('action', choices=('plan', 'runtime', 'build', 'panel', 'pt', 'preflight', 'sft',
                                           'score', 'compare', 'package', 'accept'))
    parser.add_argument('--axis', choices=AXES, default='factorial')
    parser.add_argument('--phase', choices=STEPS, default='screen')
    parser.add_argument('--run-id', default='data-v1')
    parser.add_argument('--pt', choices=PT)
    parser.add_argument('--sft', choices=SFT)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--ranks', type=int, default=1)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--resume-step', type=int)
    parser.add_argument('--parent-run')
    parser.add_argument('--suite', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/data-v1'))
    parser.add_argument('--reference', help='override a comparison control with PT/SFT')
    parser.add_argument('--submission', type=Path, help='safe package directory: new for package, existing for accept')
    parser.add_argument('--team', default='Data v1', help='team label on the packaged data card')
    parser.add_argument('--execute', action='store_true', help='explicitly allow data build, training, or inference')
    parser.add_argument('--isolated-evaluator', action='store_true', help='attest independent scorer isolation')
    parser.add_argument('--selection-closed', action='store_true', help='attest no more selection after full acceptance')
    args = parser.parse_args(argv)
    for name in (args.run_id, args.parent_run):
        if name is not None and not RUN_ID.fullmatch(name):
            parser.error('run IDs must contain 1–60 alphanumeric, hyphen or underscore characters')
    try:
        action = args.action
        if args.seed is not None:
            require(args.seed in SEED_SETS[args.phase], f'{args.seed} is not registered for {args.phase}')
            require(action not in ('plan', 'build', 'compare'), f'{action} uses the complete paired seed set')
        check_ranks(args.ranks)
        require(args.workers > 0, 'worker count must be positive')
        if action in ('build', 'pt', 'sft', 'score', 'accept'):
            require(args.execute, f'{action} requires explicit --execute')
        if action in ('score', 'accept'):
            require(args.isolated_evaluator, 'scoring requires --isolated-evaluator')
        if action in ('package', 'accept'):
            require(args.phase == 'safe', f'{action} is reserved for the fixed safe recipe')
        if action == 'accept':
            require(args.selection_closed, 'full acceptance requires --selection-closed')
        if action == 'panel':
            development_panel(args.output)
            return
        if action in ('plan', 'build', 'compare'):
            arms = plan(args.axis, args.phase, args.run_id, args.pt, args.sft)
            if action == 'plan':
                panel = partitions()[0]['panels']['development']
                pt_sources = read_json(Path(DATA))['pretrain']
                print(json.dumps({
                    'arms': [dict(asdict(a), pt_tag=a.base, sft_tag=a.tuned, pt_steps=a.pt_steps, sft_steps=a.sft_steps,
                                  train_flops=a.flops, pretraining=PT[a.pt], supervised=SFT[a.sft] if a.sft != 'calculator'
                                  else 'resolved from GSM8K partition counts; total matched to gsm-split',
                                  sft_aliases=sorted(aliases(SFT[a.sft]))) for a in arms],
                    'cap_per_arm': CAP, 'ranks': args.ranks, 'exact_stock_run': 'bash runs/baseline.sh',
                    'registered_raw_pt_shards': {name: pt_sources[name]['num_shards']
                                                 for name in sorted(set().union(*(aliases(PT[a.pt]) for a in arms)))},
                    'pt_schedule': PT_SCHEDULE, 'sft_schedule': SFT_SCHEDULE,
                    'development_panel_sha256': panel['panel_sha256'], 'suite_files': panel['file_sha256'],
                    'sft_contrasts': SFT_CONTRASTS, 'win_criteria': WIN_CRITERIA,
                    'pt_contrasts': ('web is the common-implementation PT control; mix perturbations reallocate delivered '
                                     'target positions between sources at fixed length. Code-broad changes the syntax '
                                     'filter at fixed PT mixture weights.'),
                    'scope': 'Registered design and starting priors, not an empirical result.',
                }, indent=2))
            elif action == 'build':
                build(arms, args.workers)
            else:
                require(args.phase != 'safe', 'the fixed safe recipe is not a paired-seed cohort')
                reference = None if args.reference is None else tuple(args.reference.split('/'))
                require(reference is None or len(reference) == 2 and reference[0] in PT and reference[1] in SFT,
                        'reference must be an existing PT/SFT recipe pair')
                result = paired(arms, reference, args.axis, cache_dir(), args.ranks, args.output)
                print(json.dumps(result, indent=2, default=float))
            return
        arm = Arm(args.pt or 'balanced', args.sft or 'core', args.seed or SEED_SETS[args.phase][0], args.phase, args.run_id)
        require_budget(arm)
        if arm.phase == 'safe':
            require((arm.pt, arm.sft, arm.seed) == ('balanced', 'core', SEED_SETS['safe'][0]),
                    'the safe recipe and seed are fixed')
        if action == 'runtime':
            decision.check_course_files(decision.EVALUATOR_COURSE_PATHS)
            print(json.dumps(runtime(args.ranks, arm), indent=2))
            return
        cache = cache_dir()
        output = args.output / arm.tuned
        if action == 'pt':
            runtime(args.ranks, arm)
            train_pt(arm, cache, args.ranks, args.resume_step)
        elif action == 'preflight':
            tokenizer_identity(cache)
            result = sft_preflight(arm, cache, args.ranks, output / 'standalone-preflight.json')
            if arm.sft == 'calculator':
                split = Arm(arm.pt, 'gsm-split', arm.seed, arm.phase, arm.run)
                control = sft_preflight(split, cache, args.ranks, output / 'standalone-calculator-control.json')
                calculator_control(result, control)
            print(json.dumps(result, indent=2))
        elif action == 'sft':
            runtime(args.ranks, arm)
            train_sft(arm, cache, args.ranks, output, args.parent_run)
        elif action == 'score':
            require(args.suite is not None, 'select an explicit frozen development suite')
            score(arm, cache, args.ranks, output, args.suite, 'development')
        elif action == 'accept':
            require(args.suite is None, 'acceptance uses the immutable full released suite')
            require(args.submission is not None, 'accept requires --submission with the packaged safe recipe')
            score(arm, cache, args.ranks, output, RELEASED, 'full', submission=args.submission.resolve())
        else:
            require(args.submission is not None, 'package requires --submission with a fresh output directory')
            package(arm, cache, args.ranks, output, args.submission, args.team)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
