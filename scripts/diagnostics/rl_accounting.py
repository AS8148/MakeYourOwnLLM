"""Opt-in, trusted-local accounting for unchanged scripts.chat_rl.

Capture reads the stock module's accounting lines and the problem-stream and
checkpoint-save return boundaries. It writes geometry, problem IDs, shifted mask
counts, centered advantages and Python learning rates, not token contents.
It buffers one JSONL record per completed rank step and does not hook rewards
or change inputs, and observation does not synchronize the device.
Metadata observations and Python tracing/I/O are observational overhead;
this is not a throughput benchmark. Seal only after every rank has exited.
The pinned seal is a content attestation, not a cryptographic identity or remote
attestation of a hostile runner. Stock checkpoint metadata alone is partial.
Full-stream receipts independently count the official FLOP estimate, not hardware
instructions (for example, idle rows inside generate_multi are not billed per prompt).
New captures require a committed observer. A seal can be verified against its
launch revision's observer blob; a digest from uncommitted observer bytes is
unconfirmed and is not accepted as full-stream evidence.

The development-only qualification exercises the same CUDA BF16 rollout and
policy geometry using synthetic tokens, independently of reward or eligibility.
It loads but never updates the pinned SFT parent or executes dataset programs.
"""

import ast
import hashlib
import json
import math
import os
import re
import runpy
import subprocess
import sys
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .decision import (
    COURSE_REVISION,
    _official_layout,
    _stat_identity,
    check_course_files,
)
from .runtime import (
    _checked_identity,
    fa3_kernel_identity,
    sha256_file,
    source_revision,
)

ROOT = Path(__file__).resolve().parents[2]
STOCK = ROOT / "scripts/chat_rl.py"
STREAM = ROOT / "nanochat/rl.py"
COURSE_FILES = ("scripts/chat_rl.py", "nanochat/rl.py", "nanochat/engine.py", "nanochat/inference.py",
                "nanochat/execution.py", "nanochat/compute.py", "nanochat/optim.py", "nanochat/tokenizer.py",
                "nanochat/rl_exclude.json", "nanochat/datapipe.py", "tasks/eval_suite.py")
PROJECT_FILES = ("nanochat/checkpoint_manager.py", "nanochat/common.py", "nanochat/flash_attention.py",
                 "tasks/registry.py", "tasks/customjson.py")
EDITABLE_MODEL = "nanochat/gpt.py"
OBSERVER = "scripts/diagnostics/rl_accounting.py"
DOMAINS = ("math", "code")
SOURCES = {"math": ("gsm8k",), "code": ("tinygsm", "mbpp")}
CHECKPOINT_DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}
PROBLEMS, SAMPLES, TRAIN_ROWS, MAX_NEW = 16, 16, 32, 256
CAP = 3 * 10**18
BUDGET_MODES = ("upper_bound", "realized_cap")
REALIZED_PREFLIGHT_NUM, REALIZED_PREFLIGHT_DEN = 175, 100
MAX_RECORD = 16 * 1024
FORMAT = "fixed-chat-rl-rank-v4"
FULL_STREAM_SCOPE = "observed_fixed_rl_full_stream"
LEDGER_ONLY_SCOPE = "stock_checkpoint_ledger_only"
CREDIT_SCOPE = "observed_fixed_rl_selected_prefix"
CREDIT_FIELDS = ("updates", "positive_lr_updates", "valid_targets", "nonzero_credit_targets",
                 "positive_lr_nonzero_credit_updates", "positive_lr_nonzero_credit_targets")
ISOLATION = {"scope": "operator_attested_external_isolation", "network_disabled": True,
             "isolated_from_host_and_secrets": True, "pinned_inputs_immutable": True, "verified_by_tool": False}
PREFLIGHT_SCOPE = "all_built_rl_prompt_extrema_and_meta_graph"
EXTREMA_SCOPE = "shared_fixed_rl_native_prompt_extrema"
PROMPT_HANDOFF_SCOPE = "native_stock_make_problem_completion_prefix"
QUALIFICATION_SCOPE = "development_fixed_rl_native_cuda_runtime"
_NATIVE_BACKENDS = {"sdpa": "PyTorch SDPA", "fa3": "FA3"}
_POLICY_PASSES = 2  # first backward and steady-state gradient accumulation
_EXTREMA_FIELDS = ("extrema", "input_identities", "prompt_handoff", "tokenizer_file_identity",
                  "tokenizer_vocab_size", "tiktoken_version")
_OFFLINE_CPU = {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _number(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _tag(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_\-.]+", value) is not None and value not in {".", ".."}


def _id(value):
    stage, tag, step = value.split(":")
    _require(stage in CHECKPOINT_DIRS and _tag(tag) and step.isascii() and step.isdecimal()
             and 0 < int(step) and str(int(step)) == step, "expected explicit stage:tag:step checkpoint identity")
    return stage, tag, int(step)


def _json(raw):
    def pairs(items):
        result = dict(items)
        _require(len(result) == len(items), "duplicate JSON field in RL accounting")
        return result
    return json.loads(raw, object_pairs_hook=pairs)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _snapshot(path, *, expected_sha256=None, artifact="RL accounting"):
    with Path(path).open("rb") as handle:
        raw = handle.read((1 << 20) + 1)
    _require(len(raw) <= 1 << 20, f"oversized RL accounting object: {path}")
    actual_sha256 = _sha(raw)
    if expected_sha256 is not None:
        _require(_digest(expected_sha256) and actual_sha256 == expected_sha256, f"{artifact} SHA-256 pin mismatch: {path}")
    value = _json(raw)
    _require(isinstance(value, dict), f"expected JSON object: {path}")
    return value, actual_sha256


def _object(path, *, expected_sha256=None):
    return _snapshot(path, expected_sha256=expected_sha256)[0]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _budget_mode(launch):
    mode = launch.get("budget_mode", "upper_bound")
    _require(isinstance(mode, str) and mode in BUDGET_MODES, "invalid RL budget_mode")
    if mode == "upper_bound":
        _require("realized_cap_flops" not in launch,
                 "realized_cap_flops is only allowed when budget_mode is realized_cap")
        return mode, None
    if "realized_cap_flops" in launch:
        cap_limit = launch["realized_cap_flops"]
        _require(_int(cap_limit, 1) and cap_limit <= CAP, "invalid RL realized_cap_flops")
    else:
        cap_limit = CAP
    return mode, cap_limit


def _launch(launch):
    _require(launch["schema_version"] == 1 and isinstance(launch["run_id"], str) and launch["run_id"].strip()
             and re.fullmatch(r"[0-9a-f]{40,64}", launch["source_revision"]), "invalid RL launch identity")
    stage, tag, _ = _id(launch["parent_checkpoint_id"])
    _require(_tag(launch["output_tag"]) and (stage != "rl" or tag != launch["output_tag"]),
             "RL capture needs an output tag distinct from its RL parent tag")
    for field in ("parent_metadata_sha256", "tokenizer_sha256"):
        _require(_digest(launch[field]), f"invalid RL launch pin: {field}")
    budget = launch["budget"]
    _require(set(budget) == set(DOMAINS) and all(_number(n) and n < 2**53 for n in budget.values())
             and 0 < sum(budget.values()) < 2**53, "invalid stock RL domain budget")
    mode, _ = _budget_mode(launch)
    if mode == "realized_cap":
        _require(all(_int(n) for n in budget.values()),
                 "realized_cap RL domain budgets must be integers")
    fingerprints = launch["data_fingerprints"]
    _require(set(fingerprints) == {name for d in DOMAINS if budget[d] for name in SOURCES[d]}
             and all(_digest(v) for v in fingerprints.values()), "RL launch source fingerprints do not match its domains")
    world = launch["world_size"]
    _require(_int(world, 1) and PROBLEMS % world == 0, "invalid RL rank topology")
    _require(_int(launch.get("save_every", 100), 1) and launch.get("device_type", "") in ("", "cpu", "cuda", "mps")
             and launch.get("stock_run", "dummy") == "dummy", "RL capture requires stock dummy logging and valid launch flags")
    return launch


def _committed_sha256(root, revision, name):
    try:
        contents = subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=root, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot resolve RL source at project revision: {name}") from exc
    return _sha(contents)


@lru_cache(maxsize=4)
def _committed_sources(root, revision):
    """Pin the actual recorded project commit, independently of course validity."""
    _require(re.fullmatch(r"[0-9a-f]{40,64}", revision), "invalid RL project source revision")
    return {name: _committed_sha256(root, revision, name) for name in (*COURSE_FILES, *PROJECT_FILES, EDITABLE_MODEL)}


@lru_cache(maxsize=4)
def _committed_observer(root, revision):
    return _committed_sha256(root, revision, OBSERVER)


def _origin(launch, *, capture=False):
    launch = _launch(launch)
    revision = launch["source_revision"]
    course = check_course_files(COURSE_FILES, root=ROOT)
    project = _committed_sources(ROOT, revision)
    _require(all(project[name] == pin for name, pin in course.items()),
             "recorded RL project revision modifies protected course source")
    observer = _committed_observer(ROOT, revision)
    if capture:
        _require(source_revision() == revision, "RL launch revision is not the running checkout HEAD")
        for name in (*PROJECT_FILES, EDITABLE_MODEL):
            _require(sha256_file(ROOT / name) == project[name], f"uncommitted RL project source: {name}")
        _require(sha256_file(__file__) == observer, "RL observer must match the committed launch revision; dirty observer is unconfirmed")
    return {"launch": launch, "course_revision": COURSE_REVISION, "course_sources": course,
            "project_sources": {name: project[name] for name in PROJECT_FILES},
            "editable_model_sha256": project[EDITABLE_MODEL], "observer_sha256": observer}


def _paths(base, identity):
    stage, tag, step = _id(identity)
    directory = base / CHECKPOINT_DIRS[stage] / tag
    return directory / f"model_{step:06d}.pt", directory / f"meta_{step:06d}.json"


def _rank_path(directory, rank):
    return directory / f"rank-{rank:02d}.jsonl"


def _base_dir():
    return Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache/nanochat")


def _prepared_outputs(base, launch):
    for name, pin in launch["data_fingerprints"].items():
        root = base / "data" / "rl" / name
        manifest = _object(root / "manifest.json")
        outputs = [(item["file"], item["content_sha256"]) for item in manifest["outputs"]]
        names = [name for name, _ in outputs]
        _require(names in (["train.jsonl"], ["train.jsonl", "val.jsonl"])
                 and (root / "val.jsonl").exists() == (len(names) == 2), f"unexpected RL dataset outputs: {name}")
        fingerprint = _sha(json.dumps({"spec": manifest["spec"], "version": manifest["pipeline_version"],
                                      "outputs": outputs}, sort_keys=True).encode())
        _require(fingerprint == manifest["fingerprint"] == pin, f"RL source manifest pin mismatch: {name}")
        yield name, [(root / file, wanted) for file, wanted in outputs]


def _input_identity(path):
    return list(_checked_identity(path))


def _valid_file_identity(identity):
    return isinstance(identity, list) and len(identity) == 5 and all(_int(n) for n in identity)


def _check_preflight_inputs(base, launch, proof):
    identities = {name: {path.name: _input_identity(path) for path, _ in outputs}
                  for name, outputs in _prepared_outputs(base, launch)}
    _require(identities == proof.get("input_identities"),
             "prepared RL artifacts changed identity since the development preflight")
    if "tokenizer_file_identity" in proof:
        _require(_input_identity(base / "tokenizer/tokenizer.pkl") == proof["tokenizer_file_identity"]
                 and proof["tiktoken_version"] == version("tiktoken"),
                 "RL tokenizer file or renderer runtime changed since prompt extrema were measured")


def _check_tokenizer(base, launch):
    path = base / "tokenizer/tokenizer.pkl"
    _require(sha256_file(path) == launch["tokenizer_sha256"], "RL tokenizer pin mismatch")
    return path


def _check_data(base, launch):
    for name, outputs in _prepared_outputs(base, launch):
        for path, wanted in outputs:
            _require(sha256_file(path) == wanted, f"RL prepared input pin mismatch: {name}/{path.name}")


def _stock_conversation(row):
    if "messages" in row:
        return row
    return {"messages": [{"role": "user", "content": row["question"]},
                         {"role": "assistant", "content": row["answer"]}]}


def _verify_prompt_handoff(name, witnesses, tokenizer):
    from nanochat import rl

    # make_problem hands the indexed conversation to the stock renderer unless
    # it rejects eligibility. For TinyGSM, supply a numeric eligibility result
    # to check that handoff without ever entering python_math_reference.
    with ExitStack() as stack:
        if name == "tinygsm":
            stack.enter_context(patch.object(rl, "python_math_reference", lambda _conversation: 0.0))
        for i, conversation, prompt in witnesses:
            problem = rl.make_problem(name, i, conversation)
            if problem is None and name != "tinygsm":
                continue  # rejected rows still belong to the conservative extrema
            _require(problem is not None and problem["id"] == f"{name}/{i}"
                     and tokenizer.render_for_completion(problem["conversation"]) == prompt,
                     f"native RL problem prompt does not match preflight rendering: {name}/{i}")


def _render_extrema(base, launch):
    # Every built train row is a superset of those that the fixed seeded streams
    # can admit. Never instantiate ProblemStream or execute a TinyGSM reference.
    from nanochat.tokenizer import RustBPETokenizer

    tokenizer_path = base / "tokenizer/tokenizer.pkl"
    tokenizer_identity = _input_identity(tokenizer_path)
    tokenizer = RustBPETokenizer.from_directory(_check_tokenizer(base, launch).parent)
    extrema, identities = {}, {}
    for name, outputs in _prepared_outputs(base, launch):
        (train, wanted), *other = outputs
        least = most = None
        rows = 0
        train_identity = _input_identity(train)
        identities[name] = {train.name: train_identity}
        hashed = hashlib.sha256()
        with train.open("rb") as stream:
            _require(list(_stat_identity(os.fstat(stream.fileno()))) == train_identity,
                     f"RL prepared input changed while opening: {train}")
            for raw in stream:
                hashed.update(raw)
                if not raw.strip():
                    continue
                row = _stock_conversation(json.loads(raw))
                prompt = tokenizer.render_for_completion(row)
                if least is None or len(prompt) < len(least[2]):
                    least = (rows, row, prompt)
                if most is None or len(prompt) > len(most[2]):
                    most = (rows, row, prompt)
                rows += 1
            _require(list(_stat_identity(os.fstat(stream.fileno()))) == train_identity,
                     f"RL prepared input changed while reading: {train}")
        _require(rows and hashed.hexdigest() == wanted and _input_identity(train) == train_identity,
                 f"RL rendered artifact is empty, changed, or not pinned: {name}")
        for path, pin in other:
            identity = _input_identity(path)
            _require(sha256_file(path) == pin and _input_identity(path) == identity,
                     f"RL prepared input changed or pin mismatch: {name}/{path.name}")
            identities[name][path.name] = identity
        _verify_prompt_handoff(name, (least,) if least[0] == most[0] else (least, most), tokenizer)
        extrema[name] = {"rows": rows, "min_prompt": len(least[2]), "max_prompt": len(most[2])}
    _require(_input_identity(tokenizer_path) == tokenizer_identity,
             "RL tokenizer file changed while scanning prompt extrema")
    return {"extrema": extrema, "input_identities": identities, "prompt_handoff": PROMPT_HANDOFF_SCOPE,
            "tokenizer_file_identity": tokenizer_identity, "tokenizer_vocab_size": tokenizer.get_vocab_size(),
            "tiktoken_version": version("tiktoken")}


def _model_description(graph):
    return {"config": asdict(graph.config), "official_matmul_parameters": graph.num_matmul_params(),
            "windows_left_distance": [w for w, _ in graph.window_sizes]}


def _meta_graph(meta):
    """Build the fixed loader's actual module structure without weights or forwards."""
    import torch

    from nanochat.checkpoint_manager import _patch_missing_config_keys
    from nanochat.gpt import GPT, GPTConfig

    config = dict(meta["model_config"])
    _patch_missing_config_keys(config)
    with torch.device("meta"):
        graph = GPT(GPTConfig(**config))
    model = _model_description(graph)
    _, unit = _geometry(model, model["config"])
    _require(graph.estimate_flops() == unit, "meta graph policy estimate disagrees with independent formula")
    return model


def _read_parent(base, launch):
    _, path = _paths(base, launch["parent_checkpoint_id"])
    meta = _object(path, expected_sha256=launch["parent_metadata_sha256"])
    ledger, _ = _ledger(meta, launch["parent_checkpoint_id"])
    return meta, ledger


def _upper_bound(launch, extrema, model, inherited):
    from .release import _generation_flops

    _, unit = _geometry(model, model["config"])
    _require(extrema.keys() == launch["data_fingerprints"].keys() and _number(inherited) and inherited == int(inherited),
             "RL preflight omits an active built source or has invalid inherited compute")
    for row in extrema.values():
        _require(all(_int(row[k], 1) for k in ("rows", "min_prompt", "max_prompt"))
                 and row["min_prompt"] <= row["max_prompt"], "invalid RL prompt extrema")
    steps, charge = {}, {}
    for domain, budget in launch["budget"].items():
        if not budget:
            steps[domain] = charge[domain] = 0
            continue
        least = min(extrema[name]["min_prompt"] for name in SOURCES[domain])
        most = max(extrema[name]["max_prompt"] for name in SOURCES[domain])
        # Every row includes its prompt and at least one continuation/terminal token.
        steps[domain] = math.ceil(Fraction(budget) / (PROBLEMS * SAMPLES * (least + 1)))
        rollout = PROBLEMS * _generation_flops(model, {"prompt_tokens": most, "samples": SAMPLES, "decode_steps": MAX_NEW})
        policy = PROBLEMS * SAMPLES * (most + MAX_NEW - 1) * unit
        charge[domain] = steps[domain] * (rollout + policy)
    return {"max_steps": steps, "upper_rl_flops": charge, "upper_lineage_flops": int(inherited) + sum(charge.values())}


def _extrema_pins(core):
    launch = core["launch"]
    return ({key: value for key, value in core.items() if key != "launch"}
            | {key: launch[key] for key in ("source_revision", "tokenizer_sha256", "data_fingerprints")})


def _extrema(args):
    core = _origin(_object(args.launch), capture=True)
    # Source-only evidence must not import the CUDA kernel loader against a
    # visible GPU, even when the source pins came from a planned CUDA launch.
    with patch.dict(os.environ, _OFFLINE_CPU), redirect_stdout(sys.stderr):
        facts = _render_extrema(_base_dir(), core["launch"])
    return _receipt(args, "ok", EXTREMA_SCOPE, inputs=_extrema_pins(core), **facts)


def _preflight_extrema(args, base, core):
    path = getattr(args, "extrema", None)
    pin = getattr(args, "extrema_sha256", None)
    _require((path is None) == (pin is None), "shared RL prompt-extrema receipt and SHA-256 pin must be paired")
    if path is None:
        return _render_extrema(base, core["launch"])
    receipt = _object(path, expected_sha256=pin)
    _require(receipt.get("schema_version") == 1 and receipt.get("tool") == "rl-accounting-extrema"
             and receipt.get("status") == "ok" and receipt.get("scope") == EXTREMA_SCOPE
             and receipt.get("prompt_handoff") == PROMPT_HANDOFF_SCOPE and receipt.get("inputs") == _extrema_pins(core)
             and _valid_file_identity(receipt.get("tokenizer_file_identity")),
             "shared RL prompt extrema do not match pinned sources, tokenizer or native renderer")
    _check_preflight_inputs(base, core["launch"], receipt)
    return {key: receipt[key] for key in _EXTREMA_FIELDS} | {"extrema_sha256": pin}


def _realized_preflight(launch, model, inherited, cap_limit):
    _, unit = _geometry(model, model["config"])
    _require(_number(inherited) and inherited == int(inherited),
             "RL preflight has invalid inherited compute")
    inherited_int = int(inherited)
    budget = launch["budget"]
    _require(all(_int(budget[d]) for d in DOMAINS),
             "realized_cap RL domain budgets must be integers")
    total_tokens = budget["math"] + budget["code"]
    est_rl_flops = math.ceil(Fraction(total_tokens * unit * REALIZED_PREFLIGHT_NUM, REALIZED_PREFLIGHT_DEN))
    est_lineage = inherited_int + est_rl_flops
    fits = inherited_int < cap_limit <= CAP and est_lineage <= cap_limit
    return {
        "multiplier": "1.75",
        "estimated_rl_flops": est_rl_flops,
        "estimated_lineage_flops": est_lineage,
        "cap_limit_flops": cap_limit,
        "fits": fits,
    }


def _preflight(args):
    launch = _launch(_object(args.launch))
    _require(launch["run_id"] == args.run_id, "RL preflight run ID mismatch")
    core = _origin(launch, capture=True)
    base = _base_dir()
    meta, ledger = _read_parent(base, launch)
    with patch.dict(os.environ, _OFFLINE_CPU), redirect_stdout(sys.stderr):
        model = _meta_graph(meta)
        facts = _preflight_extrema(args, base, core)
    _require(facts["tokenizer_vocab_size"] == model["config"]["vocab_size"],
             "pinned tokenizer and parent model vocabulary differ")
    mode, cap_limit = _budget_mode(launch)
    inherited = ledger["train_flops"]
    bound = _upper_bound(launch, facts["extrema"], model, inherited)
    if mode == "realized_cap":
        realized_pf = _realized_preflight(launch, model, inherited, cap_limit)
        status = "ok" if realized_pf["fits"] else "failed"
        extra = {
            "budget_mode": "realized_cap",
            "realized_cap_flops": cap_limit,
            "realized_preflight": realized_pf,
        }
    else:
        status = "ok" if bound["upper_lineage_flops"] <= CAP else "failed"
        extra = {}
    return _receipt(args, status, PREFLIGHT_SCOPE,
                    source_revision=launch["source_revision"], course_revision=core["course_revision"],
                    editable_model_sha256=core["editable_model_sha256"],
                    launch_sha256=_sha(_encode(core)), model=model, inherited_flops=inherited, bound=bound,
                    **extra, **facts)


def _check_preflight(core, proof):
    launch = core["launch"]
    mode, cap_limit = _budget_mode(launch)
    _require(proof["schema_version"] == 1 and proof["tool"] == "rl-accounting-preflight" and proof["status"] == "ok"
             and proof["scope"] == PREFLIGHT_SCOPE and proof["run_id"] == launch["run_id"]
             and proof.get("source_revision") == launch["source_revision"]
             and proof.get("course_revision") == core["course_revision"]
             and proof.get("editable_model_sha256") == core["editable_model_sha256"]
             and proof["launch_sha256"] == _sha(_encode(core)), "missing compliant preflight for this pinned RL launch")
    if "extrema_sha256" in proof:
        _require(_digest(proof["extrema_sha256"]) and proof.get("prompt_handoff") == PROMPT_HANDOFF_SCOPE
                 and _valid_file_identity(proof.get("tokenizer_file_identity"))
                 and proof.get("tokenizer_vocab_size") == proof["model"]["config"]["vocab_size"],
                 "missing shared RL prompt-extrema provenance")
    bound = _upper_bound(launch, proof["extrema"], proof["model"], proof["inherited_flops"])
    if mode == "realized_cap":
        _require(bound == proof["bound"], "conservative RL preflight bound is inconsistent")
        realized_pf = _realized_preflight(launch, proof["model"], proof["inherited_flops"], cap_limit)
        _require(proof.get("budget_mode") == "realized_cap"
                 and proof.get("realized_cap_flops") == cap_limit
                 and proof.get("realized_preflight") == realized_pf
                 and realized_pf["fits"] is True,
                 "realized_cap RL preflight exceeds cap limit or is inconsistent")
    else:
        _require("realized_preflight" not in proof and "realized_cap_flops" not in proof
                 and proof.get("budget_mode", "upper_bound") == "upper_bound",
                 "unexpected realized_cap preflight fields under upper_bound mode")
        _require(bound == proof["bound"] and bound["upper_lineage_flops"] <= CAP,
                 "conservative RL preflight bound exceeds the strict cap or is inconsistent")
    return bound


def _runtime_workload(launch, proof):
    _require(_id(launch["parent_checkpoint_id"])[0] == "sft" and all(launch["budget"][d] > 0 for d in DOMAINS)
             and launch.get("device_type") == "cuda" and launch["world_size"] == 1,
             "development RL qualification requires a fresh SFT fork, positive budgets in both domains and one CUDA rank")
    _require(proof.get("prompt_handoff") == PROMPT_HANDOFF_SCOPE,
             "development RL qualification requires native stock prompt preflight evidence")
    identities = proof.get("input_identities")
    _require(isinstance(identities, dict) and identities.keys() == launch["data_fingerprints"].keys()
             and all(isinstance(rows, dict) and rows.keys() in ({"train.jsonl"}, {"train.jsonl", "val.jsonl"})
                     and all(_valid_file_identity(identity) for identity in rows.values()) for rows in identities.values()),
             "missing pinned built RL artifact identities")
    extrema = proof["extrema"]
    maximum = {d: max(extrema[s]["max_prompt"] for s in SOURCES[d]) for d in DOMAINS}
    prompt = max(maximum.values())
    shortest = min(row["min_prompt"] for row in extrema.values())
    config = proof["model"]["config"]
    vocab, layers, width, heads, kv_heads, nominal = (config[name] for name in
        ("vocab_size", "n_layer", "n_embd", "n_head", "n_kv_head", "sequence_len"))
    _require(all(_int(n, 1) for n in (vocab, layers, width, heads, kv_heads, nominal))
             and width % heads == heads % kv_heads == 0, "invalid stock RL runtime model dimensions")
    # The policy shifts out the last token. Engine.generate_multi forwards the
    # last generated column and allocates one further slot; neither path clamps
    # to nominal sequence_len.
    rollout_rows = PROBLEMS * SAMPLES
    position_count = prompt + MAX_NEW
    policy_positions = position_count - 1
    shape = [layers, rollout_rows, position_count + 1, kv_heads, width // heads]
    debit = {d: rollout_rows * (maximum[d] + MAX_NEW) for d in DOMAINS}
    return {"max_prompt_by_domain": maximum, "long_prompt": prompt, "short_prompt": max(shortest, prompt - 1),
            "continuation_columns": MAX_NEW, "rollout_rows": rollout_rows, "ragged_cache_shape": shape,
            "ragged_kv_bytes": 2 * math.prod(shape) * 2,  # K and V, BF16
            "final_decode_position": position_count - 1, "nominal_context": nominal,
            "rollout_within_nominal_context": position_count <= nominal,
            "policy_within_nominal_context": policy_positions <= nominal,
            "policy_rows": TRAIN_ROWS, "policy_positions": policy_positions,
            "policy_fp32_logits_bytes": TRAIN_ROWS * policy_positions * vocab * 4,
            "requested_tokens_by_domain": launch["budget"], "max_update_debit_tokens": debit,
            "max_terminal_debit_tokens": {d: math.ceil(launch["budget"][d]) - 1 + debit[d] for d in DOMAINS}}


def _no_distributed_qualification():
    _require(not ({"RANK", "WORLD_SIZE", "LOCAL_RANK"} & os.environ.keys()),
             "development RL qualification and qualified capture require a non-DDP CUDA process")


def _observe_runtime(attention_backend):
    import torch

    from nanochat import flash_attention

    _no_distributed_qualification()
    _require(attention_backend in _NATIVE_BACKENDS and flash_attention._override_impl is None,
             "development RL requires the expected unmodified native attention backend")
    layout = _official_layout("cuda", 1)
    _require(layout["backend"] == _NATIVE_BACKENDS[attention_backend] and layout["dtype"] == "torch.bfloat16"
             and torch.cuda.current_device() == 0 and torch.cuda.is_bf16_supported(including_emulation=False),
             "development RL requires the intended native CUDA BF16 layout without fallback")
    props = torch.cuda.get_device_properties(0)
    uuid = getattr(props, "uuid", None)
    return {"layout": layout, "device_uuid": str(uuid) if uuid else None, "capability": [props.major, props.minor],
            "total_memory": props.total_memory, "cuda_version": torch.version.cuda,
            "fa3_kernel_sha256": fa3_kernel_identity() if attention_backend == "fa3" else None}


def _rollout_expected(workload):
    return {"prefills": PROBLEMS, "decode_forwards": MAX_NEW, "cache_shape": workload["ragged_cache_shape"],
            "cache_dtype": "torch.bfloat16", "max_final_cache_length": workload["final_decode_position"] + 1,
            "min_final_cache_length": workload["short_prompt"] + MAX_NEW}


def _policy_expected(workload):
    return {"batches": _POLICY_PASSES, "shape": [workload["policy_rows"], workload["policy_positions"]],
            "finite_loss_and_gradients": True}


def _check_qualification(core, proof, preflight_pin, receipt, *, attention_backend=None,
                         observed_layout=None, observed_fa3_kernel_sha256=None):
    launch = core["launch"]
    workload = _runtime_workload(launch, proof)
    _require(receipt.get("schema_version") == 1 and receipt.get("tool") == "rl-accounting-qualify"
             and receipt.get("scope") == QUALIFICATION_SCOPE and receipt.get("status") == "ok"
             and receipt.get("run_id") == launch["run_id"] and receipt.get("launch_sha256") == _sha(_encode(core))
             and receipt.get("preflight_sha256") == preflight_pin and receipt.get("source_revision") == launch["source_revision"]
             and receipt.get("workload") == workload, "runtime qualification does not cover this pinned RL workload")
    backend = receipt.get("attention_backend")
    runtime = receipt["runtime"]
    layout, kernel = runtime["layout"], runtime["fa3_kernel_sha256"]
    identity = receipt["parent_file_identity"]
    _require(backend in _NATIVE_BACKENDS and (attention_backend is None or backend == attention_backend)
             and layout["device_type"] == "cuda" and layout["world_size"] == 1
             and layout["dtype"] == "torch.bfloat16" and layout["backend"] == _NATIVE_BACKENDS[backend]
             and (observed_layout is None or layout == observed_layout)
             and (_digest(kernel) if backend == "fa3" else kernel is None)
             and (observed_fa3_kernel_sha256 is None or kernel == observed_fa3_kernel_sha256),
             "runtime qualification backend, dtype, kernel or hardware differs from the requested layout")
    _require(isinstance(runtime["device_uuid"], (str, type(None))) and _int(runtime["total_memory"], 1)
             and isinstance(runtime["capability"], list) and len(runtime["capability"]) == 2
             and _int(runtime["capability"][0], 8) and _int(runtime["capability"][1])
             and isinstance(runtime["cuda_version"], str) and isinstance(layout["device"], str)
             and isinstance(layout["torch_version"], str)
             and _valid_file_identity(identity) and identity[2] > 0,
             "missing development RL hardware or checkpoint file identity")
    _require(_int(receipt["resident_optimizer_state_bytes"], 1), "missing resident optimizer memory evidence")
    for key, expected, minimum in (
        ("rollout", _rollout_expected(workload), workload["ragged_kv_bytes"]),
        ("policy", _policy_expected(workload), workload["policy_fp32_logits_bytes"]),
    ):
        phase = receipt[key]
        _require(phase["observed"] == expected and _number(phase["seconds"])
                 and _int(phase["peak_allocated_bytes"], minimum + receipt["resident_optimizer_state_bytes"])
                 and _int(phase["peak_reserved_bytes"], phase["peak_allocated_bytes"])
                 and phase["peak_reserved_bytes"] <= runtime["total_memory"],
                 f"incomplete or inconsistent development RL {key} runtime evidence")
    return receipt


def validate_runtime_qualification(receipt_path, *, receipt_sha256, launch_path, preflight_path, preflight_sha256,
                                   attention_backend, observed_layout=None, observed_fa3_kernel_sha256=None):
    """Validate pinned development qualification without loading weights, data or CUDA."""
    _require(_digest(receipt_sha256) and _digest(preflight_sha256), "missing RL preflight or runtime qualification pin")
    core = _origin(_object(launch_path))
    proof = _object(preflight_path, expected_sha256=preflight_sha256)
    _check_preflight(core, proof)
    receipt = _object(receipt_path, expected_sha256=receipt_sha256)
    return _check_qualification(core, proof, preflight_sha256, receipt, attention_backend=attention_backend,
                                observed_layout=observed_layout, observed_fa3_kernel_sha256=observed_fa3_kernel_sha256)


def _resident_optimizer_state(model):
    import torch

    from nanochat.rl import setup_optimizer

    # The single-rank stock optimizer lazily creates these persistent buffers
    # on step one. Reserve those same shapes/dtypes without running an update.
    buffers = []
    for group in setup_optimizer(model).param_groups:
        params = group["params"]
        if group["kind"] == "adamw":
            for param in params:
                buffers.extend((torch.zeros_like(param), torch.zeros_like(param)))
        else:
            _require(group["kind"] == "muon", "unknown stock RL optimizer group")
            param = params[0]
            m, n = param.shape
            reduced = (m, 1) if m >= n else (1, n)
            buffers.extend((param.new_zeros((len(params), m, n)), param.new_zeros((len(params), *reduced))))
    return buffers


def _probe_rollout(model, tokenizer, workload, ordinary, assistant_end):
    import torch

    from nanochat import engine, rl

    model.eval()
    longest, shortest = (workload[k] for k in ("long_prompt", "short_prompt"))
    prompts = [[ordinary] * shortest, *([ordinary] * longest for _ in range(PROBLEMS - 1))]
    native_sample = engine.sample_next_token
    native_forward = model.forward
    calls = prefills = forwards = 0
    final_cache = {}

    def sample(*args, **kwargs):
        nonlocal calls
        sampled = native_sample(*args, **kwargs)
        # Keep the native sampling workload, but prevent data-dependent early
        # exit or calculator execution; one row ends so its cache still advances.
        sampled.fill_(ordinary)
        if calls == 0:
            sampled[0, 0] = assistant_end
        calls += 1
        return sampled

    def forward(ids, *, kv_cache):
        nonlocal prefills, forwards
        logits = native_forward(ids, kv_cache=kv_cache)
        if kv_cache.ragged:
            forwards += 1
            if forwards == MAX_NEW:
                expected_shape = workload["ragged_cache_shape"]
                _require(list(kv_cache.k_cache.shape) == list(kv_cache.v_cache.shape) == expected_shape
                         and kv_cache.k_cache.dtype == kv_cache.v_cache.dtype == torch.bfloat16
                         and kv_cache.cache_seqlens.dtype == torch.int32
                         and list(ids.shape) == [workload["rollout_rows"], 1] and bool(logits.isfinite().all()),
                         "stock RL did not reach the exact ragged final forward on the qualified layout")
                final_cache.update(cache_shape=expected_shape, cache_dtype=str(kv_cache.k_cache.dtype),
                                   max_final_cache_length=int(kv_cache.cache_seqlens.max()),
                                   min_final_cache_length=int(kv_cache.cache_seqlens.min()))
        else:
            prefills += 1
        return logits

    with patch.object(engine, "sample_next_token", sample), patch.object(model, "forward", forward):
        completions, steps = engine.Engine(model, tokenizer).generate_multi(
            prompts, num_samples=rl.NUM_SAMPLES, max_tokens=rl.MAX_NEW_TOKENS,
            temperature=rl.TEMPERATURE, top_k=rl.TOP_K, seeds=list(range(PROBLEMS)))
    _require(steps == [MAX_NEW] * PROBLEMS and calls == PROBLEMS * MAX_NEW and not completions[0][0]
             and all(len(c) == MAX_NEW for c in islice((c for group in completions for c in group), 1, None)),
             "synthetic stock RL rollout did not exercise all continuation columns")
    return {"prefills": prefills, "decode_forwards": forwards, **final_cache}


def _probe_policy(model, workload, ordinary, assistant_end):
    import torch

    model.train()
    device = model.get_device()
    length = workload["policy_positions"] + 1
    prompt = workload["long_prompt"]
    rows = workload["policy_rows"]
    # Same padding, target clone, integer mask and FP32 advantages as stock.
    longest = [ordinary] * length
    shortest = [ordinary] * prompt + [assistant_end] * (length - prompt)
    sequences = [shortest, *([longest] * (rows - 1))]
    full_mask = [0] * prompt + [1] * (length - prompt)
    masks = [[0] * prompt + [1] + [0] * (length - prompt - 1), *([full_mask] * (rows - 1))]
    num_valid = 1 + (rows - 1) * (length - prompt)
    for _ in range(_POLICY_PASSES):
        ids = torch.tensor(sequences, dtype=torch.long, device=device)
        mask = torch.tensor(masks, dtype=torch.long, device=device)
        advantages = torch.tensor([0.5, -0.5] * (rows // 2), dtype=torch.float, device=device)
        inputs, targets = ids[:, :-1], ids[:, 1:].clone()
        targets[mask[:, 1:] == 0] = -1
        logp = -model(inputs, targets, loss_reduction="none").view_as(inputs)
        loss = -(logp * advantages.unsqueeze(-1)).sum() / num_valid
        loss.backward()
    grads = tuple(p.grad for p in model.parameters())
    _require(all(g is not None for g in grads)
             and bool(torch.stack([loss.detach().isfinite(), *(g.isfinite().all() for g in grads)]).all()),
             "nonfinite or missing synthetic stock RL policy loss/gradient")
    return {"batches": _POLICY_PASSES, "shape": list(inputs.shape), "finite_loss_and_gradients": True}


def _measure_cuda(device, probe, *args):
    import torch

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    observed = probe(*args)
    torch.cuda.synchronize(device)
    return {"observed": observed, "seconds": perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def _qualify(args):
    _require(args.execute, "explicit --execute is required to run the development RL CUDA qualification")
    _no_distributed_qualification()
    launch = _launch(_object(args.launch))
    _require(launch["run_id"] == args.run_id and _digest(args.preflight_sha256),
             "RL qualification run ID mismatch or missing preflight pin")
    core = _origin(launch, capture=True)
    proof = _object(args.preflight, expected_sha256=args.preflight_sha256)
    _check_preflight(core, proof)
    workload = _runtime_workload(launch, proof)
    base = _base_dir()
    _check_preflight_inputs(base, launch, proof)
    if "tokenizer_file_identity" not in proof:
        _check_tokenizer(base, launch)
    parent_path, _ = _paths(base, launch["parent_checkpoint_id"])
    parent_identity = _input_identity(parent_path)
    stage, tag, step = _id(launch["parent_checkpoint_id"])
    with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), redirect_stdout(sys.stderr):
        from nanochat import rl
        from nanochat.checkpoint_manager import load_model
        from nanochat.common import compute_init

        runtime = _observe_runtime(args.attention_backend)
        _, _, _, _, device = compute_init("cuda")
        model, tokenizer, meta = load_model(stage, device, phase="eval", model_tag=tag, step=step)
        _, ledger = _read_parent(base, launch)
        _require(_input_identity(parent_path) == parent_identity and _ledger(meta, launch["parent_checkpoint_id"])[0] == ledger
                 and _model_description(model) == proof["model"] and ledger["train_flops"] == proof["inherited_flops"],
                 "loaded RL parent differs from the pinned stock preflight")
        _require((rl.PROBLEMS_PER_STEP, rl.NUM_SAMPLES, rl.TRAIN_ROWS, rl.MAX_NEW_TOKENS)
                 == (PROBLEMS, SAMPLES, TRAIN_ROWS, MAX_NEW), "fixed RL geometry changed")
        reserved = {tokenizer.get_bos_token_id(), *(tokenizer.encode_special(f"<|{name}|>") for name in
                    ("assistant_end", "python_start", "python_end", "output_start", "output_end"))}
        ordinary = next(i for i in range(model.config.vocab_size) if i not in reserved)
        assistant_end = tokenizer.encode_special("<|assistant_end|>")
        buffers = _resident_optimizer_state(model)
        resident_bytes = sum(t.numel() * t.element_size() for t in buffers)
        rollout = _measure_cuda(device, _probe_rollout, model, tokenizer, workload, ordinary, assistant_end)
        policy = _measure_cuda(device, _probe_policy, model, workload, ordinary, assistant_end)
        del buffers
    result = _receipt(args, "ok", QUALIFICATION_SCOPE, attention_backend=args.attention_backend,
                      source_revision=launch["source_revision"], launch_sha256=_sha(_encode(core)),
                      preflight_sha256=args.preflight_sha256, workload=workload, runtime=runtime,
                      parent_file_identity=parent_identity, resident_optimizer_state_bytes=resident_bytes,
                      rollout=rollout, policy=policy)
    return _check_qualification(core, proof, args.preflight_sha256, result)


def _capture_origin(core, proof, pin, qualification=None, qualification_pin=None):
    _require(_digest(pin), "missing RL preflight SHA-256 pin")
    _check_preflight(core, proof)
    origin = core | {"preflight_sha256": pin, "preflight": proof, "isolation": ISOLATION}
    if qualification is not None or qualification_pin is not None:
        _require(isinstance(qualification, dict) and _digest(qualification_pin), "missing pinned RL runtime qualification")
        _check_qualification(core, proof, pin, qualification)
        origin.update(runtime_qualification=qualification, runtime_qualification_sha256=qualification_pin)
    return origin


class _RankWriter:
    def __init__(self, handle, origin, rank, geometry):
        self.handle = handle
        self.write([FORMAT, _sha(_encode(origin)), rank, geometry])

    def write(self, record):
        line = _encode(record)
        _require(len(line) < MAX_RECORD, "RL accounting record exceeds its compact format")
        self.handle.write(line + b"\n")

    def step(self, step, domain, problem_ids, batch_digest, prompts, decode, rows, batches, debit, done, flops, credit):
        self.write([step, domain, problem_ids, batch_digest, prompts, decode, rows, batches, debit, done, flops, credit])

    def save(self, step, binding):
        self.write(["save", step, binding])

    def finish(self, step, final):
        self.write(["end", step, final])


def _trace_lines(source):
    """Resolve the narrow observation points in the fixed script."""
    module = ast.parse(source)
    loops = [node for node in module.body if isinstance(node, ast.While)]
    _require(len(loops) == 1, "fixed RL while-loop layout changed")
    loop, = loops
    anchors = {"start": loop.lineno}
    for node in ast.walk(loop):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "jobs" for t in node.targets):
            anchors["generation"] = node.lineno
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        if ast.unparse(node.value.func) == "rows.sort":
            anchors["rows"] = node.lineno
        elif ast.unparse(node.value.func) == "wandb_run.log":
            anchors["step"] = node.lineno
        elif ast.unparse(node.value.func) == "optimizer.step":
            anchors["lr"] = node.lineno
    for node in ast.walk(loop):
        if isinstance(node, ast.AugAssign) and ast.unparse(node.value) == "train_flops(model, inputs.numel())":
            anchors["batch"] = node.lineno
    for node in module.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "load_model":
            anchors["load"] = node.lineno
        if isinstance(node, ast.Expr) and ast.unparse(node.value) == "pool.shutdown()":
            anchors["saved"] = node.lineno
    _require(anchors.keys() == {"load", "start", "generation", "rows", "batch", "lr", "step", "saved"},
             "fixed RL accounting anchors changed")
    return {line: name for name, line in anchors.items()}


class _Observer:
    def __init__(self, origin, directory, stack, *, base, checkpoint_dir):
        self.origin, self.directory, self.stack = origin, directory, stack
        self.base, self.checkpoint_dir = base, checkpoint_dir
        self.anchors = _trace_lines(STOCK.read_text(encoding="utf-8"))
        self.writer = None
        self.step = 0
        self.saved = False
        self.pending_save = None

    def dispatch(self, frame, event, arg):
        if event != "call":
            return None
        filename, name = frame.f_code.co_filename, frame.f_code.co_name
        if name == "<module>" and filename == str(STOCK):
            return self.observe
        if name == "save" and filename == str(STOCK):
            frame.f_trace_lines = False
            return self.observe_save
        if name == "take" and filename == str(STREAM):
            frame.f_trace_lines = False
            return self.observe_batch
        return None

    def observe_batch(self, frame, event, arg):
        if event == "return" and arg is not None:
            self.batch_digest = _sha(_encode([p["id"] for p in arg]))
        return self.observe_batch

    def observe_save(self, frame, event, arg):
        if event == "return":
            step = frame.f_locals["step"]
            _require(step == self.step and self.pending_save in (None, step), "unexpected stock RL save boundary")
            self.pending_save = step
        return self.observe_save

    def flush_save(self):
        step = self.pending_save
        if step is None:
            return None
        binding = None
        if self.rank == 0:
            identity = f"rl:{self.origin['launch']['output_tag']}:{step}"
            model, meta = _paths(self.base, identity)
            _require(model.is_file(), f"missing stock RL checkpoint: {model}")
            metadata, meta_sha256 = _snapshot(meta)
            _, stage = _ledger(metadata, identity)
            binding = [identity, meta_sha256, *_stock_charge(stage)]
        self.writer.save(step, binding)
        self.pending_save = None
        return binding[:2] if binding else None

    def observe(self, frame, event, arg):
        if event != "line" or (kind := self.anchors.get(frame.f_lineno)) is None:
            return self.observe
        values = frame.f_locals
        if kind == "load":
            _require(self.checkpoint_dir.is_dir() and _object(self.directory / "origin.json") == self.origin,
                     "stock RL output was not reserved for this launch")
            if "runtime_qualification" in self.origin:
                launch = self.origin["launch"]
                path, _ = _paths(self.base, launch["parent_checkpoint_id"])
                _require(_input_identity(path) == self.origin["runtime_qualification"]["parent_file_identity"],
                         "stock RL parent changed before load after runtime qualification")
        elif kind == "start" and self.writer is None:
            launch = self.origin["launch"]
            self.rank = values["ddp_rank"]
            _require(values["ddp_world_size"] == launch["world_size"] and 0 <= self.rank < launch["world_size"],
                     "actual RL rank topology differs from pinned launch")
            _require(values["budget"] == launch["budget"] and values["data_fingerprints"] == launch["data_fingerprints"],
                     "actual RL budget or prepared sources differ from pinned launch")
            _require(values["parent_ledger"] == self.parent_ledger and values["output_tag"] == launch["output_tag"],
                     "actual RL parent ledger or output tag differs from pinned launch")
            rl = values["rl"]
            _require((rl.PROBLEMS_PER_STEP, rl.NUM_SAMPLES, rl.TRAIN_ROWS, rl.MAX_NEW_TOKENS)
                     == (PROBLEMS, SAMPLES, TRAIN_ROWS, MAX_NEW), "fixed RL geometry changed")
            model = values["model"]
            geometry = [model.config.sequence_len, model.config.n_embd, model.config.n_head,
                        model.num_matmul_params(), [w for w, _ in model.window_sizes]]
            preflight_model = self.origin["preflight"]["model"]
            _require(geometry == _geometry(preflight_model, preflight_model["config"])[0],
                     "actual loaded RL graph differs from preflight cost")
            if "runtime_qualification" in self.origin:
                _require(_model_description(model) == preflight_model and model.get_device().type == "cuda"
                         and model.get_device().index == 0, "loaded stock RL model differs from qualified layout")
                path, _ = _paths(self.base, launch["parent_checkpoint_id"])
                _require(_input_identity(path) == self.origin["runtime_qualification"]["parent_file_identity"],
                         "stock RL parent changed during load after runtime qualification")
            handle = self.stack.enter_context(_rank_path(self.directory, self.rank).open("xb"))
            self.writer = _RankWriter(handle, self.origin, self.rank, geometry)
        elif kind == "generation":
            self.flush_save()
            self.prompts = [len(tokens) for tokens in values["prompts"]]
            self.decode = values["decode_steps"]
            self.problem_ids = [problem["id"] for problem in values["problems"]]
        elif kind == "rows":
            self.rows, self.valid_targets, self.scaled_advantages = [], [], []
            for tokens, mask, advantage in values["rows"]:
                self.rows.append(len(tokens))
                self.valid_targets.append(sum(islice(mask, 1, None)))
                scaled = advantage * SAMPLES
                _require(int(scaled) == scaled, "stock binary-reward advantage is not on the expected grid")
                self.scaled_advantages.append(int(scaled))
            self.batches = []
        elif kind == "batch":
            self.batches.append(values["inputs"].numel())
        elif kind == "lr":
            # CPU Python group scalars immediately before the actual stock update.
            self.rates = [[group["initial_lr"], group["lr"]] for group in values["optimizer"].param_groups]
        elif kind == "step":
            _require(values["step"] == self.step + 1, "stock RL step counter is discontinuous")
            self.step += 1
            self.writer.step(self.step, values["domain"], self.problem_ids, self.batch_digest,
                             self.prompts, self.decode, self.rows, self.batches, values["num_tokens"],
                             [values["done"][d] for d in DOMAINS],
                             [values["flops"]["rollouts"], values["flops"]["policy_gradient"]],
                             [self.valid_targets, self.scaled_advantages, values["num_valid"], self.rates])
        elif kind == "saved":
            self.saved = values["step"] == self.step
        return self.observe


def _launcher_rank(launch):
    ddp_keys = {"RANK", "LOCAL_RANK", "WORLD_SIZE"}
    present = ddp_keys & os.environ.keys()
    _require(not present or present == ddp_keys, "incomplete stock RL distributed launch environment")
    rank, world = (int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])) if present else (0, 1)
    _require(world == launch["world_size"] and 0 <= rank < world, "launcher topology differs from pinned RL world size")
    _require(not present or launch.get("device_type", "") in ("", "cuda"), "stock distributed RL requires CUDA")
    return rank


def _reserve_output(checkpoint_dir, capture_dir, origin):
    # Exclusive directory creation reserves the entire stock output tag before launch.
    _require(not capture_dir.exists(), "RL capture directory must be fresh")
    checkpoint_dir.mkdir(parents=True)
    capture_dir.mkdir(parents=True)
    with (capture_dir / "origin.json").open("xb") as record:
        record.write(_encode(origin) + b"\n")


def _capture(args):
    _require(args.execute, "explicit --execute is required to launch stock RL")
    _require(args.isolated_offline, "--isolated-offline is required: stock code rewards are not a security sandbox")
    launch = _launch(_object(args.launch))
    _require(launch["run_id"] == args.run_id, "RL capture run ID mismatch")
    qualification_path = getattr(args, "runtime_qualification", None)
    qualification_pin = getattr(args, "runtime_qualification_sha256", None)
    _require((qualification_path is None) == (qualification_pin is None), "runtime qualification and SHA-256 pin must be paired")
    qualification = (_object(qualification_path, expected_sha256=qualification_pin)
                     if qualification_path is not None else None)
    origin = _capture_origin(_origin(launch, capture=True),
                             _object(args.preflight, expected_sha256=args.preflight_sha256), args.preflight_sha256,
                             qualification, qualification_pin)
    proof = origin["preflight"]
    rank = _launcher_rank(launch)
    base = _base_dir()
    output = base / CHECKPOINT_DIRS["rl"] / launch["output_tag"]
    if rank == 0:
        _require(not output.exists() and not args.capture_dir.exists(), "RL output tag and capture directory must be fresh")
    meta, parent_ledger = _read_parent(base, launch)
    with redirect_stdout(sys.stderr):
        _require(parent_ledger["train_flops"] == proof["inherited_flops"] and _meta_graph(meta) == proof["model"],
                 "preflight inherited charge or graph differs from pinned parent")
    parent_model, _ = _paths(base, launch["parent_checkpoint_id"])
    _require(parent_model.is_file(), f"missing stock RL parent checkpoint: {parent_model}")
    if qualification is None or "tokenizer_file_identity" not in proof:
        _check_tokenizer(base, launch)
    if qualification is None:
        _check_data(base, launch)
    else:
        # The development receipt binds preflight's hashes and the actual
        # immutable file identities. Canonical capture still rehashes all data.
        _check_preflight_inputs(base, launch, proof)
        _require(_input_identity(parent_model) == qualification["parent_file_identity"],
                 "stock RL parent changed since runtime qualification")
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), redirect_stdout(sys.stderr):
            _require(_observe_runtime(qualification["attention_backend"]) == qualification["runtime"],
                     "stock RL capture hardware or runtime differs from qualification")
    stage, tag, parent_step = _id(launch["parent_checkpoint_id"])
    stock_args = [str(STOCK), "--source", stage, "--model-tag", tag, "--model-step", str(parent_step),
                  "--output-tag", launch["output_tag"], "--math-tokens", str(launch["budget"]["math"]),
                  "--code-tokens", str(launch["budget"]["code"]), "--save-every", str(launch.get("save_every", 100)),
                  "--run", "dummy", "--device-type", launch.get("device_type", "")]
    _require(sys.gettrace() is None, "RL capture cannot replace an existing trace hook")
    if rank == 0:
        _reserve_output(output, args.capture_dir, origin)
    with ExitStack() as stack, redirect_stdout(sys.stderr):
        observer = _Observer(origin, args.capture_dir, stack, base=base, checkpoint_dir=output)
        observer.parent_ledger = parent_ledger
        previous = sys.argv
        try:
            sys.argv = stock_args
            sys.settrace(observer.dispatch)
            runpy.run_module("scripts.chat_rl", run_name="__main__", alter_sys=True)
        finally:
            sys.settrace(None)
            sys.argv = previous
        _require(observer.writer is not None and observer.step > 0 and observer.saved
                 and observer.pending_save == observer.step, "stock RL did not reach its final saved checkpoint")
        final = observer.flush_save()
        observer.writer.finish(observer.step, final)
    return _receipt(args, "ok", "observed_fixed_rl_rank", rank=observer.rank, steps=observer.step,
                    source_revision=launch["source_revision"], final=final, isolation=ISOLATION,
                    course_revision=origin["course_revision"], editable_model_sha256=origin["editable_model_sha256"],
                    tracking="Fixed module accounting lines and pre-shard batch return; not a timing receipt.")


def _last_record(path):
    with path.open("rb") as handle:
        end = handle.seek(0, os.SEEK_END)
        handle.seek(max(0, end - MAX_RECORD))
        tail = handle.read(MAX_RECORD)
    _require(tail.endswith(b"\n") and b"\n" in tail[:-1], "missing RL rank completion record")
    return _json(tail[:-1].rsplit(b"\n", 1)[1])


def _seal_streams(directory, origin):
    launch = origin["launch"]
    world = launch["world_size"]
    expected_paths = [_rank_path(directory, r) for r in range(world)]
    _require(set(directory.glob("rank-*.jsonl")) == set(expected_paths), "missing or unexpected RL rank streams")
    endpoint = _last_record(expected_paths[0])
    _require(isinstance(endpoint, list) and len(endpoint) == 3 and endpoint[0] == "end" and _int(endpoint[1], 1)
             and isinstance(endpoint[2], list) and len(endpoint[2]) == 2, "rank zero has no final checkpoint observation")
    final = endpoint[2]
    _require(final[0] == f"rl:{launch['output_tag']}:{endpoint[1]}" and _digest(final[1]),
             "invalid final RL checkpoint binding")
    for path in expected_paths[1:]:
        _require(_last_record(path) == ["end", endpoint[1], None], f"rank did not complete the same RL step: {path.name}")
    return {"schema_version": 1, "format": FORMAT, "origin": origin, "final": final,
            "rank_sha256": [sha256_file(path) for path in expected_paths]}


def _seal(args):
    launch = _launch(_object(args.launch))
    _require(launch["run_id"] == args.run_id, "RL seal run ID mismatch")
    origin = _object(args.capture_dir / "origin.json")
    _require(origin == _capture_origin(_origin(launch), origin["preflight"], origin["preflight_sha256"],
                                       origin.get("runtime_qualification"), origin.get("runtime_qualification_sha256")),
             "RL seal launch or isolation differs from captured origin")
    seal = _seal_streams(args.capture_dir, origin)
    path = args.capture_dir / "manifest.json"
    raw = _encode(seal) + b"\n"
    with path.open("xb") as handle:
        handle.write(raw)
    return _receipt(args, "partial", "sealed_rank_streams_pending_audit", manifest=str(path), manifest_sha256=_sha(raw),
                    source_revision=launch["source_revision"], course_revision=origin["course_revision"],
                    editable_model_sha256=origin["editable_model_sha256"], checkpoint_id=seal["final"][0])


class _RankReader:
    def __init__(self, handle, rank):
        self.handle, self.rank = handle, rank
        self.sha = hashlib.sha256()

    def read(self):
        raw = self.handle.readline(MAX_RECORD + 1)
        _require(0 < len(raw) <= MAX_RECORD and raw.endswith(b"\n"),
                 f"missing, truncated, or oversized RL accounting record on rank {self.rank}")
        self.sha.update(raw)
        return _json(raw)


def _ledger(meta, checkpoint_id):
    kind, tag, step = _id(checkpoint_id)
    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    _require(isinstance(stages, list) and stages, "missing RL accounting ledger stages")
    tail = stages[-1]
    ledger_kind = "base_train" if kind == "base" else kind
    _require((tail["stage"], tail["model_tag"], tail["step"]) == (ledger_kind, tag, step)
             and _int(tail["step"], 1) and meta.get("step", step) == step, "RL checkpoint is not its ledger endpoint")
    uids = [row["uid"] for row in stages]
    _require(all(isinstance(uid, str) and re.fullmatch(r"[0-9a-f]{32}", uid) for uid in uids)
             and len(uids) == len(set(uids)), "invalid or repeated RL compute ledger UID")
    total = 0.0
    for row in stages:
        charge = row["flops"]
        _require(_number(charge) and charge > 0 and int(charge) == charge, "invalid stock training FLOP charge")
        total += charge
    _require(_number(ledger["train_flops"]) and total == ledger["train_flops"],
             "inconsistent RL checkpoint ledger total")
    if kind == "rl":
        _require(all(_number(tail[f"{d}_tokens"]) and int(tail[f"{d}_tokens"]) == tail[f"{d}_tokens"] for d in DOMAINS)
                 and sum(tail[f"{d}_tokens"] for d in DOMAINS) > 0 and _number(tail["rollout_flops"])
                 and 0 < tail["rollout_flops"] < tail["flops"], "invalid stock RL token debit or rollout charge")
    return ledger, tail


def _stock_charge(stage):
    return [stage["flops"], stage["rollout_flops"], *(stage[f"{d}_tokens"] for d in DOMAINS)]


def _expected_domain(done, budget):
    # The stock scheduler compares ratios of Python floats and ties prefer math.
    return min((d for d in DOMAINS if done[d] < budget[d]), key=lambda d: float(done[d]) / budget[d], default=None)


def _geometry(model, config):
    from .release import _window_key_limit

    _require(model["config"] == config, "RL estimator model config differs from final checkpoint")
    seq, width, heads = (config[key] for key in ("sequence_len", "n_embd", "n_head"))
    weights, windows = model["official_matmul_parameters"], model["windows_left_distance"]
    _require(all(_int(n, 1) for n in (seq, width, heads, weights)) and width % heads == 0 and windows
             and len(windows) == config["n_layer"] and all(_int(w, -1) for w in windows), "invalid RL model cost geometry")
    unit = 6 * weights + 12 * width * sum(seq if w < 0 else min(seq, _window_key_limit(w, seq)) for w in windows)
    return [seq, width, heads, weights, windows], unit


def _step(reader, step, domain, done, model, unit, local, world, extrema):
    from .release import _generation_flops

    record = reader.read()
    rank = reader.rank
    _require(isinstance(record, list) and len(record) == 12 and type(record[0]) is int and record[:2] == [step, domain],
             f"RL step/rank/domain sequence mismatch at step {step}, rank {rank}")
    _, _, ids, batch_digest, prompts, decode, rows, batches, debit, cumulative, flops, credit = record
    groups = PROBLEMS // world
    _require(isinstance(ids, list) and len(ids) == groups and _digest(batch_digest)
             and all(isinstance(i, str) and re.fullmatch(r"(gsm8k|tinygsm|mbpp)/(0|[1-9][0-9]*)", i)
                     and i.split("/", 1)[0] in SOURCES[domain] for i in ids),
             f"invalid RL problem identities at step {step}, rank {rank}")
    _require(len(prompts) == len(decode) == groups and len(rows) == groups * SAMPLES
             and all(_int(n, 1) for n in prompts) and all(_int(n, 1) for n in rows)
             and all(_int(n, 1) and n <= MAX_NEW for n in decode), f"invalid RL prompt/decode/row geometry at step {step}, rank {rank}")
    valid, advantages, denominator, rates = credit
    _require(len(valid) == len(advantages) == len(rows) and _int(denominator, 1)
             and all(_int(v) for v in valid) and denominator == max(1, valid_total := sum(valid)),
             "RL shifted policy target count disagrees with stock denominator")
    _require(all(type(a) is int for a in advantages), "invalid RL centered advantage units")
    roll = 0
    for i, (prompt, calls) in enumerate(zip(prompts, decode)):
        source, index = ids[i].split("/")
        envelope = extrema[source]
        _require(int(index) < envelope["rows"] and envelope["min_prompt"] <= prompt <= envelope["max_prompt"],
                 "observed RL prompt falls outside its pinned all-built source extrema")
        group = rows[i * SAMPLES:(i + 1) * SAMPLES]
        _require(min(group) > prompt and max(group) == prompt + calls, "RL training row lengths disagree with decode duration")
        lo, hi = i * SAMPLES, (i + 1) * SAMPLES
        _require(all(v <= length - prompt for v, length in zip(valid[lo:hi], group, strict=True)),
                 "RL valid target count includes the prompt or exceeds the policy row")
        centered = advantages[lo:hi]
        positives = sum(a > 0 for a in centered)
        wanted = {SAMPLES - positives: positives, -positives: SAMPLES - positives} if positives else {0: SAMPLES}
        _require(all(centered.count(a) == n for a, n in wanted.items()), "RL observed advantages are not centered binary rewards")
        charge = _generation_flops(model, {"prompt_tokens": prompt, "samples": SAMPLES, "decode_steps": calls})
        roll += charge
        local[0] += charge  # replay the stock binary64 ledger accumulation separately
    _require(_int(debit, 1) and debit == sum(rows), "RL unpadded rank token debit mismatch")
    rows.sort()
    expected_batches = [min(TRAIN_ROWS, len(rows) - i) * (rows[min(i + TRAIN_ROWS, len(rows)) - 1] - 1)
                        for i in range(0, len(rows), TRAIN_ROWS)]
    _require(batches == expected_batches and all(_int(n, 1) for n in batches), "RL padded policy positions mismatch")
    for positions in batches:
        local[1] += unit * positions
    _require(flops == local and all(_number(n) for n in flops), "RL observed local FLOP accumulation mismatch")
    _require(isinstance(cumulative, list) and len(cumulative) == len(DOMAINS)
             and all(_number(n) and int(n) == n and n <= 2**53 for n in cumulative)
             and all(cumulative[i] == done[d] for i, d in enumerate(DOMAINS) if d != domain),
             "RL cumulative debit is invalid or changed the wrong domain")
    return (debit, cumulative[DOMAINS.index(domain)], roll, sum(batches), ids, batch_digest,
            valid_total, sum(v for v, a in zip(valid, advantages, strict=True) if a), rates)


def _rounded_matches(observed, rank_values):
    if len(rank_values) == 1:
        return observed == rank_values[0]
    if len(rank_values) == 2:
        return observed == rank_values[0] + rank_values[1]
    # Every addition is exact while the nonnegative integer sum fits binary64.
    # Otherwise permit only the rounding of the stock collective/sum, not a relative tolerance.
    total = sum(int(value) for value in rank_values)
    if total <= 2**53:
        return observed == total
    return (observed == int(observed)
            and 2 * abs(int(observed) - total) <= (len(rank_values) - 1) * int(math.ulp(float(total))))


def _verify_save(readers, step, identity, done, locals_by_rank):
    record = readers[0].read()
    _require(isinstance(record, list) and len(record) == 3 and record[:2] == ["save", step],
             "stock RL save boundary absent, duplicated, or out of sequence")
    binding = record[2]
    _require(isinstance(binding, list) and len(binding) == 6 and binding[0] == identity
             and _digest(binding[1]) and all(_number(v) for v in binding[2:]),
             "invalid payload at a stock RL save boundary")
    for reader in readers[1:]:
        _require(reader.read() == ["save", step, None], "stock RL save boundary disagrees across ranks")
    _require(binding[4:] == [done[d] for d in DOMAINS], "stock RL save debit differs from observed stream")
    _require(_rounded_matches(binding[3], [row[0] for row in locals_by_rank])
             and _rounded_matches(binding[2], [value for row in locals_by_rank for value in row]),
             "stock RL save rollout or policy charge differs from observed stream")
    return binding


def verify_lineage(manifest_path, *, manifest_sha256, source_revision, checkpoint_id, metadata_sha256, metadata,
                   parent_checkpoint_id, parent_metadata_sha256, parent_metadata, model, world_size=None):
    """Re-reduce a sealed stock rank stream against checkpoint IDs and pinned metadata."""
    path = Path(manifest_path)
    _require(_digest(manifest_sha256), "invalid RL manifest SHA-256 pin")
    manifest, manifest_sha256 = _snapshot(path, expected_sha256=manifest_sha256, artifact="RL manifest")
    _require(manifest["schema_version"] == 1 and manifest["format"] == FORMAT, "invalid RL stream seal")
    origin = manifest["origin"]
    launch = _launch(origin["launch"])
    _require(launch["source_revision"] == source_revision, "RL source revision or observer provenance mismatch")
    core = _origin(launch)
    _require(origin.get("observer_sha256") == core["observer_sha256"],
             "RL observer provenance mismatch at launch revision; dirty observer is unconfirmed")
    _require(all(origin.get(key) == value for key, value in core.items()), "RL source revision or observer provenance mismatch")
    _require(origin["isolation"] == ISOLATION and _digest(origin["preflight_sha256"]),
             "missing declared isolated RL capture or preflight pin")
    proof = origin["preflight"]
    bound = _check_preflight(core, proof)
    qualification_pin = origin.get("runtime_qualification_sha256")
    qualification = origin.get("runtime_qualification")
    if qualification_pin is not None or qualification is not None:
        _require(_digest(qualification_pin) and isinstance(qualification, dict), "missing pinned RL runtime qualification")
        _check_qualification(core, proof, origin["preflight_sha256"], qualification)
    terminal = manifest["final"]
    terminal_kind, terminal_tag, terminal_steps = _id(terminal[0])
    _require(terminal_kind == "rl" and terminal_tag == launch["output_tag"] and len(terminal) == 2
             and _digest(terminal[1]), "invalid RL terminal checkpoint seal")
    _require(launch["parent_checkpoint_id"] == parent_checkpoint_id
             and launch["parent_metadata_sha256"] == parent_metadata_sha256, "RL parent checkpoint/metadata bind mismatch")
    parent, _ = _ledger(parent_metadata, parent_checkpoint_id)
    ledger, final = _ledger(metadata, checkpoint_id)
    stage, tag, steps = _id(checkpoint_id)
    _require(stage == "rl" and launch["output_tag"] == tag and final["parent"] == parent_checkpoint_id
             and ledger["stages"][:-1] == parent["stages"] and final["run"] == launch.get("stock_run", "dummy"),
             "RL ledger ancestry or run differs from the pinned launch")
    _require(final["data"] == {"rl": launch["data_fingerprints"]}, "RL terminal source fingerprints differ from launch")
    _require(proof["inherited_flops"] == parent["train_flops"], "RL preflight inherited ledger differs from actual ancestry")
    _require(steps <= terminal_steps and terminal_steps <= sum(bound["max_steps"].values())
             and (steps == terminal_steps or steps % launch.get("save_every", 100) == 0),
             "selected checkpoint is not a stock save in this bounded RL run")
    geometry, unit = _geometry(model, metadata["model_config"])
    preflight_model = proof["model"]
    _require(_geometry(preflight_model, metadata["model_config"])[0] == geometry,
             "RL preflight graph differs from independent checkpoint estimator")
    world = launch["world_size"]
    _require(world_size is None or world == world_size, "RL rank count differs from frozen layout")
    pins = manifest["rank_sha256"]
    _require(isinstance(pins, list) and len(pins) == world and len(set(pins)) == world and all(_digest(v) for v in pins),
             "missing or duplicate RL rank digest")
    rank_paths = [_rank_path(path.parent, rank) for rank in range(world)]
    _require(set(path.parent.glob("rank-*.jsonl")) == set(rank_paths), "missing or unexpected RL rank streams")
    done = dict.fromkeys(DOMAINS, 0)
    budget = launch["budget"]
    credit_domains = {d: dict.fromkeys(CREDIT_FIELDS, 0) for d in DOMAINS}
    initial_rates = None
    rollout = padded = 0
    selected = None
    locals_by_rank = [[0.0, 0.0] for _ in pins]
    origin_pin = _sha(_encode(origin))
    with ExitStack() as stack:
        readers = [_RankReader(stack.enter_context(item.open("rb")), rank) for rank, item in enumerate(rank_paths)]
        for reader in readers:
            _require(reader.read() == [FORMAT, origin_pin, reader.rank, geometry], "RL stream start/rank/geometry mismatch")
        for step in range(1, terminal_steps + 1):
            domain = _expected_domain(done, budget)
            _require(domain is not None, "RL stream exceeds the scheduled token budgets")
            total, global_debit, global_digest = 0, None, None
            valid = nonzero = 0
            rates = None
            problem_sequence = [None] * PROBLEMS
            for reader, local in zip(readers, locals_by_rank, strict=True):
                (debit, observed, rank_roll, rank_padded, ids, batch_digest, rank_valid, rank_credit, rank_rates) = _step(
                    reader, step, domain, done, model, unit, local, world, proof["extrema"])
                _require(rates is None or rank_rates == rates, "RL observed optimizer rates disagree across ranks")
                rates = rank_rates
                valid += rank_valid
                nonzero += rank_credit
                _require(global_digest is None or batch_digest == global_digest, "RL problem order disagrees across ranks")
                global_digest = batch_digest
                problem_sequence[reader.rank::world] = ids
                _require(global_debit is None or observed == global_debit, "RL all-reduced cumulative debit disagrees across ranks")
                global_debit = observed
                total += debit
                rollout += rank_roll
                padded += rank_padded
            _require(_sha(_encode(problem_sequence)) == global_digest, "RL problem order does not match the actual pre-shard batch")
            _require(global_debit == done[domain] + total, "RL all-reduced debit differs from exact sum of rank debits")
            done[domain] += total
            _require(isinstance(rates, list) and rates and all(isinstance(pair, list) and len(pair) == 2
                     and all(_number(x) for x in pair) for pair in rates), "invalid observed RL optimizer rates")
            initial = [pair[0] for pair in rates]
            _require(any(initial) and initial_rates in (None, initial), "RL initial optimizer rates changed across updates")
            initial_rates = initial
            multiplier = 1.0 - min(1.0, (float(done["math"]) + float(done["code"])) / (budget["math"] + budget["code"]))
            _require(all(actual == start * multiplier for start, actual in rates),
                     "observed RL rate differs from the fixed post-debit schedule")
            if step <= steps:
                positive = any(actual > 0 for _, actual in rates)
                counts = credit_domains[domain]
                counts["updates"] += 1
                counts["positive_lr_updates"] += positive
                counts["valid_targets"] += valid
                counts["nonzero_credit_targets"] += nonzero
                counts["positive_lr_nonzero_credit_updates"] += positive and nonzero > 0
                counts["positive_lr_nonzero_credit_targets"] += nonzero if positive else 0
            if step % launch.get("save_every", 100) == 0 or step == terminal_steps:
                boundary = _verify_save(readers, step, f"rl:{tag}:{step}", done, locals_by_rank)
                if step == terminal_steps:
                    _require(boundary[:2] == terminal, "RL terminal save differs from the completion seal")
                if step == steps:
                    _require(boundary == [checkpoint_id, metadata_sha256, *_stock_charge(final)],
                             "RL selected checkpoint/metadata bind differs from observed stock save")
                    selected = rollout, padded, dict(done)
        for reader, pin in zip(readers, pins, strict=True):
            final_bind = terminal if reader.rank == 0 else None
            _require(reader.read() == ["end", terminal_steps, final_bind] and not reader.handle.read(1),
                     "RL completion boundary absent, duplicated, or inconsistent")
            _require(reader.sha.hexdigest() == pin, "RL rank stream digest mismatch")
    _require(_expected_domain(done, budget) is None and selected is not None,
             "RL capture did not finish its fixed schedule or lacks the selected save")
    inherited = int(parent["train_flops"])
    terminal_lineage_flops = inherited + rollout + padded * unit
    mode, cap_limit = _budget_mode(launch)
    if mode == "realized_cap":
        _require(terminal_lineage_flops <= cap_limit and terminal_lineage_flops <= CAP
                 and terminal_lineage_flops <= bound["upper_lineage_flops"],
                 "independent terminal RL charge with inherited ledger exceeds realized_cap limit, strict cap, or conservative bound")
    else:
        _require(terminal_lineage_flops <= CAP and terminal_lineage_flops <= bound["upper_lineage_flops"],
                 "independent terminal RL charge with inherited ledger exceeds strict cap or conservative bound")
    rollout, padded, done = selected
    policy = padded * unit
    exact_lineage_flops = inherited + rollout + policy
    return {"status": "ok", "scope": FULL_STREAM_SCOPE, "flops": rollout + policy,
            "rollout_flops": rollout, "policy_gradient_flops": policy, "padded_positions": padded,
            "trajectory_credit": {"scope": CREDIT_SCOPE, "domains": credit_domains},
            "lineage_flops_using_inherited_ledger": exact_lineage_flops, "stock_stage_flops": final["flops"],
            "ledger": final,
            "domain_overshoot_tokens": {d: max(0, done[d] - budget[d]) for d in DOMAINS},
            "remaining_budget_tokens": {d: max(0, budget[d] - done[d]) for d in DOMAINS},
            "terminal_checkpoint_id": terminal[0], "terminal_steps": terminal_steps,
            "selected_checkpoint_is_terminal": steps == terminal_steps, "isolation": ISOLATION,
            "preflight_sha256": origin["preflight_sha256"],
            **({"budget_mode": "realized_cap", "realized_cap_flops": cap_limit} if mode == "realized_cap" else {}),
            **({"extrema_sha256": proof["extrema_sha256"]} if "extrema_sha256" in proof else {}),
            **({"runtime_qualification_sha256": qualification_pin} if qualification_pin is not None else {}),
            "tokenizer_sha256": launch["tokenizer_sha256"],
            "flops_per_padded_position": unit, "domain_tokens": done, "steps": steps, "world_size": world,
            "manifest_sha256": manifest_sha256, "run_id": launch["run_id"],
            "source_revision": source_revision, "checkpoint_id": checkpoint_id,
            "course_revision": core["course_revision"], "course_sources": core["course_sources"],
            "editable_model_sha256": core["editable_model_sha256"],
            "metadata_sha256": metadata_sha256}


def _receipt(args, status, scope, **fields):
    return {"schema_version": 1, "tool": args.command, "run_id": args.run_id, "status": status, "scope": scope, **fields}


def _check_checkpoint_files(model, meta, identity):
    _, _, step = _id(identity)
    _require(model.name == f"model_{step:06d}.pt" and meta.name == f"meta_{step:06d}.json"
             and model.resolve().parent == meta.resolve().parent, "RL checkpoint file pair does not match its endpoint step")
    _require(model.is_file(), f"missing stock checkpoint: {model}")


def _audit(args):
    meta, meta_sha = _snapshot(args.metadata)
    final = meta["compute_ledger"]["stages"][-1]
    identity = f"rl:{final['model_tag']}:{final['step']}"
    ledger, final = _ledger(meta, identity)
    _check_checkpoint_files(args.checkpoint, args.metadata, identity)
    if args.manifest is None:
        _require(not any((args.manifest_sha256, args.parent_checkpoint, args.parent_metadata, args.estimator)),
                 "parent and estimator bindings require --manifest")
        return _receipt(args, "partial", LEDGER_ONLY_SCOPE, checkpoint_id=identity,
                        metadata_sha256=meta_sha, steps=final["step"],
                        domain_tokens={d: int(final[f"{d}_tokens"]) for d in DOMAINS},
                        stock_rollout_flops=final["rollout_flops"], stock_stage_flops=final["flops"],
                        stock_lineage_flops=ledger["train_flops"], stock_lineage_within_cap=ledger["train_flops"] <= CAP,
                        ledger=final,
                        trajectory_credit={"scope": "not_observed", "domains": None},
                        full_stream="not_observed", padded_positions=None, independent_flops=None)
    _require(all((args.manifest_sha256, args.parent_checkpoint, args.parent_metadata, args.estimator)),
             "a full stream audit requires --manifest-sha256, --parent-checkpoint, --parent-metadata and --estimator")
    parent_meta, parent_meta_sha = _snapshot(args.parent_metadata)
    parent_id = final["parent"]
    _check_checkpoint_files(args.parent_checkpoint, args.parent_metadata, parent_id)
    estimate = _object(args.estimator)
    pin = estimate["checkpoint"]
    _require(estimate["schema_version"] == 1 and estimate["tool"] == "runtime" and estimate["status"] in {"ok", "partial"}
             and pin["meta_sha256"] == meta_sha
             and (pin["stage"], pin["tag"], pin["step"]) == _id(identity),
             "runtime model estimator is not bound to the selected RL checkpoint")
    _, unit = _geometry(estimate["model"], meta["model_config"])
    train = estimate["counts"]["train"]
    _require(unit == estimate["ledger_semantics"]["stage_flops_per_padded_position"]
             and unit * estimate["runtime"]["length"] == train["official_estimate_flops"]
             and train["reconciled_within_tolerance"] is True and train["unreconciled_flops"] == 0,
             "runtime graph estimator does not reconcile with RL policy cost")
    proof = verify_lineage(args.manifest, manifest_sha256=args.manifest_sha256,
                           source_revision=estimate["source_revision"], checkpoint_id=identity,
                           metadata_sha256=meta_sha, metadata=meta,
                           parent_checkpoint_id=parent_id, parent_metadata_sha256=parent_meta_sha,
                           parent_metadata=parent_meta, model=estimate["model"])
    _require(proof["run_id"] == args.run_id, "RL audit run ID mismatch")
    return {"schema_version": 1, "tool": args.command, **proof}


def register(subparsers):
    extrema = subparsers.add_parser("rl-accounting-extrema", help="scan the pinned stock RL prompts once for shared preflights")
    extrema.add_argument("--launch", type=Path, required=True, help="RL launch providing only source, tokenizer and revision pins")
    extrema.set_defaults(handler=_extrema)
    preflight = subparsers.add_parser("rl-accounting-preflight", help="bound stock RL using pinned built prompts and meta graph")
    preflight.add_argument("--launch", type=Path, required=True)
    preflight.add_argument("--extrema", type=Path, help="reuse a shared pinned prompt-extrema receipt without scanning data")
    preflight.add_argument("--extrema-sha256")
    preflight.set_defaults(handler=_preflight)
    qualify = subparsers.add_parser("rl-accounting-qualify",
                                    help="opt-in development stock RL CUDA geometry probe; no training or rewards")
    qualify.add_argument("--launch", type=Path, required=True)
    qualify.add_argument("--preflight", type=Path, required=True)
    qualify.add_argument("--preflight-sha256", required=True)
    qualify.add_argument("--attention-backend", choices=_NATIVE_BACKENDS, required=True)
    qualify.add_argument("--execute", action="store_true", help="authorize the synthetic CUDA workload")
    qualify.set_defaults(handler=_qualify)
    capture = subparsers.add_parser("rl-accounting-capture", help="opt-in scalar observation of the unchanged stock RL launch")
    capture.add_argument("--launch", type=Path, required=True, help="JSON launch with explicit checkpoint, input and source pins")
    capture.add_argument("--capture-dir", type=Path, required=True, help="shared rank-stream output directory")
    capture.add_argument("--preflight", type=Path, required=True)
    capture.add_argument("--preflight-sha256", required=True)
    capture.add_argument("--runtime-qualification", type=Path, help="pinned development-only native runtime receipt")
    capture.add_argument("--runtime-qualification-sha256")
    capture.add_argument("--execute", action="store_true", help="authorize the unchanged stock RL launch")
    capture.add_argument("--isolated-offline", action="store_true",
                         help="attest external network-off, host/secrets isolation, and read-only pinned inputs")
    capture.set_defaults(handler=_capture)
    seal = subparsers.add_parser("rl-accounting-seal", help="pin completed rank streams after all stock ranks exit")
    seal.add_argument("--launch", type=Path, required=True)
    seal.add_argument("--capture-dir", type=Path, required=True)
    seal.set_defaults(handler=_seal)
    audit = subparsers.add_parser("rl-accounting", help="audit a full RL stream or report a partial stock ledger receipt")
    audit.add_argument("--checkpoint", type=Path, required=True)
    audit.add_argument("--metadata", type=Path, required=True)
    audit.add_argument("--manifest", type=Path, help="sealed manifest.json next to its rank streams")
    audit.add_argument("--manifest-sha256")
    audit.add_argument("--parent-checkpoint", type=Path)
    audit.add_argument("--parent-metadata", type=Path)
    audit.add_argument("--estimator", type=Path, help="checkpoint-pinned runtime estimator receipt")
    audit.set_defaults(handler=_audit)
