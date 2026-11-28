"""Opt-in, trusted-local accounting for unchanged scripts.chat_rl.

Capture reads the stock module's accounting lines and the problem-stream and
checkpoint-save return boundaries. It writes geometry, problem IDs, shifted mask
counts, centered advantages and Python learning rates, not token contents.
It buffers one JSONL record per completed rank step and does not hook rewards
or change inputs, and observation does not synchronize the device.
Input/periodic checkpoint hashes and Python tracing/I/O are observational overhead;
this is not a throughput benchmark. Seal only after every rank has exited.
The pinned seal is a content attestation, not a cryptographic identity or remote
attestation of a hostile runner. Stock checkpoint metadata alone is partial.
Full-stream receipts independently count the official FLOP estimate, not hardware
instructions (for example, idle rows inside generate_multi are not billed per prompt).
New captures require a committed observer. A historical v3 seal can be verified
against its original commit's observer blob; a digest from uncommitted observer
bytes is unconfirmed and is not accepted as full-stream evidence.
"""

import ast
from contextlib import ExitStack, redirect_stdout
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys

from .decision import COURSE_REVISION, check_course_files
from .runtime import sha256_file, source_revision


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
MAX_RECORD = 16 * 1024
FORMAT = "fixed-chat-rl-rank-v3"
FULL_STREAM_SCOPE = "observed_fixed_rl_full_stream"
LEDGER_ONLY_SCOPE = "stock_checkpoint_ledger_only"
CREDIT_SCOPE = "observed_fixed_rl_selected_prefix"
CREDIT_FIELDS = ("updates", "positive_lr_updates", "valid_targets", "nonzero_credit_targets",
                 "positive_lr_nonzero_credit_updates", "positive_lr_nonzero_credit_targets")
ISOLATION = {"scope": "operator_attested_external_isolation", "network_disabled": True,
             "isolated_from_host_and_secrets": True, "pinned_inputs_immutable": True, "verified_by_tool": False}
PREFLIGHT_SCOPE = "all_built_rl_prompt_extrema_and_meta_graph"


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


def _launch(launch):
    _require(launch["schema_version"] == 1 and isinstance(launch["run_id"], str) and launch["run_id"].strip()
             and re.fullmatch(r"[0-9a-f]{40,64}", launch["source_revision"]), "invalid RL launch identity")
    stage, tag, _ = _id(launch["parent_checkpoint_id"])
    _require(_tag(launch["output_tag"]) and (stage != "rl" or tag != launch["output_tag"]),
             "RL capture needs an output tag distinct from its RL parent tag")
    for field in ("parent_checkpoint_sha256", "parent_metadata_sha256", "tokenizer_sha256"):
        _require(_digest(launch[field]), f"invalid RL launch pin: {field}")
    budget = launch["budget"]
    _require(set(budget) == set(DOMAINS) and all(_number(n) and n < 2**53 for n in budget.values())
             and 0 < sum(budget.values()) < 2**53, "invalid stock RL domain budget")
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


def _check_tokenizer(base, launch):
    path = base / "tokenizer/tokenizer.pkl"
    _require(sha256_file(path) == launch["tokenizer_sha256"], "RL tokenizer pin mismatch")
    return path


def _check_data(base, launch):
    for name, outputs in _prepared_outputs(base, launch):
        for path, wanted in outputs:
            _require(sha256_file(path) == wanted, f"RL prepared input pin mismatch: {name}/{path.name}")


def _render_extrema(base, launch, config):
    # Deliberately no ProblemStream/make_problem: TinyGSM eligibility executes programs.
    # Every built train row is a superset of those the stock loop may actually use.
    from nanochat.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(_check_tokenizer(base, launch).parent)
    _require(tokenizer.get_vocab_size() == config["vocab_size"], "pinned tokenizer and parent model vocabulary differ")
    extrema = {}
    for name, outputs in _prepared_outputs(base, launch):
        (train, wanted), *other = outputs
        least, most, rows = None, 0, 0
        hashed = hashlib.sha256()
        with train.open("rb") as stream:
            for raw in stream:
                hashed.update(raw)
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if "messages" not in row:  # stock CustomJSON shorthand
                    row = {"messages": [{"role": "user", "content": row["question"]},
                                        {"role": "assistant", "content": row["answer"]}]}
                size = len(tokenizer.render_for_completion(row))
                least = size if least is None else min(least, size)
                most = max(most, size)
                rows += 1
        _require(rows and hashed.hexdigest() == wanted, f"RL rendered artifact is empty or not pinned: {name}")
        for path, pin in other:
            _require(sha256_file(path) == pin, f"RL prepared input pin mismatch: {name}/{path.name}")
        extrema[name] = {"rows": rows, "min_prompt": least, "max_prompt": most}
    return extrema


def _meta_graph(meta):
    """Build the fixed loader's actual module structure without weights or forwards."""
    from dataclasses import asdict
    import torch
    from nanochat.checkpoint_manager import _patch_missing_config_keys
    from nanochat.gpt import GPT, GPTConfig

    config = dict(meta["model_config"])
    _patch_missing_config_keys(config)
    with torch.device("meta"):
        graph = GPT(GPTConfig(**config))
    model = {"config": asdict(graph.config), "official_matmul_parameters": graph.num_matmul_params(),
             "windows_left_distance": [w for w, _ in graph.window_sizes]}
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


def _preflight(args):
    launch = _launch(_object(args.launch))
    _require(launch["run_id"] == args.run_id, "RL preflight run ID mismatch")
    core = _origin(launch, capture=True)
    base = _base_dir()
    meta, ledger = _read_parent(base, launch)
    with redirect_stdout(sys.stderr):
        model = _meta_graph(meta)
        extrema = _render_extrema(base, launch, model["config"])
    inherited = ledger["train_flops"]
    bound = _upper_bound(launch, extrema, model, inherited)
    return _receipt(args, "ok" if bound["upper_lineage_flops"] <= CAP else "failed", PREFLIGHT_SCOPE,
                    source_revision=launch["source_revision"], course_revision=core["course_revision"],
                    editable_model_sha256=core["editable_model_sha256"],
                    launch_sha256=_sha(_encode(core)), model=model, extrema=extrema, inherited_flops=inherited, bound=bound)


def _check_preflight(core, proof):
    launch = core["launch"]
    _require(proof["schema_version"] == 1 and proof["tool"] == "rl-accounting-preflight" and proof["status"] == "ok"
             and proof["scope"] == PREFLIGHT_SCOPE and proof["run_id"] == launch["run_id"]
             and proof.get("source_revision") == launch["source_revision"]
             and proof.get("course_revision") == core["course_revision"]
             and proof.get("editable_model_sha256") == core["editable_model_sha256"]
             and proof["launch_sha256"] == _sha(_encode(core)), "missing compliant preflight for this pinned RL launch")
    bound = _upper_bound(launch, proof["extrema"], proof["model"], proof["inherited_flops"])
    _require(bound == proof["bound"] and bound["upper_lineage_flops"] <= CAP,
             "conservative RL preflight bound exceeds the strict cap or is inconsistent")
    return bound


def _capture_origin(core, proof, pin):
    _require(_digest(pin), "missing RL preflight SHA-256 pin")
    _check_preflight(core, proof)
    return core | {"preflight_sha256": pin, "preflight": proof, "isolation": ISOLATION}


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
            metadata, meta_sha256 = _snapshot(meta)
            _, stage = _ledger(metadata, identity)
            binding = [identity, sha256_file(model), meta_sha256, *_stock_charge(stage)]
        self.writer.save(step, binding)
        self.pending_save = None
        return binding[:3] if binding else None

    def observe(self, frame, event, arg):
        if event != "line" or (kind := self.anchors.get(frame.f_lineno)) is None:
            return self.observe
        values = frame.f_locals
        if kind == "load":
            _require(self.checkpoint_dir.is_dir() and _object(self.directory / "origin.json") == self.origin,
                     "stock RL output was not reserved for this launch")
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
    origin = _capture_origin(_origin(launch, capture=True),
                             _object(args.preflight, expected_sha256=args.preflight_sha256), args.preflight_sha256)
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
    _require(sha256_file(parent_model) == launch["parent_checkpoint_sha256"], "RL capture parent checkpoint pin mismatch")
    _check_tokenizer(base, launch)
    _check_data(base, launch)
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
             and isinstance(endpoint[2], list) and len(endpoint[2]) == 3, "rank zero has no final checkpoint observation")
    final = endpoint[2]
    _require(final[0] == f"rl:{launch['output_tag']}:{endpoint[1]}" and all(_digest(v) for v in final[1:]),
             "invalid final RL checkpoint binding")
    for path in expected_paths[1:]:
        _require(_last_record(path) == ["end", endpoint[1], None], f"rank did not complete the same RL step: {path.name}")
    return {"schema_version": 1, "format": FORMAT, "origin": origin, "final": final,
            "rank_sha256": [sha256_file(path) for path in expected_paths]}


def _seal(args):
    launch = _launch(_object(args.launch))
    _require(launch["run_id"] == args.run_id, "RL seal run ID mismatch")
    origin = _object(args.capture_dir / "origin.json")
    _require(origin == _capture_origin(_origin(launch), origin["preflight"], origin["preflight_sha256"]),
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
    _require(isinstance(binding, list) and len(binding) == 7 and binding[0] == identity
             and all(_digest(v) for v in binding[1:3]) and all(_number(v) for v in binding[3:]),
             "invalid payload at a stock RL save boundary")
    for reader in readers[1:]:
        _require(reader.read() == ["save", step, None], "stock RL save boundary disagrees across ranks")
    _require(binding[5:] == [done[d] for d in DOMAINS], "stock RL save debit differs from observed stream")
    _require(_rounded_matches(binding[4], [row[0] for row in locals_by_rank])
             and _rounded_matches(binding[3], [value for row in locals_by_rank for value in row]),
             "stock RL save rollout or policy charge differs from observed stream")
    return binding


def verify_lineage(manifest_path, *, manifest_sha256, source_revision, checkpoint_id, checkpoint_sha256, metadata_sha256, metadata,
                   parent_checkpoint_sha256, parent_metadata_sha256, parent_metadata, model, world_size=None):
    """Re-reduce a sealed stock rank stream; callers pin the manifest and checkpoint files independently."""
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
    terminal = manifest["final"]
    terminal_kind, terminal_tag, terminal_steps = _id(terminal[0])
    _require(terminal_kind == "rl" and terminal_tag == launch["output_tag"] and len(terminal) == 3
             and all(_digest(v) for v in terminal[1:]), "invalid RL terminal checkpoint seal")
    _require(launch["parent_checkpoint_sha256"] == parent_checkpoint_sha256
             and launch["parent_metadata_sha256"] == parent_metadata_sha256, "RL parent checkpoint/metadata bind mismatch")
    parent_id = launch["parent_checkpoint_id"]
    parent, _ = _ledger(parent_metadata, parent_id)
    ledger, final = _ledger(metadata, checkpoint_id)
    stage, tag, steps = _id(checkpoint_id)
    _require(stage == "rl" and launch["output_tag"] == tag and final["parent"] == parent_id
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
                    _require(boundary[:3] == terminal, "RL terminal save differs from the completion seal")
                if step == steps:
                    _require(boundary == [checkpoint_id, checkpoint_sha256, metadata_sha256, *_stock_charge(final)],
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
            "tokenizer_sha256": launch["tokenizer_sha256"],
            "flops_per_padded_position": unit, "domain_tokens": done, "steps": steps, "world_size": world,
            "manifest_sha256": manifest_sha256, "run_id": launch["run_id"],
            "source_revision": source_revision, "checkpoint_id": checkpoint_id,
            "course_revision": core["course_revision"], "course_sources": core["course_sources"],
            "editable_model_sha256": core["editable_model_sha256"],
            "checkpoint_sha256": checkpoint_sha256, "metadata_sha256": metadata_sha256}


def _receipt(args, status, scope, **fields):
    return {"schema_version": 1, "tool": args.command, "run_id": args.run_id, "status": status, "scope": scope, **fields}


def _checkpoint_hash(model, meta, identity):
    _, _, step = _id(identity)
    _require(model.name == f"model_{step:06d}.pt" and meta.name == f"meta_{step:06d}.json"
             and model.resolve().parent == meta.resolve().parent, "RL checkpoint file pair does not match its endpoint step")
    return sha256_file(model)


def _audit(args):
    meta, meta_sha = _snapshot(args.metadata)
    final = meta["compute_ledger"]["stages"][-1]
    identity = f"rl:{final['model_tag']}:{final['step']}"
    ledger, final = _ledger(meta, identity)
    model_sha = _checkpoint_hash(args.checkpoint, args.metadata, identity)
    if args.manifest is None:
        _require(not any((args.manifest_sha256, args.parent_checkpoint, args.parent_metadata, args.estimator)),
                 "parent and estimator bindings require --manifest")
        return _receipt(args, "partial", LEDGER_ONLY_SCOPE, checkpoint_id=identity,
                        checkpoint_sha256=model_sha, metadata_sha256=meta_sha, steps=final["step"],
                        domain_tokens={d: int(final[f"{d}_tokens"]) for d in DOMAINS},
                        stock_rollout_flops=final["rollout_flops"], stock_stage_flops=final["flops"],
                        stock_lineage_flops=ledger["train_flops"], stock_lineage_within_cap=ledger["train_flops"] <= CAP,
                        ledger=final,
                        trajectory_credit={"scope": "not_observed", "domains": None},
                        full_stream="not_observed", padded_positions=None, independent_flops=None)
    _require(all((args.manifest_sha256, args.parent_checkpoint, args.parent_metadata, args.estimator)),
             "a full stream audit requires --manifest-sha256, --parent-checkpoint, --parent-metadata and --estimator")
    parent_meta, parent_meta_sha = _snapshot(args.parent_metadata)
    parent_sha = _checkpoint_hash(args.parent_checkpoint, args.parent_metadata, final["parent"])
    estimate = _object(args.estimator)
    pin = estimate["checkpoint"]
    _require(estimate["schema_version"] == 1 and estimate["tool"] == "runtime" and estimate["status"] in {"ok", "partial"}
             and pin["model_sha256"] == model_sha and pin["meta_sha256"] == meta_sha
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
                           checkpoint_sha256=model_sha, metadata_sha256=meta_sha, metadata=meta,
                           parent_checkpoint_sha256=parent_sha, parent_metadata_sha256=parent_meta_sha,
                           parent_metadata=parent_meta, model=estimate["model"])
    _require(proof["run_id"] == args.run_id, "RL audit run ID mismatch")
    return {"schema_version": 1, "tool": args.command, **proof}


def register(subparsers):
    preflight = subparsers.add_parser("rl-accounting-preflight", help="bound stock RL using pinned built prompts and meta graph")
    preflight.add_argument("--launch", type=Path, required=True)
    preflight.set_defaults(handler=_preflight)
    capture = subparsers.add_parser("rl-accounting-capture", help="opt-in scalar observation of the unchanged stock RL launch")
    capture.add_argument("--launch", type=Path, required=True, help="JSON launch with explicit checkpoint, input and source pins")
    capture.add_argument("--capture-dir", type=Path, required=True, help="shared rank-stream output directory")
    capture.add_argument("--preflight", type=Path, required=True)
    capture.add_argument("--preflight-sha256", required=True)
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
