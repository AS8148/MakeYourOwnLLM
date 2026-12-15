"""Frozen suite partitions, paired official scores, and next-round decisions."""

import argparse
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import stat
import subprocess
import sys
import time
from itertools import accumulate


COURSE_REVISION = "a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0"
_REPO_ROOT = Path(__file__).resolve().parents[2]
# Protected course/starter files verified directly against git blobs at COURSE_REVISION.
# Editable training and model files are outside this list.
_COURSE_PATHS = frozenset({
    "scripts/evaluate.py",
    "scripts/chat_rl.py",
    "scripts/make_submission.py",
    "solvers/default.py",
    "tasks/eval_suite.py",
    "nanochat/__init__.py",
    "nanochat/checkpoint_manager.py",
    "nanochat/common.py",
    "nanochat/compute.py",
    "nanochat/engine.py",
    "nanochat/execution.py",
    "nanochat/flash_attention.py",
    "nanochat/inference.py",
    "nanochat/optim.py",
    "nanochat/tokenizer.py",
    "nanochat/rl.py",
    "nanochat/datapipe.py",
    "nanochat/dataset.py",
    "nanochat/rl_exclude.json",
})
EVALUATOR_COURSE_PATHS = (
    "scripts/evaluate.py", "scripts/make_submission.py", "solvers/default.py", "tasks/eval_suite.py",
    *(f"nanochat/{name}.py" for name in ("__init__", "checkpoint_manager", "common", "compute", "engine",
                                      "execution", "flash_attention", "inference", "optim", "tokenizer")),
)
_RELEASED_VAL_FILES = ("math_val.jsonl", "code_val.jsonl")
_KNOWN_COURSE_BLOBS = _COURSE_PATHS | frozenset(f"data/val/{name}" for name in _RELEASED_VAL_FILES)


@lru_cache(maxsize=None)
def course_file_sha256(name: str) -> str:
    """Return the SHA-256 digest of a protected course file at COURSE_REVISION from git."""
    require(name in _KNOWN_COURSE_BLOBS, f"no protected course pin for {name}")
    env = {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}
    try:
        with subprocess.Popen(
            ["git", "show", f"{COURSE_REVISION}:{name}"],
            cwd=_REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            blob, stderr = proc.communicate()
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(proc.returncode, proc.args, output=blob, stderr=stderr)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(
            f"cannot resolve protected course blob {name} at {COURSE_REVISION} in {_REPO_ROOT}"
        ) from exc
    return hashlib.sha256(blob).hexdigest()


def course_file_digests(paths) -> dict[str, str]:
    """Return {path: sha256} for protected course paths at COURSE_REVISION."""
    return {name: course_file_sha256(name) for name in paths}


class _LazyReleasedSha256(Mapping):
    """Lazily resolve released validation suite SHA-256 digests from COURSE_REVISION."""

    def __getitem__(self, key: str) -> str:
        if key not in _RELEASED_VAL_FILES:
            raise KeyError(key)
        return course_file_sha256(f"data/val/{key}")

    def __iter__(self):
        return iter(_RELEASED_VAL_FILES)

    def __len__(self) -> int:
        return len(_RELEASED_VAL_FILES)


RELEASED_SHA256 = _LazyReleasedSha256()
ARENA_RESULT_SCOPE = "completed_mini_arena_development_launch"
SUBSETS = {
    "math/arithmetic": 200, "math/gsm8k_easy": 147,
    "code/python_math": 200, "code/mbpp_easy": 91,
}
PANELS = ("development", "audit", "full")
PARTITION_RULE = "cs433-exp-v1-audit"
OFFICIAL_CONFIG = {
    "num_samples": 1, "temperature": 0.0, "top_k": 50, "max_new_tokens": 512,
    "math_aggregation": "first", "code_selection": "first",
}
CAP = 3_000_000_000_000_000_000
ALLOWANCE = 16384
DRAW_COUNT = 10_000
BOOTSTRAP_SEED = 8128


def _stream_sha256(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return _stream_sha256(stream)


def check_course_files(paths, *, root=None):
    """Verify working bytes against the installed course revision, including on dirty project HEADs."""
    root = (_REPO_ROOT if root is None else Path(root)).resolve()
    verified = {}
    for name in paths:
        require(name in _COURSE_PATHS, f"no protected course pin for {name}")
        expected = course_file_sha256(name)
        path = root / name
        require(path.resolve() == path and path.is_file() and sha256(path) == expected,
                f"protected course source differs from {COURSE_REVISION}: {name}")
        verified[name] = expected
    return verified


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return result


def _bad_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def _decode(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_bad_constant)


def _decode_object(payload, path):
    value = _decode(payload)
    require(isinstance(value, dict), f"{path}: expected JSON object")
    return value


def read_object(path):
    return _decode_object(path.read_text(encoding="utf-8"), path)


def _hashed_object(path):
    payload = path.read_bytes()
    return _decode_object(payload, path), hashlib.sha256(payload).hexdigest()


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def number(value):
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value)) and value >= 0


def count(value):
    return type(value) is int and value >= 0


def text(value):
    return isinstance(value, str) and bool(value.strip())


def checkpoint_id(value):
    return isinstance(value, str) and re.fullmatch(r"(?:base|sft|rl):[^:\s/\\]+:[0-9]+", value) is not None


def _key(row):
    require(isinstance(row, dict), "expected an item object")
    f, s, i = (row.get(k) for k in ("family", "subset", "id"))
    require(f"{f}/{s}" in SUBSETS and text(i), f"invalid item key: {(f, s, i)!r}")
    return f"{f}/{s}", i


def _jsonl(data):
    return ((_decode(line), line) for line in data.splitlines(keepends=True) if line.strip())


def build_partitions(released):
    """Derive the pinned panels from released bytes; never invoke the scorer."""
    official_files = {p.name for p in released.iterdir() if p.match("math_*.jsonl") or p.match("code_*.jsonl")}
    require(official_files == set(RELEASED_SHA256), "released suite filenames do not match the plan")
    ordered = {}
    grouped = {s: set() for s in SUBSETS}
    for name, expected in RELEASED_SHA256.items():
        payload = (released / name).read_bytes()
        require(hashlib.sha256(payload).hexdigest() == expected, f"released digest mismatch: {name}")
        ordered[name] = []
        for row, line in _jsonl(payload):
            subset, item_id = _key(row)
            require(row["family"] == name.split("_", 1)[0], f"wrong family in {name}")
            require(item_id not in grouped[subset], f"duplicate release item: {subset}/{item_id}")
            grouped[subset].add(item_id)
            ordered[name].append(((subset, item_id), line))
    require({s: len(ids) for s, ids in grouped.items()} == SUBSETS, "released subset counts do not match the plan")
    require(len({i for _, i in (key for rows in ordered.values() for key, _ in rows)}) == sum(SUBSETS.values()),
            "duplicate allowance-meter item ID across subsets")
    audit = set()
    for subset, ids in grouped.items():
        prefix = f"{PARTITION_RULE}|{subset.replace('/', '|')}|"
        ranked = sorted(ids, key=lambda i: (hashlib.sha256((prefix + i).encode()).digest(), i))
        audit.update((subset, i) for i in ranked[:len(ids) // 4])
    bodies = {}
    manifest = {"schema_version": 1, "partition_rule": PARTITION_RULE, "panels": {}}
    for panel in PANELS:
        files = {}
        membership = {s: [] for s in SUBSETS}
        for name, rows in ordered.items():
            kept = [(key, row) for key, row in rows if panel == "full" or ((key in audit) == (panel == "audit"))]
            for (subset, item_id), _ in kept:
                membership[subset].append(item_id)
            files[name] = b"".join(row for _, row in kept)
        bodies[panel] = files
        facts = {
            "file_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
            "counts": {s: len(ids) for s, ids in membership.items()}, "membership": membership,
        }
        manifest["panels"][panel] = dict(facts, panel_sha256=digest_json(facts))
    require(manifest["panels"]["full"]["file_sha256"] == RELEASED_SHA256, "released row bytes are not losslessly separable")
    return manifest, bodies


def _check_suite(directory, panel):
    found = {p.name for p in directory.iterdir() if p.match("math_*.jsonl") or p.match("code_*.jsonl")}
    require(found == set(panel["file_sha256"]), f"suite does not contain the frozen family files: {directory}")
    for name, expected in panel["file_sha256"].items():
        require(sha256(directory / name) == expected, f"panel file digest mismatch: {directory / name}")


def _partition(args):
    manifest, bodies = build_partitions(args.released)
    if args.write is not None:
        target = args.write.resolve()
        require(not target.is_relative_to(args.released.resolve()), "write the partition outside the released suite")
        target.mkdir(parents=True, exist_ok=False)
        for panel in PANELS[:2]:
            directory = target / panel
            directory.mkdir()
            for name, data in bodies[panel].items():
                (directory / name).write_bytes(data)
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.verify is not None:
        require(read_object(args.verify / "manifest.json") == manifest, "partition manifest does not match released bytes")
        for panel in PANELS[:2]:
            _check_suite(args.verify / panel, manifest["panels"][panel])
    return _receipt(args, "partition", "derived", partition_rule=manifest["partition_rule"], panels=manifest["panels"])


def _receipt(args, tool, scope, status="ok", **payload):
    return dict(schema_version=1, tool=tool, run_id=args.run_id, scope=scope, status=status, **payload)


def _artifact_pin(entry, field):
    expected = entry.get(f"{field}_sha256")
    require(digest(expected), f"{field} requires a SHA-256 pin")
    return expected


def _artifact(base, entry, field):
    path = base / entry[field]
    expected = _artifact_pin(entry, field)
    require(sha256(path) == expected, f"artifact digest mismatch: {path}")
    return path


def _artifact_bytes(base, entry, field):
    return _pinned_bytes(base / entry[field], _artifact_pin(entry, field), kind="artifact")


def _artifact_object(base, entry, field):
    return _pinned_receipt(base / entry[field], _artifact_pin(entry, field), kind="artifact")


_UNPINNED = object()


def _read_official_rows(path, panel, sha256_pin=_UNPINNED):
    require(sha256_pin is _UNPINNED or digest(sha256_pin), "rows requires a SHA-256 pin")
    hasher = hashlib.sha256()
    rows = {}
    expected = {(s, i) for s, ids in panel["membership"].items() for i in ids}
    with path.open("rb") as stream:
        for index, line in enumerate(stream, 1):
            hasher.update(line)
            row = _decode(line)
            key = _key(row)
            require(key not in rows, f"{path}:{index}: duplicate item {key!r}")
            require(key in expected, f"{path}:{index}: unexpected item {key!r}")
            require(type(row.get("correct")) is bool and type(row.get("over_allowance")) is bool
                    and count(row.get("tokens")) and number(row.get("flops")) and isinstance(row.get("output"), str)
                    and "extracted" in row and (isinstance(row["extracted"], str)
                    or (row["family"] == "math" and row["extracted"] is None)),
                    f"{path}:{index}: invalid official row fields")
            require(row["over_allowance"] == (row["tokens"] > ALLOWANCE)
                    and not (row["over_allowance"] and row["correct"]), f"{path}:{index}: inconsistent allowance")
            rows[key] = row
    fingerprint = hasher.hexdigest()
    require(sha256_pin is _UNPINNED or fingerprint == sha256_pin, f"artifact digest mismatch: {path}")
    require(rows.keys() == expected, f"{path}: missing {len(expected - rows.keys())} frozen items")
    return rows, fingerprint


def read_official_rows(path, panel, *, sha256_pin=_UNPINNED):
    return _read_official_rows(path, panel, sha256_pin)[0]


def official_counts(rows):
    counts = {s: {"correct": 0, "n": 0} for s in SUBSETS}
    for (subset, _), row in rows.items():
        counts[subset]["n"] += 1
        counts[subset]["correct"] += row["correct"]
    return counts


def macro(counts):
    return sum((Fraction(v["correct"], v["n"]) for v in counts.values()), Fraction()) / len(SUBSETS)


def _equal_number(actual, expected):
    return number(actual) and math.isclose(actual, expected, rel_tol=1e-14, abs_tol=0)


def validate_official(summary, rows):
    require(summary.get("config") == OFFICIAL_CONFIG, "not the official greedy evaluator configuration")
    counts = official_counts(rows)
    observed = summary["summary"]
    require(observed["num_problems"] == len(rows) and set(observed["subsets"]) == set(SUBSETS)
            and set(observed["families"]) == {"math", "code"}, "invalid official summary coverage")
    for subset, row in counts.items():
        actual = observed["subsets"][subset]
        require(type(actual["n"]) is int and actual["n"] == row["n"]
                and _equal_number(actual["accuracy"], row["correct"] / row["n"]),
                f"summary differs from rows: {subset}")
    for family in ("math", "code"):
        expected = sum(v["correct"] / v["n"] for s, v in counts.items() if s.startswith(f"{family}/")) / 2
        require(_equal_number(observed["families"][family], expected), f"family macro mismatch: {family}")
    require(_equal_number(observed["final_score"], float(macro(counts))), "official macro mismatch")
    tokens = [row["tokens"] for row in rows.values()]
    metered = observed["inference_tokens_per_problem"]
    require(metered == {"mean": sum(tokens) / len(rows), "max": max(tokens), "allowance": ALLOWANCE,
                        "over_allowance": sum(row["over_allowance"] for row in rows.values())}
            and _equal_number(observed["inference_flops_per_problem"], sum(row["flops"] for row in rows.values()) / len(rows)),
            "summary meter differs from rows")
    return counts


def _output_state(row):
    extracted = row["extracted"]
    if row["family"] == "math":
        return "number_extracted" if extracted else "missing_extracted_number"
    if not extracted.strip():
        return "empty_extracted_program"
    # Compile for standalone syntax only; never execute model-produced code.
    try:
        compile(extracted, "<extracted-program>", "exec", dont_inherit=True)
    except SyntaxError:
        return "syntactically_invalid_extracted_program"
    except (RecursionError, OverflowError):
        return "standalone_syntax_inconclusive"
    return "standalone_syntax_valid"


def _failure(row, output_state=None):
    if row["correct"]:
        return "correct"
    if row["over_allowance"]:
        return "over_allowance"
    state = output_state or _output_state(row)
    if row["family"] == "math":
        return "wrong_extracted_number" if state == "number_extracted" else state
    if state in ("empty_extracted_program", "syntactically_invalid_extracted_program", "standalone_syntax_inconclusive"):
        return state
    return "other_boolean_failure"


def _contrast(left, right, membership):
    result = {}
    for subset, ids in membership.items():
        differences = [right[subset, i]["correct"] - left[subset, i]["correct"] for i in ids]
        wins, losses = differences.count(1), differences.count(-1)
        discordant = wins + losses
        p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant)
        result[subset] = {
            "n": len(ids), "wins": wins, "losses": losses, "ties": len(ids) - discordant,
            "delta": sum(differences) / len(ids), "mcnemar_exact_two_sided_p": p,
        }
    return result


def _quantile(ordered, p):
    index = (len(ordered) - 1) * p
    low = int(index)
    return ordered[low] + (index - low) * (ordered[math.ceil(index)] - ordered[low])


def _bootstrap(membership, pairs):
    # Sum the paired differences across seeds for each item. Sampling these
    # sums keeps the same item in every arm and seed of a draw.
    rng = random.Random(BOOTSTRAP_SEED)
    subset_draws = {}
    for subset, ids in membership.items():
        histogram = Counter(sum(right[subset, i]["correct"] - left[subset, i]["correct"]
                                for left, right in pairs) for i in ids)
        values = sorted(histogram)
        cumulative = list(accumulate(histogram[v] for v in values))
        denominator = len(ids) * len(pairs)
        subset_draws[subset] = [sum(rng.choices(values, cum_weights=cumulative, k=len(ids))) / denominator
                                for _ in range(DRAW_COUNT)]
    family_draws = {f: [sum(x) / 2 for x in zip(*(v for s, v in subset_draws.items() if s.startswith(f"{f}/")))]
                    for f in ("math", "code")}
    macro_draws = [sum(x) / len(SUBSETS) for x in zip(*subset_draws.values())]

    def interval(draws):
        draws.sort()
        return [_quantile(draws, .025), _quantile(draws, .975)]

    return {"macro": interval(macro_draws), "families": {f: interval(v) for f, v in family_draws.items()},
            "subsets": {s: interval(v) for s, v in subset_draws.items()}}


def _layout(layout):
    require(layout.get("batch_size") == 256 and count(layout.get("world_size")) and layout["world_size"] > 0
            and all(text(layout.get(name)) for name in ("backend", "dtype", "device")), "invalid evaluation layout")
    return layout


def _official_target(args):
    # Use the fixed resolver, on this explicitly requested launch path only.
    from nanochat.checkpoint_manager import checkpoint_dir_of, find_last_step
    from nanochat.common import get_base_dir

    ident = args.model or args.checkpoint_id
    require(checkpoint_id(ident), "evaluation requires an explicit stage:tag:step")
    stage, tag, raw_step = ident.split(":")
    require(tag not in (".", ".."), "checkpoint tag must name one cache directory")
    step = int(raw_step)
    if args.submission is None:
        directory = Path(checkpoint_dir_of(stage, tag))
        tokenizer = Path(get_base_dir()) / "tokenizer"
        model = ident
    else:
        submission = args.submission.resolve(strict=True)
        manifest = read_object(submission / "submission.json")
        require(manifest.get("models") == {"policy": "policy"} and not (submission / "policy").is_symlink(),
                "submission must declare its bundled policy directory")
        from scripts.evaluate import load_submission

        directory = Path(load_submission(str(args.submission.resolve()))[0])
        require(len(list(directory.glob("model_*.pt"))) == 1 and find_last_step(directory) == step,
                "submission must contain the selected explicit checkpoint step")
        tokenizer = directory / "tokenizer"
        model = str(directory)
    return model, {
        "checkpoint": directory / f"model_{step:06d}.pt", "metadata": directory / f"meta_{step:06d}.json",
        "tokenizer": tokenizer / "tokenizer.pkl", "token_bytes": tokenizer / "token_bytes.pt",
    }


_FILE_IDENTITY_FIELDS = ("device_id", "inode", "bytes", "mtime_ns", "ctime_ns")


def _stat_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _stable_eval_sha256(path, info):
    """Read a non-weight evaluator asset without mixing file identities."""
    require(stat.S_ISREG(info.st_mode), f"expected regular evaluation artifact: {path}")
    identity = _stat_identity(info)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        require(stat.S_ISREG(opened.st_mode) and _stat_identity(opened) == identity,
                f"evaluation input changed while opening: {path}")
        fingerprint = _stream_sha256(stream)
        require(_stat_identity(os.fstat(stream.fileno())) == identity and _stat_identity(path.stat()) == identity,
                f"evaluation input changed while hashing: {path}")
    return fingerprint


def _snapshot(files):
    result = {}
    for name, path in files.items():
        path = path.resolve(strict=True)
        info = path.stat()
        artifact = {"path": str(path), **dict(zip(_FILE_IDENTITY_FIELDS, _stat_identity(info), strict=True))}
        if name == "checkpoint":
            require(stat.S_ISREG(info.st_mode), f"expected regular evaluation artifact: {path}")
        else:
            artifact["sha256"] = _stable_eval_sha256(path, info)
        result[name] = artifact
    return result


def _official_layout(device_type, world_size):
    import torch
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.flash_attention import USE_FA3

    if device_type == "cuda":
        require(torch.cuda.device_count() >= world_size, "not enough visible CUDA devices for the recorded world size")
        devices = {(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(world_size)}
        require(len(devices) == 1, "paired evaluation requires homogeneous devices")
        device = next(iter(devices))[0]
    else:
        require(world_size == 1, "fixed distributed evaluator requires CUDA")
        if device_type == "mps":
            require(torch.backends.mps.is_available(), "requested MPS backend is unavailable")
        device = f"{device_type}:{platform.machine()}"
    return {"batch_size": 256, "world_size": world_size, "backend": "FA3" if USE_FA3 else "PyTorch SDPA",
            "device": device, "device_type": device_type, "dtype": str(COMPUTE_DTYPE),
            "torch_version": str(torch.__version__)}


_EVAL_ARTIFACT_PINS = ("metadata", "tokenizer", "token_bytes")
_EVAL_LAYOUT_PINS = ("dtype", "backend")
SCORER_LAYOUT_PREFIX = "CS433_SCORER_LAYOUT "
SCORER_LAYOUT_SCOPE = "operator_reviewed_launcher_pre_exec"


def _launcher_policy(path, pin):
    """Verify the operator-reviewed launch prefix, not its isolation or ancillary assets."""
    require(path.is_absolute() and path == path.resolve(strict=True) and path.is_file(),
            "development launcher policy must be an absolute regular file without symlinks")
    policy = _pinned_receipt(path, pin, kind="development launcher policy")
    require(policy.keys() == {"argv_prefix", "executable_sha256"}, "invalid development launcher policy fields")
    prefix = policy["argv_prefix"]
    require(isinstance(prefix, list) and bool(prefix)
            and all(isinstance(arg, str) and "\0" not in arg and arg != "--" for arg in prefix),
            "development launcher policy requires a literal argv prefix without the -- delimiter")
    executable = Path(prefix[0])
    require(executable.is_absolute() and executable == executable.resolve(strict=True)
            and executable.is_file() and os.access(executable, os.X_OK),
            "development launcher executable must be an absolute executable file without symlinks")
    executable_pin = policy["executable_sha256"]
    require(digest(executable_pin) and _stable_eval_sha256(executable, executable.stat()) == executable_pin,
            "development launcher executable digest mismatch")
    return {"path": str(path), "sha256": pin, **policy}


def _native_eval_argv(*, world_size, suite, summary, rows, device_type, ident, submission=None):
    command = [sys.executable]
    if world_size > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world_size}"]
    command += ["-m", "scripts.evaluate", "--suite", str(suite), "--output", str(summary), "--save-outputs", str(rows),
                "--device-type", device_type, "--batch-size", "256"]
    command += ["--model", ident] if submission is None else ["--submission", str(submission)]
    return command


def _development_launch_binding(launcher, native_argv):
    return launcher | {"native_argv": native_argv, "launch_argv": [*launcher["argv_prefix"], "--", *native_argv]}


def _official_device_uuids(device_type, world_size):
    if device_type != "cuda":
        return []
    import torch

    uuids = [getattr(torch.cuda.get_device_properties(i), "uuid", None) for i in range(world_size)]
    return [str(uuid) for uuid in uuids] if all(uuids) else []


def _launcher_scorer_layout(stdout, expected_layout, expected_uuids):
    # The reviewed launcher, not the stock scorer or its generated code, emits
    # this first merged-log record from its final execution environment.
    with stdout.open(encoding="utf-8") as stream:
        line = stream.readline()
    require(line.startswith(SCORER_LAYOUT_PREFIX) and line.endswith("\n"),
            "development launcher did not emit the first CS433_SCORER_LAYOUT record")
    observed = _decode_object(line[len(SCORER_LAYOUT_PREFIX):], stdout)
    require(digest_json(observed) == digest_json(expected_layout | {"device_uuids": expected_uuids}),
            "development launcher's isolated scorer layout differs from the expected runtime")
    uuids = observed.pop("device_uuids")
    return {"scope": SCORER_LAYOUT_SCOPE, "layout": observed, "device_uuids": uuids}


def _capture_eval(args):
    require(args.execute, "explicit --execute is required to launch the unchanged official evaluator")
    require(args.isolated_offline, "--isolated-offline is required: the released code executor is not a security sandbox")
    require(args.world_size > 0 and not any(name in os.environ for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")),
            "launch diagnostics outside an existing distributed worker")
    require((args.submission is None) == (args.checkpoint_id is None), "--checkpoint-id is required only with --submission")
    launcher_path = getattr(args, "development_launcher", None)
    launcher_pin = getattr(args, "development_launcher_sha256", None)
    manifest_sha = getattr(args, "experiment_manifest_sha256", None)
    require((launcher_path is None and launcher_pin is None and manifest_sha is None)
            or (args.panel == "development" and args.submission is None and launcher_path is not None
                and digest(launcher_pin) and digest(manifest_sha)),
            "development launcher requires an explicit development model, policy path/hash and experiment manifest hash")
    pins = {name: getattr(args, f"expect_{name}_sha256", None) for name in _EVAL_ARTIFACT_PINS}
    requested = {name: getattr(args, f"expect_{name}", None) for name in _EVAL_LAYOUT_PINS}
    bundled = any(value is not None for value in (*pins.values(), *requested.values()))
    if bundled:
        require(all(map(digest, pins.values())) and all(map(text, requested.values())),
                "runner evaluation expectations require metadata, tokenizer, token bytes, dtype and backend together")
    if args.panel != "development":
        require(args.freeze is not None and digest(args.freeze_sha256),
                f"{args.panel} evaluation requires a pinned development freeze")
    require((getattr(args, "compliance_failure", None) is None) == (getattr(args, "compliance_failure_sha256", None) is None),
            "compliance failure requires both a receipt and its SHA-256")
    reproduction = getattr(args, "reproduction_manifest", None)
    options = (reproduction, getattr(args, "reproduction_manifest_sha256", None), getattr(args, "reproduction_package", None))
    require(not any(options) or (all(options) and args.panel == "full" and args.model is not None
            and getattr(args, "compliance_failure", None) is None),
            "reproduction requires full suite, an explicit fresh model and a pinned release manifest/original package; declare any fallback proof in the manifest")
    from .diagnosis import fixed_source_sha256
    from .strata import launch_binding as strata_launch_binding
    from .runtime import source_revision

    revision = source_revision()
    protected = check_course_files(EVALUATOR_COURSE_PATHS)
    official_sources = fixed_source_sha256()
    require(text(revision), "could not identify the evaluation source revision")
    frozen, _ = build_partitions(args.released)
    panel = frozen["panels"][args.panel]
    suite = args.suite.resolve(strict=True)
    _check_suite(suite, panel)
    model, files = _official_target(args)
    before = _snapshot(files)
    ident = args.model or args.checkpoint_id
    if bundled:
        for name, pin in pins.items():
            require(before[name]["path"] == str(files[name].absolute()), f"unsafe evaluation {name} path: {files[name]}")
            require(before[name]["sha256"] == pin, f"resolved evaluation {name} does not match the predeclared hash")
    strata_fields = strata_launch_binding(args, panel, revision, ident, before)
    if args.panel == "development":
        # Training row length is independent of the model's inference context.
        metadata = _pinned_receipt(files["metadata"], before["metadata"]["sha256"], kind="checkpoint metadata")
        context = (metadata.get("model_config") or {}).get("sequence_len")
        row_length = metadata.get("max_seq_len") if ident.startswith(("base:", "sft:")) else None
        strata_fields.update(model_context_tokens=context if count(context) and context > 0 else None,
                             training_sequence_tokens=row_length if count(row_length) and row_length > 0 else None)
    layout = _official_layout(args.device_type, args.world_size)
    if bundled:
        require(all(layout[key] == value for key, value in requested.items()),
                "runtime layout differs from plan; no automatic backend or dtype fallback")
    reproduction_sha = None
    if args.panel == "audit":
        from .release import _frozen_audit_trial, _scorer_protocol

        require(args.submission is None, "audit evaluates the explicitly chosen checkpoint or reference")
        freeze = _pinned_receipt(Path(args.freeze), args.freeze_sha256, kind="artifact")
        require(freeze.get("tool") == "after-round" and freeze.get("schema_version") == 1
                and freeze.get("status") in ("ok", "partial") and freeze.get("source_revision") == revision
                and freeze.get("panel_sha256") == frozen["panels"]["development"]["panel_sha256"],
                "invalid development freeze for audit")
        endpoint = _frozen_audit_trial(freeze, ident)
        require(endpoint["checkpoint_id"] == ident and endpoint["checkpoint_layout"] == layout
                and endpoint["checkpoint_metadata_sha256"] == before["metadata"]["sha256"],
                "checkpoint or layout is not the frozen audit pair")
        require(all(before[key]["path"] == str(files[key].absolute()) for key in _EVAL_ARTIFACT_PINS)
                and endpoint.get("source_and_tokenizer") == _scorer_protocol(before, official_sources),
                "audit scorer or tokenizer differs from the frozen development protocol")
    elif args.panel == "full":
        if reproduction is not None:
            from .release import _authorize_reproduction

            reproduction_sha = _authorize_reproduction(args, revision, before, layout, official_sources)
        else:
            from .release import _authorize_full

            _authorize_full(args, revision, before, official_sources, frozen["panels"], ident)
    paths = [args.summary.resolve(), args.rows.resolve(), args.stdout.resolve()]
    if args.output is not None:
        paths.append(args.output.resolve())
    require(len(set(paths)) == len(paths) and all(not p.exists() and not p.is_relative_to(suite)
            and not p.is_relative_to(args.released.resolve()) for p in paths), "evaluation outputs must be new files outside the suites")
    summary, rows, stdout = paths[:3]
    command = _native_eval_argv(world_size=args.world_size, suite=suite, summary=summary, rows=rows,
                                device_type=args.device_type, ident=ident,
                                submission=None if args.submission is None else args.submission.resolve())
    launcher_fields = {}
    if launcher_path is not None:
        launcher = _launcher_policy(launcher_path, launcher_pin)
        launch = _development_launch_binding(launcher, command)
        launcher_fields = {"development_launcher": launch, "experiment_manifest_sha256": manifest_sha}
        command = launch["launch_argv"]
        expected_uuids = _official_device_uuids(args.device_type, args.world_size)
    t0 = time.perf_counter()
    with stdout.open("x", encoding="utf-8") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False,
                                 cwd=Path(__file__).resolve().parents[2])
    elapsed = time.perf_counter() - t0
    require(process.returncode == 0, f"official evaluator exited {process.returncode}; see {stdout}")
    if launcher_path is not None:
        require(_launcher_policy(launcher_path, launcher_pin) == launcher,
                "development launcher policy or executable changed during the official launch")
        observed = _launcher_scorer_layout(stdout, layout, expected_uuids)
        launcher_fields["scorer_layout_evidence"] = observed
        layout = observed["layout"]
    after_model, after_paths = _official_target(args)
    after = _snapshot(after_paths)
    require(model == after_model and before == after and source_revision() == revision and fixed_source_sha256() == official_sources
            and check_course_files(EVALUATOR_COURSE_PATHS) == protected,
            "resolved evaluation inputs changed during the official launch")
    _check_suite(suite, panel)
    report, summary_sha256 = _hashed_object(summary)
    require(report.get("model") == model and Path(report["suite"]).resolve() == suite,
            "official launch reported a different checkpoint or suite")
    official_rows, rows_sha256 = _read_official_rows(rows, panel)
    validate_official(report, official_rows)
    return _receipt(args, "official-eval", "measured_unchanged_official_evaluator_launch",
                    source_revision=revision, panel=args.panel, panel_sha256=panel["panel_sha256"],
                    course_revision=COURSE_REVISION, protected_course_sha256=protected,
                    editable_model_sha256=official_sources["nanochat/gpt.py"],
                    fixed_source_sha256=official_sources, suite=str(suite), suite_file_sha256=panel["file_sha256"],
                    isolation={"scope": "operator_attested_external_isolation", "network_disabled": True,
                               "isolated_from_host_and_secrets": True, "verified_by_tool": False},
                    checkpoint_id=ident,
                    metadata_sha256=before["metadata"]["sha256"], resolved_model=model,
                    before=before, after=after, layout=layout, process_elapsed_seconds=elapsed,
                    freeze_sha256=args.freeze_sha256 if args.panel != "development" else None,
                    reproduction_authorization_sha256=reproduction_sha,
                    reproduction_manifest_sha256=args.reproduction_manifest_sha256 if reproduction_sha is not None else None,
                    summary=str(summary), summary_sha256=summary_sha256, rows=str(rows), rows_sha256=rows_sha256,
                    **strata_fields, **launcher_fields,
                    stdout=str(stdout), stdout_sha256=sha256(stdout))


def _launch_binding(base, entry, panel, revision, ident, expected_run=None, metadata_sha=None):
    launch = _artifact_object(base, entry["launch"], "receipt")
    require(launch.get("tool") == "official-eval" and launch.get("schema_version") == 1 and launch.get("status") == "ok"
            and launch.get("source_revision") == revision and launch.get("checkpoint_id") == ident
            and launch.get("panel_sha256") == panel["panel_sha256"] and launch.get("layout") == entry["layout"]
            and launch.get("suite_file_sha256") == panel["file_sha256"]
            and bool(launch.get("fixed_source_sha256"))
            and launch.get("course_revision") == COURSE_REVISION
            and launch.get("protected_course_sha256") == course_file_digests(EVALUATOR_COURSE_PATHS)
            and launch.get("editable_model_sha256") == launch["fixed_source_sha256"].get("nanochat/gpt.py")
            and digest(launch["fixed_source_sha256"].get("nanochat/gpt.py"))
            and launch.get("isolation", {}).get("scope") == "operator_attested_external_isolation"
            and launch["isolation"].get("network_disabled") is True
            and launch["isolation"].get("isolated_from_host_and_secrets") is True
            and launch["isolation"].get("verified_by_tool") is False
            and (expected_run is None or launch.get("run_id") == expected_run)
            and launch.get("before") == launch.get("after") and isinstance(launch.get("before"), dict)
            and Path(launch["before"]["checkpoint"]["path"]).is_absolute()
            and launch["before"]["metadata"]["sha256"] == launch.get("metadata_sha256")
            and all(digest(launch["before"].get(k, {}).get("sha256")) for k in ("tokenizer", "token_bytes"))
            and digest(launch.get("metadata_sha256")) and (metadata_sha is None or launch["metadata_sha256"] == metadata_sha)
            and all(launch.get(f"{field}_sha256") == entry[f"{field}_sha256"] for field in ("summary", "rows")),
            "official evaluator launch receipt does not bind the resolved checkpoint and outputs")
    return launch


_CHECKPOINT_PINS = ("checkpoint_id", "metadata_sha256")


def _seed_ledger(meta, ident):
    kind, tag, step = ident.split(":")
    step = int(step)
    ledger = (meta.get("compute_ledger") or {}).get("stages")
    require(isinstance(ledger, list) and ledger and step > 0, "seed evidence requires a trained checkpoint ledger")
    tail = ledger[-1]
    require((tail.get("stage"), tail.get("model_tag"), tail.get("step")) ==
            ("base_train" if kind == "base" else kind, tag, step)
            and meta.get("step", tail["step"] if kind == "rl" else None) == step,
            "seed evidence metadata does not identify the checkpoint's ledger endpoint")
    return ledger


def _fresh_seed(meta, checkpoint, seed):
    ledger = _seed_ledger(meta, checkpoint["checkpoint_id"])
    flags = meta.get("user_config") or {}
    saved = flags.get("seed")
    actual = 42 if saved is None else saved  # The stock trainer records null when using its default.
    require(checkpoint["checkpoint_id"].startswith("base:") and len(ledger) == 1
            and type(flags.get("resume_from_step")) is int and flags["resume_from_step"] == -1
            and flags.get("init_from") is None and ledger[0].get("init_from") is None,
            "independent seed evidence requires fresh pretraining, not a resumed or inherited initialization")
    require("seed" in flags and type(actual) is int and actual == seed,
            f"checkpoint metadata does not bind the declared initialization seed {seed}")
    return {k: checkpoint[k] for k in _CHECKPOINT_PINS}


def _seed_metadata(base, origin, checkpoint, path):
    # Native paths work in place; the existing stage-archive convention also allows relocation.
    archive = next((row for row in origin.get("stages", [])
                    if row.get("checkpoint_id") == checkpoint["checkpoint_id"]), None)
    if archive is not None:
        require(all(archive.get(k) == checkpoint[k] for k in _CHECKPOINT_PINS),
                "seed archive differs from the completed runner checkpoint pins")
        path = base / archive["metadata"]
    return _pinned_receipt(path, checkpoint["metadata_sha256"], kind="seed metadata")


def _native_seed(base, origin, checkpoint, meta, seed, revision, protocol, cache, *, arena_trace=None):
    """Follow a pinned native fork to the PT checkpoint that actually initialized its weights."""
    from .release import focused_lock_sha256

    result = _cached_receipt(base, origin, cache)
    attempt = _artifact_object(base, origin, "attempt")
    plan = attempt["plan"]
    action = result.get("action")
    arena = arena_trace is not None
    scope = ARENA_RESULT_SCOPE if arena else "completed_explicit_experiment_launch"
    require(result.get("schema_version") == 1 and result.get("scope") == scope
            and action in ("train", "sft", "rl") and result.get("source_revision") == revision
            and result.get("lock_sha256") == focused_lock_sha256() and type(result.get("seed")) is int and result["seed"] == seed
            and attempt.get("scope") == "attempt_not_completion_evidence"
            and plan.get("scope") == "resolved_plan_not_execution_evidence" and type(plan.get("seed")) is int
            and all(digest(result.get(k)) and result[k] == attempt.get(k) for k in ("manifest_sha256", "approval_sha256"))
            and all(result.get(k) == plan.get(k) for k in ("schema_version", "action", "run_id", "source_revision",
                    "cache_dir", "lock_sha256", "candidate", "seed", "layout", "model_config"))
            and all(plan.get(k) == protocol[k] for k in ("tokenizer_sha256", "token_bytes_sha256")),
            f"paired seed origin does not bind a completed native launch and attempt for seed {seed}")
    if arena:
        require(action in ("train", "rl") and isinstance(plan.get("mini"), dict) and result.get("mini") == plan["mini"],
                "arena seed origin does not bind the planned training view")
        arena_trace.append((plan, result))
    records = result["checkpoints"]
    require([row["checkpoint_id"].split(":")[0] for row in records] == {
                "train": ["base", "sft"], "sft": ["sft"], "rl": ["rl"]}[action]
            and all(checkpoint_id(row.get("checkpoint_id")) and digest(row.get("metadata_sha256")) for row in records)
            and sum(all(row.get(k) == checkpoint[k] for k in _CHECKPOINT_PINS) for row in records) == 1
            and meta.get("model_config") == plan["model_config"],
            "paired seed origin does not bind the scored checkpoint and metadata")
    if arena:
        record = next(row for row in records if row["checkpoint_id"] == checkpoint["checkpoint_id"])
        require(checkpoint["model_file_identity"] == record["model_file_identity"],
                "arena scoring origin does not bind the completed weights")
    ledger = _seed_ledger(meta, checkpoint["checkpoint_id"])
    stages = plan.get("stages", [])
    require(action == "rl" or [stage.get("checkpoint_id") for stage in stages] ==
            [row["checkpoint_id"] for row in records], "paired seed attempt stage IDs differ from the completed launch")
    if action == "train":
        pt = records[0]
        pt_id = pt["checkpoint_id"]
        require(plan.get("parent") is None and stages[0].get("parent") is None
                and type(stages[0]["user_config"].get("seed")) is int and stages[0]["user_config"]["seed"] == seed,
                "paired seed origin requires a fresh PT attempt with the declared seed")
        if checkpoint["checkpoint_id"] == pt_id:
            return _fresh_seed(meta, pt, seed)
        _, tag, step = pt_id.split(":")
        require(tag not in (".", "..") and stages[1].get("parent") == ledger[-1].get("parent") == pt_id,
                "paired SFT seed origin does not bind its native PT parent")
        path = Path(plan["cache_dir"]) / "base_checkpoints" / tag / f"meta_{int(step):06d}.json"
        pt_meta = _seed_metadata(base, origin, pt, path)
        require(pt_meta.get("model_config") == plan["model_config"] and _seed_ledger(pt_meta, pt_id) == ledger[:-1],
                "paired SFT metadata differs from its pinned PT lineage")
        return _fresh_seed(pt_meta, pt, seed)

    parent, parent_origin = plan.get("parent"), origin.get("parent")
    require(isinstance(parent, dict) and isinstance(parent_origin, dict)
            and checkpoint_id(parent.get("checkpoint_id")) and digest(parent.get("result_sha256"))
            and parent["result_sha256"] == parent_origin.get("receipt_sha256")
            and ledger[-1].get("parent") == parent["checkpoint_id"]
            and (action == "rl" or stages[0].get("parent") == parent["checkpoint_id"]),
            "paired fork seed origin requires the native attempt's exact pinned parent result and attempt")
    parent_meta = _seed_metadata(base, parent_origin, parent, Path(parent["metadata_file"]))
    require(_seed_ledger(parent_meta, parent["checkpoint_id"]) == ledger[:-1],
            "paired fork metadata differs from its pinned parent lineage")
    return _native_seed(base, parent_origin, parent, parent_meta, seed, revision, protocol, cache, arena_trace=arena_trace)


def _arm_seed(base, entry, arm, meta, seed, revision, cache, *, arena=False):
    if "origin" not in entry:
        require(not arena, "arena comparisons require pinned training origins")
        require(arm["checkpoint_id"].startswith("base:"), "multi-seed scores for derived checkpoints require a pinned native origin")
        return {"seed": seed, "basis": "fresh_pt_checkpoint_metadata",
                "initialization_checkpoint": _fresh_seed(meta, arm, seed)}
    origin = entry["origin"]
    cache = {} if cache is None else cache
    arena_trace = [] if arena else None
    initialization = _native_seed(base, origin, arm, meta, seed, revision, arm["source_and_tokenizer"],
                                  cache, arena_trace=arena_trace)
    if arena:
        cache["arena", arm["checkpoint_id"]] = arena_trace
    return {"seed": seed, "basis": "completed_native_training_ancestry",
            "receipt_sha256": origin["receipt_sha256"], "attempt_sha256": origin["attempt_sha256"],
            "initialization_checkpoint": initialization}


def _checkpoint_pair(model, metadata, step):
    return (model.name == f"model_{step:06d}.pt" and metadata.name == f"meta_{step:06d}.json"
            and model.is_file() and model.resolve().parent == metadata.resolve().parent)


def _arm(base, entry, panel, revision, *, seed=None, origin_cache=None, arena=False):
    ident = entry.get("checkpoint_id")
    require(checkpoint_id(ident), "expected an explicit stage:tag:step")
    _layout(entry["layout"])
    launch = _launch_binding(base, entry, panel, revision, ident, expected_run=entry["run_id"],
                             metadata_sha=entry["metadata_sha256"])
    require(launch.get("reproduction_authorization_sha256") is None, "reproduction-only scores cannot enter paired evaluation")
    require(launch.get("resolved_model") == ident, "paired result was not captured for this explicit model spec")
    model = base / entry["checkpoint"]
    require(model.is_file(), f"paired checkpoint file is missing: {model}")
    step = int(ident.rsplit(":", 1)[1])
    metadata = base / entry["metadata"] if "metadata" in entry else model.with_name(f"meta_{step:06d}.json")
    meta = _pinned_receipt(metadata, entry["metadata_sha256"], kind="checkpoint metadata")
    summary = _artifact_object(base, entry, "summary")
    require(summary.get("model") == ident, "official summary checkpoint differs")
    require(Path(summary["suite"]).resolve() == (base / entry["suite_dir"]).resolve(),
            "official summary suite path differs (run from the original evaluation working directory)")
    _check_suite(base / entry["suite_dir"], panel)
    rows = read_official_rows(base / entry["rows"], panel, sha256_pin=_artifact_pin(entry, "rows"))
    counts = validate_official(summary, rows)
    flops = summary["budget"]["total_flops"]
    require(number(flops), "invalid official lineage total")
    arm = {
        "checkpoint_id": ident,
        "metadata_sha256": launch["metadata_sha256"], "launch_sha256": entry["launch"]["receipt_sha256"],
        "source_and_tokenizer": {"scorer_sources_sha256": digest_json(launch["fixed_source_sha256"]),
                                 "tokenizer_sha256": launch["before"]["tokenizer"]["sha256"],
                                 "token_bytes_sha256": launch["before"]["token_bytes"]["sha256"]},
        "rows_sha256": entry["rows_sha256"], "summary_sha256": entry["summary_sha256"],
        "layout": entry["layout"], "run_id": entry["run_id"], "counts": counts, "macro": float(macro(counts)),
        "audit_freeze_sha256": launch.get("freeze_sha256"),
        "strata_binding": launch.get("strata_binding"), "model_context_tokens": launch.get("model_context_tokens"),
        "training_sequence_tokens": launch.get("training_sequence_tokens"),
        **({"strata_bindings": launch["strata_bindings"]} if "strata_bindings" in launch else {}),
        "lineage_flops": flops, "meter": summary["summary"]["inference_tokens_per_problem"],
    }
    if arena:
        arm["model_file_identity"] = [launch["before"]["checkpoint"][key] for key in _FILE_IDENTITY_FIELDS]
    if seed is not None:
        arm["training_seed_binding"] = _arm_seed(base, entry, arm, meta, seed, revision, origin_cache, arena=arena)
    return arm, rows


def _observed_label(label, item, family):
    def stage(name):
        data = item.get(name)
        return data if isinstance(data, dict) and data.get("status") == "observed" else {}

    if label in {"observed_eos", "observed_generation_cap"}:
        termination = stage("termination")
        steps, limit = termination.get("steps"), termination.get("limit")
        if not (count(steps) and count(limit) and 0 < steps <= limit and termination.get("limit_sources")):
            return False
        if label == "observed_eos":
            return termination.get("kind") == "terminal_token" and termination.get("terminal_token") in {"assistant_end", "bos"}
        return termination.get("kind") == "generation_cap" and termination.get("terminal_token") is None and steps == limit
    if label == "calculator_error":
        return any(call.get("returned_none") is True for call in stage("calculator").get("calls", []))
    if label == "parser_precedence":
        return family == "math" and bool(stage("parser").get("matching_alternatives"))
    if label in {"missing_extractable_answer", "empty_extracted_program", "unterminated_code_fence"}:
        return label in stage("parser").get("format_observations", [])
    if family != "code":
        return False
    if label == "syntax_error":
        return stage("syntax").get("kind") == "syntax_error"
    execution = stage("execution")
    if label == "execution_timeout":
        return execution.get("timeout") is True
    if label == "memory_limit_reported":
        return execution.get("memory_exceeded") is True
    exception = execution.get("exception_type")
    from_test = execution.get("failure_origin") == "test"
    if label == "test_assertion_failure":
        return from_test and exception == "AssertionError"
    return (label == "execution_exception" and text(exception) and exception != "SyntaxError"
            and execution.get("timeout") is not True
            and not (from_test and exception == "AssertionError"))


_GENERATION_ROW_FIELDS = ("id", "family", "subset", "output", "tokens", "flops", "over_allowance")
_EXECUTION_LABELS = {"execution_timeout", "execution_exception", "test_assertion_failure", "memory_limit_reported"}


def _diagnoses(path, panel_sha256, arms, source_revision, opponents):
    index, index_sha256 = _hashed_object(path)
    expected = {"schema_version": 1, "panel": "development", "panel_sha256": panel_sha256,
                "source_revision": source_revision}
    require(all(index.get(k) == v for k, v in expected.items())
            and index.get("tool") == "diagnose" and index.get("status") in {"ok", "partial", "not_observed"},
            "diagnosis panel or source revision differs")
    labels, regressions, items, seen = Counter(), {}, [], set()
    for slot in index["observations"]:
        trace = _artifact_object(path.parent, slot, "trace")
        key = _key(trace["official_row"])
        checkpoint = trace["checkpoint_id"]
        require(checkpoint in arms and key in arms[checkpoint][1], "diagnosis does not name a paired row")
        arm, records = arms[checkpoint]
        row = records[key]
        require(all(trace.get(k) == v for k, v in expected.items()) and trace.get("tool") == "diagnosis-trace"
                and not row["correct"] and trace["official_row"] == row and trace.get("layout") == arm["layout"]
                and all(trace.get(k) == arm[v] for k, v in (("checkpoint_id", "checkpoint_id"), ("metadata_sha256", "metadata_sha256"),
                        ("official_launch_sha256", "launch_sha256"), ("official_rows_sha256", "rows_sha256"),
                        ("official_summary_sha256", "summary_sha256"))), "diagnosis does not match the archived launch and failed row")
        gen_parity, score_parity = trace["generation_parity"], trace["scorer_parity"]
        levels = {"exact", "not_observed", "drift"}
        observed = trace["observed_labels"]
        evidence = trace["evidence"]
        drift = "drift" in (gen_parity, score_parity)
        expected_parity = "drift" if drift else "exact" if score_parity == "exact" else "not_observed"
        generation_row = {k: row[k] for k in _GENERATION_ROW_FIELDS} if gen_parity == "exact" else None
        replayed_row = row if score_parity == "exact" else None
        require(gen_parity in levels and score_parity in levels and trace["parity"] == expected_parity
                and (score_parity != "exact" or gen_parity == "exact")
                and trace["replayed_generation_row"] == generation_row and trace["replayed_official_row"] == replayed_row,
                "diagnostic replay output, meter or score does not match the archived official row")
        require((checkpoint, key) not in seen and len(set(observed)) == len(observed)
                and (not observed or (gen_parity == "exact" and not drift))
                and (score_parity == "exact" or not _EXECUTION_LABELS.intersection(observed))
                and all(_observed_label(label, evidence, row["family"]) for label in observed),
                "duplicate or unsupported typed trace observation")
        seen.add((checkpoint, key))
        regressed = opponents.get(checkpoint, {}).get(key, {}).get("correct") is True
        labels.update(observed)
        if regressed and observed:
            regressions.setdefault(checkpoint, Counter()).update(observed)
        items.append({"checkpoint_id": checkpoint, "metadata_sha256": arm["metadata_sha256"],
                      "family": row["family"], "subset": row["subset"], "id": row["id"],
                      "parity": trace["parity"], "generation_parity": gen_parity, "scorer_parity": score_parity,
                      "parity_reason": trace.get("parity_reason"),
                      "observed_labels": observed, "paired_regression": regressed,
                      "archived_assembled_syntax_error": _observed_label("syntax_error", evidence, row["family"]),
                      "execution_failure_origin": ((evidence.get("execution") or {}).get("failure_origin")
                                                   if "execution_exception" in observed else None),
                      "drift": next((record for record in (evidence.get("batch"), evidence.get("score"))
                                     if record and record.get("kind") == "replay_drift"), None),
                      "trace_sha256": slot["trace_sha256"]})
    return {"scope": "verified_typed_development_replay", "label_counts": dict(labels),
            "regression_label_counts": {c: dict(labels) for c, labels in regressions.items()},
            "items": sorted(items, key=lambda item: (item["checkpoint_id"], item["family"], item["subset"], item["id"])),
            "diagnosis_sha256": index_sha256}


def _arena_pair_controls(reference, candidate, cache):
    from scripts.mini_arena_cost import arena_window_controls_match

    ref_stage = reference["checkpoint_id"].split(":", 1)[0]
    child_stage = candidate["checkpoint_id"].split(":", 1)[0]
    require((ref_stage, child_stage) in (("sft", "sft"), ("rl", "rl"), ("sft", "rl")),
            "arena scoring compares SFT, terminal RL, or a child against its own SFT parent")
    left, right = (cache["arena", arm["checkpoint_id"]] for arm in (reference, candidate))
    if ref_stage == "sft" and child_stage == "rl":
        parent = right[0][0]["parent"]
        require(all(parent[key] == reference[key] for key in (*_CHECKPOINT_PINS, "model_file_identity")),
                "arena RL gain must use the exact SFT parent")
        return

    by_candidate = {trace[0][0]["candidate"]: trace for trace in (left, right)}
    if len(by_candidate) == 1 or "C10" not in by_candidate:
        return
    require("C0" in by_candidate, "C10 architecture effects require an all-global C0 control")
    c10, c0 = by_candidate["C10"], by_candidate["C0"]

    def resource(result):
        return {"layout": result["runtime_layout"], "fa3_kernel_sha256": result.get("fa3_kernel_sha256")}

    def rl_resource(trace):
        plan, result = trace[0]
        launch = plan["rl_launch"]
        return resource(result) | {"source_fingerprints": launch["data_fingerprints"],
                                   "requested_tokens_by_domain": launch["budget"]}

    (train_c10, result_c10), (train_c0, result_c0) = c10[-1], c0[-1]
    require(arena_window_controls_match(
        train_c10, train_c0, c10_train=resource(result_c10), c0_train=resource(result_c0),
        c10_rl=rl_resource(c10) if child_stage == "rl" else None,
        c0_rl=rl_resource(c0) if child_stage == "rl" else None,
    ), "C10 comparison needs matched native FA3 C0 training and RL controls")


def _paired(args):
    from . import strata

    require(args.diagnosis is None or args.panel == "development", "trace diagnosis is development only")
    frozen, _ = build_partitions(args.released)
    require(read_object(args.manifest) == frozen, "partition manifest is not the plan's exact frozen partition")
    panel = frozen["panels"][args.panel]
    config = read_object(args.pairs)
    require(config.get("schema_version") == 1 and text(config.get("source_revision"))
            and config.get("panel_sha256") == panel["panel_sha256"], "invalid or mismatched paired-eval input")
    arena = config.get("arena", False)
    require(type(arena) is bool and (not arena or args.panel == "development"), "arena comparisons are development only")
    seeds = config["paired_seeds"]
    require(isinstance(seeds, list) and seeds and
            all(type(s) is int and (-(2**63) <= s < 2**64 if arena else s in (42, 137, 271)) for s in seeds)
            and len(set(seeds)) == len(seeds), "declare unique planned paired seeds")
    raw = config["pairs"]
    require([row["seed"] for row in raw] == seeds and all(type(row["seed"]) is int for row in raw),
            "official pairs must be in declared seed order, without omissions or repeats")
    stratified = config.get("strata_prerun")
    if stratified is not None:
        require(args.panel == "development", "item strata are development only")
        plan, strata_binding, stratum_members = strata.load(args.pairs.parent, stratified, panel, config["source_revision"])
        declared_pairs = [{"seed": pair["seed"], **{role: (pair.get(role) or {}).get("checkpoint_id")
                                                   for role in ("reference", "candidate")}} for pair in raw]
        require(plan["pairs"] == declared_pairs and plan["contrast_id"] == config.get("contrast_id"),
                "paired contrast or arm orientation differs from the strata prerun")
    unpaired = [pair for pair in raw if pair.get("reference") is None]
    require(not unpaired or (not arena and len(raw) == 1 and seeds == [42] and args.panel != "audit"),
            "unpaired result allowed only for a single seed-42 fallback or acceptance evaluation")
    require(args.panel != "audit" or seeds == [42], "audit is only for the frozen seed-42 pair")
    if args.panel == "audit":
        freeze = _artifact_object(args.pairs.parent, config["freeze"], "receipt")
        candidate, ref = raw[0]["candidate"], raw[0]["reference"]
        selected = [r for r in freeze["trials"] if r["checkpoint_id"] == freeze["selected_checkpoint"]]
        require(freeze.get("tool") == "after-round" and freeze.get("schema_version") == 1
                and freeze.get("source_revision") == config["source_revision"]
                and freeze.get("panel_sha256") == frozen["panels"]["development"]["panel_sha256"]
                and freeze.get("selected_checkpoint") == candidate["checkpoint_id"]
                and freeze.get("audit_reference") == ref["checkpoint_id"] and len(selected) == 1
                and selected[0]["checkpoint_metadata_sha256"] == candidate["metadata_sha256"]
                and selected[0]["reference_metadata_sha256"] == ref["metadata_sha256"]
                and selected[0]["checkpoint_layout"] == candidate["layout"],
                "audit comparison does not match the frozen development choice and reference")
    by_seed, scores, pairs = [], [], []
    stratum_seeds = []
    arms = {}
    opponents = {}
    initialization_seeds, origin_cache = {}, {}
    layout = source_and_tokenizer = None
    transitions = {s: Counter() for s in SUBSETS}
    for pair in raw:
        reference = pair.get("reference")
        if reference is None:
            candidate, b = _arm(args.pairs.parent, pair["candidate"], panel, config["source_revision"])
            require(text(candidate["run_id"]), "expected a recorded launch run ID")
            arms[candidate["checkpoint_id"]] = (candidate, b)
            by_seed.append({"seed": pair["seed"], "reference": None, "candidate": candidate, "macro_delta": None})
            continue
        seed = pair["seed"] if arena or len(seeds) > 1 else None
        ref, a = _arm(args.pairs.parent, reference, panel, config["source_revision"], seed=seed,
                      origin_cache=origin_cache, arena=arena)
        candidate, b = _arm(args.pairs.parent, pair["candidate"], panel, config["source_revision"],
                            seed=seed, origin_cache=origin_cache, arena=arena)
        if arena:
            _arena_pair_controls(ref, candidate, origin_cache)
        require(ref["checkpoint_id"] != candidate["checkpoint_id"], "a paired control must be distinct")
        for arm, rows in ((ref, a), (candidate, b)):
            if args.panel == "audit":
                require(arm["audit_freeze_sha256"] == config["freeze"]["receipt_sha256"],
                        "audit result was not launched under this frozen comparison")
            require(text(arm["run_id"]) and arm["checkpoint_id"] not in arms,
                    "checkpoint ID reused across arms or declared independent seeds")
            if seed is not None:
                initialization = arm["training_seed_binding"]["initialization_checkpoint"]
                root = tuple(initialization[pin] for pin in _CHECKPOINT_PINS)
                require(initialization_seeds.setdefault(root, seed) == seed,
                        "the same pinned PT checkpoint cannot support distinct initialization seeds")
            if layout is None:
                layout = arm["layout"]
                source_and_tokenizer = arm["source_and_tokenizer"]
            require(layout == arm["layout"], "evaluation layouts differ across arms or seeds")
            require(source_and_tokenizer == arm["source_and_tokenizer"], "evaluator source or tokenizer bytes differ across arms or seeds")
            arms[arm["checkpoint_id"]] = (arm, rows)
        opponents[ref["checkpoint_id"]], opponents[candidate["checkpoint_id"]] = b, a
        contrast = _contrast(a, b, panel["membership"])
        delta = float(macro(candidate["counts"]) - macro(ref["counts"]))
        by_seed.append({
            "seed": pair["seed"], "reference": ref, "candidate": candidate, "macro_delta": delta,
            "subsets": contrast, "families": {f: sum(v["delta"] for s, v in contrast.items() if s.startswith(f"{f}/")) / 2
                                            for f in ("math", "code")},
        })
        scores.append(delta)
        pairs.append((a, b))
        if args.panel == "development":
            by_seed[-1]["code_regressions"] = [
                {"family": new["family"], "subset": new["subset"], "id": new["id"],
                 "archived_output_state": _output_state(new), "official_over_allowance": new["over_allowance"]}
                for key, old in sorted(a.items()) if key[0].startswith("code/") and old["correct"]
                and not (new := b[key])["correct"]
            ]
            if stratified is not None:
                require(all(strata.matches_launch(arm, strata_binding) for arm in (ref, candidate)),
                        "official launch did not bind this strata prerun and tokenizer")
                report, seed_transitions = strata.compare_seed(
                    stratum_members, (ref, candidate), (a, b), pair["seed"], (reference, pair["candidate"]),
                    args.pairs.parent, include_items=plan["contrast"]["axis"] == "operation_count")
                stratum_seeds.append(report)
            else:
                seed_transitions = {s: Counter() for s in SUBSETS}
                for (subset, item_id), row in a.items():
                    seed_transitions[subset][f"{_failure(row)} -> {_failure(b[subset, item_id])}"] += 1
            for subset, counts in seed_transitions.items():
                transitions[subset].update(counts)
            by_seed[-1]["failure_transitions"] = {s: dict(v) for s, v in seed_transitions.items()}
    diagnosis = _diagnoses(args.diagnosis, panel["panel_sha256"], arms, config["source_revision"], opponents) if args.diagnosis else None
    diagnosis_status = "not_observed"
    if diagnosis and diagnosis["label_counts"]:
        diagnosis_status = "partial" if any(item["parity"] != "exact" for item in diagnosis["items"]) else "ok"
    if not pairs:
        return _receipt(args, "paired-eval", "derived", panel=args.panel, panel_sha256=panel["panel_sha256"],
                        source_revision=config["source_revision"], seeds=by_seed, comparison=None,
                        failure_transitions=None, diagnoses=diagnosis, diagnosis_status=diagnosis_status)
    # Use canonical subset order so receipt serialization or input order does not change the RNG stream.
    membership = {s: panel["membership"][s] for s in SUBSETS}
    intervals = _bootstrap(membership, pairs)
    subsets = {s: {"delta": sum(r["subsets"][s]["delta"] for r in by_seed) / len(seeds),
                   "item_interval_95": intervals["subsets"][s]} for s in SUBSETS}
    families = {f: {"delta": sum(r["families"][f] for r in by_seed) / len(seeds),
                    "item_interval_95": intervals["families"][f]} for f in ("math", "code")}
    seed_provenance = "single_pair"
    if arena or len(seeds) > 1:
        native = all(arm["training_seed_binding"]["basis"] == "completed_native_training_ancestry"
                     for arm, _ in arms.values())
        seed_provenance = "verified_native_ancestry" if native else "standalone_metadata_diagnostic"
    comparison = {
        "macro": {"delta": sum(scores) / len(scores), "item_interval_95": intervals["macro"]},
        "subsets": subsets, "families": families, "draws": DRAW_COUNT, "analysis_seed": BOOTSTRAP_SEED,
        "method": ("paired stratified percentile item bootstrap with IDs shared across seed-labeled pairs" if len(seeds) > 1
                   else "paired stratified percentile item bootstrap"),
        "training_seed_provenance": seed_provenance,
        "training_seed_delta_range": [min(scores), max(scores)] if len(seeds) > 1 else None,
        "limitations": "Conditional on scored checkpoints and panel; does not quantify training-seed uncertainty or correct for selection.",
    }
    strata_report = strata.report(plan, strata_binding, stratum_seeds) if stratified is not None else None
    return _receipt(args, "paired-eval", "derived", panel=args.panel, panel_sha256=panel["panel_sha256"],
                    source_revision=config["source_revision"], seeds=by_seed, comparison=comparison,
                    contrast_id=config.get("contrast_id"), rung_id=config.get("rung_id"),
                    failure_transitions={s: dict(v) for s, v in transitions.items()} if args.panel == "development" else None,
                    diagnoses=diagnosis, diagnosis_status=diagnosis_status, item_strata=strata_report)


def _pinned_bytes(path, pin, *, kind):
    payload = path.read_bytes()
    require(digest(pin) and hashlib.sha256(payload).hexdigest() == pin, f"{kind} digest mismatch: {path}")
    return payload


def _pinned_receipt(path, pin, *, kind="receipt"):
    return _decode_object(_pinned_bytes(path, pin, kind=kind), path)


def _cached_receipt(base, slot, cache):
    path = (base / slot["receipt"]).resolve()
    pin = slot["receipt_sha256"]
    key = path, pin
    if key not in cache:
        cache[key] = _pinned_receipt(path, pin)
    return cache[key]


def _bound_receipt(base, slot, tool, source_revision, run_id, cache):
    receipt = _cached_receipt(base, slot, cache)
    require(receipt.get("schema_version") == 1 and receipt.get("tool") == tool
            and receipt.get("status") in ("ok", "partial", "not_observed", "failed"),
            f"invalid {tool} receipt")
    require(receipt.get("run_id") == run_id, f"{tool} run mismatch")
    revision = receipt.get("source_revision")
    require(revision is None or revision == source_revision, f"{tool} source revision mismatch")
    return receipt


def _loop_activation_reference(base, slot, examples):
    """Validate presence of keyed forward measurements without copying the archived arrays."""
    paired_visits = cycle_deltas = complete = 0
    any_visit = False
    for row in examples:
        visits = row.get("logical_visits")
        cycle = row.get("second_pass_delta_rms")
        require(cycle is None or number(cycle), "invalid loop cycle residual-change RMS")
        owners = []
        if visits is not None:
            require(isinstance(visits, list) and len(visits) == 2, "expected one- and two-pass logical visit arrays")
            for arm in visits:
                by_slot = {}
                if arm is not None:
                    require(isinstance(arm, list) and arm, "invalid loop logical visit array")
                    for visit in arm:
                        require(isinstance(visit, dict), "invalid keyed loop visit observation")
                        key, owner = visit.get("slot"), visit.get("matrix_owner")
                        require(count(key) and key not in by_slot and count(owner)
                                and number(visit.get("output_rms")) and number(visit.get("residual_change_rms")),
                                "invalid keyed loop visit observation")
                        by_slot[key] = owner
                owners.append(by_slot)
            if all(owners):
                require(all(owners[1].get(key) == owner for key, owner in owners[0].items()),
                        "one- and two-pass matching loop visit owners differ")
        has_pair = bool(owners) and all(owners)
        has_cycle = cycle is not None
        paired_visits += has_pair
        cycle_deltas += has_cycle
        complete += has_pair and has_cycle
        any_visit |= any(owners)
    status = "observed" if complete == len(examples) else (
        "partial" if any_visit or cycle_deltas else "not_observed")
    return {"status": status, "examples": len(examples), "paired_visit_examples": paired_visits,
            "cycle_delta_examples": cycle_deltas, "complete_examples": complete,
            "receipt": str((base / slot["receipt"]).resolve()), "receipt_sha256": slot["receipt_sha256"],
            "scope": "forward_residual_rms_only_not_gradient_update_or_greedy_evidence"}


def _loop_evidence(base, slot, probe, checkpoint):
    if probe is None or probe["status"] != "ok" or probe.get("source_revision") is None:
        return None
    source = probe.get("example_source")
    pinned = probe.get("checkpoint") or {}
    if not source or not slot.get("examples") or not checkpoint.get("meta_sha256") or not pinned.get("meta_sha256"):
        return None
    require(all(pinned.get(field) == checkpoint.get(field) for field in ("stage", "tag", "step", "meta_sha256")),
            "one/two-pass evidence used a different checkpoint")
    examples_file = _artifact(base, slot, "examples")
    require(source.get("sha256") == slot["examples_sha256"], f"one/two-pass evidence used a different token roster: {examples_file}")
    examples, targets, upward, downward, nll, observed_effect = _validated_loop_probe(probe)
    return {"scope": "teacher_forced_shifted_targets_only", "example_sha256": slot["examples_sha256"], "valid_targets": targets,
            "effect": "mixed_target_flips" if upward and downward else observed_effect,
            "producer_effect": observed_effect, "delta_nll_per_target": nll,
            "activation": _loop_activation_reference(base, slot, examples),
            "examples": [{k: x[k] for k in ("id", "target_mask_sha256", "valid_targets",
                         "wrong_to_correct_targets", "correct_to_wrong_targets")} for x in examples]}


def _validated_loop_probe(probe):
    examples = probe["examples"]
    require(examples and len({x.get("id") for x in examples}) == len(examples)
            and all(digest(x.get("target_mask_sha256")) and count(x.get("valid_targets")) and x["valid_targets"] > 0
                    and count(x.get("wrong_to_correct_targets")) and count(x.get("correct_to_wrong_targets"))
                    and x["wrong_to_correct_targets"] + x["correct_to_wrong_targets"] <= x["valid_targets"]
                    and number(x.get("one_pass_nll_sum")) and number(x.get("two_pass_nll_sum"))
                    and number(x.get("two_pass_vs_stock_max_abs_logit_error"))
                    and number(x.get("max_abs_log_probability_change")) for x in examples), "invalid paired loop evidence")
    tolerance = probe["absolute_tolerance"]
    require(number(tolerance) and probe.get("two_pass_stock_parity") is True
            and all(x["two_pass_vs_stock_max_abs_logit_error"] <= tolerance for x in examples), "two-pass stock parity differs")
    targets = sum(x["valid_targets"] for x in examples)
    upward = sum(x["wrong_to_correct_targets"] for x in examples)
    downward = sum(x["correct_to_wrong_targets"] for x in examples)
    require(probe.get("valid_targets") == targets and probe.get("wrong_to_correct_targets") == upward
            and probe.get("correct_to_wrong_targets") == downward, "loop target totals differ")
    nll = sum(x["two_pass_nll_sum"] - x["one_pass_nll_sum"] for x in examples) / targets
    observed_effect = ("no_distribution_change_within_tolerance"
        if max(x["max_abs_log_probability_change"] for x in examples) <= tolerance
        else "improved_frozen_target_nll" if nll < -tolerance
        else "worsened_frozen_target_nll" if nll > tolerance
        else "changed_distribution_without_material_nll_change")
    require(probe["second_pass_effect"] == observed_effect and probe["delta_nll_per_target"] == nll,
            "loop conclusion differs from measured row pairs")
    return examples, targets, upward, downward, nll, observed_effect


def _trial_origin(base, trial, arm, stage, revision, cache):
    """Bind a selection-facing score to the completed runner's seed and reference."""
    from .release import _selection_tokenizer_pins, focused_lock_sha256

    slot = trial.get("origin")
    origin_pins = {"receipt", "receipt_sha256"}
    require(isinstance(slot, dict) and set(slot) in (origin_pins, origin_pins | {"attempt", "attempt_sha256", "stages"}),
            "scored trial requires a completed runner origin and, for paired audit, its attempt and stage archive pins")
    result = _cached_receipt(base, slot, cache)
    action = result.get("action")
    valid_stages = {"train": ("base", "sft"), "sft": ("sft",), "rl": ("rl",)}
    require(result.get("schema_version") == 1
            and result.get("scope") == "completed_explicit_experiment_launch"
            and stage in valid_stages.get(action, ())
            and result.get("run_id") == trial["run_id"] and result.get("source_revision") == revision
            and result.get("lock_sha256") == focused_lock_sha256()
            and all(digest(result.get(k)) for k in ("manifest_sha256", "approval_sha256")),
            "trial origin does not bind a completed runner launch in this run, revision and active lock")
    require(type(result.get("seed")) is int and result["seed"] == 42,
            "trial origin must have actual seed 42")
    require(sum(all(ck.get(k) == arm[k] for k in _CHECKPOINT_PINS) for ck in result["checkpoints"]) == 1,
            "trial origin lacks the scored checkpoint and metadata binding")
    model_context = arm.get("model_context_tokens")
    require(model_context is None or (result.get("model_config") or {}).get("sequence_len") == model_context,
            "trial origin model context differs from the scored metadata")
    protocol = arm.get("source_and_tokenizer") or {}
    require(all(protocol.get(key) == expected for key, expected in _selection_tokenizer_pins(cache).items()),
            "development score tokenizer or token-byte map differs from the focused lock")
    reference = result.get("reference_checkpoint_id")
    require((action == "train" and result.get("selection_bound") is True)
            or (action in ("sft", "rl") and checkpoint_id(reference)),
            "trial origin does not bind a preregistered reference decision")
    require(trial.get("reference_checkpoint_id") == reference,
            "trial reference differs from the completed runner's preregistered reference")
    return slot["receipt_sha256"]


def _rl_ledger_binding(rl, final, metadata_sha, ident):
    from .rl_accounting import CREDIT_SCOPE

    sources = rl.get("sources", {})
    source_metadata = sources.get("metadata", {}).get("sha256")
    native_metadata = rl.get("metadata_sha256")
    require(native_metadata is None or (digest(native_metadata) and source_metadata in (None, native_metadata)),
            "D06 metadata hash is invalid or inconsistent")
    d06_metadata = native_metadata if native_metadata is not None else source_metadata
    if d06_metadata is not None and metadata_sha is not None:
        require(d06_metadata == metadata_sha, "D06 metadata hash differs from D01")
    entry = rl.get("ledger")
    accounting = sources.get("accounting")
    if entry and final:
        fields = ("step", "flops", "rollout_flops", "math_tokens", "code_tokens", "model_tag", "parent")
        matches = entry == final if accounting else all(entry.get(k) == final.get(k) for k in fields)
        require(matches, "D06 fixed RL ledger differs from D01")
    if accounting or rl.get("scope") == CREDIT_SCOPE:
        selected = digest(metadata_sha) and digest(native_metadata) and rl.get("checkpoint_id") == ident
    else:
        selected = digest(metadata_sha) and digest(d06_metadata)
    return bool(entry and final and selected)


def _fresh_replay_comparison(replay, comparison, stage, run_id):
    consumed = replay.get("consumed_boundary") or {}
    horizon = (replay.get("checkpoint_layout") or {}).get("checkpoint_horizon") or {}
    through = comparison.get("checkpoint_bounded_through_batch")
    completed, ranks = consumed.get("completed_step"), consumed.get("ranks")
    return (replay.get("fresh_consumed_comparison") is True and replay.get("resume_contract") is None
            and comparison.get("inputs_identical") is True and consumed.get("basis") == "consumed"
            and consumed.get("start_step") == 0
            and count(completed) and completed > 0 and completed == (replay.get("checkpoint") or {}).get("step")
            and count(through) and through >= completed and through % completed == 0
            and horizon.get("matches") is True and through == horizon.get("required_batches_per_rank")
            and isinstance(ranks, list) and ranks and ranks == list(range(len(ranks)))
            and comparison.get("common_batches_per_rank") == {str(rank): through for rank in ranks}
            and (stage == "rl" or replay["run_id"] == run_id))


def _trial(base, trial, source_revision, panel, cache):
    from .strata import next_evidence as strata_evidence
    from .rl_accounting import CREDIT_SCOPE

    ident = trial.get("checkpoint_id")
    metadata_sha = trial.get("metadata_sha256")
    require(checkpoint_id(ident) and digest(metadata_sha) and text(trial.get("run_id")), "invalid preregistered checkpoint")
    stage = ident.split(":", 1)[0]
    reference_id = trial.get("reference_checkpoint_id")
    reference_sha = trial.get("reference_metadata_sha256")
    require((reference_id is None and reference_sha is None) or
            (checkpoint_id(reference_id) and reference_id != ident and digest(reference_sha)),
            "invalid preregistered reference")
    evidence = trial["evidence"]
    supported = {"runtime", "loop-probe", "exposure-pt", "exposure-sft", "telemetry", "replay", "paired-eval", "rl-probe"}
    require(evidence.keys() <= supported, "unknown diagnostic evidence slot")
    evidence_slots = sorted(evidence.items())
    receipts = {}
    exclusions, missing, findings = [], [], []
    for tool, slot in evidence_slots:
        # D05 is issued for a comparison rather than one training run.
        expected_run = trial["comparison_run_id"] if tool == "paired-eval" else slot.get("run_id", trial["run_id"])
        observed = _bound_receipt(base, slot, tool, source_revision, expected_run, cache)
        ck = observed.get("checkpoint") or {}
        bound_id, bound_meta = ident, metadata_sha
        if tool == "replay" and stage == "rl":
            bound_id, bound_meta = slot.get("checkpoint_id"), slot.get("metadata_sha256")
            require(checkpoint_id(bound_id) and digest(bound_meta), "RL requires a pinned PT/SFT checkpoint for D04")
        elif tool == "telemetry" and "checkpoint_id" in slot:
            bound_id, bound_meta = slot["checkpoint_id"], slot.get("metadata_sha256")
            require(checkpoint_id(bound_id) and digest(bound_meta) and
                    (bound_id != ident or bound_meta == metadata_sha), "invalid D03 stage checkpoint pin")
        bound_stage, bound_tag, bound_step = bound_id.split(":")
        ck_meta = observed.get("metadata_sha256", ck.get("meta_sha256"))
        require(ck_meta is None or ck_meta == bound_meta, f"{tool} checkpoint metadata mismatch")
        require(all(ck.get(k) is None or ck[k] == v
                    for k, v in (("stage", bound_stage), ("tag", bound_tag), ("step", int(bound_step)))),
                f"{tool} checkpoint identity mismatch")
        require(observed.get("checkpoint_id") in (None, bound_id), f"{tool} checkpoint ID mismatch")
        expected_stage = {"exposure-pt": "base", "exposure-sft": "sft", "replay": bound_stage,
                          "telemetry": bound_stage}.get(tool, stage)
        observed_stage = observed.get("stage")
        if tool == "telemetry" and observed_stage == "base_train":
            observed_stage = "base"
        require(observed_stage in (None, expected_stage), f"{tool} stage mismatch")
        if tool == "telemetry" and observed.get("scope") == "measured":
            require(observed_stage == bound_stage and text(observed.get("launch_id"))
                    and all(sample.get("checkpoint_tag") == bound_tag
                            and count(sample.get("loop_index")) and sample["loop_index"] < int(bound_step)
                            for sample in observed.get("steps", []))
                    and all(sample.get("checkpoint_tag") == bound_tag and sample.get("loop_index") == int(bound_step)
                            for sample in observed.get("terminal", [])),
                    "D03 telemetry checkpoint tag or boundary mismatch")
        if "completed_updates" in slot:
            actual = observed.get("completed_updates")
            if actual is None and observed.get("steps"):
                actual = observed["steps"][-1].get("completed_updates")
            require(actual == slot["completed_updates"], f"{tool} completed boundary mismatch")
        receipts[tool] = observed
        if observed["status"] == "failed":
            if tool in ("runtime", "exposure-pt", "exposure-sft", "replay"):
                exclusions.append(f"{tool}_failure")
            else:
                findings.append(f"{tool}_failure")
        elif observed["status"] != "ok" or observed.get("source_revision") is None:
            missing.append(tool)
    runtime_checkpoint = receipts.get("runtime", {}).get("checkpoint") or {}
    replay_ck = receipts.get("replay", {}).get("checkpoint") or {}
    ledger = runtime_checkpoint.get("compute_ledger") or {}
    ledger_stages = ledger.get("stages", [])
    if stage == "rl" and "replay" in receipts:
        parent_slot = evidence["replay"]
        if not ledger_stages or not all(parent_slot.get(k) is not None for k in ("checkpoint", "metadata", "metadata_sha256")):
            missing.append("replay_lineage_binding")
        else:
            parent_stage, parent_tag, parent_step = parent_slot["checkpoint_id"].split(":")
            matches = [i for i, row in enumerate(ledger_stages[:-1])
                       if {"base": "base_train", "sft": "sft"}.get(parent_stage) == row["stage"]
                       and parent_tag == row["model_tag"] and int(parent_step) == row["step"]]
            require(len(matches) == 1, "D04 checkpoint is not in the RL lineage")
            parent_meta = base / parent_slot["metadata"]
            parent_weights = base / parent_slot["checkpoint"]
            step = int(parent_step)
            require(_checkpoint_pair(parent_weights, parent_meta, step)
                    and replay_ck.get("meta_sha256") == parent_slot["metadata_sha256"],
                    "D04 replay does not match the pinned ancestor checkpoint and metadata")
            saved = _artifact_object(base, parent_slot, "metadata")
            prefix = ledger_stages[:matches[0] + 1]
            require(saved.get("step") == step and saved["compute_ledger"]["stages"] == prefix
                    and saved["compute_ledger"]["train_flops"] == sum(stage["flops"] for stage in prefix),
                    "D04 ancestor metadata differs from the child ledger prefix")
    for tool, kind in (("exposure-pt", "pretrain"), ("exposure-sft", "sft")):
        if tool not in receipts:
            continue
        sources = {name: data["fingerprint"] for name, data in receipts[tool].get("inputs", {}).get("sources", {}).items()}
        relevant = [row["data"][kind] for row in ledger_stages if kind in row.get("data", {})]
        if relevant and sources:
            require(sources in relevant, f"{tool} source fingerprints differ from D01 lineage")
        else:
            missing.append(f"{tool}_source_binding")
    required = {"runtime", "exposure-pt", "telemetry", "replay", "paired-eval"}
    if stage == "sft" or any(row["stage"] == "sft" for row in ledger_stages):
        required.add("exposure-sft")
    rl = receipts.get("rl-probe") or {}
    rl_bound = False
    if stage == "rl":
        required.add("rl-probe")
        rl_bound = _rl_ledger_binding(rl, ledger_stages[-1] if ledger_stages else None,
                                      runtime_checkpoint.get("meta_sha256"), ident)
        if not rl_bound:
            missing.append("rl_ledger_binding")
    missing.extend(sorted(required - receipts.keys()))
    feasibility = trial["feasibility"]
    for name in ("legal", "reproducible", "selected_path_admitted"):
        value = feasibility.get(name)
        require(value is None or type(value) is bool, f"invalid feasibility assertion: {name}")
        if value is False:
            exclusions.append(name)
        elif value is None:
            missing.append(name)
    if runtime_checkpoint.get("meta_sha256") is None:
        missing.append("runtime_metadata_binding")
    if replay_ck.get("meta_sha256") is None:
        missing.append("replay_checkpoint_binding")
    paired = receipts.get("paired-eval")
    score = flops = origin_sha = candidate_recipe = None
    if paired:
        require(paired.get("panel") == "development" and paired.get("panel_sha256") == panel["panel_sha256"],
                "after-round accepts only the frozen development scores")
        seed_rows = [row for row in paired["seeds"] if row["seed"] == 42]
        require(len(seed_rows) == 1, "expected exactly one seed-42 comparison")
        row = seed_rows[0]
        arm, ref = row["candidate"], row["reference"]
        # A preregistered pair can be used for either arm, with direction reversed.
        if arm["checkpoint_id"] != ident and ref is not None:
            arm, ref = ref, arm
        require(arm["checkpoint_id"] == ident and arm.get("metadata_sha256") == metadata_sha
                and arm["run_id"] == trial["run_id"] and (ref["checkpoint_id"] if ref else None) == reference_id
                and (ref["metadata_sha256"] if ref else None) == reference_sha, "D05 paired checkpoint mismatch")
        origin_sha = _trial_origin(base, trial, arm, stage, source_revision, cache)
        candidate_recipe = _cached_receipt(base, trial["origin"], cache).get("candidate")
        if stage == "rl" and "replay" in receipts and ref and evidence["replay"]["checkpoint_id"] == ref["checkpoint_id"]:
            require(replay_ck.get("meta_sha256") == ref["metadata_sha256"],
                    "D04 ancestor differs from the scored parent control")
        counts = arm["counts"]
        require(set(counts) == set(SUBSETS)
                and all(type(value.get("n")) is int and value["n"] == panel["counts"][s]
                        and count(value.get("correct")) and value["correct"] <= value["n"] for s, value in counts.items()),
                "invalid or inconsistent frozen development counts")
        score = macro(counts)
        require(_equal_number(arm.get("macro"), float(score)), "D05 receipt macro mismatch")
        flops = arm["lineage_flops"]
        require(number(flops), "invalid lineage total")
        if ledger.get("train_flops") is not None:
            require(_equal_number(ledger["train_flops"], flops), "D01 ledger FLOPs differ from D05")
        if flops > CAP:
            exclusions.append("strict_lineage_flop_cap")
        if paired.get("status") != "ok":
            score = None
    scored_evidence = paired if paired and paired["status"] == "ok" and paired.get("source_revision") == source_revision else None
    item_strata = strata_evidence(trial, scored_evidence, row if scored_evidence else None)
    diagnoses = (scored_evidence or {}).get("diagnoses") or {}
    diagnosed_regressions = diagnoses.get("regression_label_counts", {}).get(ident, {})
    code_regression_traces = [item for item in diagnoses.get("items", []) if item["checkpoint_id"] == ident
                              and item["metadata_sha256"] == metadata_sha and item["family"] == "code"
                              and item["paired_regression"]]
    paired_macro_change = None
    if scored_evidence and ref:
        difference = score - macro(ref["counts"])
        paired_macro_change = {"delta": float(difference), "material": abs(difference) * 100 >= 1,
                               "receipt_sha256": evidence["paired-eval"]["receipt_sha256"]}
    findings.extend(f"trace_{label}" for label in diagnosed_regressions)
    loop = _loop_evidence(base, evidence.get("loop-probe"), receipts.get("loop-probe"), runtime_checkpoint)
    if loop is not None:
        findings.append(f"loop_{loop['effect']}")
    elif "loop-probe" in receipts:
        missing.append("authenticated_loop_effect")
    verified_credit = (rl_bound and rl.get("scope") == CREDIT_SCOPE and rl.get("trajectory_credit") == "observed"
                       and digest((rl.get("sources", {}).get("accounting") or {}).get("sha256"))
                       and rl.get("source_revision") == source_revision
                       and rl.get("status") == "ok")
    if verified_credit:
        for domain, obs in rl.get("domains", {}).items():
            updates, intersection = obs.get("updates"), obs.get("positive_lr_nonzero_credit_updates")
            if type(updates) is int and updates > 0 and type(intersection) is int and intersection == 0:
                findings.append(f"{domain}_no_positive_lr_credit_intersection")
    seed_transitions = row.get("failure_transitions") if scored_evidence else None
    if seed_transitions:
        reverse = row["candidate"]["checkpoint_id"] != ident
        delta = Counter()
        direction = -1 if reverse else 1
        parseable_regressions = 0
        for subset, transitions in seed_transitions.items():
            if subset.startswith("code/"):
                for key, n in transitions.items():
                    before, after = key.split(" -> ")
                    delta[before] -= direction * n
                    delta[after] += direction * n
                    parseable_regressions += direction * n * (
                        (before == "correct" and after == "other_boolean_failure")
                        - (before == "other_boolean_failure" and after == "correct"))
        if sum(delta[label] for label in ("empty_extracted_program", "syntactically_invalid_extracted_program")) > 0:
            findings.append("more_malformed_extracted_code")
        if parseable_regressions > 0:
            findings.append("more_parseable_code_boolean_failures")
    replay = receipts.get("replay") or {}
    replay_comparison = replay.get("comparison") or {}
    fresh_comparison = _fresh_replay_comparison(replay, replay_comparison, stage, trial["run_id"])
    replay_result = replay_comparison.get("result")
    if replay_result == "mismatch":
        findings.append("observed_emitted_tensor_divergence")
    if fresh_comparison and replay_result == "mismatch":
        exclusions.append("fresh_consumed_replay_mismatch")
    elif replay and not (fresh_comparison and replay_result == "match"):
        missing.append("fresh_consumed_replay_match")
    if stage == "rl" and rl.get("status") == "failed":
        exclusions.append("rl_accounting_mismatch")
    lineage_pins = {}
    telemetry_slot = evidence.get("telemetry") or {}
    telemetry_id = telemetry_slot.get("checkpoint_id", ident)
    telemetry_origin_run = trial["run_id"] if telemetry_id == ident else None
    prefix_indices = None
    for pin in trial.get("stage_pins", []):
        stage_id = pin["checkpoint_id"]
        require(checkpoint_id(stage_id) and stage_id != ident and stage_id not in lineage_pins, "invalid duplicate ancestor stage pin")
        if prefix_indices is None:
            prefix_indices = {}
            for i, s in enumerate(ledger_stages[:-1], 1):
                kind = "base" if s["stage"] == "base_train" else s["stage"]
                prefix_indices.setdefault(f"{kind}:{s['model_tag']}:{s['step']}", i)
        require(stage_id in prefix_indices, "pinned stage endpoint is not in the trial lineage")
        prefix = ledger_stages[:prefix_indices[stage_id]]
        model_file = base / pin["checkpoint"]
        meta_file = base / pin["metadata"]
        step = prefix[-1]["step"]
        require(_checkpoint_pair(model_file, meta_file, step), "stage evidence does not name a paired checkpoint")
        stage_meta = _artifact_object(base, pin, "metadata")
        require(stage_meta["compute_ledger"]["stages"] == prefix, "pinned stage endpoint metadata differs from the child ledger prefix")
        lineage_pins[stage_id] = {"meta_sha256": pin["metadata_sha256"]}
        if stage_id == telemetry_id:
            saved_config = stage_meta.get("user_config") or {}
            telemetry_origin_run = saved_config.get("diagnostics_run_id") or saved_config.get("run")
    if paired:
        lineage_pins[ident] = {"meta_sha256": metadata_sha}
    telemetry = receipts.get("telemetry") or {}
    if telemetry_id != ident:
        require(telemetry_id in lineage_pins and digest(telemetry_slot.get("metadata_sha256"))
                and telemetry_slot["metadata_sha256"] == lineage_pins[telemetry_id]["meta_sha256"],
                "D03 telemetry requires the exact pinned ancestor checkpoint and metadata")
        require(text(telemetry_origin_run) and telemetry_origin_run == telemetry.get("source_run_id")
                and telemetry_origin_run == telemetry["run_id"], "D03 telemetry run differs from the pinned ancestor")
    update_observations = []
    if telemetry.get("scope") == "measured" and telemetry.get("source_revision") == source_revision:
        for point in telemetry.get("steps", []):
            observed = [("observed_update_overflow", {"group": None})] if point.get("overflow") is True else []
            for sample in point.get("rank_zero_tensor_samples", []):
                nonfinite = sample.get("grad_nonfinite_elements")
                if count(nonfinite) and nonfinite > 0:
                    observed.append(("observed_sampled_nonfinite_gradient", {"group": sample["group"]}))
                # D03 reports a null norm when a sampled delta's L2 reduction
                # is nonfinite. That alone doesn't identify nonfinite parameters.
                if count(sample.get("elements")) and sample["elements"] > 0 and "delta_l2" in sample and sample["delta_l2"] is None:
                    observed.append(("observed_sampled_nonfinite_update_norm", {"group": sample["group"]}))
            named_gradients = point.get("rank_zero_named_gradients", [])
            if named_gradients and telemetry_id == ident:
                require(telemetry.get("source_run_id") == telemetry_origin_run
                        and telemetry["run_id"] == telemetry_origin_run and point.get("run_id") == telemetry_origin_run,
                        "D03 named terminal telemetry run differs from the bound training run")
            for sample in named_gradients:
                nonfinite = sample.get("grad_nonfinite_elements")
                if count(nonfinite) and nonfinite > 0:
                    require(text(sample.get("name")), "D03 named nonfinite gradient lacks a physical parameter name")
                    observed.append(("observed_sampled_nonfinite_gradient", {"name": sample["name"]}))
            for finding, parameter in observed:
                findings.append(finding)
                update_observations.append({"finding": finding, "checkpoint_id": telemetry_id,
                                            "loop_index": point["loop_index"], **parameter})
    # Missing telemetry or credit limits claims and spending without automatically vetoing the score.
    selection_needs = {"legal", "reproducible", "selected_path_admitted", "runtime", "replay",
                       "runtime_metadata_binding", "replay_checkpoint_binding", "replay_lineage_binding",
                       "fresh_consumed_replay_match", "rl_ledger_binding", "paired-eval"}
    return {
        "checkpoint_id": ident, "macro": float(score) if score is not None else None,
        "lineage_flops": flops, "missing_evidence": sorted(set(missing)), "exclusions": sorted(set(exclusions)),
        "findings": sorted(set(findings)), "eligible": None if exclusions else score is not None and not selection_needs.intersection(missing),
        "replay_first_mismatch": replay_comparison.get("first_mismatch"),
        "loop_evidence": loop,
        "item_strata": item_strata,
        "typed_regression_counts": diagnosed_regressions,
        "code_regression_traces": code_regression_traces,
        "paired_macro_change": paired_macro_change,
        "candidate_recipe": candidate_recipe,
        "update_observations": update_observations,
        "receipt_sha256": {tool: slot["receipt_sha256"] for tool, slot in evidence_slots},
        "origin_receipt_sha256": origin_sha,
        "checkpoint_layout": arm["layout"] if paired else None,
        "model_context_tokens": arm.get("model_context_tokens") if paired else None,
        "training_sequence_tokens": arm.get("training_sequence_tokens") if paired else None,
        "checkpoint_metadata_sha256": metadata_sha if paired else None,
        "source_and_tokenizer": arm["source_and_tokenizer"] if paired else None,
        "lineage_checkpoint_pins": lineage_pins,
        "reference_checkpoint_id": reference_id, "reference_metadata_sha256": reference_sha,
    }, score


_RECORDER_FLAGS = {"diagnostics_run_id", "telemetry", "telemetry_start", "telemetry_steps", "telemetry_update_elements",
                   "telemetry_gradient_names", "consumed_receipts", "consumed_max_steps", "consumed_terminal_only", "save_every"}
def _matched_exposures(base, slots, records, revision, cache):
    trials = {r["checkpoint_id"]: r for r in records}
    reports = []
    for slot in slots:
        receipt = _bound_receipt(base, slot, "exposure-match", revision, slot["run_id"], cache)
        require(receipt.get("stage") in {"base", "sft"} and receipt.get("source_revision") == revision,
                "unbound matched exposure stage or revision")
        endpoints = {}
        for side in ("left", "right"):
            endpoint = receipt["arms"][side]
            ck = endpoint["checkpoint"]
            ident = endpoint["checkpoint_id"]
            trail = trials.get(slot.get(f"{side}_trial", ident))
            require(trail is not None and checkpoint_id(ident) and ident.startswith(receipt["stage"] + ":")
                    and endpoint.get("source_revision") == revision, "matched exposure is not for a registered trial stage")
            pin = trail["lineage_checkpoint_pins"].get(ident)
            require(pin is not None and all(ck.get(k) == v for k, v in pin.items()),
                    "matched exposure endpoint differs from the pinned trial checkpoint")
            endpoints[side] = {"trial": trail["checkpoint_id"], "checkpoint_id": ident,
                               "padded_positions": endpoint["charged_positions"], "endpoint": endpoint["endpoint"]}
        left, right = endpoints["left"]["trial"], endpoints["right"]["trial"]
        require(left != right and (trials[left]["reference_checkpoint_id"] == right or trials[right]["reference_checkpoint_id"] == left),
                "matched exposure arms are not a preregistered pair")
        direct = receipt["endpoint_evidence_scope"] == "matched_to_consumed_receipts"
        common = receipt["shared_prefix"]
        follow_up = receipt["follow_up"]
        exact = direct and common["scope"] == "matched_to_consumed_receipts" and common["complete"] and receipt["status"] == "ok"
        if exact:
            require(all(a["endpoint"]["totals"]["padded_positions"] == a["padded_positions"] for a in endpoints.values())
                    and receipt["endpoint_delta"]["padded_positions_delta"]
                    == endpoints["right"]["padded_positions"] - endpoints["left"]["padded_positions"],
                    "matched exposure endpoint positions do not reconcile")
        result = common["comparison"].get("result")
        recommended = None
        if exact and result == "mismatch":
            recommended = "localize_consumed_prefix_divergence"
        elif (exact and result == "match" and common["comparison"].get("inputs_identical") is True
              and receipt["matched_flops"].get("within_tolerance") is True
              and endpoints["left"]["padded_positions"] != endpoints["right"]["padded_positions"]
              and follow_up["recommendation"] == "matched_position_contrast"):
            recommended = "matched_position_contrast"
        elif not exact:
            recommended = "verify_consumed_before_follow_up"
        reports.append({"receipt_sha256": slot["receipt_sha256"], "stage": receipt["stage"], "endpoints": endpoints,
                        "status": "ok" if exact else "not_observed", "shared_prefix": common,
                        "endpoint_delta": receipt["endpoint_delta"], "extensions_from_shared_prefix": receipt["extensions_from_shared_prefix"],
                        "matched_flops": receipt["matched_flops"],
                        "follow_up": recommended, "evidence_scope": receipt["endpoint_evidence_scope"]})
    return reports


def _next_experiment(records, focus, exposures=()):
    subjects = [focus] if focus else records
    missing = {flag for trial in subjects for flag in trial.get("missing_evidence", [])}
    findings = set(focus["findings"]) if focus else set()
    exclusions = {flag for trial in subjects for flag in trial.get("exclusions", [])}
    if exclusions.intersection({"runtime_failure", "exposure-pt_failure", "exposure-sft_failure", "replay_failure", "rl_accounting_mismatch"}):
        return {"branch": "parity_failure", "action": "Reproduce the mismatching graph, pinned inputs or completed boundary on a bounded matched run before changing a recipe."}
    if ("fresh_consumed_replay_mismatch" in exclusions or "observed_emitted_tensor_divergence" in findings
            or (focus is None and any("observed_emitted_tensor_divergence" in trial["findings"] for trial in records))):
        return {"branch": "exposure_divergence", "action": "Locate the first changed emitted input/target digest at the shared horizon; compare source ordering, packing and masks on the matched layouts before attributing a score change to the graph."}
    if missing.intersection({"runtime", "replay", "exposure-pt", "exposure-sft",
                             "runtime_metadata_binding", "replay_checkpoint_binding", "replay_lineage_binding",
                             "fresh_consumed_replay_match", "exposure-pt_source_binding", "exposure-sft_source_binding"}):
        return {"branch": "parity_unresolved", "action": "Collect the missing strict reload, frozen stream and actual-layout exposure receipts before attributing a difference to the recipe."}
    relevant = [report for report in exposures if focus
                and any(arm["trial"] == focus["checkpoint_id"] for arm in report["endpoints"].values())]
    for follow_up, branch, action in (
        ("localize_consumed_prefix_divergence", "matched_exposure_divergence",
         "Resolve the first exact consumed difference at the common boundary before attributing the result to extra positions."),
        # A position follow-up is considered after investigating response fit and coverage.
        ("verify_consumed_before_follow_up", "matched_exposure_unresolved",
         "Collect exact consumed receipts and the common-prefix checkpoint boundary for both arms; "
         "emitted rows alone do not justify a position-matched follow-up."),
    ):
        match = next((report for report in relevant if report["follow_up"] == follow_up), None)
        if match is not None:
            return {"branch": branch, "exposure_receipt_sha256": match["receipt_sha256"], "action": action}
    if findings & {"observed_update_overflow", "observed_sampled_nonfinite_gradient", "observed_sampled_nonfinite_update_norm"}:
        observations = focus.get("update_observations", [])
        stages = {row["checkpoint_id"].split(":")[0] for row in observations}
        contrast = ("For persistent PT evidence, price the same-rung matrix LR 0.01 versus 0.02 contrast."
                    if stages == {"base"} else
                    "For persistent SFT evidence, price a same-parent initial-LR contrast with the optimizer-state rule fixed."
                    if stages == {"sft"} else
                    "Choose any follow-up for the stage that actually shows the symptom.")
        return {"branch": "update_instability", "observations": observations,
                "action": "Check sampled parameters or groups, target loss and scaler calls at the affected stage boundary; "
                          "the observation is not proof of a score cause. " + contrast}
    if "trace_test_assertion_failure" in findings:
        return {"branch": "code_test_contract_regression", "action": "Inspect matched failed assertions by requested API and edge-case stratum; hold framing and extraction fixed while testing targeted correctness coverage."}
    if findings & {"trace_execution_timeout", "trace_execution_exception", "trace_memory_limit_reported"}:
        return {"branch": "code_execution_regression", "action": "Compare the same frozen development items for exception type or resource-limit evidence under the unchanged isolated scorer before choosing a coverage intervention."}
    if "trace_observed_generation_cap" in findings:
        return {"branch": "response_fit_regression", "action": "Compare exact decode caps and D02 supervised answer-ending and crop counts on the traced regressions. If the rosters separate the measured supervision problem, price same-parent V9 versus coverage at 127 updates before graph work; a cap alone does not identify the cause."}
    if "trace_syntax_error" in findings:
        return {"branch": "code_syntax_regression", "action": "Separate invalid generated syntax from extracted fences and fixed test assembly; use the recorded syntax locations to select a targeted structured-output comparison."}
    if findings & {"trace_parser_precedence", "trace_missing_extractable_answer", "trace_unterminated_code_fence", "trace_empty_extracted_program"}:
        return {"branch": "observed_extraction_regression", "action": "Compare target answer/fence markers and archived traces on the same development prompts, without changing the extractor. If D02 confirms a supervised coverage or response-fit deficit that the roster addresses, price the same-parent masked V9 versus coverage pair before graph work."}
    strata = focus.get("item_strata") if focus else None
    traces = (focus or {}).get("code_regression_traces", [])
    replay_limited = (focus or {}).get("checkpoint_layout") or {}
    blocked = replay_limited.get("world_size", 1) != 1 or any(
        item["parity"] == "drift" or (item.get("parity_reason") or "").endswith("_not_supported") for item in traces)
    if strata and strata["status"] == "opposite_directions":
        single_rank = not blocked and strata["target_replay_scope"] == "single_rank_launch_replay_subject_to_diagnose_checks"
        action = ("Inspect the predeclared loss tier's keyed failed rows with bounded diagnose"
                  + (" and matched native replay when eligible" if single_rank else " in archive-only mode")
                  + "; separate extraction/syntax from other failures before choosing a matched mechanism follow-up.")
        return {"branch": "localize_predeclared_stratum_regression", "action": action, "evidence": strata}
    if "more_malformed_extracted_code" in findings:
        return {"branch": "code_output_regression", "code_regression_traces": traces,
                "action": "Inspect archived output with fixed rendering and D02 loss-mask and crop evidence. "
                          "Test a supervised response-fit or coverage deficit before changing architecture."}
    if "more_parseable_code_boolean_failures" in findings:
        action = ("Inspect the archived extraction/assembly and retain the per-item parity reasons; distributed or drifted "
                  "replay cannot establish the underlying failure." if blocked else
                  "Inspect archived extraction/assembly and any exact whole-batch/scorer evidence already recorded; "
                  "leave cases without exact evidence unresolved.")
        return {"branch": "code_scorer_failure_unresolved", "code_regression_traces": traces,
                "action": action + " Parseable output alone cannot diagnose semantic failure."}
    if any(f.endswith("_no_positive_lr_credit_intersection") for f in findings):
        return {"branch": "rl_credit_unobserved_in_updates", "action": "Compare the frozen same-parent no-RL control and inspect the post-debit LR boundary before committing more RL budget."}
    def clean_match(report):
        comparison = report["shared_prefix"]["comparison"]
        return (report["status"] == "ok" and comparison["result"] == "match"
                and comparison["inputs_identical"] is True)

    by_id = {record["checkpoint_id"]: record for record in records} if relevant else {}
    for report in relevant:
        arms = {by_id[endpoint["trial"]].get("candidate_recipe"): endpoint
                for endpoint in report["endpoints"].values()}
        action = ("Price the independently scheduled shorter consumed-position contrast; hold source order, "
                  "packing and V9 masks fixed to separate the graph package from the longer exposure and cooling schedule.")
        pin = {"exposure_receipt_sha256": report["receipt_sha256"]}
        if arms.keys() in ({"C0", "C8"}, {"C0", "C3"}):
            if report["stage"] != "base" or not clean_match(report) or not report["matched_flops"]["within_tolerance"]:
                continue
            if "C8" in arms:
                if arms["C8"]["padded_positions"] > arms["C0"]["padded_positions"]:
                    return {"branch": "intentional_allocation_tail", **pin,
                            "action": "Report the intentional C8 tail by source, crops and repeats beside the paired "
                                      "development outcomes; a share shift does not warrant a new C8 schedule."}
                continue
            if arms["C3"]["padded_positions"] <= arms["C0"]["padded_positions"]:
                continue
            edge = {endpoint["trial"] for endpoint in arms.values()}
            sft_match = next((other for other in relevant if other["stage"] == "sft" and clean_match(other)
                              and {endpoint["trial"] for endpoint in other["endpoints"].values()} == edge
                              and len({endpoint["padded_positions"] for endpoint in other["endpoints"].values()}) == 1), None)
            if not sft_match:
                return {"branch": "matched_exposure_unresolved", **pin,
                        "action": "Verify the matching consumed V9 masks for these exact C0/C3 endpoints before a graph follow-up."}
            c0, c3 = (by_id[arms[recipe]["trial"]] for recipe in ("C0", "C3"))
            if not (c0["eligible"] is True and c3["eligible"] is True):
                continue
            pin["sft_exposure_receipt_sha256"] = sft_match["receipt_sha256"]
            for left, right in ((c3, c0), (c0, c3)):
                change = left["paired_macro_change"]
                if left["reference_checkpoint_id"] == right["checkpoint_id"] and change and change["material"]:
                    return {"branch": "matched_position_contrast", **pin, "score_trigger": change, "action": action}
            return {"branch": "c3_position_trigger_unresolved", **pin,
                    "action": "No material paired macro move is bound here. Apply the experiment plan's preregistered "
                              "subset or measured native KV bottleneck trigger before pricing a C3 position contrast."}
        if report["follow_up"] == "matched_position_contrast":
            return {"branch": "matched_position_contrast", **pin,
                    "action": "Independently schedule both graphs to the shorter consumed endpoint, holding source order, packing and masks fixed."}
    if "loop_mixed_target_flips" in findings:
        return {"branch": "loop_mixed_target_flips", "action": "Separate wrong-to-correct and correct-to-wrong targets by frozen composition stratum on the same checkpoint before another recurrent rung; this is not greedy evidence."}
    if "loop_no_distribution_change_within_tolerance" in findings:
        activation = (focus.get("loop_evidence") or {}).get("activation")
        if activation and activation["status"] == "observed":
            return {"branch": "loop_second_pass_noop", "activation_evidence": activation,
                    "action": "Use the pinned per-visit and cycle residual RMS to inspect where movement occurs despite "
                              "unchanged frozen target distributions. C5 cycle omission also changes the backout boundary. "
                              "If continuing, compare a same-cost non-recurrent control before buying another recurrent rung; "
                              "forward RMS does not establish gradients, optimizer updates, or greedy benefit."}
        return {"branch": "loop_second_pass_noop", "activation_evidence": activation,
                "action": "Collect the missing keyed visit or cycle residual RMS on the same frozen examples and checkpoint "
                          "before deciding on another recurrent rung; a logit no-op alone does not show a residual no-op."}
    if "loop_worsened_frozen_target_nll" in findings:
        return {"branch": "loop_second_pass_degradation", "action": "Localize the teacher-forced mismatch by stratum and compare against a same-cost non-recurrent control; do not infer a greedy score decline."}
    if "loop_improved_frozen_target_nll" in findings:
        if focus.get("paired_macro_change") is not None:
            return {"branch": "loop_second_pass_signal",
                    "action": "Use the experiment plan's exact same-item hypotheses receipt to compare archived greedy "
                              "flips against both controls with the keyed second-pass NLL. Localize disagreement rather "
                              "than ordering a generic greedy contrast again."}
        return {"branch": "loop_second_pass_signal", "action": "Use the preregistered matched-FLOP development controls if available; lower frozen-target NLL does not prove a greedy score gain."}
    if missing:
        return {"branch": "missing_evidence", "action": "Collect the named missing receipts under the same layout and pinned inputs before claiming a mechanism or buying another rung."}
    return {"branch": "no_diagnostic_follow_up", "action": "No additional diagnostic is indicated by the bound evidence."}


def _after_round(args):
    from .release import _audit_reference

    config = read_object(args.round)
    require(config.get("schema_version") == 1 and text(config.get("source_revision")), "invalid round schema or revision")
    frozen, _ = build_partitions(args.released)
    panel = frozen["panels"]["development"]
    require(config.get("panel_sha256") == panel["panel_sha256"], "round development panel mismatch")
    require(isinstance(config.get("trials"), list) and config["trials"], "preregister at least one trial")
    require(not {"runner_smoke", "packaged_checkpoints", "compliance_failure", "a100_failure"} & config.keys(),
            "post-freeze release evidence is not a development ranking input")
    result = []
    ids = set()
    origins = {}
    cache = {}
    for trial in config["trials"]:
        record, score = _trial(args.round.parent, trial, config["source_revision"], panel, cache)
        require(record["checkpoint_id"] not in ids, "duplicate preregistered checkpoint")
        ids.add(record["checkpoint_id"])
        origins[record["checkpoint_id"]] = trial.get("origin") or {}
        result.append((record, score))
    protocols = [(r["checkpoint_layout"], r["source_and_tokenizer"]) for r, _ in result if r["checkpoint_layout"] is not None]
    require(not protocols or all(protocol == protocols[0] for protocol in protocols),
            "trial evaluation layout, scorer bytes or tokenizer bytes differ")

    def rank_key(pair):
        record, score = pair
        return -score, record["lineage_flops"], record["checkpoint_id"]

    eligible = sorted((pair for pair in result if pair[0]["eligible"]), key=rank_key)
    records = [r for r, _ in result]
    exposures = _matched_exposures(args.round.parent, config.get("exposure_matches", []), records, config["source_revision"], cache)
    provisional = eligible[0][0] if eligible else None
    unresolved = any(r["eligible"] is False and (s is None or not eligible or rank_key((r, s)) < rank_key(eligible[0]))
                     for r, s in result)
    eligible_ids = [r["checkpoint_id"] for r, _ in eligible]
    selected = provisional["checkpoint_id"] if provisional and not unresolved else None
    ref = provisional["reference_checkpoint_id"] if selected else None
    reference = next((r for r in records if r["checkpoint_id"] == ref), None)
    audit_edge = _audit_reference(args.round.parent, provisional if selected else None, reference, origins,
                                  config["source_revision"], cache) or {}
    audit_reference = audit_edge.get("checkpoint_id")
    invalid_reason = audit_edge.get("invalid_reason")
    audit_status = ("authenticated_pair" if audit_reference else "invalid" if invalid_reason else
                    "no_frozen_winner" if not selected else "no_reference_registered" if ref is None else
                    "reference_unavailable_or_ineligible" if reference is None or reference["eligible"] is not True
                    else "reference_archives_unavailable")
    fallback = config.get("compliance_fallback_checkpoint")
    if fallback is not None:
        require(fallback in ids, "unregistered compliance fallback")
    next_eligible = eligible_ids[1] if selected and len(eligible_ids) > 1 else None
    frozen_fallback = fallback if fallback == next_eligible else None
    focus_id = config.get("diagnose_checkpoint", selected)
    focus = next((row for row in records if row["checkpoint_id"] == focus_id), None)
    require(focus_id is None or focus is not None, "unregistered diagnosis checkpoint")
    experiment = _next_experiment(records, focus, exposures)
    experiment["focus_checkpoint"] = focus_id
    experiment["evidence_receipts"] = {row["checkpoint_id"]: row["receipt_sha256"] for row in records}
    status = "failed" if all(r["exclusions"] for r in records) else (
        "partial" if not eligible or unresolved or any(r["missing_evidence"] for r in records)
        or any(r["status"] != "ok" for r in exposures) else "ok")
    return _receipt(
        args, "after-round", "derived", status=status, panel_sha256=panel["panel_sha256"],
        source_revision=config["source_revision"], trials=records,
        eligible_order=eligible_ids,
        best_verified_checkpoint=provisional["checkpoint_id"] if provisional else None,
        selected_checkpoint=selected, audit_reference=audit_reference, audit_reference_status=audit_status,
        audit_reference_evidence=audit_edge if audit_reference else None, audit_reference_invalid_reason=invalid_reason,
        compliance_fallback_checkpoint=frozen_fallback,
        compliance_fallback_status=("frozen_next_eligible" if frozen_fallback else
                                    "not_preregistered" if fallback is None else "not_next_eligible"),
        matched_exposure_evidence=exposures, next_experiment=experiment,
        selection_rule="Seed 42 exact development subset macro; ties by realized FLOPs then stable checkpoint ID. No unmeasured hardware tie-break.",
    )


def register(subparsers):
    from .strata import prepare as prepare_item_strata

    prepare = subparsers.add_parser("item-strata", help="render and annotate frozen development prompts without scoring")
    prepare.add_argument("--released", type=Path, default=Path("data/val"))
    prepare.add_argument("--tokenizer", type=Path, required=True, help="trusted focused-lock tokenizer.pkl")
    prepare.add_argument("--tokenizer-sha256", required=True)
    prepare.add_argument("--annotations", type=Path, required=True)
    prepare.add_argument("--annotations-sha256", required=True)
    prepare.set_defaults(handler=prepare_item_strata)

    partition = subparsers.add_parser("partition", help="derive or verify the frozen released-suite split")
    partition.add_argument("--released", type=Path, default=Path("data/val"))
    write_verify = partition.add_mutually_exclusive_group()
    write_verify.add_argument("--write", type=Path)
    write_verify.add_argument("--verify", type=Path)
    partition.set_defaults(handler=_partition)

    paired = subparsers.add_parser("paired-eval", help="reconcile paired official JSON/JSONL and quantify item uncertainty")
    paired.add_argument("--released", type=Path, default=Path("data/val"))
    paired.add_argument("--manifest", type=Path, required=True)
    paired.add_argument("--panel", choices=PANELS, required=True)
    paired.add_argument("--pairs", type=Path, required=True)
    paired.add_argument("--diagnosis", type=Path)
    paired.set_defaults(handler=_paired)

    next_round = subparsers.add_parser("after-round", help="synthesize bound evidence, diagnosis and a separate spending decision")
    next_round.add_argument("--released", type=Path, default=Path("data/val"))
    next_round.add_argument("--round", type=Path, required=True)
    next_round.set_defaults(handler=_after_round)

    official = subparsers.add_parser("official-eval", help="explicitly launch the unchanged evaluator and record bound inputs")
    source = official.add_mutually_exclusive_group(required=True)
    source.add_argument("--model")
    source.add_argument("--submission", type=Path)
    official.add_argument("--checkpoint-id", help="explicit selected stage:tag:step for --submission")
    for name in _EVAL_ARTIFACT_PINS:
        official.add_argument(f"--expect-{name.replace('_', '-')}-sha256")
    for name in _EVAL_LAYOUT_PINS:
        official.add_argument(f"--expect-{name}")
    official.add_argument("--panel", choices=PANELS, required=True)
    official.add_argument("--released", type=Path, default=Path("data/val"))
    official.add_argument("--suite", type=Path, required=True)
    official.add_argument("--summary", type=Path, required=True)
    official.add_argument("--rows", type=Path, required=True)
    official.add_argument("--stdout", type=Path, required=True)
    official.add_argument("--freeze", type=Path)
    official.add_argument("--freeze-sha256")
    official.add_argument("--compliance-failure", type=Path, help="verified winner A100 resource-stop receipt authorizing the frozen fallback")
    official.add_argument("--compliance-failure-sha256")
    official.add_argument("--reproduction-manifest", type=Path, help="preregistered release manifest with verified fresh stage files")
    official.add_argument("--reproduction-manifest-sha256")
    official.add_argument("--reproduction-package", type=Path, help="original frozen winner's package")
    official.add_argument("--reproduction-seal", type=Path, default=Path("configs/data/focused.lock.json"))
    official.add_argument("--device-type", choices=("cpu", "cuda", "mps"), required=True)
    official.add_argument("--world-size", type=int, default=1)
    official.add_argument("--execute", action="store_true", help="actually run the fixed evaluator; no scoring without this flag")
    official.add_argument("--development-launcher", type=Path,
                          help="development-only policy; reviewed prefix must emit the first CS433_SCORER_LAYOUT log record "
                               "before scorer exec; the tool does not verify sandboxing or ancillary assets")
    official.add_argument("--development-launcher-sha256")
    official.add_argument("--experiment-manifest-sha256", help="experiment manifest binding for a pinned development launcher")
    official.add_argument("--strata-prerun", type=Path, help="attested pre-outcome item-strata plan for this development arm")
    official.add_argument("--strata-prerun-sha256")
    official.add_argument("--strata-preruns", action="append", nargs=2, metavar=("MANIFEST", "SHA256"),
                          help="repeat a pinned pre-outcome item-strata plan on this development launch")
    official.set_defaults(handler=_capture_eval)
    official.add_argument("--isolated-offline", action="store_true",
                          help="attest external network-off, host/secrets isolation; the evaluator does not verify isolation")
