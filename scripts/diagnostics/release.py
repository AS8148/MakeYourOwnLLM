"""Validate a one-policy package and receipts from independently executed release steps."""

import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from .decision import (
    _RECORDER_FLAGS,
    CAP,
    COURSE_REVISION,
    EVALUATOR_COURSE_PATHS,
    RELEASED_SHA256,
    _artifact,
    _artifact_bytes,
    _artifact_object,
    _check_suite,
    _decode,
    _equal_number,
    _launch_binding,
    _layout,
    _receipt,
    build_partitions,
    checkpoint_id,
    count,
    course_file_digests,
    digest,
    digest_json,
    macro,
    number,
    read_official_rows,
    require,
    sha256,
    text,
    validate_official,
)
from .runtime import MODEL_TREATMENT_FIELDS

_REPO_ROOT = Path(__file__).resolve().parents[2]
FOCUSED_LOCK_PATH = _REPO_ROOT / "configs/data/focused.lock.json"


def focused_lock_sha256(path: Path | None = None) -> str:
    """Return the SHA-256 digest of configs/data/focused.lock.json."""
    target = FOCUSED_LOCK_PATH if path is None else Path(path)
    return sha256(target)


TOP_FILES = {"submission.json", "data_manifest.json", "data_card.json", "experiment.sh"}
TOKENIZER = {"tokenizer.pkl": "tokenizer_sha256", "token_bytes.pt": "token_bytes_sha256"}
_PACKAGE_STATIC_PINS = TOP_FILES | {f"policy/tokenizer/{name}" for name in TOKENIZER}
RUNNER_PATH = "runs/experiment.sh"
STAGES = {"base_train": "base", "sft": "sft", "rl": "rl"}
STAGE_SOURCES = {"base": "pretrain", "sft": "sft", "rl": "rl"}
_COMPLIANCE_SCOPE = "verified_pinned_release_compliance_violation"
_A100_FAILURE_SCOPE = "verified_frozen_package_a100_resource_failure"
_A100_OBSERVATION_SCOPE = "independent_offline_a100_package_observation"
_A100_SECONDS = 7200
_A100_MIN_MEMORY_BYTES = 80_000_000_000
_RELEASE_ONLY_PATHS = {RUNNER_PATH, "README.md", "docs/experiment-plan.md", "docs/diagnostic-toolbox.md"}
_CHECKPOINT_PINS = ("checkpoint_id", "metadata_sha256")
_OBSERVATION_FLAGS = (_RECORDER_FLAGS - {"save_every"}) | {"run"}


class _ComplianceViolation(ValueError):
    """A violation observed in the package itself. Missing or invalid evidence cannot establish one."""


def _compliance(condition, message):
    if not condition:
        raise _ComplianceViolation(message)


def _package_path(root, name):
    require(isinstance(name, str) and "\\" not in name, "expected a package-relative POSIX path")
    path = PurePosixPath(name)
    require(path.parts and not path.is_absolute() and path.as_posix() == name and ".." not in path.parts,
            f"invalid package-relative path: {name!r}")
    current = root
    for part in path.parts:
        current = current / part
        _compliance(not current.is_symlink(), f"symbolic links are not package artifacts: {name}")
    return current


def _json_object(raw, name):
    result = _decode(raw.decode("utf-8"))
    require(isinstance(result, dict), f"{name}: expected JSON object")
    return result


def _read_seal(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == focused_lock_sha256(), "focused lock differs from the plan")
    return _json_object(raw, path)


def _selection_tokenizer_pins(cache):
    from .decision import _cached_receipt

    lock = _cached_receipt(Path(__file__).resolve().parents[2],
                           {"receipt": "configs/data/focused.lock.json", "receipt_sha256": focused_lock_sha256()}, cache)
    return {key: lock[key] for key in TOKENIZER.values()}


def _package_json(raw, name):
    try:
        return _json_object(raw, name)
    except ValueError as exc:
        raise _ComplianceViolation(f"invalid package JSON: {name}: {exc}") from exc


def _package_checkpoint(root, identity, pins):
    step = int(identity.rsplit(":", 1)[1])
    require(root.is_dir() and not root.is_symlink(), "package must be a directory, not a symlink")
    model = _package_path(root, f"policy/model_{step:06d}.pt")
    meta_name = f"policy/meta_{step:06d}.json"
    metadata = _package_path(root, meta_name)
    require(model.is_file() and model.stat().st_size > 0, f"expected nonempty package model: {model.name}")
    require(metadata.is_file() and digest(pins.get(meta_name)), f"package digest mismatch: {meta_name}")
    raw_meta = metadata.read_bytes()
    require(hashlib.sha256(raw_meta).hexdigest() == pins[meta_name], f"package digest mismatch: {meta_name}")
    return model, metadata, raw_meta


def _pinned_runner_header(path, expected):
    with path.open("rb") as runner:
        header = runner.read(2)
        content = hashlib.sha256(header)
        for block in iter(lambda: runner.read(1 << 20), b""):
            content.update(block)
    require(content.hexdigest() == expected, "package digest mismatch: experiment.sh")
    return header


def _verify_package(root, checkpoint_paths, pins, seal):
    model, metadata = checkpoint_paths
    meta_name = metadata.relative_to(root).as_posix()
    require(set(pins) == _PACKAGE_STATIC_PINS | {meta_name} and all(digest(v) for v in pins.values()),
            "expect exact SHA-256 pins for non-weight package files")
    # Compare complete directory inventories; reject hidden extras, additional weights and symlinks.
    _compliance({p.name for p in root.iterdir()} == TOP_FILES | {"policy"}, "unexpected or missing top-level package entry")
    _compliance({p.name for p in model.parent.iterdir()} == {model.name, metadata.name, "tokenizer"},
                "unexpected or missing policy entry")
    tokenizer = _package_path(root, "policy/tokenizer")
    _compliance(tokenizer.is_dir() and {p.name for p in tokenizer.iterdir()} == TOKENIZER.keys(),
                "unexpected or missing tokenizer entry")
    documents = {}
    for name in sorted(_PACKAGE_STATIC_PINS):
        path = _package_path(root, name)
        _compliance(path.is_file(), f"expected a regular package file: {name}")
        if name.endswith(".json"):
            raw = path.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == pins[name], f"package digest mismatch: {name}")
            documents[name] = _package_json(raw, name)
        elif name == "experiment.sh":
            runner_header = _pinned_runner_header(path, pins[name])
        else:
            require(sha256(path) == pins[name], f"package digest mismatch: {name}")
    manifest = documents["submission.json"]
    _compliance(manifest == {"models": {"policy": "policy"}, "data_card": "data_card.json",
                             "data_manifest": "data_manifest.json", "runner": "experiment.sh"},
                "submission does not have the official one-policy package layout")
    for name, field in TOKENIZER.items():
        _compliance(pins[f"policy/tokenizer/{name}"] == seal[field], f"bundled {name} differs from the training seal")
    _compliance(runner_header == b"#!", "runner lacks its interpreter line")
    return documents["data_manifest.json"], documents["data_card.json"]


def _completed_metadata(meta):
    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    require(isinstance(meta.get("model_config"), dict) and bool(meta["model_config"]), "missing resolved model config")
    require(isinstance(stages, list) and stages and stages[0].get("stage") == "base_train", "lineage must start at base training")
    identities = []
    uids = set()
    required_sources = {}
    totals = {"pretrain_flops": 0.0, "sft_flops": 0.0, "rl_flops": 0.0}
    sum_flops = 0.0
    for row in stages:
        require(row.get("stage") in STAGES, "unknown compute ledger stage")
        stage = STAGES[row["stage"]]
        ident = f"{stage}:{row.get('model_tag')}:{row.get('step')}"
        require(text(row.get("model_tag")) and count(row.get("step")) and row["step"] > 0
                and checkpoint_id(ident) and ident not in identities, "invalid or duplicate ledger checkpoint")
        uid = row.get("uid")
        require(isinstance(uid, str) and re.fullmatch(r"[0-9a-f]{32}", uid) is not None and uid not in uids,
                "invalid or repeated ledger stage UID")
        uids.add(uid)
        parent = row.get("init_from") if stage == "base" else row.get("parent")
        if stage == "base" and text(parent) and not parent.startswith("base:"):
            parent = f"base:{parent}"  # --init-from stores the fixed trainer's tag:step syntax.
        require(parent == (identities[-1] if identities else None), f"ledger parent mismatch at {ident}")
        require(stage != "base" or parent is None or parent.startswith("base:"),
                "base --init-from only loads base checkpoints")
        kind = STAGE_SOURCES[stage]
        require(isinstance(row.get("data"), dict) and set(row["data"]) == {kind} and row["data"][kind],
                f"missing exact source fingerprints at {ident}")
        for name, fingerprint in row["data"][kind].items():
            require(text(name) and digest(fingerprint), f"invalid source fingerprint at {ident}")
            require(required_sources.setdefault((kind, name), fingerprint) == fingerprint,
                    f"conflicting source fingerprint across stages: {kind}/{name}")
        flops = row.get("flops")
        require(number(flops) and flops > 0, f"invalid FLOPs at {ident}")
        if stage == "rl":
            require(all(number(row.get(t)) and int(row[t]) == row[t] for t in ("math_tokens", "code_tokens"))
                    and row["math_tokens"] + row["code_tokens"] > 0
                    and number(row.get("rollout_flops")) and 0 < row["rollout_flops"] <= flops,
                    f"invalid RL realized tokens or rollout charge at {ident}")
        else:
            require(count(row.get("tokens")) and row["tokens"] > 0 and row["tokens"] % row["step"] == 0
                    and bool(row.get("mixture")), f"missing realized training positions or mixture at {ident}")
        totals[f"{kind}_flops"] += flops
        sum_flops += flops
        identities.append(ident)
    require(number(ledger.get("train_flops")) and ledger["train_flops"] == sum_flops, "inconsistent compute ledger total")
    _compliance(sum_flops <= CAP, "lineage exceeds the strict 3e18 FLOP cap")
    require(meta.get("step", stages[-1]["step"]) == stages[-1]["step"], "metadata step differs from ledger boundary")
    return identities, required_sources, totals, sum_flops


def _semantic(stages):
    return [{key: list(value.items()) if key == "mixture" and isinstance(value, dict) else value
             for key, value in row.items() if key not in {"run", "uid", "finished_at"}} for row in stages]


def _assert_semantic(original, reproduced):
    require(_semantic(original["compute_ledger"]["stages"]) == _semantic(reproduced["compute_ledger"]["stages"]),
            "fresh stage ledger differs: stage order, parent/checkpoint IDs, inputs, realized tokens or FLOPs")
    require(original["model_config"] == reproduced["model_config"], "reproduced model configuration differs")


def _built_sources(package, card, required, locked, declared):
    _compliance(package.get("problems") == [], "package reports data warnings")
    files, total = {}, 0.0
    for source in package["sources"]:
        key = source.get("kind"), source.get("name")
        _compliance(key in required and key not in files, f"extra or duplicate source manifest: {key}")
        kind, name = key
        output_digests = []
        for item in source["outputs"]:
            require(text(item.get("file")) and digest(item.get("content_sha256")), f"invalid output pin in {key}")
            output_digests.append((item["file"], item["content_sha256"]))
        require(bool(output_digests) and len({name for name, _ in output_digests}) == len(output_digests),
                f"missing or duplicate output pins in {key}")
        value = {"spec": source["spec"], "version": source["pipeline_version"], "outputs": output_digests}
        fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        _compliance(source.get("fingerprint") == required[key] == fingerprint,
                    f"source fingerprint mismatch between manifest and ledger: {key}")
        pin = locked.get(kind, {}).get(name, declared.get(kind, {}).get(name))
        require(fingerprint == pin, f"source not pinned by the seal or frozen supplemental source pins: {key}")
        data_flops = source.get("data_flops")
        spec_flops = source["spec"].get("data_flops", 0.0)
        require(number(data_flops) and number(spec_flops) and data_flops == float(spec_flops), f"invalid data FLOPs: {key}")
        total += data_flops
        files[key] = source
    _compliance(files.keys() == required.keys(), "package is missing lineage source manifests")
    _compliance(all(text(card.get(key)) and not card[key].lstrip().startswith("<") for key in ("team", "notes")),
                "data card has missing or template team/notes")
    _compliance(_equal_number(card.get("data_flops"), total), "C_data differs from bundled manifests")
    seen = set()
    for source in card["sources"]:
        key = source.get("kind"), source.get("name")
        _compliance(key in files and key not in seen, f"extra or duplicate data card source: {key}")
        seen.add(key)
        row = files[key]
        _compliance(text(source.get("how_used")) and not source["how_used"].lstrip().startswith("<")
                    and source.get("spec") == row["spec"] and source.get("train_docs") == row["counts"]["train"]
                    and source.get("contaminated_removed") == row["counts"]["contaminated"]
                    and source.get("data_flops") == row["data_flops"], f"incomplete or mismatched data card source: {key}")
    _compliance(seen == files.keys(), "data card is missing lineage sources")
    return total


def _stage_files(base, entries, terminal, *, package_metadata_sha256=None):
    identities, _, _, _ = _completed_metadata(terminal)
    require([item.get("checkpoint_id") for item in entries] == identities, "stage receipts do not cover the ordered lineage")
    stages = terminal["compute_ledger"]["stages"]
    results, saved_metadata = [], []
    for index, row in enumerate(entries):
        ident = identities[index]
        step = int(ident.rsplit(":", 1)[1])
        if index == len(entries) - 1 and package_metadata_sha256 is not None:
            require(row.get("metadata_sha256") == package_metadata_sha256,
                    "terminal stage metadata pin differs from the bundled checkpoint")
            meta = terminal
        else:
            model_path = base / row["checkpoint"]
            meta_path = base / row["metadata"]
            require(model_path.name == f"model_{step:06d}.pt" and meta_path.name == f"meta_{step:06d}.json"
                    and model_path.resolve().parent == meta_path.resolve().parent, f"stage checkpoint filename mismatch: {ident}")
            require(model_path.is_file() and model_path.stat().st_size > 0, f"expected nonempty stage checkpoint: {ident}")
            meta = _artifact_object(base, row, "metadata")
            ids, _, _, _ = _completed_metadata(meta)
            require(ids == identities[:index + 1] and meta["compute_ledger"]["stages"] == stages[:index + 1],
                    f"checkpoint metadata does not prove the ledger prefix: {ident}")
        layout = row.get("layout")
        stage = stages[index]
        if layout is not None:
            dimensions = ("world_size",) if stage["stage"] == "rl" else ("world_size", "microbatch_size", "accumulation", "sequence_len")
            require(all(count(layout.get(k)) and layout[k] > 0 for k in dimensions)
                    and all(text(layout.get(k)) for k in ("dtype", "backend")), f"invalid resolved stage layout: {ident}")
            if stage["stage"] != "rl":
                wanted = math.prod(layout[k] for k in ("world_size", "microbatch_size", "accumulation", "sequence_len"))
                require(stage["tokens"] == wanted * stage["step"], f"stage layout disagrees with charged positions: {ident}")
                for key, actual in (("device_batch_size", layout["microbatch_size"]), ("max_seq_len", layout["sequence_len"]),
                                    ("batch_size", wanted // layout["sequence_len"]), ("total_batch_size", wanted)):
                    require(meta.get(key, actual) == actual, f"metadata disagrees with resolved {key}: {ident}")
        inputs = meta.get("user_config")
        results.append({"checkpoint_id": ident,
                        "metadata_sha256": row["metadata_sha256"], "model_config": meta["model_config"], "layout": layout,
                        "training_inputs": {k: v for k, v in inputs.items() if k not in _OBSERVATION_FLAGS}
                        if inputs is not None else None})
        saved_metadata.append(meta)
    return results, saved_metadata


def _verify_stage_observers(base, descriptors, stages, metadata, revision):
    from .exposure import Layout, _consumed_capture

    for descriptor, stage, meta in zip(descriptors, stages, metadata, strict=True):
        args = meta.get("user_config") or {}
        consumed, telemetry = descriptor.get("consumed_receipts"), descriptor.get("telemetry")
        require(bool(args.get("consumed_receipts")) == bool(consumed) and bool(args.get("telemetry")) == bool(telemetry),
                f"observer pins do not cover the recorded launch: {stage['checkpoint_id']}")
        if not consumed and not telemetry:
            continue
        kind, tag, step_text = stage["checkpoint_id"].split(":")
        run = args.get("diagnostics_run_id")
        layout = stage["layout"]
        require(kind in ("base", "sft") and text(run) and layout is not None, "observer needs the native training layout and run")
        step = int(step_text)
        observer_evidence = {}
        if consumed:
            shape = Layout(layout["sequence_len"], layout["microbatch_size"], layout["world_size"], layout["accumulation"])
            require(isinstance(consumed, list) and len(consumed) == shape.world_size, "expected every pinned consumed rank")
            boundary, _ = _consumed_capture(
                (_artifact_object(base, {"receipt": pin["path"], "receipt_sha256": pin["sha256"]}, "receipt") for pin in consumed),
                layout=shape, stage=kind, run_id=run, revision=revision,
                checkpoint={"step": step, "meta_sha256": stage["metadata_sha256"]})
            require(boundary["start_step"] == 0, "reproduction observer does not cover the fresh stage")
            observer_evidence["consumed_sha256"] = [pin["sha256"] for pin in consumed]
        if telemetry:
            payload = _artifact_bytes(base, {"metrics": telemetry["path"], "metrics_sha256": telemetry["sha256"]}, "metrics")
            samples = [_decode(line.decode("utf-8")) for line in payload.splitlines() if line.strip()]
            launch_ids, indices = set(), set()
            for sample in samples:
                index = sample.get("loop_index")
                require(sample.get("schema_version") == 1 and sample.get("tool") == "telemetry"
                        and sample.get("scope") == "measured" and sample.get("source_revision") == revision
                        and sample.get("run_id") == run and sample.get("checkpoint_tag") == tag
                        and sample.get("stage") == ("base_train" if kind == "base" else "sft")
                        and sample.get("world_size") == layout["world_size"] and text(sample.get("launch_id"))
                        and count(index) and index <= step and args["telemetry_start"] <= index < args["telemetry_start"] + args["telemetry_steps"]
                        and sample.get("record_type") == ("terminal" if index == step else "step") and index not in indices,
                        f"telemetry does not bind its native stage: {stage['checkpoint_id']}")
                launch_ids.add(sample["launch_id"])
                indices.add(index)
            require(len(launch_ids) == 1, "telemetry must contain samples from one native launch")
            observer_evidence["telemetry_sha256"] = telemetry["sha256"]
        stage["observer_evidence"] = observer_evidence


def _audit_endpoint(base, origin, record, revision, cache):
    """Authenticate the development endpoint without reopening any evaluation output."""
    from .decision import _cached_receipt

    result = _cached_receipt(base, origin, cache)
    attempt = _artifact_object(base, origin, "attempt")
    plan = attempt["plan"]
    require(attempt.get("scope") == "attempt_not_completion_evidence"
            and result.get("schema_version") == 1 and result.get("scope") == "completed_explicit_experiment_launch"
            and result.get("action") in ("train", "sft", "rl") and result.get("lock_sha256") == focused_lock_sha256()
            and plan.get("scope") == "resolved_plan_not_execution_evidence"
            and all(digest(result.get(k)) and result[k] == attempt.get(k) for k in ("manifest_sha256", "approval_sha256"))
            and all(plan.get(k) == result.get(k) for k in ("schema_version", "action", "run_id", "cache_dir",
                    "source_revision", "lock_sha256", "candidate", "seed", "layout", "model_config",
                    "reference_checkpoint_id", "selection_bound", "model_treatment"))
            and result["source_revision"] == revision and type(result["seed"]) is int and result["seed"] == 42
            and all(plan.get(k) == record["source_and_tokenizer"].get(k) for k in ("tokenizer_sha256", "token_bytes_sha256")),
            "audit endpoint does not bind the completed runner, preregistered plan and scorer inputs")
    descriptors = origin["stages"]
    require(isinstance(descriptors, list) and descriptors, "missing actual stage archives for paired audit")
    terminal = _artifact_object(base, descriptors[-1], "metadata")
    stages, metadata = _stage_files(base, descriptors, terminal)
    scored = stages[-1]
    require((scored["checkpoint_id"], scored["metadata_sha256"]) ==
            (record["checkpoint_id"], record["checkpoint_metadata_sha256"])
            and (terminal["model_config"] == plan["model_config"])
            and _equal_number(terminal["compute_ledger"]["train_flops"], record["lineage_flops"]),
            "audit endpoint archives do not bind the scored checkpoint and lineage")
    treatment = plan.get("model_treatment", {})
    require(isinstance(treatment, dict) and treatment.keys() <= set(MODEL_TREATMENT_FIELDS)
            and all(name in plan["model_config"] and value == plan["model_config"][name]
                    for name, value in treatment.items()), "audit treatment declaration differs from the resolved model")
    layout, observed_layout = plan["layout"], result["runtime_layout"]
    require(all(observed_layout.get(k) == v for k, v in (
                ("device_type", layout["device"]), ("world_size", layout["world_size"]),
                ("dtype", f"torch.{layout['dtype']}"), ("backend", layout["backend"]))),
            "audit training runtime layout differs from the preregistered plan")
    require(text(plan.get("candidate")) and count(plan["model_config"].get("sequence_len"))
            and plan["model_config"]["sequence_len"] > 0, "audit plan lacks a resolved recipe and sequence layout")
    planned = plan.get("stages", [])
    action = result["action"]
    require(action == "rl" or [row["checkpoint_id"] for row in planned] ==
            [row["checkpoint_id"] for row in result["checkpoints"]], "audit stage plan differs from the completed runner result")
    checkpoint_pins = {row["checkpoint_id"]: row for row in result["checkpoints"]}
    require(len(checkpoint_pins) == len(result["checkpoints"]) and scored["checkpoint_id"] in checkpoint_pins,
            "audit archives lack the exact scored result checkpoint")
    plan_stages = {row["checkpoint_id"]: row for row in planned}
    for archived, meta in zip(stages, metadata, strict=True):
        ident = archived["checkpoint_id"]
        require(meta["model_config"] == plan["model_config"], "audit stage graph differs from the resolved model")
        if ident not in checkpoint_pins:
            continue
        ck = checkpoint_pins[ident]
        tail = meta["compute_ledger"]["stages"][-1]
        require(all(archived[k] == ck[k] for k in _CHECKPOINT_PINS)
                and _equal_number(meta["compute_ledger"]["train_flops"], ck["lineage_flops"]),
                "audit stage archive differs from the completed runner result")
        if action != "rl":
            planned_stage = plan_stages[ident]
            flags = planned_stage["user_config"]
            require(type(flags["num_iterations"]) is int and tail["step"] == flags["num_iterations"]
                    and count(planned_stage.get("accumulation")) and planned_stage["accumulation"] > 0
                    and count(planned_stage["positions"]) and tail["tokens"] == planned_stage["positions"]
                    and count(planned_stage["flops"]) and tail["flops"] == planned_stage["flops"]
                    and tail["data"] == planned_stage["data"]
                    and tail.get("parent") == planned_stage["parent"]
                    and all(meta.get("user_config", {}).get(k) == v for k, v in flags.items()),
                    "audit stage archive differs from the preregistered endpoint")
    parent = plan.get("parent")
    if action in ("sft", "rl"):
        require(isinstance(parent, dict) and len(stages) >= 2
                and all(stages[-2][k] == parent.get(k) for k in _CHECKPOINT_PINS)
                and _equal_number(metadata[-2]["compute_ledger"]["train_flops"], parent.get("lineage_flops")),
                "audit intervention archive differs from the runner's exact parent")
    return plan | {"runtime_layout": observed_layout}, stages, terminal["compute_ledger"]["stages"]


def _audit_stage_controls(stage, *, pretraining=False):
    branch_ids = {"model_tag", "model_step", "output_tag"}
    if pretraining:
        branch_ids.add("num_iterations")
    return {key: value for key, value in stage["user_config"].items()
            if key not in _OBSERVATION_FLAGS | branch_ids | {"save_every"}}


def _audit_layout_matches(left, right):
    return all(left[key] == right[key] for key in ("layout", "runtime_layout"))


def _audit_train_controls(left, right, stage_count):
    if not _audit_layout_matches(left, right) or left["model_config"]["sequence_len"] != right["model_config"]["sequence_len"]:
        return False
    fields = set(MODEL_TREATMENT_FIELDS)
    left_config, right_config = left["model_config"], right["model_config"]
    treatment_keys = left_config.keys() & fields
    if treatment_keys != right_config.keys() & fields:
        return False
    changed_treatment = {name for name in treatment_keys if left_config[name] != right_config[name]}
    if changed_treatment and not (
        len(changed_treatment) == 1
        and changed_treatment <= (left.get("model_treatment", {}).keys() | right.get("model_treatment", {}).keys())
        and left["candidate"] == right["candidate"]
        and {k: v for k, v in left_config.items() if k not in fields}
        == {k: v for k, v in right_config.items() if k not in fields}
    ):
        return False
    for index, (a, b) in enumerate(zip(left["stages"][:stage_count], right["stages"][:stage_count], strict=True)):
        if (a["data"], a["accumulation"]) != (b["data"], b["accumulation"]):
            return False
        if changed_treatment and a["positions"] != b["positions"]:
            return False
        flags_a, flags_b = (_audit_stage_controls(s, pretraining=index == 0) for s in (a, b))
        if index == 0 and left["candidate"] != right["candidate"]:
            # The runner adjusts raw Muon decay for the planned matrix geometry.
            flags_a.pop("weight_decay", None)
            flags_b.pop("weight_decay", None)
        changes = {k for k in flags_a.keys() | flags_b.keys() if flags_a.get(k) != flags_b.get(k)}
        if not changes:
            continue
        if changed_treatment or index != 0 or left["candidate"] != right["candidate"]:
            return False
        # Registered PT schedule/LR probes and the calibrated AdamW-vs-Muon comparison.
        if changes in ({"warmdown_ratio"}, {"matrix_lr"}):
            continue
        if "matrix_optimizer" in changes and changes <= {"matrix_optimizer", "matrix_lr", "matrix_weight_decay", "weight_decay"}:
            continue
        return False
    return True


def _audit_sft_sibling_controls(left, right):
    a, b = left["stages"][-1], right["stages"][-1]
    if not _audit_layout_matches(left, right) or (a["positions"], a["accumulation"]) != (b["positions"], b["accumulation"]):
        return False
    flags_a, flags_b = (_audit_stage_controls(stage) for stage in (a, b))
    changes = {k for k in flags_a.keys() | flags_b.keys() if flags_a.get(k) != flags_b.get(k)}
    if a["data"] != b["data"]:
        changes.add("mixture")
    # A same-parent probe may replace exactly one of the roster, initial LR, or optimizer-state rule.
    return not changes or changes in ({"mixture"}, {"init_lr_frac"}, {"load_optimizer"})


def _audit_reference(base, selected, reference, origins, revision, cache):
    """Verify the selected checkpoint's matched reference. An absent pair leaves the ranking intact."""
    if selected is None or reference is None or reference["eligible"] is not True:
        return None
    require(reference["checkpoint_id"] == selected["reference_checkpoint_id"]
            and reference["checkpoint_metadata_sha256"] == selected["reference_metadata_sha256"],
            "matched reference does not match the preregistered checkpoint identity and metadata")
    candidate, control = (row["checkpoint_id"] for row in (selected, reference))
    if not all({"attempt", "attempt_sha256", "stages"} <= origins[ident].keys() for ident in (candidate, control)):
        return None
    try:
        plan, stages, ledger = _audit_endpoint(base, origins[candidate], selected, revision, cache)
        ref_plan, ref_stages, ref_ledger = _audit_endpoint(base, origins[control], reference, revision, cache)
        if plan["action"] == ref_plan["action"] == "train":
            for launch in (plan, ref_plan):
                bound = launch["effective_pt_cap_flops"]
                pt_plan = launch["stages"][0]
                unit = pt_plan["flops"] // pt_plan["user_config"]["num_iterations"]
                require(bound is None or count(bound) and pt_plan["flops"] <= bound < pt_plan["flops"] + unit,
                        "audit PT archive differs from the resolved planned cap")
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        # The scored checkpoint, result origin, and any selection-facing stage pins were already checked by _trial.
        return {"invalid_reason": "audit_archives_unusable"}
    require(plan["reference_checkpoint_id"] == control, "audit reference differs from the preregistered runner plan")
    if plan["action"] == ref_plan["action"] == "train":
        cap, ref_cap = plan["effective_pt_cap_flops"], ref_plan["effective_pt_cap_flops"]
        pt, ref_pt = ledger[0], ref_ledger[0]
        if not (plan.get("parent") is None and ref_plan.get("parent") is None
                and pt.get("init_from") is None and ref_pt.get("init_from") is None
                and candidate.split(":")[0] == control.split(":")[0]
                and len(stages) == len(ref_stages) and len(stages) in (1, 2)
                and cap == ref_cap and (cap is not None or (pt["step"], pt["tokens"]) == (ref_pt["step"], ref_pt["tokens"]))
                and (len(stages) == 1 or (ledger[-1]["step"], ledger[-1]["tokens"]) ==
                     (ref_ledger[-1]["step"], ref_ledger[-1]["tokens"]))):
            return {"invalid_reason": "different_planned_rung"}
        if not _audit_train_controls(plan, ref_plan, len(stages)):
            return {"invalid_reason": "different_matched_controls"}
        basis = "same_planned_rung"
    else:
        def intervention_control(action, branch, branch_ledger, other, other_ledger):
            if action == "train":
                return False
            # RL names its exact SFT parent; an SFT intervention can instead name a sibling.
            def shared(index):
                return (len(other) >= -index and all(branch[-2][k] == other[index][k] for k in _CHECKPOINT_PINS)
                        and branch_ledger[:-1] == (other_ledger if index == -1 else other_ledger[:-1]))

            if shared(-1):
                return "exact_parent_control"
            if action == "sft" and other[-1]["checkpoint_id"].startswith("sft:") and shared(-2):
                return "sft_siblings"
            return None

        relationship = (intervention_control(plan["action"], stages, ledger, ref_stages, ref_ledger)
                        or intervention_control(ref_plan["action"], ref_stages, ref_ledger, stages, ledger))
        if not relationship:
            return {"invalid_reason": "different_parent"}
        if relationship == "sft_siblings" and not _audit_sft_sibling_controls(plan, ref_plan):
            return {"invalid_reason": "different_matched_controls"}
        basis = "same_parent"
    endpoints = {}
    for role, ident, archive in (("candidate", candidate, stages), ("reference", control, ref_stages)):
        endpoints[role] = {k: origins[ident][k] for k in ("receipt_sha256", "attempt_sha256")}
        endpoints[role]["stages"] = [{k: stage[k] for k in _CHECKPOINT_PINS} for stage in archive]
    return {"basis": basis, "checkpoint_id": control, "endpoints": endpoints}


def _frozen_audit_trial(freeze, identity):
    edge = freeze.get("audit_reference_evidence") or {}
    winner, reference = freeze.get("selected_checkpoint"), freeze.get("audit_reference")
    require(freeze.get("audit_reference_status") == "authenticated_pair"
            and checkpoint_id(winner) and checkpoint_id(reference) and winner != reference
            and edge.get("checkpoint_id") == reference and edge.get("basis") in ("same_planned_rung", "same_parent"),
            "invalid development freeze or no authenticated pair for audit")
    choices = {}
    for role, ident in (("candidate", winner), ("reference", reference)):
        rows = [row for row in freeze["trials"] if row["checkpoint_id"] == ident]
        require(isinstance(edge.get("endpoints"), dict) and isinstance(edge["endpoints"].get(role), dict),
                "frozen audit lacks a bound archive")
        endpoint = edge["endpoints"][role]
        require(isinstance(endpoint.get("stages"), list) and endpoint["stages"], "frozen audit lacks a terminal archive")
        terminal = endpoint["stages"][-1]
        require(len(rows) == 1 and rows[0]["eligible"] is True and ident in freeze["eligible_order"]
                and endpoint["receipt_sha256"] == rows[0]["origin_receipt_sha256"]
                and digest(endpoint["receipt_sha256"]) and digest(endpoint["attempt_sha256"])
                and (terminal["checkpoint_id"], terminal["metadata_sha256"])
                == (ident, rows[0]["checkpoint_metadata_sha256"]),
                "frozen audit archive differs from its selected trial")
        choices[ident] = rows[0]
    require(choices[winner]["reference_checkpoint_id"] == reference
            and choices[winner]["reference_metadata_sha256"] == choices[reference]["checkpoint_metadata_sha256"],
            "frozen audit reference differs from the selected trial's preregistered control")
    require(identity in choices, "checkpoint or layout is not the frozen audit pair")
    return choices[identity]


def _recorded_eval(base, entry, model, ident, metadata_sha256, panel,
                   totals, revision, seal, freeze_sha, data_flops=None, *, reproduction_sha=None, protocol=None):
    layout = _layout(entry["layout"])
    rows_pin = entry.get("rows_sha256")
    require(digest(rows_pin), "rows requires a SHA-256 pin")
    launch = _launch_binding(base, entry, panel, revision, ident, metadata_sha=metadata_sha256)
    require(launch.get("panel") == "full" and launch.get("freeze_sha256") == freeze_sha,
            "full-suite evaluator launch was not authorized by this development freeze")
    require(launch.get("reproduction_authorization_sha256") == reproduction_sha,
            "full-suite receipt is not bound to the required reproduction or acceptance purpose")
    require(launch["before"]["tokenizer"]["sha256"] == seal["tokenizer_sha256"]
            and launch["before"]["token_bytes"]["sha256"] == seal["token_bytes_sha256"],
            "official evaluator used a tokenizer or token-byte map outside the release seal")
    if protocol is not None:
        require(_scorer_protocol(launch["before"], launch["fixed_source_sha256"]) == protocol,
                "full-suite evaluator differs from the frozen scorer or tokenizer")
    summary = _artifact_object(base, entry, "summary")
    actual = summary.get("model")
    require(launch.get("resolved_model") == actual, "release result differs from the bound evaluator launch target")
    require(actual == model or (isinstance(model, Path) and text(actual) and Path(actual).resolve() == model.resolve()),
            "full-suite evaluation recorded a different model")
    suite = base / entry["suite_dir"]
    require(Path(summary["suite"]).resolve() == suite.resolve(), "full-suite evaluator path differs")
    _check_suite(suite, panel)
    rows = read_official_rows(base / entry["rows"], panel, sha256_pin=rows_pin)
    counts = validate_official(summary, rows)
    expected = dict(totals, total_flops=sum(totals.values()), budget_flops=CAP)
    if data_flops is not None:
        expected["data_flops"] = data_flops
    require(all(_equal_number(summary["budget"].get(k), v) for k, v in expected.items())
            and summary["budget"].get("within_budget") is True, "evaluator budget does not reconcile with the package ledger")
    result = {"macro": float(macro(counts)), "counts": counts, "layout": layout, "summary_sha256": entry["summary_sha256"],
              "rows_sha256": entry["rows_sha256"], "launch_sha256": entry["launch"]["receipt_sha256"],
              "editable_model_sha256": launch["editable_model_sha256"],
              "scorer_sources_sha256": digest_json(launch["fixed_source_sha256"]),
              "stdout_sha256": launch["stdout_sha256"], "evaluation_seconds_rounded": None,
              "process_elapsed_seconds": launch.get("process_elapsed_seconds")}
    stdout_entry = entry if entry.get("stdout") is not None else launch
    require(stdout_entry.get("stdout_sha256") == launch["stdout_sha256"], "stdout does not match the evaluator launch")
    stdout = _artifact_bytes(base, stdout_entry, "stdout").decode("utf-8")
    matches = re.findall(r"^Evaluation time: (\d+)s\s*$", stdout, re.MULTILINE)
    require(len(matches) == 1, "evaluation stdout must record one official elapsed time")
    result["evaluation_seconds_rounded"] = int(matches[0])
    return result, rows


def _score_parity(original, fresh, rule):
    require(rule in {"exact_official_rows", "exact_item_outcomes"}, "unsupported reproduction parity criterion")
    if rule == "exact_official_rows":
        require(original == fresh, "reproduced official item records differ")
    else:
        require(original.keys() == fresh.keys()
                and all(original[key]["correct"] == fresh[key]["correct"]
                        and original[key]["over_allowance"] == fresh[key]["over_allowance"] for key in original),
                "reproduced official item outcomes differ")


def _wall_time(base, slot, revision, ident, metadata_sha, run_id):
    if slot is None:
        return None
    record = _artifact_object(base, slot, "receipt")
    require(record.get("source_revision") == revision and record.get("checkpoint_id") == ident
            and record.get("metadata_sha256") == metadata_sha
            and record.get("run_id") == run_id and record.get("scope") == "measured", "wall-time receipt identity mismatch")
    phases = record["phases"]
    require(isinstance(phases, list) and phases, "expected wall-time phase records")
    output = []
    for phase in phases:
        _artifact(base, phase, "log")
        require(text(phase.get("name")) and number(phase.get("elapsed_seconds"))
                and count(phase.get("allocated_gpus")), "invalid measured wall-time phase")
        output.append({k: phase[k] for k in ("name", "elapsed_seconds", "allocated_gpus", "log_sha256")})
    return {"phases": output, "receipt_sha256": slot["receipt_sha256"],
            "accounting": "Individual observed phases; overlapping intervals are not added."}


def _a100_grader_layout(layout):
    """Match the stock single-device offline grader layout, without probing CUDA."""
    if not isinstance(layout, dict):
        return False
    device = layout.get("device")
    # SM80 defaults to BF16; the stock attention loader falls back to SDPA without a cached FA3 kernel.
    return (layout.get("device_type") == "cuda" and type(layout.get("world_size")) is int and layout["world_size"] == 1
            and type(layout.get("batch_size")) is int and layout["batch_size"] == 256
            and layout.get("dtype") == "torch.bfloat16" and layout.get("backend") == "PyTorch SDPA"
            and isinstance(device, str) and re.search(r"\bMIG\b", device, re.IGNORECASE) is None
            and re.search(r"\bA100\b(?:[- ](?:SXM4|PCIe))?[- ]+80\s*GB\b", device, re.IGNORECASE) is not None)


def _check_runtime(base, config, package_eval, revision, ident, metadata_sha, run_id):
    if config is None:
        return {"status": "not_observed", "offline": None, "a100_qualification": None}
    record = _artifact_object(base, config, "receipt")
    require(record.get("source_revision") == revision and record.get("checkpoint_id") == ident
            and record.get("metadata_sha256") == metadata_sha
            and record.get("run_id") == run_id and record.get("scope") == "measured"
            and record.get("rows_sha256") == package_eval["rows_sha256"]
            and record.get("summary_sha256") == package_eval["summary_sha256"]
            and record.get("layout") == package_eval["layout"], "runtime receipt does not match the package evaluation")
    _artifact(base, record, "environment_log")
    require(all(record.get(k) is None or type(record[k]) is bool for k in ("network_off", "external_caches_absent", "secrets_absent")),
            "invalid offline runtime observation")
    flags = [record.get(k) for k in ("network_off", "external_caches_absent", "secrets_absent")]
    require(False not in flags, "package acceptance was not offline/isolated")
    offline = True if all(flags) else None
    layout = package_eval["layout"]
    elapsed = package_eval["evaluation_seconds_rounded"]
    peak = record.get("peak_reserved_bytes")
    capacity = record.get("device_memory_bytes")
    require(peak is None or (count(peak) and peak > 0), "invalid observed peak GPU memory")
    require(capacity is None or (count(capacity) and capacity > 0), "invalid observed device capacity")
    require(peak is None or capacity is None or peak <= capacity, "peak GPU memory exceeds observed device capacity")
    qualification = None
    process_elapsed = package_eval.get("process_elapsed_seconds")
    if process_elapsed is None:
        process_elapsed = record.get("process_elapsed_seconds")
    require(process_elapsed is None or (number(process_elapsed) and process_elapsed > 0
            and (elapsed is None or elapsed <= process_elapsed + 0.5)), "invalid end-to-end process elapsed time")
    if (_a100_grader_layout(layout) and text(layout.get("torch_version")) and offline and elapsed is not None
            and process_elapsed is not None and peak and capacity and capacity >= _A100_MIN_MEMORY_BYTES):
        qualification = {"public_workload_under_two_hours": process_elapsed < _A100_SECONDS,
                         "public_workload_memory_headroom_bytes": capacity - peak, "hidden_workload_timing": None}
    status = "partial" if qualification is None else "ok" if qualification["public_workload_under_two_hours"] else "failed"
    return {"status": status, "offline": offline, "layout": layout, "peak_reserved_bytes": peak,
            "device_memory_bytes": capacity, "process_elapsed_seconds": process_elapsed,
            "a100_qualification": qualification, "receipt_sha256": config["receipt_sha256"]}


def _scorer_protocol(snapshot, fixed_sources):
    return {"scorer_sources_sha256": digest_json(fixed_sources),
            "tokenizer_sha256": snapshot["tokenizer"]["sha256"],
            "token_bytes_sha256": snapshot["token_bytes"]["sha256"]}


def _a100_failure(base, expected, slot):
    """Check the independent observer's report of a hard resource stop on the A100 attempt."""
    layout = _layout(expected["layout"])
    require(_a100_grader_layout(layout) and text(layout.get("torch_version")),
            "failure observation requires the exact offline A100-80GB grader layout")
    observed = _artifact_object(base, slot, "receipt")
    require(observed.get("schema_version") == 1 and observed.get("scope") == _A100_OBSERVATION_SCOPE
            and all(observed.get(k) == v for k, v in expected.items())
            and text(observed.get("operator")) and text(observed.get("observer"))
            and observed["operator"] != observed["observer"]
            and observed.get("cuda_capability") == [8, 0] and count(observed.get("device_memory_bytes"))
            and observed["device_memory_bytes"] >= _A100_MIN_MEMORY_BYTES
            and all(observed.get(k) is True for k in ("network_off", "external_caches_absent", "secrets_absent",
                                                     "stock_full_package_invocation", "evaluation_started",
                                                     "clean_release_checkout", "exclusive_gpu", "dtype_override_absent",
                                                     "attention_override_absent")),
            "independent failure observation does not bind the offline grader-path package and attempt")
    elapsed = observed.get("process_elapsed_seconds")
    require(number(elapsed) and elapsed > 0 and observed.get("deadline_seconds") == _A100_SECONDS,
            "invalid A100 resource failure timing")
    reason = observed.get("termination")
    require((reason == "deadline_exceeded" and elapsed >= _A100_SECONDS)
            or (reason == "torch.cuda.OutOfMemoryError" and elapsed <= _A100_SECONDS),
            "only an independently observed A100 deadline or CUDA out-of-memory stop qualifies")
    observation_path = (base / slot["receipt"]).resolve()
    for field in ("process_log", "environment_log"):
        _artifact(observation_path.parent, observed, field)
        require(observed[f"{field}_sha256"] != hashlib.sha256(b"").hexdigest(), f"empty A100 failure {field}")
    return {"termination": reason, "process_elapsed_seconds": elapsed, "layout": layout,
            "observation": {"receipt": str(observation_path), "receipt_sha256": slot["receipt_sha256"]}}


def _failure_identity(source_revision, release_revision, identity, metadata_sha, freeze_sha,
                      full_panel_sha, package_files_sha, layout):
    return {"source_revision": source_revision, "release_revision": release_revision, "checkpoint_id": identity,
            "metadata_sha256": metadata_sha, "freeze_sha256": freeze_sha,
            "panel_sha256": full_panel_sha, "package_files_sha256": package_files_sha,
            "seal_sha256": focused_lock_sha256(), "layout": layout}


def _canonical_freeze(base, slot, freeze, config, identity, metadata_sha, development):
    require(freeze.get("schema_version") == 1 and freeze.get("tool") == "canonical-freeze"
            and freeze.get("status") == "ok" and freeze.get("decision") == "freeze"
            and freeze.get("eligible") is True
            and freeze.get("source_revision") == config["source_revision"]
            and freeze.get("panel_sha256") == development
            and checkpoint_id(freeze.get("selected_checkpoint"))
            and freeze["selected_checkpoint"] == identity
            and digest(freeze.get("checkpoint_metadata_sha256"))
            and freeze["checkpoint_metadata_sha256"] == metadata_sha
            and number(freeze.get("lineage_flops")) and 0 < freeze["lineage_flops"] <= CAP,
            "invalid canonical freeze selection")
    protocol = freeze.get("source_and_tokenizer")
    require(isinstance(protocol, dict)
            and set(protocol) == {"scorer_sources_sha256", "tokenizer_sha256", "token_bytes_sha256"}
            and all(digest(v) for v in protocol.values()),
            "canonical freeze requires pinned source_and_tokenizer protocol")
    dev_slot = freeze.get("development_launch")
    require(isinstance(dev_slot, dict) and text(dev_slot.get("receipt")) and digest(dev_slot.get("receipt_sha256")),
            "canonical freeze requires a SHA-256-pinned development official-eval launch receipt")
    freeze_base = (base / slot["receipt"]).resolve().parent
    launch = _artifact_object(freeze_base, dev_slot, "receipt")
    require(launch.get("schema_version") == 1 and launch.get("tool") == "official-eval"
            and launch.get("status") == "ok" and launch.get("panel") == "development"
            and launch.get("freeze_sha256") is None
            and launch.get("reproduction_authorization_sha256") is None
            and launch.get("source_revision") == config["source_revision"]
            and launch.get("panel_sha256") == development
            and launch.get("checkpoint_id") == identity
            and launch.get("metadata_sha256") == metadata_sha
            and launch.get("course_revision") == COURSE_REVISION
            and launch.get("protected_course_sha256") == course_file_digests(EVALUATOR_COURSE_PATHS)
            and isinstance(launch.get("isolation"), dict)
            and launch["isolation"].get("scope") == "operator_attested_external_isolation"
            and launch["isolation"].get("network_disabled") is True
            and launch["isolation"].get("isolated_from_host_and_secrets") is True
            and launch["isolation"].get("verified_by_tool") is False
            and all(digest(launch.get(f"{field}_sha256")) for field in ("summary", "rows", "stdout"))
            and isinstance(launch.get("before"), dict) and launch.get("before") == launch.get("after")
            and isinstance(launch.get("fixed_source_sha256"), dict) and bool(launch["fixed_source_sha256"])
            and launch["before"].get("metadata", {}).get("sha256") == metadata_sha
            and all(digest(launch["before"].get(k, {}).get("sha256")) for k in ("tokenizer", "token_bytes"))
            and digest(launch["fixed_source_sha256"].get("nanochat/gpt.py"))
            and launch.get("editable_model_sha256") == launch["fixed_source_sha256"].get("nanochat/gpt.py")
            and _scorer_protocol(launch["before"], launch["fixed_source_sha256"]) == protocol,
            "canonical freeze development official-eval launch receipt does not match frozen checkpoint or protocol")
    return {
        "checkpoint_id": identity,
        "checkpoint_metadata_sha256": metadata_sha,
        "lineage_flops": freeze["lineage_flops"],
        "eligible": True,
        "source_and_tokenizer": protocol,
        "development_launch_sha256": dev_slot["receipt_sha256"],
        "compliance_failure_sha256": None,
    }


def _freeze(base, config, identity, metadata_sha, development, *, full_panel_sha=None, freeze=None):
    slot = config["freeze"]
    if freeze is None:
        freeze = _artifact_object(base, slot, "receipt")
    if freeze.get("tool") == "canonical-freeze":
        return _canonical_freeze(base, slot, freeze, config, identity, metadata_sha, development)
    require(freeze.get("schema_version") == 1 and freeze.get("tool") == "after-round"
            and freeze.get("status") in ("ok", "partial") and freeze.get("source_revision") == config["source_revision"]
            and freeze.get("panel_sha256") == development and checkpoint_id(freeze.get("selected_checkpoint")),
            "invalid frozen development selection")
    winner = freeze["selected_checkpoint"]
    failure_sha = None
    if identity != winner:
        require(identity == freeze.get("compliance_fallback_checkpoint"),
                "package does not contain the frozen development winner")
        require(freeze["eligible_order"][:2] == [winner, identity], "frozen fallback is not the next eligible checkpoint")
        require("compliance_failure" in config, "frozen fallback requires the winner's pinned failed release audit")
        failure = _artifact_object(base, config["compliance_failure"], "receipt")
        winner_rows = [row for row in freeze["trials"] if row["checkpoint_id"] == winner]
        require(failure.get("schema_version") == 1 and failure.get("tool") == "release-audit"
                and failure.get("status") == "failed" and failure.get("scope") == _A100_FAILURE_SCOPE
                and failure.get("source_revision") == config["source_revision"] and failure.get("checkpoint_id") == winner
                and digest(full_panel_sha) and failure.get("panel_sha256") == full_panel_sha and len(winner_rows) == 1
                and winner_rows[0].get("eligible") is True
                and failure.get("metadata_sha256") == winner_rows[0]["checkpoint_metadata_sha256"]
                and failure.get("freeze_sha256") == slot["receipt_sha256"], "fallback lacks a bound, failed winner A100 receipt")
        stages, charges = failure.get("stage_ids"), failure.get("independent_compute_by_checkpoint")
        require(failure.get("strict_cap_verified") is True and isinstance(stages, list) and stages and stages[-1] == winner
                and isinstance(charges, dict) and len(stages) == len(charges) and set(stages) == charges.keys()
                and all(checkpoint_id(stage) and isinstance(proof, dict) and number(proof.get("flops")) and proof["flops"] > 0
                        for stage, proof in charges.items())
                and sum(proof["flops"] for proof in charges.values()) <= CAP
                and _equal_number(sum(proof["flops"] for proof in charges.values()), winner_rows[0].get("lineage_flops")),
                "failed winner lacks a reconciled independent strict-cap proof")
        files = failure["files"]
        step = int(winner.rsplit(":", 1)[1])
        metadata = f"policy/meta_{step:06d}.json"
        require(set(files) == _PACKAGE_STATIC_PINS | {metadata}
                and all(digest(pin) for pin in files.values())
                and files[metadata] == failure["metadata_sha256"]
                and failure.get("package_files_sha256") == digest_json(files) and failure.get("seal_sha256") == focused_lock_sha256()
                and digest(failure.get("release_manifest_sha256")),
                "failed winner audit does not bind the verified package roster and non-weight files")
        _verify_release_source(config["source_revision"], failure.get("release_revision"))
        _verify_tagged_runner(failure["release_revision"], files["experiment.sh"])
        expected = _failure_identity(config["source_revision"], failure["release_revision"], winner,
                                     failure["metadata_sha256"], slot["receipt_sha256"],
                                     full_panel_sha, digest_json(files), failure["a100_failure"]["layout"])
        require(failure["a100_failure"] == _a100_failure(base, expected, failure["a100_failure"]["observation"]),
                "failed winner audit differs from the independent resource failure observation")
        failure_sha = config["compliance_failure"]["receipt_sha256"]
    entries = [row for row in freeze["trials"] if row["checkpoint_id"] == identity]
    require(identity in freeze["eligible_order"] and len(entries) == 1 and entries[0].get("eligible") is True
            and entries[0]["checkpoint_metadata_sha256"] == metadata_sha,
            "package checkpoint metadata differs from the frozen choice")
    return dict(entries[0], compliance_failure_sha256=failure_sha)


def _authorize_full(args, revision, snapshot, official_sources, frozen_panels, identity):
    slot = {"receipt": args.freeze, "receipt_sha256": args.freeze_sha256}
    freeze = _artifact_object(Path(), slot, "receipt")
    development = freeze.get("source_revision")
    if args.submission is not None or revision != development:
        _verify_release_source(development, revision)
        _verify_release_checkout(revision)
        if args.submission is not None:
            _verify_tagged_runner(revision, sha256(_package_path(args.submission, "experiment.sh")))
    config = {"source_revision": development, "freeze": slot}
    if getattr(args, "compliance_failure", None) is not None:
        config["compliance_failure"] = {"receipt": args.compliance_failure, "receipt_sha256": args.compliance_failure_sha256}
    trial = _freeze(Path(), config, identity, snapshot["metadata"]["sha256"],
                    frozen_panels["development"]["panel_sha256"], full_panel_sha=frozen_panels["full"]["panel_sha256"],
                    freeze=freeze)
    protocol = trial.get("source_and_tokenizer")
    if protocol is not None:
        require(_scorer_protocol(snapshot, official_sources) == protocol,
                "full-suite scorer or tokenizer differs from the development freeze")


def _window_key_limit(left, sequence):
    # Keep unbounded (-1) and course full-context limits; a local radius
    # excludes the current position, which adds one retained key.
    return left + (0 <= left < sequence)


def _generation_flops(model, group):
    prompt, samples, steps = (group[k] for k in ("prompt_tokens", "samples", "decode_steps"))
    width = model["config"]["n_embd"]
    sequence = model["config"]["sequence_len"]
    projections = 2 * model["official_matmul_parameters"]
    windows = model["windows_left_distance"]
    require(all(count(n) for n in (prompt, samples, steps, sequence, width, projections))
            and prompt > 0 and samples == 16 and steps <= 256 and sequence > 0 and width > 0 and projections > 0
            and windows and all(type(w) is int and w >= -1 for w in windows), "invalid official generation geometry")
    pairs = 0
    for left in windows:
        window = prompt + steps if left < 0 else _window_key_limit(left, sequence)
        w = min(window, prompt)
        pairs += w * (w + 1) // 2 + (prompt - w) * w
        ramp = max(0, min(steps, window - prompt))
        pairs += samples * (ramp * (2 * prompt + ramp + 1) // 2 + (steps - ramp) * window)
    return projections * (prompt + samples * steps) + 4 * width * pairs


def _compute_proof(base, stage, descriptor, revision, observed, meta, seal, parent=None, parent_meta=None):
    if not descriptor.get("estimator"):
        return None
    estimator = _artifact_object(base, descriptor["estimator"], "receipt")
    checkpoint = estimator.get("checkpoint") or {}
    ident = observed["checkpoint_id"]
    selected_stage, tag, _ = ident.split(":")
    require(estimator.get("schema_version") == 1 and estimator.get("tool") == "runtime"
            and estimator.get("status") in ("ok", "partial") and estimator.get("source_revision") == revision
            and checkpoint.get("meta_sha256") == observed["metadata_sha256"]
            and (checkpoint.get("stage"), checkpoint.get("tag"), checkpoint.get("step")) == (selected_stage, tag, stage["step"])
            and estimator["model"].get("config") == observed["model_config"], f"invalid graph evidence: {ident}")
    unit = estimator["ledger_semantics"]["stage_flops_per_padded_position"]
    model = estimator["model"]
    sequence, width = (model["config"][key] for key in ("sequence_len", "n_embd"))
    weights = model["official_matmul_parameters"]
    windows = model["windows_left_distance"]
    require(all(count(n) and n > 0 for n in (sequence, width, weights)) and windows
            and all(type(w) is int and w >= -1 for w in windows), f"invalid recorded model geometry: {ident}")
    graph_rate = 6 * weights + 12 * width * sum(sequence if w < 0 else min(sequence, _window_key_limit(w, sequence))
                                             for w in windows)
    train = estimator["counts"]["train"]
    require(number(unit) and unit == graph_rate and estimator["runtime"]["length"] * unit == train["official_estimate_flops"]
            and train.get("reconciled_within_tolerance") is True and train.get("unreconciled_flops") == 0,
            f"invalid independently observed estimator: {ident}")
    if stage["stage"] != "rl":
        layout = observed["layout"]
        if layout is None:
            return None
        tokens = stage["step"] * math.prod(layout[k] for k in ("world_size", "microbatch_size", "accumulation", "sequence_len"))
        require(stage["flops"] == float(tokens * graph_rate), f"declared training FLOPs differ from charged positions × estimator: {ident}")
        return {"flops": tokens * graph_rate, "padded_positions": tokens, "flops_per_padded_position": graph_rate}
    if not descriptor.get("rl_accounting"):
        return None
    from .rl_accounting import verify_lineage

    require(parent is not None and parent_meta is not None, "fixed RL accounting needs the pinned parent checkpoint and metadata")
    slot = descriptor["rl_accounting"]
    manifest = base / slot["manifest"]
    manifest_sha = slot.get("manifest_sha256")
    require(digest(manifest_sha), "manifest requires a SHA-256 pin")
    proof = verify_lineage(manifest, manifest_sha256=manifest_sha, source_revision=revision, checkpoint_id=ident,
                           metadata_sha256=observed["metadata_sha256"], metadata=meta,
                           parent_checkpoint_id=parent["checkpoint_id"], parent_metadata_sha256=parent["metadata_sha256"],
                           parent_metadata=parent_meta, model=model, world_size=(observed["layout"] or {}).get("world_size"))
    require(proof.get("scope") == "observed_fixed_rl_full_stream" and proof.get("status") == "ok"
            and proof.get("flops_per_padded_position") == unit and proof.get("stock_stage_flops") == stage["flops"]
            and proof.get("tokenizer_sha256") == seal["tokenizer_sha256"],
            f"full-stream RL accounting does not reconcile with the observed graph: {ident}")
    return proof


def _verify_tagged_runner(revision, expected, *, root=None):
    require(_git_commit(revision), "expected a pinned runner commit")
    root = Path(__file__).resolve().parents[2] if root is None else root
    try:
        contents = subprocess.check_output(["git", "show", f"{revision}:{RUNNER_PATH}"],
                                           cwd=root, stderr=subprocess.DEVNULL,
                                           env=dict(os.environ, GIT_NO_REPLACE_OBJECTS="1"))
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"tagged revision does not contain {RUNNER_PATH}") from exc
    require(hashlib.sha256(contents).hexdigest() == expected, "packaged runner differs from the tagged revision")


def _git_commit(revision):
    return isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision) is not None


def _verify_release_source(development, release, *, root=None):
    """Require the release commit to descend from development and change only allowed release files."""
    require(_git_commit(development) and _git_commit(release), "expected exact development and release commits")
    root = Path(__file__).resolve().parents[2] if root is None else root
    options = {"cwd": root, "stderr": subprocess.DEVNULL, "env": dict(os.environ, GIT_NO_REPLACE_OBJECTS="1")}
    try:
        subprocess.check_output(["git", "merge-base", "--is-ancestor", development, release], **options)
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", "-z", "--no-renames", "--ignore-submodules=none", development, release, "--"],
            **options).decode("utf-8").split("\0")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("release commit must descend from the archived development commit") from exc
    require(all(path in _RELEASE_ONLY_PATHS or
                (path.startswith("runs/release-evidence/") and PurePosixPath(path).suffix in {".json", ".jsonl", ".log"})
                for path in changed if path), "release commit changes executable or undeclared inputs")


def _verify_release_checkout(revision):
    from .runtime import _source_gate

    root = Path(__file__).resolve().parents[2]
    _source_gate(root, revision)
    modified = subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", "configs", "pyproject.toml",
                                        "uv.lock", RUNNER_PATH], cwd=root)
    require(not modified, "release checkout has uncommitted runner, dependency or config changes")


def _release(args, *, reproduction_config=None, report_compliance=False):
    manifest_raw = args.manifest.read_bytes() if reproduction_config is None else None
    config = _json_object(manifest_raw, args.manifest) if manifest_raw is not None else reproduction_config
    identity = config.get("checkpoint_id")
    source_revision = config.get("source_revision")
    release_revision = config.get("release_revision")
    require(config.get("schema_version") == 1 and checkpoint_id(identity) and text(source_revision), "invalid release manifest")
    seal = _read_seal(args.seal)
    require(all(seal["repository_inputs"]["files"].get(f"data/val/{name}") == expected
                for name, expected in RELEASED_SHA256.items()), "released-suite pins differ from the seal")
    frozen, _ = build_partitions(args.released)
    panel = frozen["panels"]["full"]
    require(config.get("panel_sha256") == panel["panel_sha256"], "release manifest full-suite panel differs")
    chosen_rule = config.get("parity_rule")
    require(chosen_rule in {"exact_official_rows", "exact_item_outcomes"}, "preregister a release evaluation parity rule")
    root = args.package
    pins = config["files"]
    model, metadata, raw_meta = _package_checkpoint(root, identity, pins)
    metadata_digest = pins[metadata.relative_to(root).as_posix()]
    base = args.manifest.parent
    frozen_trial = _freeze(base, config, identity, metadata_digest,
                           frozen["panels"]["development"]["panel_sha256"], full_panel_sha=panel["panel_sha256"])
    try:
        package_data, data_card = _verify_package(root, (model, metadata), pins, seal)
        terminal = _package_json(raw_meta, metadata.name)
        stages, sources, totals, lineage_flops = _completed_metadata(terminal)
        _compliance(stages[-1] == identity, "packaged checkpoint is not the frozen lineage endpoint")
        data_flops = _built_sources(package_data, data_card, sources, seal["sources"], config.get("supplemental_source_pins", {}))
    except _ComplianceViolation as error:
        if not report_compliance:
            raise
        return _receipt(args, "release-audit", _COMPLIANCE_SCOPE, status="failed",
                        checkpoint_id=identity, metadata_sha256=metadata_digest,
                        source_revision=source_revision, freeze_sha256=config["freeze"]["receipt_sha256"],
                        release_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(), failed_check=str(error))
    require(_equal_number(frozen_trial.get("lineage_flops"), lineage_flops), "package ledger differs from the development freeze")
    needs_release_commit = {"package_evaluation", "fresh_reproduction", "a100_failure"} & config.keys()
    require(not needs_release_commit or release_revision is not None, "release evidence requires a pinned release commit")
    if release_revision is not None:
        _verify_release_source(source_revision, release_revision)
        _verify_tagged_runner(release_revision, pins["experiment.sh"])
    protocol = frozen_trial.get("source_and_tokenizer")
    missing = []
    lineage = None
    if "stages" in config:
        lineage, metadata_by_stage = _stage_files(base, config["stages"], terminal, package_metadata_sha256=metadata_digest)
    if lineage is None or any(stage["layout"] is None for stage in lineage):
        missing.append("frozen_stage_files_and_layout")
    charge_proofs = {}
    if lineage is not None:
        parent = parent_meta = None
        for stage, descriptor, observed, meta in zip(terminal["compute_ledger"]["stages"], config["stages"],
                                                     lineage, metadata_by_stage, strict=True):
            charge_proofs[observed["checkpoint_id"]] = _compute_proof(base, stage, descriptor, source_revision, observed,
                                                                      meta, seal, parent, parent_meta)
            parent, parent_meta = observed, meta
    cap_verified = len(charge_proofs) == len(stages) and all(value is not None for value in charge_proofs.values())
    if cap_verified:
        require(sum(proof["flops"] for proof in charge_proofs.values()) <= CAP,
                "independent charge verification exceeds the strict 3e18 FLOP cap")
    if not cap_verified:
        missing.append("independent_lineage_charge_verification")
    if "a100_failure" in config:
        require(report_compliance and frozen_trial["compliance_failure_sha256"] is None
                and not ({"package_evaluation", "runtime", "fresh_reproduction"} & config.keys()),
                "a hard A100 failure must be separate from package score and reproduction evidence")
        require(cap_verified and "frozen_stage_files_and_layout" not in missing,
                "a hard A100 failure requires independent strict-cap verification and all stage layouts")
        expected = _failure_identity(source_revision, release_revision, identity, metadata_digest,
                                     config["freeze"]["receipt_sha256"], panel["panel_sha256"], digest_json(pins),
                                     config["a100_layout"])
        observation = _a100_failure(base, expected, config["a100_failure"])
        return _receipt(args, "release-audit", _A100_FAILURE_SCOPE, status="failed", files=pins,
                        release_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(), strict_cap_verified=True,
                        stage_ids=stages, independent_compute_by_checkpoint=charge_proofs,
                        a100_failure=observation, **{k: v for k, v in expected.items() if k != "layout"})
    original_evaluation = package_evaluation = None
    package_score_comparison = None
    if "selected_evaluation" in config:
        selected_revision = config["selected_evaluation"].get("source_revision", source_revision)
        require(selected_revision in (source_revision, release_revision), "selected score does not use a verified source")
        original_evaluation, original_rows = _recorded_eval(
            base, config["selected_evaluation"], identity, identity, metadata_digest,
            panel, totals, selected_revision, seal, config["freeze"]["receipt_sha256"], protocol=protocol)
    else:
        missing.append("prepackage_official_full_evaluation")
    if "package_evaluation" in config:
        package_evaluation, package_rows = _recorded_eval(
            base, config["package_evaluation"], root / "policy", identity, metadata_digest,
            panel, totals, release_revision, seal, config["freeze"]["receipt_sha256"], data_flops, protocol=protocol)
        if original_evaluation:
            same_layout = original_evaluation["layout"] == package_evaluation["layout"]
            if same_layout:
                _score_parity(original_rows, package_rows, chosen_rule)
            package_score_comparison = {"same_layout": same_layout, "official_parity_checked": same_layout,
                                        "macro_delta": package_evaluation["macro"] - original_evaluation["macro"]}
    else:
        missing.append("package_official_full_evaluation")
    runtime = (_check_runtime(base, config.get("runtime"), package_evaluation, release_revision, identity,
                              metadata_digest, args.run_id) if package_evaluation else None)
    require(package_evaluation is not None or "runtime" not in config, "runtime receipt supplied without package evaluation")
    if runtime is None or runtime["offline"] is not True:
        missing.append("offline_package_acceptance")
    if runtime is None or runtime["status"] == "partial":
        missing.append("a100_public_workload_qualification")
    wall_time = _wall_time(base, config.get("wall_time"), source_revision, identity, metadata_digest, args.run_id)
    if wall_time is None:
        missing.append("measured_occupied_wall_time")
    reproduction = None
    if "fresh_reproduction" in config:
        fresh = config["fresh_reproduction"]
        _artifact(base, fresh, "runner_log")
        require(fresh["runner_log_sha256"] != hashlib.sha256().hexdigest() and fresh.get("source_revision") == release_revision
                and fresh.get("runner_sha256") == pins["experiment.sh"] and fresh.get("seal_sha256") == focused_lock_sha256()
                and fresh.get("fresh_cache") is True, "fresh runner receipt does not bind the frozen runner and seal")
        fresh_terminal = _artifact_object(base, fresh["stages"][-1], "metadata")
        _completed_metadata(fresh_terminal)
        old_uids = {row["uid"] for row in terminal["compute_ledger"]["stages"]}
        fresh_uids = {row["uid"] for row in fresh_terminal["compute_ledger"]["stages"]}
        require(old_uids.isdisjoint(fresh_uids), "fresh runner reuses original ledger stage IDs")
        _assert_semantic(terminal, fresh_terminal)
        fresh_stages, fresh_metadata = _stage_files(base, fresh["stages"], fresh_terminal)
        _verify_stage_observers(base, fresh["stages"], fresh_stages, fresh_metadata, release_revision)
        if lineage is not None:
            _verify_stage_observers(base, config["stages"], lineage, metadata_by_stage, source_revision)
            for original, reproduced in zip(lineage, fresh_stages):
                for key in ("model_config", "layout", "training_inputs"):
                    if original[key] is not None and reproduced[key] is not None:
                        require(original[key] == reproduced[key], f"fresh stage {key} differs: {original['checkpoint_id']}")
        if any(stage["layout"] is None for stage in fresh_stages):
            missing.append("fresh_stage_layout")
        # Hash the reproduction proof itself. The outer manifest will change
        # when it receives the evaluation receipt.
        authorized = (lineage is not None and original_evaluation is not None
                      and all(old["layout"] is not None and new["layout"] is not None
                              and (old["checkpoint_id"].startswith("rl:") or
                                   (old["training_inputs"] and new["training_inputs"]))
                              for old, new in zip(lineage, fresh_stages, strict=True)))
        reproduction_sha = digest_json({
            "freeze_sha256": config["freeze"]["receipt_sha256"],
            "compliance_failure_sha256": frozen_trial["compliance_failure_sha256"],
            "source_revision": source_revision, "release_revision": release_revision, "runner_sha256": pins["experiment.sh"],
            "runner_log_sha256": fresh["runner_log_sha256"], "seal_sha256": focused_lock_sha256(),
            "original": lineage, "fresh": fresh_stages, "parity_rule": chosen_rule,
            "selected_launch_sha256": original_evaluation["launch_sha256"],
        }) if authorized else None
        evaluation = None
        score_parity_missing_reason = None
        if "evaluation" in fresh:
            require(reproduction_sha is not None, "fresh score lacks a verified original and fresh lineage/layout authorization")
            evaluation, rows = _recorded_eval(
                base, fresh["evaluation"], identity, identity, fresh_stages[-1]["metadata_sha256"],
                panel, totals, release_revision, seal, config["freeze"]["receipt_sha256"],
                reproduction_sha=reproduction_sha, protocol=protocol)
            if original_evaluation:
                require(evaluation["layout"] == original_evaluation["layout"]
                        and evaluation["editable_model_sha256"] == original_evaluation["editable_model_sha256"],
                        "fresh evaluator layout or editable model source differs")
                _score_parity(original_rows, rows, chosen_rule)
        else:
            missing.append("fresh_official_full_evaluation")
            if fresh_stages[-1]["metadata_sha256"] != metadata_digest:
                score_parity_missing_reason = "fresh metadata differs from the frozen checkpoint; no authorized reproduction scorer receipt"
        reproduction = {"stages": fresh_stages, "semantic_ledger_matches": True,
                        "authorization_sha256": reproduction_sha,
                        "runner_log_sha256": fresh["runner_log_sha256"], "evaluation": evaluation,
                        "score_parity_missing_reason": score_parity_missing_reason,
                        "official_parity_checked": bool(evaluation and original_evaluation)}
    else:
        missing.append("fresh_runner_reproduction")
    runtime_failure = runtime is not None and runtime["status"] == "failed"
    return _receipt(args, "release-audit", _COMPLIANCE_SCOPE if runtime_failure else "derived_from_pinned_files_and_independent_receipts",
                    status="failed" if runtime_failure else "partial" if missing else "ok",
                    **({"failed_check": "offline A100 public workload did not finish in under two hours"} if runtime_failure else {}),
                    source_revision=source_revision, release_revision=release_revision, freeze_sha256=config["freeze"]["receipt_sha256"],
                    checkpoint_id=identity, metadata_sha256=metadata_digest,
                    panel_sha256=panel["panel_sha256"], files=pins, lineage_flops=lineage_flops, data_flops=data_flops,
                    compute_by_stage=totals, stage_ids=stages, lineage=lineage, parity_rule=chosen_rule,
                    independent_compute_by_checkpoint=charge_proofs, strict_cap_verified=cap_verified,
                    stage_ledger=_semantic(terminal["compute_ledger"]["stages"]), selected_evaluation=original_evaluation,
                    package_evaluation=package_evaluation, package_score_comparison=package_score_comparison,
                    runtime=runtime, wall_time=wall_time,
                    reproduced=reproduction, missing_evidence=missing)


def _authorize_reproduction(args, revision, snapshot, layout, official_sources):
    manifest = args.reproduction_manifest.resolve()
    slot = {"manifest": manifest, "manifest_sha256": args.reproduction_manifest_sha256}
    config = _artifact_object(Path(), slot, "manifest")
    require(config.get("release_revision") == revision and config["freeze"]["receipt_sha256"] == args.freeze_sha256
            and config["checkpoint_id"] == args.model and "fresh_reproduction" in config,
            "reproduction manifest does not bind the frozen winner and source")
    base = manifest.parent
    require((base / config["freeze"]["receipt"]).resolve() == args.freeze.resolve(),
            "reproduction manifest and launch name different freeze receipts")
    _verify_release_checkout(revision)
    fresh = config["fresh_reproduction"]
    require("evaluation" not in fresh, "authorize from the preregistered reproduction manifest, before its evaluation")
    terminal = fresh["stages"][-1]
    require(all((base / terminal[key]).resolve() == Path(snapshot[key]["path"]) for key in ("checkpoint", "metadata"))
            and terminal["metadata_sha256"] == snapshot["metadata"]["sha256"],
            "resolved evaluation files differ from the authorized fresh checkpoint")
    seal = _read_seal(args.reproduction_seal)
    require(snapshot["tokenizer"]["sha256"] == seal["tokenizer_sha256"]
            and snapshot["token_bytes"]["sha256"] == seal["token_bytes_sha256"],
            "fresh evaluation tokenizer or token-byte map differs from the release seal")
    # Authorize the scorer from reproduction evidence; package runtime is checked separately.
    inputs = {k: value for k, value in config.items() if k not in {"package_evaluation", "runtime", "wall_time"}}
    report = _release(SimpleNamespace(manifest=manifest, package=args.reproduction_package, seal=args.reproduction_seal,
                                      released=args.released, run_id=args.run_id), reproduction_config=inputs)
    proof = report["reproduced"]["authorization_sha256"]
    require(digest(proof) and report["selected_evaluation"]["layout"] == layout
            and report["selected_evaluation"]["editable_model_sha256"] == official_sources["nanochat/gpt.py"]
            and report["selected_evaluation"]["scorer_sources_sha256"] == digest_json(official_sources),
            "fresh reproduction requires verified lineage, training layout/inputs and the original evaluator layout/source")
    return proof


def _release_command(args):
    return _release(args, report_compliance=True)


def register(subparsers):
    release = subparsers.add_parser("release-audit", help="verify one-policy package, semantic replay and recorded release checks")
    release.add_argument("--package", type=Path, required=True)
    release.add_argument("--manifest", type=Path, required=True)
    release.add_argument("--seal", type=Path, default=Path("configs/data/focused.lock.json"))
    release.add_argument("--released", type=Path, default=Path("data/val"))
    release.set_defaults(handler=_release_command)
