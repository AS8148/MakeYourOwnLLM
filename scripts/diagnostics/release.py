"""Validate a one-policy package and receipts from independently executed release steps."""

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
from types import SimpleNamespace

from .decision import (
    CAP, RELEASED_SHA256, _FILE_IDENTITY_FIELDS, _artifact, _artifact_bytes, _artifact_object, _check_suite, _decode, _equal_number,
    _launch_binding, _layout, _receipt, build_partitions, checkpoint_id, count, digest, digest_json, macro,
    number, read_official_rows, require, sha256, text, validate_official,
)

SEAL_SHA256 = "ad36aaa6bb6838c116a86b54971cf92c6a1de354fc0dce4e17212213521e9dba"
TOP_FILES = {"submission.json", "data_manifest.json", "data_card.json", "experiment.sh"}
TOKENIZER = {"tokenizer.pkl": "tokenizer_sha256", "token_bytes.pt": "token_bytes_sha256"}
RUNNER_PATH = "runs/experiment.sh"
STAGES = {"base_train": "base", "sft": "sft", "rl": "rl"}
STAGE_SOURCES = {"base": "pretrain", "sft": "sft", "rl": "rl"}
_COMPLIANCE_SCOPE = "verified_pinned_release_compliance_violation"


class _ComplianceViolation(ValueError):
    """An observed violation in a package, not a missing or invalid evidence pin."""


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
    require(hashlib.sha256(raw).hexdigest() == SEAL_SHA256, "focused lock differs from the plan")
    return _json_object(raw, path)


def _package_json(raw, name):
    try:
        return _json_object(raw, name)
    except ValueError as exc:
        raise _ComplianceViolation(f"invalid package JSON: {name}: {exc}") from exc


def _package_checkpoint(root, identity, pins):
    step = int(identity.rsplit(":", 1)[1])
    require(root.is_dir() and not root.is_symlink(), "package must be a directory, not a symlink")
    paths = tuple(_package_path(root, f"policy/{stem}_{step:06d}.{suffix}")
                  for stem, suffix in (("model", "pt"), ("meta", "json")))
    model, metadata = paths
    for path in paths:
        name = path.relative_to(root).as_posix()
        require(path.is_file() and digest(pins.get(name)), f"package digest mismatch: {name}")
    model_name, meta_name = (path.relative_to(root).as_posix() for path in paths)
    require(sha256(model) == pins[model_name], f"package digest mismatch: {model_name}")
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
    checkpoint_names = {path.relative_to(root).as_posix() for path in checkpoint_paths}
    wanted = TOP_FILES | checkpoint_names | {f"policy/tokenizer/{name}" for name in TOKENIZER}
    require(set(pins) == wanted and all(digest(v) for v in pins.values()), "expect exact package-file SHA-256 pins")
    # Compare complete directory inventories; reject hidden extras, additional weights and symlinks.
    _compliance({p.name for p in root.iterdir()} == TOP_FILES | {"policy"}, "unexpected or missing top-level package entry")
    _compliance({p.name for p in model.parent.iterdir()} == {model.name, metadata.name, "tokenizer"},
                "unexpected or missing policy entry")
    tokenizer = _package_path(root, "policy/tokenizer")
    _compliance(tokenizer.is_dir() and {p.name for p in tokenizer.iterdir()} == TOKENIZER.keys(),
                "unexpected or missing tokenizer entry")
    documents = {}
    for name in sorted(wanted - checkpoint_names):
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
    totals = dict(pretrain_flops=0.0, sft_flops=0.0, rl_flops=0.0)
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
        require(number(data_flops) and data_flops == source["spec"].get("data_flops", 0.0), f"invalid data FLOPs: {key}")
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


def _stage_files(base, entries, terminal, selected, *, package_terminal=False, weight_pins=None):
    identities, _, _, _ = _completed_metadata(terminal)
    require([item.get("checkpoint_id") for item in entries] == identities, "stage receipts do not cover the ordered lineage")
    stages = terminal["compute_ledger"]["stages"]
    results, saved_metadata = [], []
    for index, row in enumerate(entries):
        ident = identities[index]
        step = int(ident.rsplit(":", 1)[1])
        terminal_stage = index == len(entries) - 1
        if terminal_stage and package_terminal:
            model, metadata = selected
            require(row.get("checkpoint_sha256") == model and row.get("metadata_sha256") == metadata,
                    "terminal stage file pins differ from the bundled checkpoint")
            meta = terminal
        else:
            model_path = _artifact(base, row, "checkpoint", weight_pins=weight_pins)
            meta_path = base / row["metadata"]
            require(model_path.name == f"model_{step:06d}.pt" and meta_path.name == f"meta_{step:06d}.json"
                    and model_path.resolve().parent == meta_path.resolve().parent, f"stage checkpoint filename mismatch: {ident}")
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
        results.append({"checkpoint_id": ident, "checkpoint_sha256": row["checkpoint_sha256"],
                        "metadata_sha256": row["metadata_sha256"], "model_config": meta["model_config"], "layout": layout,
                        "training_inputs": {k: v for k, v in inputs.items() if k != "run"} if inputs is not None else None})
        saved_metadata.append(meta)
    return results, saved_metadata


def _recorded_eval(base, entry, model, ident, checkpoint_sha256, metadata_sha256, panel,
                   totals, revision, seal, freeze_sha, data_flops=None, *, reproduction_sha=None):
    require(entry.get("checkpoint_sha256") == checkpoint_sha256, "official evaluation checkpoint hash mismatch")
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
              "stdout_sha256": launch["stdout_sha256"], "evaluation_seconds_rounded": None,
              "process_elapsed_seconds": launch.get("process_elapsed_seconds")}
    stdout_entry = entry if entry.get("stdout") is not None else launch
    require(stdout_entry.get("stdout_sha256") == launch["stdout_sha256"], "stdout does not match the evaluator launch")
    stdout = _artifact_bytes(base, stdout_entry, "stdout").decode("utf-8")
    matches = re.findall(r"^Evaluation time: (\d+)s\s*$", stdout, re.M)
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


def _wall_time(base, slot, revision, checkpoint_sha, run_id):
    if slot is None:
        return None
    record = _artifact_object(base, slot, "receipt")
    require(record.get("source_revision") == revision and record.get("checkpoint_sha256") == checkpoint_sha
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


def _check_runtime(base, config, package_eval, revision, checkpoint_sha, run_id):
    if config is None:
        return {"status": "not_observed", "offline": None, "a100_qualification": None}
    record = _artifact_object(base, config, "receipt")
    require(record.get("source_revision") == revision and record.get("checkpoint_sha256") == checkpoint_sha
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
    on_a100 = re.search(r"\bA100\b.*\b80\s*GB\b", package_eval["layout"]["device"], re.I) is not None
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
    if (on_a100 and package_eval["layout"]["world_size"] == 1 and offline and elapsed is not None
            and process_elapsed is not None and peak and capacity):
        qualification = {"public_workload_under_two_hours": process_elapsed < 7200,
                         "public_workload_memory_headroom_bytes": capacity - peak, "hidden_workload_timing": None}
    status = "partial" if qualification is None else "ok" if qualification["public_workload_under_two_hours"] else "failed"
    return {"status": status, "offline": offline, "layout": package_eval["layout"], "peak_reserved_bytes": peak,
            "device_memory_bytes": capacity, "process_elapsed_seconds": process_elapsed,
            "a100_qualification": qualification, "receipt_sha256": config["receipt_sha256"]}


def _freeze(base, config, identity, checkpoint_sha, metadata_sha, development):
    slot = config["freeze"]
    freeze = _artifact_object(base, slot, "receipt")
    require(freeze.get("schema_version") == 1 and freeze.get("tool") == "after-round"
            and freeze.get("status") in ("ok", "partial") and freeze.get("source_revision") == config["source_revision"]
            and freeze.get("panel_sha256") == development and checkpoint_id(freeze.get("selected_checkpoint")),
            "invalid frozen development selection")
    winner = freeze["selected_checkpoint"]
    failure_sha = None
    if identity != winner:
        require(identity == freeze.get("compliance_fallback_checkpoint"),
                "package does not contain the frozen development winner")
        require("compliance_failure" in config, "frozen fallback requires the winner's pinned failed release audit")
        failure = _artifact_object(base, config["compliance_failure"], "receipt")
        winner_rows = [row for row in freeze["trials"] if row["checkpoint_id"] == winner]
        require(failure.get("schema_version") == 1 and failure.get("tool") == "release-audit"
                and failure.get("status") == "failed" and failure.get("scope") == _COMPLIANCE_SCOPE
                and text(failure.get("failed_check"))
                and failure.get("source_revision") == config["source_revision"] and failure.get("checkpoint_id") == winner
                and len(winner_rows) == 1 and failure.get("checkpoint_sha256") == winner_rows[0]["checkpoint_sha256"]
                and failure.get("metadata_sha256") == winner_rows[0]["checkpoint_metadata_sha256"]
                and failure.get("freeze_sha256") == slot["receipt_sha256"], "fallback lacks a bound, failed winner compliance receipt")
        failure_sha = config["compliance_failure"]["receipt_sha256"]
    entries = [row for row in freeze["trials"] if row["checkpoint_id"] == identity]
    require(identity in freeze["eligible_order"] and len(entries) == 1 and entries[0].get("eligible") is True
            and entries[0]["checkpoint_sha256"] == checkpoint_sha
            and entries[0]["checkpoint_metadata_sha256"] == metadata_sha,
            "package checkpoint or metadata hash differs from the frozen choice")
    return dict(entries[0], compliance_failure_sha256=failure_sha)


def _generation_flops(model, group):
    prompt, samples, steps = (group[k] for k in ("prompt_tokens", "samples", "decode_steps"))
    width = model["config"]["n_embd"]
    projections = 2 * model["official_matmul_parameters"]
    windows = model["windows_left_distance"]
    require(all(count(n) for n in (prompt, samples, steps, width, projections))
            and prompt > 0 and samples == 16 and steps <= 256 and width > 0 and projections > 0
            and windows and all(count(w) for w in windows), "invalid official generation geometry")
    pairs = 0
    for window in windows:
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
            and checkpoint.get("model_sha256") == observed["checkpoint_sha256"]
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
    graph_rate = 6 * weights + 12 * width * sum(sequence if w < 0 else min(sequence, w) for w in windows)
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

    require(parent is not None and parent_meta is not None, "fixed RL accounting needs the actual pinned parent metadata and weights")
    slot = descriptor["rl_accounting"]
    manifest = base / slot["manifest"]
    manifest_sha = slot.get("manifest_sha256")
    require(digest(manifest_sha), "manifest requires a SHA-256 pin")
    proof = verify_lineage(manifest, manifest_sha256=manifest_sha, source_revision=revision, checkpoint_id=ident,
                           checkpoint_sha256=observed["checkpoint_sha256"], metadata_sha256=observed["metadata_sha256"], metadata=meta,
                           parent_checkpoint_sha256=parent["checkpoint_sha256"], parent_metadata_sha256=parent["metadata_sha256"],
                           parent_metadata=parent_meta, model=model, world_size=(observed["layout"] or {}).get("world_size"))
    require(proof.get("scope") == "observed_fixed_rl_full_stream" and proof.get("status") == "ok"
            and proof.get("flops_per_padded_position") == unit and proof.get("stock_stage_flops") == stage["flops"]
            and proof.get("tokenizer_sha256") == seal["tokenizer_sha256"],
            f"full-stream RL accounting does not reconcile with the observed graph: {ident}")
    return proof


def _verify_tagged_runner(revision, expected):
    require(re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision) is not None, "expected a pinned runner commit")
    try:
        contents = subprocess.check_output(["git", "show", f"{revision}:{RUNNER_PATH}"],
                                           cwd=Path(__file__).resolve().parents[2], stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"tagged revision does not contain {RUNNER_PATH}") from exc
    require(hashlib.sha256(contents).hexdigest() == expected, "packaged runner differs from the tagged revision")


def _release(args, *, reproduction_config=None, report_compliance=False, weight_pins=None):
    manifest_raw = args.manifest.read_bytes() if reproduction_config is None else None
    config = _json_object(manifest_raw, args.manifest) if manifest_raw is not None else reproduction_config
    identity = config.get("checkpoint_id")
    source_revision = config.get("source_revision")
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
    model_digest = pins[model.relative_to(root).as_posix()]
    metadata_digest = pins[metadata.relative_to(root).as_posix()]
    base = args.manifest.parent
    frozen_trial = _freeze(base, config, identity, model_digest, metadata_digest, frozen["panels"]["development"]["panel_sha256"])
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
                        checkpoint_id=identity, checkpoint_sha256=model_digest, metadata_sha256=metadata_digest,
                        source_revision=source_revision, freeze_sha256=config["freeze"]["receipt_sha256"],
                        release_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(), failed_check=str(error))
    require(_equal_number(frozen_trial.get("lineage_flops"), lineage_flops), "package ledger differs from the development freeze")
    missing = []
    lineage = None
    if "stages" in config:
        lineage, metadata_by_stage = _stage_files(base, config["stages"], terminal, (model_digest, metadata_digest), package_terminal=True)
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
    original_evaluation = package_evaluation = None
    package_score_comparison = None
    if "selected_evaluation" in config:
        original_evaluation, original_rows = _recorded_eval(
            base, config["selected_evaluation"], identity, identity, model_digest, metadata_digest,
            panel, totals, source_revision, seal, config["freeze"]["receipt_sha256"])
    else:
        missing.append("prepackage_official_full_evaluation")
    if "package_evaluation" in config:
        package_evaluation, package_rows = _recorded_eval(
            base, config["package_evaluation"], root / "policy", identity, model_digest, metadata_digest,
            panel, totals, source_revision, seal, config["freeze"]["receipt_sha256"], data_flops)
        if original_evaluation:
            same_layout = original_evaluation["layout"] == package_evaluation["layout"]
            if same_layout:
                _score_parity(original_rows, package_rows, chosen_rule)
            package_score_comparison = {"same_layout": same_layout, "official_parity_checked": same_layout,
                                        "macro_delta": package_evaluation["macro"] - original_evaluation["macro"]}
    else:
        missing.append("package_official_full_evaluation")
    runtime = _check_runtime(base, config.get("runtime"), package_evaluation, source_revision, model_digest, args.run_id) if package_evaluation else None
    require(package_evaluation is not None or "runtime" not in config, "runtime receipt supplied without package evaluation")
    if runtime is None or runtime["offline"] is not True:
        missing.append("offline_package_acceptance")
    if runtime is None or runtime["status"] == "partial":
        missing.append("a100_public_workload_qualification")
    wall_time = _wall_time(base, config.get("wall_time"), source_revision, model_digest, args.run_id)
    if wall_time is None:
        missing.append("measured_occupied_wall_time")
    reproduction = None
    if "fresh_reproduction" in config:
        fresh = config["fresh_reproduction"]
        _artifact(base, fresh, "runner_log")
        require(fresh["runner_log_sha256"] != hashlib.sha256().hexdigest() and fresh.get("source_revision") == source_revision
                and fresh.get("runner_sha256") == pins["experiment.sh"] and fresh.get("seal_sha256") == SEAL_SHA256
                and fresh.get("fresh_cache") is True, "fresh runner receipt does not bind the frozen runner and seal")
        fresh_terminal = _artifact_object(base, fresh["stages"][-1], "metadata")
        _completed_metadata(fresh_terminal)
        old_uids = {row["uid"] for row in terminal["compute_ledger"]["stages"]}
        fresh_uids = {row["uid"] for row in fresh_terminal["compute_ledger"]["stages"]}
        require(old_uids.isdisjoint(fresh_uids), "fresh runner reuses original ledger stage IDs")
        _assert_semantic(terminal, fresh_terminal)
        fresh_stages, _ = _stage_files(base, fresh["stages"], fresh_terminal, None, weight_pins=weight_pins)
        if lineage is not None:
            for original, reproduced in zip(lineage, fresh_stages):
                for key in ("model_config", "layout", "training_inputs"):
                    if original[key] is not None and reproduced[key] is not None:
                        require(original[key] == reproduced[key], f"fresh stage {key} differs: {original['checkpoint_id']}")
        if any(stage["layout"] is None for stage in fresh_stages):
            missing.append("fresh_stage_layout")
        fresh_sha = fresh_stages[-1]["checkpoint_sha256"]
        # Bind the scoring authorization to the exact proof rather than to the
        # mutable outer manifest, which acquires the evaluation receipt later.
        authorized = (lineage is not None and original_evaluation is not None
                      and all(old["layout"] is not None and new["layout"] is not None
                              and (old["checkpoint_id"].startswith("rl:") or
                                   (old["training_inputs"] and new["training_inputs"]))
                              for old, new in zip(lineage, fresh_stages, strict=True)))
        if authorized:
            _verify_tagged_runner(source_revision, pins["experiment.sh"])
        reproduction_sha = digest_json({
            "freeze_sha256": config["freeze"]["receipt_sha256"],
            "compliance_failure_sha256": frozen_trial["compliance_failure_sha256"],
            "source_revision": source_revision, "runner_sha256": pins["experiment.sh"],
            "runner_log_sha256": fresh["runner_log_sha256"], "seal_sha256": SEAL_SHA256,
            "original": lineage, "fresh": fresh_stages, "parity_rule": chosen_rule,
            "selected_launch_sha256": original_evaluation["launch_sha256"],
        }) if authorized else None
        evaluation = None
        score_parity_missing_reason = None
        if "evaluation" in fresh:
            require(reproduction_sha is not None, "fresh score lacks a verified original and fresh lineage/layout authorization")
            evaluation, rows = _recorded_eval(
                base, fresh["evaluation"], identity, identity, fresh_sha, fresh_stages[-1]["metadata_sha256"],
                panel, totals, source_revision, seal, config["freeze"]["receipt_sha256"], reproduction_sha=reproduction_sha)
            if original_evaluation:
                require(evaluation["layout"] == original_evaluation["layout"]
                        and evaluation["editable_model_sha256"] == original_evaluation["editable_model_sha256"],
                        "fresh evaluator layout or editable model source differs")
                _score_parity(original_rows, rows, chosen_rule)
        else:
            missing.append("fresh_official_full_evaluation")
            if (fresh_sha, fresh_stages[-1]["metadata_sha256"]) != (model_digest, metadata_digest):
                score_parity_missing_reason = "fresh identity differs from the frozen weight/metadata pair; no authorized reproduction scorer receipt"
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
                    source_revision=source_revision, freeze_sha256=config["freeze"]["receipt_sha256"],
                    checkpoint_id=identity, checkpoint_sha256=model_digest, metadata_sha256=metadata_digest,
                    panel_sha256=panel["panel_sha256"], files=pins, lineage_flops=lineage_flops, data_flops=data_flops,
                    compute_by_stage=totals, stage_ids=stages, lineage=lineage, parity_rule=chosen_rule,
                    independent_compute_by_checkpoint=charge_proofs, strict_cap_verified=cap_verified,
                    stage_ledger=_semantic(terminal["compute_ledger"]["stages"]), selected_evaluation=original_evaluation,
                    package_evaluation=package_evaluation, package_score_comparison=package_score_comparison,
                    runtime=runtime, wall_time=wall_time,
                    reproduced=reproduction, missing_evidence=missing)


def _authorize_reproduction(args, revision, snapshot, layout, editable_model_sha256):
    manifest = args.reproduction_manifest.resolve()
    slot = {"manifest": manifest, "manifest_sha256": args.reproduction_manifest_sha256}
    config = _artifact_object(Path(), slot, "manifest")
    require(config.get("source_revision") == revision and config["freeze"]["receipt_sha256"] == args.freeze_sha256
            and config["checkpoint_id"] == args.model and "fresh_reproduction" in config,
            "reproduction manifest does not bind the frozen winner and source")
    base = manifest.parent
    require((base / config["freeze"]["receipt"]).resolve() == args.freeze.resolve(),
            "reproduction manifest and launch name different freeze receipts")
    fresh = config["fresh_reproduction"]
    require("evaluation" not in fresh, "authorize from the preregistered reproduction manifest, before its evaluation")
    terminal = fresh["stages"][-1]
    for key in ("checkpoint", "metadata"):
        require((base / terminal[key]).resolve() == Path(snapshot[key]["path"])
                and terminal[f"{key}_sha256"] == snapshot[key]["sha256"],
                "resolved evaluation files differ from the authorized fresh checkpoint")
    seal = _read_seal(args.reproduction_seal)
    require(snapshot["tokenizer"]["sha256"] == seal["tokenizer_sha256"]
            and snapshot["token_bytes"]["sha256"] == seal["token_bytes_sha256"],
            "fresh evaluation tokenizer or token-byte map differs from the release seal")
    # Package-runtime evidence is not part of authorizing a fresh scorer launch.
    inputs = {k: value for k, value in config.items() if k not in {"package_evaluation", "runtime", "wall_time"}}
    # Within this prelaunch check, the terminal weights already have a verified
    # snapshot. Earlier stages and the separate postlaunch snapshot still hash.
    weights = snapshot["checkpoint"]
    weight_pins = {(Path(weights["path"]), weights["sha256"]): tuple(weights[k] for k in _FILE_IDENTITY_FIELDS)}
    report = _release(SimpleNamespace(manifest=manifest, package=args.reproduction_package, seal=args.reproduction_seal,
                                      released=args.released, run_id=args.run_id), reproduction_config=inputs,
                      weight_pins=weight_pins)
    proof = report["reproduced"]["authorization_sha256"]
    require(digest(proof) and report["selected_evaluation"]["layout"] == layout
            and report["selected_evaluation"]["editable_model_sha256"] == editable_model_sha256,
            "fresh reproduction requires verified lineage, training layout/inputs and the original evaluator layout/model source")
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
