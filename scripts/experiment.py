"""Resolve or explicitly launch one preregistered focused experiment action."""

import argparse
from contextlib import redirect_stdout, suppress
from dataclasses import asdict
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from scripts.diagnostics import decision, rl_accounting
from scripts.diagnostics.decision import require, sha256
from scripts.diagnostics.release import SEAL_SHA256
from scripts.diagnostics.runtime import source_revision

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path("configs/data/focused.lock.json")
DATA = Path("configs/data/focused.json")
MIXTURE = Path("configs/mixtures/focused.json")
RELEASED = Path("data/val")
CAP = decision.CAP
CANDIDATES = {
    "C0": {"depth": 12, "aspect_ratio": 64},
    "C1": {"depth": 16, "aspect_ratio": 40},
    "C2": {"depth": 8, "aspect_ratio": 112},
    "C3": {"depth": 12, "aspect_ratio": 64, "n_kv_head": 2},
    "C4": {"depth": 12, "aspect_ratio": 64, "mlp_type": "swiglu"},
    "C5": {"depth": 12, "aspect_ratio": 64, "shared_depth": True},
    "C6": {"depth": 12, "aspect_ratio": 64, "mid_depth_read": True},
    "C7": {"depth": 12, "aspect_ratio": 64, "n_kv_head": 2, "mlp_type": "swiglu"},
    "C8": {"depth": 10, "aspect_ratio": 64},
    "C9": {"depth": 12, "aspect_ratio": 64, "full_depth_cycle": True},
    "C10": {"depth": 12, "aspect_ratio": 64, "window_pattern": "SSSL"},
    "C11": {"depth": 12, "aspect_ratio": 64, "laplacian_heads": 3},
}
STAGES = rl_accounting.CHECKPOINT_DIRS
DEFAULT_MODEL_CONTEXT = 1024
PT_TOKENS_PER_UPDATE = 524288
PT_BATCH = PT_TOKENS_PER_UPDATE // DEFAULT_MODEL_CONTEXT
SFT_BATCH = 32
COMPLEMENT = "focused_tinygsm_complement_v9"
COVERAGE_WEIGHT = "0.0047651042242467939"
DISTRIBUTED = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
SOURCE_PATHS = ("scripts", "nanochat", "tasks", "solvers", "catalog_pt_code_election.py")
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
COMMON = ("schema_version", "run_id", "action", "cache_dir", "evidence_dir", "lock_sha256")
LINEAGE = ("candidate", "seed", "layout", "lineage_cap_flops")
CHECKPOINT_BINDING = ("checkpoint_id", "checkpoint_sha256", "metadata_sha256")
ACTION_FIELDS = {
    "prepare": (("workers", "prepare_rl"), ()),
    "train": ((*LINEAGE, "pt", "sft"), ("reference_checkpoint_id", "selection_bound", "model_context", "verification_launcher")),
    "sft": ((*LINEAGE, "parent", "sft", "reference_checkpoint_id"), ("selection_bound", "model_context")),
    "evaluate": (("layout", "checkpoint", "development"),
                 ("reference_checkpoint_id", "strata_prerun", "strata_preruns", "development_launcher")),
    "rl": ((*LINEAGE, "parent", "rl", "reference_checkpoint_id"), ("model_context",)),
}
APPROVAL_CHECKS = {
    "prepare": {"fresh_cache_and_storage"},
    "train": {"legal_inputs", "D01_selected_path_and_runtime", "D02_endpoint_exposure", "D03_measured_systems", "D04_replay_layout", "immutable_inputs", "occupied_time_and_release_reserve"},
    "sft": {"legal_inputs", "D01_selected_path_and_runtime", "D02_endpoint_exposure", "D03_measured_systems", "D04_replay_layout", "immutable_inputs", "occupied_time_and_release_reserve"},
    "evaluate": {"development_only_before_freeze", "checkpoint_and_reference_preregistered", "immutable_inputs", "external_offline_isolation"},
    "rl": {"legal_inputs", "D01_selected_path_and_runtime", "D06_usable_credit", "immutable_inputs", "occupied_time_and_release_reserve", "external_offline_isolation"},
}
APPROVAL_SCOPE = "operator_attested_independent_launch_review"
DEVELOPMENT_EXPLORATION_SCOPE = "operator_attested_independent_development_exploration"
DEVELOPMENT_EXPLORATION_CHECKS = (
    (APPROVAL_CHECKS["train"] - {"occupied_time_and_release_reserve"}) | {"occupied_local_time"}
)


def _fields(value, required, optional=()):
    require(isinstance(value, dict), f"expected an object with {', '.join(required)}")
    missing, extra = set(required) - value.keys(), value.keys() - set(required) - set(optional)
    require(not (missing or extra), f"missing fields {sorted(missing)}; unknown fields {sorted(extra)}")
    return value


def _int(value, name, minimum=1):
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def _tag(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value), f"invalid ID/tag: {value!r}")
    return value


def _identity(value):
    require(decision.checkpoint_id(value), f"expected explicit stage:tag:step, got {value!r}")
    stage, tag, step = value.split(":")
    require(step == str(int(step)) and int(step) > 0, f"invalid checkpoint step: {value}")
    return stage, _tag(tag), int(step)


def _path(root, value):
    require(decision.text(value) and "\0" not in value, f"invalid path: {value!r}")
    path = root / value
    require(path == path.resolve(), f"path may not traverse symlinks or '..': {path}")
    return path


def _digest(path, expected):
    require(decision.digest(expected), f"missing SHA-256 pin: {path}")
    require(path == path.resolve() and path.is_file(), f"missing or unsafe file: {path}")
    require(sha256(path) == expected, f"digest mismatch: {path}")
    return expected


def _json_artifact(path, expected=None):
    """Decode the payload and hash those same bytes."""
    require(path == path.resolve() and path.is_file(), f"missing or unsafe file: {path}")
    payload = path.read_bytes()
    observed = hashlib.sha256(payload).hexdigest()
    if expected is not None:
        require(observed == expected, f"digest mismatch: {path}")
    text = payload.decode("utf-8")
    del payload
    value = decision._decode(text)
    require(isinstance(value, dict), f"{path}: expected JSON object")
    return value, observed


def _pin_path(root, slot):
    _fields(slot, ("path", "sha256"))
    path = _path(root, slot["path"])
    require(decision.digest(slot["sha256"]), f"missing SHA-256 pin: {path}")
    return path, slot["sha256"]


def _pin(root, slot):
    path, expected = _pin_path(root, slot)
    return path, _digest(path, expected)


def _read_pin(root, slot):
    path, expected = _pin_path(root, slot)
    value, _ = _json_artifact(path, expected)
    return path, expected, value


def _disjoint(a, b):
    return not a.is_relative_to(b) and not b.is_relative_to(a)


def _layout(value):
    _fields(value, ("device", "dtype", "backend", "world_size"))
    world = _int(value["world_size"], "world_size")
    device, dtype, backend = (value[k] for k in ("device", "dtype", "backend"))
    require(device in ("cpu", "cuda", "mps") and (world == 1 or device == "cuda"), "distributed execution requires CUDA")
    require(dtype in ("float32", "bfloat16") and backend in ("PyTorch SDPA", "FA3"), "unsupported dtype/backend")
    require(backend != "FA3" or (device, dtype) == ("cuda", "bfloat16"), "FA3 requires CUDA BF16")
    return value


def _command(module, *args, world=1, **flags):
    result = [sys.executable, "-B", "-m"]
    if world > 1:
        result += ["torch.distributed.run", "--standalone", f"--nproc-per-node={world}", "--module"]
    result += [module, *(str(a) for a in args)]
    for name, value in flags.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            result.append(flag)
        elif value is not False and value is not None:
            result.extend((flag, str(value)))
    return result


def _diagnostic(plan, command, *, output=None, world=1, **flags):
    args = ["--run-id", plan["run_id"]]
    if output is not None:
        args.extend(("--output", output))
    return _command("scripts.diagnostics", *args, command, world=world, **flags)


def _recipe(root, expected):
    require(expected == SEAL_SHA256, "run must use the active focused recipe lock")
    lock, _ = _json_artifact(root / LOCK, SEAL_SHA256)
    for name, pin in lock["repository_inputs"]["files"].items():
        _digest(root / name, pin)
    _digest(root / MIXTURE, lock["pretrain_mixture_sha256"])
    return lock


def _recipe_command(evidence):
    return _command("scripts.data_audit", "recipe", config=DATA, release_lock=LOCK,
                    pretrain_mixture=MIXTURE, verify_exposure=True, output=evidence / "recipe.json")


@cache
def _model(candidate, model_context=DEFAULT_MODEL_CONTEXT):
    # Planning must not initialize CUDA's optional kernel downloader or materialize weights.
    with patch.dict(os.environ, OFFLINE | {"CUDA_VISIBLE_DEVICES": ""}), redirect_stdout(sys.stderr):
        import torch
        from nanochat.gpt import GPT, build_model_config, build_scaling_reference_config, model_architecture_argv

        spec = {"head_dim": 128, "max_seq_len": model_context, "window_pattern": "L"} | CANDIDATES[candidate]
        config = build_model_config(**spec)
        reference_config = build_scaling_reference_config(config, aspect_ratio=spec["aspect_ratio"])
        with torch.device("meta"):
            model = GPT(config)
            reference = model if config == reference_config else GPT(reference_config)
        counts = model.num_scaling_params()
        reference_counts = reference.num_scaling_params()
        scaling, ref = (c["transformer_matrices"] + c["lm_head"] for c in (counts, reference_counts))
        flops = _int(model.estimate_flops(), "model FLOPs per position")
    argv = model_architecture_argv(**spec)
    for name, value in {
        "aspect-ratio": spec["aspect_ratio"], "head-dim": spec["head_dim"], "max-seq-len": config.sequence_len,
        "window-pattern": config.window_pattern, "n-kv-head": config.n_kv_head, "mlp-type": config.mlp_type,
    }.items():
        if f"--{name}" not in argv:
            argv.extend((f"--{name}", str(value)))
    return asdict(config), flops, argv, 0.28 * (scaling / ref)


def _sft_recipe(options, lock):
    recipe = options["recipe"]
    v9 = lock["sft_mixture"]["spec"]
    parts = v9.split(",")
    names = [part.split(":", 1)[0] for part in parts]
    require(recipe in ("v9", "coverage", "repeat", "expansion", "locked-aliases"), f"unknown SFT recipe: {recipe!r}")
    require(("complement_train_count" in options) == (recipe == "expansion"), "complement_train_count is expansion-only")
    require(("mixture" in options) == (recipe == "locked-aliases"), "mixture is only allowed for the locked-aliases treatment")
    if recipe == "locked-aliases":
        mixture = options["mixture"]
        require(decision.text(mixture), "locked-aliases requires an inline mixture")
        names = []
        for entry in mixture.split(","):
            name, sep, weight = entry.strip().partition(":")
            require(name in lock["sources"]["sft"], f"SFT alias is not in the active lock: {name!r}")
            amount = float(weight) if sep else 1.0
            require(math.isfinite(amount) and amount > 0, "SFT weights must be positive and finite")
            names.append(name)
        return mixture, {name: lock["sources"]["sft"][name] for name in names}
    if recipe != "v9":
        parts = [f"{name}:{COVERAGE_WEIGHT if name == COMPLEMENT else '1'}" for name in names]
        if recipe in ("repeat", "expansion"):
            replacement = None
            if recipe == "expansion":
                count = _int(options["complement_train_count"], "complement_train_count")
                prefix = int(float(COVERAGE_WEIGHT) * count)
                require(0 < 2 * prefix < count, "invalid expanded complement prefix")
                weight = (2 * prefix + 0.25) / count
                require(int(weight * count) == 2 * prefix, "expanded complement does not give the declared count")
                replacement = f"{COMPLEMENT}:{weight!r}"
            parts = [p for part, name in zip(parts, names, strict=True)
                     for p in ([replacement] if replacement and name == COMPLEMENT else [part, part])]
    return ",".join(parts), {name: lock["sources"]["sft"][name] for name in names}


def _accumulation(batch, micro, world, minimum):
    accumulation, remainder = divmod(batch, _int(micro, "device_batch_size") * world)
    require(remainder == 0 and accumulation >= minimum, "global batch does not admit the requested rank layout/accumulation")
    return accumulation


def _stage_seq_len(plan, flags):
    # PT rows span the model context; SFT passes an independently chosen row length.
    return flags.get("max_seq_len", plan["model_config"]["sequence_len"])


def _training_stage(plan, stage, *, tag, steps, batch, micro, accumulation, data, flags, parent=None, architecture=(),
                    observe=None, save_every=-1):
    positions = batch * _stage_seq_len(plan, flags) * steps
    module = "scripts.base_train" if stage == "base" else "scripts.chat_sft"
    if observe is not None:
        _fields(observe, (), ("telemetry", "consumed_max_steps"))
        evidence = Path(plan["evidence_dir"])
        if "telemetry" in observe:
            window = _fields(observe["telemetry"], ("start", "steps"), ("update_elements",))
            start = _int(window["start"], "telemetry start", 0)
            length = _int(window["steps"], "telemetry steps")
            require(start < steps and length <= 200, "telemetry window must start within planned updates and sample at most 200")
            flags |= dict(diagnostics_run_id=plan["run_id"], telemetry=str(evidence / f"{stage}-metrics.jsonl"),
                          telemetry_start=start, telemetry_steps=length)
            if "update_elements" in window:
                elements = _int(window["update_elements"], "telemetry update_elements", 0)
                require(elements <= 4096, "telemetry update_elements must be at most 4096")
                flags["telemetry_update_elements"] = elements
        if "consumed_max_steps" in observe:
            require(_int(observe["consumed_max_steps"], "consumed_max_steps") == steps,
                    "terminal consumed receipt requires consumed_max_steps equal to planned steps")
    if plan.get("selection_bound") or (observe is not None and "consumed_max_steps" in observe):
        evidence = Path(plan["evidence_dir"])
        flags |= dict(consumed_receipts=str(evidence / f"{stage}-consumed"),
                      diagnostics_run_id=plan["run_id"], consumed_max_steps=steps)
        if stage == "base" and save_every > 0:
            flags["consumed_terminal_only"] = True
    common = dict(run="dummy", device_type=plan["layout"]["device"], batch_size=batch,
                  device_batch_size=micro, num_iterations=steps, embedding_lr=0.3,
                  unembedding_lr=0.008, save_every=save_every)
    return {
        "checkpoint_id": f"{stage}:{tag}:{steps}", "parent": parent, "positions": positions,
        "flops": positions * plan["flops_per_position"], "accumulation": accumulation, "data": data,
        "argv": _command(module, *architecture, world=plan["layout"]["world_size"], **common, **flags),
        "user_config": flags | common,
    }


def _sft_exposure(plan, options, parent_stage, *, priced_cap=None):
    _fields(options, ("tag", "recipe", "device_batch_size", "load_optimizer"),
            ("steps", "cap_flops", "rl_cost", "v9_replay", "complement_train_count", "mixture", "init_lr_frac",
             "observe", "max_seq_len"))
    require(len(options.keys() & {"steps", "cap_flops", "rl_cost"}) == 1,
            "SFT needs exactly one of steps, cap_flops or a pinned rl_cost")
    require(("rl_cost" in options) == (priced_cap is not None) and ("v9_replay" not in options or priced_cap is not None),
            "rl_cost and v9_replay are only allowed for an RL-priced extra SFT fork")
    model_context = plan["model_config"]["sequence_len"]
    seq_len = _int(options.get("max_seq_len", model_context), "sft.max_seq_len", 2)
    require(seq_len <= model_context, "sft.max_seq_len cannot exceed the model context")
    if "steps" in options:
        return _int(options["steps"], "SFT steps"), None, seq_len
    require(parent_stage == "sft", "initial SFT must specify its exposure in exact steps")
    cap = priced_cap if priced_cap is not None else _int(options["cap_flops"], "incremental SFT cap_flops")
    require(cap <= CAP, "incremental SFT cap exceeds strict course cap")
    # Native SFT prices actual padded positions at the parent model's rate,
    # not the rate of a hypothetical model configured at the SFT row length.
    per_update = plan["flops_per_position"] * seq_len * SFT_BATCH
    steps, shortfall = divmod(cap, per_update)
    return _int(steps, "affordable SFT steps"), shortfall, seq_len


def _sft(plan, options, lock, parent, exposure, *, v9_copies=None):
    steps, shortfall, seq_len = exposure
    tag, micro = _tag(options["tag"]), options["device_batch_size"]
    source, parent_tag, parent_step = _identity(parent)
    load = options["load_optimizer"]
    require(type(load) is int and load in (0, 1), "load_optimizer must be 0 or 1")
    init_lr_frac = options.get("init_lr_frac", 0.8)
    require(type(init_lr_frac) in (int, float) and 0 < init_lr_frac <= 1, "sft.init_lr_frac must be a finite number in (0, 1]")
    accumulation = _accumulation(SFT_BATCH, micro, plan["layout"]["world_size"], 2)
    mixture, sources = _sft_recipe(options, lock)
    if v9_copies is not None:
        require(options["recipe"] == "v9", "RL-priced extra SFT uses the locked V9 recipe")
        mixture = ",".join([mixture] * v9_copies)
    require(source in ("base", "sft") and tag != parent_tag, "SFT needs a distinct output tag and an explicit base/SFT parent")
    flags = dict(source=source, model_tag=parent_tag, model_step=parent_step, output_tag=tag, mixture=mixture,
                 max_seq_len=seq_len, matrix_lr=0.02, load_optimizer=load,
                 init_lr_frac=float(init_lr_frac), warmup_ratio=0.0, warmdown_ratio=0.5, final_lr_frac=0.0,
                 val_every=-1, eval_every=200, eval_tokens=10 * 524288)
    stage = _training_stage(plan, "sft", tag=tag, steps=steps, batch=SFT_BATCH, micro=micro, accumulation=accumulation,
                            flags=flags, data={"sft": sources}, parent=parent, observe=options.get("observe"))
    return stage | {"shortfall_flops": shortfall}


def _train(plan, manifest, lock, architecture, decay):
    pt = _fields(manifest["pt"], ("tag", "device_batch_size"),
                 ("cap_flops", "steps", "from_lineage_cap", "matrix_lr", "matrix_optimizer", "matrix_weight_decay",
                  "warmdown_ratio", "observe", "save_every"))
    require(len(pt.keys() & {"cap_flops", "steps", "from_lineage_cap"}) == 1,
            "PT needs exactly one of cap_flops, steps or from_lineage_cap")
    tag = _tag(pt["tag"])
    sft_options = manifest["sft"]
    exposure = _sft_exposure(plan, sft_options, "base")
    sft_steps, _, sft_seq_len = exposure
    pt_batch = PT_TOKENS_PER_UPDATE // plan["model_config"]["sequence_len"]
    rate = plan["flops_per_position"]
    per_update = rate * PT_TOKENS_PER_UPDATE
    if "steps" in pt:
        steps, budget = _int(pt["steps"], "PT steps"), None
    else:
        if "from_lineage_cap" in pt:
            require(pt["from_lineage_cap"] is True, "from_lineage_cap must be true")
            budget = plan["lineage_cap_flops"] - sft_steps * sft_seq_len * SFT_BATCH * rate
        else:
            budget = _int(pt["cap_flops"], "PT cap_flops")
            require(budget <= CAP, "PT cap exceeds strict course cap")
        steps = _int(budget // per_update, "affordable PT steps")
    save_every = _int(pt["save_every"], "pt.save_every") if "save_every" in pt else -1
    require(save_every < steps, "pt.save_every must schedule a save strictly before the terminal PT step")
    micro = pt["device_batch_size"]
    accumulation = _accumulation(pt_batch, micro, plan["layout"]["world_size"], 1)
    matrix_optimizer = pt.get("matrix_optimizer", "muon")
    require(matrix_optimizer in ("muon", "adamw"), "pt.matrix_optimizer must be muon or adamw")
    if matrix_optimizer == "adamw":
        require("matrix_lr" in pt, "AdamW PT requires explicit pt.matrix_lr")
        weight_decay = pt.get("matrix_weight_decay")
        require(type(weight_decay) in (int, float) and 0 <= weight_decay <= sys.float_info.max,
                "AdamW PT requires finite nonnegative pt.matrix_weight_decay")
        optimizer_flags = dict(matrix_optimizer="adamw", matrix_weight_decay=float(weight_decay))
    else:
        require("matrix_weight_decay" not in pt, "pt.matrix_weight_decay is only for AdamW PT")
        optimizer_flags = dict(weight_decay=decay)
    lr = pt.get("matrix_lr", 0.02)
    require(type(lr) in (int, float) and 0 < lr <= sys.float_info.max, "matrix_lr must be finite and positive")
    lr = float(lr)
    warmdown_ratio = pt.get("warmdown_ratio", 0.65)
    require(type(warmdown_ratio) in (int, float) and 0 <= warmdown_ratio <= 1,
            "pt.warmdown_ratio must be a finite number in [0, 1]")
    flags = dict(model_tag=tag, seed=plan["seed"], mixture=str(MIXTURE), matrix_lr=lr,
                 scalar_lr=0.5, warmup_steps=40, warmdown_ratio=float(warmdown_ratio), final_lr_frac=0.05,
                 eval_every=250, eval_tokens=20 * 524288, sample_every=-1, **optimizer_flags)
    base = _training_stage(plan, "base", tag=tag, steps=steps, batch=pt_batch, micro=micro, accumulation=accumulation,
                           architecture=architecture, flags=flags, data={"pretrain": lock["sources"]["pretrain"]},
                           observe=pt.get("observe"), save_every=save_every)
    sft = _sft(plan, sft_options, lock, base["checkpoint_id"], exposure)
    if matrix_optimizer == "adamw":
        require(sft["user_config"]["load_optimizer"] == 0, "AdamW PT requires fresh SFT optimizer (load_optimizer=0)")
    # The PT cap limits pretraining; the total cap also includes SFT.
    plan["pt_shortfall_flops"] = budget - base["flops"] if budget is not None else None
    plan["effective_pt_cap_flops"] = budget
    plan["stages"] = [base, sft]
    plan["planned_lineage_flops"] = base["flops"] + sft["flops"]
    require(plan["planned_lineage_flops"] <= plan["lineage_cap_flops"], "planned PT/SFT exceeds strict lineage cap")


def _checkpoint_paths(base, identity):
    stage, tag, step = _identity(identity)
    directory = base / STAGES[stage] / tag
    require(directory == directory.resolve(), f"unsafe checkpoint directory: {directory}")
    return directory / f"model_{step:06d}.pt", directory / f"meta_{step:06d}.json"


def _snapshot_checkpoint(base, identity, *, saved_model_sha=None):
    model, metadata = _checkpoint_paths(base, identity)
    require(model == model.resolve() and model.is_file() and model.stat().st_size > 0,
            f"missing exact checkpoint file: {model}")
    model_sha = saved_model_sha if saved_model_sha is not None else sha256(model)
    meta, metadata_sha = _json_artifact(metadata)
    return dict(checkpoint_id=identity, checkpoint_sha256=model_sha, metadata_sha256=metadata_sha), meta


def _checkpoint(root, base, slot, revision):
    _fields(slot, ("result", *CHECKPOINT_BINDING))
    _, result_pin, result = _read_pin(root, slot["result"])
    require(result.get("schema_version") == 1 and result.get("scope") == "completed_explicit_experiment_launch"
            and result.get("action") in ("train", "sft", "rl") and result.get("source_revision") == revision
            and result.get("lock_sha256") == SEAL_SHA256 and result.get("cache_dir") == str(base),
            "checkpoint must bind a completed pinned launch in this cache, checkout and lock")
    pins = {key: slot[key] for key in CHECKPOINT_BINDING}
    record = next((r for r in result["checkpoints"] if all(r.get(k) == v for k, v in pins.items())), None)
    require(record is not None, "checkpoint/metadata pins do not match the completed launch")
    model, path = _checkpoint_paths(base, pins["checkpoint_id"])
    require(all(decision.digest(pins[k]) for k in ("checkpoint_sha256", "metadata_sha256")), "invalid checkpoint digests")
    # Rendering checks that the weight file exists. The launcher hashes it before execution.
    require(model == model.resolve() and model.is_file(), f"missing exact checkpoint: {model}")
    meta, _ = _json_artifact(path, pins["metadata_sha256"])
    stage, tag, step = _identity(pins["checkpoint_id"])
    tail = meta["compute_ledger"]["stages"][-1]
    require(meta.get("step", tail.get("step") if stage == "rl" else None) == step and tail["step"] == step
            and tail["model_tag"] == tag and tail["stage"] == ("base_train" if stage == "base" else stage)
            and meta["model_config"] == result["model_config"], "checkpoint metadata identity or model config mismatch")
    exact = _int(record["lineage_flops"], "recorded exact lineage FLOPs")
    require(exact <= CAP and decision.number(meta["compute_ledger"]["train_flops"])
            and meta["compute_ledger"]["train_flops"] <= CAP, "parent ledger exceeds the strict cap")
    if stage != "rl":
        require(meta["compute_ledger"]["train_flops"] == exact, "stock PT/SFT ledger differs from recorded exact charge")
    return pins | {"lineage_flops": exact, "model_file": str(model), "metadata_file": str(path),
                   "candidate": result["candidate"], "seed": result["seed"], "layout": result["layout"],
                   "model_config": meta["model_config"], "result_sha256": result_pin,
                   "originating_run_id": _tag(result["run_id"]), "reference_checkpoint_id": result.get("reference_checkpoint_id"),
                   "selection_bound": result.get("selection_bound", False),
                   "optimizer_sha256": record.get("optimizer_sha256"), "matrix_optimizer": meta.get("matrix_optimizer", "muon")}


def _rl_sft_cost(plan, root, slot):
    result_path, result_pin, result = _read_pin(root, slot)
    require(result.get("schema_version") == 1 and result.get("action") == "rl"
            and result.get("scope") == "completed_explicit_experiment_launch"
            and all(result.get(k) == plan[k] for k in ("source_revision", "cache_dir", "lock_sha256",
                                                       "candidate", "seed", "model_config", "layout")),
            "SFT cost requires a completed RL sibling in this checkout, cache, lock and layout")
    records = result["checkpoints"]
    require(isinstance(records, list) and len(records) == 1, "completed RL launch must name one terminal checkpoint")
    record = records[0]
    identity = record["checkpoint_id"]
    require(_identity(identity)[0] == "rl" and all(decision.digest(record[k]) for k in CHECKPOINT_BINDING[1:]),
            "RL result lacks a valid terminal checkpoint binding")
    path, pin, ledger = _read_pin(root, result["rl_accounting"])
    limit = _int(result.get("sft_v9_max_copies"), "preregistered RL sft_v9_max_copies")
    parent = plan["parent"]
    expected_parent = {k: parent[k] for k in CHECKPOINT_BINDING}
    require(ledger.get("parent") == expected_parent,
            "RL charge must come from the exact same SFT parent weights and metadata")
    require(ledger.get("schema_version") == 1 and ledger.get("tool") == "rl-accounting"
            and ledger.get("status") == "ok" and ledger.get("scope") == "observed_fixed_rl_full_stream"
            and ledger.get("selected_checkpoint_is_terminal") is True and ledger.get("terminal_checkpoint_id") == identity
            and all(ledger.get(k) == record[k] for k in CHECKPOINT_BINDING)
            and all(ledger.get(k) == result[k] for k in ("run_id", "source_revision"))
            and ledger.get("world_size") == plan["layout"]["world_size"]
            and ledger.get("tokenizer_sha256") == plan["tokenizer_sha256"]
            and decision.digest(record.get("rl_manifest_sha256"))
            and ledger.get("manifest_sha256") == record["rl_manifest_sha256"],
            "RL charge requires the reconciled terminal runner accounting receipt")
    flops = _int(ledger["flops"], "reconciled RL stage FLOPs")
    lineage = parent["lineage_flops"] + flops
    require(flops == _int(ledger["rollout_flops"], "RL rollout FLOPs") + _int(ledger["policy_gradient_flops"], "RL policy FLOPs")
            and lineage == ledger["lineage_flops_using_inherited_ledger"] == record["lineage_flops"]
            and lineage <= plan["lineage_cap_flops"], "RL incremental and inherited charges do not reconcile within the plan cap")
    return {"flops": flops, "rl_checkpoint_id": identity, "parent": expected_parent, "sft_v9_max_copies": limit,
            "result": {"path": str(result_path), "sha256": result_pin},
            "accounting": {"path": str(path), "sha256": pin}}


def _stage_layout(plan, stage):
    return {"seq_len": _stage_seq_len(plan, stage["user_config"]), "microbatch": stage["user_config"]["device_batch_size"],
            "world_size": plan["layout"]["world_size"], "accumulation": stage["accumulation"]}


def _v9_replay_covers(replay, plan, stage, mixture, layout):
    steps = stage["user_config"]["num_iterations"]
    stream, inputs = replay["stream"], replay["inputs"]
    require(replay.get("schema_version") == 1 and replay.get("tool") == "exposure-sft"
            and replay.get("stage") == "sft" and replay.get("basis") == "emitted" and replay.get("resume") is None
            and all(replay.get(k) == plan[k] for k in ("run_id", "source_revision"))
            and replay.get("layout") == layout and replay.get("stock_sft_num_iterations") == steps
            and inputs.get("mixture") == mixture
            and all(inputs.get(k) == plan[k] for k in ("tokenizer_sha256", "token_bytes_sha256"))
            and {k: v["fingerprint"] for k, v in inputs["sources"].items()} == stage["data"]["sft"],
            "V9 replay does not bind the exact locked mixture, run, layout and paid step cap")
    return (replay["status"] == "ok" and stream["stock_sft_completed_loop_steps_inferred"] == steps
            and stream["training_comparable_through_batch"] == steps * layout["accumulation"])


def _rl_priced_sft(plan, options, lock, root, parent_stage):
    parent = plan["parent"]
    identity = parent["checkpoint_id"]
    require(plan["selection_bound"] and parent_stage == "sft" and parent["layout"] == plan["layout"]
            and plan["reference_checkpoint_id"] == identity,
            "RL-priced SFT must capture the matched-layout fork and name its exact no-intervention SFT parent as reference")
    cost = plan["rl_cost"] = _rl_sft_cost(plan, root, options["rl_cost"])
    limit = cost["sft_v9_max_copies"]
    selected = _fields(options["v9_replay"], ("copies", "receipt")) if "v9_replay" in options else None
    copies = _int(selected["copies"], "selected V9 replay copies") if selected is not None else 1
    require(copies <= limit, "selected V9 replay exceeds the preregistered copy bound")
    exposure = _sft_exposure(plan, options, parent_stage, priced_cap=cost["flops"])
    stage = _sft(plan, options, lock, identity, exposure, v9_copies=copies)
    replay = plan["v9_replay"] = {"max_copies": limit}
    if selected is not None:
        path, pin, receipt = _read_pin(root, selected["receipt"])
        require(_disjoint(path, Path(plan["evidence_dir"])) and _disjoint(path, Path(plan["cache_dir"])),
                "V9 replay receipt must stay outside the cache and launch evidence directory")
        require(_v9_replay_covers(receipt, plan, stage, stage["user_config"]["mixture"],
                                  _stage_layout(plan, stage)), "V9 replay does not reach the exact paid endpoint")
        replay.update(copies=copies, receipt={"path": str(path), "sha256": pin})
    return stage


def _needs_fa3_window(plan):
    return plan.get("candidate") == "C10" and plan["action"] in ("train", "sft", "rl")


def _fa3_window_qualification(plan, approval_dir, slot):
    _, _, receipt = _read_pin(approval_dir, slot)
    checks = receipt.get("checks")
    layout = receipt.get("layout")
    kernel = receipt.get("fa3_kernel_sha256")
    requested = plan["layout"]
    require(type(receipt.get("schema_version")) is int and receipt["schema_version"] == 1
            and receipt.get("tool") == "fa3-window" and receipt.get("status") == "ok"
            and receipt.get("scope") == "native_fa3_c10_synthetic_window_launch_qualification"
            and receipt.get("source_revision") == plan["source_revision"]
            and receipt.get("config") == plan["model_config"]
            and isinstance(checks, dict) and all(checks.get(key) is True
                                                 for key in ("training", "prefill", "ordinary_decode", "ragged_decode"))
            and isinstance(layout, dict) and layout.get("backend") == "FA3"
            and layout.get("device_type") == "cuda" and layout.get("dtype") == "torch.bfloat16"
            and type(layout.get("world_size")) is int and layout["world_size"] == requested["world_size"]
            and decision.digest(kernel),
            "C10 requires successful native BF16 FA3 window qualification for the exact revision, model and rank count")
    return layout, kernel


def _suite(root, slot, base, evidence):
    _fields(slot, ("path", "panel_sha256"))
    path = _path(root, slot["path"])
    released = root / RELEASED
    require(_disjoint(path, released) and _disjoint(path, base) and _disjoint(path, evidence),
            "development suite must be separate from released data, cache and outputs")
    manifest, _ = decision.build_partitions(released)
    panel = manifest["panels"]["development"]
    require(slot["panel_sha256"] == panel["panel_sha256"], "development-only panel digest mismatch")
    expected_files = panel["file_sha256"]
    require({p.name for p in path.iterdir()} == set(expected_files), "development suite must contain only the frozen family files")
    for name, expected in expected_files.items():
        _digest(path / name, expected)
    return path, panel


def _prepare(plan, manifest, root, evidence):
    workers = _int(manifest["workers"], "workers")
    require(type(manifest["prepare_rl"]) is bool, "prepare_rl must be boolean")
    config = decision.read_object(root / DATA)
    rest = ",".join([name for name in config["pretrain"] if name != "fineweb"] + list(config["sft"]))
    plan["commands"] = {
        "fineweb": _command("scripts.prepare_data", config=DATA, only="fineweb", num_workers=workers),
        "tokenizer": _command("scripts.tok_train"),
        "election": _command("catalog_pt_code_election", release_lock=LOCK, num_workers=workers),
        "remaining": _command("scripts.prepare_data", config=DATA, only=rest, num_workers=workers),
    }
    if manifest["prepare_rl"]:
        plan["commands"]["fixed_rl_inputs"] = _command("scripts.prepare_data", rl=True, num_workers=workers)
    plan["commands"]["recipe"] = _recipe_command(evidence)


def _rl(plan, options, lock, parent, evidence):
    _fields(options, ("tag", "math_tokens", "code_tokens", "data_fingerprints"), ("sft_v9_max_copies",))
    if "sft_v9_max_copies" in options:
        plan["sft_v9_max_copies"] = _int(options["sft_v9_max_copies"], "preregistered RL sft_v9_max_copies")
    budget = {domain: _int(options[f"{domain}_tokens"], f"{domain}_tokens", 0) for domain in rl_accounting.DOMAINS}
    require(0 < sum(budget.values()) < 2**53, "RL needs a positive combined integer budget below 2**53")
    parent_stage, parent_tag, _ = _identity(parent["checkpoint_id"])
    require(parent_stage == "sft", "fixed RL requires an explicit SFT parent")
    require(plan["reference_checkpoint_id"] == parent["checkpoint_id"], "RL requires the same-parent no-RL control")
    world = plan["layout"]["world_size"]
    require(rl_accounting.PROBLEMS % world == 0, "RL rank count must divide the stock global problem count")
    sources = options["data_fingerprints"]
    required = {source for d, amount in budget.items() if amount for source in rl_accounting.SOURCES[d]}
    require(isinstance(sources, dict) and sources.keys() == required and all(decision.digest(pin) for pin in sources.values()),
            "RL launch must pin each active official prepared stream")
    tag = _tag(options["tag"])
    require(tag != parent_tag, "RL output must have a distinct tag")
    require(parent["lineage_flops"] < plan["lineage_cap_flops"], "no lineage budget remains for RL")
    plan["rl_launch"] = {
        "schema_version": 1, "run_id": plan["run_id"], "source_revision": plan["source_revision"],
        "parent_checkpoint_id": parent["checkpoint_id"], "parent_checkpoint_sha256": parent["checkpoint_sha256"],
        "parent_metadata_sha256": parent["metadata_sha256"], "tokenizer_sha256": lock["tokenizer_sha256"],
        "output_tag": tag, "world_size": world, "budget": budget, "data_fingerprints": sources,
        "device_type": plan["layout"]["device"], "stock_run": "dummy", "save_every": 100,
    }
    plan["commands"] = {
        "preflight": _diagnostic(plan, "rl-accounting-preflight", output=evidence / "rl-preflight.json", launch=evidence / "rl-launch.json"),
        "capture_after_pinning_preflight": _diagnostic(plan, "rl-accounting-capture", world=world,
            launch=evidence / "rl-launch.json", capture_dir=evidence / "capture", preflight=evidence / "rl-preflight.json"),
        "seal": _diagnostic(plan, "rl-accounting-seal", output=evidence / "rl-seal.json", launch=evidence / "rl-launch.json",
                            capture_dir=evidence / "capture"),
    }


def resolve(manifest, *, root=ROOT, revision=None):
    """Validate a run spec and render commands without writing files or running training or scoring."""
    require(isinstance(manifest, dict) and isinstance(manifest.get("action"), str)
            and manifest["action"] in ACTION_FIELDS, "unknown experiment action")
    action = manifest["action"]
    required, optional = ACTION_FIELDS[action]
    _fields(manifest, (*COMMON, *required), ("source_revision", *optional))
    require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1, "unsupported experiment manifest schema")
    revision = source_revision() if revision is None else revision
    require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision), "could not identify exact checkout revision")
    require(manifest.get("source_revision", revision) == revision, "manifest source revision differs from current checkout")
    base, evidence = (_path(root, manifest[key]) for key in ("cache_dir", "evidence_dir"))
    require(_disjoint(base, root) and _disjoint(evidence, base) and not root.is_relative_to(evidence)
            and _disjoint(evidence, root / "data"), "cache/evidence/released directories must remain separate from inputs")
    lock = _recipe(root, manifest["lock_sha256"])
    require(all(_disjoint(evidence, root / path) for path in (*SOURCE_PATHS, ".git", "configs")),
            "evidence directory must remain outside executable source and pinned config directories")
    course = decision.check_course_files(tuple(dict.fromkeys((*decision.EVALUATOR_COURSE_PATHS, *rl_accounting.COURSE_FILES,
                                                            "nanochat/dataset.py"))), root=root)
    plan = {"schema_version": 1, "run_id": _tag(manifest["run_id"]), "action": action,
            "scope": "resolved_plan_not_execution_evidence", "source_revision": revision,
            "source_revision_pinned": "source_revision" in manifest, "course_revision": decision.COURSE_REVISION,
            "protected_source_sha256": course, "lock_sha256": SEAL_SHA256,
            "cache_dir": str(base), "evidence_dir": str(evidence),
            "tokenizer_sha256": lock["tokenizer_sha256"], "token_bytes_sha256": lock["token_bytes_sha256"]}
    if action == "prepare":
        _prepare(plan, manifest, root, evidence)
        return plan
    plan["layout"] = _layout(manifest["layout"])
    if action in ("train", "sft"):
        selection_bound = manifest.get("selection_bound", "reference_checkpoint_id" in manifest)
        require(type(selection_bound) is bool, "selection_bound must be a boolean")
        plan["selection_bound"] = selection_bound
        if action == "train" and manifest.get("selection_bound") is False:
            plan["development_exploration_approval_available"] = True
    if "verification_launcher" in manifest:
        require(plan.get("development_exploration_approval_available") is True,
                "verification launcher requires a train manifest with explicit selection_bound=false")
        path, pin = _pin_path(root, manifest["verification_launcher"])
        launcher = decision._launcher_policy(path, pin, label="verification launcher")
        require(all(_disjoint(Path(item), target) for item in (launcher["path"], launcher["argv_prefix"][0])
                    for target in (base, evidence, root / "data")),
                "verification launcher policy/executable must stay outside cache, evidence and released data")
        plan["verification_launcher"] = launcher
    if "reference_checkpoint_id" in manifest:
        _identity(manifest["reference_checkpoint_id"])
        plan["reference_checkpoint_id"] = manifest["reference_checkpoint_id"]
    if action == "evaluate":
        suite, panel = _suite(root, manifest["development"], base, evidence)
        checkpoint = _checkpoint(root, base, manifest["checkpoint"], revision)
        require(plan["run_id"] == checkpoint["originating_run_id"],
                "evaluation run_id must be the originating checkpoint's run_id; use a separate evidence directory")
        if checkpoint["selection_bound"] or checkpoint["reference_checkpoint_id"] is not None:
            require(plan.get("reference_checkpoint_id") == checkpoint["reference_checkpoint_id"],
                    "evaluation must keep the completed branch's preregistered reference")
        require(plan.get("reference_checkpoint_id") != checkpoint["checkpoint_id"], "development comparison cannot reference itself")
        plan.update(checkpoint=checkpoint, development=dict(path=str(suite), panel_sha256=panel["panel_sha256"]),
                    candidate=checkpoint["candidate"], seed=checkpoint["seed"], model_config=checkpoint["model_config"])
        strata = {}
        strata_args = []
        require(not {"strata_prerun", "strata_preruns"} <= manifest.keys(), "use one strata prerun pin form, not both")
        if "strata_prerun" in manifest:
            path, pin = _pin(root, manifest["strata_prerun"])
            strata = {"strata_prerun": str(path), "strata_prerun_sha256": pin}
        if "strata_preruns" in manifest:
            slots = manifest["strata_preruns"]
            require(isinstance(slots, list) and slots, "strata_preruns must be a nonempty list of pins")
            for slot in slots:
                path, pin = _pin(root, slot)
                strata_args.extend(("--strata-preruns", str(path), pin))
        launcher_args = {}
        if "development_launcher" in manifest:
            path, pin = _pin_path(root, manifest["development_launcher"])
            launcher = decision._launcher_policy(path, pin)
            require(all(_disjoint(Path(item), target) for item in (launcher["path"], launcher["argv_prefix"][0])
                        for target in (base, evidence, root / "data")),
                    "development launcher policy/executable must stay outside cache, evidence and released data")
            native = decision._native_eval_argv(world_size=plan["layout"]["world_size"], suite=suite,
                                               summary=evidence / "summary.json", rows=evidence / "rows.jsonl",
                                               device_type=plan["layout"]["device"], ident=checkpoint["checkpoint_id"])
            plan["development_launcher"] = decision._development_launch_binding(launcher, native)
            launcher_args = dict(development_launcher=str(path), development_launcher_sha256=pin)
        command = _diagnostic(plan, "official-eval", output=evidence / "official.json",
            model=checkpoint["checkpoint_id"], expect_checkpoint_sha256=checkpoint["checkpoint_sha256"],
            expect_metadata_sha256=checkpoint["metadata_sha256"], expect_tokenizer_sha256=plan["tokenizer_sha256"],
            expect_token_bytes_sha256=plan["token_bytes_sha256"], expect_dtype=f"torch.{plan['layout']['dtype']}",
            expect_backend=plan["layout"]["backend"],
            panel="development", released=root / RELEASED, suite=suite, summary=evidence / "summary.json",
            rows=evidence / "rows.jsonl", stdout=evidence / "official.log", device_type=plan["layout"]["device"],
            world_size=plan["layout"]["world_size"], **strata, **launcher_args)
        plan["commands"] = {"official": command + strata_args}
        return plan
    candidate, seed = manifest["candidate"], manifest["seed"]
    require(isinstance(candidate, str) and candidate in CANDIDATES, "unknown architecture candidate")
    require(type(seed) is int and -(2**63) <= seed < 2**64, "seed must be a supported torch initialization integer")
    line_cap = _int(manifest["lineage_cap_flops"], "lineage_cap_flops")
    require(line_cap <= CAP, "lineage_cap_flops exceeds strict course cap")
    model_context = _int(manifest.get("model_context", DEFAULT_MODEL_CONTEXT), "model_context", 2)
    require(PT_TOKENS_PER_UPDATE % model_context == 0, "model_context must divide the fixed PT token batch")
    config, flops, architecture, decay = (_model(candidate) if model_context == DEFAULT_MODEL_CONTEXT
                                           else _model(candidate, model_context))
    plan.update(candidate=candidate, seed=seed, model_config=config, flops_per_position=flops, lineage_cap_flops=line_cap)
    if action == "train":
        _train(plan, manifest, lock, architecture, decay)
    else:
        parent = _checkpoint(root, base, manifest["parent"], revision)
        require((parent["candidate"], parent["seed"], parent["model_config"]) == (candidate, seed, config),
                "parent candidate, seed or model config differs from plan")
        plan["parent"] = parent
        if action == "rl":
            _rl(plan, manifest["rl"], lock, parent, evidence)
            return plan
        options = manifest["sft"]
        identity = parent["checkpoint_id"]
        parent_stage = _identity(identity)[0]
        if "rl_cost" in options:
            stage = _rl_priced_sft(plan, options, lock, root, parent_stage)
        else:
            exposure = _sft_exposure(plan, options, parent_stage)
            stage = _sft(plan, options, lock, identity, exposure)
        require(not stage["user_config"]["load_optimizer"] or parent["matrix_optimizer"] == "muon",
                "SFT requires a fresh optimizer when starting from AdamW PT")
        require(not stage["user_config"]["load_optimizer"] or parent["layout"] == plan["layout"],
                "warm start requires identical parent and child layouts")
        plan["stages"] = [stage]
        plan["planned_lineage_flops"] = parent["lineage_flops"] + stage["flops"]
        require(plan["planned_lineage_flops"] <= line_cap, "planned extra SFT exceeds strict lineage cap")
    require(plan.get("reference_checkpoint_id") not in {s["checkpoint_id"] for s in plan["stages"]}, "reference cannot be this branch")
    plan["commands"] = {"recipe": _recipe_command(evidence)}
    return plan


def _authorize(plan, manifest_sha, approval, approval_sha, *, allow_downloads, isolated_offline):
    action = plan["action"]
    require(plan["source_revision_pinned"], "execution requires an explicit source_revision in the manifest")
    if "v9_replay" in plan:
        require("receipt" in plan["v9_replay"], "RL-priced SFT execution requires a successful pinned V9 replay")
    require(bool(allow_downloads) == (action == "prepare"), "only fresh prepare requires --allow-downloads")
    require(bool(isolated_offline) == (action in ("evaluate", "rl")), "evaluation and RL require --isolated-offline; it is not a sandbox")
    native_window = _needs_fa3_window(plan)
    if native_window:
        require(plan["layout"]["backend"] == "FA3", "C10 training requires native window backend FA3; SDPA is render-only")
    require(approval is not None and approval_sha is not None, "execution requires a pinned independent approval")
    require(decision.digest(approval_sha), f"missing SHA-256 pin: {approval}")
    evidence, _ = _json_artifact(approval, approval_sha)
    required = ("schema_version", "scope", "manifest_sha256", "operator", "reviewer", "checks", "basis",
                "occupied_gpu_seconds", "release_reserve_gpu_seconds")
    _fields(evidence, (*required, "fa3_window") if native_window else required)
    scope = evidence["scope"]
    require(type(evidence["schema_version"]) is int and evidence["schema_version"] == 1
            and scope in (APPROVAL_SCOPE, DEVELOPMENT_EXPLORATION_SCOPE)
            and evidence["manifest_sha256"] == manifest_sha
            and all(decision.text(evidence[k]) for k in ("operator", "reviewer", "basis"))
            and evidence["operator"].strip().casefold() != evidence["reviewer"].strip().casefold(),
            "approval must attest independent launch review for the exact manifest bytes")
    exploratory = scope == DEVELOPMENT_EXPLORATION_SCOPE
    if exploratory:
        require(action == "train" and plan.get("selection_bound") is False
                and plan.get("development_exploration_approval_available") is True,
                "development exploration approval requires a train manifest with explicit selection_bound=false")
    checks = DEVELOPMENT_EXPLORATION_CHECKS if exploratory else APPROVAL_CHECKS[action]
    require(isinstance(evidence["checks"], dict) and evidence["checks"].keys() == checks
            and all(value is True for value in evidence["checks"].values()), "launch approval checks are incomplete")
    _int(evidence["occupied_gpu_seconds"], "occupied_gpu_seconds", int(exploratory))
    if exploratory:
        require(evidence["release_reserve_gpu_seconds"] is None,
                "development exploration requires null release_reserve_gpu_seconds (not applicable)")
    else:
        _int(evidence["release_reserve_gpu_seconds"], "release_reserve_gpu_seconds", 0)
    return evidence


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _source_gate(root, revision):
    require(source_revision() == revision, "checkout revision changed after resolving the plan")
    # Check all files under SOURCE_PATHS. Manifests and run logs outside those paths can be dirty.
    changed = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", *SOURCE_PATHS], cwd=root)
    require(not changed, "launch requires a committed, clean executable source tree")


def _environment(plan):
    require(not any(name in os.environ for name in DISTRIBUTED), "invoke the experiment runner outside torchrun workers")
    env = dict(os.environ)
    # Do not inherit module injection or alternate tokenizer/cache/dtype configuration.
    for key in ("PYTHONPATH", "PYTHONHOME", "DIAGNOSTICS_SOURCE_REVISION", *OFFLINE):
        env.pop(key, None)
    env.update(NANOCHAT_BASE_DIR=plan["cache_dir"], DIAGNOSTICS_SOURCE_REVISION=plan["source_revision"],
               PYTHONNOUSERSITE="1", WANDB_MODE="disabled")
    if plan["action"] != "prepare":
        env.update(OFFLINE, NANOCHAT_DTYPE=plan["layout"]["dtype"])
        if plan["layout"]["world_size"] > 1:
            env.setdefault("OMP_NUM_THREADS", "1")
        if plan["layout"]["device"] != "cuda":
            env["CUDA_VISIBLE_DEVICES"] = ""
    return env


class _Terminated(KeyboardInterrupt):
    pass


def _run(root, env, argv, log, *, stdin=None):
    start = perf_counter()
    child = pending = None

    def interrupt(signum, _frame):
        nonlocal pending
        if pending is None:
            pending = signum
            # Popen can start the child before returning its handle. Defer
            # the interrupt until the launcher can signal and reap the child.
            if child is not None:
                raise _Terminated(signum)

    previous_int = signal.signal(signal.SIGINT, interrupt)
    previous_term = signal.signal(signal.SIGTERM, interrupt)
    try:
        with log.open("x", encoding="utf-8") as stream:
            if pending is not None:
                raise _Terminated(pending)
            child = subprocess.Popen(argv, cwd=root, env=env, stdin=stdin, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            if pending is not None:
                raise _Terminated(pending)
            code = child.wait()
    except KeyboardInterrupt as error:
        if child is not None:
            signum = error.args[0] if isinstance(error, _Terminated) else signal.SIGINT
            pending = signum  # Ignore repeated signals while cleaning up the child and its group.
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signum)
            try:
                child.wait(timeout=35)  # Give torchrun time to shut down its workers.
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                pass
            finally:
                # Kill any descendants still running after the first signal.
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)
    require(code == 0, f"command exited {code}; see {log}")
    return perf_counter() - start


def _runtime_gate(plan, root, env, evidence):
    # Use a fresh interpreter with exactly the same environment as the launched tools.
    code = """import json, sys
from scripts.diagnostics.decision import _official_layout
layout = _official_layout(sys.argv[1], int(sys.argv[2]))
if sys.argv[1] == 'mps':
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError('requested MPS backend is unavailable')
kernel = None
if len(sys.argv) > 3:
    from scripts.diagnostics.runtime import fa3_kernel_identity
    kernel = fa3_kernel_identity()
print(json.dumps({"layout": layout, "fa3_kernel_sha256": kernel}))
"""
    requested = plan["layout"]
    path = evidence / "runtime-layout.log"
    args = [sys.executable, "-B", "-c", code, requested["device"], str(requested["world_size"])]
    if _needs_fa3_window(plan):
        args.append("fa3-window")
    _run(root, env, args, path)
    proof = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    _require_runtime_layout(requested, proof["layout"])
    return proof["layout"], proof["fa3_kernel_sha256"]


def _require_runtime_layout(requested, observed):
    require(observed["device_type"] == requested["device"] and observed["dtype"] == f"torch.{requested['dtype']}"
            and observed["backend"] == requested["backend"] and observed["world_size"] == requested["world_size"],
            "runtime layout differs from plan; no automatic backend or dtype fallback")


def _verify_built(groups, base, *, records=None):
    """Check loader-visible payloads once against the locked logical-content digests."""
    from nanochat.datapipe import content_sha256
    from scripts.data_audit.built import _files, _fingerprint

    verified = []
    for kind, sources in groups.items():
        for name, expected in sources.items():
            directory = base / "data" / name if kind == "pretrain" else base / "data" / "sft" / name
            path = directory / "manifest.json"
            require(path.resolve() == path, f"unsafe built source: {path}")
            built = decision.read_object(path)
            actual = {p.relative_to(directory).as_posix(): p for paths in _files(directory, kind).values() for p in paths}
            declared = {item["file"]: item["content_sha256"] for item in built["outputs"]}
            require(actual.keys() == declared.keys() and len(declared) == len(built["outputs"])
                    and _fingerprint(built["spec"], built["pipeline_version"], declared) == built["fingerprint"] == expected,
                    f"built output roster or logical fingerprint differs from the lock: {name}")
            for file, digest in declared.items():
                payload = actual[file]
                before = _verification_identity(payload) if records is not None else None
                require(payload.resolve() == payload and content_sha256(str(payload)) == digest, f"built content digest mismatch: {payload}")
                verified.append(str(payload))
                if records is not None:
                    require(_verification_identity(payload) == before, f"built input changed during verification: {payload}")
                    records.append({"path": str(payload), "content_sha256": digest})
    return verified


def _verification_identity(path):
    return str(path.resolve(strict=True)), decision._stat_identity(path.stat())


def _verification_groups(plan):
    groups = {}
    for stage in plan["stages"]:
        for kind, sources in stage["data"].items():
            groups.setdefault(kind, {}).update(sources)
    return groups


def _verification_binding(attempt, attempt_path, attempt_pin, groups):
    plan = attempt["plan"]
    return {
        "schema_version": 1, "scope": "verified_experiment_built_payloads",
        "attempt": {"path": str(attempt_path), "sha256": attempt_pin},
        "manifest_sha256": attempt["manifest_sha256"], "approval_sha256": attempt["approval_sha256"],
        "groups": groups,
        **{key: plan[key] for key in ("run_id", "source_revision", "lock_sha256", "cache_dir", "layout", "verification_launcher")},
    }


def _wrapped_verification(plan, attempt, attempt_path, attempt_pin, root, base, evidence, env, times):
    launcher = plan["verification_launcher"]
    policy_path = Path(launcher["path"])
    policy_pin = launcher["sha256"]
    native = _command("scripts._verify_experiment_inputs", attempt=attempt_path, attempt_sha256=attempt_pin)
    argv = [*launcher["argv_prefix"], "--", *native]
    recipe_path, built_path = evidence / "recipe.json", evidence / "built-verification.json"
    require(all(not p.exists() and not p.is_symlink() for p in (recipe_path, built_path)),
            "verification outputs must not already exist")
    require(decision._launcher_policy(policy_path, policy_pin, label="verification launcher") == launcher,
            "verification launcher changed since resolving the plan")
    _write(evidence / "verification-launch.json", {"attempt": {"path": str(attempt_path), "sha256": attempt_pin},
                                                   "argv": argv})
    times["verification"] = _run(root, env | {"CUDA_VISIBLE_DEVICES": ""}, argv, evidence / "verification.log",
                                 stdin=subprocess.DEVNULL)
    require(decision._launcher_policy(policy_path, policy_pin, label="verification launcher") == launcher,
            "verification launcher changed during input verification")
    _digest(attempt_path, attempt_pin)
    _source_gate(root, plan["source_revision"])
    _recipe(root, plan["lock_sha256"])
    _tokenizer(plan, base)
    recipe, recipe_pin = _json_artifact(recipe_path)
    built, built_pin = _json_artifact(built_path)
    groups = _verification_groups(plan)
    binding = _verification_binding(attempt, attempt_path, attempt_pin, groups)
    recipe_binding = {"path": str(recipe_path), "sha256": recipe_pin}
    require(all(built.get(key) == value for key, value in binding.items()) and built.get("recipe") == recipe_binding
            and recipe.get("base_dir") == str(base) and recipe.get("release_lock") == str(LOCK),
            "wrapped verification artifacts do not bind the exact attempt, cache and recipe")
    roots = {base / ("data" if kind == "pretrain" else "data/sft") / name
             for kind, sources in groups.items() for name in sources}
    payloads = []
    covered = set()
    for row in built["payloads"]:
        payload = Path(row["path"])
        owner = next((directory for directory in roots if payload.is_relative_to(directory)), None)
        require(owner is not None and payload.resolve(strict=True) == payload and payload.is_file()
                and decision.digest(row["content_sha256"]), "invalid wrapped verification payload roster")
        covered.add(owner)
        payloads.append(str(payload))
    require(covered == roots and len(set(payloads)) == len(payloads), "incomplete or repeated wrapped verification payload roster")
    return payloads, {"path": str(built_path), "sha256": built_pin}, recipe_pin, argv


def _pretraining_admission(plan, root, base, evidence, built_paths, manifest_sha, approval_sha, *,
                           built_verification=None, expected_recipe_pin=None):
    recipe, recipe_pin = _json_artifact(evidence / "recipe.json", expected_recipe_pin)
    raw = recipe["raw_inputs"]
    require(all(section["status"] == "passed" for section in (recipe, recipe["repository_inputs"], raw, recipe["exposure"])),
            "pretraining admission requires successful repository, raw and exposure verification")
    raw_paths = []
    for name, row in sorted(raw["files"].items()):
        relative = Path(name)
        require(not relative.is_absolute() and relative.parts and relative.parts[0] in {"raw", "task_data"}
                and ".." not in relative.parts and row["status"] == "passed"
                and decision.digest(row["sha256"]) and row["sha256"] == row["observed_sha256"],
                "invalid verified raw input in the pretraining admission roster")
        staged = base / relative
        canonical = staged.resolve(strict=True)
        require(canonical.is_file() and _disjoint(canonical, root / RELEASED),
                "verified raw input must resolve to a regular file outside the released suite")
        raw_paths.append({"path": str(staged), "canonical_path": str(canonical)})
    path = evidence / "pretrain-admission.json"
    recipe_binding = {"path": str(evidence / "recipe.json"), "sha256": recipe_pin}
    report = {"schema_version": 1, "scope": "verified_inputs_waiting_for_operator_pretraining_admission",
              "run_id": plan["run_id"], "source_revision": plan["source_revision"], "manifest_sha256": manifest_sha,
              "lock_sha256": plan["lock_sha256"], "approval_sha256": approval_sha, "recipe": recipe_binding,
              "raw_paths": raw_paths,
              "built_paths": [{"path": item, "canonical_path": item} for item in sorted(set(built_paths))]}
    if built_verification is not None:
        report["built_verification"] = built_verification
    _write(path, report)
    pin = sha256(path)
    binding = {"path": str(path), "sha256": pin}
    print("PRETRAIN_ADMISSION_READY " + json.dumps(binding, separators=(",", ":")), flush=True)
    require(sys.stdin.buffer.read(1) == b"1", "pretraining admission requires the supervisor byte '1'; no training started")
    _digest(path, pin)
    _digest(Path(recipe_binding["path"]), recipe_pin)
    if built_verification is not None:
        _digest(Path(built_verification["path"]), built_verification["sha256"])
    return binding


def _tokenizer(plan, base):
    _digest(base / "tokenizer/tokenizer.pkl", plan["tokenizer_sha256"])
    _digest(base / "tokenizer/token_bytes.pt", plan["token_bytes_sha256"])



def _optimizer_shards(base, identity, world):
    model, _ = _checkpoint_paths(base, identity)
    step = _identity(identity)[2]
    expected = {f"optim_{step:06d}_rank{rank}.pt" for rank in range(world)}
    require({p.name for p in model.parent.glob(f"optim_{step:06d}_rank*.pt")} == expected,
            f"wrong optimizer shard roster for {identity}; refusing a fresh-state fallback")
    shards = {name: model.parent / name for name in sorted(expected)}
    for path in shards.values():
        require(path == path.resolve() and path.is_file() and path.stat().st_size > 0, f"missing or unsafe optimizer shard: {path}")
    return shards


def _consumed_pins(plan, stage, kind, step):
    directory = stage["user_config"].get("consumed_receipts")
    if directory is None:
        return None, None, []
    layout = _stage_layout(plan, stage)
    inputs = {"schema_version": 1, "basis": "consumed", "stage": kind, "start_step": 0, "completed_step": step,
              "layout": layout, "run_id": plan["run_id"], "source_revision": plan["source_revision"]}
    model_sha = metadata_sha = None
    pins = []
    for rank in range(layout["world_size"]):
        path = Path(directory) / f"consumed_{kind}_{step:06d}_rank{rank}.json"
        row, digest = _json_artifact(path)
        require(type(row.get("rank")) is int and row["rank"] == rank
                and all(row.get(key) == value for key, value in inputs.items()),
                f"consumed evidence does not bind the launched rank, layout and endpoint: {path}")
        hashes = row["checkpoint_model_sha256"], row["checkpoint_meta_sha256"]
        require(all(decision.digest(value) for value in hashes) and (rank == 0 or hashes == (model_sha, metadata_sha)),
                f"consumed rank evidence disagrees on checkpoint digests: {path}")
        model_sha, metadata_sha = hashes
        pins.append({"path": str(path), "sha256": digest})
        del row  # Release this rank's tensor digests before decoding the next rank.
    return model_sha, metadata_sha, pins



def _checked_stage(plan, stage, base, parent_meta, pretrain_mixture):
    identity = stage["checkpoint_id"]
    # The native rank-zero recorder already hashed the saved model if enabled.
    kind, tag, step = _identity(identity)
    model_sha, metadata_sha, consumed = _consumed_pins(plan, stage, kind, step)
    record, meta = _snapshot_checkpoint(base, identity, saved_model_sha=model_sha)
    if consumed:
        require(record["metadata_sha256"] == metadata_sha, "saved metadata differs from the consumed checkpoint seal")
        record["consumed_receipts"] = consumed
    ledger = meta["compute_ledger"]
    expected_prefix = [] if parent_meta is None else parent_meta["compute_ledger"]["stages"]
    inherited = 0 if parent_meta is None else int(parent_meta["compute_ledger"]["train_flops"])
    tail = ledger["stages"][-1]
    total = inherited + stage["flops"]
    require(type(meta["step"]) is int and meta["step"] == step and meta["model_config"] == plan["model_config"]
            and ledger["stages"][:-1] == expected_prefix
            and meta["max_seq_len"] == _stage_seq_len(plan, stage["user_config"])
            and meta["batch_size"] == stage["user_config"]["batch_size"]
            and meta["device_batch_size"] == stage["user_config"]["device_batch_size"]
            and meta["total_batch_size"] * step == tail["tokens"] == stage["positions"]
            and tail["stage"] == ("base_train" if kind == "base" else "sft")
            and (tail["model_tag"], tail["step"], tail["data"]) == (tag, step, stage["data"])
            and tail["flops"] == stage["flops"] and ledger["train_flops"] == total <= plan["lineage_cap_flops"]
            and all(meta["user_config"].get(key) == value for key, value in stage["user_config"].items()),
            f"realized stage metadata/ledger does not match intended endpoint: {identity}")
    if kind == "base":
        require(tail.get("init_from") is None and meta["user_config"].get("resume_from_step") == -1
                and meta["user_config"].get("fp8") is False and list(tail["mixture"].items()) == pretrain_mixture,
                "PT metadata indicates a different mixture, non-fresh or FP8 run")
    else:
        require(tail["parent"] == stage["parent"] and tail["mixture"] == stage["user_config"]["mixture"], "SFT parent/mixture mismatch")
    shards = _optimizer_shards(base, identity, plan["layout"]["world_size"])
    return record | {"lineage_flops": total, "optimizer_sha256": {name: sha256(path) for name, path in shards.items()}}, meta


def _train_action(plan, manifest, root, env, base, evidence, times):
    verified = decision.read_object(evidence / "recipe.json")
    require(verified["status"] == "passed" and verified["exposure"]["status"] == "passed", "locked exposure verification failed")
    mixture = [tuple(part) for part in verified["exposure"]["pretrain_weights"]]
    options = manifest["sft"]
    if options["recipe"] == "expansion":
        built = decision.read_object(base / "data" / "sft" / COMPLEMENT / "manifest.json")
        require(built["counts"]["train"] == options["complement_train_count"], "expansion train count differs from the built complement")
    records = []
    parent_meta = None
    if (parent := plan.get("parent")) is not None:
        _digest(Path(parent["model_file"]), parent["checkpoint_sha256"])
        parent_meta, _ = _json_artifact(Path(parent["metadata_file"]), parent["metadata_sha256"])
    for stage in plan["stages"]:
        kind, tag, _ = _identity(stage["checkpoint_id"])
        warm = bool(stage["user_config"].get("load_optimizer"))
        if warm:
            shards = _optimizer_shards(base, stage["parent"], plan["layout"]["world_size"])
            # The previous stage in this invocation already hashed its own shards.
            if not records:
                pins = parent["optimizer_sha256"]
                require(isinstance(pins, dict) and pins.keys() == shards.keys(), "parent result does not pin every optimizer shard")
                for name, path in shards.items():
                    _digest(path, pins[name])
        # Reserve the tag atomically, then require exactly the planned terminal checkpoint.
        (base / STAGES[kind] / tag).mkdir(parents=True)
        log = evidence / f"{kind}.log"
        times[kind] = _run(root, env, stage["argv"], log)
        if warm:
            with log.open(encoding="utf-8", errors="replace") as stream:
                require(any("Loaded optimizer state from pretrained checkpoint" in line for line in stream),
                        "stock rank zero did not report an optimizer warm-start")
        record, parent_meta = _checked_stage(plan, stage, base, parent_meta, mixture)
        if kind == "sft":
            record["warm_start"] = {"requested": warm, "rank_zero_reported_load": warm}
        records.append(record)
    return records


def _evaluate_action(plan, root, env, evidence, times, manifest_sha):
    checkpoint = plan["checkpoint"]
    # Native capture checks the pinned weight hash and before/after snapshots.
    _digest(Path(checkpoint["metadata_file"]), checkpoint["metadata_sha256"])
    flags = ["--execute", "--isolated-offline"]
    launcher = plan.get("development_launcher")
    if launcher is not None:
        flags.extend(("--experiment-manifest-sha256", manifest_sha))
    times["official"] = _run(root, env, [*plan["commands"]["official"], *flags], evidence / "capture.log")
    receipt_path = evidence / "official.json"
    receipt, receipt_pin = _json_artifact(receipt_path)
    layout = receipt["layout"]
    _require_runtime_layout(plan["layout"], layout)
    require(receipt["tool"] == "official-eval" and receipt["status"] == "ok" and receipt["source_revision"] == plan["source_revision"]
            and receipt["run_id"] == plan["run_id"] and receipt["panel"] == "development"
            and receipt["panel_sha256"] == plan["development"]["panel_sha256"]
            and all(receipt[k] == checkpoint[k] for k in CHECKPOINT_BINDING)
            and receipt["before"] == receipt["after"]
            and all(receipt["after"][k]["sha256"] == plan[f"{k}_sha256"] for k in ("tokenizer", "token_bytes")),
            "official receipt failed the plan's checkpoint, metadata, layout, panel or tokenizer binding")
    require(receipt.get("development_launcher") == launcher
            and receipt.get("experiment_manifest_sha256") == (manifest_sha if launcher is not None else None),
            "official receipt failed the plan's development launcher or evaluation manifest binding")
    if launcher is not None:
        observed = receipt.get("scorer_layout_evidence")
        require(isinstance(observed, dict) and observed.get("scope") == decision.SCORER_LAYOUT_SCOPE
                and observed.get("layout") == layout and isinstance(observed.get("device_uuids"), list),
                "official receipt failed the isolated scorer layout evidence binding")
    return {"path": str(receipt_path), "sha256": receipt_pin}, layout


def _fixed_rl_manifest_pins(root, base, names):
    from nanochat.datapipe import NGRAM, NGRAM_SHORT, PIPELINE_VERSION, exclude_signature, suite_signature
    from nanochat.rl import PROBLEM_SOURCES, excluded_problems

    suite = suite_signature([str(root / RELEASED)])
    pins = {}
    for name in names:
        path = base / "data" / "rl" / name / "manifest.json"
        require(path.resolve() == path, f"unsafe fixed RL manifest: {path}")
        manifest = decision.read_object(path)
        config = manifest["decontamination"]
        require((manifest["name"], manifest["kind"], manifest["pipeline_version"], manifest["spec"]) ==
                (name, "rl", PIPELINE_VERSION, PROBLEM_SOURCES[name])
                and (config["suites"], config["ngram"], config["ngram_short"], config.get("exclude")) ==
                (suite, NGRAM, NGRAM_SHORT, exclude_signature(excluded_problems(name)))
                and decision.digest(manifest["fingerprint"]), f"source does not match stock --rl preparation: {name}")
        pins[name] = manifest["fingerprint"]
    return pins


def _rl_action(plan, root, env, base, evidence, times):
    parent = plan["parent"]
    sources = plan["rl_launch"]["data_fingerprints"]
    require(_fixed_rl_manifest_pins(root, base, sources) == sources, "fixed RL input fingerprints differ from launch pins")
    _write(evidence / "rl-launch.json", plan["rl_launch"])
    commands = plan["commands"]
    times["preflight"] = _run(root, env, commands["preflight"], evidence / "rl-preflight.log")
    preflight_path = evidence / "rl-preflight.json"
    preflight, preflight_pin = _json_artifact(preflight_path)
    upper = _int(preflight["bound"]["upper_lineage_flops"], "RL lineage upper bound")
    require(preflight["status"] == "ok" and preflight["scope"] == rl_accounting.PREFLIGHT_SCOPE
            and preflight["model"]["config"] == plan["model_config"] and preflight["inherited_flops"] == parent["lineage_flops"]
            and upper <= plan["lineage_cap_flops"], "RL built-prompt upper bound or parent exceeds the pinned run cap")
    times["capture"] = _run(root, env, [*commands["capture_after_pinning_preflight"], "--preflight-sha256", preflight_pin,
                                        "--execute", "--isolated-offline"], evidence / "rl-capture.log")
    times["seal"] = _run(root, env, commands["seal"], evidence / "rl-seal.log")
    seal = decision.read_object(evidence / "rl-seal.json")
    seal_path = evidence / "capture/manifest.json"
    require(seal["status"] == "partial" and seal["scope"] == "sealed_rank_streams_pending_audit", "missing stock RL stream seal")
    parent_metadata, _ = _json_artifact(Path(parent["metadata_file"]), parent["metadata_sha256"])
    require(seal_path == seal_path.resolve() and seal_path.is_file(), f"missing or unsafe file: {seal_path}")
    identity = seal["checkpoint_id"]
    require(_identity(identity)[:2] == ("rl", plan["rl_launch"]["output_tag"]), "RL seal names a different output tag")
    record, metadata = _snapshot_checkpoint(base, identity)
    proof = rl_accounting.verify_lineage(seal_path, manifest_sha256=seal["manifest_sha256"],
        source_revision=plan["source_revision"], checkpoint_id=identity,
        checkpoint_sha256=record["checkpoint_sha256"], metadata_sha256=record["metadata_sha256"], metadata=metadata,
        parent_checkpoint_sha256=parent["checkpoint_sha256"], parent_metadata_sha256=parent["metadata_sha256"],
        parent_metadata=parent_metadata, model=preflight["model"],
        world_size=plan["layout"]["world_size"])
    exact = _int(proof["lineage_flops_using_inherited_ledger"], "observed RL lineage FLOPs")
    require(exact <= upper and proof["selected_checkpoint_is_terminal"] and proof["preflight_sha256"] == preflight_pin,
            "RL realized ledger exceeds reserve or differs from the stock seal")
    _write(evidence / "rl-accounting.json", {"schema_version": 1, "tool": "rl-accounting", **proof,
                                            "parent": {k: parent[k] for k in CHECKPOINT_BINDING}})
    return record | {"lineage_flops": exact, "rl_manifest_sha256": proof["manifest_sha256"]}


def execute(plan, manifest, manifest_sha, approval, approval_sha, *,
            allow_downloads=False, isolated_offline=False, wait_for_pretraining=False, root=ROOT):
    reviewed = _authorize(plan, manifest_sha, approval, approval_sha, allow_downloads=allow_downloads,
                          isolated_offline=isolated_offline)
    exploratory = reviewed["scope"] == DEVELOPMENT_EXPLORATION_SCOPE
    if exploratory:
        require(manifest.get("action") == "train" and manifest.get("selection_bound") is False,
                "resolved exploration opt-out differs from the approved manifest")
    require(not wait_for_pretraining or (exploratory and plan["action"] == "train"),
            "--wait-for-pretraining requires an explicit development exploration train approval")
    verification_launcher = plan.get("verification_launcher")
    verification_slot = manifest.get("verification_launcher")
    require((verification_launcher is None) == (verification_slot is None),
            "resolved verification launcher differs from the approved manifest")
    if verification_launcher is not None:
        require(wait_for_pretraining and exploratory, "verification launcher requires approved --wait-for-pretraining")
        path, pin = _pin_path(root, verification_slot)
        require((str(path), pin) == (verification_launcher["path"], verification_launcher["sha256"]),
                "resolved verification launcher differs from the approved manifest")
    qualification = (_fa3_window_qualification(plan, approval.parent, reviewed["fa3_window"])
                     if _needs_fa3_window(plan) else None)
    action = plan["action"]
    if action == "evaluate":
        launcher = plan.get("development_launcher")
        slot = manifest.get("development_launcher")
        require((launcher is None) == (slot is None), "resolved development launcher differs from the approved manifest")
        if launcher is not None:
            path, pin = _pin_path(root, slot)
            require(launcher["path"] == str(path) and launcher["sha256"] == pin,
                    "resolved development launcher differs from the approved manifest")
    _source_gate(root, plan["source_revision"])
    env = _environment(plan)
    base, evidence = Path(plan["cache_dir"]), Path(plan["evidence_dir"])
    require(not evidence.exists(), "evidence directory must be fresh; never resume or overwrite an experiment")
    if action == "prepare":
        require(not base.exists() or (base.is_dir() and not any(base.iterdir())), "fresh preparation requires an empty cache")
    elif action != "evaluate":  # Official capture checks the tokenizer pins before scoring.
        _tokenizer(plan, base)
    stages = plan.get("stages", ())
    for stage in stages:
        model, _ = _checkpoint_paths(base, stage["checkpoint_id"])
        require(not model.parent.exists(), f"output checkpoint tag exists: {model.parent}")
    if action == "rl":
        model, _ = _checkpoint_paths(base, f"rl:{plan['rl_launch']['output_tag']}:1")
        require(not model.parent.exists(), f"RL output checkpoint tag exists: {model.parent}")
    evidence.mkdir(parents=True)
    attempt_path = evidence / "attempt.json"
    attempt = {"scope": "attempt_not_completion_evidence", "manifest_sha256": manifest_sha,
               "approval_sha256": approval_sha, "approval": reviewed, "plan": plan, "allow_downloads": allow_downloads,
               "isolated_offline_operator_attestation": isolated_offline}
    if wait_for_pretraining:
        attempt["wait_for_pretraining"] = True
    _write(attempt_path, attempt)
    attempt_pin = sha256(attempt_path) if wait_for_pretraining or "development_launcher" in plan else None
    if action == "prepare":
        base.mkdir(parents=True, exist_ok=True)
        _write(base / ".focused-preparation.json", {"manifest_sha256": manifest_sha})
    actual_layout = kernel_sha = None
    if action in ("train", "sft", "rl"):
        actual_layout, kernel_sha = _runtime_gate(plan, root, env, evidence)
    if qualification is not None:
        qualified_layout, qualified_kernel = qualification
        require(actual_layout == qualified_layout, "C10 launch hardware or runtime layout differs from native FA3 qualification")
        require(kernel_sha == qualified_kernel, "C10 loaded FA3 kernel differs from native window qualification")
    started = perf_counter()
    times = {}
    result = {k: plan[k] for k in ("schema_version", "run_id", "action", "source_revision", "cache_dir", "lock_sha256")}
    result.update(scope="completed_explicit_experiment_launch", manifest_sha256=manifest_sha, approval_sha256=approval_sha)
    if exploratory:
        result["approval_scope"] = reviewed["scope"]
    if kernel_sha is not None:
        result["fa3_kernel_sha256"] = kernel_sha
    built_verification = recipe_pin = None
    if verification_launcher is not None:
        built_paths, built_verification, recipe_pin, verify_argv = _wrapped_verification(
            plan, attempt, attempt_path, attempt_pin, root, base, evidence, env, times)
        result["input_verification"] = {"receipt": built_verification, "argv": verify_argv,
                                        "attempt": {"path": str(attempt_path), "sha256": attempt_pin}}
    elif action in ("prepare", "train", "sft"):
        for name, argv in plan["commands"].items():
            times[name] = _run(root, env, argv, evidence / f"{name}.log")
        groups = decision.read_object(root / LOCK)["sources"] if action == "prepare" else _verification_groups(plan)
        hash_start = perf_counter()
        built_paths = _verify_built(groups, base)
        times["built_payload_hashes"] = perf_counter() - hash_start
    if wait_for_pretraining:
        wait_start = perf_counter()
        result["pretrain_admission"] = _pretraining_admission(
            plan, root, base, evidence, built_paths, manifest_sha, approval_sha,
            built_verification=built_verification, expected_recipe_pin=recipe_pin)
        times["pretrain_admission_wait"] = perf_counter() - wait_start
        _digest(attempt_path, attempt_pin)
        _source_gate(root, plan["source_revision"])
    if action == "prepare" and manifest["prepare_rl"]:
        names = dict.fromkeys(source for group in rl_accounting.SOURCES.values() for source in group)
        result["prepared_rl_source_fingerprints"] = _fixed_rl_manifest_pins(root, base, names)
    if action in ("train", "sft"):
        result["checkpoints"] = _train_action(plan, manifest, root, env, base, evidence, times)
    elif action == "evaluate":
        result["official_eval"], actual_layout = _evaluate_action(plan, root, env, evidence, times, manifest_sha)
        if attempt_pin is not None:
            _digest(attempt_path, attempt_pin)
            result["attempt"] = {"path": str(attempt_path), "sha256": attempt_pin}
    elif action == "rl":
        result["checkpoints"] = [_rl_action(plan, root, env, base, evidence, times)]
        accounting = evidence / "rl-accounting.json"
        result["rl_accounting"] = {"path": str(accounting), "sha256": sha256(accounting)}
    _source_gate(root, plan["source_revision"])
    _tokenizer(plan, base)
    for key in ("candidate", "seed", "layout", "model_config", "reference_checkpoint_id",
                "selection_bound", "rl_cost", "v9_replay", "sft_v9_max_copies"):
        if key in plan:
            result[key] = plan[key]
    result.update(runtime_layout=actual_layout, phase_elapsed_seconds=times, elapsed_seconds=perf_counter() - started)
    _write(evidence / "result.json", result)
    return result


def _plan_rl_sft_replay(plan, manifest, directory, *, root=ROOT):
    replay = plan.get("v9_replay")
    require(replay is not None and "receipt" not in replay and plan["source_revision_pinned"],
            "V9 replay planning requires an RL-priced draft with explicit source_revision and no selected replay")
    directory = _path(root, str(directory))
    base, evidence = (Path(plan[k]) for k in ("cache_dir", "evidence_dir"))
    require(_disjoint(directory, base) and _disjoint(directory, evidence)
            and all(_disjoint(directory, root / name) for name in (*SOURCE_PATHS, ".git", "configs", "data")),
            "V9 replay needs a fresh directory outside the cache, evidence and inputs")
    _source_gate(root, plan["source_revision"])
    _recipe(root, plan["lock_sha256"])
    _tokenizer(plan, base)
    directory.mkdir(parents=True)
    (stage,) = plan["stages"]
    v9 = stage["user_config"]["mixture"]
    steps = stage["user_config"]["num_iterations"]
    layout = _stage_layout(plan, stage)
    max_batches = steps * layout["accumulation"] + 1
    max_copies = replay["max_copies"]
    env = _environment(plan)
    env["CUDA_VISIBLE_DEVICES"] = ""
    attempts = []
    # A later launch can pin an emitted receipt, so publish only after the
    # post-capture source and lock checks pass.
    chosen = None
    with TemporaryDirectory(dir=directory, prefix=".pending-") as staging:
        staging = Path(staging)
        for copies in range(1, max_copies + 1):
            mixture = ",".join([v9] * copies)
            path = staging / f"v9-x{copies}.json"
            argv = _diagnostic(plan, "exposure-sft", output=path, mixture=mixture, **layout,
                               num_iterations=steps, horizon=steps, max_batches=max_batches)
            elapsed = _run(root, env, argv, path.with_suffix(".log"))
            report, report_pin = _json_artifact(path)
            covered = _v9_replay_covers(report, plan, stage, mixture, layout)
            pin = {"path": str(directory / path.name), "sha256": report_pin}
            stream = report["stream"]
            attempts.append({"copies": copies, "elapsed_seconds": elapsed, "receipt": pin,
                             "inferred_steps": stream["stock_sft_completed_loop_steps_inferred"],
                             "training_comparable_batches_per_rank": stream["training_comparable_through_batch"],
                             "min_emitted_batches_per_rank": stream["min_batches_per_rank"]})
            del report, stream
            if covered:
                chosen = {"copies": copies, "receipt": pin}
                break
        _source_gate(root, plan["source_revision"])
        _recipe(root, plan["lock_sha256"])
        for path in staging.iterdir():
            path.rename(directory / path.name)
    summary = {"run_id": plan["run_id"], "paid_steps": steps, "max_copies": max_copies, "attempts": attempts}
    if chosen:
        _write(directory / "replay-plan.json", summary | {"status": "ok", "selected_copies": chosen["copies"]})
        return manifest | {"sft": manifest["sft"] | {"v9_replay": chosen}}
    _write(directory / "replay-plan.json", summary | {"status": "infeasible"})
    raise ValueError(f"RL-priced SFT infeasible: no V9 replay reaches {steps} updates within {max_copies} copies")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="launch the single resolved action instead of just printing its plan")
    mode.add_argument("--plan-rl-sft-replay", type=Path, metavar="FRESH_DIR",
                      help="measure bounded CPU V9 exposures and print the first feasible RL-priced SFT manifest")
    parser.add_argument("--approval", type=Path, help="independent operator-reviewed approval of the exact manifest")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--allow-downloads", action="store_true", help="authorize network-enabled fresh cache preparation only")
    parser.add_argument("--isolated-offline", action="store_true", help="attest external network-off, no-secrets isolation and immutable inputs")
    parser.add_argument("--wait-for-pretraining", action="store_true",
                        help="on an approved exploration train, wait for stdin byte '1' after verifying inputs")
    args = parser.parse_args(argv)
    try:
        require(args.execute or not any((args.allow_downloads, args.isolated_offline, args.approval, args.approval_sha256,
                                         args.wait_for_pretraining)),
                "authorization flags require --execute")
        manifest_path = args.manifest.resolve(strict=True)
        manifest, manifest_sha = _json_artifact(manifest_path)
        plan = resolve(manifest)
        if args.execute:
            approval = args.approval.resolve(strict=True) if args.approval else None
            result = execute(plan, manifest, manifest_sha, approval, args.approval_sha256,
                             allow_downloads=args.allow_downloads, isolated_offline=args.isolated_offline,
                             wait_for_pretraining=args.wait_for_pretraining)
        elif args.plan_rl_sft_replay is not None:
            result = _plan_rl_sft_replay(plan, manifest, args.plan_rl_sft_replay)
        else:
            result = plan | {"manifest_sha256": manifest_sha, "required_approval_checks": sorted(APPROVAL_CHECKS[plan["action"]])}
            if plan.get("development_exploration_approval_available"):
                result["development_exploration_approval"] = {
                    "scope": DEVELOPMENT_EXPLORATION_SCOPE,
                    "required_approval_checks": sorted(DEVELOPMENT_EXPLORATION_CHECKS),
                }
        print(json.dumps(result, indent=2, allow_nan=False))
    except KeyboardInterrupt as error:
        signum = error.args[0] if isinstance(error, _Terminated) else signal.SIGINT
        parser.exit(128 + signum, f"{parser.prog}: interrupted\n")
    except (OSError, ValueError, IndexError, KeyError, RuntimeError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
