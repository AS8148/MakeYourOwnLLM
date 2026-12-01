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
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from scripts.diagnostics import decision, rl_accounting
from scripts.diagnostics.decision import require, sha256
from scripts.diagnostics.release import SEAL_SHA256
from scripts.diagnostics.runtime import MODEL_TREATMENT_FIELDS, _checkpoint_model_config, source_revision
from scripts.pt_schedule import DEFAULT_MUON_MOMENTUM_WARMUP_STEPS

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
CHECKPOINT_BINDING = ("checkpoint_id", "metadata_sha256")
MINI_RESULT_SCOPE = decision.ARENA_RESULT_SCOPE
ACTION_FIELDS = {
    "prepare": (("workers", "prepare_rl"), ()),
    "train": ((*LINEAGE, "pt", "sft"), ("reference_checkpoint_id", "selection_bound", "model_context", "model_treatment", "mini")),
    "sft": ((*LINEAGE, "parent", "sft", "reference_checkpoint_id"), ("selection_bound", "model_context", "model_treatment")),
    "evaluate": (("layout", "checkpoint", "development"),
                 ("reference_checkpoint_id", "strata_prerun", "strata_preruns", "development_launcher")),
    "rl": ((*LINEAGE, "parent", "rl", "reference_checkpoint_id"), ("model_context", "model_treatment")),
}
APPROVAL_CHECKS = {
    "prepare": {"fresh_cache_and_storage"},
    "train": {"legal_inputs", "D01_selected_path_and_runtime", "D02_endpoint_exposure", "D03_measured_systems", "D04_replay_layout", "immutable_inputs", "occupied_time_and_release_reserve"},
    "sft": {"legal_inputs", "D01_selected_path_and_runtime", "D02_endpoint_exposure", "D03_measured_systems", "D04_replay_layout", "immutable_inputs", "occupied_time_and_release_reserve"},
    "evaluate": {"development_only_before_freeze", "checkpoint_and_reference_preregistered", "immutable_inputs", "external_offline_isolation"},
    "rl": {"legal_inputs", "D01_selected_path_and_runtime", "D06_usable_credit", "immutable_inputs", "occupied_time_and_release_reserve", "external_offline_isolation"},
}
MINI_RL_APPROVAL_CHECKS = (APPROVAL_CHECKS["rl"] - {"D06_usable_credit"}) | {"native_fixed_rl_geometry"}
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


def _check_built_sources(base, sources, *, complement_train_count=None):
    for kind, pins in sources.items():
        directory = base / "data" if kind == "pretrain" else base / "data" / kind
        for name, expected in pins.items():
            path = directory / name / "manifest.json"
            require(path.is_file(), f"missing built source manifest: {path}")
            built = decision.read_object(path)
            require(built.get("fingerprint") == expected,
                    f"built source fingerprint differs from the locked {kind} source: {path}")
            if complement_train_count is not None and (kind, name) == ("sft", COMPLEMENT):
                require(built["counts"]["train"] == complement_train_count,
                        "expansion train count differs from the built complement")


def _model_treatment(value):
    require(isinstance(value, dict), "model_treatment must be an object")
    _fields(value, (), MODEL_TREATMENT_FIELDS)
    treatment = {}
    for name in MODEL_TREATMENT_FIELDS:
        if name not in value:
            continue
        setting = value[name]
        if name == "qk_norm":
            require(type(setting) is bool, "model_treatment.qk_norm must be a boolean")
        elif not (name in ("rope_base", "logit_softcap") and setting is None):
            require(type(setting) in (int, float), f"model_treatment.{name} must be numeric"
                    + (" or null" if name in ("rope_base", "logit_softcap") else ""))
        treatment[name] = setting
    return treatment


@cache
def _model_details(candidate, model_context=DEFAULT_MODEL_CONTEXT, treatment=(), head_dim=128):
    # Planning must not initialize CUDA's optional kernel downloader or materialize weights.
    with patch.dict(os.environ, OFFLINE | {"CUDA_VISIBLE_DEVICES": ""}), redirect_stdout(sys.stderr):
        import torch
        from nanochat.gpt import GPT, build_model_config, build_scaling_reference_config, model_architecture_argv

        spec = {"max_seq_len": model_context, "window_pattern": "L"} | CANDIDATES[candidate] | dict(treatment)
        spec["head_dim"] = head_dim
        spec["aspect_ratio"] = spec["aspect_ratio"] * head_dim // 128
        config = build_model_config(**spec)
        reference_config = build_scaling_reference_config(config, aspect_ratio=spec["aspect_ratio"])
        with torch.device("meta"):
            model = GPT(config)
            reference = model if config == reference_config else GPT(reference_config)
        counts = model.num_scaling_params()
        reference_counts = reference.num_scaling_params()
        scaling, ref = (c["transformer_matrices"] + c["lm_head"] for c in (counts, reference_counts))
        flops = _int(model.estimate_flops(), "model FLOPs per position")
        parameter_names = frozenset(name for name, _ in model.named_parameters())
    spec.update({name: getattr(config, name) for name, _ in treatment})
    argv = model_architecture_argv(**spec)
    for name, value in {
        "aspect-ratio": spec["aspect_ratio"], "head-dim": spec["head_dim"], "max-seq-len": config.sequence_len,
        "window-pattern": config.window_pattern, "n-kv-head": config.n_kv_head, "mlp-type": config.mlp_type,
    }.items():
        if f"--{name}" not in argv:
            argv.extend((f"--{name}", str(value)))
    return asdict(config), flops, argv, 0.28 * (scaling / ref), parameter_names, counts["total"]


def _model(candidate):
    return _model_details(candidate, DEFAULT_MODEL_CONTEXT, ())[:4]


def _check_model_layout(config, layout):
    import torch
    from nanochat.gpt import _validate_qk_scale

    _validate_qk_scale(config["qk_scale"], getattr(torch, layout["dtype"]))


def _sft_recipe(options, lock):
    recipe = options["recipe"]
    v9 = lock["sft_mixture"]["spec"]
    parts = v9.split(",")
    names = [part.split(":", 1)[0] for part in parts]
    require(recipe in ("v9", "v9-quarter", "coverage", "repeat", "expansion", "locked-aliases"), f"unknown SFT recipe: {recipe!r}")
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
    if recipe not in ("v9", "v9-quarter"):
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
            window = _fields(observe["telemetry"], ("start", "steps"), ("update_elements", "gradient_names"))
            start = _int(window["start"], "telemetry start", 0)
            length = _int(window["steps"], "telemetry steps")
            require(start < steps and length <= 200, "telemetry window must start within planned updates and sample at most 200")
            flags |= dict(diagnostics_run_id=plan["run_id"], telemetry=str(evidence / f"{stage}-metrics.jsonl"),
                          telemetry_start=start, telemetry_steps=length)
            if "update_elements" in window:
                elements = _int(window["update_elements"], "telemetry update_elements", 0)
                require(elements <= 4096, "telemetry update_elements must be at most 4096")
                flags["telemetry_update_elements"] = elements
            if "gradient_names" in window:
                names = window["gradient_names"]
                require(isinstance(names, list) and names
                        and all(isinstance(name, str) and re.fullmatch(r"[^,\0\s]+", name) for name in names)
                        and len(set(names)) == len(names),
                        "telemetry gradient_names must list unique, nonempty literal names without whitespace or commas")
                flags["telemetry_gradient_names"] = ",".join(names)
        if "consumed_max_steps" in observe:
            require(_int(observe["consumed_max_steps"], "consumed_max_steps") == steps,
                    "terminal consumed receipt requires consumed_max_steps equal to planned steps")
    if plan.get("selection_bound") or "mini" in plan or (observe is not None and "consumed_max_steps" in observe):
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
    mini = plan.get("mini")
    if mini is not None:
        require(options["recipe"] == "v9-quarter" and load == 1, "mini SFT requires its V9-quarter view and warm optimizer")
    else:
        require(options["recipe"] != "v9-quarter", "V9-quarter is only for the mini arena")
    require(source in ("base", "sft") and tag != parent_tag, "SFT needs a distinct output tag and an explicit base/SFT parent")
    flags = dict(source=source, model_tag=parent_tag, model_step=parent_step, output_tag=tag, mixture=mixture,
                 max_seq_len=seq_len, matrix_lr=0.02, load_optimizer=load,
                 init_lr_frac=float(init_lr_frac), warmup_ratio=0.0, warmdown_ratio=0.5, final_lr_frac=0.0,
                 val_every=-1, eval_every=200, eval_tokens=10 * 524288)
    if mini is not None:
        flags.update(_mini_view_flags(mini), eval_every=-1, eval_tokens=mini["sft_eval_tokens"])
        _check_eval_tokens(flags["eval_tokens"], micro, seq_len, plan["layout"]["world_size"], "sft_eval_tokens")
    stage = _training_stage(plan, "sft", tag=tag, steps=steps, batch=SFT_BATCH, micro=micro, accumulation=accumulation,
                            flags=flags, data={"sft": sources}, parent=parent, observe=options.get("observe"))
    return stage | {"shortfall_flops": shortfall}


def _train(plan, manifest, lock, architecture, decay):
    pt = _fields(manifest["pt"], ("tag", "device_batch_size"),
                 ("cap_flops", "steps", "from_lineage_cap", "matrix_lr", "matrix_optimizer", "matrix_weight_decay",
                  "muon_momentum_warmup_steps", "warmdown_ratio", "observe", "save_every"))
    require(len(pt.keys() & {"cap_flops", "steps", "from_lineage_cap"}) == 1,
            "PT needs exactly one of cap_flops, steps or from_lineage_cap")
    tag = _tag(pt["tag"])
    sft_options = manifest["sft"]
    exposure = _sft_exposure(plan, sft_options, "base")
    sft_steps, _, sft_seq_len = exposure
    mini = plan.get("mini")
    context = plan["model_config"]["sequence_len"]
    pt_batch = PT_TOKENS_PER_UPDATE // context if mini is None else mini["pt_batch_size"]
    pt_tokens = pt_batch * context
    rate = plan["flops_per_position"]
    per_update = rate * pt_tokens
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
    warmdown_ratio = pt.get("warmdown_ratio", 0.65)
    require(type(warmdown_ratio) in (int, float) and 0 <= warmdown_ratio <= 1,
            "pt.warmdown_ratio must be a finite number in [0, 1]")
    matrix_optimizer = pt.get("matrix_optimizer", "muon")
    require(matrix_optimizer in ("muon", "adamw"), "pt.matrix_optimizer must be muon or adamw")
    if matrix_optimizer == "adamw":
        require(mini is None, "mini arena uses warm Muon PT and SFT")
        require("muon_momentum_warmup_steps" not in pt, "pt.muon_momentum_warmup_steps is only for Muon PT")
        require("matrix_lr" in pt, "AdamW PT requires explicit pt.matrix_lr")
        weight_decay = pt.get("matrix_weight_decay")
        require(type(weight_decay) in (int, float) and 0 <= weight_decay <= sys.float_info.max,
                "AdamW PT requires finite nonnegative pt.matrix_weight_decay")
        optimizer_flags = dict(matrix_optimizer="adamw", matrix_weight_decay=float(weight_decay))
    else:
        require("matrix_weight_decay" not in pt, "pt.matrix_weight_decay is only for AdamW PT")
        default_warmup = DEFAULT_MUON_MOMENTUM_WARMUP_STEPS if mini is None else min(40, steps - round(steps * warmdown_ratio))
        muon_warmup = _int(pt.get("muon_momentum_warmup_steps", default_warmup), "pt.muon_momentum_warmup_steps", 0)
        optimizer_flags = dict(weight_decay=decay / math.sqrt(pt_tokens / PT_TOKENS_PER_UPDATE))
        if muon_warmup != DEFAULT_MUON_MOMENTUM_WARMUP_STEPS:
            optimizer_flags["muon_momentum_warmup_steps"] = muon_warmup
    lr = pt.get("matrix_lr", 0.02)
    require(type(lr) in (int, float) and 0 < lr <= sys.float_info.max, "matrix_lr must be finite and positive")
    lr = float(lr)
    flags = dict(model_tag=tag, seed=plan["seed"], mixture=str(MIXTURE), matrix_lr=lr,
                 scalar_lr=0.5, warmup_steps=40, warmdown_ratio=float(warmdown_ratio), final_lr_frac=0.05,
                 eval_every=250, eval_tokens=20 * 524288, sample_every=-1, **optimizer_flags)
    if mini is not None:
        flags.update(_mini_view_flags(mini), eval_every=steps, eval_tokens=mini["pt_eval_tokens"])
        _check_eval_tokens(flags["eval_tokens"], micro, context, plan["layout"]["world_size"], "pt_eval_tokens")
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


def _check_eval_tokens(tokens, micro, context, world, name):
    require(tokens >= micro * context * world, f"mini.{name} must cover at least one validation microbatch per rank")


def _mini_view_flags(mini):
    return {"train_view": mini["train_view"]["path"], "train_view_sha256": mini["train_view"]["sha256"]}


def _mini_train(plan, manifest, root, lock):
    from scripts.mini_views import read_view

    mini = _fields(manifest["mini"], ("head_dim", "pt_batch_size", "train_view", "pt_eval_tokens", "sft_eval_tokens"),
                   ("replay",))
    head_dim = mini["head_dim"]
    require(type(head_dim) is int and head_dim in (32, 64), "mini.head_dim must be 32 or 64")
    require(plan["selection_bound"] is False, "mini arena results are for development only")
    path, pin = _pin_path(root, mini["train_view"])
    require(_disjoint(path, Path(plan["evidence_dir"])), "mini view must be separate from launch evidence")
    with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": plan["cache_dir"]}):
        read_view(path, pin, kind="pt", fingerprints=lock["sources"]["pretrain"])
        _, sft = _sft_recipe({"recipe": "v9"}, lock)
        read_view(path, pin, kind="sft", fingerprints=sft)
    plan["mini"] = {key: _int(mini[key], f"mini.{key}") for key in ("pt_batch_size", "pt_eval_tokens", "sft_eval_tokens")}
    plan["mini"].update(head_dim=head_dim, train_view={"path": str(path), "sha256": pin})
    if "replay" in mini:
        replay = _fields(mini["replay"], ("pt", "sft"))
        plan["mini_replay"] = {}
        for kind, slot in replay.items():
            path, pin = _pin_path(root, slot)
            require(_disjoint(path, Path(plan["evidence_dir"])), "mini replay must be separate from launch evidence")
            plan["mini_replay"][kind] = {"path": str(path), "sha256": pin}
    return head_dim


def _mini_replay_commands(plan):
    commands = {}
    for stage, kind in zip(plan["stages"], ("pt", "sft"), strict=True):
        flags = stage["user_config"]
        steps = flags["num_iterations"]
        layout = _stage_layout(plan, stage)
        commands[f"replay_{kind}"] = _diagnostic(
            plan, f"exposure-{kind}", mixture=flags["mixture"], **layout, **_mini_view_flags(plan["mini"]),
            horizon=steps, max_batches=steps * layout["accumulation"] + 1,
            num_iterations=steps if kind == "sft" else None,
        )
    plan["commands"] = commands


def _mini_replay(plan, stage, kind, mixture, root):
    from scripts.diagnostics.exposure import _hash_json, _validate_batch_digest, _view_inputs
    from scripts.mini_views import read_view

    _, _, receipt = _read_pin(root, plan["mini_replay"][kind])
    flags = stage["user_config"]
    layout = _stage_layout(plan, stage)
    steps, accumulation = flags["num_iterations"], layout["accumulation"]
    paid = steps * accumulation
    base = kind == "pt"
    loader_stage = "base" if base else "sft"
    require(type(receipt.get("schema_version")) is int and receipt["schema_version"] == 1
            and receipt.get("tool") == f"exposure-{kind}" and receipt.get("stage") == loader_stage
            and receipt.get("basis") == "emitted" and receipt.get("status") == "ok"
            and receipt.get("resume", False) is None and receipt.get("source_revision") == plan["source_revision"]
            and receipt.get("layout") == layout
            and all(type(value) is int for value in receipt["layout"].values()),
            f"mini {kind} replay must be a fresh emitted trace for the exact source revision and layout")
    sources = stage["data"]["pretrain" if base else "sft"]
    view = read_view(flags["train_view"], flags["train_view_sha256"], kind=kind, fingerprints=sources)
    require((list(view.mixture.items()) if base else view.mixture) == mixture,
            f"mini {kind} view mixture differs from the launched mixture")
    expected_inputs = _view_inputs(mixture, view, plan["tokenizer_sha256"], plan["token_bytes_sha256"])
    inputs, inputs_sha = receipt.get("inputs"), receipt.get("inputs_sha256")
    require(isinstance(inputs, dict) and decision.digest(inputs_sha)
            and _hash_json(inputs) == inputs_sha == _hash_json(expected_inputs),
            f"mini {kind} replay must bind the exact input descriptor (view, ordered mixture and tokenizer)")

    stream = receipt.get("stream")
    require(isinstance(stream, dict), f"mini {kind} replay is missing its emitted stream")
    through, emitted = stream.get("training_comparable_through_batch"), stream.get("min_batches_per_rank")
    require(type(stream.get("first_retained_batch")) is int and stream["first_retained_batch"] == 1
            and type(through) is int and through >= paid and through % accumulation == 0
            and type(emitted) is int and emitted == through + 1,
            f"mini {kind} replay must cover the paid endpoint and one native lookahead")
    if not base:
        cap = receipt.get("stock_sft_num_iterations")
        inferred = stream.get("stock_sft_completed_loop_steps_inferred")
        require(type(cap) is int and cap == steps and type(inferred) is int and inferred == steps and through == paid,
                "mini SFT replay must use the exact training cap and native stopping boundary")

    shared = through > paid
    endpoints = (paid, through) if shared else (paid,)
    positions_per_batch = layout["seq_len"] * layout["microbatch"]
    horizons = stream.get("horizons")
    require(isinstance(horizons, dict), f"mini {kind} replay is missing its declared milestones")
    for end in endpoints:
        milestone = horizons.get(str(end // accumulation))
        require(isinstance(milestone, dict) and milestone.get("emitted_prefix_observed") is True
                and milestone.get("native_lookahead_observed") is True and milestone.get("beyond_stock_stop") is False
                and milestone.get("requested_padded_positions") == end * positions_per_batch * layout["world_size"],
                f"mini {kind} replay lacks an exact paid/lookahead milestone at step {end // accumulation}")
    ranks = stream.get("per_rank")
    require(isinstance(ranks, dict) and ranks.keys() == {str(i) for i in range(layout["world_size"])},
            f"mini {kind} replay has the wrong ranks")
    expected = {}
    lookahead_key = str(paid + 1)
    for rank, row in ranks.items():
        require(isinstance(row, dict) and type(row.get("batches_replayed")) is int and row["batches_replayed"] == emitted,
                f"mini {kind} replay has the wrong emitted batch count on rank {rank}")
        rank_horizons = row.get("horizons")
        require(isinstance(rank_horizons, dict), f"mini {kind} replay has no milestones on rank {rank}")
        for end in endpoints:
            snapshot = rank_horizons.get(str(end // accumulation))
            require(isinstance(snapshot, dict) and snapshot.get("padded_input_positions") == end * positions_per_batch
                    and snapshot.get("padded_target_positions") == end * positions_per_batch,
                    f"mini {kind} replay lacks the exact milestone on rank {rank} at step {end // accumulation}")
        if not base:
            stop, terminal = row.get("first_stop_flag_batch"), row.get("terminal_state")
            # A stop flag on the first batch of an accumulation prevents that update.
            require(type(stop) is int and paid - accumulation + 1 < stop <= paid
                    and isinstance(terminal, dict) and terminal.get("last_step") is True
                    and terminal.get("approx_progress") == emitted / paid,
                    f"mini SFT replay has the wrong native stop or cap progress on rank {rank}")
        batches = row.get("batch_digests")
        require(isinstance(batches, dict) and len(batches) == emitted,
                f"mini {kind} replay has the wrong digest count on rank {rank}")
        bounded = {} if shared else batches
        key = lookahead_key
        try:
            lookahead = batches[key]
            _validate_batch_digest(lookahead, loader_stage)
            for i in range(1, paid + 1):
                key = str(i)
                digest = batches[key]
                _validate_batch_digest(digest, loader_stage)
                if shared:
                    bounded[key] = digest
        except (KeyError, ValueError) as exc:
            raise ValueError(f"mini {kind} replay is missing or has a malformed digest on rank {rank}, batch {key}") from exc
        if not shared:
            bounded.pop(lookahead_key)
        expected[rank] = (bounded, lookahead)
    return inputs_sha, view.identity, expected


def _checkpoint_paths(base, identity):
    stage, tag, step = _identity(identity)
    directory = base / STAGES[stage] / tag
    require(directory == directory.resolve(), f"unsafe checkpoint directory: {directory}")
    return directory / f"model_{step:06d}.pt", directory / f"meta_{step:06d}.json"


def _snapshot_checkpoint(base, identity, *, arena=False):
    model, metadata = _checkpoint_paths(base, identity)
    info = model.stat()
    require(model == model.resolve() and stat.S_ISREG(info.st_mode) and info.st_size > 0,
            f"missing exact checkpoint file: {model}")
    meta, metadata_sha = _json_artifact(metadata)
    record = dict(checkpoint_id=identity, metadata_sha256=metadata_sha)
    if arena:
        record["model_file_identity"] = list(decision._stat_identity(info))
    return record, meta


def _require_arena_weights(checkpoint):
    model = Path(checkpoint["model_file"])
    require(list(decision._stat_identity(model.stat())) == checkpoint["model_file_identity"],
            f"arena checkpoint weights changed since completion: {model}")


def _checkpoint(root, base, slot, revision, *, allow_mini=False):
    _fields(slot, ("result", *CHECKPOINT_BINDING))
    _, result_pin, result = _read_pin(root, slot["result"])
    mini = result.get("scope") == MINI_RESULT_SCOPE
    require(result.get("schema_version") == 1
            and (result.get("scope") == "completed_explicit_experiment_launch" or (allow_mini and mini))
            and result.get("action") in ("train", "sft", "rl") and result.get("source_revision") == revision
            and result.get("lock_sha256") == SEAL_SHA256 and result.get("cache_dir") == str(base),
            "checkpoint must bind a completed pinned launch in this cache, checkout and lock")
    pins = {key: slot[key] for key in CHECKPOINT_BINDING}
    record = next((r for r in result["checkpoints"] if all(r.get(k) == v for k, v in pins.items())), None)
    require(record is not None, "checkpoint/metadata pins do not match the completed launch")
    model, path = _checkpoint_paths(base, pins["checkpoint_id"])
    require(decision.digest(pins["metadata_sha256"]), "invalid checkpoint metadata digest")
    require(model == model.resolve() and model.is_file(), f"missing exact checkpoint: {model}")
    meta, _ = _json_artifact(path, pins["metadata_sha256"])
    stage, tag, step = _identity(pins["checkpoint_id"])
    tail = meta["compute_ledger"]["stages"][-1]
    require(meta.get("step", tail.get("step") if stage == "rl" else None) == step and tail["step"] == step
            and tail["model_tag"] == tag and tail["stage"] == ("base_train" if stage == "base" else stage)
            and meta["model_config"] == result["model_config"], "checkpoint metadata identity or model config mismatch")
    config = meta["model_config"]
    require(isinstance(config, dict) and set(MODEL_TREATMENT_FIELDS) <= config.keys(),
            "checkpoint metadata does not record the complete model treatment")
    with patch.dict(os.environ, OFFLINE | {"CUDA_VISIBLE_DEVICES": ""}), redirect_stdout(sys.stderr):
        _checkpoint_model_config(config)
    _model_treatment({name: result["model_config"][name] for name in MODEL_TREATMENT_FIELDS})
    exact = _int(record["lineage_flops"], "recorded exact lineage FLOPs")
    require(exact <= CAP and decision.number(meta["compute_ledger"]["train_flops"])
            and meta["compute_ledger"]["train_flops"] <= CAP, "parent ledger exceeds the strict cap")
    if stage != "rl":
        require(meta["compute_ledger"]["train_flops"] == exact, "stock PT/SFT ledger differs from recorded exact charge")
    checkpoint = pins | {"lineage_flops": exact, "model_file": str(model), "metadata_file": str(path),
                         "candidate": result["candidate"], "seed": result["seed"], "layout": result["layout"],
                         "model_config": config, "result_sha256": result_pin,
                         "originating_run_id": _tag(result["run_id"]), "reference_checkpoint_id": result.get("reference_checkpoint_id"),
                         "selection_bound": result.get("selection_bound", False),
                         "matrix_optimizer": meta.get("matrix_optimizer", "muon")}
    if mini:
        checkpoint.update(mini=result["mini"], model_file_identity=record["model_file_identity"])
        _require_arena_weights(checkpoint)
    return checkpoint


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
    require(_identity(identity)[0] == "rl" and decision.digest(record.get("metadata_sha256")),
            "RL result lacks a valid terminal checkpoint binding")
    path, pin, ledger = _read_pin(root, result["rl_accounting"])
    limit = _int(result.get("sft_v9_max_copies"), "preregistered RL sft_v9_max_copies")
    parent = plan["parent"]
    expected_parent = {k: parent[k] for k in CHECKPOINT_BINDING}
    require(ledger.get("parent") == expected_parent,
            "RL charge must come from the exact same SFT parent checkpoint and metadata")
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
    if "mini" in plan and plan["action"] == "train":
        tested = receipt.get("observations", {}).get("training_batch_size")
        needed = max(stage["user_config"]["device_batch_size"] for stage in plan["stages"])
        require(type(tested) is int and tested >= needed, "C10 qualification must cover the largest arena training microbatch")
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


def _prepare(plan, manifest, root):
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


def _rl(plan, options, lock, parent, evidence, root):
    mini = "mini" in plan
    extras = ("preflight", "runtime_qualification") if mini else ("sft_v9_max_copies",)
    _fields(options, ("tag", "math_tokens", "code_tokens", "data_fingerprints"), extras)
    if "sft_v9_max_copies" in options:
        plan["sft_v9_max_copies"] = _int(options["sft_v9_max_copies"], "preregistered RL sft_v9_max_copies")
    budget = {domain: _int(options[f"{domain}_tokens"], f"{domain}_tokens", 0) for domain in rl_accounting.DOMAINS}
    require(0 < sum(budget.values()) < 2**53, "RL needs a positive combined integer budget below 2**53")
    if mini:
        require(all(budget.values()), "mini arena requires both fixed RL domains")
        require(plan["layout"]["device"] == "cuda" and plan["layout"]["world_size"] == 1
                and plan["layout"]["dtype"] == "bfloat16", "mini fixed RL qualification requires one BF16 CUDA rank")
        if any(name in options for name in extras):
            plan["rl_qualification"] = {}
            for name in extras:
                require(name in options, "mini fixed RL needs both preflight and runtime qualification pins")
                path, pin = _pin_path(root, options[name])
                require(_disjoint(path, evidence), "mini RL proof must be separate from launch evidence")
                plan["rl_qualification"][name] = {"path": str(path), "sha256": pin}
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
        "parent_checkpoint_id": parent["checkpoint_id"],
        "parent_metadata_sha256": parent["metadata_sha256"], "tokenizer_sha256": lock["tokenizer_sha256"],
        "output_tag": tag, "world_size": world, "budget": budget, "data_fingerprints": sources,
        "device_type": plan["layout"]["device"], "stock_run": "dummy", "save_every": 100,
    }
    preflight_path = plan.get("rl_qualification", {}).get("preflight", {}).get("path", evidence / "rl-preflight.json")
    plan["commands"] = {
        "preflight": _diagnostic(plan, "rl-accounting-preflight", output=evidence / "rl-preflight.json", launch=evidence / "rl-launch.json"),
        "capture_after_pinning_preflight": _diagnostic(plan, "rl-accounting-capture", world=world,
            launch=evidence / "rl-launch.json", capture_dir=evidence / "capture", preflight=preflight_path),
        "seal": _diagnostic(plan, "rl-accounting-seal", output=evidence / "rl-seal.json", launch=evidence / "rl-launch.json",
                            capture_dir=evidence / "capture"),
    }
    if mini:
        backend = "fa3" if plan["layout"]["backend"] == "FA3" else "sdpa"
        plan["commands"]["qualify_after_pinning_preflight"] = _diagnostic(
            plan, "rl-accounting-qualify", launch=evidence / "rl-launch.json",
            preflight=preflight_path, attention_backend=backend,
        )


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
        _prepare(plan, manifest, root)
        plan["data"] = lock["sources"]
        return plan
    plan["layout"] = _layout(manifest["layout"])
    if action in ("train", "sft"):
        selection_bound = manifest.get("selection_bound", "mini" not in manifest and "reference_checkpoint_id" in manifest)
        require(type(selection_bound) is bool, "selection_bound must be a boolean")
        plan["selection_bound"] = selection_bound
        if action == "train" and manifest.get("selection_bound") is False:
            plan["development_exploration_approval_available"] = True
    if "reference_checkpoint_id" in manifest:
        _identity(manifest["reference_checkpoint_id"])
        plan["reference_checkpoint_id"] = manifest["reference_checkpoint_id"]
    if action == "evaluate":
        suite, panel = _suite(root, manifest["development"], base, evidence)
        checkpoint = _checkpoint(root, base, manifest["checkpoint"], revision, allow_mini=True)
        _check_model_layout(checkpoint["model_config"], plan["layout"])
        require(plan["run_id"] == checkpoint["originating_run_id"],
                "evaluation run_id must be the originating checkpoint's run_id; use a separate evidence directory")
        if checkpoint["selection_bound"] or checkpoint["reference_checkpoint_id"] is not None:
            require(plan.get("reference_checkpoint_id") == checkpoint["reference_checkpoint_id"],
                    "evaluation must keep the completed branch's preregistered reference")
        require(plan.get("reference_checkpoint_id") != checkpoint["checkpoint_id"], "development comparison cannot reference itself")
        plan.update(checkpoint=checkpoint, development=dict(path=str(suite), panel_sha256=panel["panel_sha256"]),
                    candidate=checkpoint["candidate"], seed=checkpoint["seed"], model_config=checkpoint["model_config"])
        if "mini" in checkpoint:
            plan["mini"] = checkpoint["mini"]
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
            model=checkpoint["checkpoint_id"],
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
    parent = None if action == "train" else _checkpoint(root, base, manifest["parent"], revision, allow_mini=action == "rl")
    head_dim = _mini_train(plan, manifest, root, lock) if "mini" in manifest else 128
    context_default = DEFAULT_MODEL_CONTEXT
    if parent is not None and "mini" in parent:
        plan["mini"] = parent["mini"]
        head_dim = plan["mini"]["head_dim"]
        context_default = parent["model_config"]["sequence_len"]
    model_context = _int(manifest.get("model_context", context_default), "model_context", 2)
    if "mini" not in plan:
        require(PT_TOKENS_PER_UPDATE % model_context == 0, "model_context must divide the fixed PT token batch")
    declared = _model_treatment(manifest.get("model_treatment", {}))
    treatment = declared
    if parent is not None:
        treatment = _model_treatment({name: parent["model_config"][name] for name in MODEL_TREATMENT_FIELDS})
        require(all(treatment[name] == setting for name, setting in declared.items()),
                "declared model_treatment differs from pinned parent model config")
    config, flops, architecture, decay, parameter_names, parameters = _model_details(
        candidate, model_context, tuple(treatment.items()), head_dim)
    _check_model_layout(config, plan["layout"])
    plan.update(candidate=candidate, seed=seed, model_config=config.copy(), flops_per_position=flops, lineage_cap_flops=line_cap)
    if "mini" in plan:
        plan["trainable_parameters"] = parameters
    if declared:
        plan["model_treatment"] = {name: config[name] for name in declared}
    if action == "train":
        _train(plan, manifest, lock, architecture, decay)
        if "mini" in plan:
            _mini_replay_commands(plan)
    else:
        require((parent["candidate"], parent["seed"], parent["model_config"]) == (candidate, seed, config),
                "parent candidate, seed or model config differs from plan")
        plan.update(parent=parent, model_config=parent["model_config"])
        if action == "rl":
            _rl(plan, manifest["rl"], lock, parent, evidence, root)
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
    for stage in plan["stages"]:
        selectors = stage["user_config"].get("telemetry_gradient_names")
        if selectors is not None:
            unknown = sorted(set(selectors.split(",")) - parameter_names)
            require(not unknown, f"{stage['checkpoint_id']} telemetry gradient_names has unknown model parameters: {', '.join(unknown)}")
    require(plan.get("reference_checkpoint_id") not in {s["checkpoint_id"] for s in plan["stages"]}, "reference cannot be this branch")
    return plan


def _approval_checks(plan):
    action = plan["action"]
    return MINI_RL_APPROVAL_CHECKS if action == "rl" and "mini" in plan else APPROVAL_CHECKS[action]


def _authorize(plan, manifest_sha, approval, approval_sha, *, allow_downloads, isolated_offline):
    action = plan["action"]
    require(plan["source_revision_pinned"], "execution requires an explicit source_revision in the manifest")
    if "v9_replay" in plan:
        require("receipt" in plan["v9_replay"], "RL-priced SFT execution requires a successful pinned V9 replay")
    if "mini" in plan and action in ("train", "rl"):
        key = "mini_replay" if action == "train" else "rl_qualification"
        require(key in plan, f"mini {action} execution requires pinned {key.replace('_', ' ')} evidence")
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
    checks = DEVELOPMENT_EXPLORATION_CHECKS if exploratory else _approval_checks(plan)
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


def _run(root, env, argv, log):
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
            child = subprocess.Popen(argv, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT,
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
    if _needs_fa3_window(plan) or ("mini" in plan and requested["backend"] == "FA3"):
        args.append("fa3-window")
    _run(root, env, args, path)
    proof = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    _require_runtime_layout(requested, proof["layout"])
    return proof["layout"], proof["fa3_kernel_sha256"]


def _require_runtime_layout(requested, observed):
    require(observed["device_type"] == requested["device"] and observed["dtype"] == f"torch.{requested['dtype']}"
            and observed["backend"] == requested["backend"] and observed["world_size"] == requested["world_size"],
            "runtime layout differs from plan; no automatic backend or dtype fallback")


def _tokenizer(plan, base):
    _digest(base / "tokenizer/tokenizer.pkl", plan["tokenizer_sha256"])
    _digest(base / "tokenizer/token_bytes.pt", plan["token_bytes_sha256"])



def _require_optimizer_shards(base, identity, world):
    model, _ = _checkpoint_paths(base, identity)
    step = _identity(identity)[2]
    expected = {f"optim_{step:06d}_rank{rank}.pt" for rank in range(world)}
    require({p.name for p in model.parent.glob(f"optim_{step:06d}_rank*.pt")} == expected,
            f"wrong optimizer shard roster for {identity}; refusing a fresh-state fallback")
    for name in sorted(expected):
        path = model.parent / name
        require(path == path.resolve() and path.is_file() and path.stat().st_size > 0, f"missing or unsafe optimizer shard: {path}")


def _consumed_pins(plan, stage, kind, step, metadata_sha, replay=None):
    directory = stage["user_config"].get("consumed_receipts")
    if directory is None:
        return []
    layout = _stage_layout(plan, stage)
    inputs = {"schema_version": 1, "basis": "consumed", "stage": kind, "start_step": 0, "completed_step": step,
              "layout": layout, "run_id": plan["run_id"], "source_revision": plan["source_revision"]}
    inputs_sha = None
    pins = []
    for rank in range(layout["world_size"]):
        path = Path(directory) / f"consumed_{kind}_{step:06d}_rank{rank}.json"
        row, digest = _json_artifact(path)
        require(type(row.get("rank")) is int and row["rank"] == rank
                and all(row.get(key) == value for key, value in inputs.items()),
                f"consumed evidence does not bind the launched rank, layout and endpoint: {path}")
        require(row.get("checkpoint_meta_sha256") == metadata_sha,
                f"saved metadata differs from the consumed checkpoint seal: {path}")
        rank_inputs_sha = row.get("inputs_sha256")
        require(decision.digest(rank_inputs_sha) and (inputs_sha is None or rank_inputs_sha == inputs_sha),
                f"consumed rank evidence does not bind the same input descriptor: {path}")
        if replay is not None:
            expected_inputs, expected_view, expected_ranks = replay
            expected, lookahead = expected_ranks[str(rank)]
            require(rank_inputs_sha == expected_inputs and row.get("train_view") == expected_view
                    and row.get("batch_digests") == expected
                    and row.get("lookahead_batch_digest") == lookahead,
                    f"mini {kind} consumed tensors differ from the pinned replay on rank {rank}")
        inputs_sha = rank_inputs_sha
        pins.append({"path": str(path), "sha256": digest})
        del row  # Release this rank's tensor digests before decoding the next rank.
    return pins


def _checked_stage(plan, stage, base, parent_meta, pretrain_mixture, replay=None):
    identity = stage["checkpoint_id"]
    kind, tag, step = _identity(identity)
    record, meta = _snapshot_checkpoint(base, identity, arena="mini" in plan)
    consumed = _consumed_pins(plan, stage, kind, step, record["metadata_sha256"], replay)
    if consumed:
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
    _require_optimizer_shards(base, identity, plan["layout"]["world_size"])
    return record | {"lineage_flops": total}, meta


def _train_inputs(plan, manifest, root, base):
    """Check both stages before launch and resolve the stock PT mixture only once."""
    complement_train_count = manifest["sft"].get("complement_train_count")
    pretrain_mixture, replays = None, {}
    with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(base)}):
        for stage in plan["stages"]:
            _check_built_sources(base, stage["data"], complement_train_count=complement_train_count)
            kind, _, _ = _identity(stage["checkpoint_id"])
            mixture = stage["user_config"]["mixture"]
            if kind == "base":
                from nanochat.dataset import load_mixture

                mixture = pretrain_mixture = load_mixture(str(root / mixture))
            if "mini" in plan:
                replays[kind] = _mini_replay(plan, stage, "pt" if kind == "base" else "sft", mixture, root)
    return pretrain_mixture, replays


def _train_action(plan, manifest, root, env, base, evidence, times, *, checked_inputs=None):
    pretrain_mixture, replays = _train_inputs(plan, manifest, root, base) if checked_inputs is None else checked_inputs
    records = []
    parent_meta = None
    if (parent := plan.get("parent")) is not None:
        model = Path(parent["model_file"])
        require(model == model.resolve() and model.is_file(), f"missing exact checkpoint: {model}")
        parent_meta, _ = _json_artifact(Path(parent["metadata_file"]), parent["metadata_sha256"])
    for stage in plan["stages"]:
        kind, tag, _ = _identity(stage["checkpoint_id"])
        warm = bool(stage["user_config"].get("load_optimizer"))
        if warm:
            _require_optimizer_shards(base, stage["parent"], plan["layout"]["world_size"])
        # Reserve the tag atomically, then require exactly the planned terminal checkpoint.
        (base / STAGES[kind] / tag).mkdir(parents=True)
        log = evidence / f"{kind}.log"
        times[kind] = _run(root, env, stage["argv"], log)
        if warm:
            with log.open(encoding="utf-8", errors="replace") as stream:
                require(any("Loaded optimizer state from pretrained checkpoint" in line for line in stream),
                        "stock rank zero did not report an optimizer warm-start")
        record, parent_meta = _checked_stage(plan, stage, base, parent_meta, pretrain_mixture, replays.pop(kind, None))
        if kind == "sft":
            record["warm_start"] = {"requested": warm, "rank_zero_reported_load": warm}
        records.append(record)
    return records


def _evaluate_action(plan, root, env, evidence, times, manifest_sha):
    checkpoint = plan["checkpoint"]
    # Native capture checks the metadata pin and before/after file identities.
    _digest(Path(checkpoint["metadata_file"]), checkpoint["metadata_sha256"])
    if "mini" in plan:
        _require_arena_weights(checkpoint)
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
    if "mini" in plan:
        before = receipt["before"]["checkpoint"]
        require([before[key] for key in decision._FILE_IDENTITY_FIELDS] == checkpoint["model_file_identity"],
                "arena scorer used different weights than the completed endpoint")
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


def _rl_action(plan, root, env, base, evidence, times, actual_layout=None, kernel_sha=None):
    parent = plan["parent"]
    sources = plan["rl_launch"]["data_fingerprints"]
    require(_fixed_rl_manifest_pins(root, base, sources) == sources, "fixed RL input fingerprints differ from launch pins")
    launch_path = evidence / "rl-launch.json"
    _write(launch_path, plan["rl_launch"])
    commands = plan["commands"]
    capture = commands["capture_after_pinning_preflight"]
    if "mini" in plan:
        _require_arena_weights(parent)
        qualification = plan["rl_qualification"]
        preflight_path = Path(qualification["preflight"]["path"])
        preflight_pin = qualification["preflight"]["sha256"]
        preflight, _ = _json_artifact(preflight_path, preflight_pin)
        require(decision.digest(preflight.get("extrema_sha256")),
                "arena RL preflight must use the shared fixed-pool prompt extrema")
        receipt = qualification["runtime_qualification"]
        backend = "fa3" if plan["layout"]["backend"] == "FA3" else "sdpa"
        qualified = rl_accounting.validate_runtime_qualification(Path(receipt["path"]), receipt_sha256=receipt["sha256"],
            launch_path=launch_path, preflight_path=preflight_path, preflight_sha256=preflight_pin,
            attention_backend=backend, observed_layout=actual_layout, observed_fa3_kernel_sha256=kernel_sha)
        require(qualified["parent_file_identity"] == parent["model_file_identity"],
                "arena RL qualification used different SFT weights than the completed endpoint")
        capture = capture + ["--runtime-qualification", receipt["path"], "--runtime-qualification-sha256", receipt["sha256"]]
    else:
        times["preflight"] = _run(root, env, commands["preflight"], evidence / "rl-preflight.log")
        preflight, preflight_pin = _json_artifact(evidence / "rl-preflight.json")
    upper = _int(preflight["bound"]["upper_lineage_flops"], "RL lineage upper bound")
    require(preflight["status"] == "ok" and preflight["scope"] == rl_accounting.PREFLIGHT_SCOPE
            and preflight["model"]["config"] == plan["model_config"] and preflight["inherited_flops"] == parent["lineage_flops"]
            and upper <= plan["lineage_cap_flops"], "RL built-prompt upper bound or parent exceeds the pinned run cap")
    times["capture"] = _run(root, env, [*capture, "--preflight-sha256", preflight_pin,
                                        "--execute", "--isolated-offline"], evidence / "rl-capture.log")
    times["seal"] = _run(root, env, commands["seal"], evidence / "rl-seal.log")
    seal = decision.read_object(evidence / "rl-seal.json")
    seal_path = evidence / "capture/manifest.json"
    require(seal["status"] == "partial" and seal["scope"] == "sealed_rank_streams_pending_audit", "missing stock RL stream seal")
    parent_metadata, _ = _json_artifact(Path(parent["metadata_file"]), parent["metadata_sha256"])
    require(seal_path == seal_path.resolve() and seal_path.is_file(), f"missing or unsafe file: {seal_path}")
    identity = seal["checkpoint_id"]
    require(_identity(identity)[:2] == ("rl", plan["rl_launch"]["output_tag"]), "RL seal names a different output tag")
    record, metadata = _snapshot_checkpoint(base, identity, arena="mini" in plan)
    proof = rl_accounting.verify_lineage(seal_path, manifest_sha256=seal["manifest_sha256"],
        source_revision=plan["source_revision"], checkpoint_id=identity,
        metadata_sha256=record["metadata_sha256"], metadata=metadata,
        parent_checkpoint_id=parent["checkpoint_id"], parent_metadata_sha256=parent["metadata_sha256"],
        parent_metadata=parent_metadata, model=preflight["model"],
        world_size=plan["layout"]["world_size"])
    if "mini" in plan:
        require(proof.get("extrema_sha256") == preflight["extrema_sha256"],
                "arena RL seal does not bind the shared fixed-pool prompt extrema")
    exact = _int(proof["lineage_flops_using_inherited_ledger"], "observed RL lineage FLOPs")
    require(exact <= upper and proof["selected_checkpoint_is_terminal"] and proof["preflight_sha256"] == preflight_pin,
            "RL realized ledger exceeds reserve or differs from the stock seal")
    if "mini" in plan:
        require(proof.get("runtime_qualification_sha256") == plan["rl_qualification"]["runtime_qualification"]["sha256"],
                "arena RL seal does not bind the approved native qualification")
    _write(evidence / "rl-accounting.json", {"schema_version": 1, "tool": "rl-accounting", **proof,
                                            "parent": {k: parent[k] for k in CHECKPOINT_BINDING}})
    return record | {"lineage_flops": exact, "rl_manifest_sha256": proof["manifest_sha256"]}


def execute(plan, manifest, manifest_sha, approval, approval_sha, *,
            allow_downloads=False, isolated_offline=False, root=ROOT):
    reviewed = _authorize(plan, manifest_sha, approval, approval_sha, allow_downloads=allow_downloads,
                          isolated_offline=isolated_offline)
    exploratory = reviewed["scope"] == DEVELOPMENT_EXPLORATION_SCOPE
    if exploratory:
        require(manifest.get("action") == "train" and manifest.get("selection_bound") is False,
                "resolved exploration opt-out differs from the approved manifest")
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
    checked_inputs = _train_inputs(plan, manifest, root, base) if action == "train" and "mini" in plan else None
    evidence.mkdir(parents=True)
    attempt_path = evidence / "attempt.json"
    attempt = {"scope": "attempt_not_completion_evidence", "manifest_sha256": manifest_sha,
               "approval_sha256": approval_sha, "approval": reviewed, "plan": plan, "allow_downloads": allow_downloads,
               "isolated_offline_operator_attestation": isolated_offline}
    _write(attempt_path, attempt)
    attempt_pin = sha256(attempt_path) if "development_launcher" in plan else None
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
    scope = MINI_RESULT_SCOPE if "mini" in plan else "completed_explicit_experiment_launch"
    result.update(scope=scope, manifest_sha256=manifest_sha, approval_sha256=approval_sha)
    if exploratory:
        result["approval_scope"] = reviewed["scope"]
    if kernel_sha is not None:
        result["fa3_kernel_sha256"] = kernel_sha
    if action == "prepare":
        for name, argv in plan["commands"].items():
            times[name] = _run(root, env, argv, evidence / f"{name}.log")
        _check_built_sources(base, plan["data"])
        if manifest["prepare_rl"]:
            names = dict.fromkeys(source for group in rl_accounting.SOURCES.values() for source in group)
            result["prepared_rl_source_fingerprints"] = _fixed_rl_manifest_pins(root, base, names)
    elif action in ("train", "sft"):
        result["checkpoints"] = _train_action(plan, manifest, root, env, base, evidence, times, checked_inputs=checked_inputs)
    elif action == "evaluate":
        result["official_eval"], actual_layout = _evaluate_action(plan, root, env, evidence, times, manifest_sha)
        if "mini" in plan:
            result["evaluated_checkpoint"] = {key: plan["checkpoint"][key] for key in (*CHECKPOINT_BINDING, "result_sha256")}
        if attempt_pin is not None:
            _digest(attempt_path, attempt_pin)
            result["attempt"] = {"path": str(attempt_path), "sha256": attempt_pin}
    elif action == "rl":
        result["checkpoints"] = [_rl_action(plan, root, env, base, evidence, times, actual_layout, kernel_sha)]
        accounting = evidence / "rl-accounting.json"
        result["rl_accounting"] = {"path": str(accounting), "sha256": sha256(accounting)}
    _source_gate(root, plan["source_revision"])
    _tokenizer(plan, base)
    for key in ("candidate", "seed", "layout", "model_config", "reference_checkpoint_id",
                "selection_bound", "model_treatment", "rl_cost", "v9_replay", "sft_v9_max_copies", "mini"):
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
    args = parser.parse_args(argv)
    try:
        require(args.execute or not any((args.allow_downloads, args.isolated_offline, args.approval, args.approval_sha256)),
                "authorization flags require --execute")
        manifest_path = args.manifest.resolve(strict=True)
        manifest, manifest_sha = _json_artifact(manifest_path)
        plan = resolve(manifest)
        if args.execute:
            approval = args.approval.resolve(strict=True) if args.approval else None
            result = execute(plan, manifest, manifest_sha, approval, args.approval_sha256,
                             allow_downloads=args.allow_downloads, isolated_offline=args.isolated_offline)
        elif args.plan_rl_sft_replay is not None:
            result = _plan_rl_sft_replay(plan, manifest, args.plan_rl_sft_replay)
        else:
            result = plan | {"manifest_sha256": manifest_sha, "required_approval_checks": sorted(_approval_checks(plan))}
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
