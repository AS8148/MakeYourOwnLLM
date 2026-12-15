"""Report coverage and measured occupied time for the architecture arena's small-model slate."""

import argparse
import json
import math
from pathlib import Path
import sys

from .diagnostics.decision import count, digest, digest_json, number, require, text
from .diagnostics.rl_accounting import DOMAINS, SOURCES


def _validation_calls(stage, index):
    cfg = stage["user_config"]
    every, steps = cfg.get("eval_every", 0), cfg["num_iterations"]
    if every <= 0:
        return int(index == 1)  # SFT still evaluates at its terminal boundary.
    return 2 + (steps - 1) // every  # zero, periodic interior boundaries, terminal

_CANDIDATES = tuple(f"C{i}" for i in range(12))
_DEVELOPMENT_ITEMS = 480
_MEASURED_SCOPE = "measured_mini_phase"
_RL_SOURCES = frozenset(source for sources in SOURCES.values() for source in sources)
_CONTROL_FIELDS = (
    "batch_size", "device_batch_size", "max_seq_len", "num_iterations", "mixture", "eval_every", "eval_tokens",
    "matrix_optimizer", "matrix_lr", "embedding_lr", "unembedding_lr", "scalar_lr", "weight_decay",
    "matrix_weight_decay", "muon_momentum_warmup_steps", "warmup_steps", "warmup_ratio",
    "warmdown_ratio", "init_lr_frac", "final_lr_frac", "load_optimizer",
)
_WORK = {
    "prepare": "Verify or prepare pinned inputs, stage train views/rosters and the scorer, and qualify the common scoring layout",
    "train_setup": "Stage the arm cache and metadata, verify pinned views and runtime, and set up terminal capture",
    "fa3_window": "Qualify native C10 forward/backward, the local boundary, prefill, and ordinary and ragged decode",
    "pt": "Initialize, load, compile, train, capture and save PT, excluding internal validation",
    "pt_validation": "All internal PT validation calls, including loader and forward work",
    "sft": "Load the exact PT parent and optimizer, compile, train, capture and save SFT, excluding internal validation",
    "sft_validation": "All internal SFT validation calls, including loader and forward work",
    "rl_qualification": "Check the stock RL sources and qualify the rollout and policy geometry on the launch layout",
    "rl": "One stock RL job through both domain budgets: launch/load, rollouts, reference execution, CPU rewards, policy work, capture and saves",
    "rl_accounting": "Seal and reconcile the complete rank streams and bind the terminal child to its SFT parent",
    "sft_development": "One complete isolated official scorer on the SFT parent, including startup, generation and CPU tests",
    "rl_development": "One complete isolated official scorer on the terminal RL child, including startup, generation and CPU tests",
}


def _resource(info, *, planned=None, pins=(), layout_required=True):
    if info is None:
        return None
    require(isinstance(info, dict) and count(info.get("allocated_gpus"))
            and digest(info.get("environment_sha256")) and all(digest(info.get(key)) for key in pins),
            "mini timing resource requires its environment, workload pins and allocated GPU count")
    keys = ("environment_sha256", "allocated_gpus", *pins)
    if not layout_required:
        return {key: info[key] for key in keys}
    layout = info.get("layout")
    require(isinstance(layout, dict) and layout.get("batch_size") == 256
            and layout.get("device_type") in ("cpu", "mps", "cuda")
            and layout.get("dtype") in ("torch.float32", "torch.bfloat16")
            and layout.get("backend") in ("PyTorch SDPA", "FA3")
            and all(text(layout.get(k)) for k in ("device", "torch_version"))
            and count(layout.get("world_size")) and layout["world_size"] > 0,
            "mini timing resource requires the observed runtime layout")
    if layout["device_type"] == "cuda":
        require(info["allocated_gpus"] >= layout["world_size"], "CUDA rank count exceeds allocated GPUs")
    else:
        require(layout["world_size"] == 1, "non-CUDA timing resource must be single rank")
    if planned is not None:
        require(_matches_layout(planned, layout), "mini timing layout differs from its resolved launch layout")
    if layout["backend"] == "FA3":
        require(layout["device_type"] == "cuda" and layout["dtype"] == "torch.bfloat16"
                and digest(info.get("fa3_kernel_sha256")), "FA3 timing requires the observed native BF16 CUDA kernel")
        keys += ("fa3_kernel_sha256",)
    return {key: info[key] for key in keys} | {"layout": layout}


def _matches_layout(planned, observed):
    return isinstance(planned, dict) and (
        observed.get("device_type"), observed.get("dtype"), observed.get("backend"), observed.get("world_size"),
    ) == (planned.get("device"), f"torch.{planned.get('dtype')}", planned.get("backend"), planned.get("world_size"))


def _fixed_rl_sources(pins):
    return isinstance(pins, dict) and pins.keys() == _RL_SOURCES and all(map(digest, pins.values()))


def _domain_budgets(value):
    return (isinstance(value, dict) and value.keys() == set(DOMAINS)
            and all(count(tokens) and tokens > 0 for tokens in value.values()) and sum(value.values()) < 2**53)


def _rl_resource(entry, requested):
    policy = entry.get("rl_layout")
    resource = _resource(entry.get("rl"), planned=policy, pins=("workload_sha256",))
    if resource is None:
        return None
    layout = resource["layout"]
    require((layout["device_type"], layout["dtype"], layout["world_size"]) == ("cuda", "torch.bfloat16", 1),
            "mini stock RL timing requires its separately qualified one-rank BF16 CUDA layout")
    info = entry["rl"]
    require(_fixed_rl_sources(info.get("source_fingerprints")), "mini RL timing requires all three fixed source pins")
    budget = info.get("requested_tokens_by_domain")
    require(_domain_budgets(budget) and budget == requested, "mini RL timing budget differs from the common arena budget")
    return resource | {"source_fingerprints": info["source_fingerprints"], "requested_tokens_by_domain": budget}


def _stage_work(plan, stage, index):
    cfg = stage["user_config"]
    steps = cfg["num_iterations"]
    row_len = cfg.get("max_seq_len", plan["model_config"]["sequence_len"])
    micro_positions = cfg["device_batch_size"] * row_len * plan["layout"]["world_size"]
    calls = _validation_calls(stage, index)
    positions_per_call = cfg["eval_tokens"] // micro_positions * micro_positions if calls else 0
    return ({"updates": steps, "positions": stage["positions"], "flops": stage["flops"],
             "checkpoint_id": stage["checkpoint_id"]},
            {"calls": calls, "positions_per_call": positions_per_call, "positions": calls * positions_per_call})


def _stage_controls(stage):
    cfg = stage["user_config"]
    return (stage["positions"], stage["accumulation"], stage["data"], tuple(cfg.get(key) for key in _CONTROL_FIELDS))


def _required_microbatch(plan):
    return max(stage["user_config"]["device_batch_size"] for stage in plan["stages"])


def _observed_microbatch(qualification):
    observations = qualification.get("observations") if isinstance(qualification, dict) else None
    batch = observations.get("training_batch_size") if isinstance(observations, dict) else None
    return batch if count(batch) else 0


def _native_resource_match(window, control):
    if not isinstance(window, dict) or not isinstance(control, dict):
        return False
    layout, kernel = window.get("layout"), window.get("fa3_kernel_sha256")
    return (isinstance(layout, dict) and layout.get("backend") == "FA3" and layout.get("device_type") == "cuda"
            and layout.get("dtype") == "torch.bfloat16" and count(layout.get("world_size")) and layout["world_size"] > 0
            and text(layout.get("device")) and text(layout.get("torch_version")) and layout == control.get("layout")
            and digest(kernel) and kernel == control.get("fa3_kernel_sha256")
            and window.get("environment_sha256") == control.get("environment_sha256"))


def arena_window_controls_match(c10_plan, c0_plan, *, c10_train=None, c0_train=None, c10_rl=None, c0_rl=None):
    """Match C10 only to an all-L C0 with the same exposure and native runtime.

    With no observations this checks plans only. Supply both training resources
    to check observed PT/SFT evidence; additionally supply both RL resources to
    check the child comparison. Each carries the observed ``layout`` and
    ``fa3_kernel_sha256``; RL also carries ``source_fingerprints`` and
    ``requested_tokens_by_domain``. RL and training need not share a layout or
    kernel. Callers are responsible for receipt provenance and C10 admission.
    """
    c10_cfg = c10_plan["model_config"]
    layout = c10_plan["layout"]
    same_inputs = ("source_revision", "lock_sha256", "tokenizer_sha256", "token_bytes_sha256", "seed")
    view = c10_plan["mini"]["train_view"].get("sha256")
    if not (c10_plan["candidate"] == "C10" and c0_plan["candidate"] == "C0" and c10_cfg["window_pattern"] == "SSSL"
            and c0_plan["model_config"] == (c10_cfg | {"window_pattern": "L"})
            and all(c10_plan[key] == c0_plan[key] for key in same_inputs)
            and layout == c0_plan["layout"] and layout["backend"] == "FA3"
            and (layout["device"], layout["dtype"]) == ("cuda", "bfloat16")
            and digest(view) and view == c0_plan["mini"]["train_view"].get("sha256")
            and len(c10_plan["stages"]) == len(c0_plan["stages"]) == 2
            and all(_stage_controls(a) == _stage_controls(b) for a, b in zip(c10_plan["stages"], c0_plan["stages"]))):
        return False
    if all(value is None for value in (c10_train, c0_train, c10_rl, c0_rl)):
        return True
    if not _native_resource_match(c10_train, c0_train) or not _matches_layout(layout, c10_train["layout"]):
        return False
    if c10_rl is None and c0_rl is None:
        return True
    if not _native_resource_match(c10_rl, c0_rl) or c10_rl["layout"]["world_size"] != 1:
        return False
    sources, budget = c10_rl.get("source_fingerprints"), c10_rl.get("requested_tokens_by_domain")
    return (_fixed_rl_sources(sources) and sources == c0_rl.get("source_fingerprints")
            and _domain_budgets(budget) and budget == c0_rl.get("requested_tokens_by_domain"))


def _native_comparison(plan, controls, resources, qualification):
    def qualified(train):
        return (train is not None and isinstance(qualification, dict)
                and type(qualification.get("schema_version")) is int and qualification["schema_version"] == 1
                and qualification.get("tool") == "fa3-window" and qualification.get("status") == "ok"
                and qualification.get("scope") == "native_fa3_c10_synthetic_window_launch_qualification"
                and qualification.get("source_revision") == plan["source_revision"]
                and qualification.get("config") == plan["model_config"]
                and qualification.get("layout") == train["layout"]
                and qualification.get("fa3_kernel_sha256") == train.get("fa3_kernel_sha256")
                and _observed_microbatch(qualification) >= _required_microbatch(plan)
                and isinstance(qualification.get("checks"), dict)
                and all(qualification["checks"].get(key) is True
                        for key in ("training", "prefill", "ordinary_decode", "ragged_decode")))

    native = plan["layout"]["backend"] == "FA3"
    controls = [control for control in controls if native and arena_window_controls_match(plan, control)]
    train, rl = resources[plan["run_id"]]
    if not native:
        status, matched = "c10_not_native_fa3", None
    elif not controls:
        status, matched = "missing_exact_fa3_all_l_c0", None
    elif not qualified(train) or rl is None:
        status, matched = "unverified_native_layout_or_qualification", None
    else:
        matched = None
        for control in controls:
            name = control["run_id"]
            control_train, control_rl = resources[name]
            if arena_window_controls_match(plan, control, c10_train=train, c0_train=control_train,
                                           c10_rl=rl, c0_rl=control_rl):
                matched = name
                break
        status = "matched_native_attestations" if matched is not None else "unverified_native_layout_or_qualification"
    return {"c10_run_id": plan["run_id"], "planned_fa3_all_l_c0_run_ids": [control["run_id"] for control in controls],
            "matched_fa3_all_l_c0_run_id": matched, "status": status}


def _phase_index(quotes):
    index = {}
    for row in quotes:
        require(isinstance(row, dict) and row.get("scope") == _MEASURED_SCOPE and text(row.get("operator"))
                and text(row.get("phase")) and row["phase"] in _WORK and digest(row.get("workload_sha256"))
                and digest(row.get("measurement_sha256")) and number(row.get("occupied_seconds"))
                and 0 < row["occupied_seconds"] < math.inf,
                "mini quote requires operator-attested positive measured occupied seconds and evidence SHA-256")
        key = row["workload_sha256"]
        require(key not in index, "duplicate mini timing quote for one workload")
        index[key] = row
    return index


def _phase_measurement(phase, revision, wanted, plan_key, resource, index):
    workload = {"phase": phase, "source_revision": revision, "plan_sha256": plan_key,
                "required": wanted, "resource": resource}
    workload_key = digest_json(workload) if resource is not None else None
    row = index.get(workload_key)
    if row is not None and row["phase"] == phase:
        seconds = row["occupied_seconds"]
        return workload | {"workload_sha256": workload_key, "covers": _WORK[phase], "status": "measured",
                           "measurement_sha256": row["measurement_sha256"], "operator": row["operator"],
                           "occupied_seconds": seconds, "occupied_gpu_seconds": seconds * resource["allocated_gpus"]}
    return workload | {"workload_sha256": workload_key, "covers": _WORK[phase],
                       "status": "missing_accounting" if resource is None else "missing_matching_measurement",
                       "occupied_seconds": None, "occupied_gpu_seconds": None}


def _measured_totals(phases):
    return {name: sum(phase[name] for phase in phases if phase["status"] == "measured")
            for name in ("occupied_seconds", "occupied_gpu_seconds")}


def quote_mini_arena(plans, *, accounting=None, quotes=()):
    """Quote only directly supplied, non-overlapping elapsed measurements.

    ``plans`` are resolved mini PT→SFT dicts at one height and source revision.
    ``accounting`` has optional ``prepare``, ``scorer`` and ``arms`` objects. Each
    resource definition pins its ``environment_sha256`` (CPU, isolation,
    filesystem, packages) and ``allocated_gpus``. Prepare pins a roster-wide
    ``workload_sha256``; scorer pins the fixed development ``panel_sha256`` and
    ``protocol_sha256``. ``arms[run_id]`` contains ``train`` and ``rl`` resources
    and, for C10, the accepted ``fa3_window`` receipt object. ``rl`` pins its
    resolved stock launch and qualification through ``workload_sha256`` and
    gives the exact ``source_fingerprints`` and ``requested_tokens_by_domain``.
    If provided, ``rl_layout`` in the same arm binds RL to the separately
    resolved launch layout; otherwise the RL resource itself attests that
    layout. ``rl_accounting`` may override the RL resource for
    offline reconciliation (e.g., ``allocated_gpus=0``). Prepare and that
    override do not need a layout; all other resources carry the observed
    ``layout`` and, for FA3, ``fa3_kernel_sha256``. Layout and pins are input
    attestations.
    ``requested_tokens_by_domain`` may set a common positive integer math and
    code budget for every listed arm; the default is 1,000,000 tokens each.

    ``quotes`` are ``measured_mini_phase`` attestations: each has ``phase``,
    ``workload_sha256`` from this report, an ``operator``, ``occupied_seconds``
    measured across that whole phase, and a ``measurement_sha256`` referencing
    its evidence. The report neither reads nor attests that evidence. PT/SFT
    measurements exclude separately quoted validation; RL is one interleaved
    job, not two baselines, and includes waiting on CPU reference/reward work.
    No elapsed time is derived from FLOPs, debit or a different run's timing.
    """
    plans = list(plans)
    require(plans and all(isinstance(p, dict) and p.get("action") == "train"
                          and p.get("selection_bound") is False and isinstance(p.get("mini"), dict)
                          and p["mini"].get("head_dim") in (32, 64) and p.get("candidate") in _CANDIDATES
                          and len(p.get("stages", ())) == 2 for p in plans),
            "arena cost requires resolved, development-only mini PT+SFT plans")
    first = plans[0]
    revision, height = first["source_revision"], first["mini"]["head_dim"]
    shared = ("source_revision", "lock_sha256", "tokenizer_sha256", "token_bytes_sha256")
    require(all(all(p[k] == first[k] for k in shared) and p["mini"]["head_dim"] == height for p in plans),
            "arena cost requires a common revision, recipe lock, tokenizer and head width")
    by_name = {p["run_id"]: p for p in plans}
    require(len(by_name) == len(plans) and len({s["checkpoint_id"] for p in plans for s in p["stages"]}) == 2 * len(plans),
            "every arena arm must have a unique run ID and distinct PT and SFT checkpoints")
    if accounting is None:
        accounting = {}
    require(isinstance(accounting, dict) and isinstance(accounting.get("arms", {}), dict),
            "mini cost accounting must be an object keyed by arena resource and run ID")
    requested = accounting.get("requested_tokens_by_domain", dict.fromkeys(DOMAINS, 1_000_000))
    require(_domain_budgets(requested),
            "the architecture arena requires common positive integer math and code token budgets")
    entries = accounting.get("arms", {})
    require(entries.keys() <= by_name.keys() and all(isinstance(entry, dict) for entry in entries.values()),
            "mini cost accounting includes an unknown arm or invalid arm resources")
    prepare = _resource(accounting.get("prepare"), pins=("workload_sha256",), layout_required=False)
    scorer = _resource(accounting.get("scorer"), pins=("panel_sha256", "protocol_sha256"))
    resources = {name: (_resource(entries.get(name, {}).get("train"), planned=p["layout"]),
                        _rl_resource(entries.get(name, {}), requested))
                 for name, p in by_name.items()}
    manifest_keys = {name: digest_json(p) for name, p in by_name.items()}
    index = _phase_index(quotes)
    shared_phase = _phase_measurement("prepare", revision, {"plans": manifest_keys}, None, prepare, index)
    controls = [p for p in plans if p["candidate"] == "C0"]
    comparisons = [_native_comparison(p, controls, resources, entries.get(p["run_id"], {}).get("fa3_window"))
                   for p in plans if p["candidate"] == "C10"]

    arms = []
    for name, plan in by_name.items():
        key = manifest_keys[name]
        train, rl = resources[name]
        stages = [_stage_work(plan, stage, i) for i, stage in enumerate(plan["stages"])]
        rl_work = {"requested_tokens": requested,
                   "sft_parent": plan["stages"][1]["checkpoint_id"]}
        if rl is not None:
            rl_work["source_fingerprints"] = rl["source_fingerprints"]
        work = [("train_setup", {}, train)]
        if plan["candidate"] == "C10":
            native_train = train if plan["layout"]["backend"] == "FA3" else None
            minimum = _required_microbatch(plan)
            observed = _observed_microbatch(entries.get(name, {}).get("fa3_window"))
            work.append(("fa3_window", {"config": plan["model_config"],
                                       "training_batch_size": max(minimum, observed)}, native_train))
        for label, (updates, validation) in zip(("pt", "sft"), stages):
            work.append((label, updates, train))
            if validation["calls"]:
                work.append((f"{label}_validation", validation, train))
        offline = _resource(entries.get(name, {}).get("rl_accounting"), layout_required=False)
        accounting_work = rl_work | {"rl_workload_sha256": rl["workload_sha256"] if rl else None}
        work.extend((
            ("rl_qualification", rl_work, rl), ("rl", rl_work, rl),
            ("rl_accounting", accounting_work, (offline or rl) if rl else None),
            ("sft_development", {"panel": "development", "items": _DEVELOPMENT_ITEMS,
                                 "checkpoint_id": rl_work["sft_parent"]}, scorer),
            ("rl_development", {"panel": "development", "items": _DEVELOPMENT_ITEMS,
                                "child_of": rl_work["sft_parent"], "rl_resource": rl}, scorer if rl else None),
        ))
        phases = [_phase_measurement(phase, revision, wanted, key, resource, index)
                  for phase, wanted, resource in work]
        arms.append({"run_id": name, "candidate": plan["candidate"], "seed": plan["seed"],
                     "layout": plan["layout"], "model_config": plan["model_config"],
                     "trainable_parameters": plan["trainable_parameters"], "flops_per_position": plan["flops_per_position"],
                     "planned_pt_sft_flops": plan["planned_lineage_flops"],
                     "pt_positions": stages[0][0]["positions"], "sft_positions": stages[1][0]["positions"],
                     "pt_validation": stages[0][1], "sft_validation": stages[1][1], "rl": rl_work,
                     "phases": phases})

    all_phases = [shared_phase, *(phase for arm in arms for phase in arm["phases"])]
    unresolved = [{"run_id": name, "phase": phase["phase"], "status": phase["status"]}
                  for name, phases in [(None, [shared_phase]), *((arm["run_id"], arm["phases"]) for arm in arms)]
                  for phase in phases if phase["status"] != "measured"]
    by_seed = {}
    for arm in arms:
        by_seed.setdefault(arm["seed"], set()).add(arm["candidate"])
    missing = [{"seed": seed, "candidates": [candidate for candidate in _CANDIDATES if candidate not in present]}
               for seed, present in by_seed.items() if len(present) < len(_CANDIDATES)]
    missing_controls = []
    for p in plans:
        if p["candidate"] == "C10" or any(c["seed"] == p["seed"] and c["layout"] == p["layout"]
                                          and c["model_config"]["window_pattern"] == "L" for c in controls):
            continue
        missing_controls.append(p["run_id"])
    native_planned = all(row["planned_fa3_all_l_c0_run_ids"] for row in comparisons)
    native_matched = all(row["status"] == "matched_native_attestations" for row in comparisons)
    subtotal = _measured_totals(all_phases)
    # A conservative serial booking allowance: one complete arm rerun, not
    # a prediction of restart frequency or the cost of a partial resume.
    arm_totals = [_measured_totals(arm["phases"]) for arm in arms] if not unresolved else None
    restart = {name: max(cost[name] for cost in arm_totals) for name in subtotal} if arm_totals else None
    total = {name: subtotal[name] + restart[name] for name in subtotal} if restart else None
    n = len(arms)
    return {"schema_version": 1, "scope": "mini_development_arena_cost_not_launch_approval",
            "status": "unpriced" if unresolved else "measured", "head_dim": height,
            "source_revision": revision, "unresolved_phases": unresolved,
            "native_comparisons": comparisons,
            "coverage": {"arms": n, "pt_jobs": n, "sft_jobs": n, "rl_jobs_both_domains": n,
                         "requested_rl_tokens": {k: n * v for k, v in requested.items()},
                         "development_scorers": 2 * n, "development_items": 2 * n * _DEVELOPMENT_ITEMS,
                         "audit_scorers": 0, "release_reservation_included": False,
                         "planned_pt_sft_flops": sum(arm["planned_pt_sft_flops"] for arm in arms),
                         "internal_validation_positions": {label: sum(a[f"{label}_validation"]["positions"] for a in arms)
                                                           for label in ("pt", "sft")},
                         "missing_candidates_by_seed": missing, "arms_missing_cohort_c0": missing_controls,
                         "full_slate_planned": not missing and not missing_controls and native_planned,
                         "full_slate_native_attestations_matched": not missing and not missing_controls and native_matched},
            "prepare": shared_phase, "arms": arms, "measured_subtotal": subtotal,
            "restart_reserve_one_full_arm": restart, "quoted_total_including_restart": total,
            "complete_slate_total_including_restart": total if not missing and not missing_controls and native_matched else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", metavar="PLAN.json", type=Path, nargs="+", help="Resolved small-model train plans")
    parser.add_argument("--accounting", metavar="ACCOUNTING.json", type=Path, help="Pinned workload and runtime inputs")
    parser.add_argument("--quotes", metavar="QUOTES.json", type=Path, help="Measured phase attestations as a JSON array")
    args = parser.parse_args(argv)

    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    try:
        report = quote_mini_arena([load(path) for path in args.plans],
                                  accounting=load(args.accounting) if args.accounting is not None else None,
                                  quotes=load(args.quotes) if args.quotes is not None else ())
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
