"""Estimate the cost of exact fresh PT→V9 bundles on the operator-attested serial calendar."""

from datetime import datetime, timezone
import math
import re

from .decision import (_RECORDER_FLAGS, _cached_receipt, _pinned_bytes, count, digest, digest_json, require, text)
from .release import _A100_SECONDS, _a100_grader_layout

_STEADY_OBSERVERS = _RECORDER_FLAGS - {"save_every"}
_QUOTE_SCOPE = "matched_bundle_resource_quote_not_launch_approval"
_AUDIT_PHASES = ("audit_winner", "audit_reference")
_BOOKABLE_PHASES = frozenset({"full_release_eval", "fresh_full_eval", "a100_acceptance", *_AUDIT_PHASES})


def _utc_now():
    return datetime.now(timezone.utc)


def _utc_timestamp(value):
    require(text(value), "calendar timestamps must be explicit UTC strings")
    parsed = datetime.fromisoformat(value)
    require(parsed.tzinfo is not None and parsed.utcoffset().total_seconds() == 0,
            "calendar timestamps must be UTC")
    return parsed


def plan_controls(plan):
    pt, sft = plan["stages"]
    return {
        "shape_and_decay": [plan["model_config"], pt["user_config"].get("weight_decay")],
        "pt_controls": [plan["model_config"]["sequence_len"], pt["data"], pt["accumulation"],
                        {k: v for k, v in pt["user_config"].items()
                         if k not in _RECORDER_FLAGS | {"model_tag", "num_iterations", "seed", "weight_decay"}}],
        "sft_controls": [sft["positions"], sft["data"], sft["accumulation"],
                         {k: v for k, v in sft["user_config"].items()
                          if k not in _RECORDER_FLAGS | {"model_tag", "model_step", "output_tag"}}],
    }


def _stage_profile(plan, index):
    controls = plan_controls(plan)
    if index == 0:
        stage = controls["pt_controls"]
    else:
        stage = controls["sft_controls"][1:]
        stage = [*stage[:-1], {k: v for k, v in stage[-1].items() if k != "num_iterations"}]
    return digest_json({k: plan[k] for k in ("source_revision", "lock_sha256", "candidate",
                                              "model_config", "tokenizer_sha256", "token_bytes_sha256")}
                       | {"stage": stage, "stage_index": index})


def _workload(plan):
    # Use a matching run to estimate a new seed's runtime until that seed is measured.
    stages = [{"positions": s["positions"], "flops": s["flops"],
               "save_every": s["user_config"].get("save_every"),
               "capture_terminal_only": s["user_config"].get("consumed_terminal_only"),
               "observers": sorted(k for k in s["user_config"] if k in _STEADY_OBSERVERS),
               "telemetry": {k: s["user_config"][k] for k in ("telemetry_start", "telemetry_steps",
                                                            "telemetry_update_elements", "telemetry_gradient_names")
                             if k in s["user_config"]}} for s in plan["stages"]]
    return digest_json({k: plan[k] for k in ("source_revision", "lock_sha256", "layout", "candidate",
                                              "tokenizer_sha256", "token_bytes_sha256")} | plan_controls(plan)
                       | {"stages": stages})


def _resolve_branch(base, slot, revision, cache):
    from ..experiment import _stage_layout, resolve

    spec = _cached_receipt(base, slot, cache)
    require(spec.get("source_revision") == revision, "spending manifest must pin the round source revision")
    require(spec.get("action") == "train" and (spec.get("sft") or {}).get("recipe") == "v9",
            "spending quote only covers fresh PT with the registered V9 readout")
    plan = resolve(spec)
    require(plan["source_revision"] == revision and plan.get("selection_bound") is True
            and len(plan["stages"]) == 2 and plan.get("parent") is None
            and type(plan["effective_pt_cap_flops"]) is int,
            "spending quote requires a current selection-bound whole-update cap and fresh PT→V9 plan")
    pt, sft = plan["stages"]
    return {"manifest_sha256": slot["receipt_sha256"], "plan_sha256": digest_json(plan),
            "run_id": plan["run_id"], "candidate": plan["candidate"], "seed": plan["seed"],
            "evidence_dir": plan["evidence_dir"], "cache_dir": plan["cache_dir"],
            "training_geometry": {"model_context_tokens": plan["model_config"]["sequence_len"],
                                  "sft_sequence_tokens": _stage_layout(plan, sft)["seq_len"]},
            "checkpoint_ids": [pt["checkpoint_id"], sft["checkpoint_id"]], "layout": plan["layout"],
            "controls": plan_controls(plan), "pt_cap_flops": plan["effective_pt_cap_flops"],
            "pt_flops": pt["flops"], "pt_positions": pt["positions"],
            "lineage_flops": plan["planned_lineage_flops"], "workload_sha256": _workload(plan),
            "stage_profiles": [_stage_profile(plan, i) for i in range(2)],
            "steps": [s["user_config"]["num_iterations"] for s in plan["stages"]],
            "validation_calls": [_validation_calls(s, i) for i, s in enumerate(plan["stages"])],
            "capture_updates": [s["user_config"]["num_iterations"] if "consumed_receipts" in s["user_config"] else 0
                                for s in plan["stages"]],
            "needs_whole_timing": any("telemetry" in s["user_config"] or s["user_config"].get("save_every", -1) > 0
                                      for s in plan["stages"])}


def _validation_calls(stage, index):
    cfg = stage["user_config"]
    every, steps = cfg.get("eval_every", 0), cfg["num_iterations"]
    if every <= 0:
        return int(index == 1)  # SFT still evaluates at its terminal boundary.
    return 2 + (steps - 1) // every  # zero, periodic interior boundaries, terminal


def quote_action(base, action, proposal, ladder, history, records, revision, panel, cache, *, full_panel=None,
                 audit_panel=None, as_of=None):
    """Resolve every registered branch before quoting the action. Invalid drafts stay unpriced."""
    as_of = _utc_now() if as_of is None else as_of
    unpriced = {"scope": _QUOTE_SCOPE, "status": "unpriced", "as_of_utc": as_of.isoformat()}
    try:
        slots = action.get("branches") or []
        branches = [_resolve_branch(base, slot["manifest"], revision, cache) for slot in slots]
        recipes = {"reference": ladder["reference_candidate"], "candidate": ladder["candidate"]}
        extra_recipe = proposal.get("additional_candidate")
        roster = [*recipes.values(), *([extra_recipe] if extra_recipe else [])]
        expected = {(recipe, seed) for recipe in roster for seed in proposal["seeds"]}
        require(len(branches) == len(expected) and {(b["candidate"], b["seed"]) for b in branches} == expected,
                "quote must resolve every arm and seed in the proposed bundle exactly once")
        prior = {row["checkpoint_id"] for row in records}
        for rung in history:
            for pair in rung["endpoints"].values():
                for arm in pair.values():
                    prior.update((arm["checkpoint_id"], arm["pt_checkpoint_id"]))
        tags = {identity.rsplit(":", 1)[0] for b in branches for identity in b["checkpoint_ids"]}
        require(len(tags) == 2 * len(branches) and not any(identity.rsplit(":", 1)[0] in tags for identity in prior)
                and len({b["run_id"] for b in branches}) == len(branches)
                and len({b["evidence_dir"] for b in branches}) == len(branches)
                and len({b["cache_dir"] for b in branches}) == 1,
                "proposed bundle must use independent fresh branch identities in one resolved cache")
        require(all(b["layout"] == branches[0]["layout"] for b in branches)
                and all(b["pt_cap_flops"] == branches[0]["pt_cap_flops"] for b in branches),
                "proposed bundle needs a common planned layout and nominal cap")
        require(all(b["training_geometry"] == branches[0]["training_geometry"] for b in branches),
                "proposed ladder bundle needs matching model contexts and SFT row lengths")
        position = proposal["rung_index"]
        horizon = ("pt_cap_flops", "pt_flops", "pt_positions")
        observed_layout = observed_protocol = None
        first = branches[0]["controls"]
        for role, candidate in recipes.items():
            planned_arms = [b for b in branches if b["candidate"] == candidate]
            same_role = planned_arms[0]
            require(all(b["controls"] == same_role["controls"]
                        and all(b[k] == same_role[k] for k in horizon) for b in planned_arms)
                    and all(same_role["controls"][k] == first[k] for k in ("pt_controls", "sft_controls")),
                    "proposed seeds or arms do not share the declared controls and role endpoints")
            for rung in history:
                if 42 not in rung["endpoints"]:
                    continue
                observed = rung["endpoints"][42][role]
                observed_layout = observed["training_layout"]
                observed_protocol = observed["protocol"]
                require(same_role["layout"] == observed["planned_layout"]
                        and all(observed[k] == v for k, v in same_role["controls"].items()),
                        "proposed bundle changes existing layout or calibration controls")
                relation = position - rung["rung_index"]
                require(all((same_role[k] > observed[k] if relation > 0 else
                             same_role[k] < observed[k] if relation < 0 else same_role[k] == observed[k]) for k in horizon),
                        "proposed cap and actual whole-update endpoints do not address this rung")
        if extra_recipe:
            require(proposal["kind"] == "replicate" and len(proposal["seeds"]) == 1,
                    "third arm is only admissible at the registered replication rung")
            extra = next(b for b in branches if b["candidate"] == extra_recipe)
            reference = next(b for b in branches if b["candidate"] == recipes["reference"])
            require(all(extra[k] == reference[k] for k in (*horizon, "lineage_flops"))
                    and all(extra["controls"][k] == reference["controls"][k] for k in ("pt_controls", "sft_controls")),
                    "third arm must use the matched position, compute and nominal controls of the reference")
        protocols = [[r["checkpoint_layout"], r.get("source_and_tokenizer")] for r in records if r["checkpoint_layout"] is not None]
        require(bool(protocols), "no registered D05 evaluation layout")
        require(observed_protocol is None or protocols[0] == observed_protocol,
                "quote must keep the calibration scoring layout, scorer and tokenizer")
        return price(base, action | {"evaluation_layout": protocols[0][0], "training_layout": observed_layout,
                                     "evaluation_protocol": protocols[0][1]},
                     branches, [r for r in records if r["eligible"] is True], revision, panel, cache,
                     full_panel=full_panel, audit_panel=audit_panel, as_of=as_of) | {
                         "proposal": proposal,
                         "branches": [{k: v for k, v in b.items() if k not in {"controls", "cache_dir", "evidence_dir"}}
                                      for b in branches],
                     }
    except (KeyError, TypeError, ValueError, OSError) as error:
        return unpriced | {"reason": str(error)}


def _read_calendar(base, slot, revision, cache, as_of):
    data = _cached_receipt(base, slot, cache)
    require(data.get("schema_version") == 1 and data.get("scope") == "operator_attested_serial_resource_calendar"
            and data.get("source_revision") == revision and text(data.get("operator")) and text(data.get("start_utc"))
            and count(data.get("deadline_seconds")) and data["deadline_seconds"] > 0
            and count(data.get("gpu_seconds_limit")) and count(data.get("slot_seconds")) and data["slot_seconds"] > 0
            and isinstance(data.get("resources"), dict), "invalid operator resource calendar")
    origin = _utc_timestamp(data["start_utc"])
    verified = _utc_timestamp(data.get("verified_at_utc"))
    valid_until = _utc_timestamp(data.get("availability_valid_until_utc"))
    require(verified <= as_of < valid_until, "operator calendar availability is not current at quote time")
    incurred = data.get("incurred_gpu_seconds")
    require(incurred is None or count(incurred), "invalid incurred occupied GPU seconds")
    quantum = data["slot_seconds"]
    offset = max(0, math.ceil((as_of - origin).total_seconds() / quantum) * quantum)
    require(offset < data["deadline_seconds"], "operator resource calendar deadline has elapsed")
    for name, resource in data["resources"].items():
        layout = resource.get("layout", {})
        require(text(name) and digest(resource.get("environment_sha256")) and count(resource.get("allocated_gpus"))
                and layout.get("device_type") in {"cuda", "cpu", "mps"} and text(layout.get("device"))
                and text(layout.get("dtype")) and text(layout.get("backend")) and text(layout.get("torch_version"))
                and count(layout.get("world_size")) and layout["world_size"] > 0
                and (resource["allocated_gpus"] >= layout["world_size"] if layout["device_type"] == "cuda"
                     else resource["allocated_gpus"] == (1 if layout["device_type"] == "mps" else 0))
                and isinstance(resource.get("windows"), list), "invalid calendar resource, layout or occupancy")
        previous_end = 0
        for start, end in resource["windows"]:
            require(count(start) and count(end) and previous_end <= start < end <= data["deadline_seconds"],
                    "calendar windows must be ordered, disjoint and within the deadline")
            previous_end = end
    return data | {"current_offset_seconds": offset,
                   "remaining_gpu_seconds": max(0, data["gpu_seconds_limit"] - incurred)
                   if incurred is not None else data["gpu_seconds_limit"],
                   "calendar_sha256": slot["receipt_sha256"]}


def _booked_phase(base, slot, phase, workload, calendar, revision, cache, *, panel_sha256, scorer_protocol):
    booking = slot.get("booking")
    if not booking or slot.get("timing") is not None or not digest(panel_sha256) or not isinstance(scorer_protocol, dict):
        return None
    if not all(digest(scorer_protocol.get(k)) for k in ("scorer_sources_sha256", "tokenizer_sha256", "token_bytes_sha256")):
        return None
    resource_id = slot["resource"]
    resource = calendar["resources"][resource_id]
    if resource["layout"].get("batch_size") != 256:
        return None
    try:
        evidence = _cached_receipt(base, booking, cache)
    except (FileNotFoundError, ValueError):
        return None
    pins = {"schema_version": 1, "scope": "operator_booked_phase_envelope", "status": "booked",
            "source_revision": revision, "phase": phase, "workload_sha256": workload, "panel_sha256": panel_sha256,
            "scorer_protocol_sha256": digest_json(scorer_protocol), "calendar_sha256": calendar["calendar_sha256"],
            "resource": resource_id, "layout": resource["layout"], "environment_sha256": resource["environment_sha256"],
            "operator": calendar["operator"]}
    if any(evidence.get(key) != value for key, value in pins.items()):
        return None
    windows = evidence.get("windows")
    if (not isinstance(windows, list) or not windows
            or any(not isinstance(w, list) or len(w) != 2 or not all(count(t) for t in w)
                   or w not in resource["windows"] for w in windows)
            or any(a[1] > b[0] for a, b in zip(windows, windows[1:]))
            or (phase == "a100_acceptance" and any(high - low < _A100_SECONDS for low, high in windows))):
        return None
    return {"basis": "booked_phase_envelope_not_measured", "phase": phase, "resource": resource_id,
            "observed_seconds": None, "booking_sha256": booking["receipt_sha256"], "booked_windows": windows,
            "workload_sha256": workload}


def _measured(base, timing, phase, workload, resource, revision, cache, *, panel_sha256=None,
              scorer_protocol=None, model_config=None):
    if not timing:
        return None
    layout = resource["layout"]
    try:
        evidence = _cached_receipt(base, timing, cache)
        if not (evidence.get("schema_version") == 1 and evidence.get("scope") == "measured_occupied_process"
                and text(evidence.get("operator"))
                and evidence.get("source_revision") == revision and evidence.get("phase") == phase
                and evidence.get("workload_sha256") == workload and evidence.get("layout") == layout
                and evidence.get("environment_sha256") == resource["environment_sha256"]):
            return None
        log = _pinned_bytes(base / evidence["log"], evidence["log_sha256"], kind="occupied process timing log")
    except FileNotFoundError:
        return None
    measured = re.fullmatch(rb"elapsed_seconds=([0-9]+(?:\.[0-9]+)?)\nexit_status=0\n", log)
    if not measured:
        return None
    seconds = float(measured[1])
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    if phase == "development":
        official_slot = evidence.get("official_eval")
        if not official_slot:
            return None
        try:
            official = _cached_receipt(base, official_slot, cache)
        except FileNotFoundError:
            return None
        isolated = official.get("isolation") or {}
        native_seconds = official.get("process_elapsed_seconds")
        if not (official.get("tool") == "official-eval" and official.get("schema_version") == 1
                and official.get("scope") == "measured_unchanged_official_evaluator_launch"
                and official.get("status") == "ok" and official.get("source_revision") == revision
                and official.get("panel") == "development" and official.get("layout") == layout
                and official.get("panel_sha256") == panel_sha256
                and official.get("before") and official.get("before") == official.get("after")
                and isolated.get("network_disabled") is True and isolated.get("isolated_from_host_and_secrets") is True
                and type(native_seconds) in (int, float) and 0 < native_seconds <= seconds + .01):
            return None
        before = official["before"]
        if scorer_protocol != {"scorer_sources_sha256": digest_json(official.get("fixed_source_sha256")),
                               "tokenizer_sha256": (before.get("tokenizer") or {}).get("sha256"),
                               "token_bytes_sha256": (before.get("token_bytes") or {}).get("sha256")}:
            return None
        metadata = before.get("metadata") or {}
        if (not model_config or not digest(metadata.get("sha256")) or not text(metadata.get("path"))
                or metadata["sha256"] != official.get("metadata_sha256")):
            return None
        try:
            native_meta = _cached_receipt(base, {"receipt": metadata["path"], "receipt_sha256": metadata["sha256"]}, cache)
        except FileNotFoundError:
            return None
        if native_meta.get("model_config") != model_config:
            return None
        eval_pin = {"official_eval_sha256": official_slot["receipt_sha256"]}
    else:
        eval_pin = {}
    return {"seconds": seconds, "timing_sha256": timing["receipt_sha256"],
            "timing_log_sha256": evidence["log_sha256"], "workload_sha256": workload} | eval_pin


def _steady_rate(base, slot, index, profile, resource, revision, cache):
    from .telemetry import _NATIVE

    if not slot:
        return None
    phase = ("base", "sft")[index]
    try:
        attempt = _cached_receipt(base, slot["attempt"], cache)
        result = _cached_receipt(base, slot["result"], cache)
        plan = attempt["plan"]
        if not (attempt.get("scope") == "attempt_not_completion_evidence"
                and result.get("scope") == "completed_explicit_experiment_launch"
                and plan.get("scope") == "resolved_plan_not_execution_evidence"
                and result.get("action") == plan.get("action") == "train"
                and result.get("source_revision") == plan.get("source_revision") == revision
                and all(digest(result.get(k)) and result[k] == attempt.get(k)
                        for k in ("manifest_sha256", "approval_sha256"))
                and all(result.get(k) == plan.get(k) for k in
                        ("run_id", "candidate", "model_config", "layout", "lock_sha256", "seed"))
                and result.get("runtime_layout") == resource["layout"]
                and slot.get("environment_sha256") == resource["environment_sha256"]
                and _stage_profile(plan, index) == profile
                and not (_STEADY_OBSERVERS & plan["stages"][index]["user_config"].keys())
                and plan["stages"][index]["user_config"].get("save_every", -1) <= 0):
            return None
        log = _pinned_bytes(base / plan["evidence_dir"] / f"{phase}.log", slot["log_sha256"], kind="native timing log")
    except FileNotFoundError:
        return None
    start, width = slot.get("start"), slot.get("window_steps")
    if not (count(start) and start > 10 and count(width) and width >= 20
            and start + 3 * width <= plan["stages"][index]["user_config"]["num_iterations"]):
        return None
    observations = {}
    for line in log.decode(errors="replace").splitlines():
        match = _NATIVE.match(line)
        if match:
            step = int(match[1]) - index  # stock SFT prints after increment
            if start <= step < start + 3 * width:
                if step in observations:
                    return None
                observations[step] = float(match[4]) / 1000
    if len(observations) != 3 * width or not all(math.isfinite(s) and s > 0 for s in observations.values()):
        return None
    means = [math.fsum(observations[i] for i in range(low, low + width)) / width
             for low in range(start, start + 3 * width, width)]
    if max(means) > 1.1 * min(means):
        return None
    return {"stage": phase, "start": start, "window_steps": width, "window_mean_seconds": means,
            "seconds_per_update": max(means), "profile_sha256": profile, "log_sha256": slot["log_sha256"],
            "attempt_sha256": slot["attempt"]["receipt_sha256"], "result_sha256": slot["result"]["receipt_sha256"]}


def _train_timing(base, slot, plan, resource, revision, cache):
    # Start with steady update rates, then add startup and warmup overhead,
    # saves, capture and validation.
    if plan["needs_whole_timing"]:
        return None
    overheads, rates = [], []
    for i, stage in enumerate(("pt", "sft")):
        profile = plan["stage_profiles"][i]
        rate = _steady_rate(base, slot.get(stage + "_updates"), i, profile, resource, revision, cache)
        if rate is None:
            return None
        rates.append(rate | {"planned_updates": plan["steps"][i]})
        for phase, repeats in ((stage + "_setup_and_save", 1), (stage + "_validation", plan["validation_calls"][i]),
                               (stage + "_capture_update", plan["capture_updates"][i])):
            if repeats:
                measured = _measured(base, slot.get(phase), phase, profile, resource, revision, cache)
                if measured is None:
                    return None
                overheads.append(measured | {"phase": phase, "calls": repeats})
    outside_stages = _measured(base, slot.get("runner_setup"), "runner_setup", plan["stage_profiles"][0],
                               resource, revision, cache)
    if outside_stages is None:
        return None
    overheads.append(outside_stages | {"phase": "runner_setup", "calls": 1})
    seconds = (sum(r["seconds_per_update"] * r["planned_updates"] for r in rates)
               + sum(o["seconds"] * o["calls"] for o in overheads))
    return {"seconds": seconds, "steady_windows": rates, "fixed_overheads": overheads,
            "workload_sha256": plan["workload_sha256"]}


def _job(base, slot, phase, workload, calendar, revision, cache, *, expected_layout=None, plan=None, panel_sha256=None,
         scorer_protocol=None):
    if not slot or slot.get("resource") not in calendar["resources"]:
        return None
    resource_id = slot["resource"]
    resource = calendar["resources"][resource_id]
    layout = resource["layout"]
    if expected_layout is not None and layout != expected_layout and (
            layout["device_type"], layout["dtype"], layout["backend"], layout["world_size"]) != (
            expected_layout.get("device"), f"torch.{expected_layout.get('dtype')}", expected_layout.get("backend"),
            expected_layout.get("world_size")):
        return None
    if phase == "a100_acceptance" and (not _a100_grader_layout(layout) or resource["allocated_gpus"] != 1):
        return None
    if phase in _BOOKABLE_PHASES:
        return _booked_phase(base, slot, phase, workload, calendar, revision, cache, panel_sha256=panel_sha256,
                             scorer_protocol=scorer_protocol)
    measured = _measured(base, slot.get("timing"), phase, workload, resource, revision, cache,
                         panel_sha256=panel_sha256, scorer_protocol=scorer_protocol,
                         model_config=plan["controls"]["shape_and_decay"][0] if phase == "development" and plan else None)
    if measured is None and phase == "train" and plan is not None:
        measured = _train_timing(base, slot, plan, resource, revision, cache)
    if measured is None or not math.isfinite(measured["seconds"]):
        return None
    quantum = calendar["slot_seconds"]
    estimated = "steady_windows" in measured
    return measured | {"phase": phase, "resource": resource_id,
                       "basis": "steady_state_extrapolation" if estimated else "measured_occupied_process",
                       "observed_seconds": None if estimated else measured["seconds"],
                       "seconds": math.ceil(measured["seconds"] / quantum) * quantum}


def _schedule(jobs, calendar):
    end, gpu_seconds = calendar["current_offset_seconds"], 0
    bookings = []
    for job in jobs:
        resource = calendar["resources"][job["resource"]]
        booked = job.get("booked_windows")
        for low, high in booked if booked is not None else resource["windows"]:
            if booked is not None:
                if end > low:
                    continue
                start, duration = low, high - low
            else:
                start, duration = max(end, low), job["seconds"]
            if start + duration <= high:
                end = start + duration
                gpu_seconds += duration * resource["allocated_gpus"]
                bookings.append(job | {"seconds": duration, "start_seconds": start, "end_seconds": end})
                break
        else:
            return {"status": "unaffordable", "reason": "no_available_window", "phase": job["phase"],
                    "resource": job["resource"]}
    return {"status": "affordable" if gpu_seconds <= calendar["remaining_gpu_seconds"] else "unaffordable",
            "occupied_gpu_seconds": gpu_seconds, "calendar_seconds": end, "bookings": bookings}


def price(base, action, branches, eligible, revision, panel, cache, *, full_panel=None, audit_panel=None, as_of=None):
    """Price the bundle and each release option, including one full job restart."""
    slot = action.get("calendar")
    as_of = _utc_now() if as_of is None else as_of
    report = {"scope": _QUOTE_SCOPE, "status": "unpriced", "as_of_utc": as_of.isoformat(),
              "calendar_sha256": slot["receipt_sha256"] if slot else None}
    if not slot:
        return report | {"reason": "missing_resource_calendar"}
    try:
        calendar = _read_calendar(base, slot, revision, cache, as_of)
    except FileNotFoundError:
        return report | {"reason": "missing_resource_calendar"}
    except ValueError as error:
        return report | {"reason": str(error)}
    report.update(current_offset_seconds=calendar["current_offset_seconds"],
                  remaining_gpu_seconds=calendar["remaining_gpu_seconds"])
    missing = []

    def job(jobs, slots, phase, workload, label, expected_layout=None, plan=None, *, audit_panel=None):
        timed = _job(base, slots.get(phase), phase, workload, calendar, revision, cache,
                     expected_layout=expected_layout, plan=plan,
                     panel_sha256=panel if phase == "development" else audit_panel if phase in _AUDIT_PHASES else full_panel,
                     scorer_protocol=action.get("evaluation_protocol"))
        if timed is None:
            missing.append({"case": label, "phase": phase, "workload_sha256": workload})
        else:
            jobs.append(timed)
        return timed

    bundle = []
    cases = {}
    for plan, slot in zip(branches, action["branches"], strict=True):
        run = plan["run_id"]
        work = plan["workload_sha256"]
        timings = slot.get("jobs") or {}
        job(bundle, timings, "train", work, run, action.get("training_layout") or plan["layout"], plan)
        development = digest_json({"train_workload_sha256": work, "panel_sha256": panel})
        job(bundle, timings, "development", development, run, action.get("evaluation_layout"), plan)
        cases[work] = (plan, action.get("training_layout") or plan["layout"])
    for row in eligible:
        work = digest_json({k: row[k] for k in ("checkpoint_id", "checkpoint_sha256", "checkpoint_metadata_sha256",
                                                "origin_receipt_sha256", "lineage_flops")})
        cases.setdefault(work, (None, None))
    reserved = {}
    for work, (plan, training_layout) in cases.items():
        schedules = []
        timings = (action.get("release") or {}).get(work, {})
        original = job(schedules, timings, "full_release_eval", work, work)
        full_layout = calendar["resources"][original["resource"]]["layout"] if original else None
        if "paired_audit" in timings:
            audit = timings["paired_audit"]
            audit_layout = action.get("evaluation_layout")
            if (not isinstance(audit, dict) or not digest(audit_panel) or audit.get("panel_sha256") != audit_panel
                    or audit_layout is None):
                missing.append({"case": work, "phase": "paired_audit", "workload_sha256": work,
                                "reason": "audit requires the partitioned audit panel and frozen development layout"})
            else:
                for phase in _AUDIT_PHASES:
                    audit_work = digest_json({"release_workload_sha256": work, "role": phase})
                    job(schedules, audit, phase, audit_work, work, audit_layout, audit_panel=audit_panel)
        job(schedules, timings, "package", work, work)
        job(schedules, timings, "fresh_prepare", work, work)
        job(schedules, timings, "train", work, work, training_layout, plan)
        job(schedules, timings, "fresh_full_eval", work, work, full_layout)
        job(schedules, timings, "a100_acceptance", work, work)
        reserved[work] = schedules
    if missing:
        return report | {"reason": "missing_applicable_timing_booking_or_resource", "missing": missing}
    report["affordability_basis"] = "conditional_on_booked_release_phase_envelopes"

    scenarios = []
    for work, release in reserved.items():
        jobs = bundle + release
        # Reserve time for a full restart on the same resource before dependent work begins.
        for i, timed in enumerate(jobs):
            retry = timed | {"phase": "restart_" + timed["phase"]}
            scenario = _schedule(jobs[:i] + [retry] + jobs[i:], calendar)
            scenarios.append(scenario | {"release_workload_sha256": work, "restart_job": i})
            if scenario["status"] != "affordable":
                return report | {"status": "unaffordable", "limiting_scenario": scenarios[-1]}
    return report | {"status": "affordable", "gpu_seconds_limit": calendar["gpu_seconds_limit"],
                     "deadline_seconds": calendar["deadline_seconds"],
                     "longest_scenario": max(scenarios, key=lambda row: row["calendar_seconds"]),
                     "most_occupied_scenario": max(scenarios, key=lambda row: row["occupied_gpu_seconds"])}
