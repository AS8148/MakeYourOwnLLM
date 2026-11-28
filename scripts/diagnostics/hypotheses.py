"""Read-only tests of two competing explanations on frozen development items."""

from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from . import decision as official, strata
from .decision import count, digest, require, text

_TIERS = ("low", "middle", "high", "unknown")
_COMPARISONS = (("full", "dense"), ("full", "middle"), ("middle", "dense"))
_RECIPES = {"full": "C9", "middle": "C5", "dense": "C0"}
_MALFORMED = {"syntax_error", "empty_extracted_program", "unterminated_code_fence", "missing_extractable_answer"}
_RESOURCE_LIMITS = {"memory_limit_reported", "execution_timeout"}
_ARCHIVED_MALFORMED = {"empty_extracted_program", "syntactically_invalid_extracted_program"}
_CODE_BRANCHES = ("observed_generation_cap", "verified_test_assertion_failure", "verified_program_exception",
                  "malformed_syntax_or_extraction", "unknown_or_other")


def _development(released):
    frozen, bodies = official.build_partitions(released)
    return frozen["panels"]["development"], bodies["development"]


def _released_items(bodies, subset, ids):
    family = subset.split("/", 1)[0]
    return {row["id"]: row for name, body in bodies.items() if name.startswith(f"{family}_")
            for row, _ in official._jsonl(body) if row["id"] in ids and official._key(row)[0] == subset}


def _encode_example(tokenizer, render_chat, item, reference):
    native = item.get("answer") if item["family"] == "math" else None
    if text(native):
        require(reference is None or reference == native, f"reference differs from the released answer: {item['id']}")
        reference = native
    elif reference is None:
        return None, "reference_unavailable"
    require(text(reference), f"expected a nonempty reference continuation: {item['id']}")
    prompt = render_chat(item["question"])
    answer = tokenizer.encode(reference)
    if not answer:
        return None, "reference_has_no_tokens"
    if len(prompt) + len(answer) > 257:
        return None, "exceeds_loop_probe_token_bound"
    return {"id": item["id"], "reference": reference, "answer_start": len(prompt), "tokens": prompt + answer,
            "mask": [0] * len(prompt) + [1] * len(answer)}, None


def _prepare(args):
    panel, bodies = _development(args.released)
    doc = official._pinned_receipt(args.references, args.references_sha256, kind="reference roster")
    subset, requested = doc.get("subset"), doc.get("items")
    require(doc.get("schema_version") == 1 and doc.get("panel_sha256") == panel["panel_sha256"]
            and subset in panel["membership"] and isinstance(requested, list) and 1 <= len(requested) <= 16,
            "choose 1–16 reference items on one exact development subset")
    ids = set()
    membership = set(panel["membership"][subset])
    for row in requested:
        require(isinstance(row, dict) and row.keys() <= {"id", "reference"} and text(row.get("id"))
                and row["id"] in membership and row["id"] not in ids, "duplicate or non-development reference item")
        ids.add(row["id"])
    items = _released_items(bodies, subset, ids)
    official.check_course_files(strata._RENDERER_PATHS)
    tokenizer = strata._trusted_tokenizer(args.tokenizer, args.tokenizer_sha256)
    render_chat = strata._chat_renderer(tokenizer)
    examples, omissions = [], []
    for row in requested:
        example, reason = _encode_example(tokenizer, render_chat, items[row["id"]], row.get("reference"))
        if reason:
            omissions.append({"id": row["id"], "reason": reason})
        else:
            examples.append(example)
    payload = (json.dumps(examples, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    require(not args.examples.resolve().is_relative_to(args.released.resolve())
            and (args.output is None or args.output.resolve() != args.examples.resolve()),
            "write new examples outside the released suite, separate from the preparation receipt")
    with args.examples.open("xb") as stream:
        stream.write(payload)
    return official._receipt(args, "hypothesis-examples", "eval_only_reference_tokenization",
                             status="partial" if omissions and examples else "not_observed" if omissions else "ok",
                             panel="development", panel_sha256=panel["panel_sha256"], subset=subset,
                             references_sha256=args.references_sha256, tokenizer_sha256=args.tokenizer_sha256,
                             examples=str(args.examples), examples_sha256=hashlib.sha256(payload).hexdigest(),
                             requested=len(requested), encoded=len(examples), omitted=omissions)


def _paired(base, slot, bound, seed, cache):
    receipt = official._cached_receipt(base, slot, cache)
    require(receipt.get("tool") == "paired-eval" and receipt.get("schema_version") == 1
            and receipt.get("status") == "ok" and all(receipt.get(k) == v for k, v in bound.items()),
            "expected successful paired development evidence for this panel and source")
    matches = [row for row in receipt["seeds"] if type(row.get("seed")) is int and row["seed"] == seed]
    require(len(matches) == 1 and matches[0].get("reference") and matches[0].get("candidate"),
            "expected a complete, unique official comparison on the declared seed")
    return receipt, matches[0]


def _operation_rows(receipt, seed_row, panel):
    report = receipt.get("item_strata") or {}
    contrast, binding = report.get("contrast") or {}, report.get("binding") or {}
    subset = contrast.get("subset")
    require(contrast.get("axis") == "operation_count" and subset in panel["membership"]
            and (report.get("chronology") or {}).get("operator_attested_before_outcomes") is True
            and all(strata.matches_launch(seed_row[role], binding) for role in ("reference", "candidate")),
            "both official arms must bind the operation-count prerun")
    reports = [row for row in report["seeds"] if row.get("seed") == seed_row["seed"]]
    require(len(reports) == 1 and isinstance(reports[0].get("items"), list),
            "missing keyed operation-count rows; regenerate paired-eval from the archived receipts")
    rows = {}
    for item in reports[0]["items"]:
        key = official._key(item)
        require(key not in rows and count(item.get("prompt_tokens")) and item["prompt_tokens"] > 0
                and type(item.get("renderer_truncated")) is bool and (item["value"] is None or count(item["value"]))
                and type(item.get("reference_correct")) is bool and type(item.get("candidate_correct")) is bool,
                f"invalid or duplicate operation-count observation: {key}")
        value = item["value"]
        tier = "unknown" if value is None else "low" if value <= contrast["low_max"] else (
            "high" if value >= contrast["high_min"] else "middle")
        require(item.get("tier") == tier, f"operation-count tier differs from the prerun: {key}")
        rows[key] = item
    require(rows.keys() == {(subset, i) for i in panel["membership"][subset]},
            "operation-count roster must cover the exact frozen subset")
    return report, rows


def _loop_rows(base, slot, bound, report, full, official_rows, bodies, cache):
    if slot is None:
        return {}, None, "no_loop_probe_supplied"
    pin = slot.get("examples_sha256")
    require(digest(pin) and report.get("loop_examples_sha256") == pin,
            "loop examples must match the digest declared on both strata preruns")
    probe = official._cached_receipt(base, slot, cache)
    ck = probe.get("checkpoint") or {}
    stage, tag, step = full["checkpoint_id"].split(":")
    tokenizer_pin = full["source_and_tokenizer"]["tokenizer_sha256"]
    require(probe.get("schema_version") == 1 and probe.get("tool") == "loop-probe"
            and probe.get("source_revision") == bound["source_revision"]
            and (ck.get("stage"), ck.get("tag"), ck.get("step")) == (stage, tag, int(step))
            and ck.get("model_sha256") == full["checkpoint_sha256"]
            and ck.get("meta_sha256") == full["metadata_sha256"]
            and ck.get("tokenizer_sha256") == slot.get("tokenizer_sha256") == tokenizer_pin,
            "loop probe checkpoint, tokenizer or source differs from the official full-cycle launch")
    examples = official._decode(official._artifact_bytes(base, slot, "examples"))
    require((probe.get("example_source") or {}).get("sha256") == pin
            and isinstance(examples, list) and 1 <= len(examples) <= 16,
            "loop probe must bind the 1–16 frozen examples")
    subset = report["contrast"]["subset"]
    ids = set()
    for example in examples:
        require(isinstance(example, dict) and text(example.get("id")) and example["id"] not in ids
                and (subset, example["id"]) in official_rows and official_rows[subset, example["id"]]["tier"] != "unknown",
                "probe item is duplicated, unannotated or outside the preregistered subset")
        ids.add(example["id"])
    released_items = _released_items(bodies, subset, ids)
    official.check_course_files(strata._RENDERER_PATHS)
    tokenizer = strata._trusted_tokenizer(base / slot["tokenizer"], tokenizer_pin)
    render_chat = strata._chat_renderer(tokenizer)
    for example in examples:
        expected, reason = _encode_example(tokenizer, render_chat, released_items[example["id"]], example.get("reference"))
        require(reason is None and example == expected and all(type(x) is int for x in example["tokens"] + example["mask"])
                and type(example["answer_start"]) is int
                and example["answer_start"] == official_rows[subset, example["id"]]["prompt_tokens"],
                "probe tokens or answer mask differ from the exact rendered prompt and frozen reference")
    if probe.get("status") in ("failed", "not_observed"):
        return {}, None, f"loop_probe_{probe['status']}"
    require(probe.get("status") == "ok", "unexpected loop probe status")
    measured = official._validated_loop_probe(probe)[0]
    by_id = {item["id"]: item for item in measured}
    require(by_id.keys() == ids, "loop receipt item IDs differ from the preregistered roster")
    for example in examples:
        row = by_id[example["id"]]
        token_pin = hashlib.sha256(json.dumps(example["tokens"], separators=(",", ":")).encode()).hexdigest()
        require(row.get("token_ids_sha256") == token_pin
                and row["target_mask_sha256"] == hashlib.sha256(bytes(example["mask"][1:])).hexdigest()
                and row["valid_targets"] == sum(example["mask"]),
                "loop receipt does not measure the preregistered tokens and shifted answer mask")
    return by_id, probe["absolute_tolerance"], None


def _flip(left, right):
    return "win" if right > left else "loss" if right < left else "tie"


def _training_origin(base, slot, arm, recipe, revision, cache):
    """Verify which training stages and charges produced the checkpoint behind an archived score."""
    from .release import SEAL_SHA256

    result = official._cached_receipt(base, slot, cache)
    attempt = official._cached_receipt(base, {"receipt": slot["attempt"], "receipt_sha256": slot["attempt_sha256"]}, cache)
    plan = attempt["plan"]
    binding = {"schema_version": 1, "action": "train", "run_id": arm["run_id"], "source_revision": revision,
               "lock_sha256": SEAL_SHA256}
    require(result.get("scope") == "completed_explicit_experiment_launch"
            and attempt.get("scope") == "attempt_not_completion_evidence"
            and plan.get("scope") == "resolved_plan_not_execution_evidence" and plan.get("parent") is None
            and all(result.get(k) == plan.get(k) == v for k, v in binding.items())
            and all(result.get(k) == plan.get(k) for k in ("cache_dir", "candidate", "seed", "model_config", "layout"))
            and all(digest(result.get(k)) and result[k] == attempt.get(k) for k in ("manifest_sha256", "approval_sha256"))
            and all(plan.get(k) == arm["source_and_tokenizer"][k] for k in ("tokenizer_sha256", "token_bytes_sha256")),
            "native fresh PT runner attempt/result, scored run or input binding unavailable")
    pins = ("checkpoint_id", "checkpoint_sha256", "metadata_sha256")
    stages, checkpoints = plan["stages"], result["checkpoints"]
    scored = [i for i, ck in enumerate(checkpoints) if all(ck.get(k) == arm[k] for k in pins)]
    require(len(stages) == len(checkpoints) == 2 and len(scored) == 1, "runner does not bind the exact scored checkpoint")
    lineage_flops = checkpoints[scored[0]]["lineage_flops"]
    require(count(lineage_flops) and lineage_flops > 0 and official._equal_number(arm["lineage_flops"], lineage_flops),
            "runner lineage charge differs from the exact scored checkpoint")
    with strata._cpu_offline_imports():
        from scripts.experiment import _model, _stage_layout

        expected_config, _, _, nominal_decay = _model(recipe)  # Resolve the runner's graph without a checkpoint or forward pass.
    runtime = result["runtime_layout"]
    layout, actual_seed = result["layout"], result["seed"]
    require(type(actual_seed) is int and count(layout["world_size"]) and layout["world_size"] > 0
            and runtime["world_size"] == layout["world_size"] and runtime["device_type"] == layout["device"]
            and runtime["dtype"] == f"torch.{layout['dtype']}" and runtime["backend"] == layout["backend"],
            "completed training runtime differs from the planned layout")
    checks = {"registered_graph": result["candidate"] == recipe
              and official.digest_json(result["model_config"]) == official.digest_json(expected_config)}
    controls, cumulative, parent, raw_decay = [], 0, None, None
    for index, (stage, ck) in enumerate(zip(stages, checkpoints)):
        kind = ("base", "sft")[index]
        ident, flags = ck["checkpoint_id"], stage["user_config"]
        require(official.checkpoint_id(ident) and ident.startswith(f"{kind}:") and ident == stage["checkpoint_id"]
                and stage["parent"] == parent, "native PT/SFT checkpoint lineage does not match the resolved stages")
        parent = ident
        step = int(ident.rsplit(":", 1)[1])
        micro, batch, accum = flags["device_batch_size"], flags["batch_size"], stage["accumulation"]
        seq_len = _stage_layout(plan, stage)["seq_len"]
        require(all(count(x) and x > 0 for x in (step, micro, batch, accum, plan["flops_per_position"]))
                and flags["num_iterations"] == step and batch == micro * layout["world_size"] * accum
                and count(seq_len) and (seq_len == result["model_config"]["sequence_len"] if kind == "base"
                                       else 1 < seq_len <= result["model_config"]["sequence_len"])
                and stage["positions"] == step * batch * seq_len
                and count(stage["flops"]) and stage["flops"] == stage["positions"] * plan["flops_per_position"]
                and isinstance(stage["data"], dict) and bool(stage["data"]),
                "runner stage updates, training layout, source bindings or paid positions are inconsistent")
        cumulative += stage["flops"]
        require(ck["lineage_flops"] == cumulative, "runner stage charge differs from the completed lineage")
        skip = official._RECORDER_FLAGS | {"model_tag", "output_tag", "model_step"}
        if kind == "base":
            checks["actual_seed"] = type(flags.get("seed")) is int and flags["seed"] == actual_seed
            raw_decay = flags.get("weight_decay")
            if flags.get("matrix_optimizer", "muon") == "muon":
                checks["runner_scaled_muon_decay"] = raw_decay == nominal_decay
                skip = skip | {"weight_decay"}  # Each graph has its own verified shape-adjusted decay.
        controls.append({"stage": kind, "data": stage["data"], "positions": stage["positions"], "accumulation": accum,
                         "policy": {k: v for k, v in flags.items() if k not in skip}})
        if index == scored[0]:
            break
    return {"candidate": result["candidate"], "seed": actual_seed, "checks": checks, "layout": runtime,
            "raw_pt_weight_decay": raw_decay, "receipt_sha256": slot["receipt_sha256"], "attempt_sha256": slot["attempt_sha256"],
            "lineage_flops": lineage_flops}, controls


def _training_controls(base, slots, arms, seed, revision, cache):
    evidence, signatures = {}, {}
    for role, recipe in _RECIPES.items():
        slot = (slots or {}).get(role)
        if slot is None:
            evidence[role] = {"status": "not_observed", "reason": "no_native_training_origin_pin"}
            continue
        try:
            row, controls = _training_origin(base, slot, arms[role], recipe, revision, cache)
        except (KeyError, TypeError, OSError, ValueError) as exc:
            evidence[role] = {"status": "not_observed", "reason": str(exc)}
            continue
        row["checks"]["declared_seed"] = row["seed"] == seed
        row["status"] = "matched" if all(row["checks"].values()) else "mismatched"
        evidence[role] = row
        signatures[role] = (row["layout"], controls)
    statuses = {row["status"] for row in evidence.values()}
    differing = [field for index, field in enumerate(("training_layout", "paid_stage_data_policy_or_layout"))
                 if len(signatures) == len(arms) and any(value[index] != signatures["full"][index]
                                                      for value in signatures.values())]
    status = ("mismatched" if "mismatched" in statuses or differing else "not_observed" if "not_observed" in statuses
              else "matched")
    return {"status": status, "arms": evidence, "differences": differing,
            "scope": "native_runner_bound_policy_and_positions_not_equality_of_consumed_tensors_or_warm_state"}


def _recurrence(base, config, bound, panel, bodies, dense, middle, cache):
    dense_receipt, dense_row = dense
    middle_receipt, middle_row = middle
    full = dense_row["candidate"]
    arms = {"full": full, "dense": dense_row["reference"], "middle": middle_row["reference"]}
    require(full == middle_row["candidate"] and len({a["checkpoint_sha256"] for a in arms.values()}) == 3
            and len({a["checkpoint_id"] for a in arms.values()}) == 3
            and all(a["layout"] == full["layout"] and a["source_and_tokenizer"] == full["source_and_tokenizer"]
                    for a in arms.values()), "paired receipts must share the exact full launch and matched evaluation protocol")
    training = _training_controls(base, config.get("training_origins"), arms, config["seed"], bound["source_revision"], cache)
    left, left_items = _operation_rows(dense_receipt, dense_row, panel)
    right, right_items = _operation_rows(middle_receipt, middle_row, panel)
    require(all(left.get(field) == right.get(field) for field in ("contrast", "loop_examples_sha256", "max_relative_flop_gap"))
            and all(left["binding"][field] == right["binding"][field] for field in
                    ("strata_sha256", "annotations_sha256", "tokenizer_sha256")),
            "paired contrasts must use the same frozen operation counts, bins, loop roster and FLOP tolerance")
    measured, tolerance, unavailable = _loop_rows(base, config.get("loop"), bound, left, full, left_items, bodies, cache)
    cells = {tier: {"n": 0, "context_headroom_limited": 0, "renderer_truncated": 0,
                    "official": {f"{a}_vs_{b}": Counter() for a, b in _COMPARISONS},
                    "probed_items": 0, "valid_targets": 0, "nll_delta_sum": 0.0, "target_gains": 0, "target_losses": 0,
                    "joint_directions": Counter()} for tier in _TIERS}
    context = [a["model_context_tokens"] for a in arms.values()]
    headroom = min(context) if all(count(x) and x > 0 for x in context) else None
    items = []
    for key, item in sorted(left_items.items()):
        other = right_items[key]
        require(all(item[field] == other[field] for field in
                    ("candidate_correct", "tier", "value", "prompt_tokens", "renderer_truncated")),
                f"official full outcome or preregistered item measurements differ: {key}")
        correct = {"full": item["candidate_correct"], "dense": item["reference_correct"],
                   "middle": other["reference_correct"]}
        cell = cells[item["tier"]]
        cell["n"] += 1
        cell["renderer_truncated"] += item["renderer_truncated"]
        limited = None if headroom is None else headroom - item["prompt_tokens"] < official.OFFICIAL_CONFIG["max_new_tokens"]
        cell["context_headroom_limited"] += limited is True
        flips = {f"{a}_vs_{b}": _flip(correct[b], correct[a]) for a, b in _COMPARISONS}
        for pair, flip in flips.items():
            cell["official"][pair][flip] += 1
        row = {field: item[field] for field in ("family", "subset", "id", "tier", "value", "prompt_tokens", "renderer_truncated")}
        row.update(correct=correct, official_flips=flips, context_headroom_limited=limited, teacher_forced=None)
        if (measurement := measured.get(key[1])) is not None:
            n = measurement["valid_targets"]
            delta = measurement["two_pass_nll_sum"] - measurement["one_pass_nll_sum"]
            gains, losses = (measurement[k] for k in ("wrong_to_correct_targets", "correct_to_wrong_targets"))
            direction = "improved" if delta / n < -tolerance else "worsened" if delta / n > tolerance else "unchanged"
            cell["probed_items"] += 1
            cell["valid_targets"] += n
            cell["nll_delta_sum"] += delta
            cell["target_gains"] += gains
            cell["target_losses"] += losses
            cell["joint_directions"][f"{flips['full_vs_dense']}/{flips['full_vs_middle']}/{direction}"] += 1
            row["teacher_forced"] = {"valid_targets": n, "delta_nll_per_target": delta / n, "direction": direction,
                                     "target_gains": gains, "target_losses": losses,
                                     "target_mask_sha256": measurement["target_mask_sha256"]}
        items.append(row)
    deltas = {}
    for tier, cell in cells.items():
        n, targets = cell["n"], cell["valid_targets"]
        cell["unprobed_items"] = n - cell["probed_items"]
        cell["delta_nll_per_target"] = cell.pop("nll_delta_sum") / targets if targets else None
        if headroom is None:
            cell["context_headroom_limited"] = None
        deltas[tier] = {}
        for pair, flips in cell["official"].items():
            net = flips["win"] - flips["loss"]
            deltas[tier][pair] = Fraction(net, n) if n else None
            cell["official"][pair] = {k: flips[k] for k in ("win", "loss", "tie")} | {"delta": net / n if n else None}
    flops = {role: row.get("lineage_flops") for role, row in training["arms"].items()}
    have_flops = all(count(value) for value in flops.values())
    gap = max(flops.values()) - min(flops.values()) if have_flops else None
    gap_limit = left.get("max_relative_flop_gap", 0)
    relative_gap = Fraction(gap, max(flops.values()) or 1) if have_flops else None
    compute_match = relative_gap <= Fraction(str(gap_limit)) if relative_gap is not None else None
    low, high = cells["low"], cells["high"]
    pairs = ("full_vs_dense", "full_vs_middle")
    controls = None
    if training["status"] != "matched":
        direction = "training_controls_mismatched" if training["status"] == "mismatched" else "training_controls_unavailable"
    elif not compute_match or any(c["renderer_truncated"] or c["context_headroom_limited"] != 0 for c in (low, high)):
        direction = "compute_or_context_confounded"
    elif min(low["n"], high["n"]) < left["contrast"]["min_items"]:
        direction = "insufficient_preregistered_items"
    else:
        controls = {pair: "supports" if deltas["high"][pair] > max(0, deltas["low"][pair]) else "contradicts"
                    if deltas["high"][pair] < max(0, deltas["low"][pair]) else "neutral" for pair in pairs}
        direction = controls[pairs[0]] if controls[pairs[0]] == controls[pairs[1]] else "mixed_across_controls"
    joint = high["joint_directions"]
    support = joint["win/win/improved"]
    opposition = joint["win/win/worsened"]
    teacher = ("mixed_same_item_signals" if support and opposition else "aligned_on_some_same_items" if support
               else "worsened_on_some_same_item_official_wins" if opposition else
               "no_aligned_high_tier_joint_wins" if high["probed_items"] else "not_observed")
    unavailable = unavailable or ("no_measurements_in_high_operation_tier" if not high["probed_items"] else None)
    action = ("Supply verified same-seed native C9/C5/C0 runs under the same paid-stage policy and layout."
              if training["status"] != "matched" else
              "Equalize lineage compute and effective context first without changing the registered item roster."
              if direction == "compute_or_context_confounded" else
              "Fill the declared high-tier reference coverage before interpreting alignment." if unavailable else
              "Balance the same high-tier wins and losses across both controls and localize directional disagreements.")
    return {"scope": "matched_development_official_flips_and_frozen_answer_token_ablation", "contrast": left["contrast"],
            "checkpoint_arms": {role: {k: arm[k] for k in ("checkpoint_id", "checkpoint_sha256", "metadata_sha256",
                                  "launch_sha256", "rows_sha256", "lineage_flops")}
                                for role, arm in arms.items()},
            "training_controls": training,
            "compute_match": {"scope": "native_runner_exact_cumulative_integer_flops", "archived_flops": flops,
                              "absolute_gap": gap, "relative_gap": float(relative_gap) if relative_gap is not None else None,
                              "preregistered_max_relative_gap": gap_limit, "within_tolerance": compute_match},
            "official_signal": direction, "official_signal_by_control": controls,
            "teacher_forced_signal": teacher, "teacher_forced_unavailable": unavailable,
            "strata": cells, "items": items,
            "limitations": "Pre-outcome declarations are launch-bound operator attestations, not independent timestamps. "
                           "Operation counts are annotated, context headroom is not observed truncation, and the bounded "
                           "reference sample may not represent its tier. A second-pass teacher-forced difference does not "
                           "establish a greedy gain or identify the effect of architecture, training, or decode policy.",
            "next_matched_experiment": action + " Hold data exposure and rendering fixed across three checkpoint roles. "
                "Pair the same preregistered low/high item greedy flips with their exact reference-mask target deltas."}


def _code_fork(receipt, seed_row, panel):
    lost = seed_row.get("code_regressions")
    if lost is None:
        return {"status": "not_observed", "reason": "regenerate paired-eval for keyed Python losses"}
    diagnoses = (receipt.get("diagnoses") or {})
    traces = {}
    for item in diagnoses.get("items", []):
        if item.get("checkpoint_sha256") == seed_row["candidate"]["checkpoint_sha256"] and item.get("paired_regression") is True:
            key = official._key(item)
            require(key not in traces, "duplicate candidate regression trace")
            traces[key] = item
    counts, seen, cases = Counter(), set(), []
    code_ids = {s: set(ids) for s, ids in panel["membership"].items() if s.startswith("code/")}
    for item in lost:
        key = official._key(item)
        require(key[1] in code_ids.get(key[0], ()) and key not in seen
                and type(item.get("official_over_allowance")) is bool, "invalid or duplicate Python regression item")
        seen.add(key)
        trace = traces.get(key, {})
        exact_generation = trace.get("generation_parity") == "exact" and trace.get("parity") != "drift"
        exact_score = exact_generation and trace.get("scorer_parity") == "exact" and trace.get("parity") == "exact"
        labels = set(trace.get("observed_labels", ())) if exact_generation else set()
        if "observed_generation_cap" in labels:
            branch = "observed_generation_cap"
        elif labels & _RESOURCE_LIMITS:
            branch = "unknown_or_other"
        elif exact_score and "test_assertion_failure" in labels:
            branch = "verified_test_assertion_failure"
        elif exact_score and "execution_exception" in labels and trace.get("execution_failure_origin") in ("test", "imports_or_candidate"):
            branch = "verified_program_exception"
        elif (labels & _MALFORMED or trace.get("archived_assembled_syntax_error") is True
              or item.get("archived_output_state") in _ARCHIVED_MALFORMED):
            branch = "malformed_syntax_or_extraction"
        else:
            branch = "unknown_or_other"
        counts[branch] += 1
        cases.append(item | {"branch": branch, "trace_sha256": trace.get("trace_sha256"),
                             "observed_labels": sorted(labels), "generation_parity": trace.get("generation_parity"),
                             "scorer_parity": trace.get("scorer_parity"),
                             "execution_failure_origin": trace.get("execution_failure_origin"),
                             "archived_assembled_syntax_error": trace.get("archived_assembled_syntax_error")})
    per_subset = Counter(s for s, _ in seen)
    require(all(per_subset[s] == row["losses"] for s, row in seed_row["subsets"].items() if s.startswith("code/")),
            "keyed Python losses do not match the paired official denominators")
    require(all(key in seen for key in traces if key[0].startswith("code/")), "traced Python regression is not a paired loss")
    return {"status": "observed" if lost else "no_candidate_losses", "scope": "reference_correct_candidate_wrong_only",
            "candidate": seed_row["candidate"]["checkpoint_id"], "reference": seed_row["reference"]["checkpoint_id"],
            "denominator": len(lost), "counts": {k: counts[k] for k in _CODE_BRANCHES},
            "diagnosis_sha256": diagnoses.get("diagnosis_sha256"), "cases": cases,
            "precedence": "Observed cap first (can coexist with incomplete syntax); resource-labeled rows stay other; "
                          "then exact matched execution (more direct than standalone syntax), malformed output, or unknown/other. "
                          "These are observations, not exclusive causes. Over allowance is not a generation cap. "
                          "Resource and external failures remain other, and parseable code alone does not prove behavior failure.",
            "next_matched_experiment": "Use the exact candidate-loss IDs. Compare response fit on cap traces, output "
                "structure on malformed rows, and requested APIs/edge cases on exact test or program exceptions. "
                "Leave unknowns unassigned until matched evidence is available."}


def _command(args):
    config = official._pinned_receipt(args.manifest, args.manifest_sha256, kind="hypotheses manifest")
    panel, bodies = _development(args.released)
    bound = {"panel": "development", "panel_sha256": panel["panel_sha256"], "source_revision": config.get("source_revision")}
    seed = config.get("seed")
    require(config.get("schema_version") == 1 and text(bound["source_revision"])
            and all(config.get(k) == v for k, v in bound.items()) and type(seed) is int and seed in (42, 137, 271),
            "expected a pinned hypotheses manifest for one planned development seed")
    dense, middle = config.get("full_vs_dense"), config.get("full_vs_middle")
    python_pair = config.get("python_pair") or dense
    require((dense is None) == (middle is None) and python_pair is not None
            and (dense is not None or not (config.get("loop") or config.get("training_origins"))),
            "supply both recurrence pairs, or an explicit Python-only pair")
    cache, recurrence = {}, None
    if dense is not None:
        recurrence = _recurrence(args.manifest.parent, config, bound, panel, bodies,
                                 _paired(args.manifest.parent, dense, bound, seed, cache),
                                 _paired(args.manifest.parent, middle, bound, seed, cache), cache)
    python = _code_fork(*_paired(args.manifest.parent, python_pair, bound, seed, cache), panel)
    return official._receipt(args, "hypotheses", "development_diagnostic_only_not_selection_or_spending",
                             status="partial" if python["status"] == "not_observed" or (recurrence is not None and
                                 (recurrence["teacher_forced_unavailable"] or
                                  recurrence["training_controls"]["status"] != "matched")) else "ok",
                             **bound, seed=seed, manifest_sha256=args.manifest_sha256, recurrence=recurrence,
                             python_regressions=python,
                             evidence_sha256={k: slot["receipt_sha256"] for k, slot in
                                 (("full_vs_dense", dense), ("full_vs_middle", middle), ("python_pair", python_pair),
                                  ("loop", config.get("loop"))) if slot is not None})


def register(subparsers):
    prepare = subparsers.add_parser("hypothesis-examples", help="encode exact development prompts and frozen references without scoring")
    prepare.add_argument("--released", type=Path, default=Path("data/val"))
    prepare.add_argument("--references", type=Path, required=True)
    prepare.add_argument("--references-sha256", required=True)
    prepare.add_argument("--tokenizer", type=Path, required=True)
    prepare.add_argument("--tokenizer-sha256", required=True)
    prepare.add_argument("--examples", type=Path, required=True, help="new loop-probe JSON example file")
    prepare.set_defaults(handler=_prepare)
    runner = subparsers.add_parser("hypotheses", help="join pinned same-item recurrence and Python-regression evidence")
    runner.add_argument("--released", type=Path, default=Path("data/val"))
    runner.add_argument("--manifest", type=Path, required=True)
    runner.add_argument("--manifest-sha256", required=True)
    runner.set_defaults(handler=_command)
