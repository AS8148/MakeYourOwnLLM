"""Read-only diagnostics for fixed RL receipts and explicit recurrent graph ablations."""

import hashlib
import inspect
import json
import math
import os
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

_DOMAINS = ("math", "code")
_RL_LOG = re.compile(
    r"^Step (\d+) \| (math|code) \| mean reward (\S+) \| math (\S+)/(\S+) "
    r"code (\S+)/(\S+) tokens \| (\d+)s\s*$"
)
_OFFICIAL_DIFFERENCE = (
    "The official scorer uses unchanged greedy generation (one sample, up to 512 new tokens subject to "
    "context and allowance), answer/program extraction, released checks and subset macro scoring."
)


def _bounded_json(path, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Diagnostic input exceeds {limit} bytes: {path}")
    return json.loads(data), {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def _number(value, name):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _token_ids(tokens, *, min_length, max_length):
    if not isinstance(tokens, list) or not min_length <= len(tokens) <= max_length or any(
        type(t) is not int or t < 0 for t in tokens
    ):
        raise ValueError("Invalid or over-limit token ID sequence")


def _group_stats(group, special, rl):
    prompt, completions, rewards, columns = (group[key] for key in ("prompt", "completions", "rewards", "decode_steps"))
    _token_ids(prompt, min_length=1, max_length=8192)
    prompt_len = len(prompt)
    if len(completions) != rl.NUM_SAMPLES or len(rewards) != rl.NUM_SAMPLES or any(
        type(r) not in (int, float) or r not in (0, 1) for r in rewards
    ):
        raise ValueError("Expected the fixed number of samples and binary rewards per problem")
    if type(columns) is not int or not 1 <= columns <= rl.MAX_NEW_TOKENS:
        raise ValueError("Invalid generate_multi decode_steps")
    lengths = []
    for completion in completions:
        _token_ids(completion, min_length=0, max_length=columns)
        lengths.append(len(completion))
        if special["assistant_end"] in completion or prompt[0] in completion:  # fixed rendering starts with BOS
            raise ValueError("generate_multi excludes terminal tokens")
    # Every active row either returns the current token (including forced calculator
    # tokens) or drops its single terminating token. The cap can stop unfinished rows.
    if columns != min(rl.MAX_NEW_TOKENS, max(lengths) + 1):
        raise ValueError("Decode columns are inconsistent with the longest returned completion")
    rows = rl.training_rows(prompt, completions, rewards, special)
    advantages = [a for _, _, a in rows]
    reward_count = sum(rewards)
    if sum(advantages) != 0 or any(a != r - reward_count / rl.NUM_SAMPLES for a, r in zip(advantages, rewards)):
        raise ValueError("Observed rows do not have fixed group centering")
    n_returned = sum(lengths)
    n_at_cap = lengths.count(rl.MAX_NEW_TOKENS)
    # Stock prompt positions are all masked, and the prompt is nonempty.
    # Count only the returned and synthetic continuation suffix.
    valid = [sum(mask[prompt_len:]) for _, mask, _ in rows]
    n_synthetic_supervised = sum(mask[-1] for length, (_, mask, _) in zip(lengths, rows)
                                 if length < rl.MAX_NEW_TOKENS)
    valid_total = sum(valid)
    n_tool_masked = n_returned + n_synthetic_supervised - valid_total
    stats = {
        "id": group["id"], "source": group["source"], "rank": group["rank"],
        "reward_count": reward_count, "samples": len(rewards),
        "reward_class": "all_wrong" if reward_count == 0 else "all_correct" if reward_count == len(rewards) else "mixed",
        "mean_abs_advantage": sum(map(abs, advantages)) / len(advantages),
        "prompt_tokens": prompt_len, "returned_completion_tokens": n_returned,
        "completion_length_histogram": dict(sorted(Counter(lengths).items())),
        "at_completion_cap": n_at_cap, "synthetic_assistant_end_tokens": len(rewards) - n_at_cap,
        "synthetic_supervised_end_targets": n_synthetic_supervised,
        "policy_masked_tool_output_tokens": n_tool_masked, "decode_steps": columns,
        "logical_decode_row_columns": len(rewards) * columns,
        "valid_targets": valid_total,
        "nonzero_credit_targets": sum(n for n, a in zip(valid, advantages) if a != 0),
        "debit_tokens": sum(len(tokens) for tokens, _, _ in rows),
        "generation_flops": (_number(group["generation_flops"], "generation_flops") if "generation_flops" in group else None),
    }
    if "reward_failure_categories" in group:
        labels = group["reward_failure_categories"]
        if len(labels) != len(rewards) or any(label is not None and (r != 0 or not isinstance(label, str) or not label)
                                             for label, r in zip(labels, rewards)):
            raise ValueError("Misaligned observed reward failure categories")
        stats["observed_reward_failure_categories"] = dict(Counter(label for label in labels if label is not None))
    return rows, stats


def _rank_policy_layout(lengths, valid_targets, train_rows):
    # Stock sorts by row length before padding each rank-local microbatch.
    lengths.sort()
    size = len(lengths)
    positions = sum(min(train_rows, size - i) * (lengths[min(size, i + train_rows) - 1] - 1)
                    for i in range(0, size, train_rows))
    return positions, max(1, valid_targets)


def _rl_observations(doc, *, rl=None):
    if rl is None:
        from nanochat import rl

    mode = doc.get("mode")
    if doc.get("schema_version") != 1 or mode not in ("trajectory", "frozen_replay"):
        raise ValueError("Expected v1 RL observations with mode trajectory or frozen_replay")
    world_size = doc["world_size"]
    if type(world_size) is not int or world_size < 1 or rl.PROBLEMS_PER_STEP % world_size:
        raise ValueError("Invalid world size for fixed RL")
    special = doc["special"]
    expected_special = {"assistant_end", "python_end", "output_start", "output_end"}
    if not expected_special <= special.keys() or len({special[key] for key in expected_special}) != len(expected_special):
        raise ValueError("Missing or duplicated RL special IDs")
    _token_ids([special[key] for key in expected_special], min_length=4, max_length=4)
    steps = doc["steps"]
    if not 1 <= len(steps) <= 32:
        raise ValueError("Capture 1–32 sampled RL steps")
    exact = mode == "trajectory"
    initial = None
    done = dict.fromkeys(_DOMAINS, 0)
    if exact:
        budget = {d: _number(doc["budget"][d], f"{d} budget") for d in _DOMAINS}
        if not sum(budget.values()):
            raise ValueError("Expected a nonzero combined RL budget")
        initial = {name: _number(lr, "initial LR") for name, lr in doc["initial_lrs"].items()}
        if not initial or not any(initial.values()):
            raise ValueError("Expected effective initial optimizer group rates")
    per_position = (_number(doc["policy_flops_per_position"], "policy FLOPs per position")
                    if "policy_flops_per_position" in doc else None)
    receipts = []
    previous = 0
    for step in steps:
        index, domain, groups = (step[key] for key in ("step", "domain", "groups"))
        if (domain not in _DOMAINS or type(index) is not int or index <= previous or not groups
                or len(groups) > rl.PROBLEMS_PER_STEP):
            raise ValueError("Invalid step order, domain or group count for RL observations")
        if exact and (index != previous + 1 or domain != rl.next_domain(done, budget)):
            raise ValueError("Trajectory must start at step one and follow the fixed domain schedule")
        previous = index
        rank_lengths = defaultdict(list)
        rank_targets = Counter()
        observed = []
        for group in groups:
            rank = group["rank"]
            if group["source"] not in rl.SOURCES[domain] or type(rank) is not int or not 0 <= rank < world_size:
                raise ValueError("RL source does not belong to active domain or rank is out of range")
            if not isinstance(group.get("id"), str) or not group["id"]:
                raise ValueError("Each observed problem group needs an ID")
            rows, stats = _group_stats(group, special, rl)
            rank_lengths[rank].extend(len(tokens) for tokens, _, _ in rows)
            rank_targets[rank] += stats["valid_targets"]
            observed.append(stats)
        expected_rows = rl.PROBLEMS_PER_STEP // world_size * rl.NUM_SAMPLES
        if any(len(lengths) > expected_rows for lengths in rank_lengths.values()):
            raise ValueError("Too many observed problem groups on one rank")
        if exact and (len(rank_lengths) != world_size or any(len(lengths) != expected_rows for lengths in rank_lengths.values())):
            raise ValueError("Trajectory steps require every problem group on every rank")
        layout = {rank: _rank_policy_layout(lengths, rank_targets[rank], rl.TRAIN_ROWS)
                  for rank, lengths in rank_lengths.items()}
        padded_positions = sum(positions for positions, _ in layout.values())
        debit = sum(g["debit_tokens"] for g in observed)
        lr_multiplier = None
        lrs = None
        if exact:
            done[domain] += debit
            lr_multiplier = 1 - min(1, sum(done.values()) / sum(budget.values()))
            lrs = {name: lr * lr_multiplier for name, lr in initial.items()}
        timing = {name: _number(seconds, f"{name} seconds") for name, seconds in step.get("timing_seconds", {}).items()}
        rank_columns = defaultdict(list)
        for g in observed:
            rank_columns[g["rank"]].append(g["decode_steps"])
        physical = (rl.NUM_SAMPLES * sum(max(columns) * len(columns) for columns in rank_columns.values()) if exact else None)
        logical = sum(g["logical_decode_row_columns"] for g in observed)
        generation_flops = (sum(g["generation_flops"] for g in observed)
                            if all(g["generation_flops"] is not None for g in observed) else None)
        receipts.append({
            "step": index, "domain": domain, "groups": observed, "timing_seconds": timing or None,
            "observed_group_token_debit": debit, "global_token_debit": debit if exact else None,
            "domain_cumulative_tokens": done.copy() if exact else None,
            "valid_targets": sum(g["valid_targets"] for g in observed),
            "nonzero_credit_targets": sum(g["nonzero_credit_targets"] for g in observed),
            "rank_loss_denominators": {rank: n for rank, (_, n) in layout.items()} if exact else None,
            "sampled_layout_loss_denominators": {rank: n for rank, (_, n) in layout.items()} if not exact else None,
            "padded_policy_input_positions": padded_positions if exact else None,
            "sampled_layout_policy_input_positions": padded_positions if not exact else None,
            "policy_gradient_flops": (per_position * padded_positions if exact and per_position is not None else None),
            "generation_flops": generation_flops,
            "logical_decode_row_columns": logical, "physical_decode_row_columns": physical,
            "unmetered_idle_prompt_row_columns": physical - logical if exact else None,
            "lr_multiplier": lr_multiplier, "effective_lrs": lrs,
            "positive_lr": any(lr > 0 for lr in lrs.values()) if exact else None,
        })
    return mode, receipts


def _read_rl_log(path):
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            match = _RL_LOG.match(line.decode(errors="replace"))
            if match:
                index, domain, reward, math_done, math_req, code_done, code_req, elapsed = match.groups()
                index = int(index)
                if index < 1 or (rows and index <= rows[-1]["step"]):
                    raise ValueError("RL stdout contains repeated or unordered updates")
                rows.append({"step": index, "domain": domain, "mean_reward_rounded": float(reward),
                             "domain_cumulative_tokens_rounded": {"math": float(math_done), "code": float(code_done)},
                             "domain_budget_rounded": {"math": float(math_req), "code": float(code_req)},
                             "elapsed_seconds_rounded": int(elapsed)})
    return rows, {"path": str(path), "sha256": digest.hexdigest()}


def _check_rl_sources(steps, native, ledger, budget):
    issues = []
    rounded_budget = {domain: float(f"{budget[domain]:.3g}") for domain in _DOMAINS}
    if any(row["domain_budget_rounded"] != rounded_budget for row in native):
        issues.append("Trajectory budgets do not reconcile with the rounded native log")
    indexed = {s["step"]: s for s in native}
    for step in steps:
        logged = indexed.get(step["step"])
        if logged:
            totals = step["domain_cumulative_tokens"]
            rounded = {domain: float(f"{n:.3g}") for domain, n in totals.items()}
            mean = sum(g["reward_count"] for g in step["groups"]) / sum(g["samples"] for g in step["groups"])
            if (logged["domain"] != step["domain"] or rounded != logged["domain_cumulative_tokens_rounded"]
                    or float(f"{mean:.3f}") != logged["mean_reward_rounded"]):
                issues.append(f"Step {step['step']} does not reconcile with the rounded native log")
    if ledger is not None and 1 <= ledger["step"] <= len(steps):
        prefix = steps[:ledger["step"]]
        for domain, tokens in prefix[-1]["domain_cumulative_tokens"].items():
            if tokens != ledger[f"{domain}_tokens"]:
                issues.append(f"{domain} tokens at checkpoint do not reconcile")
        for field, expected in (("generation_flops", ledger.get("rollout_flops")),
                                ("policy_gradient_flops", ledger.get("policy_gradient_flops"))):
            values = [s[field] for s in prefix]
            if expected is not None and all(v is not None for v in values) and not math.isclose(sum(values), expected):
                issues.append(f"{field} at checkpoint does not reconcile")
    return issues


def _domain_summary(steps, native, mode):
    exact = mode == "trajectory"
    domains = {}
    for domain in _DOMAINS:
        window = [step for step in steps if step["domain"] == domain]
        groups = [g for step in window for g in step["groups"]]
        domains[domain] = {
            "updates": len(window) if exact else None,
            "native_updates_observed": sum(row["domain"] == domain for row in native) if native else None,
            "observed_groups": len(groups) if exact or window else None,
            "reward_classes": dict(Counter(g["reward_class"] for g in groups)) if exact or window else None,
            "positive_lr_updates": sum(step["positive_lr"] for step in window) if exact else None,
            "nonzero_credit_targets": sum(step["nonzero_credit_targets"] for step in window) if exact or window else None,
            "positive_lr_nonzero_credit_updates": sum(step["positive_lr"] and step["nonzero_credit_targets"] > 0
                                                     for step in window) if exact else None,
        }
    return domains


def _accounting_credit(args):
    from .rl_accounting import (
        CREDIT_FIELDS,
        CREDIT_SCOPE,
        FULL_STREAM_SCOPE,
        LEDGER_ONLY_SCOPE,
    )

    if not args.accounting or not args.accounting_sha256:
        raise ValueError("Supply both --accounting and --accounting-sha256")
    if args.observations or args.log or args.metadata:
        raise ValueError("Use --accounting separately from --observations, --log and --metadata")
    receipt, binding = _bounded_json(args.accounting, 1 << 20)
    if (binding["sha256"] != args.accounting_sha256 or receipt.get("schema_version") != 1
            or receipt.get("tool") != "rl-accounting" or receipt.get("run_id") != args.run_id):
        raise ValueError("RL accounting digest, schema or run ID mismatch")
    scope = receipt.get("scope")
    if (scope, receipt.get("status")) not in {(FULL_STREAM_SCOPE, "ok"), (LEDGER_ONLY_SCOPE, "partial")}:
        raise ValueError("Expected a verified RL accounting receipt or a partial stock checkpoint receipt")
    steps = receipt.get("steps")
    if type(steps) is not int or steps < 1 or not re.fullmatch(r"rl:[A-Za-z0-9_.-]+:" + str(steps), receipt.get("checkpoint_id", "")):
        raise ValueError("RL accounting checkpoint and selected step do not match")
    if not re.fullmatch(r"[a-f0-9]{64}", receipt.get("metadata_sha256", "")):
        raise ValueError("RL accounting omits its checkpoint metadata pin")
    ledger = receipt.get("ledger")
    if ledger is not None:
        _, tag, _ = receipt["checkpoint_id"].split(":")
        amounts = (ledger.get("flops"), ledger.get("rollout_flops"), ledger.get("math_tokens"), ledger.get("code_tokens"))
        if ((ledger.get("stage"), ledger.get("model_tag"), ledger.get("step")) != ("rl", tag, steps)
                or any(type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in amounts)
                or not 0 < amounts[1] < amounts[0] or any(int(n) != n for n in amounts[2:])
                or receipt.get("stock_stage_flops") != amounts[0]
                or receipt.get("domain_tokens") != dict(zip(_DOMAINS, amounts[2:], strict=True))):
            raise ValueError("RL accounting selected ledger does not match its totals or checkpoint")
    credit = receipt.get("trajectory_credit")
    observed = credit is not None and credit.get("scope") != "not_observed"
    if observed:
        if ledger is None:
            raise ValueError("Verified RL accounting credit requires the selected ledger row")
        if (scope != FULL_STREAM_SCOPE or credit.get("scope") != CREDIT_SCOPE
                or not re.fullmatch(r"[a-f0-9]{64}", receipt.get("manifest_sha256", ""))):
            raise ValueError("RL accounting credit is not bound to a verified rank stream")
        domains = credit["domains"]
        if set(domains) != set(_DOMAINS) or any(
            set(row) != set(CREDIT_FIELDS) or any(type(n) is not int or n < 0 for n in row.values())
            or not row["positive_lr_nonzero_credit_updates"] <= row["positive_lr_updates"] <= row["updates"]
            or not row["positive_lr_nonzero_credit_targets"] <= row["nonzero_credit_targets"] <= row["valid_targets"]
            or bool(row["positive_lr_nonzero_credit_updates"]) != bool(row["positive_lr_nonzero_credit_targets"])
            for row in domains.values()
        ) or sum(row["updates"] for row in domains.values()) != steps:
            raise ValueError("Invalid RL accounting trajectory credit counts")
    else:
        domains = {d: dict.fromkeys(CREDIT_FIELDS) for d in _DOMAINS}
    return {"schema_version": 1, "tool": "rl-probe", "run_id": args.run_id,
            "status": "ok" if observed else "partial", "scope": CREDIT_SCOPE if observed else "derived",
            "source_revision": receipt.get("source_revision"), "checkpoint_id": receipt["checkpoint_id"],
            "metadata_sha256": receipt["metadata_sha256"],
            "selected_steps": steps, "domains": domains, "steps": [], "issues": [],
            "ledger": ledger,
            "sources": {"accounting": binding}, "trajectory_credit": "observed" if observed else "not_observed",
            "notes": ["Compact accounting contains no per-step text, tokens or timing.",
                      "Valid targets and nonzero-advantage targets are not the stock budget debit.",
                      "Positive learning rate with nonzero centered credit does not prove parameter movement."]}


def _rl_command(args):
    if getattr(args, "accounting", None) or getattr(args, "accounting_sha256", None):
        return _accounting_credit(args)
    if not (args.observations or args.log or args.metadata):
        raise ValueError("Supply an RL observation file, stock log and/or checkpoint metadata")
    sources = {}
    doc, mode, steps = {}, None, []
    if args.observations:
        doc, sources["observations"] = _bounded_json(args.observations, 32 << 20)
        mode, steps = _rl_observations(doc)
    native = []
    if args.log:
        native, sources["log"] = _read_rl_log(args.log)
    ledger = None
    pins = {key: doc.get(key) for key in ("checkpoint_id", "metadata_sha256")}
    if args.metadata:
        meta, sources["metadata"] = _bounded_json(args.metadata, 4 << 20)
        entries = meta.get("compute_ledger", {}).get("stages", [])
        if not entries or entries[-1].get("stage") != "rl":
            raise ValueError("Expected fixed-RL checkpoint ledger metadata")
        entry = entries[-1]
        if all(value is None for value in pins.values()):
            pins = {"checkpoint_id": f"rl:{entry['model_tag']}:{entry['step']}",
                    "metadata_sha256": sources["metadata"]["sha256"]}
        ledger = {key: entry[key] for key in ("step", "flops", "rollout_flops", "math_tokens", "code_tokens", "model_tag", "parent")}
        ledger["policy_gradient_flops"] = ledger["flops"] - ledger["rollout_flops"]
    issues = _check_rl_sources(steps, native, ledger, doc["budget"]) if mode == "trajectory" else []
    status = ("failed" if issues else "ok" if steps and all(
        s["generation_flops"] is not None and s["policy_gradient_flops"] is not None
        and {"generation", "reward", "policy"} <= (s["timing_seconds"] or {}).keys() for s in steps
    ) else "partial" if (steps or native or ledger is not None) else "not_observed")
    return {"schema_version": 1, "tool": "rl-probe", "status": status, "run_id": args.run_id,
            "scope": "derived" if not steps else "derived_from_observed_trajectory_prefix" if mode == "trajectory" else "frozen_replay",
            "source_revision": doc.get("source_revision"), **pins,
            "steps": steps, "native_stdout": native, "ledger": ledger, "sources": sources, "issues": issues,
            "domains": _domain_summary(steps, native, mode),
            "notes": ["Replay group credit is not a training trajectory. Timing is only accepted as separately recorded observations.",
                      "A synthetic assistant_end or short completion is not proof of observed EOS. Calculator exclusions are policy masks.",
                      "Physical columns include idle rows; the logical generation meter does not charge idle prompts.",
                      "Positive LR with nonzero centered credit is not proof of parameter movement or generalization.",
                      ("Fixed RL uses sampled 16-way generation (temperature 1, top-k 50, cap 256), parsed GSM8K reward, "
                      "TinyGSM reference execution, and MBPP training-prompt tests. This tool executes none of them."),
                      _OFFICIAL_DIFFERENCE]}


@dataclass(frozen=True)
class LoopOutput:
    """Logits and optional stats from the loaded graph's diagnostic_loop_logits hook.

    `logits` is the LM output after the executed slots, including any configured
    suffix. The legacy RMS array contains shared-block visits only. `logical_visits`
    also identifies each executed slot and its matrix owner, with output and
    residual-change RMS. `second_pass_delta_rms` compares cycle entry and exit.
    """

    logits: object
    visit_activation_rms: tuple[float, ...] = ()
    second_pass_delta_rms: float | None = None
    logical_visits: tuple[dict, ...] = ()


def compare_loop(model, examples, device, *, tolerance=1e-5):
    """Compare one and two passes on the same frozen token examples without training."""
    import torch
    import torch.nn.functional as F

    hook = getattr(model, "diagnostic_loop_logits", None)
    if hook is None:
        return {"status": "not_observed", "loop_extension": False, "examples": [],
                "reason": "No explicit diagnostic_loop_logits implementation; no recurrence evidence"}
    if not callable(hook):
        raise ValueError("diagnostic_loop_logits must be callable")  # noqa: TRY004
    if examples is None:
        return {"status": "not_observed", "loop_extension": True, "examples": [],
                "reason": "Supply frozen token examples for a one-versus-two-pass comparison"}
    if not isinstance(examples, list) or not 1 <= len(examples) <= 16:
        raise ValueError("Supply 1–16 frozen token examples")
    _number(tolerance, "loop tolerance")
    try:
        metrics_kwargs = {"return_metrics": True} if "return_metrics" in inspect.signature(hook).parameters else {}
    except (TypeError, ValueError):
        metrics_kwargs = {}  # Legacy callable without an inspectable signature.
    device = torch.device(device)
    model.eval()
    rows = []
    seen = set()
    for example in examples:
        ident, ids, mask = (example[key] for key in ("id", "tokens", "mask"))
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("Frozen examples need distinct non-empty IDs")
        seen.add(ident)
        _token_ids(ids, min_length=3, max_length=min(257, model.config.sequence_len + 1))
        if len(mask) != len(ids) or any(type(x) is not int or x not in (0, 1) for x in mask) or not any(mask[1:]):
            raise ValueError("Loss mask must align with full tokens and have a valid shifted target")
        if max(ids) >= model.config.vocab_size:
            raise ValueError("Token ID outside loaded graph vocabulary")
        with torch.inference_mode():
            tokens = torch.tensor([ids[:-1]], device=device)
            valid = torch.tensor(mask[1:], device=device, dtype=torch.bool)
            targets = torch.tensor(ids[1:], device=device)[valid]
            stats, logits, elapsed, full_finite = [], [], [], []
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            for passes in (1, 2):
                start = perf_counter()
                # Clone the tokens in case an in-place hook would change the other arm's inputs.
                output = hook(tokens.clone(), passes=passes, **metrics_kwargs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed.append(perf_counter() - start)
                if isinstance(output, dict):
                    output = LoopOutput(**output)
                elif not isinstance(output, LoopOutput):
                    output = LoopOutput(output)
                if output.logits.shape != (1, tokens.shape[1], model.config.vocab_size):
                    raise ValueError("diagnostic_loop_logits must return [batch, sequence, vocab] logits")
                full = output.logits
                full_finite.append(full.isfinite().all())
                stats.append((output.visit_activation_rms, output.second_pass_delta_rms, output.logical_visits))
                logits.append(full[0, valid].float())
            stock = model(tokens)
            if stock.shape != full.shape:
                raise ValueError("Loaded graph forward and diagnostic two-pass logit shapes differ")
            stock_error = (stock.float() - full.float()).abs().max()
            a, b = logits
            n = targets.numel()
            # Adding the same value to all logits at a position leaves its probabilities unchanged.
            pa, pb = a.log_softmax(dim=-1), b.log_softmax(dim=-1)
            x, y = a.argmax(dim=-1), b.argmax(dim=-1)
            hit_a, hit_b = x == targets, y == targets
            values = torch.stack((F.nll_loss(pa, targets, reduction="sum"), F.nll_loss(pb, targets, reduction="sum"),
                                  hit_a.sum(), hit_b.sum(), (x != y).sum(),
                                  (~hit_a & hit_b).sum(), (hit_a & ~hit_b).sum(),
                                  (pa - pb).abs().max(), stock_error, *full_finite)).tolist()
        if not all(map(math.isfinite, values[:9])) or not all(values[9:]):
            return {"status": "failed", "loop_extension": True, "examples": rows,
                    "reason": f"Non-finite logits or diagnostic metrics in example {ident}"}
        try:
            activation = [[_number(v, "activation RMS") for v in visit] or None for visit, _, _ in stats]
            cycle_delta = None if stats[1][1] is None else _number(stats[1][1], "second-pass delta RMS")
            logical_visits = []
            for _, _, visits in stats:
                for visit in visits:
                    _number(visit["output_rms"], "visit output RMS")
                    _number(visit["residual_change_rms"], "visit residual-change RMS")
                logical_visits.append(list(visits) or None)
        except ValueError as exc:
            return {"status": "failed", "loop_extension": True, "examples": rows,
                    "reason": f"Invalid diagnostic metrics in example {ident}: {exc}"}
        loss1, loss2, hit1, hit2, flips, gains, losses, delta, stock_error = values[:9]
        rows.append({"id": ident, "valid_targets": n, "one_pass_nll_sum": loss1, "two_pass_nll_sum": loss2,
                     "token_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                     "target_mask_sha256": hashlib.sha256(bytes(mask[1:])).hexdigest(),
                     "wrong_to_correct_targets": int(gains), "correct_to_wrong_targets": int(losses),
                     "delta_nll_per_target": (loss2 - loss1) / n, "one_pass_top1_correct": int(hit1),
                     "two_pass_top1_correct": int(hit2), "argmax_flips": int(flips),
                     "max_abs_log_probability_change": delta, "two_pass_vs_stock_max_abs_logit_error": stock_error,
                     "one_pass_seconds": elapsed[0], "two_pass_seconds": elapsed[1],
                     "visit_activation_rms": activation, "second_pass_delta_rms": cycle_delta,
                     "logical_visits": logical_visits})
    n = sum(row["valid_targets"] for row in rows)
    delta_nll = sum(row["two_pass_nll_sum"] - row["one_pass_nll_sum"] for row in rows) / n
    movement = max(row["max_abs_log_probability_change"] for row in rows)
    parity = all(row["two_pass_vs_stock_max_abs_logit_error"] <= tolerance for row in rows)
    impact = ("stock_parity_failed" if not parity else "no_distribution_change_within_tolerance" if movement <= tolerance
              else "improved_frozen_target_nll" if delta_nll < -tolerance
              else "worsened_frozen_target_nll" if delta_nll > tolerance else "changed_distribution_without_material_nll_change")
    return {"status": "ok" if parity else "failed", "loop_extension": True, "examples": rows,
            "valid_targets": n, "delta_nll_per_target": delta_nll, "second_pass_effect": impact,
            "wrong_to_correct_targets": sum(row["wrong_to_correct_targets"] for row in rows),
            "correct_to_wrong_targets": sum(row["correct_to_wrong_targets"] for row in rows),
            "diagnostic_forward_seconds_sum": {
                "one_pass": math.fsum(row["one_pass_seconds"] for row in rows),
                "two_pass": math.fsum(row["two_pass_seconds"] for row in rows),
            },
            "timing_scope": "diagnostic wall through CUDA completion" if device.type == "cuda" else "diagnostic host wall",
            "two_pass_stock_parity": parity, "absolute_tolerance": tolerance}


def _loop_command(args):
    import torch

    from nanochat import flash_attention
    from nanochat.checkpoint_manager import build_model, checkpoint_dir_of
    from nanochat.common import get_base_dir
    from nanochat.gpt import GPT

    from .runtime import _input_identities, sha256_file, source_revision

    parts = args.model.split(":")
    if (len(parts) != 3 or parts[0] not in {"base", "sft", "rl"} or parts[1] in {"", ".", ".."}
            or "/" in parts[1] or not parts[2].isascii() or not parts[2].isdigit()):
        raise ValueError("Pin a model as STAGE:TAG:STEP (base, sft or rl)")
    examples, source = (None, None) if args.examples is None else _bounded_json(args.examples, 64 << 10)
    device = torch.device(args.device)
    stage, tag, raw_step = parts
    step = int(raw_step)
    root = Path(checkpoint_dir_of(stage, tag)).resolve(strict=True)
    inputs = {"meta_sha256": root / f"meta_{step:06d}.json",
              "tokenizer_sha256": Path(get_base_dir()) / "tokenizer" / "tokenizer.pkl"}
    paths = inputs | {"weights": root / f"model_{step:06d}.pt"}
    identities = _input_identities(paths)
    digests = {name: sha256_file(path) for name, path in inputs.items()}
    model, _, metadata = build_model(root, step, device, phase="eval")
    if _input_identities(paths) != identities:
        raise ValueError("Checkpoint or tokenizer files changed while sealing the loaded graph")
    recorded_step = metadata.get("step")
    if stage == "rl" and recorded_step is None:
        entries = metadata.get("compute_ledger", {}).get("stages", [])
        if entries and entries[-1].get("stage") == "rl":
            recorded_step = entries[-1].get("step")
    if type(recorded_step) is not int or recorded_step != step:
        raise ValueError("Loaded checkpoint metadata step does not match the pinned checkpoint boundary")
    backend = patch.object(flash_attention, "USE_FA3", False) if device.type == "cpu" else nullcontext()
    with backend:
        comparison = compare_loop(model, examples, device, tolerance=args.tolerance)
    if type(model) is GPT and not comparison["loop_extension"]:
        comparison["reason"] = "The loaded stock GPT runs each transformer block once; C0 is non-recurrent."
        comparison["graph_classification"] = "non_recurrent"
    return {"schema_version": 1, "tool": "loop-probe", "run_id": args.run_id,
            "scope": "measured_diagnostic_teacher_forcing" if comparison["status"] != "not_observed" else "not_observed",
            "source_revision": os.getenv("DIAGNOSTICS_SOURCE_REVISION") or source_revision(),
            "checkpoint": {"stage": stage, "tag": tag, "step": step, **digests},
            "device": str(device), "example_source": source, **comparison,
            "notes": ["Finiteness covers both passes, parity covers the full two-pass prefix, and only target metrics use the shifted mask.",
                      "Logical visit RMS identifies each slot and its matrix owner; residual-change RMS includes the slot's residual scaling and input blend.",
                      "Second-pass delta RMS compares the residual entering the first repeated slot to the residual leaving the last repeated slot; it does not measure quality.",
                      "When the one-pass arm bypasses the backout slot, its backout source is the residual entering that slot, not its output. The ablation therefore changes both depth and the residual used for backout.",
                      "Single-example timing includes diagnostic observation and cold-start effects; it is not a throughput benchmark.",
                      "The ablation uses token teacher forcing, not generation, answer extraction or program execution.",
                      _OFFICIAL_DIFFERENCE]}


def register(subparsers):
    from . import rl_pool

    rl_pool.register(subparsers)
    rl = subparsers.add_parser("rl-probe", help="Analyze bounded fixed-RL observations and/or stock outputs")
    rl.add_argument("--observations", type=Path)
    rl.add_argument("--log", type=Path)
    rl.add_argument("--metadata", type=Path)
    rl.add_argument("--accounting", type=Path, help="verified rl-accounting receipt for compact actual credit")
    rl.add_argument("--accounting-sha256", help="independent SHA-256 pin of the selected accounting receipt")
    rl.set_defaults(handler=_rl_command)
    loop = subparsers.add_parser("loop-probe", help="Compare one and two passes of a loaded graph's diagnostic extension")
    loop.add_argument("--model", required=True, help="Explicit model STAGE:TAG:STEP")
    loop.add_argument("--examples", type=Path, help="Frozen JSON examples with id, tokens, and aligned 0/1 loss mask")
    loop.add_argument("--device", default="cpu")
    loop.add_argument("--tolerance", type=float, default=1e-5)
    loop.set_defaults(handler=_loop_command)
