"""Read-only probes for RL trajectory credit and recurrent/looped graph ablations."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from ._common import (
    is_sha256,
    make_receipt,
    parse_checkpoint_id,
    require,
    source_revision,
)
from .rl_accounting import (
    CREDIT_FIELDS,
    CREDIT_SCOPE,
    DOMAINS,
    FULL_STREAM_SCOPE,
    LEDGER_ONLY_SCOPE,
)

_RL_LOG_RE = re.compile(
    r"^Step (\d+) \| (math|code) \| mean reward (\S+) \| math (\S+)/(\S+) "
    r"code (\S+)/(\S+) tokens \| (\d+)s\s*$"
)


def _bounded_json(path: Path, limit: int) -> tuple[dict[str, Any], dict[str, str]]:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, f"diagnostic input exceeds {limit} bytes: {path}")
    return json.loads(data), {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def _nonneg(value: Any, name: str) -> float | int:
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, f"{name} must be finite nonnegative")
    return value


def _token_ids(tokens: Any, *, min_length: int, max_length: int) -> None:
    require(
        isinstance(tokens, list)
        and min_length <= len(tokens) <= max_length
        and all(type(tok) is int and tok >= 0 for tok in tokens),
        "invalid or over-limit token ID sequence",
    )


def _group_stats(group: dict[str, Any], special: dict[str, int], rl: Any) -> tuple[list[Any], dict[str, Any]]:
    prompt = group["prompt"]
    completions = group["completions"]
    rewards = group["rewards"]
    columns = group["decode_steps"]
    _token_ids(prompt, min_length=1, max_length=8192)
    prompt_len = len(prompt)
    require(
        len(completions) == rl.NUM_SAMPLES
        and len(rewards) == rl.NUM_SAMPLES
        and all(type(r) in (int, float) and r in (0, 1) for r in rewards),
        "expected fixed number of samples and binary rewards per problem",
    )
    require(type(columns) is int and 1 <= columns <= rl.MAX_NEW_TOKENS, "invalid generate_multi decode_steps")
    lengths = []
    for completion in completions:
        _token_ids(completion, min_length=0, max_length=columns)
        lengths.append(len(completion))
        require(special["assistant_end"] not in completion and prompt[0] not in completion, "terminal token in completion")
    require(columns == min(rl.MAX_NEW_TOKENS, max(lengths) + 1), "decode_steps inconsistent with completions")

    rows = rl.training_rows(prompt, completions, rewards, special)
    advantages = [adv for _, _, adv in rows]
    reward_count = sum(rewards)
    valid = [sum(mask[prompt_len:]) for _, mask, _ in rows]
    valid_total = sum(valid)
    stats = {
        "id": group["id"],
        "source": group["source"],
        "rank": group["rank"],
        "reward_count": reward_count,
        "samples": len(rewards),
        "reward_class": "all_wrong" if reward_count == 0 else "all_correct" if reward_count == len(rewards) else "mixed",
        "mean_abs_advantage": sum(map(abs, advantages)) / len(advantages),
        "prompt_tokens": prompt_len,
        "returned_completion_tokens": sum(lengths),
        "decode_steps": columns,
        "valid_targets": valid_total,
        "nonzero_credit_targets": sum(cnt for cnt, adv in zip(valid, advantages) if adv != 0),
        "debit_tokens": sum(len(tokens) for tokens, _, _ in rows),
        "generation_flops": _nonneg(group["generation_flops"], "generation_flops") if "generation_flops" in group else None,
    }
    return rows, stats


def _rl_observations(doc: dict[str, Any], *, rl: Any = None) -> tuple[str, list[dict[str, Any]]]:
    """Validate and summarize observed RL trajectory or replay step groups."""
    if rl is None:
        from nanochat import rl

    mode = doc.get("mode")
    require(doc.get("schema_version") == 1 and mode in ("trajectory", "frozen_replay"), "invalid RL observations schema")
    world_size = doc["world_size"]
    require(type(world_size) is int and world_size >= 1 and rl.PROBLEMS_PER_STEP % world_size == 0, "invalid world_size")
    special = doc["special"]
    expected_keys = {"assistant_end", "python_end", "output_start", "output_end"}
    require(expected_keys <= special.keys() and len({special[k] for k in expected_keys}) == 4, "invalid special tokens")
    steps = doc["steps"]
    require(1 <= len(steps) <= 32, "expected 1-32 sampled RL steps")

    exact = mode == "trajectory"
    done = dict.fromkeys(DOMAINS, 0)
    budget = {d: _nonneg(doc["budget"][d], f"{d} budget") for d in DOMAINS} if exact else None
    receipts: list[dict[str, Any]] = []
    previous = 0

    for step in steps:
        index, domain, groups = step["step"], step["domain"], step["groups"]
        require(domain in DOMAINS and type(index) is int and index > previous and groups, "invalid RL step record")
        if exact:
            assert budget is not None
            require(index == previous + 1 and domain == rl.next_domain(done, budget), "RL step breaks domain schedule")
        previous = index
        observed = []
        for group in groups:
            require(group["source"] in rl.SOURCES[domain], "RL source does not match domain")
            _, stats = _group_stats(group, special, rl)
            observed.append(stats)
        debit = sum(g["debit_tokens"] for g in observed)
        lr_mult = None
        if exact:
            assert budget is not None
            done[domain] += debit
            lr_mult = 1 - min(1, sum(done.values()) / sum(budget.values()))
        receipts.append({
            "step": index,
            "domain": domain,
            "groups": observed,
            "observed_group_token_debit": debit,
            "valid_targets": sum(g["valid_targets"] for g in observed),
            "nonzero_credit_targets": sum(g["nonzero_credit_targets"] for g in observed),
            "lr_multiplier": lr_mult,
        })
    return mode, receipts


def _read_rl_log(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    raw = path.read_bytes()
    rows = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        match = _RL_LOG_RE.match(line)
        if match:
            rows.append({
                "step": int(match.group(1)),
                "domain": match.group(2),
                "mean_reward": float(match.group(3)),
                "elapsed_seconds": int(match.group(8)),
            })
    return rows, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def _domain_summary(steps: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    summary = {domain: {"steps": 0, "valid_targets": 0, "nonzero_credit_targets": 0} for domain in DOMAINS}
    for step in steps:
        row = summary[step["domain"]]
        row["steps"] += 1
        row["valid_targets"] += step["valid_targets"]
        row["nonzero_credit_targets"] += step["nonzero_credit_targets"]
    return summary


def _accounting_credit(args: Any) -> dict[str, Any]:
    """Summarize trajectory credit from a verified `rl-accounting` receipt."""
    require(bool(args.accounting), "supply --accounting path")
    require(not (args.observations or args.log or args.metadata), "use --accounting separately from raw logs/observations")
    receipt, binding = _bounded_json(args.accounting, 1 << 20)
    if args.accounting_sha256:
        require(binding["sha256"] == args.accounting_sha256, "RL accounting digest mismatch")
    require(
        receipt.get("schema_version") == 1
        and receipt.get("tool") == "rl-accounting"
        and receipt.get("run_id") == args.run_id,
        "RL accounting schema, tool, or run_id mismatch",
    )
    scope = receipt.get("scope")
    require(
        (scope, receipt.get("status")) in {(FULL_STREAM_SCOPE, "ok"), (LEDGER_ONLY_SCOPE, "partial")},
        "expected verified full-stream or partial stock RL accounting receipt",
    )
    steps = receipt.get("steps")
    require(type(steps) is int and steps >= 1, "RL accounting steps must be a positive integer")
    ckpt_stage, _ckpt_tag, ckpt_step = parse_checkpoint_id(receipt.get("checkpoint_id", ""))
    require(ckpt_stage == "rl" and ckpt_step == steps, "RL accounting checkpoint and step mismatch")
    require(is_sha256(receipt.get("metadata_sha256")), "RL accounting omits metadata_sha256")
    credit = receipt.get("trajectory_credit")
    observed = isinstance(credit, dict) and credit.get("scope") == CREDIT_SCOPE
    if observed:
        domains = credit["domains"]
        require(set(domains) == set(DOMAINS), "missing domains in RL trajectory credit")
        for row in domains.values():
            require(
                set(row) == set(CREDIT_FIELDS)
                and all(type(val) is int and val >= 0 for val in row.values())
                and row["positive_lr_nonzero_credit_updates"] <= row["positive_lr_updates"] <= row["updates"]
                and row["positive_lr_nonzero_credit_targets"] <= row["nonzero_credit_targets"] <= row["valid_targets"],
                "invalid RL trajectory credit counts",
            )
        require(sum(row["updates"] for row in domains.values()) == steps, "credit updates sum != checkpoint steps")
    else:
        domains = {domain: dict.fromkeys(CREDIT_FIELDS) for domain in DOMAINS}
    return make_receipt(
        "rl-probe",
        args.run_id,
        status="ok" if observed else "partial",
        scope=CREDIT_SCOPE if observed else "derived",
        source_revision=receipt.get("source_revision"),
        checkpoint_id=receipt["checkpoint_id"],
        metadata_sha256=receipt["metadata_sha256"],
        selected_steps=steps,
        domains=domains,
        ledger=receipt.get("ledger"),
        sources={"accounting": binding},
        trajectory_credit="observed" if observed else "not_observed",
    )


def _rl_command(args: Any) -> dict[str, Any]:
    """Run the `rl-probe` subcommand."""
    if getattr(args, "accounting", None):
        return _accounting_credit(args)
    require(bool(args.observations or args.log or args.metadata), "supply --observations, --log, or --metadata")
    sources: dict[str, Any] = {}
    doc: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    mode = None
    if args.observations:
        doc, sources["observations"] = _bounded_json(args.observations, 32 << 20)
        mode, steps = _rl_observations(doc)
    native: list[dict[str, Any]] = []
    if args.log:
        native, sources["log"] = _read_rl_log(args.log)
    ledger = None
    if args.metadata:
        meta, sources["metadata"] = _bounded_json(args.metadata, 4 << 20)
        entries = meta.get("compute_ledger", {}).get("stages", [])
        require(bool(entries) and entries[-1].get("stage") == "rl", "expected RL checkpoint ledger metadata")
        entry = entries[-1]
        ledger = {k: entry[k] for k in ("step", "flops", "rollout_flops", "math_tokens", "code_tokens", "model_tag", "parent")}
        ledger["policy_gradient_flops"] = ledger["flops"] - ledger["rollout_flops"]
    return make_receipt(
        "rl-probe",
        args.run_id,
        status="ok" if steps else "partial",
        scope="derived_from_observed_trajectory_prefix" if mode == "trajectory" else "derived",
        source_revision=doc.get("source_revision") or source_revision(),
        steps=steps,
        native_stdout=native,
        ledger=ledger,
        sources=sources,
        domains=_domain_summary(steps),
    )


def compare_loop(model: Any, examples: list[list[int]], device: Any, *, tolerance: float = 1e-5) -> dict[str, Any]:
    """Measure output stability on fixed token sequences across repeated forward passes."""
    import torch
    import torch.nn.functional as F

    require(bool(examples), "supply at least one token sequence for loop-probe")
    model.eval()
    max_diff = 0.0
    kl_values: list[float] = []
    agree = total = 0
    with torch.inference_mode():
        for raw_seq in examples:
            seq = raw_seq["tokens"] if isinstance(raw_seq, dict) else raw_seq
            require(isinstance(seq, list) and len(seq) >= 2, "each example needs >= 2 tokens")
            tokens = torch.tensor([seq], dtype=torch.long, device=device)
            first = model(tokens).float()
            second = model(tokens).float()
            diff = float((first - second).abs().max().item())
            max_diff = max(max_diff, diff)
            p = F.log_softmax(first, dim=-1)
            q = F.log_softmax(second, dim=-1)
            kl_values.append(float(F.kl_div(q, p.exp(), reduction="batchmean").item()))
            agree += int((first.argmax(dim=-1) == second.argmax(dim=-1)).sum().item())
            total += tokens.numel()
    passed = math.isfinite(max_diff) and max_diff <= tolerance
    return {
        "passed": passed,
        "max_abs_diff": max_diff,
        "mean_kl": sum(kl_values) / max(1, len(kl_values)),
        "top1_agreement": agree / max(1, total),
        "sequence_count": len(examples),
    }


def _loop_command(args: Any) -> dict[str, Any]:
    """Run the `loop-probe` subcommand on a checkpoint and JSON token sequences."""
    import torch

    from ._common import load_checkpoint_model

    device = torch.device(args.device)
    model, meta = load_checkpoint_model(args.checkpoint, args.metadata, device)
    examples = json.loads(args.examples.read_text(encoding="utf-8"))
    report = compare_loop(model, examples, device, tolerance=args.tolerance)
    return make_receipt(
        "loop-probe",
        args.run_id,
        status="ok" if report["passed"] else "failed",
        scope="measured_loop_stability",
        source_revision=source_revision(),
        model_step=meta.get("step"),
        **report,
    )


def register(subparsers: Any) -> None:
    """Register `rl-probe` and `loop-probe` subcommands."""
    rl_p = subparsers.add_parser("rl-probe", help="analyze RL trajectory credit, logs, or rl-accounting receipts")
    rl_p.add_argument("--accounting", type=Path)
    rl_p.add_argument("--accounting-sha256")
    rl_p.add_argument("--observations", type=Path)
    rl_p.add_argument("--log", type=Path)
    rl_p.add_argument("--metadata", type=Path)
    rl_p.set_defaults(handler=_rl_command)

    loop_p = subparsers.add_parser("loop-probe", help="check forward-pass stability across repeated invocations")
    loop_p.add_argument("--checkpoint", type=Path, required=True)
    loop_p.add_argument("--metadata", type=Path, required=True)
    loop_p.add_argument("--examples", type=Path, required=True)
    loop_p.add_argument("--device", default="cpu")
    loop_p.add_argument("--tolerance", type=float, default=1e-5)
    loop_p.set_defaults(handler=_loop_command)
