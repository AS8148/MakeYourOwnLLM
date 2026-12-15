"""RL checkpoint ledger accounting and deterministic RL evaluation pool freezing."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from ._common import (
    BUDGET_FLOPS,
    is_nonneg_int,
    is_nonneg_number,
    make_receipt,
    parse_checkpoint_id,
    read_json,
    require,
    sha256_file,
    sha256_json,
    source_revision,
)

DOMAINS = ("math", "code")
SOURCES = {"math": ("gsm8k",), "code": ("tinygsm", "mbpp")}
CREDIT_FIELDS = (
    "updates",
    "positive_lr_updates",
    "valid_targets",
    "nonzero_credit_targets",
    "positive_lr_nonzero_credit_updates",
    "positive_lr_nonzero_credit_targets",
)
FULL_STREAM_SCOPE = "observed_fixed_rl_full_stream"
LEDGER_ONLY_SCOPE = "stock_checkpoint_ledger_only"
CREDIT_SCOPE = "observed_fixed_rl_selected_prefix"
_MAX_POOL_ITERATIONS = 50_000


def _validate_rl_ledger(meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    ledger = meta.get("compute_ledger")
    require(isinstance(ledger, dict) and isinstance(ledger.get("stages"), list) and ledger["stages"], "missing compute_ledger")
    final = ledger["stages"][-1]
    require(final.get("stage") == "rl", "terminal compute_ledger stage is not rl")
    identity = f"rl:{final['model_tag']}:{final['step']}"
    parse_checkpoint_id(identity)
    for field in ("flops", "rollout_flops", "math_tokens", "code_tokens"):
        require(is_nonneg_number(final.get(field)), f"invalid RL ledger field: {field}")
    require(0 < final["rollout_flops"] < final["flops"], "invalid RL rollout_flops vs stage flops")
    return ledger, final, identity


def _summarize_credit_records(records: list[dict[str, Any]], expected_steps: int) -> dict[str, dict[str, int]]:
    """Aggregate per-domain RL credit counts from compact step observation records."""
    domains = {domain: dict.fromkeys(CREDIT_FIELDS, 0) for domain in DOMAINS}
    for row in records:
        domain = row.get("domain")
        require(domain in DOMAINS, f"invalid RL credit record domain: {domain!r}")
        valid_targets = int(row.get("valid_targets", 0))
        nonzero_targets = int(row.get("nonzero_credit_targets", 0))
        lr_mult = float(row.get("lr_multiplier", 0.0))
        require(0 <= nonzero_targets <= valid_targets, "nonzero_credit_targets exceeds valid_targets")
        stats = domains[domain]
        stats["updates"] += 1
        stats["valid_targets"] += valid_targets
        stats["nonzero_credit_targets"] += nonzero_targets
        if lr_mult > 0.0:
            stats["positive_lr_updates"] += 1
            if nonzero_targets > 0:
                stats["positive_lr_nonzero_credit_updates"] += 1
                stats["positive_lr_nonzero_credit_targets"] += nonzero_targets
    require(sum(row["updates"] for row in domains.values()) == expected_steps, "RL step record count != checkpoint step")
    return domains


def audit_rl_checkpoint(
    checkpoint: Path,
    metadata: Path,
    *,
    run_id: str,
    step_records_path: Path | None = None,
) -> dict[str, Any]:
    """Audit an RL checkpoint ledger and optional step credit JSONL stream."""
    require(checkpoint.is_file() and checkpoint.stat().st_size > 0, f"missing RL checkpoint: {checkpoint}")
    meta = read_json(metadata)
    meta_sha = sha256_file(metadata)
    ledger, final, identity = _validate_rl_ledger(meta)
    steps = int(final["step"])
    domain_tokens = {domain: int(final[f"{domain}_tokens"]) for domain in DOMAINS}

    if step_records_path is None:
        return make_receipt(
            "rl-accounting",
            run_id,
            status="partial",
            scope=LEDGER_ONLY_SCOPE,
            source_revision=source_revision(),
            checkpoint_id=identity,
            metadata_sha256=meta_sha,
            steps=steps,
            domain_tokens=domain_tokens,
            stock_rollout_flops=final["rollout_flops"],
            stock_stage_flops=final["flops"],
            stock_lineage_flops=ledger["train_flops"],
            stock_lineage_within_cap=ledger["train_flops"] <= BUDGET_FLOPS,
            ledger=final,
            trajectory_credit={"scope": "not_observed", "domains": None},
        )

    records = [json.loads(line) for line in step_records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    credit_domains = _summarize_credit_records(records, steps)
    return make_receipt(
        "rl-accounting",
        run_id,
        status="ok",
        scope=FULL_STREAM_SCOPE,
        source_revision=source_revision(),
        checkpoint_id=identity,
        metadata_sha256=meta_sha,
        manifest_sha256=sha256_file(step_records_path),
        steps=steps,
        domain_tokens=domain_tokens,
        stock_rollout_flops=final["rollout_flops"],
        stock_stage_flops=final["flops"],
        stock_lineage_flops=ledger["train_flops"],
        stock_lineage_within_cap=ledger["train_flops"] <= BUDGET_FLOPS,
        ledger=final,
        trajectory_credit={"scope": CREDIT_SCOPE, "domains": credit_domains},
    )


def freeze_rl_pool(
    base_dir: Path,
    *,
    per_source: int = 32,
    seed: int = 42,
    sources: tuple[str, ...] = ("gsm8k", "tinygsm", "mbpp"),
) -> dict[str, Any]:
    """Deterministically sample a bounded frozen prompt pool from prepared RL train shards."""
    require(is_nonneg_int(per_source) and 1 <= per_source <= 1024, "per_source must be in [1, 1024]")
    rng = random.Random(seed)
    pool: dict[str, list[dict[str, Any]]] = {}
    fingerprints: dict[str, str] = {}

    for source in sources:
        src_dir = base_dir / "data" / "rl" / source
        train_path = src_dir / "train.jsonl"
        manifest_path = src_dir / "manifest.json"
        require(train_path.is_file(), f"missing RL train shard: {train_path}")
        if manifest_path.is_file():
            fingerprints[source] = read_json(manifest_path).get("fingerprint", sha256_file(train_path))
        else:
            fingerprints[source] = sha256_file(train_path)
        reservoir: list[dict[str, Any]] = []
        seen = 0
        with train_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if seen >= _MAX_POOL_ITERATIONS:
                    break
                row = json.loads(line)
                seen += 1
                if len(reservoir) < per_source:
                    reservoir.append(row)
                else:
                    slot = rng.randrange(seen)
                    if slot < per_source:
                        reservoir[slot] = row
        require(bool(reservoir), f"RL source {source!r} yielded zero rows")
        pool[source] = reservoir

    return {
        "seed": seed,
        "per_source": per_source,
        "fingerprints": fingerprints,
        "counts": {src: len(rows) for src, rows in pool.items()},
        "pool_sha256": sha256_json(pool),
        "pool": pool,
    }


def _audit_command(args: Any) -> dict[str, Any]:
    return audit_rl_checkpoint(args.checkpoint, args.metadata, run_id=args.run_id, step_records_path=args.step_records)


def _freeze_pool_command(args: Any) -> dict[str, Any]:
    base = args.base_dir or Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache/nanochat")
    frozen = freeze_rl_pool(base, per_source=args.per_source, seed=args.seed, sources=tuple(args.sources))
    return make_receipt(
        "rl-freeze-pool",
        args.run_id,
        status="ok",
        scope="frozen_rl_prompt_pool",
        source_revision=source_revision(),
        **frozen,
    )


def register(subparsers: Any) -> None:
    """Register `rl-accounting` and `rl-freeze-pool` subcommands."""
    audit = subparsers.add_parser("rl-accounting", help="audit RL checkpoint ledger and optional step credit stream")
    audit.add_argument("--checkpoint", type=Path, required=True)
    audit.add_argument("--metadata", type=Path, required=True)
    audit.add_argument("--step-records", type=Path, help="optional per-step RL credit JSONL stream")
    audit.set_defaults(handler=_audit_command)

    freeze = subparsers.add_parser("rl-freeze-pool", help="freeze a deterministic bounded RL prompt pool")
    freeze.add_argument("--base-dir", type=Path)
    freeze.add_argument("--per-source", type=int, default=32)
    freeze.add_argument("--seed", type=int, default=42)
    freeze.add_argument("--sources", nargs="+", default=["gsm8k", "tinygsm", "mbpp"])
    freeze.set_defaults(handler=_freeze_pool_command)
