"""Frozen validation suite partitions, official evaluation verification, and paired bootstrap."""

from __future__ import annotations

import hashlib
import random
import subprocess
import sys
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

from ._common import (
    COURSE_REVISION,
    EVALUATOR_COURSE_PATHS,
    _equal_number,
    check_course_files,
    course_file_sha256,
    decode_json,
    is_nonblank_text,
    make_receipt,
    read_json,
    require,
    sha256_bytes,
    sha256_file,
    sha256_json,
    source_revision,
)

_RELEASED_VAL_FILES = ("math_val.jsonl", "code_val.jsonl")


class _LazyReleasedSha256(Mapping):
    """Lazily resolve released validation suite SHA-256 digests from COURSE_REVISION."""

    def __getitem__(self, key: str) -> str:
        if key not in _RELEASED_VAL_FILES:
            raise KeyError(key)
        return course_file_sha256(f"data/val/{key}")

    def __iter__(self):
        return iter(_RELEASED_VAL_FILES)

    def __len__(self) -> int:
        return len(_RELEASED_VAL_FILES)


RELEASED_SHA256 = _LazyReleasedSha256()
SUBSETS = {
    "math/arithmetic": 200,
    "math/gsm8k_easy": 147,
    "code/python_math": 200,
    "code/mbpp_easy": 91,
}
PANELS = ("development", "audit", "full")
PARTITION_RULE = "cs433-exp-v1-audit"
OFFICIAL_CONFIG = {
    "num_samples": 1,
    "temperature": 0.0,
    "top_k": 50,
    "max_new_tokens": 512,
    "math_aggregation": "first",
    "code_selection": "first",
}
ALLOWANCE = 16384
DRAW_COUNT = 10_000
BOOTSTRAP_SEED = 8128

_RECORDER_FLAGS = {
    "telemetry",
    "telemetry_start",
    "telemetry_steps",
    "telemetry_update_elements",
    "telemetry_gradient_names",
    "save_every",
}


def item_key(row: dict[str, Any]) -> tuple[str, str]:
    """Return canonical `(family/subset, id)` key for a validation item or eval output row."""
    require(isinstance(row, dict), "expected an item object")
    family, subset, item_id = row.get("family"), row.get("subset"), row.get("id")
    full_subset = f"{family}/{subset}"
    require(full_subset in SUBSETS and is_nonblank_text(item_id), f"invalid item key: {(family, subset, item_id)!r}")
    return full_subset, str(item_id)


def _iter_jsonl_lines(data: bytes) -> Any:
    for line in data.splitlines(keepends=True):
        if line.strip():
            yield decode_json(line), line


def build_partitions(released: Path) -> tuple[dict[str, Any], dict[str, dict[str, bytes]]]:
    """Deterministically partition `data/val` into development (480), audit (158), and full (638)."""
    official_files = {p.name for p in released.iterdir() if p.match("math_*.jsonl") or p.match("code_*.jsonl")}
    require(official_files == set(RELEASED_SHA256), "released suite filenames do not match data/val")
    ordered: dict[str, list[tuple[tuple[str, str], bytes]]] = {}
    grouped: dict[str, set[str]] = {subset: set() for subset in SUBSETS}

    for name, expected_sha in RELEASED_SHA256.items():
        payload = (released / name).read_bytes()
        require(sha256_bytes(payload) == expected_sha, f"released digest mismatch: {name}")
        ordered[name] = []
        for row, line in _iter_jsonl_lines(payload):
            subset, item_id = item_key(row)
            require(row["family"] == name.split("_", 1)[0], f"wrong family in {name}")
            require(item_id not in grouped[subset], f"duplicate release item: {subset}/{item_id}")
            grouped[subset].add(item_id)
            ordered[name].append(((subset, item_id), line))

    require({subset: len(ids) for subset, ids in grouped.items()} == SUBSETS, "released subset counts mismatch")
    audit: set[tuple[str, str]] = set()
    for subset, ids in grouped.items():
        prefix = f"{PARTITION_RULE}|{subset.replace('/', '|')}|"
        ranked = sorted(ids, key=lambda ident: (hashlib.sha256((prefix + ident).encode()).digest(), ident))
        audit.update((subset, ident) for ident in ranked[: len(ids) // 4])

    bodies: dict[str, dict[str, bytes]] = {}
    manifest: dict[str, Any] = {"schema_version": 1, "partition_rule": PARTITION_RULE, "panels": {}}
    for panel in PANELS:
        files: dict[str, bytes] = {}
        membership: dict[str, list[str]] = {subset: [] for subset in SUBSETS}
        for name, rows in ordered.items():
            kept = [
                (key, raw_line)
                for key, raw_line in rows
                if panel == "full" or ((key in audit) == (panel == "audit"))
            ]
            for (subset, item_id), _ in kept:
                membership[subset].append(item_id)
            files[name] = b"".join(raw_line for _, raw_line in kept)
        bodies[panel] = files
        facts = {
            "file_sha256": {name: sha256_bytes(data) for name, data in files.items()},
            "counts": {subset: len(ids) for subset, ids in membership.items()},
            "membership": membership,
        }
        manifest["panels"][panel] = {**facts, "panel_sha256": sha256_json(facts)}
    return manifest, bodies


def read_official_rows(path: Path, panel: dict[str, Any] | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    """Read and validate official `scripts.evaluate --save-outputs` JSONL rows."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row, _ in _iter_jsonl_lines(path.read_bytes()):
        key = item_key(row)
        require(key not in rows, f"duplicate eval output row: {key}")
        require(type(row.get("correct")) is bool, f"invalid correct flag for {key}")
        rows[key] = row
    if panel is not None:
        expected_keys = {
            (subset, item_id) for subset, ids in panel["membership"].items() for item_id in ids
        }
        require(set(rows) == expected_keys, f"eval rows ({len(rows)}) do not match panel ({len(expected_keys)})")
    return rows


def official_counts(rows: dict[tuple[str, str], dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Aggregate exact `(n, correct)` counts per official subset."""
    counts = {subset: {"n": 0, "correct": 0} for subset in SUBSETS}
    for (subset, _), row in rows.items():
        counts[subset]["n"] += 1
        counts[subset]["correct"] += int(bool(row["correct"]))
    return counts


def macro(counts: dict[str, dict[str, int]]) -> Fraction:
    """Compute exact rational 4-subset macro accuracy."""
    return sum((Fraction(val["correct"], val["n"]) for val in counts.values()), Fraction()) / len(SUBSETS)


def validate_official(summary: dict[str, Any], rows: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """Verify an official evaluator summary JSON agrees with its per-item output JSONL."""
    require(summary.get("config") == OFFICIAL_CONFIG, "not the official greedy evaluator configuration")
    counts = official_counts(rows)
    observed = summary["summary"]
    require(
        observed["num_problems"] == len(rows)
        and set(observed["subsets"]) == set(SUBSETS)
        and set(observed["families"]) == {"math", "code"},
        "invalid official summary coverage",
    )
    for subset, row in counts.items():
        actual = observed["subsets"][subset]
        require(
            type(actual["n"]) is int
            and actual["n"] == row["n"]
            and _equal_number(actual["accuracy"], row["correct"] / row["n"]),
            f"summary differs from rows: {subset}",
        )
    for family in ("math", "code"):
        expected = sum(val["correct"] / val["n"] for name, val in counts.items() if name.startswith(f"{family}/")) / 2
        require(_equal_number(observed["families"][family], expected), f"family macro mismatch: {family}")
    require(_equal_number(observed["final_score"], float(macro(counts))), "official macro mismatch")
    tokens = [row["tokens"] for row in rows.values()]
    metered = observed["inference_tokens_per_problem"]
    require(
        metered
        == {
            "mean": sum(tokens) / len(rows),
            "max": max(tokens),
            "allowance": ALLOWANCE,
            "over_allowance": sum(int(bool(row["over_allowance"])) for row in rows.values()),
        }
        and _equal_number(
            observed["inference_flops_per_problem"],
            sum(row["flops"] for row in rows.values()) / len(rows),
        ),
        "official inference meter differs from rows",
    )
    return counts


def paired_bootstrap(
    baseline_rows: dict[tuple[str, str], dict[str, Any]],
    candidate_rows: dict[tuple[str, str], dict[str, Any]],
    *,
    draws: int = DRAW_COUNT,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute exact paired subset deltas and stratified bootstrap 95% CI on macro score."""
    require(set(baseline_rows) == set(candidate_rows), "paired evaluation rows must cover identical items")
    by_subset: dict[str, list[tuple[int, int]]] = {subset: [] for subset in SUBSETS}
    for key in sorted(baseline_rows):
        subset, _ = key
        by_subset[subset].append((int(bool(baseline_rows[key]["correct"])), int(bool(candidate_rows[key]["correct"]))))

    base_counts = official_counts(baseline_rows)
    cand_counts = official_counts(candidate_rows)
    base_macro = float(macro(base_counts))
    cand_macro = float(macro(cand_counts))
    delta_macro = cand_macro - base_macro

    subset_deltas: dict[str, dict[str, Any]] = {}
    for subset, pairs in by_subset.items():
        n = len(pairs)
        wins = sum(1 for base_ok, cand_ok in pairs if cand_ok and not base_ok)
        losses = sum(1 for base_ok, cand_ok in pairs if base_ok and not cand_ok)
        subset_deltas[subset] = {
            "n": n,
            "baseline_correct": base_counts[subset]["correct"],
            "candidate_correct": cand_counts[subset]["correct"],
            "wins": wins,
            "losses": losses,
            "delta": (cand_counts[subset]["correct"] - base_counts[subset]["correct"]) / n,
        }

    rng = random.Random(seed)
    deltas = []
    for _ in range(draws):
        total_delta = 0.0
        for pairs in by_subset.values():
            n = len(pairs)
            sample_diff = 0
            for _ in range(n):
                base_ok, cand_ok = pairs[rng.randrange(n)]
                sample_diff += cand_ok - base_ok
            total_delta += sample_diff / n
        deltas.append(total_delta / len(SUBSETS))
    deltas.sort()
    lo_idx = int(0.025 * (draws - 1))
    hi_idx = int(0.975 * (draws - 1))
    return {
        "baseline_macro": base_macro,
        "candidate_macro": cand_macro,
        "delta_macro": delta_macro,
        "bootstrap_ci_95": [deltas[lo_idx], deltas[hi_idx]],
        "bootstrap_draws": draws,
        "subsets": subset_deltas,
    }


def _partition_command(args: Any) -> dict[str, Any]:
    """Write deterministic `development`, `audit`, and `full` validation suite partitions."""
    manifest, bodies = build_partitions(args.released)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for panel, files in bodies.items():
        panel_dir = out_dir / panel
        panel_dir.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (panel_dir / name).write_bytes(data)
    return make_receipt(
        "partition",
        args.run_id,
        status="ok",
        scope="derived_from_released_validation_suite",
        course_revision=COURSE_REVISION,
        source_revision=source_revision(),
        out_dir=str(out_dir),
        **manifest,
    )


def _official_eval_command(args: Any) -> dict[str, Any]:
    """Run or verify an official `scripts.evaluate` pass against fixed course files."""
    course_pins = check_course_files(EVALUATOR_COURSE_PATHS)
    if args.execute:
        require(args.model is not None and args.suite is not None, "--execute requires --model and --suite")
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.rows.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "scripts.evaluate",
            "--model",
            args.model,
            "--suite",
            str(args.suite),
            "--output",
            str(args.summary),
            "--save-outputs",
            str(args.rows),
        ]
        subprocess.run(cmd, check=True)
    summary = read_json(args.summary)
    rows = read_official_rows(args.rows)
    counts = validate_official(summary, rows)
    return make_receipt(
        "official-eval",
        args.run_id,
        status="ok",
        scope="verified_official_evaluator_output",
        course_revision=COURSE_REVISION,
        source_revision=source_revision(),
        course_sources=course_pins,
        model=summary.get("model"),
        suite=summary.get("suite"),
        summary_sha256=sha256_file(args.summary),
        rows_sha256=sha256_file(args.rows),
        final_score=float(macro(counts)),
        counts=counts,
    )


def _paired_eval_command(args: Any) -> dict[str, Any]:
    """Compare baseline and candidate official eval outputs via stratified paired bootstrap."""
    base_summary = read_json(args.baseline_summary)
    cand_summary = read_json(args.candidate_summary)
    base_rows = read_official_rows(args.baseline_rows)
    cand_rows = read_official_rows(args.candidate_rows)
    validate_official(base_summary, base_rows)
    validate_official(cand_summary, cand_rows)
    stats = paired_bootstrap(base_rows, cand_rows, draws=args.draws, seed=args.seed)
    return make_receipt(
        "paired-eval",
        args.run_id,
        status="ok",
        scope="paired_official_evaluation_comparison",
        source_revision=source_revision(),
        baseline_model=base_summary.get("model"),
        candidate_model=cand_summary.get("model"),
        **stats,
    )


def register(subparsers: Any) -> None:
    """Register `partition`, `official-eval`, and `paired-eval` subcommands."""
    part = subparsers.add_parser("partition", help="write deterministic development/audit/full validation panels")
    part.add_argument("--released", type=Path, default=Path("data/val"))
    part.add_argument("--out-dir", type=Path, required=True)
    part.set_defaults(handler=_partition_command)

    ev = subparsers.add_parser("official-eval", help="run and/or verify an official scripts.evaluate pass")
    ev.add_argument("--summary", type=Path, required=True)
    ev.add_argument("--rows", type=Path, required=True)
    ev.add_argument("--execute", action="store_true")
    ev.add_argument("--model")
    ev.add_argument("--suite", type=Path)
    ev.set_defaults(handler=_official_eval_command)

    paired = subparsers.add_parser("paired-eval", help="paired stratified bootstrap over two official eval outputs")
    paired.add_argument("--baseline-summary", type=Path, required=True)
    paired.add_argument("--baseline-rows", type=Path, required=True)
    paired.add_argument("--candidate-summary", type=Path, required=True)
    paired.add_argument("--candidate-rows", type=Path, required=True)
    paired.add_argument("--draws", type=int, default=DRAW_COUNT)
    paired.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    paired.set_defaults(handler=_paired_eval_command)
