"""Stage-C-native release audit for one-policy submission packages."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from . import decision
from ._common import (
    BUDGET_FLOPS,
    COURSE_REVISION,
    PROTECTED_COURSE_PATHS,
    REPO_ROOT,
    _equal_number,
    check_course_files,
    is_checkpoint_id,
    is_nonblank_text,
    is_nonneg_int,
    is_nonneg_number,
    is_sha256,
    make_receipt,
    read_json,
    require,
    sha256_file,
    source_revision,
)

TOP_FILES = {"submission.json", "data_manifest.json", "data_card.json", "experiment.sh"}
TOKENIZER = {"tokenizer.pkl": "tokenizer_sha256", "token_bytes.pt": "token_bytes_sha256"}
STAGES = {"base_train": "base", "sft": "sft", "rl": "rl"}
STAGE_SOURCES = {"base": "pretrain", "sft": "sft", "rl": "rl"}
_A100_MAX_SECONDS = 7200.0
_OBSERVATION_FLAGS = (decision._RECORDER_FLAGS - {"save_every"}) | {"run"}


def _assert_semantic(meta_a: dict[str, Any], meta_b: dict[str, Any]) -> None:
    """Assert that two checkpoint metadata payloads share identical model, training inputs, and terminal ledger."""
    require(meta_a.get("model_config") == meta_b.get("model_config"), "model_config mismatch")
    uc_a = {k: v for k, v in (meta_a.get("user_config") or {}).items() if k not in _OBSERVATION_FLAGS}
    uc_b = {k: v for k, v in (meta_b.get("user_config") or {}).items() if k not in _OBSERVATION_FLAGS}
    for key in ("resume_from_step", "branch_from", "stop_at_step"):
        uc_a.pop(key, None)
        uc_b.pop(key, None)
    require(uc_a == uc_b, "training user_config mismatch")
    st_a = dict(meta_a["compute_ledger"]["stages"][-1])
    st_b = dict(meta_b["compute_ledger"]["stages"][-1])
    for key in ("uid", "finished_at", "run", "model_tag", "init_from", "parent"):
        st_a.pop(key, None)
        st_b.pop(key, None)
    require(st_a == st_b, "terminal compute_ledger stage mismatch")


class ComplianceViolation(ValueError):
    """Violation observed directly in the submission package."""


def _compliance(condition: object, message: str) -> None:
    if not condition:
        raise ComplianceViolation(message)


def _package_path(root: Path, rel: str) -> Path:
    require(isinstance(rel, str) and "\\" not in rel, "expected package-relative POSIX path")
    posix = PurePosixPath(rel)
    require(bool(posix.parts) and not posix.is_absolute() and posix.as_posix() == rel and ".." not in posix.parts, f"invalid path: {rel!r}")
    current = root
    for part in posix.parts:
        current = current / part
        _compliance(not current.is_symlink(), f"symlinks are disallowed in submission package: {rel}")
    return current


def _completed_metadata(meta: dict[str, Any]) -> tuple[list[str], dict[tuple[str, str], str], dict[str, float], float]:
    """Validate ordered compute_ledger stages, source fingerprints, and strict 3e18 FLOP cap."""
    ledger = meta.get("compute_ledger")
    require(isinstance(ledger, dict) and isinstance(ledger.get("stages"), list) and ledger["stages"], "missing compute_ledger")
    stages = ledger["stages"]
    require(isinstance(meta.get("model_config"), dict) and bool(meta["model_config"]), "missing model_config")
    require(stages[0].get("stage") == "base_train", "lineage must start at base_train")

    identities: list[str] = []
    uids: set[str] = set()
    required_sources: dict[tuple[str, str], str] = {}
    totals = {"pretrain_flops": 0.0, "sft_flops": 0.0, "rl_flops": 0.0}
    sum_flops = 0.0

    for row in stages:
        require(row.get("stage") in STAGES, f"unknown compute ledger stage: {row.get('stage')!r}")
        stage = STAGES[row["stage"]]
        ident = f"{stage}:{row.get('model_tag')}:{row.get('step')}"
        require(
            is_nonblank_text(row.get("model_tag"))
            and is_nonneg_int(row.get("step"))
            and row["step"] > 0
            and is_checkpoint_id(ident)
            and ident not in identities,
            f"invalid or duplicate ledger checkpoint: {ident}",
        )
        uid = row.get("uid")
        require(isinstance(uid, str) and re.fullmatch(r"[0-9a-f]{32}", uid) is not None and uid not in uids, "invalid/duplicate uid")
        uids.add(uid)
        parent = row.get("init_from") if stage == "base" else row.get("parent")
        if stage == "base" and is_nonblank_text(parent) and not parent.startswith("base:"):
            parent = f"base:{parent}"
        require(parent == (identities[-1] if identities else None), f"ledger parent mismatch at {ident}")
        kind = STAGE_SOURCES[stage]
        require(isinstance(row.get("data"), dict) and set(row["data"]) == {kind} and bool(row["data"][kind]), f"missing data fingerprints at {ident}")
        for name, fingerprint in row["data"][kind].items():
            require(is_nonblank_text(name) and is_sha256(fingerprint), f"invalid source fingerprint at {ident}")
            require(required_sources.setdefault((kind, name), fingerprint) == fingerprint, f"conflicting fingerprint for {kind}/{name}")
        flops = row.get("flops")
        require(is_nonneg_number(flops) and flops > 0, f"invalid FLOPs at {ident}")
        if stage == "rl":
            require(
                all(is_nonneg_number(row.get(k)) and int(row[k]) == row[k] for k in ("math_tokens", "code_tokens"))
                and row["math_tokens"] + row["code_tokens"] > 0
                and is_nonneg_number(row.get("rollout_flops"))
                and 0 < row["rollout_flops"] <= flops,
                f"invalid RL tokens/rollout_flops at {ident}",
            )
        else:
            require(
                is_nonneg_int(row.get("tokens")) and row["tokens"] > 0 and row["tokens"] % row["step"] == 0 and bool(row.get("mixture")),
                f"missing realized positions or mixture at {ident}",
            )
        totals[f"{kind}_flops"] += float(flops)
        sum_flops += float(flops)
        identities.append(ident)

    require(is_nonneg_number(ledger.get("train_flops")) and _equal_number(ledger["train_flops"], sum_flops), "inconsistent ledger train_flops")
    _compliance(sum_flops <= BUDGET_FLOPS, f"lineage exceeds strict 3e18 FLOP cap: {sum_flops:.3e}")
    require(meta.get("step", stages[-1]["step"]) == stages[-1]["step"], "metadata step differs from ledger terminal step")
    return identities, required_sources, totals, sum_flops


def _built_sources(
    package: dict[str, Any],
    card: dict[str, Any],
    required: dict[tuple[str, str], str],
    locked: dict[str, dict[str, str]] | None = None,
    declared: dict[str, dict[str, str]] | None = None,
) -> float:
    """Verify data_manifest.json & data_card.json completeness, fingerprints, and float64 C_data parity."""
    _compliance(package.get("problems") == [], "package data_manifest reports problems")
    locked = locked or {}
    declared = declared or {}
    files: dict[tuple[str, str], dict[str, Any]] = {}
    total = 0.0

    for source in package["sources"]:
        key = source.get("kind"), source.get("name")
        _compliance(key in required and key not in files, f"extra or duplicate source manifest: {key}")
        kind, name = key
        output_digests = []
        for item in source["outputs"]:
            require(is_nonblank_text(item.get("file")) and is_sha256(item.get("content_sha256")), f"invalid output pin in {key}")
            output_digests.append((item["file"], item["content_sha256"]))
        require(bool(output_digests) and len({f for f, _ in output_digests}) == len(output_digests), f"duplicate/missing outputs in {key}")
        value = {"spec": source["spec"], "version": source["pipeline_version"], "outputs": output_digests}
        fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        _compliance(source.get("fingerprint") == required[key] == fingerprint, f"source fingerprint mismatch: {key}")
        if locked or declared:
            pin = locked.get(kind, {}).get(name, declared.get(kind, {}).get(name))
            require(fingerprint == pin, f"source not pinned in expected source pins: {key}")
        data_flops = source.get("data_flops")
        spec_flops = source["spec"].get("data_flops", 0.0)
        require(
            is_nonneg_number(data_flops) and is_nonneg_number(spec_flops) and float(data_flops) == float(spec_flops),
            f"invalid data_flops for {key}",
        )
        total += float(data_flops)
        files[key] = source

    _compliance(files.keys() == required.keys(), "package is missing lineage source manifests")
    _compliance(
        all(is_nonblank_text(card.get(k)) and not card[k].lstrip().startswith("<") for k in ("team", "notes")),
        "data_card has missing or template team/notes",
    )
    _compliance(_equal_number(card.get("data_flops"), total), "data_card C_data differs from bundled manifests")

    seen: set[tuple[str, str]] = set()
    for source in card["sources"]:
        key = source.get("kind"), source.get("name")
        _compliance(key in files and key not in seen, f"extra or duplicate data_card source: {key}")
        seen.add(key)
        row = files[key]
        _compliance(
            is_nonblank_text(source.get("how_used"))
            and not source["how_used"].lstrip().startswith("<")
            and source.get("spec") == row["spec"]
            and source.get("train_docs") == row["counts"]["train"]
            and source.get("contaminated_removed") == row["counts"]["contaminated"]
            and _equal_number(source.get("data_flops"), row["data_flops"]),
            f"incomplete or mismatched data_card source: {key}",
        )
    _compliance(seen == files.keys(), "data_card is missing lineage sources")
    return total


def _verify_allowlists_env(env_path: Path, repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Verify every `CS433_*_ALLOWLIST` / `CS433_*_EXEC_CACHE` file matches its SHA-256 pin."""
    text = env_path.read_text(encoding="utf-8")
    allowlist_dir = str(env_path.resolve().parent)
    exports: dict[str, str] = {}
    for match in re.finditer(r'^export\s+([A-Z0-9_]+)="([^"]+)"', text, re.MULTILINE):
        key, val = match.groups()
        exports[key] = val.replace("${_CS433_ALLOWLIST_DIR}", allowlist_dir)
    verified: dict[str, str] = {}
    for key, sha_val in exports.items():
        if not key.endswith("_SHA256"):
            continue
        path_key = key.removesuffix("_SHA256")
        raw_path = exports.get(path_key) or exports.get(f"{path_key}_PATH")
        require(raw_path is not None, f"missing path export for {key}")
        candidate = Path(raw_path)
        target = candidate.resolve() if candidate.is_absolute() else (repo_root / candidate).resolve()
        try:
            display_path = target.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            display_path = str(target)
        require(target.is_file(), f"missing pinned allowlist file: {display_path}")
        actual = sha256_file(target)
        _compliance(actual == sha_val, f"allowlist SHA-256 mismatch for {display_path}: expected {sha_val}, got {actual}")
        verified[display_path] = actual
    _compliance(bool(verified), f"allowlists env contains no SHA-256 pins: {env_path}")
    return verified


def _verify_package_layout(root: Path) -> tuple[Path, Path, int, dict[str, Any], dict[str, Any]]:
    """Enforce the official one-policy submission layout and return `(model, meta, step, data_manifest, data_card)`."""
    require(root.is_dir() and not root.is_symlink(), "package must be a regular directory")
    _compliance({p.name for p in root.iterdir()} == TOP_FILES | {"policy"}, "unexpected or missing top-level package entry")

    submission = read_json(_package_path(root, "submission.json"))
    _compliance(
        submission
        == {
            "models": {"policy": "policy"},
            "data_card": "data_card.json",
            "data_manifest": "data_manifest.json",
            "runner": "experiment.sh",
        },
        "submission.json does not have the official one-policy package layout",
    )

    runner = _package_path(root, "experiment.sh")
    _compliance(runner.is_file() and runner.read_bytes()[:2] == b"#!", "experiment.sh missing or lacks shebang")

    policy_dir = _package_path(root, "policy")
    entries = {p.name for p in policy_dir.iterdir()}
    model_files = [name for name in entries if re.fullmatch(r"model_\d{6}\.pt", name)]
    meta_files = [name for name in entries if re.fullmatch(r"meta_\d{6}\.json", name)]
    _compliance(len(model_files) == 1 and len(meta_files) == 1 and entries == {model_files[0], meta_files[0], "tokenizer"}, "invalid policy/ directory inventory")
    model_step = int(model_files[0][6:12])
    meta_step = int(meta_files[0][5:11])
    _compliance(model_step == meta_step, f"mismatched policy checkpoint step filenames: {model_files[0]} vs {meta_files[0]}")
    model_path = _package_path(root, f"policy/{model_files[0]}")
    meta_path = _package_path(root, f"policy/{meta_files[0]}")
    _compliance(model_path.stat().st_size > 0, "empty policy checkpoint weights")

    tok_dir = _package_path(root, "policy/tokenizer")
    _compliance(tok_dir.is_dir() and {p.name for p in tok_dir.iterdir()} == set(TOKENIZER), "invalid policy/tokenizer inventory")
    for name in TOKENIZER:
        _compliance(_package_path(root, f"policy/tokenizer/{name}").stat().st_size > 0, f"empty tokenizer file: {name}")

    data_manifest = read_json(_package_path(root, "data_manifest.json"))
    data_card = read_json(_package_path(root, "data_card.json"))
    return model_path, meta_path, model_step, data_manifest, data_card


def _release_audit_command(args: Any) -> dict[str, Any]:
    """Audit a Stage C one-policy submission package, protected course files, allowlists, and optional eval."""
    try:
        course_pins = check_course_files(sorted(PROTECTED_COURSE_PATHS))
        model_path, meta_path, pkg_step, data_manifest, data_card = _verify_package_layout(args.package)
        meta = read_json(meta_path)
        identities, required_sources, stage_totals, lineage_flops = _completed_metadata(meta)
        terminal_step = int(meta["compute_ledger"]["stages"][-1]["step"])
        _compliance(pkg_step == terminal_step, f"packaged checkpoint step {pkg_step} differs from ledger terminal step {terminal_step}")
        data_flops = _built_sources(data_manifest, data_card, required_sources)

        allowlists_verified: dict[str, str] = {}
        if args.allowlists_env is not None:
            allowlists_verified = _verify_allowlists_env(args.allowlists_env)

        has_summary = args.eval_summary is not None
        has_rows = args.eval_rows is not None
        require(has_summary == has_rows, "--eval-summary and --eval-rows must be supplied together")
        if args.eval_wall_seconds is not None:
            require(has_summary and has_rows, "--eval-wall-seconds requires --eval-summary and --eval-rows")
            require(is_nonneg_number(args.eval_wall_seconds), "--eval-wall-seconds must be a finite non-negative number")

        eval_report: dict[str, Any] | None = None
        if has_summary and has_rows:
            summary = read_json(args.eval_summary)
            rows = decision.read_official_rows(args.eval_rows)
            counts = decision.validate_official(summary, rows)
            wall_time = args.eval_wall_seconds
            if wall_time is not None:
                _compliance(wall_time < _A100_MAX_SECONDS, f"offline eval exceeded 7200s limit: {wall_time:.1f}s")
            eval_report = {
                "final_score": float(decision.macro(counts)),
                "counts": counts,
                "wall_seconds": wall_time,
                "within_two_hour_limit": None if wall_time is None else wall_time < _A100_MAX_SECONDS,
            }
    except ComplianceViolation as exc:
        return make_receipt(
            "release-audit",
            args.run_id,
            status="failed",
            scope="verified_release_compliance_violation",
            source_revision=source_revision(),
            failed_check=str(exc),
        )

    return make_receipt(
        "release-audit",
        args.run_id,
        status="ok",
        scope="verified_stage_c_submission_package",
        course_revision=COURSE_REVISION,
        source_revision=source_revision(),
        course_sources=course_pins,
        checkpoint_id=identities[-1],
        stage_ids=identities,
        model_file=model_path.name,
        metadata_sha256=sha256_file(meta_path),
        lineage_flops=lineage_flops,
        budget_fraction=round(lineage_flops / BUDGET_FLOPS, 6),
        strict_cap_verified=lineage_flops <= BUDGET_FLOPS,
        compute_by_stage=stage_totals,
        data_flops=data_flops,
        allowlists_verified=allowlists_verified,
        evaluation=eval_report,
    )


def register(subparsers: Any) -> None:
    """Register the `release-audit` subcommand."""
    rel = subparsers.add_parser("release-audit", help="verify a Stage C one-policy submission package")
    rel.add_argument("--package", type=Path, required=True)
    rel.add_argument("--allowlists-env", type=Path, default=REPO_ROOT / "configs" / "allowlists" / "allowlists.env")
    rel.add_argument("--eval-summary", type=Path)
    rel.add_argument("--eval-rows", type=Path)
    rel.add_argument("--eval-wall-seconds", type=float)
    rel.set_defaults(handler=_release_audit_command)
