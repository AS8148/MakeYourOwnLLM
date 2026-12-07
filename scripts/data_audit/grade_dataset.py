"""Plan, run, and analyze a DeepSeek review of the pinned raw training sources."""

import argparse
import json
import math
import os
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict, deque
from contextlib import closing, redirect_stdout
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from . import grade_prompt


MODEL = "deepseek-v4.1-flash"
CONTEXT = 1_000_000
MAX_INPUT_TOKENS = 100_000_000
PILOT_ROWS = 500
PILOT_MIN_ATTEMPTS = 100
MAX_COMPLETION = 4_096
PREFILL_ACTIVE = 8_000_000_000
DECODE_ACTIVE = 16_000_000_000


def _hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _rank(seed, key):
    return sha256(f"{seed}:{key}".encode()).digest()


def _round_robin(iterables):
    queues = deque(map(iter, iterables))
    while queues:
        queue = queues.popleft()
        item = next(queue, None)
        if item is not None:
            yield item
            queues.append(queue)


def _write_panel(path, pool, groups, seed):
    # Equal turns for sources in a pilot, then partitions within sources.
    # In the targeted partition, also cycle across raw content strata.
    def ordered(mapping):
        return (mapping[key] for key in sorted(mapping, key=lambda key: _rank(seed, key)))

    source_streams = (_round_robin(_round_robin(ordered(strata)) for strata in ordered(partitions))
                      for partitions in ordered(groups))
    digest = sha256()
    rows = tokens = 0
    breakdown = defaultdict(lambda: defaultdict(Counter))
    pilot = defaultdict(Counter)
    with path.open("wb") as dst:
        for _, offset, size, count, source, partition, _ in _round_robin(source_streams):
            pool.seek(offset)
            line = pool.read(size)
            dst.write(line)
            digest.update(line)
            rows += 1
            tokens += count
            breakdown[source][partition].update(rows=1, input_tokens=count)
            if rows <= PILOT_ROWS:
                pilot[source].update(rows=1, input_tokens=count)
    return {"rows": rows, "input_tokens": tokens, "sha256": digest.hexdigest(),
            "by_source": breakdown, "default_pilot_by_source": pilot}


def build_plan(rows, counter, output, *, seed, max_input_tokens, provenance):
    """Freeze a token-bounded sample and keep the unseen-filter check separate."""
    if not 1 <= max_input_tokens <= MAX_INPUT_TOKENS:
        raise ValueError(f"Input-token budget must be between 1 and {MAX_INPUT_TOKENS:,}")
    if output.exists():
        raise ValueError(f"Campaign path already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".grade-plan-", dir=output.parent) as tmp:
        work = Path(tmp)
        stage = work / "campaign"
        stage.mkdir(mode=0o700)
        entries = []
        seen = set()
        sampled = defaultdict(Counter)
        over_context = defaultdict(Counter)
        with (work / "rows").open("w+b") as pool:
            rows = iter(rows)
            while batch := list(islice(rows, 64)):
                for row, tokens in zip(batch, counter.count(batch), strict=True):
                    key = row["id"]
                    if key in seen:
                        raise ValueError(f"Duplicate sample ID: {key}")
                    seen.add(key)
                    source, partition = row["source"], row["partition"]
                    sampled[source][partition] += 1
                    if tokens + MAX_COMPLETION > CONTEXT:
                        if partition == "census":
                            raise ValueError("The MBPP census contains a row above the grading context limit")
                        over_context[source][partition] += 1
                        continue
                    line = (_json({**row, "input_tokens": tokens}) + "\n").encode()
                    offset = pool.tell()
                    pool.write(line)
                    stratum = row["stratum"] if partition == "targeted" else ""
                    entries.append((_rank(seed, key), offset, len(line), tokens, source, partition, stratum))
            entries.sort(key=lambda item: (item[5] != "census", item[0]))
            panels = {name: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
                      for name in ("discovery", "holdout")}
            used = selected = 0
            for entry in entries:
                _, _, _, count, source, partition, stratum = entry
                if used + count > max_input_tokens:
                    # Skipping just the long rows near the cap would skew the sample.
                    if partition == "census":
                        raise ValueError("Input budget is too small for the MBPP census")
                    break
                name = "holdout" if partition == "holdout" else "discovery"
                panels[name][source][partition][stratum].append(entry)
                selected += 1
                used += count
            if not used:
                raise ValueError("No sampled row fits the input budget")
            report = {
                "model": MODEL, "seed": seed, "input_tokens": used, "input_token_limit": max_input_tokens,
                "input_token_basis": "offline reference tokenizer estimate, not gateway usage",
                "sampled_rows": len(seen), "sampled_rows_by_source": sampled, "over_context": over_context,
                "rows_omitted_at_token_cap": len(entries) - selected, **provenance,
                "panels": {name: _write_panel(stage / f"{name}.jsonl", pool, groups, seed)
                           for name, groups in panels.items()},
            }
        (stage / "plan.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        stage.rename(output)
    return report


def _output_path(path, cache):
    path = path.expanduser().resolve()
    repo = Path(__file__).resolve().parents[2]
    if path.is_relative_to(repo) or path.is_relative_to(cache):
        raise ValueError("Write grading artifacts outside the repository and raw cache")
    return path


def _credential():
    value = os.environ.get("OPENCODE_GO_API_KEY") or os.environ.get("OPENCODE_API_KEY")
    if not value:
        try:
            value = subprocess.run(["omp", "token", "opencode-go"], stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, check=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            raise ValueError("Set OPENCODE_GO_API_KEY or configure a cached OpenCode Go key in OMP") from None
    value = value.strip()
    if not value or any(ch.isspace() for ch in value):
        raise ValueError("OpenCode Go did not provide a usable API key")
    return value


def _checked_panel(directory, panel):
    metadata = json.loads((directory / "plan.json").read_text())
    path = directory / f"{panel}.jsonl"
    if _hash_file(path) != metadata["panels"][panel]["sha256"]:
        raise ValueError(f"Plan changed: {path}; make a new offline plan")
    return metadata, path


def _readonly(path):
    return closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True))


def _ledger_settings(db, expected):
    settings = dict(db.execute("SELECT key, value FROM run_metadata"))
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Results belong to a different plan or incompatible grading settings")


def _pilot_gate(results, expected, discovery):
    if not results.exists():
        raise ValueError("Run a bounded pilot on this campaign's discovery ledger first")
    with _readonly(results) as db:
        _ledger_settings(db, expected)
        groups = db.execute(
            """SELECT source, status, billing_source, COUNT(*) AS n
               FROM (SELECT source, status, billing_source FROM grades ORDER BY rowid LIMIT ?)
               GROUP BY source, status, billing_source""", (PILOT_ROWS,),
        )
        attempted = graded = 0
        graded_sources = set()
        for source, status, billing, n in groups:
            attempted += n
            if status == "pending" or billing not in ("go", "go-plus"):
                raise ValueError("The discovery pilot has pending attempts or missing/non-Go billing")
            if status == "graded":
                graded += n
                graded_sources.add(source)
    required = min(PILOT_MIN_ATTEMPTS, discovery["rows"])
    if not required or attempted < required or graded * 10 < attempted * 9:
        raise ValueError(f"Discovery pilot needs at least {required} attempts and 90% valid grades "
                         f"(observed {graded}/{attempted})")
    if discovery["by_source"].keys() - graded_sources:
        raise ValueError("The discovery pilot needs at least one valid grade from every planned source")


def _billing_sources(db, by_source):
    total = Counter()
    for source, billing, n in db.execute("SELECT source, billing_source, COUNT(*) FROM grades GROUP BY 1, 2"):
        billing = billing or "missing"
        by_source[source].setdefault("billing_source_counts", {})[billing] = n
        total[billing] += n
    return total


def _run_campaign(args, metadata, panel):
    from .grade_go import run

    if metadata["scale"] != 1.0:
        raise ValueError("Scaled plans are offline-only; pilot the full campaign's discovery ledger")
    if metadata["rubric_sha256"] != _hash_file(Path(grade_prompt.__file__)):
        raise ValueError("The rubric changed since the plan was counted; make a new offline plan")
    if not (math.isfinite(args.max_allowance_usd) and args.max_allowance_usd > 0 and args.concurrency > 0):
        raise ValueError("Allowance and concurrency must be positive")
    if not 1 <= args.limit <= PILOT_ROWS:
        raise ValueError(f"--limit must be between 1 and {PILOT_ROWS}")
    effort = metadata["effort"]
    if effort not in ("none", "low", "high"):
        raise ValueError("Unknown reasoning effort in the campaign plan")
    completion = args.max_output_tokens
    if completion is None:
        completion = 256 if effort == "none" else 1024
    if not 1 <= completion <= MAX_COMPLETION:
        raise ValueError(f"--max-output-tokens must be between 1 and {MAX_COMPLETION}")
    if not metadata["panels"][args.panel]["rows"]:
        raise ValueError(f"No rows in the {args.panel} panel")

    bulk = args.confirm_pilot_reviewed and args.confirm_go_bulk_eligible
    if (args.all or args.confirm_go_bulk_eligible) and not bulk:
        raise ValueError("Bulk grading requires --confirm-pilot-reviewed and --confirm-go-bulk-eligible")
    if args.panel == "holdout" and not (args.confirm_pilot_reviewed and args.confirm_holdout_frozen):
        raise ValueError("Holdout requires --confirm-pilot-reviewed and --confirm-holdout-frozen")
    campaign = panel.parent.resolve()
    canonical = campaign / f"{args.panel}.sqlite"
    discovery_results = campaign / "discovery.sqlite"
    if canonical.is_symlink() or discovery_results.is_symlink():
        raise ValueError("Run requires the campaign's own non-symlink result ledger")
    results = _output_path(canonical, Path(metadata["cache_root"]))
    settings = {"rubric_sha256": metadata["rubric_sha256"], "model": MODEL, "effort": effort,
                "max_output_tokens": str(completion)}
    # Keep the campaign-wide pilot count and the next submission atomic across CLI invocations.
    with (campaign / ".run.lock").open("a") as guard:
        try:
            flock(guard, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another run is already using this campaign") from None
        if bulk or args.panel == "holdout":
            discovery = metadata["panels"]["discovery"]
            _pilot_gate(discovery_results, {**settings, "plan_sha256": discovery["sha256"]}, discovery)
        limit = None if args.all else args.limit
        if not bulk and results.exists():
            with _readonly(results) as db:
                _ledger_settings(db, {**settings, "plan_sha256": metadata["panels"][args.panel]["sha256"]})
                attempted, = db.execute("SELECT COUNT(*) FROM grades").fetchone()
            limit = min(limit, PILOT_ROWS - attempted)
            if limit <= 0:
                raise ValueError("Pilot request cap reached; continuing requires reviewed-pilot and Go bulk confirmations")
        result = run(panel, results, key=_credential(), concurrency=args.concurrency, limit=limit, effort=effort,
                     max_output_tokens=completion, allowance=args.max_allowance_usd)
        with _readonly(results) as db:
            result["billing_source_counts"] = _billing_sources(db, result["by_source"])
    result["allowance_basis"] = "Local reservation cap, not a provider-enforced spending limit."
    return result


def _iter_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _rate(count, total):
    return count / total if total else None


class Quality:
    def __init__(self):
        self.status = Counter()
        self.correctness = Counter()
        self.signal = Counter()
        self.issues = Counter()
        self.weighted = Counter()
        self.population = {}

    def add(self, status, grade, *, sampling=None, findings=()):
        self.status[status] += 1
        weight = None
        if sampling is not None:
            if not self.population:
                self.population = {key: sampling[key] for key in (
                    "source_population", "source_raw_population", "source_missing_tags",
                ) if key in sampling}
            weight = 1 / sampling["representative_inclusion_probability"]
            self.weighted["planned"] += weight
        if grade is None:
            return
        self.correctness[grade["correctness"]] += 1
        self.signal[grade["signal"]] += 1
        if grade["issue"] != "none":
            self.issues[grade["issue"]] += 1
        if weight is not None:
            self.weighted["graded"] += weight
            for finding in findings:
                self.weighted[finding] += weight

    def report(self):
        graded = self.status["graded"]
        result = {
            "planned": self.status.total(), "graded": graded, "status": self.status,
            "correctness": self.correctness, "signal": self.signal, "issues": self.issues,
            "wrong_share_of_graded": _rate(self.correctness["wrong"], graded),
            "substantive_share_of_graded": _rate(self.signal["substantive"], graded),
            "low_signal_share_of_graded": _rate(self.signal["low"], graded),
        }
        if self.population:
            result.update(self.population)
            result["weighted_grade_coverage"] = _rate(self.weighted["graded"], self.weighted["planned"])
            for finding in ("wrong", "defect", "useful", "substantive", "low_signal"):
                result[f"weighted_{finding}_share_of_graded"] = _rate(self.weighted[finding], self.weighted["graded"])
        return result


def _decisions(path):
    decisions = {}
    for row in _iter_jsonl(path):
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in decisions
                or any(type(row.get(key)) is not bool for key in ("old_keep", "new_keep"))):
            raise ValueError("Decisions must contain a unique id and boolean old_keep and new_keep fields")
        decisions[row["id"]] = row["old_keep"], row["new_keep"]
    return decisions


_USAGE_COLUMNS = {
    "input_tokens": "submitted_estimated_input_tokens",
    "prompt_tokens": "prompt_tokens", "completion_tokens": "completion_tokens",
    "reasoning_tokens": "reasoning_tokens_included_in_completion",
    "cache_read_tokens": "cache_read_tokens", "cache_write_5m_tokens": "cache_write_5m_tokens",
    "cache_write_1h_tokens": "cache_write_1h_tokens", "billed_input_tokens": "billed_input_tokens",
    "billed_output_tokens": "billed_output_tokens", "allowance": "allowance_usd",
    "cost": "balance_cost_usd", "list_cost": "list_cost_usd",
}


def _usage_by_source(db):
    def paired_sum(column):
        return f"SUM(CASE WHEN prompt_tokens IS NOT NULL AND completion_tokens IS NOT NULL THEN {column} END)"

    query = ("SELECT source, COUNT(*), COUNT(prompt_tokens), COUNT(completion_tokens), COUNT(allowance), "
             "COUNT(CASE WHEN prompt_tokens IS NOT NULL AND completion_tokens IS NOT NULL THEN 1 END), "
             f"{paired_sum('prompt_tokens')}, {paired_sum('completion_tokens')}, "
             + ", ".join(f"SUM({key})" for key in _USAGE_COLUMNS) + " FROM grades GROUP BY source")
    usage = {}
    for source, attempted, prompt_n, completion_n, allowance_n, paired_n, prompt, completion, *sums in db.execute(query):
        usage[source] = {
            **dict(zip(_USAGE_COLUMNS.values(), sums, strict=True)),
            "attempted": attempted, "responses_with_prompt_usage": prompt_n,
            "responses_with_completion_usage": completion_n, "responses_with_allowance": allowance_n,
            "responses_with_flops_estimate": paired_n,
            "data_flops": None if prompt is None else 2 * (PREFILL_ACTIVE * prompt + DECODE_ACTIVE * completion),
        }
    return usage


def _findings(grade):
    defect = grade["issue"] != "none"
    substantive = grade["signal"] == "substantive"
    useful = (not defect and grade["correctness"] in {"correct", "not_applicable"}
              and grade["signal"] in {"ordinary", "substantive"})
    return tuple(finding for finding, applies in (
        ("wrong", grade["correctness"] == "wrong"), ("defect", defect), ("useful", useful),
        ("substantive", substantive), ("low_signal", grade["signal"] == "low"),
    ) if applies)


def _example(bucket, row, grade, **extra):
    if len(bucket) < 4:
        bucket.append({"id": row["id"], "locator": row["locator"], "sha256": row["sha256"], **grade, **extra})


class Paired:
    def __init__(self):
        self.decisions = {"old": Counter(), "new": Counter()}
        self.transitions = defaultdict(Counter)
        self.examples = defaultdict(list)

    def add(self, row, grade, findings, old_keep, new_keep):
        for name, keep in (("old", old_keep), ("new", new_keep)):
            counts = self.decisions[name]
            counts.update(graded=1, kept=int(keep))
            counts.update(findings)
            if not keep:
                counts.update(f"{finding}_rejected" for finding in findings)
        transition = f"{'kept' if old_keep else 'rejected'}_to_{'kept' if new_keep else 'rejected'}"
        self.transitions[transition].update(("graded", *findings))
        if not old_keep and "useful" in findings:
            _example(self.examples["old_rejected_useful"], row, grade, new_keep=new_keep)
        if old_keep and "defect" in findings:
            _example(self.examples["old_kept_defect"], row, grade, new_keep=new_keep)

    def report(self):
        decisions = {name: {**counts, **{
            f"{finding}_rejection_rate": _rate(counts[f"{finding}_rejected"], counts[finding])
            for finding in ("wrong", "defect", "useful", "substantive", "low_signal")
        }} for name, counts in self.decisions.items()}
        return {**decisions, "transitions": self.transitions, "baseline_examples": self.examples}


def analyze(plan, results, decisions_path=None, *, plan_digest=None):
    """Summarize raw quality without selection; evaluate paired decisions only on holdout."""
    expected = plan_digest or _hash_file(plan)
    with _readonly(results) as db:
        # Read grade outcomes and usage from the same ledger snapshot.
        db.execute("BEGIN")
        digest = db.execute("SELECT value FROM run_metadata WHERE key = 'plan_sha256'").fetchone()
        if digest != (expected,):
            raise ValueError("Results belong to a different grading plan")
        grades = {key: (status, verdict) for key, status, verdict in
                  db.execute("SELECT id, status, verdict_json FROM grades")}
        usage = _usage_by_source(db)
        billing = _billing_sources(db, usage)
    candidate = _decisions(decisions_path) if decisions_path is not None else None
    representative = defaultdict(Quality)
    targeted = defaultdict(lambda: defaultdict(Quality))
    comparisons = defaultdict(Paired)
    witness = defaultdict(lambda: defaultdict(list))
    graded = 0
    for row in _iter_jsonl(plan):
        key, source, partition, stratum = (row[k] for k in ("id", "source", "partition", "stratum"))
        status, raw_grade = grades.pop(key, ("not_sent", None))
        grade = json.loads(raw_grade) if status == "graded" else None
        findings = _findings(grade) if grade is not None else ()
        if partition == "targeted":
            targeted[source][stratum].add(status, grade)
            for finding in ("defect", "useful"):
                if finding in findings:
                    _example(witness[source][(stratum, finding)], row, grade,
                             raw_cue=row.get("rule_evidence"))
        else:
            representative[source].add(status, grade, sampling=row.get("sampling"), findings=findings)
        graded += grade is not None
        if candidate is not None:
            if partition != "holdout":
                raise ValueError("Paired filter decisions can only be evaluated on the holdout")
            if key not in candidate:
                raise ValueError(f"Missing paired decisions for {key}")
            old_keep, new_keep = candidate.pop(key)
            if grade is not None:
                comparisons[source].add(row, grade, findings, old_keep, new_keep)
    if grades:
        raise ValueError("Results contain rows outside the supplied plan")
    if candidate:
        raise ValueError("Paired decisions contain IDs outside the supplied holdout")
    return {
        "api_usage_by_source": usage,
        "billing_source_counts": billing,
        "data_flops_basis": ("Estimate: 2 × (8B × gateway prompt tokens + 16B × gateway completion tokens), "
                             "only for responses with both counts; completion already includes reasoning."),
        "graded": graded,
        "representative_quality_by_source": {source: cases.report() for source, cases in representative.items()},
        "representative_weight_basis": ("Inverse first-stage inclusion probabilities for eligible raw rows; "
                                        "graded-only ratios do not correct for token-budget truncation, "
                                        "pilot order or nonresponse. Sampling windows and holdout families "
                                        "are clustered."),
        "targeted_findings_by_stratum": {source: {name: cases.report() for name, cases in strata.items()}
                                         for source, strata in targeted.items()},
        "targeted_examples": {source: {f"{stratum}/{finding}": cases for (stratum, finding), cases in strata.items()}
                              for source, strata in witness.items()},
        "holdout_filter_comparison_by_source": {source: cases.report() for source, cases in comparisons.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    plan = cli.add_parser("plan", help="sample cached originals and count input tokens locally")
    plan.add_argument("--output", type=Path, required=True, help="new directory for the campaign")
    plan.add_argument("--base-dir", type=Path, default=Path(os.environ.get("NANOCHAT_BASE_DIR")
                                                            or Path.home() / ".cache/nanochat"))
    plan.add_argument("--release-lock", type=Path, default=Path("configs/data/focused.lock.json"))
    plan.add_argument("--config", type=Path, default=Path("configs/data/focused.json"))
    plan.add_argument("--tokenizer", type=Path, required=True, help="official 1017 tokenizer.json")
    plan.add_argument("--seed", type=int, default=433)
    plan.add_argument("--scale", type=float, default=1.0, help="fraction of raw sampling quotas (offline smoke plans only)")
    plan.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS,
                      help="combined offline estimate cap for both panels (at most 100M)")
    plan.add_argument("--effort", choices=("none", "low", "high"), default="none")
    run = cli.add_parser("run", help="send one panel to OpenCode Go and save resumable results")
    report = cli.add_parser("report", help="summarize grades or compare two filters without network access")
    for stage in (run, report):
        stage.add_argument("--campaign", type=Path, required=True)
        stage.add_argument("--panel", choices=("discovery", "holdout"), default="discovery")
    report.add_argument("--results", type=Path, help="SQLite file (defaults to <panel>.sqlite in the campaign)")
    run.add_argument("--concurrency", type=int, default=8)
    size = run.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=PILOT_ROWS, help=f"at most {PILOT_ROWS} new requests per bounded run")
    size.add_argument("--all", action="store_true", help="bulk mode for remaining rows, after a reviewed discovery pilot")
    run.add_argument("--max-output-tokens", type=int, help="completion cap per request, including reasoning")
    run.add_argument("--max-allowance-usd", type=float, required=True,
                     help="local reservation cap for this invocation (not provider-enforced)")
    run.add_argument("--extra-usage-off", required=True, action="store_true",
                     help="confirm OpenCode Go Extra Usage is off; Go’s bulk-workload terms still apply")
    run.add_argument("--confirm-pilot-reviewed", action="store_true",
                     help="confirm you manually reviewed this campaign's discovery pilot")
    run.add_argument("--confirm-go-bulk-eligible", action="store_true",
                     help="confirm your plan and current OpenCode Go terms permit this bulk workload")
    run.add_argument("--confirm-holdout-frozen", action="store_true",
                     help="confirm candidate filter decisions were frozen before grading the holdout")
    report.add_argument("--decisions", type=Path, help="holdout only: JSONL with id, old_keep, new_keep")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            from .grade_sample import iter_sample

            if not 0 < args.scale <= 1:
                raise ValueError("Use 0 < --scale <= 1")
            base = args.base_dir.expanduser().resolve()
            output = _output_path(args.output, base)
            with redirect_stdout(sys.stderr):
                result = build_plan(
                    iter_sample(base, args.release_lock, args.config, seed=args.seed, scale=args.scale),
                    grade_prompt.TokenCounter(args.tokenizer, args.effort), output,
                    seed=args.seed, max_input_tokens=args.max_input_tokens,
                    provenance={"effort": args.effort, "scale": args.scale, "lock_sha256": _hash_file(args.release_lock),
                                "config_sha256": _hash_file(args.config), "tokenizer_sha256": _hash_file(args.tokenizer),
                                "rubric_sha256": _hash_file(Path(grade_prompt.__file__)), "cache_root": str(base)},
                )
        else:
            metadata, panel = _checked_panel(args.campaign, args.panel)
            if args.command == "report":
                if args.decisions is not None and args.panel != "holdout":
                    raise ValueError("--decisions requires --panel holdout")
                results = args.results or args.campaign / f"{args.panel}.sqlite"
                result = analyze(panel, results, args.decisions, plan_digest=metadata["panels"][args.panel]["sha256"])
            else:
                result = _run_campaign(args, metadata, panel)
    except (OSError, ValueError, KeyError, sqlite3.Error, RuntimeError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return int(args.command == "run" and result["stop_reason"] not in {"limit", "allowance", "plan_exhausted"})


if __name__ == "__main__":
    raise SystemExit(main())
