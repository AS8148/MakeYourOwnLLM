"""Inspect failures from a pinned development run without changing official results.

Archive mode reads saved results without running generated programs. Use a
disposable offline environment with external isolation for replay: native
generation can call the calculator, and the released code scorer is not a
security sandbox.
"""

import json
import os
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import decision as official
from .runtime import source_revision

_MAX_TARGETS = 8
_MAX_REPLAY_BATCHES = 4
_INPUT_FILES = {"checkpoint", "metadata", "tokenizer", "token_bytes"}
_FIXED_SOURCES = (
    "scripts/evaluate.py", "solvers/default.py", "tasks/eval_suite.py",
    *(f"nanochat/{stem}.py" for stem in (
        "checkpoint_manager", "common", "compute", "engine", "execution",
        "flash_attention", "gpt", "inference", "optim", "tokenizer",
    )),
)
_MATH_FORMATS = (
    ("hashes", r"####\s*([^\n]*)"),
    ("answer_is", r"answer is[:\s]*([^\n]*)"),
    ("boxed", r"\\boxed\{([^}]*)\}"),
)
_CODE_FENCE = r"```(?:python|py)?[^\n]*\n"
_EXCEPTION = re.compile(r"([A-Za-z_][\w.]*)\b(?::.*)?\Z", re.ASCII)
_TRACEBACK_FRAME = re.compile(r'^  File "([^"\n]+)", line (\d+)(?:, in .*|)$', re.MULTILINE)


def fixed_source_sha256():
    root = Path(__file__).resolve().parents[2]
    return {name: official.sha256(root / name) for name in _FIXED_SOURCES}


def _observed(**fields):
    return dict(status="observed", **fields)


def _missing(reason):
    return {"status": "not_observed", "reason": reason}


def _binding(path, pin, suite, panel, revision, sources, course_sources):
    path = path.resolve()
    launch = official._artifact_object(Path(), {"launch": path, "launch_sha256": pin}, "launch")
    ident = launch.get("checkpoint_id")
    official.require(launch.get("tool") == "official-eval" and launch.get("schema_version") == 1
                     and launch.get("scope") == "measured_unchanged_official_evaluator_launch"
                     and launch.get("status") == "ok" and official.text(launch.get("run_id"))
                     and launch.get("panel") == "development" and launch.get("freeze_sha256") is None
                     and launch.get("panel_sha256") == panel["panel_sha256"]
                     and launch.get("suite") == str(suite) and launch.get("suite_file_sha256") == panel["file_sha256"]
                     and launch.get("source_revision") == revision and launch.get("fixed_source_sha256") == sources
                     and launch.get("course_revision") == official.COURSE_REVISION
                     and launch.get("protected_course_sha256") == course_sources
                     and launch.get("editable_model_sha256") == sources["nanochat/gpt.py"]
                     and official.checkpoint_id(ident) and launch.get("resolved_model") == ident,
                     "expected a pinned development launch of this explicit model and source")
    layout = official._layout(launch["layout"])
    official.require(layout.get("device_type") in {"cpu", "cuda", "mps"}
                     and official.text(layout.get("torch_version"))
                     and (layout["world_size"] == 1 or layout["device_type"] == "cuda"),
                     "unsupported or incomplete official layout")
    before = launch.get("before")
    official.require(isinstance(before, dict) and before == launch.get("after") and set(before) == _INPUT_FILES
                     and all(isinstance(v, dict) and Path(v["path"]).is_absolute() for v in before.values())
                     and all(official.digest(before[k].get("sha256")) for k in official._EVAL_ARTIFACT_PINS)
                     and before["metadata"]["sha256"] == launch.get("metadata_sha256"),
                     "launch has inconsistent checkpoint, metadata, or tokenizer fingerprints")
    paths = {k: Path(launch[k]) for k in ("summary", "rows", "stdout")}
    official.require(all(p.is_absolute() for p in paths.values()) and len(set(paths.values())) == 3,
                     "expected distinct absolute official outputs")
    official._artifact(Path(), launch, "stdout")
    summary = official._artifact_object(Path(), launch, "summary")
    official.require(summary.get("model") == ident and summary.get("suite") == str(suite),
                     "official summary model or suite differs from launch")
    rows_pin = launch.get("rows_sha256")
    official.require(official.digest(rows_pin), "rows requires a SHA-256 pin")
    rows = official.read_official_rows(paths["rows"], panel, sha256_pin=rows_pin)
    official.validate_official(summary, rows)
    return {"launch": launch, "rows": rows, "pins": {path: pin, **{p: launch[f"{k}_sha256"] for k, p in paths.items()}}}


def _target(rows, item_id):
    matches = [(key, row) for key, row in rows.items() if key[1] == item_id]
    official.require(len(matches) == 1 and not matches[0][1]["correct"],
                     f"expected a unique, failed development row: {item_id!r}")
    key, row = matches[0]
    official.require(official._key(row) == key, "archived row key differs from its index")
    return row


def _archive(item, row):
    from tasks.eval_suite import extract_program, score_item

    official.require(official._key(item) == official._key(row), "development item and official row differ")
    if row["family"] == "math":
        correct, extracted = score_item(item, row["output"])
        official.require((bool(correct) and not row["over_allowance"]) == row["correct"],
                         "archived math score differs from exact scorer")
    else:
        extracted = extract_program(row["output"])
    official.require(extracted == row["extracted"], "archived extraction differs from exact scorer input")
    return _observed(extracted=extracted)


def _syntax(item, extracted):
    if item["family"] != "code" or not extracted.strip():
        return _missing("no_nonempty_code_to_compile")
    from tasks.eval_suite import build_program

    try:
        # Compile the same source as the released executor, but stop before execution.
        compile(build_program(item, extracted, item["test"]), "<llm>", "exec", dont_inherit=True)
    except SyntaxError as exc:
        return _observed(kind="syntax_error", exception_type=type(exc).__name__, line=exc.lineno,
                         column=exc.offset)
    except (OverflowError, RecursionError):
        return _missing("compiler_resource_limit")
    return _observed(kind="compiled")


def _parser(item, row, raw):
    from tasks.eval_suite import (
        NUMBER_RE,
        extract_math_answer,
        extract_program,
        score_item,
    )

    labels = []
    alternatives = []
    if item["family"] == "math":
        extracted = extract_math_answer(raw)
        if extracted is None:
            labels.append("missing_extractable_answer")
        elif extracted == row["extracted"] and not score_item(item, row["output"])[0]:
            candidates = [(kind, extract_math_answer(match.group(0))) for kind, pattern in _MATH_FORMATS
                          for match in re.finditer(pattern, raw, flags=re.IGNORECASE)]
            last = list(NUMBER_RE.finditer(raw))
            if last:
                candidates.append(("trailing_number", extract_math_answer(last[-1].group(0))))
            for kind, value in dict.fromkeys(candidates):
                if value is not None and value != extracted and score_item(item, f"#### {value}")[0]:
                    alternatives.append({"format": kind, "value": value})
            if alternatives:
                labels.append("parser_precedence")
    else:
        extracted = extract_program(raw)
        if not row["extracted"].strip():
            labels.append("empty_extracted_program")
        if re.search(_CODE_FENCE + r"(?:[^`]|`(?!``))*\Z", raw) and not re.search(
            _CODE_FENCE + r".*?```", raw, re.DOTALL
        ):
            labels.append("unterminated_code_fence")
    return _observed(raw_completion=raw, raw_extracted=extracted, solver_output=row["output"],
                     scorer_extracted=row["extracted"], normalization_changed=raw != row["output"],
                     format_observations=labels, matching_alternatives=alternatives)


def _termination(tokens, steps, limit, last, terminal_ids, limit_sources):
    if type(steps) is not int or type(limit) is not int or not 0 < steps <= limit:
        return _missing("native_engine_did_not_report_valid_steps")
    if steps == len(tokens) + 1 and last in terminal_ids:
        kind, terminal = "terminal_token", terminal_ids[last]
    elif steps == limit == len(tokens) and last not in terminal_ids:
        kind, terminal = "generation_cap", None
    else:
        return _missing("native_steps_do_not_identify_termination")
    return _observed(kind=kind, terminal_token=terminal, steps=steps, limit=limit, limit_sources=limit_sources)


def _execution(item, code, result):
    # Classify failures from the released runner's text reports rather than exception objects.
    from tasks.eval_suite import build_program

    exception_type = origin = line = None
    if not result.success and not result.timeout and result.stderr.startswith("Traceback (most recent call last):"):
        frames = _TRACEBACK_FRAME.findall(result.stderr)
        candidate = _EXCEPTION.fullmatch(result.error or "")
        if frames and candidate:
            exception_type = candidate[1]
            filename, raw_line = frames[-1]
            if filename == "<llm>":
                line = int(raw_line)
                test_start = build_program(item, code, "").count("\n")
                origin = "test" if line >= test_start else "imports_or_candidate"
            else:
                origin = "external"
    return _observed(success=result.success, timeout=result.timeout, memory_exceeded=result.memory_exceeded,
                     exception_type=exception_type, failure_origin=origin, failure_line=line)


def _score(item, output, execute_code):
    from tasks import eval_suite

    if item["family"] != "code" or not eval_suite.extract_program(output).strip():
        return eval_suite.score_item(item, output), _missing("released_scorer_did_not_execute_code")
    if not execute_code:
        return None, _missing("code_execution_not_authorized")
    observed = []
    run = eval_suite.execute_code

    def record(*args, **kwargs):
        result = run(*args, **kwargs)
        observed.append(result)
        return result

    with patch.object(eval_suite, "execute_code", record):
        score = eval_suite.score_item(item, output)
    official.require(len(observed) == 1, "released scorer did not submit exactly one execution")
    return score, _execution(item, score[1], observed[0])


def _labels(evidence):
    termination = evidence["termination"]
    labels = {"terminal_token": ["observed_eos"], "generation_cap": ["observed_generation_cap"]}.get(
        termination.get("kind"), []).copy()
    if any(call["returned_none"] for call in evidence["calculator"].get("calls", [])):
        labels.append("calculator_error")
    labels.extend(evidence["parser"].get("format_observations", []))
    syntax = evidence["syntax"].get("kind") == "syntax_error"
    if syntax:
        labels.append("syntax_error")
    execution = evidence["execution"]
    if execution.get("timeout"):
        labels.append("execution_timeout")
    if execution.get("memory_exceeded"):
        labels.append("memory_limit_reported")
    exc = execution.get("exception_type")
    if exc is not None and exc != "SyntaxError" and not syntax and not execution.get("timeout"):
        if execution.get("failure_origin") == "test" and exc == "AssertionError":
            labels.append("test_assertion_failure")
        else:
            labels.append("execution_exception")
    return labels


def _native_capture(lm, solver, batch, selected):
    """Observe the released engine's state at return, before Solver normalizes text."""
    from nanochat import engine
    from nanochat.inference import item_seed
    from tasks.eval_suite import public_view

    meter = lm.generate_many
    run_multi = lm._engine.generate_multi
    engine_code = run_multi.__wrapped__.__code__
    row_state = engine.RowState
    use_calculator = engine.use_calculator
    native = {}
    terminal_ids = {lm.tokenizer.encode_special("<|assistant_end|>"): "assistant_end",
                    lm.tokenizer.get_bos_token_id(): "bos"}

    def generate(prompts, keys, **kwargs):
        official.require(kwargs["num_samples"] == 1 and kwargs["seeds"] == [item_seed(key) for key in keys]
                         and len(prompts) == len(keys) and len({id(p) for p in prompts}) == len(keys),
                         "unsupported renderer, seed, or sample layout")
        by_prompt = {id(prompt): (key, seed) for prompt, key, seed in zip(prompts, keys, kwargs["seeds"])}
        events = {key: [] for key in keys if key in selected}
        details = {}

        def observe_multi(native_prompts, *, num_samples, max_tokens, temperature, top_k, seeds):
            official.require(num_samples == 1 and len(native_prompts) == len(max_tokens) == len(seeds)
                             and all(by_prompt[id(p)][1] == seed for p, seed in zip(native_prompts, seeds)),
                             "native engine rows or seeds differ from MeteredLM")
            native_keys = [by_prompt[id(p)][0] for p in native_prompts]
            selected_states = {}
            state_by_key = {}
            state_count = 0

            def record_state(tokens):
                nonlocal state_count
                state = row_state(tokens)
                official.require(state_count < len(native_keys), "unexpected native engine row state")
                key = native_keys[state_count]
                state_count += 1
                if key in selected:
                    selected_states[id(state)] = key
                    state_by_key[key] = state
                return state

            def record_calculator(expr):
                result = use_calculator(expr)
                caller = sys._getframe(1)
                if caller.f_code is engine_code:
                    key = selected_states.get(id(caller.f_locals["state"]))
                    if key is not None:
                        events[key].append({"returned_none": result is None,
                                                "result_type": None if result is None else type(result).__name__})
                return result

            with patch.object(engine, "RowState", record_state), patch.object(engine, "use_calculator", record_calculator):
                sequences, steps = run_multi(native_prompts, num_samples=num_samples, max_tokens=max_tokens,
                                              temperature=temperature, top_k=top_k, seeds=seeds)
            official.require(state_count == len(native_prompts) == len(sequences) == len(steps),
                             "native engine returned an unexpected batch shape")
            for i, key in enumerate(native_keys):
                if key in state_by_key:
                    state = state_by_key[key]
                    sampled = state.current_tokens[len(native_prompts[i]):]
                    completion = sampled[:-1] if state.completed else sampled
                    official.require([completion] == sequences[i], "observed native state differs from the engine result")
                    details[key] = (steps[i], max_tokens[i], state.current_tokens[-1])
            return sequences, steps

        with patch.object(lm._engine, "generate_multi", observe_multi):
            outputs = meter(prompts, keys, **kwargs)
        for p, key, samples, seed in zip(prompts, keys, outputs, kwargs["seeds"]):
            if key not in selected:
                continue
            tokens, = samples
            if key in details:
                steps, limit, last = details[key]
                caps = {"official_generation_cap": kwargs["max_tokens"], "context": lm.max_seq_len - len(p),
                        "allowance": official.ALLOWANCE - len(p)}
                official.require(limit == min(caps.values()), "native effective cap differs from replay layout")
                termination = _termination(tokens, steps, limit, last, terminal_ids,
                                           [name for name, cap in caps.items() if cap == limit])
                calculator = _observed(calls=events[key])
            else:
                termination = _missing("row_not_entered_native_batched_engine")
                calculator = _missing("row_not_entered_native_batched_engine")
            native[key] = (lm.decode(tokens), termination, calculator, seed, len(p), len(tokens))
        return outputs

    with patch.object(lm, "generate_many", generate):
        outputs = solver.solve_batch([public_view(item) for item in batch])
    return outputs, native


def _meter_match(batch, outputs, lm, rows):
    if len(outputs) != len(batch):
        key = batch[len(outputs)]["id"] if len(outputs) < len(batch) else None
        return None, {"id": key, "fields": {"batch_rows": {"archived": len(batch), "replayed": len(outputs)}}}
    replayed = {}
    for item, raw_output in zip(batch, outputs):
        row = rows[official._key(item)]
        key = item["id"]
        output = "" if raw_output is None else str(raw_output)
        tokens = lm.tokens + lm.tokens_by_key.get(key, 0)
        flops = lm.flops / len(batch) + lm.flops_by_key.get(key, 0.0)
        metered = {name: item[name] for name in ("id", "family", "subset")}
        metered.update(output=output, tokens=tokens, flops=flops, over_allowance=tokens > official.ALLOWANCE)
        fields = {name: {"archived": row[name], "replayed": value} for name, value in metered.items()
                  if row[name] != value}
        if fields:
            return None, {"id": key, "fields": fields}
        replayed[key] = metered
    return replayed, None


def _batch_plan(items, ids, size):
    positions = {item["id"]: i for i, item in enumerate(items)}
    plan = {}
    for key in ids:
        start = positions[key] // size * size
        plan.setdefault(start, set()).add(key)
    return plan


def _replay_batches(lm, solver, items, batch_size, plan, traces, rows, execute_code):
    for start, selected in sorted(plan.items()):
        batch = items[start:start + batch_size]
        ids = [item["id"] for item in batch]
        lm.reset()
        outputs, native = _native_capture(lm, solver, batch, selected)
        replayed, mismatch = _meter_match(batch, outputs, lm, rows)
        if mismatch is not None:
            for key in selected:
                trace = traces[key]
                trace.update(parity="drift", generation_parity="drift", parity_reason="official_batch_drift")
                trace["evidence"].update(
                    batch=_observed(kind="replay_drift", start=start, ids=ids, first_mismatch=mismatch),
                    **{stage: _missing("official_batch_drift") for stage in
                       ("termination", "calculator", "parser", "score", "execution")},
                )
            continue
        official.require(set(native) == selected, "no native MeteredLM trace for every selected item")
        for item in batch:
            key = item["id"]
            if key not in selected:
                continue
            trace = traces[key]
            row = trace["official_row"]
            raw, termination, calculator, seed, prompt_tokens, completion_tokens = native[key]
            evidence = trace["evidence"]
            result = replayed[key]
            trace.update(generation_parity="exact", replayed_generation_row=result)
            evidence.update(termination=termination, calculator=calculator, parser=_parser(item, row, raw),
                            batch=_observed(kind="exact_generation", start=start, ids=ids, seed=seed,
                                            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))
            score, evidence["execution"] = _score(item, result["output"], execute_code)
            if score is None:
                trace.update(parity_reason="code_execution_not_authorized", observed_labels=_labels(evidence))
                evidence["score"] = _missing("code_execution_not_authorized")
                continue
            correct, extracted = score
            result = dict(result, correct=bool(correct) and not result["over_allowance"], extracted=extracted)
            if row != result:
                fields = {name: {"archived": row.get(name), "replayed": result.get(name)}
                          for name in row.keys() | result.keys()
                          if name not in row or name not in result or row[name] != result[name]}
                trace.update(parity="drift", scorer_parity="drift", parity_reason="official_scorer_drift")
                evidence["score"] = _observed(kind="replay_drift", first_mismatch={"id": key, "fields": fields})
                continue
            evidence["score"] = _observed(kind="exact", correct=result["correct"], extracted=extracted,
                                         correct_before_allowance=bool(correct))
            trace.update(replayed_official_row=result, parity="exact", scorer_parity="exact", parity_reason=None,
                         observed_labels=_labels(evidence))


def _replay(binding, items, plan, traces, execute_code):
    import torch

    from nanochat.checkpoint_manager import load_model_spec
    from nanochat.common import compute_cleanup, compute_init
    from nanochat.inference import MeteredLM, load_solver_class
    from scripts.evaluate import OFFICIAL_CONFIG, SOLVER

    launch = binding["launch"]
    layout = launch["layout"]
    official.require(layout == official._official_layout(layout["device_type"], 1),
                     "local runtime does not match the complete official layout")
    ident = launch["checkpoint_id"]
    spec, files = official._official_target(SimpleNamespace(model=ident, checkpoint_id=None, submission=None))
    before = official._snapshot(files)
    official.require(spec == ident and all(before[k]["sha256"] == launch["before"][k]["sha256"]
                                          for k in official._EVAL_ARTIFACT_PINS),
                     "local checkpoint metadata or tokenizer differs from the pinned launch")
    try:
        ddp, rank, _, size, device = compute_init(layout["device_type"])
        official.require(not ddp and rank == 0 and size == 1, "unexpected distributed replay runtime")
        model, tokenizer, _ = load_model_spec(spec, device, phase="eval")
        lm = MeteredLM(model, tokenizer)
        solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
        with torch.inference_mode():
            _replay_batches(lm, solver, items, layout["batch_size"], plan, traces, binding["rows"], execute_code)
    finally:
        compute_cleanup()
    official.require(before == official._snapshot(files), "checkpoint inputs changed during diagnosis replay")


def _diagnose(args):
    official.require(1 <= len(args.target) <= _MAX_TARGETS, f"choose 1 to {_MAX_TARGETS} failed development rows")
    official.require(not args.replay or args.isolated_offline, "native replay requires --isolated-offline")
    official.require(not args.execute_code or args.replay, "code scoring requires --replay and --isolated-offline")
    official.require(not args.replay or not any(k in os.environ for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")),
                     "do not replay inside an existing distributed worker")
    revision = source_revision()
    official.require(official.text(revision), "could not identify diagnosis source revision")
    sources = fixed_source_sha256()
    course_sources = official.check_course_files(official.EVALUATOR_COURSE_PATHS)
    from tasks.eval_suite import load_suite

    panel = official.build_partitions(args.released)[0]["panels"]["development"]
    suite = args.suite.resolve(strict=True)
    official._check_suite(suite, panel)
    directory = args.trace_dir.resolve()
    official.require(not directory.exists() and not directory.is_relative_to(suite)
                     and not directory.is_relative_to(args.released.resolve()),
                     "trace directory must be new and outside suites; do not reuse stale traces")
    if args.output is not None:
        output = args.output.resolve()
        official.require(not output.exists() and not output.is_relative_to(suite)
                         and not output.is_relative_to(args.released.resolve())
                         and not output.is_relative_to(directory),
                         "diagnosis index must be new and separate from suites and traces")
    items = load_suite(str(suite))
    items_by_id = {item["id"]: item for item in items}
    official.require(len(items_by_id) == len(items), "duplicate development item ID")
    inputs = {}
    for path, pin, item_id in args.target:
        path = Path(path).resolve(strict=True)
        if path not in inputs:
            binding = _binding(path, pin, suite, panel, revision, sources, course_sources)
            size = binding["launch"]["layout"]["world_size"]
            expected_order = [official._key(item) for rank in range(min(size, len(items)))
                              for item in items[rank::size]]
            official.require(list(binding["rows"]) == expected_order,
                             "archived output order differs from the recorded suite sharding")
            inputs[path] = (binding, {})
        binding, traces = inputs[path]
        official.require(binding["pins"][path] == pin and item_id not in traces, "duplicate or conflicting diagnosis target")
        row = _target(binding["rows"], item_id)
        item = items_by_id[item_id]
        launch = binding["launch"]
        evidence = {kind: _missing("native_replay_not_requested") for kind in
                    ("parser", "termination", "calculator", "execution", "score", "batch")}
        evidence.update(archived_extraction=_archive(item, row), syntax=_syntax(item, row["extracted"]))
        traces[item_id] = {
            "tool": "diagnosis-trace", "schema_version": 1, "panel": "development", "panel_sha256": panel["panel_sha256"],
            "source_revision": revision, "checkpoint_id": launch["checkpoint_id"],
            "course_revision": official.COURSE_REVISION, "protected_course_sha256": course_sources,
            "editable_model_sha256": launch["editable_model_sha256"],
            "metadata_sha256": launch["metadata_sha256"], "official_launch_sha256": pin,
            "official_summary_sha256": launch["summary_sha256"], "official_rows_sha256": launch["rows_sha256"],
            "layout": launch["layout"], "official_row": row, "replayed_official_row": None,
            "replayed_generation_row": None, "generation_parity": "not_observed", "scorer_parity": "not_observed",
            "parity": "not_observed", "parity_reason": "native_replay_not_requested", "evidence": evidence, "observed_labels": [],
        }
    replay = []
    if args.replay:
        for binding, traces in inputs.values():
            if binding["launch"]["layout"]["world_size"] != 1:
                for trace in traces.values():
                    trace["parity_reason"] = "distributed_native_replay_not_supported"
                    for name in ("parser", "termination", "calculator", "execution", "score", "batch"):
                        trace["evidence"][name] = _missing(trace["parity_reason"])
                continue
            replay.append((binding, _batch_plan(items, traces, binding["launch"]["layout"]["batch_size"]), traces))
        official.require(sum(len(plan) for _, plan, _ in replay) <= _MAX_REPLAY_BATCHES,
                         f"diagnosis is limited to {_MAX_REPLAY_BATCHES} official batches")
        with redirect_stdout(sys.stderr):
            for binding, plan, traces in replay:
                _replay(binding, items, plan, traces, args.execute_code)
    official._check_suite(suite, panel)
    official.require(source_revision() == revision and fixed_source_sha256() == sources,
                     "released sources changed during diagnosis")
    official.require(official.check_course_files(official.EVALUATOR_COURSE_PATHS) == course_sources,
                     "protected course files changed during diagnosis")
    for binding, _ in inputs.values():
        official.require(all(official.sha256(path) == pin for path, pin in binding["pins"].items()),
                         "archived official artifacts changed during diagnosis")
    directory.mkdir(parents=True, exist_ok=False)
    observations = []
    partial = False
    for _, traces in inputs.values():
        for trace in traces.values():
            partial |= args.replay and trace["parity"] != "exact"
            path = directory / f"trace-{len(observations):03}.json"
            with path.open("x", encoding="utf-8") as stream:
                json.dump(trace, stream, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
            observations.append({"trace": str(path), "trace_sha256": official.sha256(path)})
    return official._receipt(args, "diagnose", "bounded_development_failure_diagnosis",
                             status="partial" if partial else "ok", panel="development",
                             panel_sha256=panel["panel_sha256"], source_revision=revision, observations=observations)


def register(subparsers):
    parser = subparsers.add_parser("diagnose", help="inspect or exactly replay pinned failed development rows")
    parser.add_argument("--released", type=Path, default=Path("data/val"))
    parser.add_argument("--suite", type=Path, required=True, help="exact development suite used in the launch")
    parser.add_argument("--trace-dir", type=Path, required=True, help="new directory for pinned item evidence")
    parser.add_argument("--target", nargs=3, action="append", required=True, metavar=("LAUNCH", "SHA256", "ITEM_ID"))
    parser.add_argument("--replay", action="store_true", help="generate the matching native single-rank official batch")
    parser.add_argument("--isolated-offline", action="store_true",
                        help="attest disposable external isolation with no network, host secrets, or writable host mounts")
    parser.add_argument("--execute-code", action="store_true", help="also score selected code via the original executor")
    parser.set_defaults(handler=_diagnose)
