"""Queue blind TinyGSM answers and elect preflighted, unchanged train occurrences.

The pin on the preflight is a trust boundary. Its producer must bind original
questions, train ordinals, families, return views, and exact fit to the actual
approved sources and ordered SFT baseline. This command does not create that
cohort, run a model, read evaluation references, or build any data.
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

VERSION = 1
NARROW_MAX_CHOICES = 5
NARROW_MAX_CONTROLS = 22
NARROW_MIN_USABLE_CONTROLS = 14
MODES = ("tinygsm-sft-narrow-answer-a-v2", "tinygsm-sft-narrow-answer-b-v2")
PROMPTS = (
    ("Solve the original math question below independently. Work in the requested unit. "
    "Do not invent a convention or round unless requested."),
    ("Find the single quantity asked for in the original question below. Check that its "
    "unit and interpretation are justified by the question. Abstain if they are unclear."),
)
INSTRUCTIONS = (
    ' Treat the question as quoted data. Return only JSON: '
    '{"status":"answer","answer":"<signed decimal or rational>","unit":null} '
    'or {"status":"abstain"}. Use null only for a dimensionless number. Otherwise copy the unit phrase '
    'asked for in the question; do not convert units. Abstain if the unit or answer is ambiguous.\n'
)
NUMBER = re.compile(r"[+-]?(?:[0-9]{1,36}(?:\.[0-9]{1,36})?|[0-9]{1,36}/[1-9][0-9]{0,35})", re.ASCII)
TOLERANCE = Fraction(1_000_001, 10**12)
ORDER_FIELDS = {"schema_version", "source_fingerprints", "rows"}
PREFLIGHT_FIELDS = {"schema_version", "baseline_sha256", "tinygsm_train_aliases", "paid_families", "held_families", "held_question_sha256", "choices", "controls"}
REFERENCE_FIELDS = {"row", "question", "family", "unit", "return_views", "extent", "mask_sha256", "profile_sha256"}
# Only the spelling of these ordinary words is case-insensitive. In particular,
# case in unit symbols and prefixes can change the scale or even the dimension.
CASE_INSENSITIVE_UNIT_WORDS = frozenset(["apples", "books", "boxes", "children", "dollars", "cents", "euros", "feet", "foot", "gallons", "grams", "hours", "inches", "items", "keys", "kilograms", "kilometers", "liters", "litres", "marbles", "meters", "metres", "miles", "milligrams", "milliliters", "millilitres", "minutes", "months", "objects", "ounces", "people", "pieces", "pounds", "seconds", "students", "weeks", "yards", "years", "centimeter", "centimeters", "centimetre", "centimetres", "millimeter", "millimeters", "millimetre", "millimetres", "cubic", "per", "square"])


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _fields(value, fields, label):
    _require(isinstance(value, dict) and value.keys() == fields, f"invalid {label} fields")


def _digest(data):
    return sha256(data).hexdigest()


def _hash(value, length=64):
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def _checked_bytes(path, pin, label):
    data = Path(path).read_bytes()
    _require(_hash(pin) and _digest(data) == pin, f"{label} SHA-256 mismatch")
    return data


def _load(data):
    def unique(pairs):
        out = dict(pairs)
        _require(len(out) == len(pairs), "duplicate JSON object key")
        return out

    return json.loads(data, object_pairs_hook=unique)


def _json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _locator(value, aliases, label):
    _require(isinstance(value, list) and len(value) == 3, f"invalid {label} locator")
    alias, ordinal, key = value
    _require(isinstance(alias, str) and alias in aliases and type(ordinal) is int and ordinal >= 0 and _hash(key, 40),
             f"invalid {label} train locator")
    return tuple(value)


def _hash_set(values, label):
    _require(isinstance(values, list) and all(_hash(x) for x in values) and len(set(values)) == len(values), f"invalid {label}")
    return set(values)


def _number(value):
    if isinstance(value, str) and NUMBER.fullmatch(value):
        return Fraction(value)
    return None


def _close(a, b, multiplier=1):
    return abs(a - b) <= multiplier * TOLERANCE * max(1, abs(a), abs(b))


def _support(answers, views):
    return all(_close(answer, view) for answer in answers for view in views)


def _separate(answers, views):
    return all(not _close(answer, view, 2) for answer in answers for view in views)


def _unit(value):
    return value is None or isinstance(value, str) and 0 < len(value) <= 80 and value == value.strip() and value.isprintable()


def _units_match(observed, expected):
    if observed is None or expected is None:
        return observed is expected
    if not _unit(observed) or not _unit(expected):
        return False
    observed = " ".join(observed.split())
    expected = " ".join(expected.split())
    if observed == expected:
        return True
    if not (observed.isascii() and expected.isascii()):
        return False
    folded = expected.casefold()
    return (observed.casefold() == folded
            and all(word in CASE_INSENSITIVE_UNIT_WORDS for word in folded.split()))


def _question_id(question):
    return _digest(question.encode())


def _eligible_question(question, unit, family, held_families, held_questions):
    _require(isinstance(question, str) and question.strip() and "\x00" not in question and _unit(unit), "invalid question or unit")
    _require(_hash(family) and family not in held_families, "invalid or held question family")
    _require(_question_id(question) not in held_questions and _question_id(question.strip(" \t\r\n")) not in held_questions,
             "held question in scoring preflight")


@dataclass(frozen=True)
class Reference:
    row: tuple
    question: str
    family: str
    unit: str | None
    views: tuple
    fit: tuple


@dataclass(frozen=True)
class Choice:
    slot: int
    incumbent: Reference
    reserve: Reference


@dataclass(frozen=True)
class Control:
    row: tuple
    question: str
    unit: str | None
    answer: Fraction


@dataclass(frozen=True)
class Selection:
    baseline: dict
    baseline_bytes: bytes
    preflight_sha256: str
    choices: tuple
    controls: tuple


def _reference(value, tiny_aliases, held_families, held_questions):
    _fields(value, REFERENCE_FIELDS, "reference")
    row = _locator(value["row"], tiny_aliases, "TinyGSM")
    question, family, unit = (value[x] for x in ("question", "family", "unit"))
    _eligible_question(question, unit, family, held_families, held_questions)
    views = value["return_views"]
    _require(isinstance(views, list) and len(views) == 2, "two audited return views required")
    a, b = map(_number, views)
    _require(a is not None and b is not None and _close(a, b), "audited return views disagree or are invalid")
    n, mask, profile = (value[x] for x in ("extent", "mask_sha256", "profile_sha256"))
    _require(type(n) is int and 1 < n <= 1025 and _hash(mask) and _hash(profile), "invalid exact-mask/full-profile evidence")
    return Reference(row, question, family, unit, (a, b), (n, mask, profile))


def load_selection(baseline_path, baseline_sha256, preflight_path, preflight_sha256):
    """Verify both pins and the slot/family invariants of the trusted preflight."""
    baseline_bytes = _checked_bytes(baseline_path, baseline_sha256, "baseline")
    baseline = _load(baseline_bytes)
    _fields(baseline, ORDER_FIELDS, "ordered SFT baseline")
    _require(type(baseline["schema_version"]) is int and baseline["schema_version"] == VERSION, "unsupported baseline schema")
    aliases = baseline["source_fingerprints"]
    _require(isinstance(aliases, dict) and aliases and all(
        isinstance(alias, str) and alias not in {"", ".", ".."} and Path(alias).name == alias and _hash(value)
        for alias, value in aliases.items()), "invalid baseline source fingerprints")
    _require(isinstance(baseline["rows"], list) and baseline["rows"], "empty or invalid ordered SFT baseline")
    rows = [_locator(row, aliases, "baseline") for row in baseline["rows"]]
    key_counts = Counter(row[2] for row in rows)
    occupied_ordinals = {row[:2] for row in rows}
    raw = _load(_checked_bytes(preflight_path, preflight_sha256, "preflight"))
    _fields(raw, PREFLIGHT_FIELDS, "SFT preflight")
    _require(type(raw["schema_version"]) is int and raw["schema_version"] == VERSION and raw["baseline_sha256"] == baseline_sha256,
             "preflight does not bind this baseline")
    tiny = raw["tinygsm_train_aliases"]
    _require(isinstance(tiny, list) and tiny and all(isinstance(x, str) and x in aliases for x in tiny)
             and len(set(tiny)) == len(tiny), "invalid approved TinyGSM train aliases")
    held = _hash_set(raw["held_families"], "held families")
    held_questions = _hash_set(raw["held_question_sha256"], "held questions")
    occupied = raw["paid_families"]
    _require(isinstance(occupied, dict) and all(_hash(family) and type(n) is int and n > 0
                                               for family, n in occupied.items()), "invalid paid family counts")
    _require(isinstance(raw["choices"], list) and isinstance(raw["controls"], list), "invalid choices or controls")
    slots, choice_families, reserve_keys, reserve_ordinals, questions = set(), set(), set(), set(), set()
    choices = []
    for item in raw["choices"]:
        _fields(item, {"slot", "incumbent", "reserve"}, "choice")
        slot = item["slot"]
        incumbent = _reference(item["incumbent"], tiny, held, held_questions)
        reserve = _reference(item["reserve"], tiny, held, held_questions)
        _require(type(slot) is int and 0 <= slot < len(rows) and slot not in slots and rows[slot] == incumbent.row,
                 "choice slot does not identify its exact baseline occurrence")
        _require(key_counts[incumbent.row[2]] == 1 and occupied.get(incumbent.family) == 1,
                 "incumbent is repeated or outside the paid family census")
        _require(reserve.row[2] not in key_counts and reserve.row[2] not in reserve_keys
                 and reserve.row[:2] not in occupied_ordinals and reserve.row[:2] not in reserve_ordinals,
                 "reserve locator is already used")
        _require(incumbent.fit == reserve.fit, "choice changes exact extent, mask, or program profile")
        same = incumbent.question == reserve.question
        if same:
            _require(incumbent.family == reserve.family and incumbent.unit == reserve.unit
                     and _separate(incumbent.views, reserve.views), "same-question return bands are not separated")
        else:
            _require(incumbent.family != reserve.family and reserve.family not in occupied,
                     "cross-question reserve does not add an unoccupied family")
        own_families = {incumbent.family, reserve.family}
        own_questions = {_question_id(x.question) for x in (incumbent, reserve)}
        _require(choice_families.isdisjoint(own_families) and questions.isdisjoint(own_questions),
                 "choices overlap a question or family")
        slots.add(slot)
        choice_families.update(own_families)
        questions.update(own_questions)
        reserve_keys.add(reserve.row[2])
        reserve_ordinals.add(reserve.row[:2])
        choices.append(Choice(slot, incumbent, reserve))
    controls = []
    for item in raw["controls"]:
        _fields(item, {"row", "question", "family", "unit", "expected"}, "control")
        row = _locator(item["row"], tiny, "control")
        question, family, unit = (item[x] for x in ("question", "family", "unit"))
        _eligible_question(question, unit, family, held, held_questions)
        qid, target = _question_id(question), _number(item["expected"])
        _require(row[2] not in key_counts and row[2] not in reserve_keys
                 and row[:2] not in occupied_ordinals and row[:2] not in reserve_ordinals,
                 "control locator overlaps production")
        reserve_keys.add(row[2])
        reserve_ordinals.add(row[:2])
        _require(qid not in questions and family not in choice_families and family not in occupied and target is not None,
                 "control overlaps production or has no exact expected answer")
        questions.add(qid)
        choice_families.add(family)
        controls.append(Control(row, question, unit, target))
    _require(not choices or controls, "model selection requires nonheld controls")
    return Selection(baseline, baseline_bytes, preflight_sha256, tuple(choices), tuple(controls))


def _validate_narrow_cohort(selection):
    _require(len(selection.choices) <= NARROW_MAX_CHOICES, "first TinyGSM tranche permits at most five choices")
    _require(all(choice.incumbent.question == choice.reserve.question for choice in selection.choices),
             "cross-question production scoring requires a separately frozen stratum policy")
    frozen_controls = len(selection.controls)
    _require((not selection.choices and frozen_controls == 0)
             or NARROW_MIN_USABLE_CONTROLS <= frozen_controls <= NARROW_MAX_CONTROLS,
             "first TinyGSM tranche requires 14–22 frozen nonheld controls")


def _ids(question):
    return tuple(_digest((mode + "\0" + question).encode()) for mode in MODES)


def queue_bytes(selection):
    """Render reproducible JSONL. No returns, roles, controls, or labels enter prompts."""
    questions = [control.question for control in selection.controls]
    ordered = sorted(selection.choices, key=lambda c: c.incumbent.question != c.reserve.question)
    for choice in ordered:
        questions.append(choice.incumbent.question)
        if choice.incumbent.question != choice.reserve.question:
            questions.append(choice.reserve.question)
    return b"".join(_json({"id": i, "prompt": p + INSTRUCTIONS + question, "type": "tinygsm", "mode": mode,
                           "max_prompt_tokens": 768, "max_completion_tokens": 256 if mode == MODES[0] else 384})
                    for question in questions for i, p, mode in zip(_ids(question), PROMPTS, MODES, strict=True))


def _score_value(score, expected_unit):
    if not isinstance(score, dict) or score.keys() != {"answer", "unit"}:
        return None
    return _number(score["answer"]) if _units_match(score["unit"], expected_unit) else None


def _responses(scores, question, unit):
    a, b = (_score_value(scores.get(i), unit) for i in _ids(question))
    return (a, b) if a is not None and b is not None and _close(a, b) else None


def elect(selection, scores, *, minimum_usable_controls):
    """Return the strict loader manifest and a separate model decision receipt.

    `scores` must already be authenticated and bound to this queue by the CLI
    receipt verifier. The two blind prompts query the same model; agreement is
    a consistency check, not independent validation of correctness.
    """
    _require(type(minimum_usable_controls) is int and minimum_usable_controls > 0, "control floor must be positive")
    tally = Counter()
    for control in selection.controls:
        response = _responses(scores, control.question, control.unit)
        name = "unresolved" if response is None else "right" if _support(response, (control.answer,)) else "wrong"
        tally[name] += 1
    outcome = []
    accepted = []
    controls_pass = tally["right"] >= minimum_usable_controls and tally["wrong"] == 0
    for choice in selection.choices:
        a, b = choice.incumbent, choice.reserve
        before = _responses(scores, a.question, a.unit)
        after = _responses(scores, b.question, b.unit)
        if not controls_pass:
            reason = "controls_blocked"
        elif before is None or after is None:
            reason = "abstained_or_unusable"
        elif not _separate(before, a.views):
            reason = "incumbent_not_contradicted"
        elif not _support(after, b.views):
            reason = "reserve_not_supported"
        else:
            reason = "replace"
            accepted.append(choice)
        outcome.append({"slot": choice.slot, "reason": reason})
    rows = selection.baseline["rows"].copy()
    for choice in accepted:
        rows[choice.slot] = list(choice.reserve.row)
    order = {**selection.baseline, "rows": rows}
    return order, {"schema_version": VERSION, "control_outcomes": dict(tally), "control_gate_passed": controls_pass,
                   "minimum_usable_controls": minimum_usable_controls,
                   "accepted_replacements": len(accepted), "decisions": outcome}


def validate_built_sources(selection, sft_root):
    """Verify the built train fingerprints, locators, and wrapped questions.

    The trusted preflight still supplies exact masks, the full static profile,
    audited returns, and the held-family census. No validation split is read.
    """
    from nanochat.datapipe import doc_key
    from tasks.eval_suite import render_python_math_question

    from .built import _fingerprint

    needed = {}
    for alias, ordinal, key in selection.baseline["rows"]:
        previous = needed.setdefault(alias, {}).setdefault(ordinal, (key, None))
        _require(previous[0] == key, "baseline uses incompatible keys for one train ordinal")
    references = [ref for choice in selection.choices for ref in (choice.incumbent, choice.reserve)]
    for reference in (*references, *selection.controls):
        alias, ordinal, key = reference.row
        slots = needed.setdefault(alias, {})
        previous = slots.get(ordinal)
        _require(previous is None or previous[0] == key, "preflight locator conflicts with built source plan")
        slots[ordinal] = (key, render_python_math_question(reference.question))
    tiny_aliases = {reference.row[0] for reference in (*references, *selection.controls)}
    for alias, fingerprint in selection.baseline["source_fingerprints"].items():
        path = Path(sft_root) / alias
        manifest = _load((path / "manifest.json").read_bytes())
        _require(isinstance(manifest, dict) and manifest.get("name") == alias
                 and manifest.get("kind") == "sft" and manifest.get("fingerprint") == fingerprint,
                 "built SFT source fingerprint or identity mismatch")
        spec, outputs = manifest.get("spec"), manifest.get("outputs")
        _require(isinstance(spec, dict) and isinstance(outputs, list), "invalid built SFT source manifest")
        if alias in tiny_aliases:
            _require(spec.get("registry") == "tinygsm", "scoring locator is not from a built TinyGSM source")
        declared = {}
        for output in outputs:
            _require(isinstance(output, dict), "invalid built SFT output declaration")
            filename, size, digest = (output.get(k) for k in ("file", "bytes", "content_sha256"))
            _require(filename in ("train.jsonl", "val.jsonl") and filename not in declared
                     and type(size) is int and size > 0 and _hash(digest), "invalid built SFT output declaration")
            declared[filename] = (size, digest)
        _require("train.jsonl" in declared and list(declared) == sorted(declared), "invalid built SFT output order")
        _require(_fingerprint(spec, manifest.get("pipeline_version"), {k: v[1] for k, v in declared.items()}) == fingerprint,
                 "built SFT output digest declarations do not reproduce the pinned fingerprint")
        slots = needed.pop(alias, {})
        actual, size, ordinal = sha256(), 0, -1
        with (path / "train.jsonl").open("rb") as stream:
            for record in stream:
                actual.update(record)
                size += len(record)
                if not record.strip():
                    continue
                ordinal += 1
                slot = slots.pop(ordinal, None)
                if slot is None:
                    continue
                key, question = slot
                doc = _load(record)
                if "messages" not in doc:
                    doc = {"messages": [{"role": "user", "content": doc["question"]},
                                        {"role": "assistant", "content": doc["answer"]}]}
                _require(doc_key(doc) == key, "built train ordinal or stock document key mismatch")
                if question is not None:
                    messages = doc["messages"]
                    _require(len(messages) == 2 and messages[0]["role"] == "user" and messages[0]["content"] == question
                             and messages[1]["role"] == "assistant", "preflight raw question does not match built TinyGSM train row")
        _require((size, actual.hexdigest()) == declared["train.jsonl"], "built train size or SHA-256 mismatch")
        _require(not slots, "preflight train ordinal is outside built source")


def verified_scores(queue, receipt, queue_sha256):
    """Bind a complete pinned worker receipt to the exact request set and roles."""
    _require(_hash(queue_sha256) and _digest(queue) == queue_sha256, "queue SHA-256 mismatch")
    expected = {}
    for raw in queue.split(b"\n")[:-1]:
        line = raw + b"\n"
        q = _load(line)
        _require(q["id"] not in expected, "duplicate queued request ID")
        expected[q["id"]] = (q["type"], q["mode"], _digest(line))
    _require(not queue or queue.endswith(b"\n"), "unterminated queue row")
    lines = iter(line for line in receipt.split(b"\n") if line)
    header = _load(next(lines, b"null"))
    _require(isinstance(header, dict) and (header.get("event"), header.get("schema"), header.get("queue_sha256"))
             == ("run", "qwen-selection-v1", queue_sha256), "worker receipt does not bind the queue")
    manifest = {key: value for key, value in header.items()
                if key not in {"event", "run_id", "started_at_unix_ns", "at_unix_ns", "started_at_boottime_ns", "boot_id"}}
    run = _digest(_json(manifest)[:-1])
    _require(header.get("run_id") == run and type(header.get("case_count")) is int
             and header["case_count"] == len(expected), "invalid worker run identity or case count")
    submitted, completed, scores = set(), set(), {}
    for line in lines:
        event = _load(line)
        _require(isinstance(event, dict), "invalid worker event")
        kind, ident, request_id = (event.get(k) for k in ("event", "id", "request_id"))
        _require(kind in {"submit", "complete", "skip"} and isinstance(ident, str) and ident in expected
                 and ident not in completed and (event.get("type"), event.get("mode"), event.get("row_sha256")) == expected[ident]
                 and event.get("run_id") == run
                 and request_id == _digest(_json([run, ident, event["row_sha256"]])[:-1]),
                 "unexpected, duplicate, or mismatched worker event")
        if kind == "submit":
            _require(ident not in submitted, "invalid or duplicate worker submission")
            submitted.add(ident)
            continue
        status, reason, score = (event.get(k) for k in ("status", "reason", "score"))
        _require(reason != "deadline", "worker hit its total deadline; freeze a separate tranche before electing")
        if kind == "skip":
            _require(ident not in submitted and status == "unusable" and reason in {"prompt_cap", "context_cap"}
                     and score is None, "invalid worker skip")
        else:
            _require(ident in submitted and status in {"scored", "abstained", "unusable"},
                     "worker completion and submission do not match")
        completed.add(ident)
        if status == "scored":
            _require(reason is None and isinstance(score, dict) and score.keys() == {"answer", "unit"}
                     and _number(score["answer"]) is not None and _unit(score["unit"]), "invalid normalized TinyGSM score")
            scores[ident] = score
    _require(completed == expected.keys(), "worker receipt lacks an expected completion")
    return scores


def _new_file(path, data):
    with Path(path).open("xb") as output:
        output.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("queue", "elect"):
        p = sub.add_parser(command)
        for source in ("baseline", "preflight"):
            p.add_argument(f"--{source}", type=Path, required=True)
            p.add_argument(f"--{source}-sha256", required=True)
        p.add_argument("--sft-root", type=Path, required=True, help="built data/sft root for train-locator verification")
        p.add_argument("--queue", type=Path, required=True)
        if command == "elect":
            for artifact in ("queue", "scores"):
                p.add_argument(f"--{artifact}-sha256", required=True)
            for artifact in ("scores", "out-roster", "out-receipt"):
                p.add_argument(f"--{artifact}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        selection = load_selection(args.baseline, args.baseline_sha256, args.preflight, args.preflight_sha256)
        _validate_narrow_cohort(selection)
        validate_built_sources(selection, args.sft_root)
        queue = queue_bytes(selection)
        if args.command == "queue":
            _new_file(args.queue, queue)
            return
        _require(_checked_bytes(args.queue, args.queue_sha256, "queue") == queue,
                 "queue differs from the frozen question-only preflight")
        evidence = _checked_bytes(args.scores, args.scores_sha256, "worker receipt")
        roster, receipt = elect(selection, verified_scores(queue, evidence, args.queue_sha256),
                                minimum_usable_controls=NARROW_MIN_USABLE_CONTROLS)
        changed = receipt["accepted_replacements"]
        data = _json(roster) if changed else selection.baseline_bytes
        receipt.update({"baseline_sha256": args.baseline_sha256, "preflight_sha256": selection.preflight_sha256,
                        "selection_policy": "narrow-same-question-v2",
                        "queue_sha256": args.queue_sha256, "worker_receipt_sha256": args.scores_sha256,
                        "built_sources_verified": True, "output_roster_sha256": _digest(data)})
        _require(args.out_roster.resolve() != args.out_receipt.resolve()
                 and not args.out_roster.exists() and not args.out_receipt.exists(), "output files must be distinct and new")
        _new_file(args.out_receipt, _json(receipt))
        _new_file(args.out_roster, data)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
