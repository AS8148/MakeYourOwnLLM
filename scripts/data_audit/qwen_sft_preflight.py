"""Produce pending TinyGSM election input from already-built reviewed originals.

The SHA-pinned proposal v1 has `choices` (each `slot`, `incumbent_unit`,
`reserve` locator and `reserve_unit`) and `controls` (train locators). A locator
is [reviewed alias, native train ordinal, stock document key]. Choice units are
answer-blind review inputs, not inferred from the original solution. A control
has no supplied answer or unit: its question must pass a corroborated native
binder. Use independently frozen, labeled hold files with `layout`,
`held_exact_prompt` and `held_families` (the fitted layout format).
Choice questions must also have a representable numerical answer: an
unstated approximation to pi is not evidence against another approximation.

The command builds nothing, interprets only bounded recognized ASTs (never
executes an original), and opens no official evaluation rows. Both outputs are
private audit artifacts; give the scoring worker only the election's queue.
"""

import argparse
import ast
import math
import os
import pickle
import re
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from scripts.data_v1_filters import (
    _MBPP_TEST_MARKER,
    _PYTHON_MATH_PREFIX,
    _STAFF_EXCLUDE_FILE,
    _tiny_entry,
    problem_family,
    sft_partition,
)
from scripts.diagnostics.decision import _pinned_bytes
from scripts.diagnostics.release import focused_lock_sha256
from scripts.sft_selected_roster import _read_roster
from tasks.eval_suite import extract_program, render_python_math_question
from tasks.tinygsm import TinyGSM

from . import qwen_sft_selection as election
from . import reviewed_sft_tiny_semantics as semantics
from .built import _fingerprint
from .reviewed_sft import tinygsm_reason
from .reviewed_sft_tiny_age import prompt_proof as age_proof
from .reviewed_sft_tiny_fusion import _RATIO, _RECIPE_ASK, _RECIPE_CONDITIONAL
from .reviewed_sft_tiny_fusion import _normalize as _fusion_question
from .reviewed_sft_tiny_named import _ASK as _NAMED_ASK
from .reviewed_sft_tiny_rectangle import (
    _QUERY as _RECTANGLE_ASK,
)
from .reviewed_sft_tiny_rectangle import (
    _SEPARATORS as _RECTANGLE_CLAUSES,
)
from .reviewed_sft_tiny_rectangle import (
    _normalize as _rectangle_question,
)
from .reviewed_sft_tiny_returns import finite_concordant
from .sft_holdout import _alias_file, _manifest, _rows, _stable_file
from .tinygsm_other_geometry import PiMultiple, geometry_claim
from .tinygsm_other_rounding import rounding_request
from .tinygsm_static_other import NumericReturn, extended_numeric_return

ROOT = Path(__file__).resolve().parents[2]
CONTEXT = 1024
PY_OPEN, PY_CLOSE = "```python\n", "\n```"
PROFILE_NODES = (
    ast.cmpop, ast.If, ast.IfExp, ast.For, ast.While, ast.comprehension,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Try, ast.With,
    ast.Match, ast.AsyncFor, ast.Await, ast.Yield, ast.YieldFrom, ast.Subscript,
    ast.List, ast.Set, ast.Dict, ast.Tuple, ast.Lambda,
)
LOCAL_CALLS = frozenset(["abs", "sum", "min", "max", "round", "range", "int", "float", "len", "divmod", "pow", "sorted", "enumerate", "zip", "list", "tuple"])
ATTRIBUTE_CALLS = frozenset(["ceil", "floor", "sqrt", "log", "factorial", "gcd", "prod", "append", "count"])

_PI = r"(?:\bpi\b|π)"
_ROUND_SHAPES = (
    r"circles?|circular(?: [a-z]+)?|semi[- ]?circles?|dis[ck]s?|pizzas?|annul(?:us|i)|ellipses?|elliptical|"
    r"cylinders?|cylindrical(?: [a-z]+)?|cones?|conical|spheres?|spherical|hemispheres?|torus"
)
_ROUND_FIGURE = re.compile(rf"\b(?:{_ROUND_SHAPES})\b", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"\b(?:what (?:is|are|would be|will be)|how (?:many|much|long|far))\b|"
    r"(?:^|(?<=[.,;?!])\s+)\b(?:find|calculate|compute|determine|"
    r"express(?!\s+(?:(?:the|your) )?(?:answer|result)\b))\b", re.IGNORECASE,
)
_CURVED_QUANTITY = re.compile(
    r"\b(?:circumferences?|areas?|perimeters?|volumes?|arc length|length of (?:the |an? )?arc|"
    r"distance around|length (?:of|around) (?:the |its )?(?:rim|curved edge|boundary)|"
    r"(?:square|cubic) (?:centi(?:metres?|meters?)|metres?|meters?|inches|feet|yards|units))\b", re.IGNORECASE,
)
_CIRCUMFERENCE = re.compile(r"\b(?:circumferences?|arc length)\b", re.IGNORECASE)
_PI_FACT = re.compile(
    rf"\b(?:circumferences?|arc length)\b|\b(?:area|perimeter|volume) of "
    rf"(?:(?:a|an|the|its) )?(?:{_ROUND_SHAPES})\b|\b(?:{_ROUND_SHAPES})(?:'s | (?:has|with) "
    rf"(?:(?:a|an|the) )?)(?:area|perimeter|volume)\b", re.IGNORECASE,
)
_POLYGON = r"(?:square|rectangle|triangle|polygon|cube|box|rectangular prism)"
_POLYGON_QUERY = re.compile(
    rf"\s*(?:(?:the|its|total|exact|surface) )*(?:"
    rf"(?:(?:area|perimeter|circumference|volume) of|distance around) (?:the|a|this) {_POLYGON}|"
    rf"{_POLYGON}(?:'s|’s) (?:area|perimeter|volume))"
    r"(?: in (?:square |cubic )?[a-z]+)?\s*[?.]?", re.IGNORECASE,
)
_IN_PI = re.compile(
    rf"\b(?:in terms of|as a multiple of|as an? (?:exact )?expression (?:involving|containing|with))\s+{_PI}|"
    rf"\b(?:leave|keep|retain)\s+{_PI}\s+in (?:your|the) answer\b", re.IGNORECASE,
)
_PI_NUMBER = r"(?:[0-9]{1,7}/[1-9][0-9]{0,6}|[0-9]{1,7}(?:\.[0-9]{1,12})?)"
_PI_BINDING = (
    rf"(?:{_PI}\s*(?:=|≈|equals|as|is(?: approximately)?|to be)\s*(?P<value>{_PI_NUMBER})|"
    rf"(?P<substitute>{_PI_NUMBER})\s+(?:for|as(?: the value of)?)\s+{_PI})"
)
_PI_CONVENTION = re.compile(
    rf"(?:\b(?:use|using|take|assuming|assume(?: that)?|let|with|if)\s+|(?:^|(?<=[.?!;(]))\s*)"
    rf"{_PI_BINDING}(?=(?:\s*[.?!;)](?:\s|$|[?.])|,?\s+(?:what|how|find|calculate|compute|determine)\b|\s*$))",
    re.IGNORECASE,
)
_PI_ALTERNATIVES = re.compile(rf"{_PI_BINDING}\s*(?:or\b|,\s*(?:or\b|{_PI_NUMBER}))", re.IGNORECASE)
_ROUND_PRECISION = re.compile(
    r"(?:[.?!]\s+(?:round(?: (?:the|your) (?:answer|result))?|(?:give|report|express) "
    r"(?:the|your) (?:answer|result))\s+|,\s*(?:round(?:ed)? )?|\b(?:answer|result) (?:rounded )?)to "
    r"(?:(?:the )?nearest (?:whole number|integer|tenth|hundredth|thousandth|ten|hundred|thousand)|"
    r"(?:[0-9]{1,2}|one|two|three|four|five|six|seven|eight|nine|ten) "
    r"(?:decimal places?|significant (?:digits?|figures?)))"
    r"(?=\s*[.?!]?\s*$)", re.IGNORECASE,
)
_ROUND_WITHOUT_PRECISION = re.compile(
    r"\b(?:round(?:ed)?(?: off)? (?:the |your )?(?:answer|result)|round(?:ed)? to|to (?:the )?nearest)\b|"
    r"[.?!]\s+round(?:\s+off)?[.!]?\s*$", re.IGNORECASE,
)

_require, _hash, _digest = election._require, election._hash, election._digest


def _held(sources):
    questions, families, pins = set(), set(), {}
    for label, path, pin in sources:
        _require(bool(label) and label not in pins, "missing or duplicate held layout label")
        layout = election._load(election._checked_bytes(path, pin, "held layout"))
        _require(isinstance(layout, dict) and layout.get("layout") == label, "held layout label mismatch")
        q = election._hash_set(layout.get("held_exact_prompt"), "layout held questions")
        f = election._hash_set(layout.get("held_families"), "layout held families")
        _require(bool(q) and bool(f), "labeled held layout has no question or family evidence")
        questions.update(q)
        families.update(f)
        pins[label] = pin
    _require(bool(pins), "at least one precommitted labeled held layout is required")
    return questions, families, pins


def _proposal(value, rows, tiny):
    election._fields(value, {"schema_version", "choices", "controls"}, "proposal")
    _require(type(value["schema_version"]) is int and value["schema_version"] == election.VERSION,
             "unsupported proposal schema")
    _require(isinstance(value["choices"], list) and isinstance(value["controls"], list), "invalid proposal lists")
    choices, slots = [], set()
    for item in value["choices"]:
        election._fields(item, {"slot", "incumbent_unit", "reserve", "reserve_unit"}, "proposed choice")
        slot = item["slot"]
        _require(type(slot) is int and 0 <= slot < len(rows) and slot not in slots, "invalid or duplicate proposed slot")
        incumbent = rows[slot]
        _require(incumbent[0] in tiny, "proposed incumbent is not from a reviewed TinyGSM alias")
        reserve = election._locator(item["reserve"], tiny, "proposed reserve")
        units = item["incumbent_unit"], item["reserve_unit"]
        _require(all(election._unit(unit) for unit in units), "invalid proposed unit")
        choices.append((slot, incumbent, reserve, units))
        slots.add(slot)
    controls = [election._locator(item, tiny, "proposed control") for item in value["controls"]]
    return choices, controls


def _family(question):
    return _digest(problem_family(question).encode())


def _prompts(doc):
    return (message["content"] for message in doc["messages"] if message["role"] == "user")


def _needed_train(root, counts, files, wanted):
    """Same physical row order as the verified holdout reader; decode sought rows only."""
    name = "train.jsonl"
    path = root / name
    h, size, rows = sha256(), 0, 0
    with _alias_file(path) as stream:
        for ordinal, raw in enumerate(stream):
            _require(raw.endswith(b"\n") and bool(raw.strip()), f"invalid physical line: {path}:{ordinal}")
            h.update(raw)
            size += len(raw)
            rows += 1
            if ordinal in wanted:
                yield ordinal, election._load(raw)
    declaration = files[name]
    _require((rows, size, h.hexdigest()) == (counts["train"], declaration["bytes"], declaration["content_sha256"]),
             f"built train row count, size or SHA-256 mismatch: {path}")


def _native(base, specs, pins, rows, candidates, held_questions, held_families):
    paid = Counter(rows)
    wanted = defaultdict(dict)
    for alias, ordinal, key in chain(paid, candidates):
        _require(wanted[alias].setdefault(ordinal, key) == key,
                 f"incompatible stock document keys for {alias} train ordinal {ordinal}")
    docs, sources, val_keys, paid_families = {}, {}, set(), Counter()
    for alias, pin in pins.items():
        root, counts, files, source = _manifest(base, "sft", alias, specs[alias], pin)
        _require("train.jsonl" in files and list(files) == sorted(files) and all(
            _hash(entry["content_sha256"]) and type(entry["bytes"]) is int and entry["bytes"] > 0
            for entry in files.values()), f"invalid reviewed output declarations for {alias}")
        _require(_fingerprint(specs[alias], PIPELINE_VERSION, {name: entry["content_sha256"] for name, entry in files.items()}) == pin,
                 f"wrong official pipeline version for {alias}")
        observed = {}
        for _, _, doc in _rows(root, counts, files, "val", observed):
            val_keys.add(doc_key(doc))
            for prompt in _prompts(doc):
                question = prompt.removeprefix(_PYTHON_MATH_PREFIX).partition(_MBPP_TEST_MARKER)[0]
                held_questions.add(_digest(question.strip(" \t\r\n").encode()))
                held_questions.add(_digest(question.strip().encode()))
                held_families.add(_family(prompt))
        ordinals = wanted.get(alias, {})
        missing = len(ordinals)
        for ordinal, doc in _needed_train(root, counts, files, ordinals):
            key = ordinals[ordinal]
            row = (alias, ordinal, key)
            _require(doc_key(doc) == key, f"built train ordinal or stock document key mismatch: {alias}:{ordinal}")
            partition = sft_partition(doc)
            _require(partition == "train", f"{partition} original is not eligible train: {alias}:{ordinal}")
            if count := paid[row]:
                for family in {_family(prompt) for prompt in _prompts(doc)}:
                    paid_families[family] += count
            if row in candidates:
                docs[row] = doc
            missing -= 1
        _require(not missing, f"requested train ordinal is outside native {alias}")
        sources[alias] = {"fingerprint": pin, "manifest_sha256": source["manifest_sha256"],
                          "train_sha256": files["train.jsonl"]["content_sha256"], "val_sha256": observed["val"]["sha256"]}
    _require(bool(val_keys), "no pinned native fitted validation guards")
    _require(not val_keys.intersection(row[2] for row in paid), "paid roster contains a native fitted validation document")
    _require(not val_keys.intersection(row[2] for row in candidates), "proposal contains a native fitted validation document")
    return docs, paid_families, sources


def _tiny_turns(doc):
    messages = doc["messages"]
    _require(len(messages) == 2 and messages[0]["role"] == "user" and messages[1]["role"] == "assistant",
             "not a native TinyGSM question/response pair")
    prompt, response = (message["content"] for message in messages)
    _require(isinstance(prompt, str) and prompt.startswith(_PYTHON_MATH_PREFIX) and isinstance(response, str),
             "wrong native TinyGSM wrapper")
    question = prompt[len(_PYTHON_MATH_PREFIX):]
    _require(bool(question) and render_python_math_question(question) == prompt, "noncanonical native TinyGSM question")
    return question, response


def _publisher_join(path, pin, docs):
    """Prove exact stock formatting from the locked publisher train shard, by bounded batches."""
    import pyarrow.parquet as pq

    wanted = defaultdict(dict)
    for row, doc in docs.items():
        question, response = _tiny_turns(doc)
        wanted[question].setdefault(response, []).append(row)
    provenance = {}
    if not wanted:
        return provenance
    task = TinyGSM.__new__(TinyGSM)  # Only the official formatter; no constructor/download.
    with _stable_file(path) as stream:
        digest = sha256()
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
        _require(digest.hexdigest() == pin, "official TinyGSM train shard SHA-256 mismatch")
        stream.seek(0)
        with pq.ParquetFile(stream, pre_buffer=False) as parquet:
            offset = 0
            for batch in parquet.iter_batches(columns=["question", "code"], batch_size=4096):
                task.table = batch
                for i, original_question in enumerate(batch["question"].to_pylist()):
                    question = original_question.strip()
                    responses = wanted.get(question)
                    if not responses:
                        continue
                    original = task.get_example(i)
                    response = original["messages"][1]["content"]
                    hits = responses.pop(response, ())
                    for row in hits:
                        _require(original == docs[row], "built TinyGSM row is not the exact stock publisher original")
                        provenance[row] = (offset + i, original_question)
                    if not responses:
                        del wanted[question]
                if not wanted:
                    break
                offset += len(batch)
    _require(not wanted, "built TinyGSM proposal does not exactly join the pinned publisher train shard")
    return provenance


def _profile(fn):
    """Full measured profile: statement bin and counted operators, constructs and call classes."""
    counts, statements = Counter(), 0
    for node in ast.walk(fn):
        statements += isinstance(node, ast.stmt)
        if isinstance(node, (ast.BinOp, ast.BoolOp, ast.UnaryOp)):
            counts[type(node.op).__name__] += 1
        elif isinstance(node, PROFILE_NODES):
            counts[type(node).__name__] += 1
        elif isinstance(node, ast.Call):
            target = node.func
            kind = (target.id if isinstance(target, ast.Name) and target.id in LOCAL_CALLS else
                    target.attr if isinstance(target, ast.Attribute) and target.attr in ATTRIBUTE_CALLS else "other")
            counts[f"call:{kind}"] += 1
    return _digest(election._json([statements // 2, sorted(counts.items())]))


def _return_evidence(response):
    _require(response.startswith(PY_OPEN) and response.endswith(PY_CLOSE) and len(response) <= 4096,
             "outside bounded closed reference fence")
    source = response[len(PY_OPEN):-len(PY_CLOSE)]
    entry = _tiny_entry(response)
    _require(entry is not None and entry[0] == source + "\n" and extract_program(response) == source,
             "no exact numeric solution entry in original response")
    _, standalone, fn = entry
    runtime = finite_concordant(source, fn, standalone)
    exact = extended_numeric_return(response)
    _require(type(runtime) in (int, float) and isinstance(exact, NumericReturn)
             and type(exact.actual) is type(runtime) and exact.actual == runtime,
             "no independently concordant bounded numeric return")
    views = [str(Fraction(runtime)), str(exact.ideal)]
    _require(all(election._number(view) is not None for view in views), "return view outside election numeric bounds")
    _require(math.isclose(runtime, float(exact.ideal), rel_tol=1e-10, abs_tol=1e-8),
             "Python and exact rational return views disagree")
    return views, _profile(fn)


def _unbound_pi_comparison(question):
    """A veto for scoring a pi-dependent ask, not a raw-source selection rule."""
    text = " ".join(question.split()).removeprefix("Student: ")
    has_round_figure = _ROUND_FIGURE.search(text)
    if not (has_round_figure or _CIRCUMFERENCE.search(text) or _IN_PI.search(text)):
        return False
    body, places = rounding_request(text)
    start = None
    for match in _QUESTION_START.finditer(body):
        start = match
    if start is None:
        return False
    if _IN_PI.search(text, start.start()):
        return True

    ask = body[start.end():].split("?", 1)[0]
    model = geometry_claim(body)
    target = model[1] if model else None
    if not isinstance(target, PiMultiple):
        curved = _CIRCUMFERENCE.search(ask)
        inverse = re.search(r"\b(?:radius|diameter)\b", ask) and _PI_FACT.search(body)
        curved_shape = has_round_figure and _CURVED_QUANTITY.search(ask)
        if not (curved or inverse or curved_shape) or _POLYGON_QUERY.fullmatch(ask):
            return False

    rounded = places is not None or bool(_ROUND_PRECISION.search(text, start.start()))
    if not rounded and _ROUND_WITHOUT_PRECISION.search(text, start.start()):
        return True
    if _PI_ALTERNATIVES.search(text):
        return True
    values = {Fraction(m["value"] or m["substitute"]) for m in _PI_CONVENTION.finditer(text)}
    if values:
        return len(values) != 1 or next(iter(values)) <= 0
    # Independently certified finite models and explicit output rounding
    # are representable without guessing a decimal approximation of pi.
    return not (isinstance(target, Fraction) or rounded)


def _reference(case, doc, response, tokenizer):
    ids, mask = tokenizer.render_conversation(doc, max_tokens=None)
    n, assistant = len(ids), sum(mask)
    _require(1 < n <= CONTEXT + 1 and 0 < assistant < n and len(mask) == n
             and mask == [0] * (n - assistant) + [1] * assistant
             and ids[-1] == tokenizer.encode_special("<|assistant_end|>"),
             "reference does not have complete native 1024-context assistant fit")
    views, profile = _return_evidence(response)
    return {**case, "return_views": views, "extent": n,
            "mask_sha256": _digest(bytes(mask[1:])), "profile_sha256": profile}


def _control(question):
    """Derive a target from corroborated closed question proofs, never from the response."""
    proofs = []
    if (proof := semantics.prompt_proof(question)) and proof.reached:
        if proof.family == "daily_reading_duration":
            proofs.append((proof.expected, "days", proof.family))
        elif proof.family == "known_part_ratio":
            unit = _RATIO.fullmatch(_fusion_question(question))["asked"]
            proofs.append((proof.expected, unit, proof.family))
        elif proof.family == "closed_recipe_yield":
            request = _fusion_question(question).partition(". ")[2]
            match = _RECIPE_ASK.fullmatch(request) or _RECIPE_CONDITIONAL.fullmatch(request)
            proofs.append((proof.expected, match["unit"], proof.family))
    if (proof := semantics.rectangle_proof(question)) and proof.explicit_query_unit and semantics.corroborates(question, proof):
        query = _RECTANGLE_CLAUSES.split(_rectangle_question(question))[-1]
        unit = _RECTANGLE_ASK.fullmatch(query)[5]
        if " ".join(question.split())[:-1].endswith(" in " + unit):
            proofs.append((proof.expected, unit, proof.family))
    for binder, scope in ((semantics.publisher_consecutive, "consecutive_endpoint"),
                          (semantics.narrow_parity, "explicit_parity_endpoint")):
        if (expected := binder(question)) is not None:
            proofs.append((expected, None, scope))
    if semantics._FRAME.match(question) and (proof := semantics.adoption_prompt_proof(question)):
        unit = _NAMED_ASK.fullmatch(" ".join(semantics._FRAME.sub("", question).split()))[3]
        proofs.append((proof.expected, unit, "named_count_total"))
    if (proof := age_proof(question)) and proof.reached:
        proofs.append((proof.expected, "years", "named_age"))
    _require(bool(proofs) and len({result[:2] for result in proofs}) == 1,
             "control has no unique corroborated native closed answer and unit")
    expected, unit, _ = proofs[0]
    return str(expected), unit, sorted({result[2] for result in proofs})


def _assemble(base, specs, shard, shard_pin, tokenizer, pins, rows, proposal, held_sources, baseline_pin):
    _require(all(alias.startswith("reviewed_") and alias in specs for alias in pins),
             "baseline requires official reviewed_ aliases from the reviewed SFT config")
    tiny = sorted(alias for alias in pins if specs[alias]["registry"] == "tinygsm")
    _require(bool(tiny), "baseline declares no reviewed TinyGSM alias")
    choices, controls = _proposal(proposal, rows, tiny)
    candidates = {row for _, incumbent, reserve, _ in choices for row in (incumbent, reserve)} | set(controls)
    questions, families, held_pins = _held(held_sources)
    docs, paid_families, built = _native(base, specs, pins, rows, candidates, questions, families)
    provenance = _publisher_join(shard, shard_pin, docs)

    def material(row, unit):
        doc = docs[row]
        question, response = _tiny_turns(doc)
        family = _family(question)
        election._eligible_question(question, unit, family, families, questions)
        physical, raw_question = provenance[row]
        if raw_question != question:
            election._eligible_question(raw_question, unit, family, families, questions)
        reason = tinygsm_reason(doc, {"question": raw_question})
        _require(reason is None, f"reviewed TinyGSM veto at {row[0]}:{row[1]}: {reason}")
        return {"row": list(row), "question": question, "family": family, "unit": unit}, doc, response, physical

    def reference(row, unit):
        case, doc, response, _ = material(row, unit)
        _require(not _unbound_pi_comparison(case["question"]),
                 "TinyGSM choice requires an unbound pi approximation or an unsupported exact pi answer")
        return _reference(case, doc, response, tokenizer)

    refs = [{"slot": slot, "incumbent": reference(inc, units[0]), "reserve": reference(res, units[1])}
            for slot, inc, res, units in choices]
    closed, scopes = [], {}
    for row in controls:
        case, _, _, physical = material(row, None)
        expected, unit, scope = _control(case["question"])
        closed.append({**case, "unit": unit, "expected": expected})
        scopes[str(physical)] = scope
    preflight = {"schema_version": election.VERSION, "baseline_sha256": baseline_pin, "tinygsm_train_aliases": tiny,
                 "paid_families": dict(paid_families), "held_families": sorted(families),
                 "held_question_sha256": sorted(questions), "choices": refs, "controls": closed}
    receipt = {"held_layout_sha256": held_pins, "sources": built, "publisher_tinygsm_train_sha256": shard_pin,
               "publisher_joins": [[*row, provenance[row][0]] for row in sorted(provenance)], "control_scopes": scopes}
    return preflight, receipt


def build(base, baseline, baseline_sha256, proposals, proposals_sha256, held_sources):
    """Return verified election and SHA-bound audit receipt bytes, without writing either."""
    from nanochat.tokenizer import RustBPETokenizer

    pins, rows = _read_roster(baseline, baseline_sha256)
    rows = [election._locator(row, pins, "baseline") for row in rows]
    proposal = election._load(election._checked_bytes(proposals, proposals_sha256, "proposals"))
    config = (ROOT / "configs/data/reviewed_sft.json").read_bytes()
    seal_sha256 = focused_lock_sha256()
    lock = election._load(election._checked_bytes(ROOT / "configs/data/focused.lock.json", seal_sha256, "official source lock"))
    raw, = lock["raw_inputs"]["sft"]["tinygsm"]["train"]
    base = Path(base)
    shard = base / "task_data" / "TinyGSM--TinyGSM" / raw["file"]
    token_pin = lock["tokenizer_sha256"]
    encoding = _pinned_bytes(base / "tokenizer/tokenizer.pkl", token_pin, kind="locked native tokenizer")
    tokenizer = RustBPETokenizer(pickle.loads(encoding), "<|bos|>")
    preflight, receipt = _assemble(base, election._load(config)["sft"], shard, raw["sha256"], tokenizer,
                                   pins, rows, proposal, held_sources, baseline_sha256)
    data = election._json(preflight)
    pin = _digest(data)
    # Run the consumer's exact slot/collision/fit checks before publishing any output.
    with TemporaryDirectory(prefix="qwen-sft-preflight-") as temp:
        stage = Path(temp) / "preflight.json"
        stage.write_bytes(data)
        election.load_selection(baseline, baseline_sha256, stage, pin)
    receipt.update(schema_version=1, preflight_sha256=pin, baseline_sha256=baseline_sha256,
                   proposals_sha256=proposals_sha256, reviewed_config_sha256=_digest(config),
                   staff_exclusions_sha256=_digest(_STAFF_EXCLUDE_FILE.read_bytes()),
                   source_lock_sha256=seal_sha256, tokenizer_sha256=token_pin)
    return data, election._json(receipt)


def _new_private_file(path, data):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as output:
        output.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", required=True, type=Path, help="approved NanoChat cache with data/sft and locked raw/tokenizer inputs")
    for item in ("baseline", "proposals"):
        parser.add_argument(f"--{item}", required=True, type=Path)
        parser.add_argument(f"--{item}-sha256", required=True)
    parser.add_argument("--held", nargs=3, action="append", required=True, metavar=("LAYOUT", "PATH", "SHA256"),
                        help="independently precommitted held layout; repeat for each relevant layout")
    parser.add_argument("--out-preflight", required=True, type=Path)
    parser.add_argument("--out-receipt", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _require(args.out_preflight.resolve() != args.out_receipt.resolve()
                 and not any(p.exists() or p.is_symlink() for p in (args.out_preflight, args.out_receipt)),
                 "preflight and receipt must be distinct new paths")
        preflight, receipt = build(args.base_dir, args.baseline, args.baseline_sha256,
                                   args.proposals, args.proposals_sha256, args.held)
        _new_private_file(args.out_preflight, preflight)
        _new_private_file(args.out_receipt, receipt)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(election._json({"preflight_sha256": _digest(preflight), "receipt_sha256": _digest(receipt)}).decode(), end="")


if __name__ == "__main__":
    main()
