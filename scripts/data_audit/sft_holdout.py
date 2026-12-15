"""Build and compare a fixed masked SFT/RL diagnostic without using official evaluation rows."""

import argparse
import json
import pickle
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import islice, pairwise
from math import isfinite, log
from pathlib import Path
from tempfile import TemporaryDirectory

from nanochat.datapipe import _doc_digest, sha256_file
from scripts.diagnostics.decision import (
    _decode_object,
    _hashed_object,
    _pinned_bytes,
    _pinned_receipt,
)
from scripts.diagnostics.runtime import _stable_file
from tasks.eval_suite import render_python_math_question

from .built import _conditioning_keys, _exact_key, _fingerprint
from .catalog_contracts import (
    _LIFO,
    _PARITY,
    _PRICE,
    _REMAINDER,
    _TRANSLATE,
    _TWO_PRICES,
    _expression,
    _symbolic,
    direct_turn,
)
from .mbpp_families import _family_key as mbpp_key
from .mbpp_families import _intent as mbpp_intent
from .tinygsm_full import family_key as tinygsm_key

_INV_I = r"[1-9][0-9]{0,5}"
_INV_N = r"[0-9]{1,6}(?:\.[0-9]{1,5})?"
_INV_NAME = r"[A-Z][a-z]+"
_INV_TAIL = rf"\s+If we know the answer to the above question is (?P<total>{_INV_N}), what is the value of unknown variable x\?"
_AGE = re.compile(rf"(?P<name>{_INV_NAME}) was (?P<age>{_INV_I}) years old (?P<ago>{_INV_I}) years ago\. How old will (?P<pro>she|he) be x years from now\?" + _INV_TAIL)
_DOZEN = re.compile(rf"(?P<name>{_INV_NAME}) buys x dozen (?P<item>[a-z]+)\.\s+(?P<pro>He|She) eats (?P<n>{_INV_I})\.\s+How many (?P=item) does (?P<lower>he|she) have left\?" + _INV_TAIL)
_RAFFLE = re.compile(rf"(?P<name>{_INV_NAME}) won a \$x raffle\.\s+(?P<pro>He|She) gave away (?P<pct>{_INV_I})% to (?P<poss>his|her) friend\.\s+How much did (?P<lower>he|she) keep\?" + _INV_TAIL)
CALENDAR = re.compile(
    r"You are tasked with creating a Python function that determines whether a given year is a leap year or not\. "
    r"A leap year is a year that is exactly divisible by (?P<a>[0-9]+), except for years that are exactly divisible by (?P<b>[0-9]+) but not by (?P<c>[0-9]+)\. "
    r"For example, the year (?P<yes>[0-9]+) was a leap year, but the years (?P<no1>[0-9]+), (?P<no2>[0-9]+), and (?P<no3>[0-9]+) were not\.\n\n"
    r"Write a Python function `(?P<fn>\w+)\((?P<var>\w+)\)` that takes an integer `(?P=var)` as input and returns `True` if the year is a leap year, and `False` otherwise\.\n\n"
    r"The function should adhere to the following rules:\n- If the year is divisible by (?P=a), it is a leap year, unless:\n"
    r"  - The year is divisible by (?P=b) but not by (?P=c), in which case it is not a leap year\.\n\n"
    r"You should implement the function according to the following signature:\n```python\n"
    r"def (?P=fn)\((?P=var)\):\n    # Your implementation\n```\n\nExample:\n(?P<examples>```python\n[\s\S]+\n```)",
    re.ASCII,
)
STRING = re.compile(
    r"You are tasked with creating a Python function that replaces a placeholder `(?P<marker><[A-Z_]+>)` in a given string with a user-provided name\. "
    r"The function should also check if a specific substring is present in the modified string and return a boolean value based on the presence of the substring\.\n\n"
    r"Write a Python function `(?P<fn>\w+)` that takes three parameters:\n"
    r"- `(?P<s>\w+)` \(string\): A string containing the placeholder `(?P=marker)`\.\n"
    r"- `(?P<n>\w+)` \(string\): The name to replace the placeholder `(?P=marker)` in the `(?P=s)`\.\n"
    r"- `(?P<t>\w+)` \(string\): The substring to check for in the modified string\.\n\n"
    r"The function should replace the `(?P=marker)` placeholder in the `(?P=s)` with the provided `(?P=n)`, and then check if the `(?P=t)` is present in the modified string\. "
    r"If the `(?P=t)` is present, the function should return `True`; otherwise, it should return `False`\.\n\n"
    r"Example:\n(?P<examples>```python\n[\s\S]+\n```)",
    re.ASCII,
)
_MM_I = r"[1-9][0-9]{0,6}"
_MM_P = r"[A-Z][a-z]+"
MARKERS = re.compile(rf"If (?P<p>Mr\. {_MM_P}) initially had (?P<a>{_MM_I}) markers in his classroom and now has (?:a total of )?(?P<b>{_MM_I}) markers after purchasing new boxes(?: of markers)?, (?P<rate>where each box contains|each containing|with) (?P<c>{_MM_I}) markers(?P<each> in each box)?, [Hh]ow many new boxes did (?P=p) buy\?")
ROOMS = re.compile(rf"If (?P<p>{_MM_P})'s apartment has (?P<a>{_MM_I}) rooms and (?P<q>{_MM_P})'s apartment has (?P<b>{_MM_I}) times as many rooms as (?P=p)'s apartment, then (?P<r>{_MM_P})'s apartment has 1/(?P<c>{_MM_I}) the number of rooms as (?P=q)'s apartment\. How many rooms does (?P=r)'s apartment have\?")


ROOT = Path(__file__).resolve().parents[2]
OPTIONAL = "focused_magicoder_python_complement_v4"
PYTHON_MATH_PREFIX = render_python_math_question("")
_DIRECT_QUESTION = re.compile(
    r"^(?:what (?:is|equals)|calculate(?: the equation)?|evaluate|compute|simplify|work out|find the value of)[: ]+",
    re.IGNORECASE,
)
DOMAINS = {"gsm8k": "math", "tinygsm": "math", "metamathqa": "math", "smoltalk": "math",
           "mbpp": "code", "magicoder": "code"}
IDENTITY = ("exact", "normalized", "conditioning", "rendered_conditioning", "task_prompt", "task_identity")
TEMPLATE = "task_template"
AMBIGUOUS = "ambiguous_intent"
STRONG = "identified_template"
PARTIAL = "partially_identified_template"
UNKNOWN = "unresolved_template"
SCOPES = (STRONG, PARTIAL, UNKNOWN)
STREAM_NAMES = {"stock_control": "stock-control.jsonl", "diagnostic": "diagnostic.jsonl"}
CHECKPOINT_BINDING = ("checkpoint_id", "metadata_sha256")
# Train-only bytes and manifest digests from tinygsm-corrected-rl-overlap.json.
RL_PINS = {
    "gsm8k": (7098, "882be528cfbba3b14f027bfea768f1e3ae8c86510a7ea4ab985d4e22131f7d0f",
              "144e5a41bda729e1f6f9e8586be5274bf4583b26b9af5236fc513ee634e2cbe3"),
    "tinygsm": (50000, "f5470b76e36dd01ab5a28230d3d66e610ac5cfb2adafd7307a81616cd3086aa9",
                "2860d18c4c3c7060d0cea272a689f33337715167eef91896f0c01b72cea33bbb"),
    "mbpp": (420, "3ad247516402eef1dc4952bec8cb1be1a3dc3ac80a9f841a99b3dd6f5067abf3",
             "da528c98c863c49831e63f6f4683d7048cc6213657e6dc50778e0551e1e14737"),
}
PRIOR_STOCK = {"rows": 1392, "exact": 436, "normalized": 436, "conditioning": 440, "exact_or_normalized": 436}
PRIOR_CORRECTED = {"rows": 1392, "exact": 435, "normalized": 435, "conditioning": 439, "exact_or_normalized": 435}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def snapshot_object(path, expected=None):
    if expected is None:
        return _hashed_object(path)
    return _pinned_receipt(path, expected), expected


def normalized(text):
    return " ".join(text.split())


def _context_keys(messages):
    """Match the stock system merge, preserving part types and turn boundaries."""
    if messages[0]["role"] == "system":
        messages = [{"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}, *messages[2:]]
    prefix = sha256()
    for index, message in enumerate(messages):
        role, content = message["role"], message["content"]
        if role == "assistant":
            yield prefix.digest()
        if index + 1 == len(messages):
            break
        payload = normalized(content) if isinstance(content, str) else [
            (part["type"], normalized(part["text"])) for part in content]
        encoded = canonical((role, payload))
        prefix.update(len(encoded).to_bytes(8, "big"))
        prefix.update(encoded)


def _direct_prompt_key(q, lower):
    if "remainder" in lower and (match := _REMAINDER.fullmatch(q.translate(_TRANSLATE))):
        x, y = (match[1], match[2]) if match[1] is not None else (match[3], match[4])
        return "remainder", int(x), int(y)
    if "odd" in lower and (match := _PARITY.fullmatch(q.translate(_TRANSLATE))):
        return "parity", int(match[1])
    if len(q) <= 100:
        # Use the stock direct-turn surface grammar and guarded AST expression,
        # but identify the operands/operator without relying on the reference.
        expr = _symbolic(_DIRECT_QUESTION.sub("", q.translate(_TRANSLATE)).rstrip("?.").strip("`$ ").removesuffix("="))
        if (result := _expression(expr)) and result[2]:
            return "arithmetic", result[0]
    return None


def _task_keys(prompt, answer):
    """Find bounded authored families by prompt shape, on both sides of every pool."""
    question = prompt.removeprefix(PYTHON_MATH_PREFIX)
    q = normalized(question).removeprefix("Student: ")
    if q:
        yield "task_prompt", q

    # This parser also has an exact fallback; the fallback is not family evidence.
    if isinstance(key := tinygsm_key(q), tuple):
        yield "task_identity", ("typed_math", *key)
        yield TEMPLATE, ("typed_math", *key[:2])
    lower = q.lower()
    if "if we know the answer to the above question is " in lower:
        patterns = (
            ("purchase_inverse", _PRICE, ("n", "fixed", "total")),
            ("purchase_inverse_two_prices", _TWO_PRICES, ("n", "k", "price", "total")),
            ("future_elapsed_time", _AGE, ("age", "ago", "total")),
            ("dozen_then_consumption", _DOZEN, ("n", "total")),
            ("fraction_retained", _RAFFLE, ("pct", "total")),
        )
    elif q.startswith("If Mr. ") and " markers " in q:
        patterns = (("replenishment_by_fixed_pack", MARKERS, ("a", "b", "c")),)
    elif q.startswith("If ") and "'s apartment has " in q:
        patterns = (("multiply_then_unit_fraction", ROOMS, ("a", "b", "c")),)
    else:
        patterns = ()
    for family, pattern, slots in patterns:
        if match := pattern.fullmatch(q):
            yield "task_identity", ("closed_math", family, *(match[s] for s in slots))
            yield TEMPLATE, ("closed_math", family)
            break
    if key := _direct_prompt_key(q, lower):
        yield "task_identity", ("direct", *key)
        if key[0] != "arithmetic":
            yield TEMPLATE, ("direct", key[0])

    if intent := mbpp_intent(prompt):
        intent = normalized(intent)
        # Conflicting tests/implementations under a prose intent are quarantined separately.
        yield AMBIGUOUS, ("mbpp_intent", intent)
        if isinstance(answer, str) and (key := mbpp_key(prompt, answer)) is not None:
            yield "task_identity", ("mbpp", intent, *key)
            yield TEMPLATE, ("mbpp_intent", intent)
    if lower.startswith("you are tasked with "):
        if _LIFO.fullmatch(prompt):
            yield TEMPLATE, ("magicoder", "lifo")
        elif (match := CALENDAR.fullmatch(prompt)) and (match["a"], match["b"], match["c"]) == ("4", "100", "400"):
            yield TEMPLATE, ("magicoder", "gregorian_residue_classes")
        elif STRING.fullmatch(prompt):
            yield TEMPLATE, ("magicoder", "literal_replace_membership")


def _document_keys(doc, wanted):
    if "exact" in wanted:
        yield "exact", _exact_key(doc)
    if "normalized" in wanted:
        yield "normalized", _doc_digest(doc)
    if "conditioning" in wanted:
        yield from (("conditioning", key) for _, key in _conditioning_keys(doc))
    if "rendered_conditioning" in wanted:
        yield from (("rendered_conditioning", key) for key in _context_keys(doc["messages"]))


def _turns(doc):
    return ((user["content"], assistant["content"]) for user, assistant in pairwise(doc["messages"])
            if user["role"] == "user" and assistant["role"] == "assistant")


_DOCUMENT_KINDS = frozenset(("exact", "normalized", "conditioning", "rendered_conditioning"))
_TASK_KINDS = frozenset(("task_prompt", "task_identity", TEMPLATE, AMBIGUOUS))


def _task_digest(value):
    # Fraction-valued typed slots retain operands; only an authored family key drops them.
    return sha256((value if isinstance(value, str) else repr(value)).encode()).digest()


def _key_profile(doc):
    result = set(_document_keys(doc, _DOCUMENT_KINDS))
    turns = recognized = 0
    for prompt, answer in _turns(doc):
        turns += 1
        matched_template = False
        for kind, value in _task_keys(prompt, answer):
            result.add((kind, _task_digest(value)))
            matched_template |= kind == TEMPLATE
        recognized += matched_template
    scope = UNKNOWN if not recognized else PARTIAL if recognized != turns else STRONG
    return frozenset(result), scope


@dataclass(slots=True)
class Candidate:
    alias: str
    registry: str
    ordinal: int
    original_sha256: str
    keys: frozenset
    ids: list
    targets: list
    truncated: bool
    scope: str
    reference_grade: str | None = None

    @property
    def locator(self):
        return (self.alias, self.ordinal, self.original_sha256)

    def record(self):
        return {"locator": self.locator, "registry": self.registry, "domain": DOMAINS[self.registry],
                "scope": self.scope, "ids": self.ids, "targets": self.targets}


class Screen:
    """Candidate-only reverse index; training rows are streamed and never retained."""

    def __init__(self, candidates):
        self.candidates = candidates
        self.index = defaultdict(list)
        for i, candidate in enumerate(candidates):
            for key in candidate.keys:
                self.index[key].append(i)
        self.hits = defaultdict(dict)
        self.kinds = {kind for kind, _ in self.index}
        self.task_kinds = self.kinds & _TASK_KINDS

    def observe(self, pool, alias, ordinal, doc):
        source = (pool, alias)
        for key in _document_keys(doc, self.kinds):
            if key in self.index:
                self.hits[key].setdefault(source, ordinal)
        if self.task_kinds:
            for prompt, answer in _turns(doc):
                for kind, value in _task_keys(prompt, answer):
                    if kind in self.task_kinds and (key := (kind, _task_digest(value))) in self.index:
                        self.hits[key].setdefault(source, ordinal)

    def _match_details(self, index):
        out = defaultdict(dict)
        for kind, fingerprint in sorted(self.candidates[index].keys):
            for (pool, alias), ordinal in self.hits.get((kind, fingerprint), {}).items():
                slot = out[kind]
                name = f"{pool}/{alias}"
                if name not in slot or ordinal < slot[name]:
                    slot[name] = ordinal
        return dict(out)

    def choose(self):
        """Use transitive components and deterministic first usable representatives in roster order."""
        candidates = self.candidates
        parent = list(range(len(candidates)))

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        ambiguous = set()
        for (kind, _), bucket in self.index.items():
            for i in bucket[1:]:
                a, b = find(bucket[0]), find(i)
                parent[max(a, b)] = min(a, b)
            if kind in ("conditioning", "rendered_conditioning", "task_prompt", AMBIGUOUS) and len(bucket) > 1:
                # Conflicting records under the same weak key are not interchangeable. We abstain
                # unless all copies also agree by a stronger exact/normalized/task-identity key.
                strong = [{key for key in candidates[i].keys if key[0] in ("exact", "normalized", "task_identity")}
                          for i in bucket]
                if not set.intersection(*strong):
                    ambiguous.update(bucket)
        matches = [self._match_details(i) for i in range(len(candidates))]
        groups = defaultdict(list)
        for i in range(len(candidates)):
            groups[find(i)].append(i)
        selected, decisions = [], [None] * len(candidates)
        for indices in groups.values():
            identity_hits = [i for i in indices if any(kind in matches[i] for kind in IDENTITY)]
            template_hits = [i for i in indices if TEMPLATE in matches[i]]
            uncertainty = [i for i in indices if AMBIGUOUS in matches[i] or i in ambiguous]
            blockers = identity_hits or template_hits or uncertainty
            if blockers:
                status = "training_identity" if identity_hits else "training_template" if template_hits else "ambiguous_cluster"
                representative = None
            else:
                eligible = [i for i in indices if not candidates[i].truncated and candidates[i].reference_grade != "reject"
                            and any(y >= 0 for y in candidates[i].targets)]
                # Prefer a recognized family when a component shares evidence between formats.
                representative = min(eligible, key=lambda i: (candidates[i].scope != STRONG, i), default=None)
                if representative is not None:
                    selected.append(representative)
                status = None
            for i in indices:
                if status is None:
                    c = candidates[i]
                    reason = ("selected" if i == representative else "known_reference_defect" if c.reference_grade == "reject"
                              else "context_truncated" if c.truncated else "no_targets" if not any(y >= 0 for y in c.targets)
                              else "validation_family_duplicate")
                else:
                    reason = status
                decisions[i] = {"locator": candidates[i].locator, "scope": candidates[i].scope, "status": reason,
                                "component": candidates[indices[0]].locator, "matches": matches[i],
                                "reference_grade": candidates[i].reference_grade,
                                "evidence_row": candidates[blockers[0]].locator if blockers else None}
        return sorted(selected), decisions


def _load_model(path, config, device):
    from scripts.diagnostics.curves import _load_model as _curves_load_model

    return _curves_load_model(path, config, device)


@contextmanager
def _alias_file(path):
    """Consume a verified physical child, not another indirection out of its alias root."""
    require(path.resolve(strict=True) == path, f"input escapes its approved physical alias root: {path}")
    with _stable_file(path) as stream:
        require(path.resolve(strict=True) == path, f"input escapes its approved physical alias root: {path}")
        yield stream


def _manifest(base, kind, alias, spec=None, fingerprint=None, pin=None):
    # The declared alias itself may be a symlink to the approved staged build.
    declared = base / "data" / kind / alias
    root = declared.resolve(strict=True)
    require(root.is_dir(), f"expected an approved physical alias directory: {declared}")
    path = root / "manifest.json"
    with _alias_file(path) as stream:
        raw = stream.read()
    observed = sha256(raw).hexdigest()
    require(pin is None or observed == pin, f"manifest digest mismatch: {path}")
    value = _decode_object(raw, path)
    require((value["name"], value["kind"]) == (alias, kind), f"wrong name/kind: {path}")
    require(spec is None or spec == value["spec"], f"wrong recipe spec: {path}")
    files = {entry["file"]: entry for entry in value["outputs"]}
    require(set(files) <= {"train.jsonl", "val.jsonl"} and len(files) == len(value["outputs"]),
            f"unexpected outputs: {path}")
    expected = _fingerprint(value["spec"], value["pipeline_version"],
                            {name: entry["content_sha256"] for name, entry in files.items()})
    require(value["fingerprint"] == expected and (fingerprint is None or fingerprint == expected),
            f"fingerprint mismatch: {path}")
    return root, value["counts"], files, {"manifest_sha256": observed, "fingerprint": expected,
                                          "manifest": str(path), "declared_alias_root": str(declared)}


def _rows(root, counts, files, split, observed, pin=None):
    name = f"{split}.jsonl"
    path = root / name
    if name not in files:
        require(counts[split] == 0 and not path.exists() and not path.is_symlink() and pin is None,
                f"unbound split: {path}")
        observed[split] = {"rows": 0, "bytes": 0, "sha256": None}
        return
    h = sha256()
    rows = size = 0
    with _alias_file(path) as stream:
        for ordinal, raw in enumerate(stream):
            require(raw.endswith(b"\n") and bool(raw.strip()), f"invalid physical line: {path}:{ordinal}")
            h.update(raw)
            rows += 1
            size += len(raw)
            yield ordinal, raw, json.loads(raw)
    digest = h.hexdigest()
    require((rows, size, digest) == (counts[split], files[name]["bytes"], files[name]["content_sha256"]),
            f"payload mismatch: {path}")
    require(pin is None or (rows, digest) == pin, f"wrong fixed RL train pool: {path}")
    observed[split] = {"rows": rows, "bytes": size, "sha256": digest, "path": str(path)}


def _roster(base):
    from scripts.diagnostics.release import focused_lock_sha256

    config, config_pin = snapshot_object(ROOT / "configs/data/focused.json")
    lock, lock_pin = snapshot_object(ROOT / "configs/data/focused.lock.json", focused_lock_sha256())
    specs, pins = config["sft"], lock["sources"]["sft"]
    active = [part.split(":", 1)[0] for part in lock["sft_mixture"]["spec"].split(",")]
    require(len(active) == len(set(active)) and set(specs) == set(pins) == {*active, OPTIONAL} and OPTIONAL not in active,
            "locked SFT routing changed; declare all new train-capable aliases before screening")
    sft = {alias: _manifest(base, "sft", alias, specs[alias], pins[alias]) for alias in (*active, OPTIONAL)}
    rl = {alias: _manifest(base, "rl", alias, pin=pin[2]) for alias, pin in RL_PINS.items()}
    return specs, active, sft, rl, lock, {"config_sha256": config_pin, "lock_sha256": lock_pin}


def _tokenizer_inputs(base, lock):
    import torch

    from nanochat.tokenizer import RustBPETokenizer

    directory = base / "tokenizer"
    encoding = _pinned_bytes(directory / "tokenizer.pkl", lock["tokenizer_sha256"], kind="fixed tokenizer")
    tokenizer = RustBPETokenizer(pickle.loads(encoding), "<|bos|>")
    serialized_widths = _pinned_bytes(directory / "token_bytes.pt", lock["token_bytes_sha256"], kind="fixed byte widths")
    tokens = torch.load(BytesIO(serialized_widths), map_location="cpu", weights_only=True)
    require(tuple(tokens.shape) == (tokenizer.get_vocab_size(),), "wrong tokenizer byte table")
    return tokenizer, tokens


def _candidate(alias, registry, ordinal, raw, doc, tokenizer, context):
    ids, mask = tokenizer.render_conversation(doc, max_tokens=context + 2)
    truncated = len(ids) > context + 1
    ids = ids[:context + 1]
    targets = [token if bit else -1 for token, bit in zip(ids[1:], mask[1:len(ids)], strict=True)]
    grade = None
    if registry == "tinygsm":
        from .tinygsm_retrace_overlay import quality

        _, grade = quality(doc)
    else:
        direct_grades = []
        for prompt, answer in _turns(doc):
            q = normalized(prompt).removeprefix("Student: ")
            if _direct_prompt_key(q, q.lower()):
                direct_grades.append(isinstance(answer, str) and direct_turn(q, answer) is not None)
        if direct_grades:
            grade = "computed_agreement" if all(direct_grades) else "unresolved"
    links, scope = _key_profile(doc)
    return Candidate(alias, registry, ordinal, sha256(raw).hexdigest(), links, ids, targets, truncated, scope, grade)


def _geometry(candidate, token_bytes):
    targets = [token for token in candidate.targets if token >= 0]
    widths = [token_bytes[token] for token in targets]
    return Counter(rows=1, targets=len(targets), input_positions=len(candidate.targets),
                   mask_positive_byte_targets=sum(w > 0 for w in widths), target_bytes=sum(widths),
                   truncated_rows=int(candidate.truncated), rows_without_targets=int(not targets))


def _group_names(alias, registry, scope):
    domain = DOMAINS[registry]
    return ("all", f"alias/{alias}", f"registry/{registry}", f"domain/{domain}",
            f"scope/{scope}", f"domain_scope/{domain}/{scope}", f"registry_scope/{registry}/{scope}")


def _stream(out, rows, filename, batch_size):
    digest = sha256()
    n = positions = padded = 0
    widths = []
    rows = iter(rows)
    with (out / filename).open("xb") as f:
        while batch := list(islice(rows, batch_size)):
            width = max(2, max(len(row.targets) for row in batch))
            widths.append(width)
            padded += width * len(batch)
            for row in batch:
                raw = canonical(row.record()) + b"\n"
                f.write(raw)
                digest.update(raw)
                positions += len(row.targets)
                n += 1
    return {"filename": filename, "sha256": digest.hexdigest(), "rows": n, "batch_widths": widths,
            "input_positions": positions, "right_padded_positions": padded - positions}


def _diagnostic_path(base, path):
    root = base / "diagnostics" / "sft-holdout"
    require(root.resolve() == root and path.parent.resolve() == root and not path.is_symlink(),
            f"recoverable validation streams must stay directly under {root}")
    return root / path.name


def build(base, output, context, batch_size):
    require(context >= 2 and batch_size > 0, "native masked validation requires context >= 2 and batch size > 0")
    base = base.resolve(strict=True)
    output = _diagnostic_path(base, output)
    require(not output.exists(), f"output already exists: {output}")
    specs, active, sft, rl, lock, pins = _roster(base)
    tokenizer, token_bytes = _tokenizer_inputs(base, lock)
    byte_widths = token_bytes.tolist()
    candidates = []
    for alias, (root, counts, files, evidence) in sft.items():
        registry = specs[alias]["registry"]
        for ordinal, raw, doc in _rows(root, counts, files, "val", evidence):
            candidates.append(_candidate(alias, registry, ordinal, raw, doc, tokenizer, context))
    screen = Screen(candidates)
    for pool, sources in (("rl", rl), ("sft", sft)):
        for alias, (root, counts, files, evidence) in sources.items():
            pin = RL_PINS[alias][:2] if pool == "rl" else None
            for i, _, doc in _rows(root, counts, files, "train", evidence, pin):
                screen.observe(pool, alias, i, doc)
    selected, decisions = screen.choose()
    corrected = Counter(dict.fromkeys(PRIOR_CORRECTED, 0))
    summaries = defaultdict(lambda: defaultdict(Counter))
    dispositions = defaultdict(Counter)
    overlap = defaultdict(Counter)
    for c, decision in zip(candidates, decisions, strict=True):
        geo = _geometry(c, byte_widths)
        pool = "optional_candidates" if c.alias == OPTIONAL else "stock_control"
        if pool == "stock_control":
            hits = {kind for kind, aliases in decision["matches"].items() if any(a.startswith("rl/") for a in aliases)}
            corrected.update(rows=1, exact=int("exact" in hits), normalized=int("normalized" in hits),
                             conditioning=int("conditioning" in hits), exact_or_normalized=int(bool(hits & {"exact", "normalized"})))
        status = decision["status"]
        for group in _group_names(c.alias, c.registry, c.scope):
            summaries[pool][group].update(geo)
            summaries["diagnostic" if status == "selected" else "screened_out"][group].update(geo)
            dispositions[group][status] += 1
            overlap[group].update(f"{pool}/{kind}" for kind, aliases in decision["matches"].items()
                                  for pool in {name.partition("/")[0] for name in aliases})
    require(dict(corrected) == PRIOR_CORRECTED, "corrected stock roster does not reproduce pinned RL-only overlap evidence")
    geography = ("all", *(f"alias/{alias}" for alias in sft), *(f"registry/{name}" for name in DOMAINS),
                 "domain/math", "domain/code", *(f"scope/{scope}" for scope in SCOPES),
                 *(f"domain_scope/{domain}/{scope}" for domain in ("math", "code") for scope in SCOPES),
                 *(f"registry_scope/{registry}/{scope}" for registry in DOMAINS for scope in SCOPES))
    geometry_fields = ("rows", "targets", "input_positions", "mask_positive_byte_targets", "target_bytes",
                       "truncated_rows", "rows_without_targets")
    summary = {tier: {group: {field: summaries[tier][group][field] for field in geometry_fields} for group in geography}
               for tier in ("stock_control", "optional_candidates", "screened_out", "diagnostic")}
    output.parent.mkdir(parents=True, exist_ok=True)
    output = _diagnostic_path(base, output)
    with TemporaryDirectory(prefix=".sft-holdout-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        stock_rows = (c for c in candidates if c.alias != OPTIONAL)
        diagnostic_rows = (candidates[i] for i in selected)
        streams = {"stock_control": _stream(stage, stock_rows, STREAM_NAMES["stock_control"], batch_size),
                   "diagnostic": _stream(stage, diagnostic_rows, STREAM_NAMES["diagnostic"], batch_size)}
        receipt = {"schema_version": 1, "scope": "internal_diagnostic_not_official_ranking",
                   "selection": "physical validation only; connected screened families; one original per usable component",
                   "limits": ["No inference of disjointness for unresolved templates or undetected paraphrases.",
                              "Unresolved and partially identified scopes are retained as weaker exact/conditioning diagnostics.",
                              "Recognized family separation is relative to implemented keys and pinned SFT/RL pools, not pretraining.",
                              "Candidates originate in native physical loss-validation splits, not by moving train rows. Native SFT can evaluate the whole validation split of each listed alias regardless of weight, including at the terminal step; eligibility is not observed consumption.",
                              "Stock control uses corrected stock membership and the same single-conversation geometry for fair loss comparison; it is intentionally leaky.",
                              "No training rows moved or added; no official, audit, hidden, or RL validation rows opened."],
                   "roster": {"active": active, "optional": [OPTIONAL],
                              "sft_train_routes": ["v9", "coverage", "repeat", "expansion", "locked-aliases", "rl-priced-v9"],
                              "train_scope": "every physical train row in all declared aliases, not a sampled prefix"},
                   "pins": pins | {"holdout_source_sha256": sha256_file(Path(__file__))}
                   | {key: lock[key] for key in ("tokenizer_sha256", "token_bytes_sha256")},
                   "geometry": {"context": context, "batch_size": batch_size, "minimum_batch_width": 2,
                                "padding_token": tokenizer.get_bos_token_id(), "ignore_index": -1, "world_size": 1,
                                "pack_multiple_conversations": False, "repeat": False, "shift": 1},
                   "inputs": {"sft": {a: result[-1] for a, result in sft.items()},
                              "rl": {a: result[-1] for a, result in rl.items()}},
                   "prior_overlap": {"reference": "tinygsm-corrected-rl-overlap.json", "old_stock": PRIOR_STOCK,
                                     "reproduced_corrected_stock": corrected},
                   "streams": streams, "summary": summary, "dispositions": dispositions, "overlap": overlap,
                   "coverage": {key: {"state": "observed_support" if stats["target_bytes"] else "unsupported",
                                      **{stat: stats[stat] for stat in ("rows", "targets", "target_bytes")}}
                                for key, stats in summary["diagnostic"].items()
                                if key.startswith(("registry_scope/", "domain_scope/"))},
                   "aggregate_scope": {"stock_control": "intentionally_leaky_native_validation_membership",
                                       "diagnostic": "mixed_evidence_scope_not_family_clean"},
                   "decisions": decisions}
        (stage / "receipt.json").write_bytes(canonical(receipt) + b"\n")
        require(not output.exists() and not output.is_symlink(), f"output already exists: {output}")
        stage.rename(output)


def _bound_pair(rl_seal, receipt):
    from scripts.diagnostics.rl_accounting import FORMAT, SOURCES, _digest, _id, _launch

    require(rl_seal["schema_version"] == 1 and rl_seal["format"] == FORMAT, "not a fixed RL rank-stream seal")
    launch = _launch(rl_seal["origin"]["launch"])
    require(_id(launch["parent_checkpoint_id"])[0] == "sft", "fixed holdout requires its exact SFT parent")
    final = rl_seal["final"]
    require(isinstance(final, list) and len(final) == 2 and _digest(final[1]),
            "invalid terminal RL checkpoint metadata pin")
    stage, tag, _ = _id(final[0])
    require(stage == "rl" and tag == launch["output_tag"], "RL final checkpoint does not match sealed output tag")
    require(launch["tokenizer_sha256"] == receipt["pins"]["tokenizer_sha256"], "RL tokenizer mismatch")
    expected = {a: receipt["inputs"]["rl"][a]["fingerprint"] for d, aliases in SOURCES.items()
                if launch["budget"][d] for a in aliases}
    require(launch["data_fingerprints"] == expected, "RL exposure differs from screened fixed pool")
    return (launch["parent_checkpoint_id"], launch["parent_metadata_sha256"]), tuple(final)


def _require_rl_accounting(proof, seal, seal_sha, parent, rl):
    from scripts.diagnostics.rl_accounting import (
        FULL_STREAM_SCOPE,
        ISOLATION,
        _digest,
        _id,
    )

    launch = seal["origin"]["launch"]
    rank_pins = seal.get("rank_sha256")
    preflight_pin = seal["origin"].get("preflight_sha256")
    require(isinstance(rank_pins, list) and len(rank_pins) == launch["world_size"]
            and all(_digest(pin) for pin in rank_pins) and len(set(rank_pins)) == len(rank_pins)
            and _digest(preflight_pin), "missing fixed RL rank-stream and preflight pins")
    require(proof.get("schema_version") == 1 and proof.get("tool") == "rl-accounting"
            and proof.get("status") == "ok" and proof.get("scope") == FULL_STREAM_SCOPE
            and proof.get("selected_checkpoint_is_terminal") is True
            and proof.get("terminal_checkpoint_id") == rl[0]
            and proof.get("terminal_steps") == proof.get("steps") == _id(rl[0])[2]
            and tuple(proof.get(key) for key in CHECKPOINT_BINDING) == rl
            and proof.get("parent") == dict(zip(CHECKPOINT_BINDING, parent, strict=True))
            and proof.get("manifest_sha256") == seal_sha and proof.get("preflight_sha256") == preflight_pin
            and proof.get("isolation") == seal["origin"].get("isolation") == ISOLATION
            and all(proof.get(key) == launch[key] for key in ("tokenizer_sha256", "world_size", "run_id", "source_revision")),
            "RL loss requires the pinned coordinator accounting receipt for this exact parent and terminal checkpoint")


def _stream_path(directory, name, spec):
    path = directory / STREAM_NAMES[name]
    require(spec["filename"] == path.name and path.resolve() == path and path.is_file(),
            f"validation stream escaped its sealed cache directory: {path}")
    return path


def _reduce(nats, positive_nats, targets, positive_targets, num_bytes):
    return {"targets": targets, "positive_byte_targets": positive_targets, "target_bytes": num_bytes,
            "nats": nats, "positive_byte_nats": positive_nats,
            "nats_per_target": nats / targets if targets else None,
            "bits_per_byte": positive_nats / (log(2) * num_bytes) if num_bytes else None}


def _model_losses(model, streams, receipt, token_bytes, device):
    import torch

    context = receipt["geometry"]["context"]
    batch_size = receipt["geometry"]["batch_size"]
    bos = receipt["geometry"]["padding_token"]
    result = {}
    with torch.inference_mode():
        for name, path in streams.items():
            spec = receipt["streams"][name]
            widths_by_batch = iter(spec["batch_widths"])
            # Declared groups remain visible when empty, rather than manufacturing a zero loss.
            totals = {group: [0, 0, 0, 0, 0] for group in receipt["summary"][name]}
            with _stable_file(path) as stream:
                row_count = input_positions = padded_positions = 0
                digest = sha256()
                while raw_batch := list(islice(stream, batch_size)):
                    for raw in raw_batch:
                        digest.update(raw)
                    batch = [json.loads(raw) for raw in raw_batch]
                    width = max(2, max(len(row["targets"]) for row in batch))
                    require(width <= context and width == next(widths_by_batch, None), "masked batch width differs from receipt")
                    x = torch.full((len(batch), width), bos, dtype=torch.int32)
                    y = torch.full((len(batch), width), -1, dtype=torch.int64)
                    padded_positions += len(batch) * width
                    for i, row in enumerate(batch):
                        n = len(row["targets"])
                        require(len(row["ids"]) == n + 1, "bad shifted masked stream geometry")
                        input_positions += n
                        x[i, :n] = torch.tensor(row["ids"][:-1], dtype=x.dtype)
                        y[i, :n] = torch.tensor(row["targets"], dtype=y.dtype)
                    x, y = x.to(device), y.to(device)
                    valid = y >= 0
                    widths = token_bytes[y.clamp_min(0)].masked_fill(~valid, 0)
                    positive = widths > 0
                    loss = model(x, y, loss_reduction="none").reshape(y.shape)
                    nats = loss.masked_fill(~valid, 0).sum(dim=1, dtype=torch.float32).tolist()
                    positive_nats = loss.masked_fill(~positive, 0).sum(dim=1, dtype=torch.float32).tolist()
                    for row, nll, byte_nll, n, p, b in zip(batch, nats, positive_nats, valid.sum(1).tolist(),
                                                          positive.sum(1).tolist(), widths.sum(1).tolist(), strict=True):
                        require(isfinite(nll) and isfinite(byte_nll), "non-finite masked loss")
                        alias = row["locator"][0]
                        for group in _group_names(alias, row["registry"], row["scope"]):
                            accum = totals[group]
                            for i, value in enumerate((nll, byte_nll, n, p, b)):
                                accum[i] += value
                    row_count += len(batch)
            require(next(widths_by_batch, None) is None
                    and (row_count, digest.hexdigest(), input_positions, padded_positions - input_positions)
                    == (spec["rows"], spec["sha256"], spec["input_positions"], spec["right_padded_positions"]),
                    "masked stream digest or geometry changed during evaluation")
            for group, values in totals.items():
                counts = receipt["summary"][name][group]
                require(values[2:] == [counts[k] for k in ("targets", "mask_positive_byte_targets", "target_bytes")],
                        f"masked target geometry mismatch: {name}/{group}")
            result[name] = {group: _reduce(*a) for group, a in totals.items()}
    return result


def _parent_sft_aliases(stages, pins):
    aliases = set()
    for stage in stages:
        require(stage["stage"] in {"base_train", "sft"}, "prior RL exposure is not supported by this SFT-only control")
        if stage["stage"] == "sft":
            data = stage["data"]["sft"]
            require(data and all(pins.get(a) == pin for a, pin in data.items()), "SFT lineage includes an unscreened training pool")
            aliases.update(data)
    return aliases


def evaluate(base, directory, receipt_sha, seal_path, seal_sha, accounting_path, accounting_sha,
             device, batch_size, output):
    import torch

    from nanochat.common import COMPUTE_DTYPE
    from scripts.diagnostics.rl_accounting import _ledger, _paths

    base = base.resolve(strict=True)
    directory = _diagnostic_path(base, directory)
    require(not output.exists() and not output.is_symlink(), f"loss output already exists: {output}")
    receipt, _ = snapshot_object(directory / "receipt.json", receipt_sha)
    require(receipt["scope"] == "internal_diagnostic_not_official_ranking" and receipt["schema_version"] == 1,
            "not a supported internal SFT holdout receipt")
    require(batch_size == receipt["geometry"]["batch_size"], "evaluation batch size must match the frozen stream geometry")
    seal, _ = snapshot_object(seal_path, seal_sha)
    parent, rl = _bound_pair(seal, receipt)
    proof = _pinned_receipt(accounting_path, accounting_sha, kind="coordinator RL accounting")
    _require_rl_accounting(proof, seal, seal_sha, parent, rl)
    _, token_bytes = _tokenizer_inputs(base, receipt["pins"])
    device = torch.device(device)
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    checkpoint_paths = []
    ledgers = []
    stages = []
    for identity, meta_pin in (parent, rl):
        model_path, meta_path = _paths(base, identity)
        metadata = _pinned_bytes(meta_path, meta_pin, kind="checkpoint metadata")
        meta = _decode_object(metadata, meta_path)
        ledger, tail = _ledger(meta, identity)
        require(meta["model_config"]["sequence_len"] >= receipt["geometry"]["context"],
                f"fixed validation context exceeds checkpoint context: {identity}")
        require(meta["model_config"]["vocab_size"] == token_bytes.numel(), f"checkpoint/tokenizer vocab mismatch: {identity}")
        checkpoint_paths.append((model_path, meta["model_config"]))
        ledgers.append(ledger)
        stages.append(tail)
    require(checkpoint_paths[0][1] == checkpoint_paths[1][1], "RL checkpoint changed its parent model configuration")
    launch = seal["origin"]["launch"]
    require(ledgers[1]["stages"][:-1] == ledgers[0]["stages"] and stages[1]["parent"] == parent[0]
            and stages[1]["data"] == {"rl": launch["data_fingerprints"]} and proof.get("ledger") == stages[1],
            "RL checkpoint is not the screened and accounted same-parent arm")
    sft_pins = {a: s["fingerprint"] for a, s in receipt["inputs"]["sft"].items()}
    parent_aliases = _parent_sft_aliases(ledgers[0]["stages"], sft_pins)
    native_aliases = sorted(a for a in parent_aliases if receipt["inputs"]["sft"][a]["val"]["rows"])
    streams = {name: _stream_path(directory, name, receipt["streams"][name]) for name in STREAM_NAMES}
    token_bytes = token_bytes.to(device)
    losses = {}
    for pair, (path, config) in zip((parent, rl), checkpoint_paths, strict=True):
        model = _load_model(path, config, device)
        losses[pair[0]] = _model_losses(model, streams, receipt, token_bytes, device)
        del model
    comparison = {}
    for name in STREAM_NAMES:
        comparison[name] = {}
        for group, baseline in losses[parent[0]][name].items():
            after = losses[rl[0]][name][group]
            comparison[name][group] = {metric: (after[metric] - baseline[metric] if baseline[metric] is not None else None)
                                       for metric in ("nats_per_target", "bits_per_byte")}
    with output.open("xb") as stream:
        stream.write(canonical({"scope": receipt["scope"], "mode": "observed_same_parent_masked_loss",
                                "receipt_sha256": receipt_sha, "rl_seal_sha256": seal_sha,
                                "rl_accounting_sha256": accounting_sha,
                                "parent": dict(zip(CHECKPOINT_BINDING, parent, strict=True)),
                                "rl": dict(zip(CHECKPOINT_BINDING, rl, strict=True)), "streams": receipt["streams"],
                                "aggregate_scope": receipt["aggregate_scope"],
                                "native_sft_loss_eligible_aliases": native_aliases,
                                "layout": receipt["geometry"] | {"device": str(device), "compute_dtype": str(COMPUTE_DTYPE)},
                                "loss": losses, "rl_minus_parent": comparison}) + b"\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path, help="build new fixed streams and receipt")
    mode.add_argument("--evaluate", type=Path, help="evaluate an existing holdout directory")
    parser.add_argument("--context", type=int, help="explicit fixed diagnostic context when building")
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--rl-seal", type=Path)
    parser.add_argument("--rl-seal-sha256")
    parser.add_argument("--rl-accounting", type=Path, help="coordinator's verified full-stream rl-accounting.json")
    parser.add_argument("--rl-accounting-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--loss-output", type=Path)
    args = parser.parse_args(argv)
    if args.batch_size is None or args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.output_dir is not None:
        if args.context is None or args.context < 2:
            parser.error("building requires --context >= 2")
        build(args.base_dir, args.output_dir, args.context, args.batch_size)
    else:
        if not all((args.receipt_sha256, args.rl_seal, args.rl_seal_sha256, args.rl_accounting,
                    args.rl_accounting_sha256, args.device, args.loss_output)):
            parser.error("evaluation requires holdout, RL-seal and coordinator accounting pins, --device and --loss-output")
        evaluate(args.base_dir, args.evaluate, args.receipt_sha256, args.rl_seal, args.rl_seal_sha256,
                 args.rl_accounting, args.rl_accounting_sha256, args.device, args.batch_size, args.loss_output)


if __name__ == "__main__":
    main()
