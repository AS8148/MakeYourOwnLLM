"""Verify an independent pre-RL fitted diagnostic without changing stock validation.

Pass --plan FILE --plan-sha256 SHA and --base-dir (the existing nanochat cache).
The frozen version-1 plan names context, train_rosters (two or more {path,
sha256} objects for ordered stock SFT roster manifests), raw_sha256 (map from
registry/split/shard.parquet to SHA-256), baseline, repaired and external
(ordered lists of [raw shard label, zero-based parquet row]), plus SHA-256
pins for staff_sha256, release_sha256 (math_val.jsonl and code_val.jsonl),
tokenizer_sha256 and token_bytes_sha256. Roster paths are relative to the plan.
Use a trusted plan and its stock tokenizer pickle. The plan pin must come
from whoever froze the actual fitted and external memberships; aggregate
research results are not a substitute for that plan.

Optionally pass --trace FILE SHA once per independently recorded evaluation.
A version-1 trace binds plan_sha256, roster_sha256 and metadata ({path, sha256}
relative to the trace) to pre-RL SFT checkpoint metadata that records the
exact native --sft-roster-sha256. It gives world_size, eval_steps, microbatch,
and batches in rank-major then batch order. Each batch contains rank, step
(zero-based batch index per rank), rows (one ordered list
of repaired panel positions per packed row), inputs_sha256 and targets_sha256
(SHA-256 of compact JSON arrays of integer rows). denominator records
scored_targets, positive_byte_targets and target_bytes over all paid batches.
Without those receipts only dataset geometry, not evaluated dose, is verified.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import pickle
import re

from nanochat.datapipe import NGRAM, NGRAM_SHORT, PIPELINE_VERSION, doc_key, doc_text
from scripts.data_v1_filters import (
    _prompts, _reserved, _STAFF_EXCLUDE_FILE, _tiny_entry, _tiny_shape, problem_family, problem_identity,
)
from scripts.decontaminate import build_index, doc_hits
from scripts.diagnostics.decision import _pinned_bytes, _pinned_receipt, digest
from scripts.diagnostics.runtime import _stable_file
from scripts.sft_selected_roster import _DOC_KEY, _read_roster

from .sft import CATALOG, format_raw_batches, locate_shards
from .sft_holdout import _manifest, _rows, canonical, require
from .tinygsm_full import family_key
from .tinygsm_source_proofs import norm
from .tinygsm_verified import _ROLE_RECIPE, _ROLE_SPEED

_ROOT = Path(__file__).resolve().parents[2]
_RELEASE_FILES = {"math_val.jsonl", "code_val.jsonl"}
_TYPED = frozenset({"triangle_area", "rectangle_area", "rectangle_perimeter", "rectangular_volume",
                    "square_side", "square_area", "rectangle_missing_width", "rectangle_missing_length",
                    "discount", "proportional_price"})
_FACT = r"([A-Z][a-z]{1,20}) has ([1-9][0-9]{0,6}) ([a-z]{2,18})\."
_PAIR = re.compile(_FACT + " " + _FACT
                   + r" How many ([a-z]{2,18}) do ([A-Z][a-z]{1,20}) and ([A-Z][a-z]{1,20}) have in total\?")
_COUNT_NOUNS = frozenset("apples balls bananas books coins crayons eggs marbles oranges pencils stickers tickets".split())
_PLAN_FIELDS = {"schema_version", "context", "train_rosters", "raw_sha256", "baseline", "repaired", "external",
                "staff_sha256", "release_sha256", "tokenizer_sha256", "token_bytes_sha256"}
_TRACE_FIELDS = {"schema_version", "plan_sha256", "roster_sha256", "metadata", "world_size", "eval_steps",
                 "microbatch", "batches", "denominator"}
_DENOMINATOR = ("scored_targets", "positive_byte_targets", "target_bytes")


def _fields(value, fields, label):
    require(isinstance(value, dict) and value.keys() == fields, f"wrong {label} fields")


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _version(value):
    require(type(value) is int and value == 1, "expected schema_version 1")


def _reference(value, relative_to):
    _fields(value, {"path", "sha256"}, "pinned file reference")
    require(isinstance(value["path"], str) and value["path"] and not Path(value["path"]).is_absolute()
            and digest(value["sha256"]), "expected relative path and full SHA-256")
    return relative_to.parent / value["path"], value["sha256"]


def _typed_key(question):
    """The measured closed task binder, without a text or answer fallback."""
    if match := _PAIR.fullmatch(question):
        a, x, unit, b, y, unit2, ask_unit, ask_a, ask_b = match.groups()
        if a != b and unit == unit2 == ask_unit and unit in _COUNT_NOUNS and {a, b} == {ask_a, ask_b}:
            return "named_addition", unit, tuple(sorted(((a, x), (b, y))))
    if len(question) > 400 or not question.isascii():
        return None
    key = family_key(question)
    if not isinstance(key, tuple):
        return None
    if key[0] in _TYPED:
        return key
    if key[0] == "recipe" and (match := _ROLE_RECIPE.fullmatch(norm(question))):
        return (*key, Fraction(match["quantity"]), int(match["den"]) if match["den"] else None)
    if key[0] == "speed" and (match := _ROLE_SPEED.fullmatch(norm(question))):
        return (*key, match["subject"].casefold(), bool(match["conditional"]), match["m"] is not None)
    return None


def _prompt_marks(prompt, typed):
    yield "exact_prompt_bytes", sha256(prompt.encode()).digest()
    yield "problem_identity", sha256(problem_identity(prompt).encode()).digest()
    yield "lexical_family", sha256(problem_family(prompt).encode()).digest()
    if typed is not None:
        yield "closed_typed_task", sha256(repr(typed).encode()).digest()


def _original_marks(key, rendered_digest, doc, source, raw):
    yield "stock_document_key", key
    yield "rendered_original", rendered_digest
    prompts = (raw["question"],) if source in {"gsm8k", "tinygsm"} else _prompts(doc)
    for prompt in prompts:
        yield from _prompt_marks(prompt, _typed_key(prompt))
    if source == "metamathqa":
        parent = raw["original_question"]
        require(isinstance(parent, str) and parent.strip(), "selected MetaMathQA original has no source parent")
        yield from _prompt_marks(parent, _typed_key(parent))


def _rosters(base, plan, plan_path, staff):
    require(isinstance(plan, list) and len(plan) >= 2, "pin two or more compared training rosters")
    by_alias, receipts = {}, {}
    for ref in plan:
        path, pin = _reference(ref, plan_path)
        require(pin not in receipts, "duplicate compared roster pin")
        fingerprints, rows = _read_roster(path, pin)
        counts = Counter()
        for row in rows:
            require(isinstance(row, list) and len(row) == 3 and isinstance(row[0], str)
                    and row[0] in fingerprints and _integer(row[1]) and isinstance(row[2], str)
                    and _DOC_KEY(row[2]), "invalid compared training locator")
            alias, ordinal, key = row
            fingerprint, needed = by_alias.setdefault(alias, (fingerprints[alias], {}))
            require(fingerprint == fingerprints[alias] and needed.setdefault(ordinal, key) == key,
                    "compared training roster locators disagree for the same alias")
            counts[alias] += 1
        receipts[pin] = {"occurrences": len(rows), "alias_occurrences": dict(counts), "source_fingerprints": fingerprints}

    by_source = defaultdict(lambda: defaultdict(set))
    for alias, (fingerprint, positions) in by_alias.items():
        root, counts, files, observed = _manifest(base, "sft", alias, fingerprint=fingerprint)
        manifest = _pinned_receipt(root / "manifest.json", observed["manifest_sha256"], kind="built manifest")
        require(manifest["pipeline_version"] == PIPELINE_VERSION, "incompatible built SFT pipeline version")
        source = manifest["spec"]["registry"]
        require(source in CATALOG and "train.jsonl" in files, "native roster has unsupported built source")
        for ordinal, _, doc in _rows(root, counts, files, "train", {}):
            if (key := positions.pop(ordinal, None)) is not None:
                require(doc_key(doc) == key, f"training document key mismatch at {alias}:{ordinal}")
                require(key not in staff and not any(_reserved(problem_family(q)) for q in _prompts(doc)),
                        f"training original is staff-excluded or reserved at {alias}:{ordinal}")
                by_source[source][key].add(sha256(canonical(doc)).digest())
        require(not positions, f"training roster ordinal is absent from {alias}")
    return by_source, receipts


def _raw_inventory(base, raw_sha256, sources):
    require(isinstance(raw_sha256, dict), "expected catalog shard SHA-256 mapping")
    inventory = {}
    for source in sorted(sources):
        for split in CATALOG[source][2]:
            paths = locate_shards(base, source, split)
            require(paths, f"missing approved raw shard inventory for {source}/{split}")
            for path in paths:
                label = f"{source}/{split}/{path.name}"
                require(digest(raw_sha256.get(label)), f"missing approved raw shard pin for {label}")
                inventory[label] = (source, split, path, raw_sha256[label])
    require(inventory.keys() == raw_sha256.keys(), "raw pins do not match the complete compared catalog inventory")
    return inventory


def _locators(value, inventory, allowed):
    require(isinstance(value, list) and value, "held membership must be a nonempty ordered list")
    result = []
    for row in value:
        require(isinstance(row, list) and len(row) == 2 and isinstance(row[0], str) and row[0] in inventory
                and inventory[row[0]][0] in allowed and _integer(row[1]), "invalid held original locator")
        result.append(tuple(row))
    require(len(set(result)) == len(result), "duplicate held original locator")
    return result


def _scan_originals(inventory, wanted, training):
    held, train_marks, parents = {}, set(), set()
    remaining = {(source, key, payload) for source, keys in training.items()
                 for key, payloads in keys.items() for payload in payloads}
    wanted_by_shard = defaultdict(set)
    for label, ordinal in wanted:
        wanted_by_shard[label].add(ordinal)
    for label, (source, split, path, pin) in inventory.items():
        _, _, _, module, cls_name, field = CATALOG[source]
        cls = getattr(import_module(f"tasks.{module}"), cls_name)
        keys = training.get(source, {})
        slots = wanted_by_shard[label]
        with _stable_file(path) as stream:
            checksum = sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(block)
            require(checksum.hexdigest() == pin, f"raw shard SHA-256 mismatch: {label}")
            stream.seek(0)
            if not slots and not keys:
                continue
            for _, _, batch in format_raw_batches(stream, source, split, cls.__new__(cls), field):
                for locator, raw, doc, _ in batch:
                    ordinal = locator["row_0_based"]
                    if doc is None:
                        continue
                    key = doc_key(doc)
                    if key not in keys and ordinal not in slots:
                        continue
                    payload = sha256(canonical(doc)).digest()
                    marks = frozenset(_original_marks(key, payload, doc, source, raw))
                    if key in keys:
                        # Check all stock-key counterparts, but demand at least one unchanged raw document join.
                        train_marks.update(marks)
                        remaining.discard((source, key, payload))
                        if source == "metamathqa":
                            parents.add((key, sha256(raw["original_question"].encode()).digest()))
                    if ordinal in slots:
                        held[label, ordinal] = (doc, raw["question"], key, marks)
    require(not remaining, f"{len(remaining)} compared training originals did not join unchanged raw documents")
    require(held.keys() == wanted, "a held original locator did not resolve to an approved raw document")
    return held, train_marks, len(parents)


@dataclass(frozen=True, slots=True)
class _Rendered:
    ids: list
    mask: list
    scope: str
    shape: str | None


def _render(tokenizer, doc, question, context, *, check_shape):
    shape = None
    if check_shape:
        section = _tiny_entry(doc["messages"][1]["content"])
        require(section is not None, "changed fitted reference has no original callable solution shape")
        shape = _tiny_shape(*section)
    ids, mask = tokenizer.render_conversation(doc, max_tokens=None)
    require(len(ids) == len(mask) <= context + 1 and not mask[0] and any(mask),
            "fitted original does not fit untruncated with positive assistant supervision")
    key = _typed_key(question)
    return _Rendered(ids, mask, key[0] if key is not None else "unsupported", shape)


def _denominator(targets, widths):
    scored = positive = size = 0
    for token in targets:
        if token >= 0:
            scored += 1
            width = widths[token]
            positive += width > 0
            size += width
    return dict(zip(_DENOMINATOR, (scored, positive, size), strict=True))


def _paid_tokens(row):
    return (token for token, pay in zip(row.ids[1:], row.mask[1:], strict=True) if pay)


def _dataset(rows, widths):
    return {"rows": len(rows), "rendered_extent": sum(len(row.ids) for row in rows),
            **_denominator((token for row in rows for token in _paid_tokens(row)), widths),
            "scopes": dict(Counter(row.scope for row in rows))}


def _repair(old_ids, new_ids, external_ids, held, train_marks, tokenizer, context, widths, staff, released):
    require(len(old_ids) == len(new_ids), "repaired fitted membership does not preserve question count")
    old_marks = set().union(*(held[loc][3] for loc in old_ids))
    external_marks = set().union(*(held[loc][3] for loc in external_ids))
    all_replacements, overlap_counts = set(), Counter()
    old_rows, new_rows, new_questions = [], [], set()
    changed = 0
    for slot, (old, new) in enumerate(zip(old_ids, new_ids, strict=True)):
        old_doc, old_q, _, old_keys = held[old]
        new_doc, new_q, new_key, new_keys = held[new]
        require(new_q.strip() not in new_questions, f"duplicate repaired original question at slot {slot}")
        new_questions.add(new_q.strip())
        hits = old_keys & train_marks
        overlap_counts.update({check for check, _ in hits})
        final_hits = new_keys & train_marks
        require(not final_hits, f"repaired held original crosses training at slot {slot}: "
                + ", ".join(sorted({check for check, _ in final_hits})))
        require(new_key not in staff and not doc_hits(doc_text(new_doc), released, NGRAM, NGRAM_SHORT),
                f"repaired original fails staff or release clearance at slot {slot}")
        old_row = _render(tokenizer, old_doc, old_q, context, check_shape=old != new)
        new_row = old_row
        if old != new:
            require(hits, f"repair changes an unaffected fitted slot {slot}")
            require(_reserved(problem_family(new_q)), f"replacement is not in the fixed reserve at slot {slot}")
            require(all(new_keys.isdisjoint(pool) for pool in (old_marks, external_marks, all_replacements)),
                    f"replacement overlaps an old fitted, external, or replacement original at slot {slot}")
            all_replacements.update(new_keys)
            new_row = _render(tokenizer, new_doc, new_q, context, check_shape=True)
            require((old_row.scope, old_row.shape) == (new_row.scope, new_row.shape),
                    f"replacement changes the closed scope or reference shape at slot {slot}")
            require(old_row.scope != "unsupported" or old_row.mask == new_row.mask,
                    f"unsupported-scope replacement changes the exact mask at slot {slot}")
            changed += 1
        old_rows.append(old_row)
        new_rows.append(new_row)
    require(len({held[loc][1].strip() for loc in old_ids}) == len(old_ids), "duplicate baseline fitted question")
    before, after = _dataset(old_rows, widths), _dataset(new_rows, widths)
    for name in ("rendered_extent", "scored_targets"):
        require(before[name] == after[name], f"repair changes exact aggregate {name}")
    return new_rows, {"baseline_dataset": before, "repaired_dataset": after, "changed_slots": changed,
                      "baseline_overlap_by_predicate": dict(overlap_counts), "known_repaired_train_overlap": 0}


def _packed_row(members, panel, context, bos):
    ids, mask = [], []
    for index in members:
        require(_integer(index) and index < len(panel), "observed evaluation used an original outside the repaired panel")
        row = panel[index]
        ids.extend(row.ids)
        mask.extend(row.mask)
    require(len(ids) <= context + 1, "observed originals do not fit together in their packed row")
    pad = context + 1 - len(ids)
    ids.extend([bos] * pad)
    mask.extend([0] * pad)
    return ids[:-1], [token if pay else -1 for token, pay in zip(ids[1:], mask[1:], strict=True)]


def _trace_batches(trace, panel, context, bos, widths):
    world, steps, microbatch = (trace[key] for key in ("world_size", "eval_steps", "microbatch"))
    require(all(_integer(n, 1) for n in (world, steps, microbatch)), "invalid observed evaluation geometry")
    batches = trace["batches"]
    require(isinstance(batches, list) and len(batches) == world * steps, "incomplete observed rank/batch coverage")
    observed, membership_hash, totals = Counter(), sha256(), Counter()
    for ordinal, batch in enumerate(batches):
        _fields(batch, {"rank", "step", "rows", "inputs_sha256", "targets_sha256"}, "trace batch")
        require(_integer(batch["rank"]) and _integer(batch["step"])
                and (batch["rank"], batch["step"]) == divmod(ordinal, steps), "wrong observed rank/batch order")
        rows = batch["rows"]
        require(isinstance(rows, list) and len(rows) == microbatch and all(isinstance(row, list) for row in rows),
                "wrong observed microbatch row count")
        inputs, targets = zip(*(_packed_row(row, panel, context, bos) for row in rows), strict=True)
        require(batch["inputs_sha256"] == sha256(canonical(inputs)).hexdigest()
                and batch["targets_sha256"] == sha256(canonical(targets)).hexdigest(),
                "observed batch tensors disagree with repaired original membership, order or masks")
        observed.update(index for row in rows for index in row)
        membership_hash.update(canonical(rows) + b"\n")
        totals.update(_denominator((token for row in targets for token in row), widths))
    claimed = trace["denominator"]
    _fields(claimed, set(_DENOMINATOR), "observed denominator")
    require(all(_integer(n) for n in claimed.values()) and claimed == dict(totals) and totals["target_bytes"] > 0,
            "observed evaluation denominator does not match the paid tensors")
    return {"paid_denominator": dict(totals), "ordered_membership_sha256": membership_hash.hexdigest(),
            "distinct_paid_originals": len(observed), "paid_placements": sum(observed.values()),
            "all_dataset_originals_paid_once": len(observed) == len(panel) and max(observed.values()) == 1,
            "world_size": world, "eval_steps": steps, "microbatch": microbatch}


def _check_trace(path, pin, panel, context, bos, widths, plan_pin, rosters):
    trace = _pinned_receipt(path, pin, kind="evaluation trace")
    _fields(trace, _TRACE_FIELDS, "evaluation trace")
    _version(trace["schema_version"])
    roster = trace["roster_sha256"]
    require(trace["plan_sha256"] == plan_pin and isinstance(roster, str) and roster in rosters,
            "observed evaluation trace does not bind a compared roster and the exact repaired plan")
    metadata_path, meta_pin = _reference(trace["metadata"], path)
    meta = _pinned_receipt(metadata_path, meta_pin, kind="SFT checkpoint metadata")
    stages = meta["compute_ledger"]["stages"]
    require(stages and stages[-1]["stage"] == "sft" and not any(stage["stage"] == "rl" for stage in stages)
            and meta["user_config"]["sft_roster_sha256"] == roster
            and stages[-1]["data"]["sft"] == rosters[roster]["source_fingerprints"]
            and _integer(meta["step"]) and meta["step"] == stages[-1]["step"]
            and meta["max_seq_len"] == context, "evaluation metadata does not bind a pre-RL SFT checkpoint and roster")
    return {"trace_sha256": pin, "checkpoint_metadata_sha256": meta_pin, "roster_sha256": roster,
            "checkpoint_step": meta["step"], **_trace_batches(trace, panel, context, bos, widths)}


def _trace_comparison(traces, rosters):
    by_step = defaultdict(dict)
    for trace in traces:
        at_step = by_step[trace["checkpoint_step"]]
        roster = trace["roster_sha256"]
        require(roster not in at_step, "multiple observation traces for one roster and checkpoint step")
        at_step[roster] = trace
    return {step: {"all_rosters_observed": arms.keys() == rosters.keys(),
                   "same_ordered_membership_and_denominator": (
                       len({(arm["world_size"], arm["eval_steps"], arm["microbatch"], arm["ordered_membership_sha256"],
                             tuple(arm["paid_denominator"][key] for key in _DENOMINATOR)) for arm in arms.values()}) == 1
                       if arms.keys() == rosters.keys() else None)} for step, arms in sorted(by_step.items())}


def _tokenizer(base, plan):
    import torch
    from nanochat.tokenizer import RustBPETokenizer

    directory = base / "tokenizer"
    raw = _pinned_bytes(directory / "tokenizer.pkl", plan["tokenizer_sha256"], kind="fixed tokenizer")
    tokenizer = RustBPETokenizer(pickle.loads(raw), "<|bos|>")
    raw = _pinned_bytes(directory / "token_bytes.pt", plan["token_bytes_sha256"], kind="fixed byte widths")
    widths = torch.load(BytesIO(raw), map_location="cpu", weights_only=True).tolist()
    require(isinstance(widths, list) and len(widths) == tokenizer.get_vocab_size()
            and all(_integer(width) for width in widths), "wrong fixed tokenizer byte table")
    return tokenizer, widths


def verify(base, path, pin, trace_files=()):
    """Read existing pinned inputs, verify the repaired diagnostic, and return aggregates only."""
    plan = _pinned_receipt(path, pin, kind="frozen fitted holdout plan")
    _fields(plan, _PLAN_FIELDS, "frozen fitted holdout plan")
    _version(plan["schema_version"])
    context = plan["context"]
    require(_integer(context, 2), "context must be at least two tokens")
    staff_sources = _pinned_receipt(_STAFF_EXCLUDE_FILE, plan["staff_sha256"], kind="staff exclusion")
    staff = set().union(*staff_sources["sources"].values())
    training, rosters = _rosters(base, plan["train_rosters"], path, staff)
    inventory = _raw_inventory(base, plan["raw_sha256"], training.keys() | {"tinygsm", "gsm8k"})
    old, new, external = (_locators(plan[key], inventory, allowed) for key, allowed in
                          (("baseline", {"tinygsm"}), ("repaired", {"tinygsm"}), ("external", {"tinygsm", "gsm8k"})))
    held, train_marks, parents = _scan_originals(inventory, set(old) | set(new) | set(external), training)
    release = plan["release_sha256"]
    _fields(release, _RELEASE_FILES, "stock release pins")
    items = []
    for name, release_pin in sorted(release.items()):
        data = _pinned_bytes(_ROOT / "data" / "val" / name, release_pin, kind="stock release")
        items.extend(json.loads(line) for line in data.splitlines() if line.strip())
    released = build_index(items, NGRAM, NGRAM_SHORT)
    tokenizer, widths = _tokenizer(base, plan)
    panel, audit = _repair(old, new, external, held, train_marks, tokenizer, context, widths, staff, released)
    traces = [_check_trace(trace_path, trace_pin, panel, context, tokenizer.get_bos_token_id(), widths, pin, rosters)
              for trace_path, trace_pin in trace_files]
    return {"scheme": "independent_pre_rl_fitted_diagnostic", "plan_sha256": pin, "context": context,
            "compared_training_rosters": rosters, "raw_joined_stock_keys": {k: len(v) for k, v in training.items()},
            "checked_metamath_parent_identities": parents, "external_originals_screened_for_replacement": len(external),
            **audit,
            "evaluation": {"status": "pinned_traces_verified" if traces else "not_observed",
                           "traces": traces, "comparisons_by_checkpoint_step": _trace_comparison(traces, rosters)},
            "scope": "Measured document, exact-prompt, lexical-family and closed typed-task overlap only. "
                     "No stock fitted BPB, raw program execution, answer adjudication, arbitrary paraphrase, PT or RL claim."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--trace", nargs=2, action="append", default=[], metavar=("FILE", "SHA256"))
    args = parser.parse_args(argv)
    try:
        result = verify(args.base_dir, args.plan, args.plan_sha256, [(Path(p), h) for p, h in args.trace])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"rejected: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
