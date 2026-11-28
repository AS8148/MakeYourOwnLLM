"""Development-only prompt measurements, prelaunch binding, and paired item analysis."""

from bisect import insort
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from operator import itemgetter
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import decision as official
from .decision import count, digest, require, text


_RENDERER_PATHS = ("tasks/eval_suite.py", "solvers/default.py", "nanochat/inference.py", "nanochat/tokenizer.py")
_AXES = ("prompt_tokens", "constraint_distance_chars", "operation_count", "carry", "conditional")
_TIERS = ("low", "high", "middle", "unknown")


def _renderer_pins():
    return {name: official._COURSE_FILES[name] for name in _RENDERER_PATHS}


def _pinned_bytes(path, pin):
    require(digest(pin), f"{path}: expected SHA-256 pin")
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == pin, f"strata artifact digest mismatch: {path}")
    return payload


def _pinned_object(path, pin):
    value = official._decode(_pinned_bytes(path, pin))
    require(isinstance(value, dict), f"{path}: expected JSON object")
    return value


def _identity(key):
    subset, item_id = key
    family, name = subset.split("/", 1)
    return {"family": family, "subset": name, "id": item_id}


def _annotations(path, pin, panel):
    doc = _pinned_object(path, pin)
    require(doc.get("schema_version") == 1 and doc.get("panel_sha256") == panel["panel_sha256"]
            and isinstance(doc.get("items"), list), "annotations must name the exact development panel")
    rows = {}
    membership = {s: set(ids) for s, ids in panel["membership"].items()}
    for row in doc["items"]:
        key = official._key(row)
        require(key not in rows and key[1] in membership[key[0]], f"non-development or duplicate annotation: {key}")
        require(row.keys() <= {"family", "subset", "id", "constraints", "operations", "carry", "conditional", "note"}
                and text(row.get("note")), f"invalid annotation fields or missing note: {key}")
        operations = row.get("operations")
        require(operations is None or isinstance(operations, list) and all(text(op) for op in operations),
                f"expected null or an explicit ordered operation list: {key}")
        require(all(row.get(axis) is None or type(row[axis]) is bool for axis in ("carry", "conditional")),
                f"expected bool or null carry/conditional annotation: {key}")
        rows[key] = row
    return rows


def _annotation_features(annotation, question, key):
    spans = annotation.get("constraints")
    if spans is not None:
        require(isinstance(spans, list), f"expected null or an explicit constraint span list: {key}")
        for span in spans:
            require(isinstance(span, dict) and set(span) == {"start", "end", "text"}
                    and count(span["start"]) and count(span["end"])
                    and 0 <= span["start"] < span["end"] <= len(question)
                    and text(span["text"]) and question[span["start"]:span["end"]] == span["text"],
                    f"constraint span does not exactly match the released question: {key}")
    operations = annotation.get("operations")
    return {
        # Character proxy from the earliest annotated constraint end to the user-message end.
        # Not a token span, an attention-window distance, or a claim that other constraints are absent.
        "constraint_distance_chars": len(question) - min(span["end"] for span in spans) if spans else None,
        "operation_count": len(operations) if operations is not None else None,
        "carry": annotation.get("carry"), "conditional": annotation.get("conditional"),
    }


def _focused_tokenizer_sha256():
    from .release import SEAL_SHA256

    root = Path(__file__).resolve().parents[2]
    return _pinned_object(root / "configs/data/focused.lock.json", SEAL_SHA256)["tokenizer_sha256"]


def _trusted_tokenizer(path, pin):
    import pickle

    from nanochat.tokenizer import RustBPETokenizer

    require(pin == _focused_tokenizer_sha256(), "item strata require the exact trusted focused-lock tokenizer")
    # Deserialize only the exact reviewed tokenizer bytes, not any caller-supplied hash match.
    return RustBPETokenizer(pickle.loads(_pinned_bytes(path, pin)), "<|bos|>")


@contextmanager
def _cpu_offline_imports():
    import torch

    # FA3 detection runs at import time. Hide CUDA even if PyTorch has already initialized it.
    with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
                                  "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}),
          patch.object(torch.cuda, "is_available", return_value=False)):
        yield


def _chat_renderer(tokenizer):
    with _cpu_offline_imports():
        from nanochat.inference import MeteredLM
    return partial(MeteredLM.render_chat, SimpleNamespace(tokenizer=tokenizer))


def _renderer(path, pin):
    tokenizer = _trusted_tokenizer(path, pin)
    render_chat = _chat_renderer(tokenizer)

    def render(question):
        tokens = len(render_chat(question))
        # render_for_completion caps the priming conversation at 2048 and then adds assistant_start.
        truncated = tokens == 2049 and len(tokenizer.encode(question)) + 3 > 2048
        return tokens, truncated

    return render


def prepare(args):
    """Render the frozen development questions without loading a model, generating, or scoring."""
    from .runtime import source_revision

    frozen, bodies = official.build_partitions(args.released)
    panel = frozen["panels"]["development"]
    annotations = _annotations(args.annotations, args.annotations_sha256, panel)
    renderer_sources = official.check_course_files(_RENDERER_PATHS)
    render = _renderer(args.tokenizer, args.tokenizer_sha256)
    revision = source_revision()
    require(text(revision), "could not identify source revision")
    items = []
    for body in bodies["development"].values():
        for row, _ in official._jsonl(body):
            key = official._key(row)
            question = row["question"]
            require(isinstance(question, str), f"invalid released question: {key}")
            annotation = annotations.get(key)
            features = _annotation_features(annotation or {}, question, key)
            prompt_tokens, truncated = render(question)
            items.append(dict(_identity(key), annotation=annotation, prompt_tokens=prompt_tokens,
                              renderer_truncated=truncated, **features))
    items.sort(key=official._key)
    return official._receipt(args, "item-strata", "fixed_rendered_development_prompts_and_operator_annotations",
                            panel="development", panel_sha256=panel["panel_sha256"], source_revision=revision,
                            renderer_sources_sha256=renderer_sources, tokenizer_sha256=args.tokenizer_sha256,
                            annotations_sha256=args.annotations_sha256, items=items)


def load(base, slot, panel, revision, *, tables=None):
    """Read pinned plan/table bytes, retaining only the declared contrast's memberships."""
    path = base / slot["manifest"]
    plan_pin = slot.get("manifest_sha256")
    plan = _pinned_object(path, plan_pin)
    bound = {"schema_version": 1, "panel": "development", "panel_sha256": panel["panel_sha256"],
             "source_revision": revision}
    require(all(plan.get(k) == v for k, v in bound.items()), "strata prerun panel or source differs")
    declared = plan.get("declared_at_utc")
    require(text(declared) and declared.endswith("Z") and "T" in declared
            and datetime.fromisoformat(declared[:-1] + "+00:00") <= datetime.now(timezone.utc)
            and plan.get("attested_before_outcomes") is True and text(plan.get("contrast_id")),
            "strata prerun requires a UTC declaration and operator chronology attestation")
    contrast = plan["contrast"]
    low, high = contrast.get("low_max"), contrast.get("high_min")
    axis, subset = contrast.get("axis"), contrast.get("subset")
    require(set(contrast) == {"subset", "axis", "low_max", "high_min", "min_items"}
            and subset in panel["membership"] and axis in _AXES and count(low) and count(high) and low < high
            and count(contrast.get("min_items")) and contrast["min_items"] >= 2
            and (axis not in {"carry", "conditional"} or (low, high) == (0, 1)),
            "invalid predeclared item-strata contrast")
    require("loop_examples_sha256" not in plan or axis == "operation_count" and digest(plan["loop_examples_sha256"]),
            "loop examples require an operation-count contrast and a SHA-256 pin")
    if "max_relative_flop_gap" in plan:
        gap = plan["max_relative_flop_gap"]
        require(axis == "operation_count" and official.number(gap) and gap < 1,
                "relative FLOP gap must be predeclared in [0, 1) for an operation-count contrast")
    pairs = plan["pairs"]
    require(isinstance(pairs, list) and pairs and all(type(pair.get("seed")) is int and pair["seed"] in (42, 137, 271)
            and official.checkpoint_id(pair.get("reference")) and official.checkpoint_id(pair.get("candidate"))
            and pair["reference"] != pair["candidate"] and set(pair) == {"seed", "reference", "candidate"}
            for pair in pairs) and len({pair["seed"] for pair in pairs}) == len(pairs), "invalid predeclared strata pairs")
    checkpoints = {pair[role] for pair in pairs for role in ("reference", "candidate")}
    require(len(checkpoints) == 2 * len(pairs), "strata checkpoint IDs cannot be reused across declared seeds")
    strata_slot = plan["strata"]
    strata_pin = strata_slot.get("receipt_sha256")
    table_key = ((path.parent / strata_slot["receipt"]).resolve(), strata_pin)
    if tables is None:
        tables = {}
    if table_key not in tables:
        tables[table_key] = _pinned_object(*table_key)
    strata = tables[table_key]
    require(all(strata.get(k) == v for k, v in bound.items()) and strata.get("tool") == "item-strata"
            and strata.get("status") == "ok" and strata.get("renderer_sources_sha256") == _renderer_pins()
            and strata.get("tokenizer_sha256") == _focused_tokenizer_sha256()
            and digest(strata.get("annotations_sha256")) and isinstance(strata.get("items"), list),
            "item strata receipt panel, source, or pins differ")
    expected = {(s, i) for s, ids in panel["membership"].items() for i in ids}
    seen = set()
    members = {}
    for item in strata["items"]:
        key = official._key(item)
        require(key in expected and key not in seen, f"non-development or duplicate stratum item: {key}")
        seen.add(key)
        n = item.get("prompt_tokens")
        require(count(n) and 0 < n <= 2049 and type(item.get("renderer_truncated")) is bool
                and (not item["renderer_truncated"] or n == 2049), f"invalid rendered prompt measurement: {key}")
        if key[0] != subset:
            continue
        value = item[axis]
        require(value is None or (type(value) is bool if axis in {"carry", "conditional"} else count(value)),
                f"invalid contrast axis value: {key}")
        tier = "unknown" if value is None else "low" if value <= low else "high" if value >= high else "middle"
        members[key] = (tier, value, n, item["renderer_truncated"])
    require(seen == expected, "item-strata receipt is missing frozen development prompt rows")
    binding = {"manifest_sha256": plan_pin, "strata_sha256": strata_pin,
               "annotations_sha256": strata["annotations_sha256"], "tokenizer_sha256": strata["tokenizer_sha256"]}
    return plan, binding, members


def launch_binding(args, panel, revision, ident, snapshot):
    manifest = getattr(args, "strata_prerun", None)
    pin = getattr(args, "strata_prerun_sha256", None)
    plural = getattr(args, "strata_preruns", None) or []
    require((manifest is None) == (pin is None), "strata prerun requires both manifest and SHA-256")
    require(manifest is None or not plural, "use either singular or repeatable strata prerun pins")
    slots = plural or ([(manifest, pin)] if manifest is not None else [])
    if not slots:
        return {}
    require(args.panel == "development", "item strata are development only")
    bindings, contrast_ids, tables = {}, set(), {}
    for path, pin in slots:
        require(digest(pin) and pin not in bindings, "duplicate or invalid strata prerun SHA-256")
        plan, binding, _ = load(Path(), {"manifest": path, "manifest_sha256": pin}, panel, revision, tables=tables)
        require(plan["contrast_id"] not in contrast_ids, "duplicate strata contrast ID on one official launch")
        require(any(ident in (pair["candidate"], pair["reference"]) for pair in plan["pairs"]),
                "official launch checkpoint was not declared in the strata prerun")
        require(snapshot["tokenizer"]["sha256"] == binding["tokenizer_sha256"], "strata tokenizer differs from the launch")
        contrast_ids.add(plan["contrast_id"])
        bindings[pin] = binding
    metadata = _pinned_object(Path(snapshot["metadata"]["path"]), snapshot["metadata"]["sha256"])
    length = (metadata.get("model_config") or {}).get("sequence_len")
    fields = {"model_context_tokens": length if count(length) and length > 0 else None}
    if len(bindings) == 1:
        return dict(fields, strata_binding=next(iter(bindings.values())))
    return dict(fields, strata_bindings=bindings)


def matches_launch(arm, binding):
    plural = arm.get("strata_bindings")
    singular = arm.get("strata_binding")
    if plural is not None and (singular is not None or not isinstance(plural, dict)):
        return False
    observed = singular if plural is None else plural.get(binding["manifest_sha256"])
    context = arm.get("model_context_tokens")
    return (observed == binding and arm["source_and_tokenizer"]["tokenizer_sha256"] == binding["tokenizer_sha256"]
            and (context is None or count(context) and context > 0))


def compare_seed(members, arms, rows, seed, slots, base, *, include_items=False):
    from .diagnosis import _MAX_REPLAY_BATCHES, _MAX_TARGETS

    # One distinct native replay batch at most per target.
    target_limit = min(_MAX_TARGETS, _MAX_REPLAY_BATCHES)
    launches = tuple(str((base / slot["launch"]["receipt"]).resolve()) for slot in slots)
    reference, candidate = arms
    left, right = rows
    items = [] if include_items else None
    lengths = {"reference": reference["model_context_tokens"], "candidate": candidate["model_context_tokens"]}
    layout = candidate["layout"]
    cells = {tier: {"n": 0, "wins": 0, "losses": 0, "context_headroom_limited": 0, "renderer_truncated": 0,
                    "output_transitions": Counter(), "failure_transitions": Counter(),
                    "regression_targets": [], "reference_regression_targets": []} for tier in _TIERS}
    transitions = {subset: Counter() for subset in official.SUBSETS}
    caps_known = all(v is not None for v in lengths.values())
    tight_context = min(lengths.values()) if caps_known else None
    cap = official.OFFICIAL_CONFIG["max_new_tokens"]
    target_id = itemgetter("id")
    for key, old in left.items():
        new = right[key]
        member = members.get(key)
        if member is None:
            transitions[key[0]][f"{official._failure(old)} -> {official._failure(new)}"] += 1
            continue
        tier, value, n, truncated = member
        if items is not None:
            items.append(dict(_identity(key), tier=tier, value=value, prompt_tokens=n, renderer_truncated=truncated,
                              reference_correct=old["correct"], candidate_correct=new["correct"]))
        output_a, output_b = official._output_state(old), official._output_state(new)
        failure_a, failure_b = official._failure(old, output_a), official._failure(new, output_b)
        transition = f"{failure_a} -> {failure_b}"
        transitions[key[0]][transition] += 1
        cell = cells[tier]
        cell["n"] += 1
        cell["output_transitions"][f"{output_a} -> {output_b}"] += 1
        cell["failure_transitions"][transition] += 1
        cell["renderer_truncated"] += truncated
        cell["context_headroom_limited"] += tight_context is not None and tight_context - n < cap
        difference = new["correct"] - old["correct"]
        if not difference:
            continue
        counter, target = ("losses", "regression_targets") if difference < 0 else ("wins", "reference_regression_targets")
        cell[counter] += 1
        targets = cell[target]
        if len(targets) < target_limit or key[1] < targets[-1]["id"]:
            idx = int(difference < 0)
            arm = arms[idx]
            target_row = dict(_identity(key), value=value, prompt_tokens=n, checkpoint_id=arm["checkpoint_id"],
                              checkpoint_sha256=arm["checkpoint_sha256"], launch_sha256=arm["launch_sha256"],
                              launch=launches[idx],
                              output_transition=[output_a, output_b], failure_transition=[failure_a, failure_b])
            insort(targets, target_row, key=target_id)
            if len(targets) > target_limit:
                targets.pop()
    for cell in cells.values():
        n = cell["n"]
        cell.update(ties=n - cell["wins"] - cell["losses"], delta=(cell["wins"] - cell["losses"]) / n if n else None)
        if not caps_known:
            cell["context_headroom_limited"] = None
        for field in ("output_transitions", "failure_transitions"):
            cell[field] = dict(cell[field])
    return {"seed": seed, "cells": cells, **({"items": sorted(items, key=official._key)} if items is not None else {}),
            "model_context_tokens": lengths, "layout": layout,
            "target_replay_scope": "single_rank_launch_replay_subject_to_diagnose_checks" if layout["world_size"] == 1
            else "archived_rows_only_single_rank_replay_not_available"}, transitions


def report(plan, binding, seeds):
    contrast = plan["contrast"]
    minimum = contrast["min_items"]
    direction = None
    if not seeds or not any(s["cells"][tier]["n"] for s in seeds for tier in ("low", "high")):
        status = "no_membership"
    elif any(s["cells"][tier]["n"] < minimum for s in seeds for tier in ("low", "high")):
        status = "sparse"
    elif any(s["cells"][tier]["context_headroom_limited"] != 0 or s["cells"][tier]["renderer_truncated"]
             for s in seeds for tier in ("low", "high")):
        status = "context_or_rendering_confounded"
    else:
        status = "no_consistent_opposition"
        for loss, gain in (("high", "low"), ("low", "high")):
            if all(s["cells"][loss]["delta"] < 0 < s["cells"][gain]["delta"] for s in seeds):
                status, direction = "opposite_directions", loss
                break
    return {"scope": "descriptive_predeclared_development_item_contrast", "binding": binding,
            "chronology": {"declared_at_utc": plan["declared_at_utc"], "operator_attested_before_outcomes": True,
                           "matched_archived_launch_bindings": True, "independent_chronology_proven": False},
            "contrast_id": plan["contrast_id"], "contrast": contrast, "status": status, "candidate_loss_tier": direction,
            **{field: plan[field] for field in ("loop_examples_sha256", "max_relative_flop_gap") if field in plan},
            "seeds": seeds, "limitations": "Within one official subset. Unknown annotations stay separate. "
            "Extraction and standalone syntax are not execution evidence. Context headroom is a cap calculation, "
            "not an observed termination. Opposite directions warrant localization, not causal attribution or promotion."}


def next_evidence(trial, paired, seed_row):
    pin = trial.get("strata_prerun_sha256")
    if pin is None:
        return None
    require(digest(pin), "after-round strata prerun requires a SHA-256 pin")
    evidence = paired.get("item_strata") if paired else None
    if not evidence:
        return {"status": "not_observed", "manifest_sha256": pin}
    require(evidence["binding"]["manifest_sha256"] == pin,
            "after-round strata prerun SHA differs from the declared trial")
    # Orientation was frozen with the declaration, so do not reinterpret it for the reference trial.
    if seed_row["candidate"]["checkpoint_id"] != trial["checkpoint_id"]:
        return None
    tier = evidence["candidate_loss_tier"]
    seed = next((s for s in evidence["seeds"] if s["seed"] == seed_row["seed"]), None)
    require(seed is not None, "after-round strata evidence lacks the declared seed-42 paired rows")
    targets = seed["cells"][tier]["regression_targets"] if tier is not None else []
    return {"status": evidence["status"], "manifest_sha256": pin, "contrast": evidence["contrast"],
            "candidate_loss_tier": tier, "targets": targets, "target_replay_scope": seed["target_replay_scope"]}
