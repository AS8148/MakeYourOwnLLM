"""Transpose selected TinyGSM originals to repair proved defects in a verified native SFT prefix."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
import os
from pathlib import Path
import pickle

import numpy as np

from nanochat.datapipe import doc_key, read_manifest, sha256_file
from nanochat.sft_packing import SFTPackingState
from nanochat.tokenizer import RustBPETokenizer
from scripts.data_v1_filters import _MBPP_TEST_MARKER, _PYTHON_MATH_PREFIX, _STAFF_EXCLUDE_FILE, problem_family
from scripts.data_v1_sft import ExactSFTStream
from scripts.sft_selected_roster import add_roster_arguments, build_sft_roster, sft_roster_options
from scripts.sft_validation import match_validation

from .qwen_sft_preflight import _held, _new_private_file, _tiny_turns
from .qwen_sft_selection import _checked_bytes, _hash, _hash_set, _json, _load
from .tinygsm_paid_closure import attests_scalar_reference, has_separate_required_scalars
from .tinygsm_paid_domain import paid_domain_contradiction
from .tinygsm_static_other import NumericReturn, extended_numeric_return

_ATTESTED_SCOPE = "attested_standalone_tiny"


@dataclass(frozen=True)
class _Layout:
    seq_len: int
    microbatch: int
    batch_size: int
    world_size: int
    early_iterations: int
    final_iterations: int

    def __post_init__(self):
        if self.seq_len < 2 or min(self.microbatch, self.batch_size, self.world_size) < 1:
            raise ValueError("require context >= 2 and positive batch sizes and world size")
        if self.batch_size % (self.microbatch * self.world_size):
            raise ValueError("--batch-size must be a multiple of --device-batch-size x --world-size")
        if not 0 <= self.early_iterations < self.final_iterations:
            raise ValueError("require 0 <= early iterations < final iterations")

    @property
    def accumulation(self):
        return self.batch_size // (self.microbatch * self.world_size)


@dataclass(frozen=True, slots=True)
class _Placement:
    index: int
    charge: int
    scored: int
    truncated: bool


@dataclass(frozen=True, slots=True)
class _Swap:
    donor: int
    reserve: int
    rendered_extent: int
    shifted_mask_sha256: str


class _Placements:
    """Observe the packer's placements; commit only batches from a full native update."""

    def __init__(self):
        self.pending = []
        self.staged = []

    def stage_placement(self, *fields):
        self.pending.append(_Placement(*fields))

    def stage_batch(self, _inputs, _targets):
        self.staged.append(self.pending)
        self.pending = []

    def paid(self, stream, step):
        batches = stream.read_update(step)
        staged, self.staged = self.staged, []
        return zip(batches, staged, strict=True)


def _stream(dataset, tokenizer, layout, rank, placements):
    return ExactSFTStream(
        dataset, tokenizer, seq_len=layout.seq_len, microbatch=layout.microbatch,
        rank=rank, world_size=layout.world_size, accumulation=layout.accumulation,
        num_iterations=layout.final_iterations, device="cpu", state=SFTPackingState(), exposure=placements,
    )


def _paid_totals(lanes, positions):
    return {
        "positions": positions,
        "padding_positions": positions - sum(lane[0] for lane in lanes.values()),
        "lanes": {alias: dict(zip(("charged_positions", "scored_targets", "placed_occurrences",
                                  "truncated_occurrences"), totals, strict=True)) for alias, totals in lanes.items()},
    }


def _survey(dataset, tokenizer, rows, aliases, layout):
    paid, by_rank = {}, []
    update_positions = layout.accumulation * layout.microbatch * layout.seq_len
    for rank in range(layout.world_size):
        placements = _Placements()
        stream = _stream(dataset, tokenizer, layout, rank, placements)
        digest = sha256(b"native-sft-early-input-target-ids-v1\0")
        lanes = {alias: [0, 0, 0, 0] for alias in aliases}
        early = _paid_totals(lanes, 0)
        try:
            for step in range(layout.final_iterations):
                for micro, ((inputs, targets), events) in enumerate(placements.paid(stream, step)):
                    if step < layout.early_iterations:
                        digest.update(memoryview(inputs.numpy().astype("<i4", copy=False)).cast("B"))
                        digest.update(memoryview(targets.numpy().astype("<i8", copy=False)).cast("B"))
                    for order, event in enumerate(events):
                        if event.index in paid or event.index % layout.world_size != rank:
                            raise ValueError("native finite SFT paid an occurrence twice or on the wrong rank")
                        paid[event.index] = (step, micro, order, event)
                        lane = lanes[rows[event.index][0]]
                        lane[0] += event.charge
                        lane[1] += event.scored
                        lane[2] += 1
                        lane[3] += event.truncated
                if step + 1 == layout.early_iterations:
                    early = _paid_totals(lanes, update_positions * (step + 1))
        finally:
            stream.close()
        by_rank.append({"rank": rank, "early_input_target_sha256": digest.hexdigest(), "early_paid": early,
                        "final_paid": _paid_totals(lanes, update_positions * layout.final_iterations)})
    return paid, by_rank


def _prompt_marks(prompt):
    bare = prompt.removeprefix(_PYTHON_MATH_PREFIX).partition(_MBPP_TEST_MARKER)[0]
    exact = tuple(sha256(x.encode()).hexdigest() for x in (bare.strip(" \t\r\n"), bare.strip()))
    return exact, sha256(problem_family(prompt).encode()).hexdigest()


def _protection(held_sources, validation, rows):
    held_questions, held_families, pins = _held(held_sources)
    native_keys, native_questions, native_families = set(), set(), set()
    native = {}
    for task in validation.tasks:
        path = Path(task.filepath)
        native[path.parent.name] = {"val_sha256": sha256_file(path), "rows": len(task)}
        for index in range(len(task)):
            doc = task[index]
            native_keys.add(doc_key(doc))
            for message in doc["messages"]:
                if message["role"] == "user":
                    exact, family = _prompt_marks(message["content"])
                    native_questions.update(exact)
                    native_families.add(family)
    locked_keys, protected_families = set(), set()
    for label, path, pin in held_sources:
        # _held validates the common inventory; the full fitted layouts can also
        # pin locked rows and native/optional train families independently of this order.
        value = _load(_checked_bytes(path, pin, f"held layout {label}"))
        protected_families.update(_hash_set(value.get("native_and_optional_families", []), "protected train families"))
        locks, fitted = value.get("locked", []), value.get("rows", [])
        if not isinstance(locks, list) or not isinstance(fitted, list) or any(
            type(i) is not int or not 0 <= i < len(fitted) for i in locks
        ) or len(set(locks)) != len(locks):
            raise ValueError(f"invalid locked occurrence inventory in held layout {label}")
        for index in locks:
            row = fitted[index]
            if not isinstance(row, list) or not row or not _hash(row[0], 40):
                raise ValueError(f"invalid locked stock document key in held layout {label}")
            locked_keys.add(row[0])
    matched = sum(key in locked_keys for _, _, key in rows)
    receipt = {
        "independent_layout_sha256": pins, "stock_fitted_validation": native,
        "independent_held_exact_questions": len(held_questions), "independent_held_families": len(held_families),
        "stock_fitted_document_keys": len(native_keys), "stock_fitted_exact_questions": len(native_questions),
        "stock_fitted_families": len(native_families), "protected_train_families": len(protected_families),
        "locked_control_keys": len(locked_keys), "matched_locked_occurrences": matched,
        "staff_exclusions_sha256": sha256_file(_STAFF_EXCLUDE_FILE),
    }
    return (native_keys, held_questions | native_questions, held_families | native_families,
            locked_keys, protected_families), receipt


def _protection_reason(key, exact, family, guards):
    held_keys, held_questions, held_families, locked, protected_families = guards
    if key in held_keys or family in held_families or not held_questions.isdisjoint(exact):
        return "held_overlap"
    if key in locked:
        return "locked_control"
    if family in protected_families:
        return "protected_family"
    return None


def _geometry(tokenizer, doc, seq_len):
    ids, mask = tokenizer.render_conversation(doc, max_tokens=None)
    if not 1 < len(ids) <= seq_len + 1 or not any(mask) or mask[0]:
        return None
    return len(ids), bytes(mask[1:])


def _tiny_material(doc):
    try:
        return _tiny_turns(doc)
    except ValueError:
        return None


def _slate(dataset, tokenizer, rows, tiny_aliases, paid, guards, layout):
    eligible, families = [], Counter()
    counts = Counter(dict.fromkeys((
        "selected_tiny", "noncanonical_tiny", "held_overlap", "locked_or_protected_family",
        "repeated_selected_tiny_family", "eligible_unpaid", "early_or_not_complete_and_scored",
        "donor_not_proven", "certified_donors", "attested_exact_geometry_reserves",
        "matching_reserves_not_attested",
    ), 0))
    for index, (alias, _, key) in enumerate(rows):
        if alias not in tiny_aliases:
            continue
        counts["selected_tiny"] += 1
        doc = dataset[index]
        material = _tiny_material(doc)
        if material is None:
            # Malformed endpoints still contribute to protected family multiplicity.
            for family in {problem_family(m["content"]) for m in doc["messages"] if m["role"] == "user"}:
                families[sha256(family.encode()).hexdigest()] += 1
            counts["noncanonical_tiny"] += 1
            continue
        question, _ = material
        exact, family = _prompt_marks(question)
        families[family] += 1
        if reason := _protection_reason(key, exact, family, guards):
            counts[reason if reason == "held_overlap" else "locked_or_protected_family"] += 1
        else:
            eligible.append((index, alias, family))

    donors, unpaid, proofs = defaultdict(list), [], {}
    for index, alias, family in eligible:
        if families[family] != 1:
            counts["repeated_selected_tiny_family"] += 1
        elif index not in paid:
            unpaid.append((index, alias))
            counts["eligible_unpaid"] += 1
        else:
            step, _, _, event = paid[index]
            if step < layout.early_iterations or event.truncated or not event.scored:
                counts["early_or_not_complete_and_scored"] += 1
                continue
            doc = dataset[index]
            question, response = _tiny_turns(doc)
            if has_separate_required_scalars(question) and isinstance(extended_numeric_return(response), NumericReturn):
                proof = "task_closure"
            else:
                proof = paid_domain_contradiction(question, response)
            if proof is None:
                counts["donor_not_proven"] += 1
                continue
            proofs[index] = proof
            counts["certified_donors"] += 1
            if geometry := _geometry(tokenizer, doc, layout.seq_len):
                donors[(alias, geometry)].append(index)

    if not donors:
        return [], counts, proofs
    wanted_aliases = {alias for alias, _ in donors}
    reserves = defaultdict(deque)
    for index, alias in unpaid:
        if alias not in wanted_aliases:
            continue
        doc = dataset[index]
        signature = (alias, _geometry(tokenizer, doc, layout.seq_len))
        if signature not in donors:
            continue
        question, response = _tiny_turns(doc)
        if attests_scalar_reference(question, response):
            reserves[signature].append(index)
            counts["attested_exact_geometry_reserves"] += 1
        else:
            counts["matching_reserves_not_attested"] += 1

    def paid_order(index):
        step, micro, order, _ = paid[index]
        return step, micro, order, index

    swaps = []
    for signature, group in donors.items():
        if matched := reserves.get(signature):
            extent, mask = signature[1]
            mask_pin = sha256(mask).hexdigest()
            for donor, reserve in zip(sorted(group, key=paid_order), matched):
                swaps.append(_Swap(donor, reserve, extent, mask_pin))
    swaps.sort(key=lambda swap: paid_order(swap.donor))
    return swaps, counts, proofs


class _Transposed:
    def __init__(self, dataset, permutation):
        self.dataset = dataset
        self.permutation = permutation

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[self.permutation.get(index, index)]


def _account_batch(old, new, events, donors, layout, bos, spill, affected):
    before_x, before_y = (tensor.numpy() for tensor in old)
    after_x, after_y = (tensor.numpy() for tensor in new)
    active = before_y != -1
    if not np.array_equal(active, after_y != -1):
        raise ValueError("joint native replay changed a shifted loss mask")
    changed = before_x != after_x
    causal = np.logical_or.accumulate(changed, axis=1)
    different_targets = before_y != after_y
    row = offset = scored = 0
    preceding_donors = []
    for event in events:
        # Native charges cover all input columns except padding. A conversation
        # moved to the next row only when its extent could not fit the prior row;
        # clipping one final shifted position does not hide that boundary.
        if not 0 < event.charge <= layout.seq_len:
            raise ValueError("invalid native placement charge")
        if offset + event.charge > layout.seq_len:
            if (before_x[row, offset:] != bos).any():
                raise ValueError("native placement charges leave nonpadding inputs outside packed spans")
            row, offset = row + 1, 0
            preceding_donors.clear()
        if row >= layout.microbatch:
            raise ValueError("native placement charge extends beyond the packed batch")
        end = offset + event.charge
        if (before_x[row, offset] != bos or after_x[row, offset] != bos
                or (before_x[row, offset + 1:end] == bos).any()):
            raise ValueError("native placement charge does not delimit one packed conversation")
        positions = (row, slice(offset, end))
        mask = active[positions]
        if np.count_nonzero(mask) != event.scored:
            raise ValueError("native placement scored targets do not match its packed span")
        scored += event.scored
        changed_context = int(np.count_nonzero(mask & causal[positions]))
        if event.index in donors:
            if event.truncated or event.charge != min(donors[event.index], layout.seq_len - offset):
                raise ValueError("paid donor charge does not match its certified rendered extent")
            spill["replacement_scored_targets"] += event.scored
            spill["replacement_scored_targets_with_changed_causal_inputs"] += changed_context
            spill["replacement_scored_targets_with_changed_target_ids"] += int(np.count_nonzero(different_targets[positions]))
            if changed[positions].any():
                preceding_donors.append(event.index)
            changed[positions] = False
        else:
            if different_targets[positions].any():
                raise ValueError("joint native replay changed a nonreplacement target ID")
            if changed[positions].any():
                raise ValueError("joint native replay changed inputs outside replacement spans")
            if changed_context:
                if not preceding_donors:
                    raise ValueError("changed nonreplacement causal inputs have no preceding donor span")
                affected[event.index] = (row, changed_context, tuple(preceding_donors))
        offset = end
    if (changed.any() or scored != np.count_nonzero(active)
            or (before_x[row, offset:] != bos).any() or (before_x[row + 1:] != bos).any()):
        raise ValueError("joint native replay left nonpadding inputs or scored targets unattributed")


def _compare(dataset, tokenizer, layout, swaps):
    spill = {"replacement_scored_targets": 0,
             "replacement_scored_targets_with_changed_causal_inputs": 0,
             "replacement_scored_targets_with_changed_target_ids": 0}
    affected = {}
    permutation = {i: j for s in swaps for i, j in ((s.donor, s.reserve), (s.reserve, s.donor))}
    if len(permutation) != 2 * len(swaps):
        raise ValueError("overlapping TinyGSM transpositions")
    donors = {swap.donor: swap.rendered_extent for swap in swaps}
    bos = tokenizer.get_bos_token_id()
    revised = _Transposed(dataset, permutation)
    ranks = sorted({i % layout.world_size for i in permutation})
    # Each rank reads only its modulo class; unaffected classes retain their entire ordered stream.
    for rank in ranks:
        original, edited = _Placements(), _Placements()
        before = _stream(dataset, tokenizer, layout, rank, original)
        after = _stream(revised, tokenizer, layout, rank, edited)
        try:
            for step in range(layout.final_iterations):
                for (a, ae), (b, be) in zip(original.paid(before, step), edited.paid(after, step), strict=True):
                    if ae != be:
                        raise ValueError("joint native replay changed paid slots, charges, or placement order")
                    if all(np.array_equal(x.numpy(), y.numpy()) for x, y in zip(a, b, strict=True)):
                        # Count replacement positions even if their token IDs happen to match.
                        spill["replacement_scored_targets"] += sum(e.scored for e in ae if e.index in donors)
                    elif step < layout.early_iterations:
                        raise ValueError("joint native replay changed early paid input or target IDs")
                    else:
                        _account_batch(a, b, ae, donors, layout, bos, spill, affected)
        finally:
            before.close()
            after.close()
    return spill, affected, ranks


def _spill_verdict(dataset, index, locator, tiny_aliases, guards):
    alias, _, key = locator
    if alias not in tiny_aliases:
        return "outside_tiny_aliases"
    material = _tiny_material(dataset[index])
    if material is None:
        return "unattested_tiny"
    question, response = material
    exact, family = _prompt_marks(question)
    if reason := _protection_reason(key, exact, family, guards):
        return reason
    if not attests_scalar_reference(question, response):
        return "unattested_tiny"
    return _ATTESTED_SCOPE


def _spill_scope(dataset, rows, layout, paid, affected, tiny_aliases, guards):
    by_lane, by_scope, occurrences = Counter(), defaultdict(Counter), []
    for index, (row, targets, donors) in affected.items():
        # The digest-verified native dataset resolves the roster locator to the
        # unchanged train original; only placements that saw changed inputs reach here.
        locator = rows[index]
        verdict = _spill_verdict(dataset, index, locator, tiny_aliases, guards)
        step, micro, order, _ = paid[index]
        by_lane[locator[0]] += targets
        by_scope[verdict]["occurrences"] += 1
        by_scope[verdict]["scored_targets"] += targets
        occurrences.append({
            "occurrence": index, "locator": locator, "rank": index % layout.world_size,
            "paid_update": step + 1, "microbatch": micro + 1, "packed_row": row + 1,
            "placement_in_microbatch": order + 1, "scored_targets_with_changed_causal_inputs": targets,
            "scope": verdict, "causal_donor_occurrences": donors,
        })
    return {
        "by_lane": by_lane, "by_scope": dict(by_scope), "affected_occurrences": occurrences,
        "nonreplacement_scored_targets_with_changed_causal_inputs": sum(by_lane.values()),
    }


def build(base, mixture, sft_roster, roster_pin, tokenizer_pin, held_sources, layout, scored_spill_budget):
    """Return (roster bytes or None on spill rejection, decision receipt), without writing files."""
    if scored_spill_budget < 0:
        raise ValueError("scored spill budget must be nonnegative")
    base = Path(base).resolve(strict=True)
    if not base.is_dir():
        raise ValueError("--base-dir must be an existing canonical data directory")
    baseline = _checked_bytes(sft_roster, roster_pin, "SFT roster")
    encoding = _checked_bytes(base / "tokenizer/tokenizer.pkl", tokenizer_pin, "native tokenizer")
    saved_base = os.environ.get("NANOCHAT_BASE_DIR")
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    try:
        dataset, validation, _ = build_sft_roster(mixture, path=sft_roster, expected_sha256=roster_pin)
        tiny_aliases = {alias for alias in dataset.source_fingerprints
                        if read_manifest(alias, "sft")["spec"].get("registry") == "tinygsm"}
    finally:
        if saved_base is None:
            del os.environ["NANOCHAT_BASE_DIR"]
        else:
            os.environ["NANOCHAT_BASE_DIR"] = saved_base
    if len(dataset) < layout.world_size:
        raise ValueError("SFT roster must have at least one row per rank")
    match_validation(dataset, validation, world_size=layout.world_size)
    tokenizer = RustBPETokenizer(pickle.loads(encoding), "<|bos|>")
    roster = _load(baseline)
    rows = roster["rows"]
    guards, protection = _protection(tuple(held_sources), validation, rows)
    paid, per_rank = _survey(dataset, tokenizer, rows, dataset.source_fingerprints, layout)
    swaps, funnel, proofs = _slate(dataset, tokenizer, rows, tiny_aliases, paid, guards, layout)
    proposed = []
    for swap in swaps:
        donor, reserve = swap.donor, swap.reserve
        step, micro, order, event = paid[donor]
        proposed.append({
            "rank": donor % layout.world_size, "paid_update": step + 1, "microbatch": micro + 1,
            "reserve_rank": reserve % layout.world_size,
            "placement_in_microbatch": order + 1, "scored_targets": event.scored,
            "charged_positions": event.charge, "rendered_extent": swap.rendered_extent,
            "shifted_mask_sha256": swap.shifted_mask_sha256, "donor_occurrence": donor,
            "donor_proof": proofs[donor],
            "unpaid_reserve_occurrence": reserve, "donor_locator": rows[donor], "reserve_locator": rows[reserve],
        })

    eligible = swaps
    excluded, exclusion_rounds = {}, []
    while True:
        spill, affected, replayed_ranks = _compare(dataset, tokenizer, layout, eligible)
        spill.update(_spill_scope(dataset, rows, layout, paid, affected, tiny_aliases, guards))
        if spill["replacement_scored_targets"] != sum(paid[s.donor][3].scored for s in eligible):
            raise ValueError("joint native replay did not pay exactly the intended replacement positions")
        total_spill = spill["nonreplacement_scored_targets_with_changed_causal_inputs"]
        attested_spill = spill["by_scope"].get(_ATTESTED_SCOPE, {}).get("scored_targets", 0)
        spill["within_budget"] = total_spill <= scored_spill_budget
        spill["scope_verified"] = total_spill == attested_spill
        if spill["scope_verified"]:
            break

        blocked = defaultdict(list)
        for occurrence in spill["affected_occurrences"]:
            if occurrence["scope"] == _ATTESTED_SCOPE:
                continue
            conflict = {"occurrence": occurrence["occurrence"], "scope": occurrence["scope"]}
            for donor in occurrence["causal_donor_occurrences"]:
                blocked[donor].append(conflict)
        remaining = [swap for swap in eligible if swap.donor not in blocked]
        if not blocked or len(remaining) + len(blocked) != len(eligible):
            raise ValueError("ineligible causal spill could not be attributed to the active donor spans")
        exclusion_rounds.append({"jointly_replayed_ranks": replayed_ranks, "causal_spill": spill})
        excluded.update({donor: {"donor_occurrence": donor, "preflight_round": len(exclusion_rounds),
                                 "scope_conflicts": conflicts} for donor, conflicts in blocked.items()})
        eligible = remaining
        if not eligible:
            break
        # Replay against stock again. Restored originals must be checked for
        # context changes too; each pass removes at least one donor or stops.

    output = baseline
    decision = "retained"
    if not spill["scope_verified"]:
        decision, output = "rejected_scored_spill_scope", None
    elif not spill["within_budget"]:
        decision, output = "rejected_scored_spill_budget", None
    elif eligible:
        decision = "elected"
        for swap in eligible:
            donor, reserve = swap.donor, swap.reserve
            rows[donor], rows[reserve] = rows[reserve], rows[donor]
        output = _json(roster)
    proposed_donors = {swap.donor for swap in swaps}
    elected_donors = {swap.donor for swap in eligible} if decision == "elected" else set()
    unrepaired = []
    for donor, proof in proofs.items():
        if donor in elected_donors:
            continue
        if donor not in proposed_donors:
            reason = "no_available_attested_exact_geometry_reserve"
        elif donor in excluded:
            reason = "rejected_scored_spill_scope"
        else:
            reason = decision
        unrepaired.append({"donor_occurrence": donor, "donor_locator": rows[donor], "donor_proof": proof,
                           "paid_update": paid[donor][0] + 1, "reason": reason})
    return output, {
        "schema_version": 2, "decision": decision, "baseline_roster_sha256": roster_pin,
        "output_roster_sha256": None if output is None else sha256(output).hexdigest(),
        "native_tokenizer_sha256": tokenizer_pin, "mixture": mixture, "source_fingerprints": dataset.source_fingerprints,
        "layout": asdict(layout) | {"accumulation": layout.accumulation},
        "tiny_aliases": sorted(tiny_aliases), "selected_occurrences": len(rows),
        "selected_occurrences_by_lane": dict(Counter(row[0] for row in rows)),
        "protection": protection, "candidate_counts": dict(funnel), "proposed_transpositions": proposed,
        "excluded_transpositions": [excluded[s.donor] for s in swaps if s.donor in excluded],
        "scope_exclusion_rounds": exclusion_rounds,
        "elected_transpositions": [p for p in proposed if p["donor_occurrence"] in elected_donors],
        "applied_transpositions": len(elected_donors),
        "unrepaired_proved_donors": unrepaired,
        "paid_prefix_proof_scope": (
            "Negative proofs apply only to eligible complete late paid TinyGSM originals. An abstention, "
            "a retained roster, or an elected repair does not certify reference correctness at the final horizon."
        ),
        "scored_spill_budget": scored_spill_budget,
        "causal_spill": spill, "per_rank": per_rank, "jointly_replayed_ranks": replayed_ranks,
        "joint_proposal_invariants": {
            "selected_locator_multiset_unchanged": True, "locked_and_held_occurrence_placements_unchanged": True,
            "protected_and_repeated_tiny_family_multiplicities_unchanged": True,
            "full_rendered_extents_and_shifted_masks_equal_at_swapped_slots": True,
            "early_input_and_shifted_target_ids_equal": True, "paid_slot_placements_equal": True,
            "shifted_masks_equal": True, "per_lane_charged_positions_scored_targets_and_padding_equal": True,
            "nonreplacement_target_ids_equal": True,
        },
        "causal_spill_scope": (
            "Scored positions with different full packed-row causal input IDs, including the current input token. "
            "Outside replacements, the budget is a ceiling and only independently attested standalone "
            "TinyGSM train originals outside the protection guards are eligible. Changed donor spans "
            "preceding out-of-scope scored occurrences are excluded before another joint replay."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_roster_arguments(parser)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--held", nargs=3, action="append", required=True, metavar=("LAYOUT", "PATH", "SHA256"),
                        help="digest-pinned fitted inventory including held prompt and family hashes; repeat for all relevant layouts")
    parser.add_argument("--max-seq-len", required=True, type=int)
    parser.add_argument("--device-batch-size", required=True, type=int)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--world-size", required=True, type=int)
    parser.add_argument("--early-iterations", required=True, type=int)
    parser.add_argument("--final-iterations", required=True, type=int)
    parser.add_argument("--scored-spill-budget", type=int, default=0,
                        help="ceiling on changed-context targets for attested, unprotected TinyGSM neighbors (default: 0)")
    parser.add_argument("--out-roster", required=True, type=Path)
    parser.add_argument("--out-receipt", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        baseline = sft_roster_options(args)
        if baseline is None:
            raise ValueError("--sft-roster and --sft-roster-sha256 are required")
        paths = args.out_roster, args.out_receipt
        if paths[0].resolve() == paths[1].resolve() or any(p.exists() or p.is_symlink() for p in paths):
            raise ValueError("roster and receipt outputs must be distinct new paths")
        if any(not p.parent.is_dir() for p in paths):
            raise ValueError("roster and receipt output directories must exist")
        layout = _Layout(args.max_seq_len, args.device_batch_size, args.batch_size, args.world_size,
                         args.early_iterations, args.final_iterations)
        roster, receipt = build(args.base_dir, args.mixture, baseline["path"], baseline["expected_sha256"],
                                args.tokenizer_sha256, args.held, layout, args.scored_spill_budget)
        _new_private_file(args.out_receipt, _json(receipt))
        if roster is None:
            reason = ("exceeds --scored-spill-budget" if receipt["decision"] == "rejected_scored_spill_budget"
                      else "changes causal inputs for ineligible or unattested nonreplacement targets")
            parser.exit(2, f"rejected: joint paid-prefix repair {reason}; no roster written\n")
        _new_private_file(args.out_roster, roster)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"rejected: {exc}\n")


if __name__ == "__main__":
    main()
