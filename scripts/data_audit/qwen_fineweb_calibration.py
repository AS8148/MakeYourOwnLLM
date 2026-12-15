"""Produce a selector calibration from independently pinned audit evidence.

Before scoring, ``plan`` checks a pinned menu and protocol. The protocol is
``fineweb-sparse-audit-protocol-v1`` with ``family_alpha`` as [numerator,
 denominator], a positive ``samples_per_stratum``, and ``seed_sha256`` of an
independently held 32-byte seed. After scoring, pin the selector's complete
``support`` receipt before revealing the seed. ``draw`` exports only sample IDs,
original hashes and BOS-inclusive original BPE indices, in opaque ID order.

``compile`` replays the draw and takes a separately pinned
``fineweb-audit-labels-v1`` table containing ``protocol_sha256``,
``support_sha256``, ``blind_sample_sha256``, ``lineage_review_sha256``, and
``labels`` (pairs of sample ID and B, C or U). The evidence curator independently
retrieves unchanged originals using the approved, reviewed source lineage.
Missing and U labels are adverse; empty support needs no adjudications. A pin
binds bytes, not the independence, timing or correctness of the audit. The
separately pinned cost object is validated and carried through, not adjudicated
here. None of these phases run inference or produce training content.
"""

import argparse
import hmac
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from scripts.data_audit import qwen_fineweb_selection as election
from scripts.data_audit.fineweb_audit_bounds import upper_errors
from scripts.data_audit.qwen_fineweb_selection import (
    _digest,
    _fields,
    _hash,
    _int,
    _json,
    _name,
    _pinned,
    _require,
)
from scripts.data_audit.qwen_selection_worker import _decode

PROTOCOL_SCHEMA = "fineweb-sparse-audit-protocol-v1"
PLAN_SCHEMA = "fineweb-audit-plan-v1"
SUPPORT_SCHEMA = "fineweb-adverse-support-v1"
EVIDENCE_SCHEMA = "fineweb-audit-labels-v1"
DIRECTION = {"gained": "B", "lost": "C"}


def _load(args, name):
    return _decode(_pinned(getattr(args, name), getattr(args, name + "_sha256"), name.replace("_", " ")))


def _plan(args):
    protocol = _load(args, "protocol")
    _fields(protocol, {"schema", "family_alpha", "samples_per_stratum", "seed_sha256"}, "audit protocol")
    alpha = protocol["family_alpha"]
    _require(protocol["schema"] == PROTOCOL_SCHEMA and _hash(protocol["seed_sha256"])
             and _int(protocol["samples_per_stratum"], 1)
             and isinstance(alpha, list) and len(alpha) == 2
             and all(_int(n, 1) for n in alpha) and alpha[0] < alpha[1], "invalid frozen audit protocol")
    menu = _load(args, "menu")
    _require(isinstance(menu, dict) and menu.get("schema") == election.MENU_SCHEMA
             and menu.get("calibration_protocol_sha256") == args.protocol_sha256
             and all(_hash(menu.get(key)) for key in ("queue_sha256", "lineage_review_sha256")),
             "menu does not bind the frozen audit protocol and source lineage")
    windows = menu.get("windows")
    _require(isinstance(windows, list) and windows, "no frozen menu windows")
    names = set()
    for window in windows:
        _require(isinstance(window, dict) and _name(window.get("id")) and window["id"] not in names,
                 "invalid or repeated menu window ID")
        names.add(window["id"])
    return protocol, menu, names


def _worker_cost(cost):
    _fields(cost, {"metered", "unmetered_reserved", "outcomes"}, "worker cost")
    for key in ("metered", "unmetered_reserved"):
        pair = cost[key]
        _require(isinstance(pair, list) and len(pair) == 2 and all(_int(n) for n in pair),
                 "invalid worker token accounting")
    outcomes = cost["outcomes"]
    _require(isinstance(outcomes, dict) and outcomes.keys() <= {"scored", "abstained", "unusable"}
             and all(_int(n, 1) for n in outcomes.values()), "invalid worker outcomes")


def _population(args, menu, names):
    receipt = _load(args, "support")
    _fields(receipt, {"schema", "menu_sha256", "queue_sha256", "worker_sha256", "support", "joint_support_sha256",
                      "worker_cost"}, "adverse support receipt")
    _require((receipt["schema"], receipt["menu_sha256"], receipt["queue_sha256"])
             == (SUPPORT_SCHEMA, args.menu_sha256, menu["queue_sha256"]) and _hash(receipt["worker_sha256"]),
             "support receipt belongs to a different run")
    _worker_cost(receipt["worker_cost"])
    support = receipt["support"]
    _fields(support, names, "window support")
    _require(receipt["joint_support_sha256"] == _digest(_json(support)), "joint support SHA-256 mismatch")
    strata = defaultdict(list)
    owners = {}
    for window, comparisons in support.items():
        _fields(comparisons, set(election.ARMS), "comparison support")
        units = {}
        for bit, arm in enumerate(election.ARMS):
            mask = 1 << bit
            _require(isinstance(comparisons[arm], list), "comparison support must be an array")
            previous = None
            for claim in comparisons[arm]:
                _require(isinstance(claim, list) and len(claim) == 4, "invalid adverse claim")
                side, original, idx, label = claim
                _require(isinstance(side, str) and side in DIRECTION and label == DIRECTION[side].lower()
                         and _hash(original) and _int(idx, 1), "invalid adverse claim side, label, or token identity")
                key = (side, original, idx, label)
                _require(previous is None or previous < key, "noncanonical or duplicate adverse claim")
                previous = key
                _require(owners.setdefault(original, window) == window, "original appears in multiple windows")
                unit = (original, idx)
                old_side, old_mask = units.get(unit, (side, 0))
                _require(old_side == side and not old_mask & mask, "inconsistent or duplicate adverse token identity")
                units[unit] = side, old_mask | mask
        for unit, (side, mask) in units.items():
            strata[window, mask, side].append(unit)
    return receipt, strata


def _bounded_random(key, counter, stop):
    """An architecture-independent pseudorandom integer in [0, stop)."""
    # Rejection removes modulo bias. A stratum is an in-memory list, so its
    # length is necessarily smaller than the 256-bit PRF output space.
    space = 1 << 256
    end = space - space % stop
    while True:
        pick = int.from_bytes(hmac.digest(key, counter.to_bytes(32, "big"), "sha256"), "big")
        counter += 1
        if pick < end:
            return pick % stop, counter


def _draw(args, protocol, receipt, strata):
    seed = _pinned(args.seed, protocol["seed_sha256"], "revealed seed")
    _require(len(seed) == 32, "revealed seed must contain exactly 32 bytes")
    blind = []
    samples = {}
    id_key = hmac.digest(seed, _json(["fineweb-audit-id-v1", args.protocol_sha256, args.support_sha256]), "sha256")
    for cell, population in sorted(strata.items()):
        population.sort()
        size = len(population)
        count = min(size, protocol["samples_per_stratum"])
        if count < size:
            # The draw depends on semantic support, not receipt formatting or
            # accounting metadata. Each cell gets its own PRF stream.
            key = hmac.digest(seed, _json(["fineweb-audit-draw-v1", args.protocol_sha256,
                                          receipt["joint_support_sha256"], cell]), "sha256")
            counter = 0
            for i in range(count):
                offset, counter = _bounded_random(key, counter, size - i)
                j = i + offset
                population[i], population[j] = population[j], population[i]
        ids = []
        for i in range(count):
            original, idx = population[i]
            ident = hmac.digest(id_key, _json([original, idx]), "sha256").hex()
            ids.append(ident)
            blind.append({"sample_id": ident, "original_sha256": original, "bpe_idx": idx})
        samples[cell] = ids
    blind.sort(key=lambda row: row["sample_id"])
    return blind, samples


def _evidence(args, menu, blind):
    evidence = _load(args, "audit_evidence")
    _fields(evidence, {"schema", "protocol_sha256", "support_sha256", "blind_sample_sha256", "lineage_review_sha256",
                       "labels"}, "independent audit evidence")
    _require((evidence["schema"], evidence["protocol_sha256"], evidence["support_sha256"],
              evidence["blind_sample_sha256"], evidence["lineage_review_sha256"])
             == (EVIDENCE_SCHEMA, args.protocol_sha256, args.support_sha256, args.blind_sha256,
                 menu["lineage_review_sha256"]), "audit evidence does not match the frozen run, blind draw or source lineage")
    allowed = {row["sample_id"] for row in blind}
    labels = {}
    _require(isinstance(evidence["labels"], list), "audit labels must be an array")
    for pair in evidence["labels"]:
        _require(isinstance(pair, list) and len(pair) == 2, "invalid audit label entry")
        ident, label = pair
        _require(_hash(ident) and ident in allowed and ident not in labels and label in ("B", "C", "U"),
                 "unknown, duplicate, or invalid audit label entry")
        labels[ident] = label
    return labels


def _cost(args, menu, receipt):
    cost = _load(args, "cost")
    _fields(cost, {"active_params", "active_params_evidence_sha256", "deployment_sha256", "inventory_sha256", "auxiliary"},
            "FineWeb scoring accounting")
    _require(_int(cost["active_params"], 1) and all(_hash(cost[k]) for k in (
        "active_params_evidence_sha256", "deployment_sha256", "inventory_sha256")) and isinstance(cost["auxiliary"], list),
        "missing verified active-parameter count, deployment or call inventory")
    allowance = menu["budget"]["auxiliary_wall_ms"]
    _require(_int(allowance) and (not cost["auxiliary"] or allowance > 0), "auxiliary calls had no frozen wall allowance")
    worker_cost = receipt["worker_cost"]
    tokens = sum(worker_cost["metered"]) + sum(worker_cost["unmetered_reserved"])
    seen = {receipt["worker_sha256"]}
    for record in cost["auxiliary"]:
        _fields(record, {"receipt_sha256", "prompt_tokens_upper", "completion_tokens_upper"}, "auxiliary scoring charge")
        pin, prompt, completion = (record[k] for k in ("receipt_sha256", "prompt_tokens_upper", "completion_tokens_upper"))
        _require(_hash(pin) and pin not in seen and _int(prompt, 1) and _int(completion),
                 "unmetered or repeated auxiliary scoring charge")
        seen.add(pin)
        tokens += prompt + completion
    try:
        finite = math.isfinite(float(2 * cost["active_params"] * tokens))
    except OverflowError:
        finite = False
    _require(finite, "nonfinite FineWeb scoring charge")
    return cost


def _compile(args, protocol, menu, receipt, strata, blind, samples):
    _require(_pinned(args.blind, args.blind_sha256, "blind draw") == _json(blind),
             "blind draw does not match the replayed sample")
    labels = _evidence(args, menu, blind)
    cost = _cost(args, menu, receipt)
    bounds = {window: dict.fromkeys(election.ARMS, 0) for window in receipt["support"]}
    if strata:
        # One simultaneous family across disjoint cells, not two overlapping
        # families. An observation from a shared cell is counted only once.
        alpha = Fraction(*protocol["family_alpha"]) / len(strata)
        for cell, population in strata.items():
            window, mask, side = cell
            audited = samples[cell]
            adverse = sum(labels.get(ident) != DIRECTION[side] for ident in audited)
            upper = upper_errors(len(population), len(audited), adverse, alpha)
            for bit, arm in enumerate(election.ARMS):
                if mask & (1 << bit):
                    bounds[window][arm] += upper
    return {"schema": election.CALIBRATION_SCHEMA, "menu_sha256": receipt["menu_sha256"],
            "queue_sha256": receipt["queue_sha256"], "worker_sha256": receipt["worker_sha256"],
            "protocol_sha256": args.protocol_sha256, "joint_support_sha256": receipt["joint_support_sha256"],
            "audit_evidence_sha256": args.audit_evidence_sha256, "upper_error_bpe": bounds, "cost": cost}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "draw", "compile"):
        phase = subs.add_parser(command)
        artifacts = ["menu", "protocol"]
        if command != "plan":
            artifacts.append("support")
            phase.add_argument("--seed", type=Path, required=True, help="32 raw bytes committed by the frozen protocol")
        if command == "compile":
            artifacts.extend(("blind", "audit-evidence", "cost"))
        for artifact in artifacts:
            phase.add_argument(f"--{artifact}", type=Path, required=True)
            phase.add_argument(f"--{artifact}-sha256", required=True)
        phase.add_argument("--out-result", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        protocol, menu, names = _plan(args)
        if args.command == "plan":
            result = protocol | {"schema": PLAN_SCHEMA, "menu_sha256": args.menu_sha256,
                                 "queue_sha256": menu["queue_sha256"], "protocol_sha256": args.protocol_sha256}
        else:
            receipt, strata = _population(args, menu, names)
            blind, samples = _draw(args, protocol, receipt, strata)
            result = (blind if args.command == "draw"
                      else _compile(args, protocol, menu, receipt, strata, blind, samples))
        data = _json(result)
        with args.out_result.open("xb") as handle:
            handle.write(data)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        parser.exit(2, f"FineWeb calibration rejected: {exc}\n")


if __name__ == "__main__":
    main()
