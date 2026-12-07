"""Compile a frozen reviewed SFT plan against already built native catalog tasks.

Plan v1 fields: schema_version (1), source_fingerprints (alias to SHA-256),
distinct_rows (alias to expected distinct count), and ordered rows of
[alias, stock_doc_key]. Freeze the final order after deterministic promotions;
a scratch layout without canonical source fingerprints is not a plan. This
command never reconstructs choices, builds sources, or borrows fitted holdouts.
"""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from nanochat.datapipe import doc_key, read_manifest
from scripts.data_audit.reviewed_sft import gsm8k_reason, tinygsm_reason
from scripts.data_v1_filters import sft_partition
from scripts.sft_selected_roster import verified_sft_tasks


_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "data" / "reviewed_sft.json"
_PLAN_FIELDS = {"schema_version", "source_fingerprints", "distinct_rows", "rows"}
_SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch
_DOC_KEY = re.compile(r"[0-9a-f]{40}").fullmatch
_NATIVE_REPEATS = {"reviewed_gsm8k": 3, "reviewed_mbpp": 1}
_TINY = "reviewed_tinygsm"
_TINY_DISTINCT = 55_750
_REQUIRED = {*_NATIVE_REPEATS, _TINY}
_POST_FIT = {"reviewed_gsm8k": gsm8k_reason, _TINY: tinygsm_reason}


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Frozen SFT plan contains a duplicate JSON field")
    return obj


def _read_plan(path, expected_sha256, sources):
    if not isinstance(expected_sha256, str) or not _SHA256(expected_sha256):
        raise ValueError("Frozen SFT plan requires a lowercase SHA-256 pin")
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Frozen SFT plan SHA-256 mismatch")
    plan = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    if (not isinstance(plan, dict) or plan.keys() != _PLAN_FIELDS
            or type(plan["schema_version"]) is not int or plan["schema_version"] != 1):
        raise ValueError("Frozen SFT plan must use the exact schema_version 1 fields")
    pins, counts, rows = (plan[k] for k in ("source_fingerprints", "distinct_rows", "rows"))
    if (not isinstance(pins, dict) or not isinstance(counts, dict) or pins.keys() != counts.keys()
            or not _REQUIRED <= pins.keys() <= sources.keys()
            or any(not isinstance(pin, str) or not _SHA256(pin) for pin in pins.values())
            or any(type(n) is not int or n <= 0 for n in counts.values())):
        raise ValueError("Frozen SFT plan requires reviewed source aliases, full fingerprints, and positive distinct counts")
    if counts[_TINY] != _TINY_DISTINCT:
        raise ValueError(f"Frozen SFT plan requires exactly {_TINY_DISTINCT:,} distinct TinyGSM originals")
    optional = Counter()
    for alias, count in counts.items():
        optional[sources[alias]["registry"]] += count
    if optional["metamathqa"] > 5 or optional["magicoder"] > 1:
        raise ValueError("Frozen SFT plan exceeds the reviewed five MetaMathQA and one Magicoder occurrences")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Frozen SFT plan requires a nonempty ordered rows list")
    per_source = {alias: Counter() for alias in pins}
    key_source = {}
    for occurrence, row in enumerate(rows):
        if (not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str) or row[0] not in pins
                or not isinstance(row[1], str) or not _DOC_KEY(row[1])):
            raise ValueError(f"Frozen SFT plan has an invalid alias or stock key at occurrence {occurrence}")
        alias, key = row
        if key_source.setdefault(key, alias) != alias:
            raise ValueError(f"Frozen SFT plan declares the same original in multiple aliases: {key}")
        per_source[alias][key] += 1
    for alias, multiplicity in per_source.items():
        if len(multiplicity) != counts[alias]:
            raise ValueError(f"Frozen SFT plan distinct count differs for {alias!r}")
        expected = _NATIVE_REPEATS.get(alias, 1)
        if any(copies != expected for copies in multiplicity.values()):
            raise ValueError(f"Frozen SFT plan requires exactly {expected} occurrence(s) per original in {alias!r}")
    return pins, rows, per_source, key_source


def _join_train(alias, train, requested):
    ordinals = {}
    post_fit_check = _POST_FIT.get(alias)
    for ordinal in range(len(train)):
        document = train[ordinal]
        key = doc_key(document)
        if key not in requested:
            continue
        if key in ordinals:
            raise ValueError(f"Ambiguous frozen train key in {alias!r}: {key}")
        partition = sft_partition(document)
        if partition != "train":
            raise ValueError(f"Frozen SFT plan selects {partition} original {alias}:{ordinal}")
        reason = post_fit_check(document) if post_fit_check is not None else None
        if reason is not None:
            raise ValueError(f"Frozen SFT plan selects rejected post-fit original {alias}:{ordinal}: {reason}")
        ordinals[key] = ordinal
    if len(ordinals) != len(requested):
        key = next(key for key in requested if key not in ordinals)
        raise ValueError(f"Frozen SFT plan key is absent from declared canonical train alias {alias!r}: {key}")
    return ordinals


def resolve_reviewed_sft_baseline(path, *, expected_sha256):
    """Return (trainer mixture, loader v1 ordered roster) from a pinned final plan."""
    sources = json.loads(_CONFIG.read_text(encoding="utf-8"))["sft"]
    pins, rows, per_source, key_source = _read_plan(path, expected_sha256, sources)
    aliases = [alias for alias in sources if alias in pins]
    ordinal_map = {}
    has_fitted_holdout = False
    for alias in aliases:
        manifest = read_manifest(alias, "sft")
        if manifest is None or manifest.get("spec") != sources[alias]:
            raise ValueError(f"Missing or wrong reviewed canonical catalog build for {alias!r}; no substitute is allowed")
        train, validation = verified_sft_tasks(alias, pins[alias])
        if validation is not None and len(validation):
            has_fitted_holdout = True
            for ordinal in range(len(validation)):
                key = doc_key(validation[ordinal])
                if key in key_source:
                    raise ValueError(f"Frozen SFT plan key belongs to fitted holdout in {alias!r}: {key}")
        ordinal_map[alias] = _join_train(alias, train, per_source[alias])
    if not has_fitted_holdout:
        raise ValueError("Frozen SFT plan has no fitted holdout; no training-set proxy is allowed")
    mixture = ",".join(f"{alias}:{_NATIVE_REPEATS[alias]}" if alias in _NATIVE_REPEATS
                       else f"{alias}:@{len(ordinal_map[alias])}" for alias in aliases)
    roster = {"schema_version": 1, "source_fingerprints": pins,
              "rows": [[alias, ordinal_map[alias][key], key] for alias, key in rows]}
    return mixture, roster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path, help="final ordered reviewed plan JSON v1")
    parser.add_argument("--plan-sha256", required=True, help="SHA-256 of the exact plan bytes")
    parser.add_argument("--out", required=True, type=Path, help="new output loader roster JSON v1")
    args = parser.parse_args()
    if not os.environ.get("NANOCHAT_BASE_DIR"):
        parser.error("Set NANOCHAT_BASE_DIR to the approved native build cache")
    try:
        mixture, roster = resolve_reviewed_sft_baseline(args.plan, expected_sha256=args.plan_sha256)
        raw = (json.dumps(roster, sort_keys=True, separators=(",", ":")) + "\n").encode()
        with args.out.open("xb") as output:
            output.write(raw)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"schema_version": 1, "plan_sha256": args.plan_sha256,
                      "sft_roster_sha256": sha256(raw).hexdigest(), "mixture": mixture}, sort_keys=True))


if __name__ == "__main__":
    main()
