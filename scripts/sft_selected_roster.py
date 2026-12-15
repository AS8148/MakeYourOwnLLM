"""Resolve a pinned, ordered list of native SFT training occurrences."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from nanochat.datapipe import (
    PIPELINE_VERSION,
    doc_key,
    read_manifest,
    sha256_file,
    source_root,
)
from tasks.common import Task, TaskMixture
from tasks.registry import TaskView, build_task, parse_sft_mixture

_ALIAS = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*").fullmatch
_SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch
_DOC_KEY = re.compile(r"[0-9a-f]{40}").fullmatch


def add_roster_arguments(parser):
    parser.add_argument("--sft-roster", default=argparse.SUPPRESS,
                        help="pinned JSON list of ordered original SFT train occurrences")
    parser.add_argument("--sft-roster-sha256", default=argparse.SUPPRESS,
                        help="SHA-256 of the exact SFT roster file bytes")


def sft_roster_options(args):
    path = getattr(args, "sft_roster", None)
    digest = getattr(args, "sft_roster_sha256", None)
    if path is None and digest is None:
        return None
    if not path or not digest:
        raise ValueError("--sft-roster and --sft-roster-sha256 must be supplied together")
    if hasattr(args, "train_view") or hasattr(args, "train_view_sha256"):
        raise ValueError("--sft-roster cannot be combined with legacy --train-view")
    return {"path": path, "expected_sha256": digest}


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("SFT roster JSON contains a duplicate object field")
        obj[key] = value
    return obj


def _read_roster(path, expected_sha256):
    if not isinstance(expected_sha256, str) or not _SHA256(expected_sha256):
        raise ValueError("SFT roster SHA-256 must be 64 lowercase hexadecimal characters")
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("SFT roster SHA-256 differs from --sft-roster-sha256")
    roster = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    if (not isinstance(roster, dict) or roster.keys() != {"schema_version", "source_fingerprints", "rows"}
            or type(roster["schema_version"]) is not int or roster["schema_version"] != 1):
        raise ValueError("SFT roster must use the exact schema_version 1 fields")
    pins, rows = roster["source_fingerprints"], roster["rows"]
    if (not isinstance(pins, dict) or not pins
            or any(not _ALIAS(alias) or not isinstance(pin, str) or not _SHA256(pin) for alias, pin in pins.items())):
        raise ValueError("SFT roster requires source_fingerprints mapping aliases to full SHA-256 pins")
    if not isinstance(rows, list) or not rows:
        raise ValueError("SFT roster rows must be a nonempty list of train locators")
    return pins, rows


def verified_sft_tasks(alias, pin):
    """Open the canonical built train and fitted holdout bound to a source fingerprint."""
    if not isinstance(alias, str) or not _ALIAS(alias) or not isinstance(pin, str) or not _SHA256(pin):
        raise ValueError("SFT source requires a canonical alias and full fingerprint")
    manifest = read_manifest(alias, "sft")
    if (manifest is None or manifest.get("name") != alias or manifest.get("kind") != "sft"
            or manifest.get("pipeline_version") != PIPELINE_VERSION or manifest.get("fingerprint") != pin):
        raise ValueError(f"SFT roster source {alias!r} does not have the pinned canonical fingerprint")
    outputs = [(item["file"], item["content_sha256"]) for item in manifest["outputs"]]
    files = [name for name, _ in outputs]
    if files not in (["train.jsonl"], ["train.jsonl", "val.jsonl"]):
        raise ValueError(f"SFT roster source {alias!r} has invalid canonical train/val files")
    body = {"spec": manifest["spec"], "version": PIPELINE_VERSION, "outputs": outputs}
    if sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != pin:
        raise ValueError(f"SFT roster source {alias!r} manifest does not match its fingerprint")
    root = Path(source_root(alias, "sft"))
    if (root / "val.jsonl").exists() != ("val.jsonl" in files):
        raise ValueError(f"SFT roster source {alias!r} has an unpinned or missing fitted holdout")
    for name, digest in outputs:
        path = root / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"SFT roster source {alias!r} canonical {name} content differs from the built manifest")
    return build_task(alias)


class _RosterLane(TaskView):
    def __init__(self, task, ordinals):
        super().__init__(task, stop=len(ordinals))
        self._ordinals = ordinals

    def get_example(self, index):
        return self.task[self.source_index(index)]

    def source_index(self, index):
        return self._ordinals[index]


class _SelectedSFTDataset(Task):
    def __init__(self, tasks, order, *, roster_sha256, source_fingerprints):
        super().__init__()
        self.tasks = tasks
        self._order = order
        self.roster_sha256 = roster_sha256
        self.source_fingerprints = source_fingerprints

    def num_examples(self):
        return len(self._order)

    def locate(self, index):
        if not 0 <= index < len(self._order):
            raise IndexError(index)
        lane, occurrence = self._order[index]
        return self.tasks[lane], occurrence

    def get_example(self, index):
        task, occurrence = self.locate(index)
        return task[occurrence]


def build_sft_roster(mixture, *, path, expected_sha256):
    """Return (ordered train dataset, stock fitted validation tasks, description)."""
    from scripts.data_v1_filters import sft_partition

    pins, rows = _read_roster(path, expected_sha256)
    exact, repeat_limits = {}, Counter()
    for alias, weight in parse_sft_mixture(mixture):
        if not _ALIAS(alias):
            raise ValueError(f"Invalid SFT roster mixture alias {alias!r}")
        if isinstance(weight, int):
            exact[alias] = weight
            repeat_limits[alias] = int(weight > 0)
        elif weight.is_integer():
            repeat_limits[alias] += int(weight)
        else:
            raise ValueError("Explicit SFT rosters require whole repeat limits or :@COUNT mixture lanes")
    if pins.keys() != repeat_limits.keys():
        raise ValueError("SFT roster fingerprint aliases must exactly match the declared mixture aliases")

    built = {alias: verified_sft_tasks(alias, pins[alias]) for alias in repeat_limits}
    ordinals = {alias: [] for alias in built}
    seen = {alias: {} for alias in built}
    lane_ids = {}
    order = []
    for occurrence, row in enumerate(rows):
        if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                or type(row[1]) is not int or not isinstance(row[2], str) or not _DOC_KEY(row[2])):
            raise ValueError(f"Invalid SFT roster train locator at occurrence {occurrence}")
        alias, ordinal, key = row
        if alias not in built:
            raise ValueError(f"SFT roster occurrence {occurrence} uses undeclared alias {alias!r}")
        train, _ = built[alias]
        if not 0 <= ordinal < len(train):
            raise ValueError(f"SFT roster train ordinal out of range: {alias}:{ordinal}")
        if ordinal in seen[alias]:
            original_key, repeats = seen[alias][ordinal]
        else:
            document = train[ordinal]
            original_key, repeats = doc_key(document), 0
            partition = sft_partition(document)
            if partition != "train":
                raise ValueError(f"SFT roster cannot use {partition} original {alias}:{ordinal}")
        if original_key != key:
            raise ValueError(f"SFT roster stock document key differs at {alias}:{ordinal}")
        if repeats >= repeat_limits[alias]:
            raise ValueError(f"SFT roster exceeds declared repeat limit at {alias}:{ordinal}")
        seen[alias][ordinal] = (original_key, repeats + 1)
        lane = lane_ids.setdefault(alias, len(lane_ids))
        order.append((lane, len(ordinals[alias])))
        ordinals[alias].append(ordinal)
    for alias, count in exact.items():
        if len(ordinals[alias]) != count:
            raise ValueError(f"SFT roster lane {alias!r} must have exactly {count:,} distinct train rows")

    train_tasks = [_RosterLane(built[alias][0], ordinals[alias]) for alias in lane_ids]
    val_tasks = [val for alias, (_, val) in built.items() if alias in lane_ids and val is not None and len(val)]
    if not val_tasks:
        raise ValueError("Explicit SFT roster requires a stock fitted holdout; no training-set proxy is allowed")
    dataset = _SelectedSFTDataset(train_tasks, order, roster_sha256=expected_sha256, source_fingerprints=pins)
    description = ", ".join(f"{alias} {len(ordinals[alias]):,}" for alias in repeat_limits)
    return dataset, TaskMixture(val_tasks), f"explicit SFT roster: {description}"
