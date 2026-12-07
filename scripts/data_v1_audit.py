"""Report aggregate raw v1 predicate evidence from an existing nanochat cache.

Run from the project root:
    python -m scripts.data_v1_audit --base-dir ~/.cache/nanochat --per-source 128 --seed 42

The sample is seeded and weighted by cached Parquet row count, not by files.
MBPP always uses all 474 approved rows. Magicoder uses the trusted native
tokenizer from the same cache for its fit predicate. No builds, downloads,
benchmark reads, model calls, row code execution, or individual-row output.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from hashlib import sha256
from itertools import accumulate, combinations, groupby
import json
import os
from pathlib import Path
import pickle
import random
import sys
from types import SimpleNamespace

import pyarrow.parquet as pq

from nanochat.datapipe import doc_text, load_filter, sha256_file
from nanochat.tokenizer import RustBPETokenizer
from scripts import data_v1_filters
from scripts.prepare_data import SOURCES
from tasks.gsm8k import GSM8K
from tasks.magicoder import Magicoder
from tasks.mbpp import MBPP
from tasks.tinygsm import TinyGSM


_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / "configs/data/data_v1.json"
_MAX_STRATA = 24
_MAX_PER_SOURCE = 1024

# These uncapped exports are the 64 and 10 numbered files described in SOURCES.
_PT_SHARD_COUNTS = {"finemath": 64, "codeparrot": 10}

# Pinned to the constructor arguments in prepare_data._sft_registry and the
# projections used by the fixed tasks. Do not call the materializing constructors.
_SFT = {
    "gsm8k": ("openai/gsm8k", "main", ("train",), ("question", "answer"), GSM8K, "ds"),
    "mbpp": ("google-research-datasets/mbpp", "full", ("train", "prompt", "validation"),
             ("task_id", "text", "code", "test_list"), MBPP, "rows"),
    "tinygsm": ("TinyGSM/TinyGSM", "default", ("train",), ("question", "code"), TinyGSM, "table"),
    "magicoder": ("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", ("train",),
                  ("lang", "problem", "solution"), Magicoder, "rows"),
}

_RULES = {
    None: "Keep nonempty formatted text; no additional predicate.",
    "keep_code_parse": "Keep text accepted by this Python version's AST parser; reject parse failures.",
    "keep_sft": "Keep nonempty conversations after staff exclusion and the external family reservation.",
    "keep_gsm8k_short": "Keep reservation-eligible conversations with one or two native calculator calls, all exactly recomputed.",
    "keep_gsm8k_other": "Keep the reservation-eligible complement of short, including zero-call traces; not a wrong-answer bucket.",
    "keep_tiny_random": "Keep reservation-eligible conversations with a compilable, callable synchronous solution() and a possible numeric return.",
    "keep_tiny_linear": "Keep the format-valid, reservation-eligible straight-line subset accepted by the bounded exact arithmetic interpreter.",
    "keep_tiny_broader": "Keep the format-valid, reservation-eligible complement of linear; unsupported does not mean incorrect.",
    "keep_magicoder_broad": "Keep reservation-eligible Python conversations fitting 1025 native render positions and 512 answer tokens including stop.",
    "keep_magicoder_compact": "Keep the same native-tokenizer fit as broad, plus static first-block, entry/signature and standalone checks.",
}
_DISPOSITIONS = ("kept", "empty", "staff_excluded", "external_holdout", "predicate_rejected")
_PAIR_CELLS = ("neither", "right_only", "left_only", "both")


class AuditError(ValueError):
    pass


@dataclass(frozen=True)
class _Group:
    path: Path
    group: int
    size: int


@dataclass(frozen=True)
class _Draw:
    group: _Group
    rows: range | tuple[int, ...]
    expansion: Fraction


@dataclass(frozen=True)
class _Input:
    kind: str
    registry: str
    repo: str
    subset: str
    splits: tuple[str, ...]
    paths: tuple[Path, ...]
    columns: tuple[str, ...]
    formatter: object
    backing: str | None = None


class _Rows:
    """Expose just the sampled Arrow indices through the fixed task's row API."""

    def __init__(self, table):
        self.columns = tuple(zip(table.column_names, table.columns))

    def __getitem__(self, index):
        return {name: column[index].as_py() for name, column in self.columns}


def _numbered_paths(root, names):
    paths = tuple(root / name for name in names)
    if not paths:
        raise AuditError(f"empty cache manifest: {root}")
    for index, path in enumerate(paths):
        if path.name != f"{index:05d}.parquet" or path.parent != root:
            raise AuditError(f"invalid numbered Parquet manifest: {root}")
        if not path.is_file():
            raise AuditError(f"missing approved cached shard: {path}")
    return paths


def _open_input(base, kind, registry, num_shards):
    if kind == "pretrain":
        pin = SOURCES[registry]
        repo, subset, split = (pin[key] for key in ("repo", "config", "split"))
        root = base / "raw" / repo.replace("/", "--") / subset / split
        count = num_shards if num_shards is not None else _PT_SHARD_COUNTS[registry]
        paths = _numbered_paths(root, (f"{i:05d}.parquet" for i in range(count)))
        if num_shards is None and (root / f"{count:05d}.parquet").is_file():
            raise AuditError(f"cached export exceeds the approved {count} shards: {root}")
        return _Input(kind, registry, repo, subset, (split,), paths, tuple(pin["columns"]), pin["fmt"])

    repo, subset, splits, columns, task, backing = _SFT[registry]
    root = base / "task_data" / repo.replace("/", "--")
    if registry == "tinygsm":
        paths = _numbered_paths(root, ("00000.parquet",))
    else:
        split_dirs = (root / subset / split for split in splits)
        paths = tuple(path for directory in split_dirs for path in _numbered_paths(
            directory, json.loads((directory / "manifest.json").read_text(encoding="utf-8"))))
    return _Input(kind, registry, repo, subset, splits, paths, columns, task.get_example, backing)


def _metadata(paths):
    groups = []
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            metadata = parquet.metadata
            for group in range(metadata.num_row_groups):
                size = metadata.row_group(group).num_rows
                if size:
                    groups.append(_Group(path, group, size))
    return groups


def _plan(groups, limit, rng, *, census=False):
    """Sample from equal-sized ordinal strata, reading at most one group each.

    A uniform ordinal selects its row-group intersection with the stratum, i.e.
    probability proportional to intersection size. Uniform within-intersection
    sampling is weighted by stratum rows / sample rows. A tiny group may reduce
    the draw size, but neither sparse shards nor short tails are overweighted.
    """
    if census:
        return [_Draw(group, range(group.size), Fraction(1)) for group in groups]
    ends = tuple(accumulate(group.size for group in groups))
    total = ends[-1]
    limit = min(limit, total)
    strata = min(limit, _MAX_STRATA, max(1, len(groups) // 2))
    draws = []
    for i in range(strata):
        start, stop = i * total // strata, (i + 1) * total // strata
        j = bisect_right(ends, rng.randrange(start, stop))
        offset = ends[j - 1] if j else 0
        available = range(max(start - offset, 0), min(stop, ends[j]) - offset)
        count = min(len(available), (i + 1) * limit // strata - i * limit // strata)
        rows = tuple(sorted(rng.sample(available, count)))
        draws.append(_Draw(groups[j], rows, Fraction(stop - start, count)))
    return draws


def _digest(items):
    digest = sha256()
    for item in items:
        digest.update(json.dumps(item, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _events(source, table, aliases):
    if source.kind == "pretrain":
        rows = _Rows(table)

        def formatted(index):
            record = rows[index]
            return source.formatter(record), record
    else:
        backing = table if source.backing == "table" else _Rows(table)
        task = SimpleNamespace(**{source.backing: backing})

        def formatted(index):
            record = source.formatter(task, index)
            return {"messages": record["messages"]}, record

    def evaluate(index, counts):
        if source.registry == "magicoder" and table["lang"][index].as_py() != "python":
            counts["outside_catalog"] += 1
            return
        if source.registry == "mbpp":
            task_id = table["task_id"][index].as_py()
            if not (1 <= task_id <= 10 or 511 <= task_id <= 974):
                raise AuditError("MBPP cache contains a task id outside the approved splits")
        counts["catalog"] += 1
        doc, record = formatted(index)
        empty = doc is None or not doc_text(doc).strip()
        partition = None
        if empty:
            counts["empty"] += 1
        elif source.kind == "sft":
            partition = data_v1_filters.sft_partition(doc)
            counts["partition", partition] += 1
            if source.registry == "tinygsm":
                # Report the same shape check independently of the reservation outcome.
                entry = data_v1_filters._tiny_entry(doc["messages"][1]["content"])
                shape = "invalid" if entry is None else data_v1_filters._tiny_shape(*entry)
                counts["shape", partition, shape] += 1
            if source.registry == "gsm8k" and partition == "train":
                calls = sum(part["type"] == "python" for part in doc["messages"][1]["content"])
                counts["calls", min(calls, 3)] += 1

        kept = []
        for alias, predicate in aliases:
            if empty:
                disposition = "empty"
            elif predicate is None or predicate(doc, record):
                disposition = "kept"
            elif partition == "staff_excluded":
                disposition = "staff_excluded"
            elif partition == "holdout":
                disposition = "external_holdout"
            else:
                disposition = "predicate_rejected"
            counts["alias", alias, disposition] += 1
            kept.append(disposition == "kept")
        for (i, a), (j, b) in combinations(enumerate(kept), 2):
            counts["pair", i, j, _PAIR_CELLS[2 * a + b]] += 1

    return evaluate


def _bind_aliases(base, specs):
    aliases = [(alias, load_filter(spec["filter"]) if "filter" in spec else None) for alias, spec in specs]
    fit_predicates = (data_v1_filters.keep_magicoder_broad, data_v1_filters.keep_magicoder_compact)
    if not any(predicate in fit_predicates for _, predicate in aliases):
        return aliases, None

    # Read one snapshot of the same trusted pickle as the stock tokenizer loader,
    # so the reported digest identifies exactly the encoding the predicates use.
    path = Path("tokenizer/tokenizer.pkl")
    payload = (base / path).read_bytes()
    tokenizer = RustBPETokenizer(pickle.loads(payload), "<|bos|>")
    return (
        [(name, partial(predicate, tokenizer=tokenizer) if predicate in fit_predicates else predicate)
         for name, predicate in aliases],
        {"path": path.as_posix(), "sha256": sha256(payload).hexdigest()},
    )


def _audit_input(base, source, specs, per_source, seed):
    groups = _metadata(source.paths)
    if not groups:
        raise AuditError(f"no cached rows for {source.registry}")
    population = sum(g.size for g in groups)
    census = source.registry == "mbpp"
    if census and population != 474:
        raise AuditError(f"expected 474 approved MBPP rows; found {population} cached rows")
    rng = random.Random(f"data-v1:{source.kind}:{source.registry}:{seed}")
    draws = _plan(groups, per_source, rng, census=census)
    aliases, tokenizer = _bind_aliases(base, specs)

    sample = Counter()
    estimates = Counter()
    sampled_groups = decoded_rows = 0
    sampled_shards = set()
    for path, file_draws in groupby(draws, key=lambda draw: draw.group.path):
        sampled_shards.add(path)
        with pq.ParquetFile(path) as parquet:
            for group, group_draws in groupby(file_draws, key=lambda draw: draw.group):
                sampled_groups += 1
                decoded_rows += group.size
                table = parquet.read_row_group(group.group, columns=source.columns)
                evaluate = _events(source, table, aliases)
                for draw in group_draws:
                    batch = Counter()
                    for index in draw.rows:
                        evaluate(index, batch)
                    sample.update(batch)
                    for key, value in batch.items():
                        estimates[key] += draw.expansion * value

    def count(key):
        return {"sample_rows": sample[key], "estimated_rows": float(estimates[key])}

    def rate(kept, catalog):
        return float(kept / catalog) if catalog else None

    dispositions = {}
    for alias, spec in specs:
        ref = spec.get("filter")
        counts = {name: count(("alias", alias, name)) for name in _DISPOSITIONS}
        retained = ("alias", alias, "kept")
        dispositions[alias] = {
            "spec": spec,
            "reference_rule": _RULES[ref.rsplit(":", 1)[-1] if ref else None],
            "dispositions": counts,
            "discarded": {"sample_rows": sample["catalog"] - sample[retained],
                          "estimated_rows": float(estimates["catalog"] - estimates[retained])},
            "sample_keep_rate_of_catalog_rows": rate(sample[retained], sample["catalog"]),
            "estimated_keep_rate_of_catalog_rows": rate(estimates[retained], estimates["catalog"]),
        }
    parts = ("train", "holdout", "staff_excluded")
    relative = {path: path.relative_to(base).as_posix() for path in source.paths}
    report = {
        "pin": {"kind": source.kind, "registry": source.registry, "repo": source.repo,
                "config": source.subset, "splits": source.splits,
                "catalog_subset": "lang == 'python'" if source.registry == "magicoder" else None},
        "sample": {
            "method": "census" if census else "stratified_two_stage",
            "cached_parquet_rows": population,
            "sampled_parquet_rows": sum(len(draw.rows) for draw in draws),
            "cached_shards": len(source.paths), "sampled_shards": len(sampled_shards),
            "nonempty_cached_row_groups": len(groups), "sampled_row_groups": sampled_groups,
            "rows_in_decoded_row_groups": decoded_rows, "strata": None if census else len(draws),
            "metadata_frame_sha256": _digest((relative[g.path], g.group, g.size) for g in groups),
            "sample_coordinates_sha256": _digest((relative[d.group.path], d.group.group, i)
                                                 for d in draws for i in d.rows),
        },
        "catalog_rows": count("catalog"),
        "outside_catalog_rows": count("outside_catalog"),
        "format_empty": count("empty"),
        "aliases": dispositions,
        "paired_overlap": [
            {"left": left, "right": right, **{cell: count(("pair", i, j, cell)) for cell in _PAIR_CELLS}}
            for (i, (left, _)), (j, (right, _)) in combinations(enumerate(specs), 2)
        ],
    }
    if tokenizer is not None:
        report["tokenizer"] = tokenizer
    if source.kind == "sft":
        report["sft_partition_nonempty"] = {part: count(("partition", part)) for part in parts}
    if source.registry == "tinygsm":
        report["tiny_shape_by_partition"] = {
            part: {shape: count(("shape", part, shape)) for shape in ("invalid", "linear", "broader")}
            for part in parts
        }
    if source.registry == "gsm8k":
        report["native_call_count_after_reservation"] = {
            bucket: count(("calls", i)) for i, bucket in enumerate(("0", "1", "2", "3_or_more"))
        }
    return report


def run_audit(base, per_source, seed):
    config = json.loads(_CONFIG.read_text(encoding="utf-8"))
    scopes = {}
    for kind in ("pretrain", "sft"):
        for alias, spec in config[kind].items():
            key = (kind, spec["registry"], spec.get("num_shards"))
            scopes.setdefault(key, []).append((alias, spec))
    reports = []
    for (kind, registry, num_shards), specs in scopes.items():
        source = _open_input(base, kind, registry, num_shards)
        reports.append(_audit_input(base, source, specs, per_source, seed))
    references = (_CONFIG, Path(data_v1_filters.__file__), _ROOT / "scripts/prepare_data.py",
                  _ROOT / "nanochat/rl_exclude.json")
    return {
        "stage": "after fixed formatting and configured selection; before standard dedup, decontamination, split or exposure",
        "seed": seed,
        "python": sys.version.split()[0],
        "requested_max_rows_per_source_except_mbpp": per_source,
        "reference_sha256": {path.relative_to(_ROOT).as_posix(): sha256_file(path) for path in references},
        "sft_reference_rule": (
            "Staff document-key exclusions take precedence over salted lexical-family reservation. "
            "The 5% hash bucket cutoff is a family rule, not a guarantee of a 5% row holdout; "
            "train denotes only raw eligibility, not a built training split."
        ),
        "limits": [
            "Counts are scoped to approved paths and cached exports only; metadata digests identify layout, not file contents.",
            "A row-group fragment is drawn proportional to its size within each ordinal stratum, then rows are sampled uniformly without replacement. Estimates expand each observed row by stratum size / draw size.",
            "Alias and paired overlap counts share the same catalog rows per source. Non-Python export rows are outside Magicoder's catalog, not alias discards. Neither in paired overlap includes catalog rows rejected by both.",
            "Sample rows can cluster by row group or problem family, and rare flags may be missed; there are no IID confidence intervals. Census counts are exact for the cached MBPP splits only.",
            "Raw row supply estimates (even when a census) cannot certify the number of distinct built train rows, tokens, family-level leakage, answer correctness, or usefulness.",
        ],
        "sources": reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--base-dir", type=Path,
                        default=Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache/nanochat"),
                        help="Existing trusted cache root (default: NANOCHAT_BASE_DIR or ~/.cache/nanochat)")
    parser.add_argument("--per-source", type=int, default=128,
                        help=f"Maximum sampled rows per source (1–{_MAX_PER_SOURCE}); MBPP is always a 474-row census")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible source samples (default: %(default)s)")
    args = parser.parse_args(argv)
    if not 1 <= args.per_source <= _MAX_PER_SOURCE:
        parser.error(f"--per-source must be between 1 and {_MAX_PER_SOURCE}")
    try:
        report = run_audit(args.base_dir.expanduser(), args.per_source, args.seed)
    except (AuditError, OSError) as error:
        parser.exit(1, f"Offline audit: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
