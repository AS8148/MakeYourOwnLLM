"""Compare internal PT panels and verify document-level exclusion, without opening eval rows.

`profile` samples original built rows and independently joins pinned raw provenance.
`verify` scans every loader-visible train file in explicitly declared comparison
arms. `plan` emits a stock build config/mixture and a pinned filter sidecar;
`materialize` publishes a val-only diagnostic under the verified source cache.
`evaluate` scores that finite panel with a pinned PT checkpoint, once
per document, using fixed evaluation assets and stock BPB reduction. Checkpoint
metadata matching does not attest which training inputs the optimizer saw.
"""

import argparse
import ast
from array import array
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import pickle
from pathlib import Path
import random
from statistics import median
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from catalog_pt_full_capacity import _FUNCTIONS, _has_own_logic
from nanochat.datapipe import NGRAM, NGRAM_SHORT, PIPELINE_VERSION, doc_key, load_filter, sha256_file
from nanochat.dataset import write_parquet_docs
from nanochat.tokenizer import RustBPETokenizer
from scripts.prepare_data import SOURCES
from .pretrain_quality import _has_local_example, _has_worked_arithmetic


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/data/focused.json"
LOCK = ROOT / "configs/data/focused.lock.json"
MIXTURE = ROOT / "configs/mixtures/focused.json"
FIFTH_ALIAS = "fineweb_long_horizon_five"
FIFTH_ACCEPTANCE = "f8f11eff9d2e90f42c0b70378e356c2f35fa5473d9f956dabbb5480557e701b5"
FIFTH_COORDINATES = "2b4ed4a9e3c8115a9f7b81f267eb8c550b0b8b86cefcf4302ab16eee57561226"
FIFTH_RAW = "c862bb4620c4a8037872b753e4520abdf2ec01a627bd9cab375f946cf7d21208"
FIFTH_URL = "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb/parquet/sample-10BT/train/4.parquet"
FILTER_PREFIX = "exclude_for_"
TOKENIZER_DOC_CAP = 10_000
TOKENIZER_CHAR_CAP = 2_000_000_000
VERSION = 2
PANEL_CACHE = "pt-holdout-panels"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new(path, value, *, compact=False, ordered=False):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=not ordered, indent=None if compact else 2)
        stream.write("\n")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pin(path, expected):
    actual = sha256_file(path)
    _require(actual == expected, f"SHA-256 mismatch: {path}")
    return actual


def _identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _arm_weights(weights):
    total = sum(weights.values())
    return {alias: weight / total for alias, weight in weights.items()}



def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _focused():
    lock = _json(LOCK)
    _pin(CONFIG, lock["repository_inputs"]["files"][CONFIG.relative_to(ROOT).as_posix()])
    _pin(MIXTURE, lock["pretrain_mixture_sha256"])
    config, weights = _json(CONFIG)["pretrain"], _json(MIXTURE)["sources"]
    _require(config.keys() == weights.keys() == lock["sources"]["pretrain"].keys(), "focused alias roster changed")
    _check_weights(weights)
    return lock, config, _arm_weights(weights)


def _check_weights(weights):
    _require(isinstance(weights, dict) and weights and all(
        type(w) in (int, float) and w > 0 and math.isfinite(w) for w in weights.values()),
        "arm requires a nonempty positive finite stock mixture")


def _source(base, alias, fingerprint, spec=None):
    _require(alias and Path(alias).name == alias and alias not in {".", ".."}, f"unsafe PT alias {alias!r}")
    root = base / "data" / alias
    manifest = _json(root / "manifest.json")
    _require((manifest["name"], manifest["kind"], manifest["pipeline_version"]) == (
        alias, "pretrain", PIPELINE_VERSION), f"bad stock manifest for {alias}")
    _require(spec is None or spec == manifest["spec"], f"spec mismatch for {alias}")
    _require(manifest["spec"].get("registry") in SOURCES, f"not an approved PT alias: {alias}")
    files = {f"{split}/{path.name}": path for split in ("train", "val")
             for path in (root / split).glob("*.parquet")}
    outputs = manifest["outputs"]
    declared = {entry["file"]: entry for entry in outputs}
    _require(len(declared) == len(outputs) and files.keys() == declared.keys(), f"loader file roster mismatch for {alias}")
    fingerprint_input = {"spec": manifest["spec"], "version": PIPELINE_VERSION,
                         "outputs": [(o["file"], o["content_sha256"]) for o in outputs]}
    computed = _digest(json.dumps(fingerprint_input, sort_keys=True))
    _require(computed == fingerprint == manifest["fingerprint"], f"fingerprint mismatch for {alias}")
    sizes = {}
    for rel, path in files.items():
        _require(path.stat().st_size == declared[rel]["bytes"], f"file size mismatch: {path}")
        with pq.ParquetFile(path) as parquet:
            sizes[rel] = parquet.metadata.num_rows
    for split in ("train", "val"):
        _require(sum(n for rel, n in sizes.items() if rel.startswith(split + "/")) == manifest["counts"][split],
                 f"row count mismatch for {alias}/{split}")
    _require(manifest["counts"]["train"] > 0 and all(
        n > 0 for rel, n in sizes.items() if rel.startswith("train/")), f"empty train file or alias: {alias}")
    return manifest, files, sizes


def _ordinals(sizes, split, count, low, seed):
    files = sorted((rel, rows) for rel, rows in sizes.items() if rel.startswith(split + "/"))
    total = sum(n for _, n in files)
    _require(0 <= low <= total, f"invalid {split} ordinal range")
    ordinals = iter(range(low, total) if count is None else
                    sorted(random.Random(seed).sample(range(low, total), min(count, total - low))))
    selected = next(ordinals, None)
    start = 0
    for rel, n in files:
        rows = []
        while selected is not None and selected < start + n:
            rows.append(selected - start)
            selected = next(ordinals, None)
        if rows:
            yield rel, rows, start
        start += n


def _read_rows(path, rows, expected_content=None):
    """Read selected rows; optionally authenticate the whole file in that pass."""
    with pq.ParquetFile(path) as parquet:
        cursor = start = 0
        digest = hashlib.sha256() if expected_content is not None else None
        for group in range(parquet.num_row_groups):
            end = start + parquet.metadata.row_group(group).num_rows
            selected = cursor < len(rows) and rows[cursor] < end
            if digest is not None or selected:
                texts = parquet.read_row_group(group, columns=["text"], use_threads=False).column(0)
                if digest is not None:
                    texts = texts.to_pylist()
                    for text in texts:
                        digest.update(text.encode())
                        digest.update(b"\0")
                while cursor < len(rows) and rows[cursor] < end:
                    text = texts[rows[cursor] - start]
                    yield rows[cursor], text if digest is not None else text.as_py()
                    cursor += 1
            if digest is None and cursor == len(rows):
                break
            start = end
        _require(cursor == len(rows), f"sample locator out of range: {path}")
        _require(digest is None or digest.hexdigest() == expected_content, f"content mismatch: {path}")


def _signals(registry, text):
    if registry == "finemath":
        return ["exact_worked_pair"] if _has_worked_arithmetic(text) else []
    if registry == "codeparrot":
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return []
        flags = ["parseable_python"]
        if any(isinstance(fn, _FUNCTIONS) and _has_own_logic(fn) for fn in tree.body):
            flags.append("top_level_function_with_own_logic")
        if _has_local_example(text):
            flags.append("static_local_example")
        return flags
    return []


def _samples(base, alias, fingerprint, spec, split, count, seed, tokenizer, *, low=0, skip=(), authenticate=False):
    manifest, files, sizes = _source(base, alias, fingerprint, spec)
    registry = manifest["spec"]["registry"]
    expected = {o["file"]: o["content_sha256"] for o in manifest["outputs"]} if authenticate else {}
    skipped = set(skip)
    samples = []
    for rel, rows, start in _ordinals(sizes, split, count, low, f"{seed}:{alias}:{split}"):
        stream = ((row, text) for row, text in _read_rows(files[rel], rows, expected.get(rel)) if start + row not in skipped)
        while batch := list(itertools.islice(stream, 32)):
            ids = tokenizer.encode([text for _, text in batch], num_threads=2)
            for (row, text), tokens in zip(batch, ids, strict=True):
                samples.append({"alias": alias, "file": rel, "row": row, "ordinal": start + row,
                                "registry": registry, "sha256": _digest(text), "stock_key": doc_key(text),
                                "utf8_bytes": len(text.encode()), "tokens": len(tokens),
                                "signals": _signals(registry, text)})
    # Draw order is independent of physical train order but reproducible.
    random.Random(f"{seed}:{alias}:{split}:order").shuffle(samples)
    return manifest, samples


def _raw_path(base, registry, index):
    spec = SOURCES[registry]
    return base / "raw" / spec["repo"].replace("/", "--") / spec["config"] / spec["split"] / f"{index:05d}.parquet"


def _origin(registry, value):
    if not isinstance(value, str) or not value:
        return None
    if registry == "codeparrot":
        name = value.strip().lower()
        return name if name.count("/") == 1 else None
    try:
        host = urlsplit(value).hostname
    except ValueError:
        return None
    return host.lower().removeprefix("www.").rstrip(".") if host else None


def _raw_join(base, registry, index, pin, targets):
    path = _raw_path(base, registry, index)
    identity = _identity(path)
    _pin(path, pin["sha256"])
    field = SOURCES[registry]["columns"][0]
    origin_field = "repo_name" if registry == "codeparrot" else "url"
    start = 0
    with pq.ParquetFile(path) as parquet:
        has_origin = origin_field in parquet.schema_arrow.names
        for batch in parquet.iter_batches(columns=[field, origin_field] if has_origin else [field],
                                           batch_size=1024, use_threads=False):
            origins = batch.column(1) if has_origin else None
            for row, text in enumerate(batch.column(0).to_pylist()):
                if text is None:
                    continue
                matches = targets.get(hashlib.sha256(text.encode()).digest())
                if matches is None:
                    continue
                origin = _origin(registry, origins[row].as_py()) if has_origin else None
                if index not in matches:
                    matches[index] = {"shard": index, "first_exact_row": start + row,
                                      "raw_matches": 1, "origin": origin}
                else:
                    hit = matches[index]
                    hit["raw_matches"] += 1
                    if hit["origin"] != origin:
                        hit["origin"] = None
            start += batch.num_rows
        _require(start == parquet.metadata.num_rows, f"incomplete raw scan at {path}")
    _require(_identity(path) == identity, f"raw input changed during scan: {path}")
    return {**pin, "shard": index, "rows": start, "bytes": identity[3], "identity": identity,
            "origin_column": origin_field if has_origin else None}


def _attach_provenance(records, targets, alias_shards):
    for row in records:
        hits = targets[row["registry"]][bytes.fromhex(row["sha256"])]
        available = [hits[i] for i in alias_shards[row["alias"]] if i in hits]
        # The stock writer's first-input-only val rule is an independent locator
        # constraint; cross-shard train provenance is never inferred from chunks.
        if row["file"].startswith("val/"):
            available = [hit for hit in available if hit["shard"] == 0]
        elif row["alias"] == FIFTH_ALIAS:
            # Accepted physical receipt verifies the canonical prefix and append seam.
            available = [hit for hit in available if hit["shard"] == 4]
        row["raw_status"] = "exact" if available else "not_proven"
        row["raw_matches"] = available
        row["shard"] = available[0]["shard"] if len(available) == 1 else None
        row["origin"] = available[0]["origin"] if len(available) == 1 else None


def _interleave(groups):
    queue = deque(map(iter, groups))
    while queue:
        group = queue.popleft()
        item = next(group, None)
        if item is not None:
            yield item
            queue.append(group)


def _stratified(records):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in records:
        if row["shard"] is not None:
            grouped[row["shard"]][row["origin"]].append(row)
    # Dict insertion order reflects the seeded sample's shuffled rank. Within
    # a shard cycle among observed hosts/repos, then cycle among shards.
    return list(_interleave(_interleave(origins.values()) for origins in grouped.values()))


def _profile_rows(records):
    lengths = sorted(row["tokens"] for row in records)
    shard_counts = Counter(f"{row['registry']}:{row['shard']}" for row in records if row["shard"] is not None)
    origins = Counter(row["origin"] for row in records if row["origin"] is not None)
    context_fit = [row for row in records if row["tokens"] <= 1024]
    return {"rows": len(records), "raw_shards": dict(shard_counts),
            "late_rows": sum(row["shard"] not in {None, 0} for row in records),
            "unproven_raw_rows": sum(not row["raw_matches"] for row in records),
            "ambiguous_shard_rows": sum(len(row["raw_matches"]) > 1 for row in records),
            "origin_rows": sum(origins.values()), "distinct_origins": len(origins),
            "top_origin_share_of_known": max(origins.values()) / sum(origins.values()) if origins else None,
            "tokens_total_without_bos": sum(lengths), "utf8_bytes": sum(row["utf8_bytes"] for row in records),
            "token_length_quantiles": {"p10": lengths[(len(lengths) - 1) // 10], "p50": median(lengths),
                                       "p90": lengths[(len(lengths) - 1) * 9 // 10]} if lengths else {},
            "whole_row_fit_at_1024": len(context_fit),
            "static_signals": dict(Counter(s for row in records for s in row["signals"])),
            "static_signals_in_full_row_fit": dict(Counter(s for row in context_fit for s in row["signals"])),
            "exact_duplicate_rows": len(records) - len({row["sha256"] for row in records}),
            "normalized_duplicate_rows": len(records) - len({row["stock_key"] for row in records})}


def _panel_summary(rows, weights):
    aliases = defaultdict(list)
    for row in rows:
        aliases[row["alias"]].append(row)
    return {"total": _profile_rows(rows), "aliases": {alias: _profile_rows(group) for alias, group in aliases.items()},
            "focused_fetch_weight_of_represented_aliases": sum(weights.get(alias, 0) for alias in aliases)}


def _fifth_evidence(base, focused):
    acceptance_path = base / "physical-acceptance.json"
    coordinates_path = base / "fifth-body-cross-shard" / "coordinates.json"
    _pin(acceptance_path, FIFTH_ACCEPTANCE)
    _pin(coordinates_path, FIFTH_COORDINATES)
    acceptance = _json(acceptance_path)
    prefix = acceptance["canonical_unchanged"]
    _require(prefix["fingerprint"] == focused["sources"]["pretrain"]["fineweb"], "optional acceptance used a different canonical prefix")
    _pin(base / "data" / FIFTH_ALIAS / "manifest.json", acceptance["manifest_sha256"])
    # Drop all witnessed shared selected-body matches, including uncertain or
    # boilerplate hits; this is a conservative scoped guard, not semantic dedup.
    witnesses = {append for _, _, hits in _json(coordinates_path) for append, _ in hits}
    # Cross-check the accepted exact-prefix seam against the active manifest.
    physical = acceptance["stock_physical"]
    canonical_rows = physical["canonical_train"]
    _require(all(canonical_rows <= i < canonical_rows + physical["append_rows"] for i in witnesses),
             "known body-witness append ordinal out of bounds")
    return acceptance, canonical_rows, witnesses


def _optional_fifth(base, count, seed, tokenizer, focused):
    acceptance, canonical_rows, witnesses = _fifth_evidence(base, focused)
    manifest, records = _samples(base, FIFTH_ALIAS, acceptance["fingerprint"],
                                 {"registry": "fineweb", "num_shards": 5}, "train", count, seed,
                                 tokenizer, low=canonical_rows, skip=witnesses, authenticate=True)
    _require(manifest["counts"] == acceptance["counts"], "optional acceptance count mismatch")
    return records, {"base": str(base), "fingerprint": manifest["fingerprint"], "append_starts_at": canonical_rows,
                     "known_body_witness_append_rows": len(witnesses), "sampled_known_body_rows_skipped": min(
                         count, manifest["counts"]["train"] - canonical_rows) - len(records),
                     "acceptance_sha256": FIFTH_ACCEPTANCE, "coordinates_sha256": FIFTH_COORDINATES}


def profile(base, samples, seed, fifth_base=None):
    lock, config, weights = _focused()
    tokenizer_path = base / "tokenizer" / "tokenizer.pkl"
    _pin(tokenizer_path, lock["tokenizer_sha256"])
    tokenizer = RustBPETokenizer.from_directory(str(tokenizer_path.parent))
    stock, pools, inventories = [], {}, {}
    for alias, spec in config.items():
        fingerprint = lock["sources"]["pretrain"][alias]
        manifest, validation = _samples(base, alias, fingerprint, spec, "val", None, seed, tokenizer, authenticate=True)
        _, train = _samples(base, alias, fingerprint, spec, "train", samples, seed, tokenizer)
        pins = lock["raw_inputs"]["pretrain"][spec["registry"]][:spec["num_shards"]]
        _require([v["url"] for v in manifest["inputs"]] == [pin["url"] for pin in pins], f"raw manifest URL mismatch: {alias}")
        # Keep the control size fixed even if the requested sample underfills.
        stock.extend(validation)
        pools[alias] = train
        inventories[alias] = manifest["counts"]
    extras, fifth = [], None
    if fifth_base is not None:
        extras, fifth = _optional_fifth(fifth_base, samples, seed, tokenizer, lock)
        _require(fifth["append_starts_at"] == inventories["fineweb"]["train"], "optional prefix seam differs from canonical length")
    records = [*stock, *itertools.chain.from_iterable(pools.values()), *extras]
    raw = {}
    targets = defaultdict(dict)
    for row in records:
        targets[row["registry"]].setdefault(bytes.fromhex(row["sha256"]), {})
    for registry, pins in lock["raw_inputs"]["pretrain"].items():
        raw[registry] = [_raw_join(base, registry, i, pin, targets[registry]) for i, pin in enumerate(pins)]
    if fifth is not None:
        raw["fineweb"].append(_raw_join(fifth_base, "fineweb", 4, {"url": FIFTH_URL, "sha256": FIFTH_RAW}, targets["fineweb"]))
    _attach_provenance(records, targets, {**{name: range(spec["num_shards"]) for name, spec in config.items()}, FIFTH_ALIAS: range(5)})
    for index, row in enumerate(records):
        row["id"] = index
    stratified = {alias: _stratified(rows) for alias, rows in pools.items()}
    controls = {alias: inventories[alias]["val"] for alias in config}
    selections = {
        "stock": stock,
        "uniform_matched": [r for alias, rows in pools.items() for r in rows[:controls[alias]]],
        "stratified_matched": [r for alias, rows in stratified.items() for r in rows[:controls[alias]]],
        "stratified_pool": [r for rows in stratified.values() for r in rows],
        "stock_web": [r for r in stock if r["alias"] == "fineweb"],
    }
    targets_by_panel = {"uniform_matched": controls, "stratified_matched": controls}
    if fifth is not None:
        selections["fifth"] = _stratified(extras)
        selections["fifth_matched"] = selections["fifth"][:controls["fineweb"]]
        targets_by_panel["fifth_matched"] = {FIFTH_ALIAS: controls["fineweb"]}
    panels = {}
    for name, rows in selections.items():
        actual = Counter(row["alias"] for row in rows)
        targets = targets_by_panel.get(name, {})
        panels[name] = {"ids": [row["id"] for row in rows], "summary": _panel_summary(rows, weights),
                        "matched_control_counts": targets,
                        "underfill": {alias: target - actual[alias] for alias, target in targets.items()
                                      if actual[alias] < target}}
    return {"version": VERSION, "stage": "profile", "base": str(base), "lock_sha256": sha256_file(LOCK),
            "focused_fingerprints": lock["sources"]["pretrain"], "tokenizer_sha256": lock["tokenizer_sha256"],
            "seed": seed, "sample_per_alias": samples, "focused_fetch_weights": weights, "raw_files": raw,
            "stock_counts": inventories, "optional_fifth": fifth, "records": records,
            "panels": panels,
            "scope": {"comparison": "stock vs alias-matched simple random built-train samples and deterministic shard/origin round robin; pool is a candidate surface, not a final quota",
                      "raw_provenance": "exact unmodified text join; stock val constrained to raw part 0 and accepted optional Web append to raw part 4; otherwise multiple possible shards are ambiguous",
                      "origin": "known URL host (not registrable domain) or GitHub repo name; not a family exclusion",
                      "signals": "ordinary tokenizer length; full packed row can hold T ordinary tokens plus BOS, not a realized packing measurement; static signals do not execute programs or certify every span",
                      "mixture": "active aliases and requested fetched-token weights, not model exposure nor equal weighting of holdout documents"}}


def _rows(path):
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(columns=["text"], batch_size=1024, use_threads=False):
            yield from batch.column(0).to_pylist()


class _TokenizerPrefix:
    """Exact traversal rules from stock tok_train.py, independent of PT mix."""

    def __init__(self, char_cap=TOKENIZER_CHAR_CAP, doc_cap=TOKENIZER_DOC_CAP):
        self.char_cap = char_cap
        self.doc_cap = doc_cap
        self.characters = self.rows = 0

    def take(self, lengths):
        """Number of originals admitted from the next lexical part."""
        if self.characters > self.char_cap:
            return 0
        added = sum(lengths)
        if added <= self.char_cap - self.characters:
            self.characters += added
            self.rows += len(lengths)
            return len(lengths)
        for count, length in enumerate(lengths, 1):
            self.characters += length
            if self.characters > self.char_cap:
                self.rows += count
                return count
        raise AssertionError("prefix crossing inconsistent")


def _scan_file(job, keys):
    alias, rel, path, before, size, expected_sha, train, expected_rows, doc_cap = job
    _require(_identity(path) == before, f"file changed before scan: {path}")
    _require(all(type(i) is int and 0 <= i < size for i in expected_rows), f"sample out of range: {alias}/{rel}")
    digest = hashlib.sha256()
    hits, prefix_hits = defaultdict(list), defaultdict(list)
    lengths = array("H") if doc_cap is not None else None
    n = verified_samples = 0
    for row, text in enumerate(_rows(path)):
        data = text.encode()
        digest.update(data)
        digest.update(b"\0")
        sample = expected_rows.get(row)
        key = doc_key(text) if train or sample is not None else None
        possible = train and key in keys
        if possible or sample is not None:
            exact = hashlib.sha256(data).hexdigest()
            if sample is not None:
                _require((exact, key) == sample, f"sampled text or stock key mismatch: {alias}:{rel}:{row}")
                verified_samples += 1
            if possible:
                hits[key].append([rel, row, exact, len(data)])
        if lengths is not None:
            length = len(text)
            lengths.append(min(length, doc_cap))
            if possible:
                prefix_hits[key].append([rel, row, "source_original"])
            if length > doc_cap and (prefix_key := doc_key(text[:doc_cap])) in keys:
                prefix_hits[prefix_key].append([rel, row, "fed_prefix"])
        n += 1
    check = digest.hexdigest()
    _require(n == size and check == expected_sha and _identity(path) == before, f"content mismatch or changed file: {path}")
    proof = {"rows": n, "content_sha256": check, "identity": before}
    return rel, proof, verified_samples, dict(hits), lengths, dict(prefix_hits)


def _init_file_worker(keys):
    global _file_worker_keys
    _file_worker_keys = keys


def _scan_file_jobs(jobs):
    return [_scan_file(job, _file_worker_keys) for job in jobs]


def _effective_workers(requested, job_count):
    try:
        usable = len(os.sched_getaffinity(0))
    except (AttributeError, NotImplementedError, OSError):
        usable = os.cpu_count() or 1
    # The Windows ProcessPoolExecutor has this limit even on larger hosts.
    portable_limit = 61 if os.name == "nt" else usable
    return max(1, min(requested, job_count, usable, portable_limit))


def _prepare_source_scan(base, alias, fingerprint, tokenizer=None, *, samples=None, scan_train=True,
                         verify_val=False, reuse=None):
    manifest, files, sizes = _source(base, alias, fingerprint)
    declared = {o["file"]: o["content_sha256"] for o in manifest["outputs"]}
    samples = samples or {}
    train_files = {rel for rel in files if rel.startswith("train/")}
    val_files = files.keys() - train_files
    selected = (train_files if scan_train else set()) | (val_files if verify_val else set()) | samples.keys()
    _require(selected <= files.keys(), f"unknown sampled file in {alias}")
    snapshots = {rel: _identity(files[rel]) for rel in sorted(selected)}
    if reuse is not None:
        previous, previous_hits, previous_tokenizer = reuse
        old_files = previous["files"]
        if (previous["fingerprint"] == fingerprint and previous["scan_train"] >= scan_train
                and previous["profile_rows_verified"] == sum(len(rows) for rows in samples.values())
                and (tokenizer is None or previous_tokenizer is not None)
                and all(rel in old_files and old_files[rel]["identity"] == identity
                        and old_files[rel]["content_sha256"] == declared[rel]
                        and old_files[rel]["rows"] == sizes[rel] for rel, identity in snapshots.items())
                and all(rel in files and _identity(files[rel]) == item["identity"]
                        for rel, item in old_files.items() if rel not in snapshots)):
            def finish_reuse(_results):
                if tokenizer is not None:
                    tokenizer.rows, tokenizer.characters = previous_tokenizer
                return {**previous, "reused": True}, previous_hits

            return (), finish_reuse
    jobs = [(alias, rel, files[rel], before, sizes[rel], declared[rel], scan_train and rel in train_files,
             {i: (row["sha256"], row["stock_key"]) for i, row in samples.get(rel, {}).items()},
             tokenizer.doc_cap if tokenizer is not None and scan_train and rel in train_files else None)
            for rel, before in snapshots.items()]
    # A sampled-only optional source may be on a separate slow disk. Keep
    # those files sequential while the main corpus uses independent jobs.
    groups = tuple((job,) for job in jobs) if scan_train or alias != FIFTH_ALIAS else ((jobs,) if jobs else ())

    def finish(results):
        hits, tokenizer_hits, files_proof = defaultdict(list), defaultdict(list), {}
        verified_samples = 0
        for rel, proof, count, file_hits, lengths, prefix_hits in results:
            files_proof[rel] = proof
            verified_samples += count
            for key, records in file_hits.items():
                hits[key].extend(records)
            if lengths is not None and (admitted := tokenizer.take(lengths)):
                for key, records in prefix_hits.items():
                    kept = [record for record in records if record[1] < admitted]
                    if kept:
                        tokenizer_hits[key].extend(kept)
        _require(all(_identity(files[rel]) == before for rel, before in snapshots.items()),
                 f"source changed during verification: {alias}")
        return {"fingerprint": fingerprint, "files": files_proof, "scan_train": scan_train,
                "profile_rows_verified": verified_samples, "train_rows": manifest["counts"]["train"],
                "val_rows": manifest["counts"]["val"], "normalized_hits": dict(hits), "reused": False}, dict(tokenizer_hits)

    return groups, finish


def _scan_source(base, alias, fingerprint, keys, tokenizer=None, **kwargs):
    groups, finish = _prepare_source_scan(base, alias, fingerprint, tokenizer, **kwargs)
    return finish(_scan_file(job, keys) for group in groups for job in group)


def _arm(path):
    value = _json(path)
    _require(value.keys() == {"name", "base", "mixture", "fingerprints"}, "arm must contain name/base/mixture/fingerprints")
    _require(isinstance(value["name"], str) and value["name"] and value["name"] != "focused",
             "focused arm name is reserved; declare another arm name")
    _check_weights(value["mixture"])
    _require(value["mixture"].keys() == value["fingerprints"].keys(), "arm fingerprints must cover exactly its positive-weight mixture aliases")
    return value


def _profile_sources(doc, lock):
    base = Path(doc["base"]).resolve(strict=True)
    sources = {alias: (base, fingerprint) for alias, fingerprint in lock["sources"]["pretrain"].items()}
    optional = doc["optional_fifth"]
    if optional is not None:
        fifth_base = Path(optional["base"]).resolve(strict=True)
        acceptance, seam, witnesses = _fifth_evidence(fifth_base, lock)
        _require(optional["fingerprint"] == acceptance["fingerprint"], "optional source fingerprint mismatch")
        sources[FIFTH_ALIAS] = (fifth_base, acceptance["fingerprint"])
    groups = defaultdict(lambda: defaultdict(dict))
    for i, row in enumerate(doc["records"]):
        alias, rel, ordinal = row["alias"], row["file"], row["row"]
        _require(row["id"] == i and alias in sources and ordinal not in groups[alias][rel],
                 "invalid or duplicate sampled source locator")
        groups[alias][rel][ordinal] = row
    if optional is not None and FIFTH_ALIAS in groups:
        extra_base, fingerprint = sources[FIFTH_ALIAS]
        _, files, sizes = _source(extra_base, FIFTH_ALIAS, fingerprint)
        start = 0
        for rel in sorted(r for r in files if r.startswith("train/")):
            for i, row in groups[FIFTH_ALIAS].get(rel, {}).items():
                _require(i + start == row["ordinal"] and i + start >= seam and i + start not in witnesses,
                         "optional Web candidate is outside the accepted append or has a known body match")
            start += sizes[rel]
        _require(not (groups[FIFTH_ALIAS].keys() - {r for r in files if r.startswith("train/")}),
                 "optional Web candidates must come from append training files")
    return sources, groups


def _verify_plan(path, profile_sha256, doc, lock, arms):
    plan_sha256 = sha256_file(path)
    plan_doc = _receipt(path, "plan", sha256=plan_sha256)
    _require(profile_sha256 == plan_doc["profile_sha256"], "plan uses another pinned profile")
    exclusions = path.parent / "exclusions.json"
    contract = plan_doc["arm_contract"]
    arm = next((arm for arm in arms if arm["name"] == contract["name"]), None)
    _require(arm and list(map(list, arm["mixture"].items())) == contract["ordered_mixture"],
             "verification must include the exact planned arm and ordered mixture")
    base = Path(arm["base"])
    for alias, fingerprint in arm["fingerprints"].items():
        if alias in contract["retained"]:
            _require(fingerprint == contract["retained"][alias], f"retained source fingerprint mismatch: {alias}")
            continue
        expected = contract["replacements"][alias]
        manifest, _, sizes = _source(base, alias, fingerprint, expected["spec"])
        pins = expected["raw_inputs"]
        _require([entry["url"] for entry in manifest["inputs"]] == [pin["url"] for pin in pins],
                 f"planned stock input URL roster mismatch: {alias}")
        decontamination = manifest["decontamination"]
        _require(decontamination["suites"] == contract["released_suites"]
                 and (decontamination["ngram"], decontamination["ngram_short"]) == (NGRAM, NGRAM_SHORT),
                 f"planned stock released-suite matcher mismatch: {alias}")
        _require(manifest["counts"]["val"] > 0 and all(
            n > 0 for rel, n in sizes.items() if rel.startswith("val/")), f"empty planned validation source: {alias}")
        _require(manifest["counts"]["train"] + manifest["counts"]["val"] == expected["expected_survivor_rows"],
                 f"planned survivor row count mismatch: {alias}")
    verified_raw = set()
    for entry in contract["replacements"].values():
        registry = entry["spec"]["registry"]
        if registry == "codeparrot":
            from catalog_pt_code_election import FILENAME
            _pin(base / FILENAME, lock["codeparrot_election_sha256"])
        for i, pin in enumerate(entry["raw_inputs"]):
            if (registry, i) in verified_raw:
                continue
            verified_raw.add((registry, i))
            raw_path = _raw_path(base, registry, i)
            old = doc["raw_files"][registry][i]
            if old["sha256"] != pin["sha256"] or _identity(raw_path) != old["identity"]:
                _pin(raw_path, pin["sha256"])
    keys = _receipt(exclusions, "filter", sha256=plan_doc["exclusions_sha256"])["stock_keys"]
    return arm, plan_doc, plan_sha256, frozenset(keys)


def verify(profile_path, arms=(), *, profile_sha256, include_focused=True, plan_path=None,
           reuse_path=None, reuse_sha256=None, workers=1):
    _require(profile_sha256 is not None, "verification requires the trusted profile SHA-256")
    _require(type(workers) is int and workers >= 1, "workers must be a positive integer")
    profile_doc = _receipt(profile_path, "profile", sha256=profile_sha256)
    lock, _, weights = _focused()
    _require(profile_doc["lock_sha256"] == sha256_file(LOCK), "profile used another focused lock")
    canonical_base = Path(profile_doc["base"]).resolve(strict=True)
    _pin(canonical_base / "tokenizer/tokenizer.pkl", lock["tokenizer_sha256"])
    keys = {row["stock_key"] for row in profile_doc["records"]}
    declared_arms = [_arm(path) for path in arms]
    if include_focused:
        declared_arms.insert(0, {"name": "focused", "base": str(canonical_base), "mixture": weights,
                                 "fingerprints": lock["sources"]["pretrain"]})
    _require(declared_arms and len({arm["name"] for arm in declared_arms}) == len(declared_arms), "declare distinct comparison arms")
    planned = _verify_plan(plan_path, profile_sha256, profile_doc, lock, declared_arms) if plan_path else None
    _require((reuse_path is None) == (reuse_sha256 is None), "reuse requires both receipt path and trusted digest")
    previous = None
    if reuse_path is not None:
        previous = _bound_verification(profile_sha256, reuse_path, reuse_sha256)

    def source_key(base, alias, fingerprint):
        return str((base / "data" / alias).resolve()), fingerprint

    checked_reusable = {}
    if previous is not None:
        for arm in previous["arms"].values():
            for alias, report in arm["sources"].items():
                checked_reusable[source_key(Path(arm["base"]), alias, report["fingerprint"])] = (report, {}, None)
        for alias, item in previous["profile_sources"].items():
            checked_reusable[source_key(Path(item["base"]), alias, item["proof"]["fingerprint"])] = (item["proof"], {}, None)
        canon = previous["canonical_tokenizer_input_replay"]
        report = previous["profile_sources"]["fineweb"]["proof"]
        checked_reusable[source_key(canonical_base, "fineweb", report["fingerprint"])] = (
            report, canon["matching_keys"], (canon["originals_read"], canon["characters"]))

    profile_sources, sample_groups = _profile_sources(profile_doc, lock)
    arm_source_keys = {source_key(Path(arm["base"]), alias, fingerprint) for arm in declared_arms
                       for alias, fingerprint in arm["fingerprints"].items()}
    planned_keys = ({source_key(Path(planned[0]["base"]), alias, fingerprint)
                     for alias, fingerprint in planned[0]["fingerprints"].items()} if planned is not None else set())
    pending, scanned, profile_proofs = {}, {}, {}
    tokenizer = _TokenizerPrefix()
    # Schedule the isolated optional reader first; fold results below in loader
    # order regardless of which worker finished first.
    for alias, (base, fingerprint) in sorted(profile_sources.items(), key=lambda item: item[0] != FIFTH_ALIAS):
        key = source_key(base, alias, fingerprint)
        canonical_source = alias == "fineweb"
        pending[key] = _prepare_source_scan(
            base, alias, fingerprint, tokenizer if canonical_source else None,
            samples=sample_groups.get(alias), scan_train=canonical_source or key in arm_source_keys,
            verify_val=key in planned_keys, reuse=checked_reusable.get(key))
    for arm in declared_arms:
        base = Path(arm["base"])
        _pin(base / "tokenizer/tokenizer.pkl", lock["tokenizer_sha256"])
        for alias, fingerprint in arm["fingerprints"].items():
            key = source_key(base, alias, fingerprint)
            if key not in pending:
                pending[key] = _prepare_source_scan(
                    base, alias, fingerprint, verify_val=key in planned_keys, reuse=checked_reusable.get(key))
    workers = _effective_workers(workers, sum(len(groups) for groups, _ in pending.values()))
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                initializer=_init_file_worker, initargs=(frozenset(keys),))
            if workers > 1 else nullcontext(None))
    with pool as executor:
        futures = ({key: [executor.submit(_scan_file_jobs, group) for group in groups]
                    for key, (groups, _) in pending.items()} if executor is not None else {})

        def collect(key, groups, finish):
            if executor is None:
                return finish(_scan_file(job, keys) for group in groups for job in group)
            return finish(file for future in futures.pop(key) for file in future.result())

        for alias, (base, fingerprint) in profile_sources.items():
            key = source_key(base, alias, fingerprint)
            result, tok_hits = collect(key, *pending.pop(key))
            scanned[key] = result
            profile_proofs[alias] = {"base": str(base), "proof": result}
            if alias == "fineweb":
                canonical, tokenizer_hits = result, tok_hits
        for key, prepared in pending.items():
            scanned[key], _ = collect(key, *prepared)
    results = {}
    for arm in declared_arms:
        base = Path(arm["base"])
        arm_sources = {alias: scanned[source_key(base, alias, fingerprint)] for alias, fingerprint in arm["fingerprints"].items()}
        evidence = "locked_focused_inputs" if arm["name"] == "focused" else "declared_bytes_only"
        checkpoint_mixture = weights if arm["name"] == "focused" else _arm_weights(arm["mixture"])
        results[arm["name"]] = {**arm, "sources": arm_sources, "evidence": evidence,
                                "checkpoint_ordered_mixture": list(map(list, checkpoint_mixture.items()))}
    plan_proof = None
    if planned is not None:
        arm, plan_doc, plan_sha256, exclude = planned
        name = arm["name"]
        selected_keys = {profile_doc["records"][i]["stock_key"] for i in plan_doc["selected_ids"]}
        for alias, source in results[name]["sources"].items():
            banned = exclude if alias in plan_doc["arm_contract"]["replacements"] else selected_keys
            _require(not (source["normalized_hits"].keys() & banned), f"planned heldout key present in training: {alias}")
        results[name]["evidence"] = "planned_stock_contract_and_bytes_verified_not_execution_attestation"
        plan_proof = {"plan_sha256": plan_sha256, "arm": name,
                      "exclusions_sha256": plan_doc["exclusions_sha256"], "fingerprints": arm["fingerprints"],
                      "native_validation": {"replacement_files_nonempty": True, "distributed_rank_coverage": "unverified"}}
    panel_results = {}
    for name, panel in profile_doc["panels"].items():
        rows = [profile_doc["records"][i] for i in panel["ids"]]
        panel_keys = {row["stock_key"] for row in rows}
        clean_keys = set(panel_keys)
        opportunities = {}
        for arm, arm_report in results.items():
            opportunities[arm] = {}
            for alias, proof in arm_report["sources"].items():
                hits = proof["normalized_hits"]
                intersect = panel_keys & hits.keys()
                clean_keys.difference_update(intersect)
                matched = [row for row in rows if row["stock_key"] in intersect]
                opportunities[arm][alias] = {"matching_panel_rows": len(matched), "exact_matching_panel_rows": sum(
                    any(row["sha256"] == hit[2] for hit in hits[row["stock_key"]]) for row in matched),
                    "train_rows_to_exclude": sum(len(hits[key]) for key in intersect),
                    "train_utf8_bytes_to_exclude": sum(hit[3] for key in intersect for hit in hits[key]),
                    "baseline_train_rows": proof["train_rows"]}
        clean_ids = [row["id"] for row in rows if row["stock_key"] in clean_keys]
        joint = [i for i in clean_ids if profile_doc["records"][i]["stock_key"] not in tokenizer_hits
                 and profile_doc["records"][i]["raw_matches"]]
        panel_results[name] = {"rows": len(rows), "optimizer_input_upper_bound_exclusion_ids": clean_ids,
                               "optimizer_and_tokenizer_exclusion_ids": joint,
                               "tokenizer_matching_rows": sum(row["stock_key"] in tokenizer_hits for row in rows),
                               "canonical_fineweb_train_matching_rows": sum(row["stock_key"] in canonical["normalized_hits"] for row in rows),
                               "opportunity_cost": opportunities,
                               "joint_clean_summary": _panel_summary([profile_doc["records"][i] for i in joint], weights)}
    return {"version": VERSION, "stage": "verification", "profile_sha256": profile_sha256,
            "arms": results, "panels": panel_results, "profile_sources": profile_proofs,
            "reuse_sha256": reuse_sha256, "prospective_stock_contract": plan_proof,
            "canonical_tokenizer_input_replay": {"characters": tokenizer.characters, "originals_read": tokenizer.rows,
                                                   "matching_keys": tokenizer_hits},
            "scope": "exact and stock-normalized full-document absence from every scanned train mixture, plus canonical tokenizer original/prefix identities. Supplied arm byte declarations alone do not establish catalog ancestry, launch eligibility, historical exposure, or semantic/family disjointness."}


def _receipt(path, stage, *, sha256=None):
    if sha256 is None:
        value = _json(path)
    else:
        data = path.read_bytes()
        _require(hashlib.sha256(data).hexdigest() == sha256, f"SHA-256 mismatch: {path}")
        value = json.loads(data)
    _require((value.get("version"), value.get("stage")) == (VERSION, stage), f"invalid {stage} receipt: {path}")
    return value


def _bound_verification(profile_sha256, verification_path, verification_sha256):
    _require(profile_sha256 is not None and verification_sha256 is not None,
             "a trusted profile and verification SHA-256 are required")
    proof = _receipt(verification_path, "verification", sha256=verification_sha256)
    _require(proof["profile_sha256"] == profile_sha256, "verification uses another pinned profile")
    return proof


def _select(doc, name, limit=None, *, eligible=None):
    _require(name in doc["panels"], f"unknown panel {name!r}")
    panel = doc["panels"][name]
    available = defaultdict(set)
    counts, seen, rows = Counter(), set(), []
    for i in panel["ids"]:
        row = doc["records"][i]
        alias, key = row["alias"], row["stock_key"]
        available[alias].add(key)
        if eligible is not None and not eligible(row):
            continue
        if key not in seen and (limit is None or counts[alias] < limit):
            seen.add(key)
            counts[alias] += 1
            rows.append(row)
    targets = {alias: len(keys) for alias, keys in available.items()}
    targets.update(panel["matched_control_counts"])
    if limit is not None:
        targets = {alias: min(n, limit) for alias, n in targets.items()}
    return rows, {"target_counts": targets, "selected_counts": dict(counts),
                  "shortfalls": {alias: n - counts[alias] for alias, n in targets.items() if counts[alias] < n}}


def plan(profile_path, verification_path, panel, output_dir, limit=None, *, profile_sha256, verification_sha256):
    """Produce stock config/filter inputs, NOT training artifacts or a lock."""
    doc = _receipt(profile_path, "profile", sha256=profile_sha256)
    proof = _bound_verification(profile_sha256, verification_path, verification_sha256)
    lock, specs, _ = _focused()
    focused = proof["arms"].get("focused")
    _require(focused and focused["fingerprints"] == lock["sources"]["pretrain"], "plan requires the verified focused comparison arm")
    # Keep fixed-tokenizer originals out of any proposed tokenizer-independent
    # holdout. Keep all stock validation originals out of rebuilt train too.
    tokenizer_hits = proof["canonical_tokenizer_input_replay"]["matching_keys"]
    selected, coverage = _select(doc, panel, limit, eligible=lambda row:
                                 row["stock_key"] not in tokenizer_hits and bool(row["raw_matches"]))
    _require(selected, "no selected candidates outside the canonical tokenizer feed")
    candidate_keys = {row["stock_key"] for row in selected}
    stock_keys = {doc["records"][i]["stock_key"] for i in doc["panels"]["stock"]["ids"]}
    all_keys = stock_keys | candidate_keys
    filters, costs = {}, {}
    pins = lock["sources"]["pretrain"]
    raw_weights = _json(MIXTURE)["sources"]
    for alias, spec in specs.items():
        hits = focused["sources"][alias]["normalized_hits"]
        affected = hits.keys() & all_keys
        if not affected:
            continue
        removed = sum(len(hits[k]) for k in affected)
        baseline_train = focused["sources"][alias]["train_rows"]
        _require(baseline_train - removed > 1, f"candidate pool leaves too few total rows for train and val in {alias}")
        filters[FILTER_PREFIX + alias] = {"original": spec.get("filter")}
        costs[alias] = {"candidate_rows": sum(len(hits[k]) for k in affected & candidate_keys),
                        "additional_old_val_matches": sum(len(hits[k]) for k in affected - candidate_keys),
                        "baseline_train_rows": baseline_train, "remaining_train_or_new_val_rows": baseline_train - removed}
    output_dir.mkdir(parents=True, exist_ok=False)
    exclude = output_dir / "exclusions.json"
    _write_new(exclude, {"version": VERSION, "stage": "filter", "stock_keys": sorted(all_keys), "hooks": filters})
    exclusion_sha = sha256_file(exclude)
    rebuild, retained, replacements, mixture = {}, {}, {}, {}
    released = lock["repository_inputs"]["files"]
    released_suites = [{"dir": "val", "file": Path(name).name, "sha256": released[name]}
                       for name in sorted(released) if name.startswith("data/val/")]
    for alias, weight in raw_weights.items():
        if alias not in costs:
            retained[alias] = pins[alias]
            mixture[alias] = weight
            continue
        replacement = "pt_holdout_" + alias
        name = f"{FILTER_PREFIX}{alias}__{exclusion_sha}"
        spec = specs[alias]
        rebuilt = {**spec, "filter": f"scripts.data_audit.pt_holdout:{name}",
                   "pt_holdout_exclusions_sha256": exclusion_sha}
        rebuild[replacement] = rebuilt
        replacements[replacement] = {"spec": rebuilt,
                                     "raw_inputs": lock["raw_inputs"]["pretrain"][spec["registry"]][:spec["num_shards"]],
                                     "expected_survivor_rows": costs[alias]["remaining_train_or_new_val_rows"]}
        mixture[replacement] = weight
    _write_new(output_dir / "config.json", {"pretrain": rebuild})
    _write_new(output_dir / "mixture.json", {"sources": mixture}, ordered=True)
    ids = [row["id"] for row in selected]
    name = "prospective-" + _digest(json.dumps([exclusion_sha, ids, list(mixture.items())]))[:16]
    _write_new(output_dir / "plan.json", {"version": VERSION, "stage": "plan", "panel": panel,
               "verification_sha256": verification_sha256, "selected_ids": ids, "selection": coverage,
               "profile_sha256": profile_sha256, "exclusions_sha256": exclusion_sha,
               "transcript_environment": {"NANOCHAT_PT_EXCLUSIONS": str(exclude.resolve()),
                                          "NANOCHAT_PT_EXCLUSIONS_SHA256": exclusion_sha},
               "arm_contract": {"name": name, "ordered_mixture": list(mixture.items()), "retained": retained,
                                "replacements": replacements, "released_suites": released_suites},
               "measured_removed_train": costs,
               "native_validation": {
                   "first_shard_survivor_adequacy": "unverified_pending_stock_build",
                   "rank_coverage": "unverified_for_any_distributed_validation_layout",
                   "stock_rule": "first shard only; at least ten survivors and a positive val_docs are necessary for nonempty val",
               },
               "scope": "proposal, not launch clearance. A later scratch comparison needs fresh input qualification and step-zero-to-endpoint captures. Rebuilt aliases retain the stock val rule and must yield nonempty val when verified."})


@lru_cache(maxsize=1)
def _filter_config(path, sha):
    doc = _receipt(Path(path), "filter", sha256=sha)
    return frozenset(doc["stock_keys"]), doc["hooks"]


def __getattr__(name):
    """Named hook consumed by the stock `module:function` config mechanism."""
    if not name.startswith(FILTER_PREFIX):
        raise AttributeError(name)
    path, sha = (os.environ.get(var) for var in ("NANOCHAT_PT_EXCLUSIONS", "NANOCHAT_PT_EXCLUSIONS_SHA256"))
    _require(path and sha, "PT holdout filter requires its output plan's pinned environment")
    hook, separator, spec_sha = name.rpartition("__")
    _require(separator and spec_sha == sha, "PT holdout filter exclusion pin differs from the stock spec")
    keys, hooks = _filter_config(path, sha)
    _require(hook in hooks, f"PT holdout filter hook missing from pinned sidecar: {hook}")
    original = hooks[hook]["original"]
    positive = load_filter(original) if original else None

    def keep(document, record):
        return (positive is None or positive(document, record)) and doc_key(document) not in keys

    return keep


def _check_file_custody(proof):
    sources = [(item["base"], alias, item["proof"]) for alias, item in proof["profile_sources"].items()]
    sources.extend((arm["base"], alias, source) for arm in proof["arms"].values()
                   for alias, source in arm["sources"].items())
    checked = set()
    for base, alias, source in sources:
        key = (str((Path(base) / "data" / alias).resolve()), source["fingerprint"], tuple(source["files"]))
        if key in checked:
            continue
        checked.add(key)
        _, files, _ = _source(Path(base), alias, source["fingerprint"])
        _require(all(rel in files and _identity(files[rel]) == entry["identity"] for rel, entry in source["files"].items()),
                 f"source changed after verification: {alias}")


def _panel_destination(base, destination):
    root = base / PANEL_CACHE
    _require(root.resolve() == root and destination.parent.resolve() == root and
             destination.name not in {"", ".", ".."},
             f"output must be a new direct child of {root}, outside the input payload directories")
    target = root / destination.name
    _require(not target.exists() and not target.is_symlink(), f"panel already exists: {target}")
    root.mkdir(exist_ok=True)
    return target


def materialize(profile_path, verification_path, panel, output_dir, *, profile_sha256, verification_sha256,
                limit=None, plan_path=None, verified_subset=False):
    doc = _receipt(profile_path, "profile", sha256=profile_sha256)
    proof = _bound_verification(profile_sha256, verification_path, verification_sha256)
    clean = set(proof["panels"][panel]["optimizer_and_tokenizer_exclusion_ids"])
    if plan_path is not None:
        prospective = proof["prospective_stock_contract"]
        _require(prospective, "materialization needs verification of the exact planned prospective arm")
        selection = _receipt(plan_path, "plan", sha256=prospective["plan_sha256"])
        _require(selection["profile_sha256"] == profile_sha256, "plan uses another pinned profile")
        _require(selection["panel"] == panel and limit is None and not verified_subset, "plan fixes panel and selection")
        _require(prospective["arm"] == selection["arm_contract"]["name"] and
                 prospective["exclusions_sha256"] == selection["exclusions_sha256"] and
                 prospective["fingerprints"] == proof["arms"][prospective["arm"]]["fingerprints"],
                 "materialization needs verification of the exact planned prospective arm")
        wanted = set(selection["selected_ids"])
        rows, _ = _select(doc, panel, eligible=lambda row: row["id"] in wanted)
        _require([row["id"] for row in rows] == selection["selected_ids"], "plan includes nonpanel, misordered or duplicate IDs")
        coverage = selection["selection"]
    else:
        rows, coverage = _select(doc, panel, limit, eligible=(lambda row: row["id"] in clean) if verified_subset else None)
    _require(rows and all(row["id"] in clean for row in rows),
             "selected panel has matches in a declared model arm or canonical tokenizer feed, or lacks raw provenance")
    by_alias = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_alias[row["alias"]][row["file"]].append(row)
    base = Path(doc["base"]).resolve(strict=True)
    _check_file_custody(proof)
    target = _panel_destination(base, output_dir)
    lock, _, _ = _focused()
    with TemporaryDirectory(prefix=".pending-", dir=target.parent) as staged:
        staged = Path(staged)
        reports = {}
        for alias, files in by_alias.items():
            source = Path(proof["profile_sources"][alias]["base"]) / "data" / alias
            out = staged / "data" / alias / "val" / "part_00000.parquet"
            texts = {}
            for rel, members in files.items():
                members.sort(key=lambda row: row["row"])
                for row, (ordinal, text) in zip(members, _read_rows(source / rel,
                                                                [r["row"] for r in members]), strict=True):
                    _require((ordinal, _digest(text), doc_key(text)) == (row["row"], row["sha256"], row["stock_key"]),
                             "materialization doc digest or stock key mismatch")
                    texts[row["id"]] = text
            ordered = [row for row in rows if row["alias"] == alias]
            write_parquet_docs([texts[row["id"]] for row in ordered], str(out))
            reports[alias] = {"file": out.relative_to(staged).as_posix(), "sha256": sha256_file(out),
                              "ids": [row["id"] for row in ordered], "utf8_bytes": sum(row["utf8_bytes"] for row in ordered)}
        _write_new(staged / "panel.json", {"version": VERSION, "stage": "val-only", "panel": panel, "base": str(base),
                   "profile_sha256": profile_sha256, "verification_sha256": verification_sha256, "selection": coverage,
                   "tokenizer_sha256": lock["tokenizer_sha256"], "token_bytes_sha256": lock["token_bytes_sha256"],
                   "verified_subset_only": verified_subset,
                   "planned_arm": proof["prospective_stock_contract"] if plan_path else None,
                   "arms": sorted(proof["arms"]), "arm_data": {
                       name: {"fingerprints": arm["fingerprints"], "ordered_mixture": arm["checkpoint_ordered_mixture"],
                              "evidence": arm["evidence"]} for name, arm in proof["arms"].items()},
                   "aliases": reports,
                   "scope": "exact-document diagnostic only; use finite single-rank evaluate, not a training manifest or a stock mixture validation pass"})
        _check_file_custody(proof)
        _require(_panel_destination(base, output_dir) == target, "panel output changed before publication")
        staged.rename(target)


def _document_batches(path, expected_rows, tokenizer, token_bytes, length, batch_size, device, stats):
    """Each original contributes at most T tokens of prefix, with fresh BOS."""
    import torch

    docs = _rows(path)
    bos = tokenizer.get_bos_token_id()
    for start in range(0, expected_rows, batch_size):
        size = min(batch_size, expected_rows - start)
        texts = list(itertools.islice(docs, size))
        _require(len(texts) == size, f"panel row count mismatch: {path}")
        token_rows = tokenizer.encode(texts, num_threads=2)
        width = max(2, min(length, max(map(len, token_rows))))
        x, y = [[bos] * width for _ in texts], [[-1] * width for _ in texts]
        for index, (text, ids) in enumerate(zip(texts, token_rows, strict=True)):
            stats["rows"] += 1
            stats["original_bytes"] += len(text.encode())
            stats["original_tokens"] += len(ids)
            stats["complete_documents"] += len(ids) <= length
            selected = ids[:length]
            stats["evaluated_tokens"] += len(selected)
            stats["evaluated_bytes"] += sum(token_bytes[token] for token in selected)
            x[index][1:len(selected)] = selected[:-1]
            y[index][:len(selected)] = selected
        yield torch.tensor(x, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.long, device=device)
    _require(next(docs, None) is None, f"panel row count mismatch: {path}")


def evaluate(panel_dir, panel_sha256, arm, checkpoint_dir, step, checkpoint_sha256, metadata_sha256, *,
             device, length, batch_size):
    """Metadata-matched finite diagnostic, never a training-origin attestation."""
    import torch
    from nanochat.loss_eval import evaluate_bpb
    from scripts.diagnostics.curves import _load_model, _stable_file
    from scripts.diagnostics.decision import _pinned_bytes, _stream_sha256

    _require(not any(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")) and not torch.distributed.is_initialized(),
             "PT panel evaluate must be launched in one process, without distributed initialization")
    panel_dir = panel_dir.resolve(strict=True)
    panel_path = panel_dir / "panel.json"
    panel = json.loads(_pinned_bytes(panel_path, panel_sha256, kind="PT panel"))
    _require((panel.get("version"), panel.get("stage")) == (VERSION, "val-only"), "invalid PT panel receipt")
    expected = panel["arm_data"][arm]
    _require(expected["evidence"] != "declared_bytes_only",
             "a byte-only arm declaration is not sufficient checkpoint custody for evaluate")
    tokenizer_dir = Path(panel["base"]) / "tokenizer"
    tokens_path, bytes_path = tokenizer_dir / "tokenizer.pkl", tokenizer_dir / "token_bytes.pt"
    lock, _, _ = _focused()
    _require((panel["tokenizer_sha256"], panel["token_bytes_sha256"]) ==
             (lock["tokenizer_sha256"], lock["token_bytes_sha256"]), "panel tokenizer assets differ from the fixed lock")
    checkpoint_dir = checkpoint_dir.resolve(strict=True)
    model_path, meta_path = (checkpoint_dir / f"{kind}_{step:06d}.{suffix}"
                             for kind, suffix in (("model", "pt"), ("meta", "json")))
    files = {}
    aliases = {}
    for alias, entry in panel["aliases"].items():
        path = panel_dir / entry["file"]
        _require(path.resolve(strict=True).is_relative_to(panel_dir) and entry["ids"], f"invalid diagnostic alias: {alias}")
        files[path] = entry["sha256"]
        aliases[alias] = path
    snapshots = {path: _identity(path) for path in (*files, panel_path, tokens_path, bytes_path, model_path, meta_path)}
    for path, sha in files.items():
        _pin(path, sha)
    meta = json.loads(_pinned_bytes(meta_path, metadata_sha256, kind="checkpoint metadata"))
    stages = meta["compute_ledger"]["stages"]
    _require(len(stages) == 1 and meta["parent_ledger"]["stages"] == [] and not stages[0].get("init_from") and
             not meta["user_config"].get("init_from") and stages[0]["stage"] == "base_train" and
             meta["step"] == stages[0]["step"] == step and stages[0]["data"]["pretrain"] == expected["fingerprints"]
             and list(map(list, stages[0]["mixture"].items())) == list(map(list, meta["mixture"].items()))
             == expected["ordered_mixture"],
             "checkpoint's final metadata does not match the selected PT data arm")
    recorded_tokenizer_pins = {name: meta[name] for name in ("tokenizer_sha256", "token_bytes_sha256") if name in meta}
    _require(all(digest == lock[name] for name, digest in recorded_tokenizer_pins.items()),
             "checkpoint metadata names other tokenizer assets")
    _require(2 <= length <= meta["model_config"]["sequence_len"], "evaluation length is outside checkpoint context")
    device = torch.device(device)
    model = _load_model(model_path, checkpoint_sha256, meta["model_config"], device)
    tokenizer = RustBPETokenizer(pickle.loads(_pinned_bytes(tokens_path, lock["tokenizer_sha256"], kind="tokenizer")),
                                 "<|bos|>")
    _require(tokenizer.get_vocab_size() == meta["model_config"]["vocab_size"], "checkpoint/tokenizer vocabulary differs")
    with _stable_file(bytes_path) as stream:
        _require(_stream_sha256(stream) == lock["token_bytes_sha256"], "token-byte map digest mismatch")
        stream.seek(0)
        token_bytes = torch.load(stream, map_location="cpu", weights_only=True)
    _require(isinstance(token_bytes, torch.Tensor) and token_bytes.shape == (tokenizer.get_vocab_size(),)
             and token_bytes.dtype in (torch.int32, torch.int64) and bool((token_bytes >= 0).all())
             and token_bytes[tokenizer.get_bos_token_id()].item() == 0, "invalid fixed token-byte map")
    byte_lengths = token_bytes.tolist()
    token_bytes = token_bytes.to(device)
    reports = {}
    for alias, path in aliases.items():
        entry = panel["aliases"][alias]
        n = len(entry["ids"])
        with pq.ParquetFile(path) as parquet:
            _require(parquet.metadata.num_rows == n, f"panel row count mismatch: {alias}")
        stats = Counter()
        batches = _document_batches(path, n, tokenizer, byte_lengths, length, batch_size, device, stats)
        bpb = evaluate_bpb(model, batches, (n + batch_size - 1) // batch_size, token_bytes)
        _require(next(batches, None) is None and stats["rows"] == n and stats["original_bytes"] == entry["utf8_bytes"]
                 and stats["evaluated_bytes"] > 0 and math.isfinite(bpb), f"incomplete BPB evidence: {alias}")
        reports[alias] = {**stats, "bpb": bpb}
    _require(all(_identity(path) == before for path, before in snapshots.items()), "evaluation input changed")
    total_bytes = sum(item["evaluated_bytes"] for item in reports.values())
    return {"version": VERSION, "stage": "PT-panel-BPB", "evidence": "metadata_matched_diagnostic_only",
            "panel_sha256": panel_sha256, "arm": arm,
            "checkpoint_step": step, "checkpoint_sha256": checkpoint_sha256, "metadata_sha256": metadata_sha256,
            "sequence_length": length, "batch_size": batch_size, "aliases": reports,
            "training_origin": {"status": "unverified", "resume_from_step_reported": meta["user_config"].get("resume_from_step"),
                                "tokenizer_pins_reported_in_metadata": recorded_tokenizer_pins,
                                "requires": "trusted step-zero origin and consumed-input captures through this checkpoint"},
            "evaluation_tokenizer": {name: lock[name] for name in ("tokenizer_sha256", "token_bytes_sha256")},
            "evaluated_bytes": total_bytes,
            "byte_weighted_bpb": sum(item["bpb"] * item["evaluated_bytes"] for item in reports.values()) / total_bytes,
            "scope": "metadata-matched finite document-prefix BPB only; not evidence that the checkpoint was trained on an independent arm. No repeats, cross-document packing, task scores, or official scores."}


def _positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("profile")
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--fifth-base", type=Path)
    p.add_argument("--sample-per-alias", type=_positive, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    v = commands.add_parser("verify")
    v.add_argument("--profile", type=Path, required=True)
    v.add_argument("--profile-sha256", required=True, help="trusted digest of the exact producer profile bytes")
    v.add_argument("--arm", type=Path, action="append", default=[], help="JSON with name, base, alias→weight mixture, alias→fingerprint fingerprints")
    v.add_argument("--omit-focused", action="store_true", help="only for fresh arms that do not reuse the focused train corpus")
    v.add_argument("--plan", type=Path, help="verify the exact prospective stock arm defined by this plan")
    v.add_argument("--reuse", type=Path, help="previous verification receipt for the identical profile")
    v.add_argument("--reuse-sha256", help="trusted digest of the exact previous verification bytes")
    v.add_argument("--workers", type=_positive, default=1, help="bounded independent parquet readers; use fewer on shared disks")
    v.add_argument("--output", type=Path, required=True)
    for command in ("plan", "materialize"):
        sub = commands.add_parser(command)
        sub.add_argument("--profile", type=Path, required=True)
        sub.add_argument("--verification", type=Path, required=True)
        sub.add_argument("--profile-sha256", required=True)
        sub.add_argument("--verification-sha256", required=True)
        sub.add_argument("--panel", required=True)
        sub.add_argument("--output-dir", type=Path, required=True)
        sub.add_argument("--limit-per-alias", type=_positive)
        if command == "materialize":
            sub.add_argument("--plan", type=Path)
            sub.add_argument("--verified-subset", action="store_true", help="materialize only jointly verified members, without including any blocked records")
    e = commands.add_parser("evaluate", help="metadata-matched finite prefix BPB; does not attest training origin")
    e.add_argument("--panel-dir", type=Path, required=True)
    e.add_argument("--panel-sha256", required=True)
    e.add_argument("--arm", required=True)
    e.add_argument("--checkpoint-dir", type=Path, required=True)
    e.add_argument("--step", type=_positive, required=True)
    e.add_argument("--checkpoint-sha256", required=True)
    e.add_argument("--metadata-sha256", required=True)
    e.add_argument("--device", required=True)
    e.add_argument("--sequence-length", type=_positive, required=True)
    e.add_argument("--batch-size", type=_positive, default=1)
    e.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "profile":
        _write_new(args.output, profile(args.base_dir.resolve(), args.sample_per_alias, args.seed,
                                        args.fifth_base.resolve() if args.fifth_base else None), compact=True)
    elif args.command == "verify":
        _write_new(args.output, verify(args.profile, args.arm, profile_sha256=args.profile_sha256,
                                       include_focused=not args.omit_focused,
                                       plan_path=args.plan, reuse_path=args.reuse, reuse_sha256=args.reuse_sha256,
                                       workers=args.workers),
                   compact=True)
    elif args.command == "plan":
        plan(args.profile, args.verification, args.panel, args.output_dir, args.limit_per_alias,
             profile_sha256=args.profile_sha256, verification_sha256=args.verification_sha256)
    elif args.command == "materialize":
        materialize(args.profile, args.verification, args.panel, args.output_dir, limit=args.limit_per_alias,
                    profile_sha256=args.profile_sha256, verification_sha256=args.verification_sha256,
                    plan_path=args.plan, verified_subset=args.verified_subset)
    else:
        _write_new(args.output, evaluate(args.panel_dir, args.panel_sha256, args.arm, args.checkpoint_dir, args.step,
                                         args.checkpoint_sha256, args.metadata_sha256, device=args.device,
                                         length=args.sequence_length, batch_size=args.batch_size))


if __name__ == "__main__":
    main()
