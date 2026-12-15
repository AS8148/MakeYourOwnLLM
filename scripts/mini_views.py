"""Prepare immutable, train-only subsets of the locked PT and V9 SFT sources."""

import argparse
import json
import math
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256 as hash_sha256
from heapq import nsmallest
from pathlib import Path
from tempfile import TemporaryDirectory

PT_BLOCK_ROWS = 8192
PT_ROW_GROUP_ROWS = 1024
SFT_WHOLE_LANE_MAX = 16
_SHA = re.compile(r"[0-9a-f]{64}").fullmatch
_ALIAS = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*").fullmatch
_KIND = {"pt": "pretrain", "sft": "sft"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _is_sha(value):
    return isinstance(value, str) and _SHA(value) is not None


def _valid_count(value, low=0):
    return type(value) is int and value >= low


def _pins(fingerprints, kind):
    sources = fingerprints.get("sources", fingerprints)
    for key in (_KIND[kind], kind):
        nested = sources.get(key)
        if isinstance(nested, dict):
            return nested
    return sources


@lru_cache(maxsize=8192)
def _pt_window(alias, block, rows, exponent):
    key = b"mini-pt-window-v1\0" + alias.encode() + b"\0" + block.to_bytes(8, "little")
    return int.from_bytes(hash_sha256(key).digest(), "little") % rows, rows >> exponent


def _pt_ranges(alias, rows, exponent):
    for first in range(0, rows, PT_BLOCK_ROWS):
        size = min(PT_BLOCK_ROWS, rows - first)
        start, take = _pt_window(alias, first // PT_BLOCK_ROWS, size, exponent)
        if take:
            wrap = start + take - size
            if wrap > 0:
                yield first, first + wrap
            yield first + start, first + min(size, start + take)


def _eligible_pt_rows(parent_rows, exponent):
    full, tail = divmod(parent_rows, PT_BLOCK_ROWS)
    return full * (PT_BLOCK_ROWS >> exponent) + (tail >> exponent)


def _sft_parts(spec):
    # Match stock registry arithmetic: int repeats, then a nonzero fractional prefix.
    parts = []
    for part in spec.split(","):
        part = part.strip()
        name, _, suffix = part.rpartition(":")
        try:
            weight = float(suffix)
        except ValueError:
            name, weight = part, 1.0
        name = name or part
        _require(_ALIAS(name) and math.isfinite(weight) and weight > 0, "invalid SFT alias or weight")
        parts.append((name, weight))
    return parts


def _stat_identity(info):
    return [info.st_dev, info.st_ino, info.st_mode, info.st_mtime_ns, info.st_ctime_ns]


def _valid_stat(value):
    return isinstance(value, list) and len(value) == 5 and all(type(item) is int for item in value)


def _file_entry(path, root, content_sha256):
    info = path.stat()
    return {"path": path.relative_to(root).as_posix(), "bytes": info.st_size, "sha256": content_sha256,
            "stat": _stat_identity(info)}


def _source_files(kind, split, outputs):
    if kind == "sft":
        return [item for item in outputs if item["path"] == f"{split}.jsonl"]
    return [item for item in outputs if re.fullmatch(rf"{split}/part_[0-9]+\.parquet", item["path"])]


def _parent(name, kind, expected):
    from nanochat.datapipe import PIPELINE_VERSION, content_sha256, source_root

    _require(_ALIAS(name) and _is_sha(expected), f"{name}: missing canonical fingerprint pin")
    root = Path(source_root(name, _KIND[kind]))
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    _require(manifest["name"] == name and manifest["kind"] == _KIND[kind]
             and manifest["pipeline_version"] == PIPELINE_VERSION, f"{name}: wrong canonical manifest")
    outputs = [{"path": item["file"], "bytes": item["bytes"], "sha256": item["content_sha256"]}
               for item in manifest["outputs"]]
    train, val = (_source_files(kind, split, outputs) for split in ("train", "val"))
    names = [item["path"] for item in outputs]
    _require(train and len(train) + len(val) == len(outputs) and names == sorted(set(names))
             and all(_valid_count(item["bytes"], 1) and _is_sha(item["sha256"]) for item in outputs),
             f"{name}: invalid canonical output roster")
    body = {"spec": manifest["spec"], "version": PIPELINE_VERSION, "outputs": [(i["path"], i["sha256"]) for i in outputs]}
    computed = hash_sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    _require(computed == expected == manifest["fingerprint"], f"{name}: canonical manifest fingerprint differs from pin")
    actual_train = sorted(p.relative_to(root).as_posix() for p in (root / "train").glob("*.parquet")) if kind == "pt" else ["train.jsonl"]
    _require(actual_train == [i["path"] for i in train], f"{name}: canonical train roster differs from manifest")
    for item in train:
        _check_file(root, item)
    for item in val:
        path = _check_file(root, item)
        item["stat"] = _stat_identity(path.stat())
        # The builder's PT digest is over decoded text; for JSONL it is the raw bytes.
        _require(content_sha256(str(path)) == item["sha256"], f"{name}: canonical validation content hash differs: {path}")
        _check_file(root, item)
    rows = manifest["counts"]["train"]
    _require(_valid_count(rows, 1), f"{name}: invalid canonical train row count")
    return root, train, {"fingerprint": expected, "manifest_sha256": hash_sha256(raw).hexdigest(),
                         "parent_train_rows": rows, "validation_files": val}


def _check_file(root, item, *, immutable=False):
    relative = Path(item["path"])
    path = root / relative
    _require(not relative.is_absolute() and ".." not in relative.parts and path.resolve() == root.resolve() / relative,
             f"invalid declared file: {path}")
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"invalid declared file: {path}") from exc
    _require(stat.S_ISREG(info.st_mode), f"invalid declared file: {path}")
    _require(info.st_size == item["bytes"] and (not immutable or not info.st_mode & 0o222),
             f"declared file size or read-only mode differs: {path}")
    if "stat" in item:
        _require(_stat_identity(info) == item["stat"], f"prepared file stat identity differs: {path}")
    return path


def _write_pt(root, train, output, alias, rows, exponent):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from nanochat.datapipe import sha256_file

    count = _eligible_pt_rows(rows, exponent)
    _require(count > 0, f"{alias}: PT /{1 << exponent} leaves a positive-weight alias empty; choose an explicit wider view")
    path = output / "pt" / f"{alias}.parquet"
    schema = pa.schema([("text", pa.string())])
    chunks, pending, ordinal = [], 0, 0
    windows = _pt_ranges(alias, rows, exponent)
    window = next(windows, None)

    def flush(writer):
        column = pa.chunked_array(chunks, type=pa.string())
        writer.write_table(pa.Table.from_arrays([column], schema=schema), row_group_size=PT_ROW_GROUP_ROWS)
        chunks.clear()

    with pq.ParquetWriter(path, schema) as writer:
        for item in train:
            digest = hash_sha256()
            with pq.ParquetFile(root / item["path"]) as reader:
                for batch in reader.iter_batches(batch_size=PT_ROW_GROUP_ROWS, columns=["text"]):
                    column = batch.column(0)
                    size = len(column)
                    end = ordinal + size
                    _require(end <= rows and not column.null_count, f"{alias}: invalid canonical PT row group")
                    if size:
                        # Match the builder's UTF-8 bytes + NUL per row without converting rows to Python strings.
                        offsets = pa.array([0, size], type=pa.int32())
                        strings = pa.ListArray.from_arrays(offsets, column.view(pa.binary()))
                        joined = pc.binary_join(strings, b"\0")
                        digest.update(memoryview(joined.buffers()[2]))
                        digest.update(b"\0")
                    while window is not None and window[0] < end:
                        pos = max(window[0], ordinal)
                        stop = min(window[1], end)
                        while pos < stop:
                            take = min(stop - pos, PT_ROW_GROUP_ROWS - pending)
                            chunks.append(column.slice(pos - ordinal, take))
                            pos, pending = pos + take, pending + take
                            if pending == PT_ROW_GROUP_ROWS:
                                flush(writer)
                                pending = 0
                        if window[1] > end:
                            break
                        window = next(windows, None)
                    ordinal = end
            _require(digest.hexdigest() == item["sha256"], f"{alias}: canonical train content hash differs: {item['path']}")
        if pending:
            flush(writer)
    _require(ordinal == rows and window is None, f"{alias}: canonical train row count differs from manifest")
    path.chmod(0o444)
    return {"eligible_rows": count, "file": _file_entry(path, output, sha256_file(path))}


def _sft_canonical_order(parts, sizes):
    import numpy as np

    from tasks.common import TaskMixture

    source_index = {name: i for i, name in enumerate(sizes)}
    source_starts = np.cumsum([0, *sizes.values()])
    aliases, lengths = [], []
    for name, weight in parts:
        whole = int(weight)
        aliases.extend([source_index[name]] * whole)
        lengths.extend([sizes[name]] * whole)
        if weight > whole:
            aliases.append(source_index[name])
            lengths.append(max(1, int((weight - whole) * sizes[name])))
    mixture = TaskMixture([range(length) for length in lengths])
    component = np.searchsorted(mixture.starts, mixture.order, side="right") - 1
    canonical = mixture.order - mixture.starts[component]
    canonical += source_starts[np.asarray(aliases)[component]]
    return canonical, source_starts


def _sft_pick(alias, rows, multiplicities):
    import numpy as np

    if len(rows) <= SFT_WHOLE_LANE_MAX:
        return rows, int(multiplicities.sum())
    selected = []
    occurrences = 0
    for copies in np.unique(multiplicities):
        stratum = rows[multiplicities == copies]
        take = len(stratum) // 4
        if take:
            prefix = f"mini-sft-quarter-v1\0{alias}\0{copies}\0".encode()
            selected.extend(nsmallest(take, stratum.tolist(), key=lambda row: (
                hash_sha256(prefix + row.to_bytes(8, "little")).digest(), row)))
            occurrences += int(copies) * take
    return np.asarray(sorted(selected), dtype=np.int64), occurrences


def _write_sft(output, spec, parts, parents):
    import numpy as np

    sizes = {alias: meta["parent_train_rows"] for alias, (_, _, meta) in parents.items()}
    canonical, starts = _sft_canonical_order(parts, sizes)
    distinct, multiplicities = np.unique(canonical, return_counts=True)
    boundaries = np.searchsorted(distinct, starts)
    selected = []
    path = output / "sft" / "train.jsonl"
    written = hash_sha256()
    offset = 0
    with path.open("wb") as dst:
        for i, (alias, (root, train, meta)) in enumerate(parents.items()):
            subset = slice(boundaries[i], boundaries[i + 1])
            rows, copies = distinct[subset] - starts[i], multiplicities[subset]
            pick, eligible = _sft_pick(alias, rows, copies)
            selected.append(starts[i] + pick)
            wanted = iter(pick.tolist())
            requested = next(wanted, None)
            entries = []
            digest = hash_sha256()
            ordinal = -1
            with (root / train[0]["path"]).open("rb") as src:
                for ordinal, line in enumerate(src):
                    digest.update(line)
                    if ordinal == requested:
                        entries.append([ordinal, offset])
                        dst.write(line)
                        written.update(line)
                        offset += len(line)
                        requested = next(wanted, None)
            _require(ordinal + 1 == sizes[alias] and requested is None and digest.hexdigest() == train[0]["sha256"],
                     f"{alias}: canonical train count or content hash differs")
            meta.update(canonical_distinct=len(rows), canonical_occurrences=int(copies.sum()),
                        eligible_distinct=len(entries), eligible_occurrences=eligible, rows=entries)
    path.chmod(0o444)
    kept = np.concatenate(selected)
    _require(kept.size, "SFT selection is empty")
    slots = np.searchsorted(kept, canonical, side="right") - 1
    order = slots[(slots >= 0) & (kept[slots] == canonical)].tolist()
    return {"mixture": spec, "order_seed": 42, "whole_lane_max": SFT_WHOLE_LANE_MAX,
            "sources": {alias: meta for alias, (_, _, meta) in parents.items()}, "order": order,
            "file": _file_entry(path, output, written.hexdigest()),
            "canonical_distinct": len(distinct), "canonical_occurrences": len(canonical),
            "eligible_distinct": len(kept), "eligible_occurrences": len(order)}


def prepare_views(output, *, pt_mixture, sft_mixture, fingerprints, pt_exponent=6):
    """Write one fresh view, authenticating each parent train file in the materialization pass."""
    _require(type(pt_exponent) is int and 1 <= pt_exponent <= 13, "PT exponent must be 1–13")
    _require(pt_mixture and len(dict(pt_mixture)) == len(pt_mixture)
             and all(_ALIAS(alias) and math.isfinite(w) and w > 0 for alias, w in pt_mixture)
             and math.isclose(sum(w for _, w in pt_mixture), 1.0), "invalid ordered normalized PT mixture")
    parts = _sft_parts(sft_mixture)
    output = Path(output).absolute()
    _require(not output.exists() and not output.is_symlink(), f"view output must not exist: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    pt_pins, sft_pins = (_pins(fingerprints, kind) for kind in ("pt", "sft"))
    pt_parents = {alias: _parent(alias, "pt", pt_pins.get(alias)) for alias, _ in pt_mixture}
    sft_parents = {alias: _parent(alias, "sft", sft_pins.get(alias)) for alias in dict.fromkeys(a for a, _ in parts)}
    with TemporaryDirectory(dir=output.parent, prefix=".mini-view-") as temp:
        root = Path(temp) / "view"
        for kind in _KIND:
            (root / kind).mkdir(parents=True)
        for alias, (parent, train, meta) in pt_parents.items():
            meta.update(_write_pt(parent, train, root, alias, meta["parent_train_rows"], pt_exponent))
        manifest = {"schema_version": 1, "pt": {"mixture": pt_mixture, "exponent": pt_exponent,
                    "block_rows": PT_BLOCK_ROWS, "row_group_rows": PT_ROW_GROUP_ROWS,
                    "sources": {alias: meta for alias, (_, _, meta) in pt_parents.items()}},
                    "sft": _write_sft(root, sft_mixture, parts, sft_parents)}
        raw = (json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        path = root / "view.json"
        path.write_bytes(raw)
        path.chmod(0o444)
        _require(not output.exists() and not output.is_symlink(), f"view output must not exist: {output}")
        root.rename(output)
    return output / "view.json", hash_sha256(raw).hexdigest()


@dataclass(frozen=True)
class TrainView:
    path: Path
    sha256: str
    kind: str
    metadata: dict
    compact_files: dict

    def recheck_compact(self):
        """Recheck the manifest pin and prepared file identities without decoding the roster."""
        _manifest_bytes(self.path, self.sha256)
        _check_compact_files(self.path.parent, self.compact_files)

    @property
    def identity(self):
        return {"kind": self.kind, "sha256": self.sha256}

    @property
    def mixture(self):
        raw = self.metadata["mixture"]
        return dict(raw) if self.kind == "pt" else raw

    def pt_paths(self, world_size):
        sources = self.metadata["sources"]
        for alias, item in sources.items():
            eligible = item["eligible_rows"]
            groups = (eligible + PT_ROW_GROUP_ROWS - 1) // PT_ROW_GROUP_ROWS
            _require(eligible >= world_size and (groups >= world_size or PT_ROW_GROUP_ROWS >= world_size),
                     f"{alias}: PT view has fewer rows than ranks; choose a wider common view")
        return {alias: [self.path.parent / item["file"]["path"]] for alias, item in sources.items()}

    def pt_locator(self, alias, file_index, group, rank_local_offset, rank, world_size):
        source = self.metadata["sources"][alias]
        groups = (source["eligible_rows"] + PT_ROW_GROUP_ROWS - 1) // PT_ROW_GROUP_ROWS
        local = rank + world_size * rank_local_offset if groups < world_size else rank_local_offset
        compact = group * PT_ROW_GROUP_ROWS + local
        _require(file_index == 0 and group < groups and local < PT_ROW_GROUP_ROWS and compact < source["eligible_rows"],
                 "PT source returned an unlisted compact row")
        exponent = self.metadata["exponent"]
        block, within = divmod(compact, PT_BLOCK_ROWS >> exponent)
        first = block * PT_BLOCK_ROWS
        rows = min(PT_BLOCK_ROWS, source["parent_train_rows"] - first)
        start, take = _pt_window(alias, block, rows, exponent)
        wrap = max(0, start + take - rows)
        return first + (within if within < wrap else start + within - wrap)

    def validation_paths(self, *, require_any=True):
        from nanochat.datapipe import source_root

        paths = {}
        for alias, source in self.metadata["sources"].items():
            root = Path(source_root(alias, _KIND[self.kind]))
            paths[alias] = [_check_file(root, item) for item in source["validation_files"]]
        _require(not require_any or any(paths.values()),
                 "view has no canonical validation inputs; train fallback is not allowed")
        return paths

    def source_descriptor(self):
        return {alias: {"fingerprint": source["fingerprint"], "manifest_sha256": source["manifest_sha256"],
                        "ordered_train_files": [source["file"] if self.kind == "pt" else self.metadata["file"]],
                        "validation_files": source["validation_files"]}
                for alias, source in self.metadata["sources"].items()}


def _validate_section(meta, kind, fingerprints):
    raw = meta["mixture"]
    sources = meta["sources"]
    if kind == "pt":
        _require(isinstance(raw, list) and all(isinstance(pair, list) and len(pair) == 2 and type(pair[1]) in (float, int)
                 and math.isfinite(pair[1]) and pair[1] > 0 for pair in raw)
                 and math.isclose(sum(w for _, w in raw), 1.0), "invalid ordered PT view mixture")
        names = [name for name, _ in raw]
        _require(len(names) == len(set(names)) and _valid_count(meta["exponent"], 1) and meta["exponent"] <= 13
                 and meta["block_rows"] == PT_BLOCK_ROWS and meta["row_group_rows"] == PT_ROW_GROUP_ROWS,
                 "invalid PT view selection policy")
    else:
        names = list(dict.fromkeys(name for name, _ in _sft_parts(raw)))
        _require(meta["order_seed"] == 42 and meta["whole_lane_max"] == SFT_WHOLE_LANE_MAX,
                 "invalid SFT view selection policy")
    _require(names == list(sources) and names, f"{kind}: source roster differs from the view mixture")
    pins = _pins(fingerprints, kind)
    for alias, source in sources.items():
        valid = source["validation_files"]
        _require(_ALIAS(alias) and _valid_count(source["parent_train_rows"], 1)
                 and _is_sha(source["fingerprint"]) and _is_sha(source["manifest_sha256"])
                 and (pins is None or pins.get(alias) == source["fingerprint"])
                 and valid == _source_files(kind, "val", valid)
                 and all(_valid_count(item["bytes"], 1) and _is_sha(item["sha256"]) and _valid_stat(item.get("stat")) for item in valid)
                 and [item["path"] for item in valid] == sorted({item["path"] for item in valid}),
                 f"{alias}: invalid view provenance or canonical fingerprint differs")
    if kind == "pt":
        for alias, source in sources.items():
            n = source["eligible_rows"]
            _require(_valid_count(n, 1) and n == _eligible_pt_rows(source["parent_train_rows"], meta["exponent"]),
                     f"{alias}: invalid PT eligible row count")
        return
    order = meta["order"]
    size = meta["eligible_distinct"]
    _require(_valid_count(size, 1) and len(order) == meta["eligible_occurrences"]
             and all(_valid_count(i) and i < size for i in order), "invalid SFT occurrence roster")
    counts = Counter(order)
    last_offset = -1
    start = 0
    for alias, source in sources.items():
        rows = source["rows"]
        _require(_valid_count(source["canonical_distinct"], 1) and source["canonical_distinct"] <= source["parent_train_rows"]
                 and source["canonical_occurrences"] >= source["canonical_distinct"] >= len(rows) == source["eligible_distinct"],
                 f"{alias}: invalid SFT eligibility counts")
        last_row = -1
        for i, (ordinal, offset) in enumerate(rows, start):
            _require(_valid_count(ordinal) and last_row < ordinal < source["canonical_distinct"]
                     and _valid_count(offset) and last_offset < offset < meta["file"]["bytes"]
                     and (i != 0 or offset == 0) and i in counts, f"{alias}: invalid SFT compact row locator")
            last_row, last_offset = ordinal, offset
        _require(sum(counts[i] for i in range(start, start + len(rows))) == source["eligible_occurrences"],
                 f"{alias}: invalid SFT eligible occurrence count")
        start += len(rows)
    _require(all(meta[key] == sum(source[key] for source in sources.values()) for key in
                 ("canonical_distinct", "canonical_occurrences", "eligible_distinct", "eligible_occurrences")),
             "SFT eligibility totals differ from alias roster")


def _manifest_bytes(path, digest):
    _require(path.name == "view.json" and not path.is_symlink() and path.is_file(), "train view must be a regular view.json")
    raw = path.read_bytes()
    _require(hash_sha256(raw).hexdigest() == digest, "train view manifest SHA-256 differs from pin")
    _require(not path.stat().st_mode & 0o222, "train view manifest must be read-only")
    return raw


def _check_compact_files(root, compact_files):
    _require({p.name for p in root.iterdir()} == {"view.json", "pt", "sft"}, "train view root has an unexpected file roster")
    for name, files in compact_files.items():
        folder = root / name
        _require(not folder.is_symlink() and folder.is_dir()
                 and {p.relative_to(root).as_posix() for p in folder.iterdir()} == set(files),
                 f"{name}: compact train roster differs from the view")
        for item in files.values():
            _check_file(root, item, immutable=True)


def read_view(path, sha256, *, kind, fingerprints):
    """Validate the pinned manifest and its local prepared snapshot without reading payloads."""
    _require(kind in _KIND and _is_sha(sha256), "invalid view kind or manifest SHA-256")
    path = Path(path).absolute()
    raw = _manifest_bytes(path, sha256)
    manifest = json.loads(raw)
    _require(manifest.get("schema_version") == 1 and set(manifest) == {"schema_version", "pt", "sft"},
             "unsupported train view manifest")
    _validate_section(manifest[kind], kind, fingerprints)
    compact = {"pt": {f"pt/{alias}.parquet": source["file"] for alias, source in manifest["pt"]["sources"].items()},
               "sft": {"sft/train.jsonl": manifest["sft"]["file"]}}
    for name, files in compact.items():
        for relative, item in files.items():
            _require(item["path"] == relative and _valid_count(item["bytes"], 1) and _is_sha(item["sha256"])
                     and _valid_stat(item.get("stat")), f"{name}: invalid compact train file declaration")
    view = TrainView(path, sha256, kind, manifest[kind], compact)
    _check_compact_files(path.parent, compact)
    view.validation_paths(require_any=False)
    return view


def add_view_arguments(parser):
    parser.add_argument("--train-view", default=argparse.SUPPRESS, help="prepared train-only view.json")
    parser.add_argument("--train-view-sha256", default=argparse.SUPPRESS, help="SHA-256 of the prepared view manifest bytes")


def view_for_args(args, *, kind, mixture):
    from nanochat.datapipe import fingerprints

    path, digest = getattr(args, "train_view", None), getattr(args, "train_view_sha256", None)
    if path is None and digest is None:
        return None
    _require(path and digest, "--train-view and --train-view-sha256 must be provided together")
    names = [name for name, _ in (mixture if kind == "pt" else _sft_parts(mixture))]
    view = read_view(path, digest, kind=kind, fingerprints=fingerprints(names, _KIND[kind]))
    _require(list(view.mixture.items()) == list(mixture) if kind == "pt" else view.mixture == mixture,
             "train view mixture differs from the requested mixture")
    return view


class _ViewSFTDataset:
    def __init__(self, view):
        self.path = view.path.parent / view.metadata["file"]["path"]
        self.order = view.metadata["order"]
        self.rows = [(alias, ordinal, offset) for alias, source in view.metadata["sources"].items()
                     for ordinal, offset in source["rows"]]
        self._handle = None
        self._pid = None

    def __len__(self):
        return len(self.order)

    def render_cache_key(self, index):
        """Return the immutable physical row slot shared by repeated occurrences."""
        return self.order[index]

    def __getitem__(self, index):
        if self._pid != os.getpid():
            if self._handle is not None:
                self._handle.close()
            self._handle = self.path.open("rb")
            self._pid = os.getpid()
        self._handle.seek(self.rows[self.render_cache_key(index)][2])
        row = json.loads(self._handle.readline())
        if "messages" not in row:
            return {"messages": [{"role": "user", "content": row["question"]},
                                 {"role": "assistant", "content": row["answer"]}]}
        return row

    def identify(self, index):
        alias, ordinal, _ = self.rows[self.order[index]]
        return alias, ordinal

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = self._pid = None


def sft_train_view(view):
    """Open only the prepared SFT roster, with no startup indexing of JSONL."""
    _require(view.kind == "sft", "SFT requires an SFT train view")
    return _ViewSFTDataset(view)


def build_sft_view(view):
    """Use the compact train roster and the original registry's validation ordering."""
    from tasks.common import TaskMixture
    from tasks.customjson import CustomJSON

    train = sft_train_view(view)
    paths = view.validation_paths()
    val = TaskMixture([CustomJSON(paths[alias][0]) for alias, _ in _sft_parts(view.mixture) if paths[alias]])
    return train, val, f"mini V9 train view {view.sha256}"


def sft_qualified_cap(exposure, ceiling=24):
    """Largest exact native SFT endpoint with fresh paid and lookahead evidence; no scores."""
    _require(_valid_count(ceiling, 1), "mini SFT cap ceiling must be a positive integer")
    view = exposure.get("inputs", {}).get("train_view", {})
    _require(exposure.get("tool") == "exposure-sft" and exposure.get("stage") == "sft"
             and exposure.get("resume") is None and view.get("kind") == "sft" and _is_sha(view.get("sha256")),
             "SFT cap qualification requires a fresh viewed D04 trace")
    layout, stream = exposure["layout"], exposure["stream"]
    accumulation, world = layout["accumulation"], layout["world_size"]
    ranks = stream["per_rank"]
    _require(_valid_count(accumulation, 1) and _valid_count(world, 1)
             and set(ranks) == {str(i) for i in range(world)}
             and stream["first_retained_batch"] == 1, "SFT cap qualification requires a full rank prefix")
    # With accumulation one the stock trainer stops on the capped batch before paying it.
    if accumulation == 1:
        return 0
    observed = min(rank["batches_replayed"] for rank in ranks.values())
    stops = [rank["first_stop_flag_batch"] for rank in ranks.values() if rank["first_stop_flag_batch"] is not None]
    native = (min(stops) + accumulation - 2) // accumulation if stops else ceiling
    explicit = exposure["stock_sft_num_iterations"]
    cap = max(0, min(ceiling, native, (observed - 1) // accumulation, explicit if explicit > 0 else ceiling))
    required = set(map(str, range(1, cap * accumulation + 2)))
    _require(all(rank["batch_digests"].keys() >= required for rank in ranks.values()),
             "SFT cap qualification lacks paid or native lookahead digests")
    return cap


def main():
    from nanochat.dataset import load_mixture
    from scripts.diagnostics.release import focused_lock_sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="fresh output directory for view.json and compact train payloads")
    parser.add_argument("--pt-mixture", help="PT mixture, defaults to the locked focused mixture")
    parser.add_argument("--sft-mixture", help="SFT mixture, defaults to the locked V9 mixture")
    parser.add_argument("--pt-exponent", type=int, default=6, help="select 1 / 2**exponent per parent block (default: 6)")
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[1] / "configs"
    lock_raw = (config / "data" / "focused.lock.json").read_bytes()
    _require(hash_sha256(lock_raw).hexdigest() == focused_lock_sha256(), "active focused recipe lock bytes differ")
    lock = json.loads(lock_raw)
    mixture_path = config / "mixtures" / "focused.json"
    _require(hash_sha256(mixture_path.read_bytes()).hexdigest() == lock["pretrain_mixture_sha256"],
             "focused PT mixture bytes differ from the locked recipe")
    pt_mixture = load_mixture(str(mixture_path))
    sft_mixture = lock["sft_mixture"]["spec"]
    _require(args.pt_mixture is None or load_mixture(args.pt_mixture) == pt_mixture, "PT mixture must be the locked focused order and weights")
    _require(args.sft_mixture is None or args.sft_mixture == sft_mixture, "SFT mixture must be the locked V9 spec")
    path, digest = prepare_views(args.output, pt_mixture=pt_mixture, sft_mixture=sft_mixture,
                                 fingerprints=lock["sources"], pt_exponent=args.pt_exponent)
    print(json.dumps({"path": str(path), "sha256": digest}))


if __name__ == "__main__":
    main()
