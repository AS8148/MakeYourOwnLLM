"""Read-only preflight for the reviewed lossless PT comparison.

The trusted native receipt (`--receipt`, with an independently supplied
`--receipt-sha256`) is JSON. Its `basis` is `built-train-native-bos-prefix-v1`:
its producer verified the raw shards and built payloads, and used the pinned
native tokenizer with one prepended BOS per built training document. It has
`pins` as printed by this command and `sources` by reviewed alias. Each source
has `manifest_sha256`, `fingerprint`, `layout_sha256` (SHA-256 of compact JSON
`[[train_basename, [row_group_sizes...]], ...]` in stock file order), and
`prefix_file`/`prefix_sha256`. A prefix file is a binary array of little-endian
signed 64-bit cumulative BOS-inclusive token offsets, starting at zero, in
physical built train file/row-group/row order. No text is needed.

A sampled capacity estimate, a digest of emitted tensors without coordinates,
or a receipt from a different build/recipe cannot qualify. The preflight checks
current manifests, file sizes and Parquet footers, not full local payload hashes.
"""

import argparse
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/data/reviewed_pt.json"
RAW_WEB = ROOT / "configs/data/reviewed_fineweb.raw.json"
CATALOG_LOCK = ROOT / "configs/data/focused.lock.json"
REFERENCE = ROOT / "configs/mixtures/reviewed_pt_reference.json"
REFERENCE_ARM = "45.25/30/24.75"
COMPARISON_ARM = "45/30/25"
WEB = "fineweb_pt15"
CODE = "reviewed_codeparrot_whole"
WORLD_SIZE = 8
CONTEXT = 1024
SEED = 42
TARGETS = 3_827_302_400
PAID_PACKETS = TARGETS // (WORLD_SIZE * CONTEXT)
BASIS = "built-train-native-bos-prefix-v1"
MAX_RECEIPT_BYTES = 1 << 20
MAX_PREFIX_BYTES = 1 << 29
MAX_EPOCHS = 32


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _plan(config=None):
    config_bytes, web_bytes, reference_bytes = (p.read_bytes() for p in (CONFIG, RAW_WEB, REFERENCE))
    spec = json.loads(config_bytes)["pretrain"]
    if config is not None:
        config_bytes = config.read_bytes()
        final_config = json.loads(config_bytes)
        _require(isinstance(final_config, dict) and set(final_config) <= {"comment", "pretrain"},
                 "the scored PT config may only declare the reviewed pretraining sources")
        final_spec = final_config.get("pretrain")
        _require(isinstance(final_spec, dict) and list(final_spec) == list(spec)
                 and isinstance(final_spec[WEB], dict), "the scored PT config must keep the reviewed alias order")
        declared = final_spec[WEB].get("data_flops")
        _require(type(declared) is int and declared > 0, "expected positive integer FineWeb data_flops")
        stock_web = {key: value for key, value in final_spec[WEB].items() if key != "data_flops"}
        _require(final_spec | {WEB: stock_web} == spec, "the scored PT config may only add FineWeb data_flops")
        spec = final_spec
    web, lock = json.loads(web_bytes), _json(CATALOG_LOCK)
    raw = lock["raw_inputs"]["pretrain"] | {"fineweb": web["ordered_files"]}
    inputs = {name: [{k: part[k] for k in ("url", "sha256")} for part in raw[s["registry"]]]
              for name, s in spec.items()}
    for name, parts in inputs.items():
        _require(len(parts) == spec[name]["num_shards"], f"{name}: raw pins do not cover the configured roster")
    weights = json.loads(reference_bytes)["sources"]
    _require(list(weights.items()) == [
        (WEB, 45.25), ("reviewed_finemath_complement", 26.862),
        ("reviewed_finemath_checked", 3.138), (CODE, 24.75),
    ] and weights.keys() == spec.keys(), f"reference no longer describes the ordered reviewed {REFERENCE_ARM}")
    comparison = weights | {WEB: 45, CODE: 25}
    pins = {
        "reviewed_config_sha256": sha256(config_bytes).hexdigest(),
        "reference_mixture_sha256": sha256(reference_bytes).hexdigest(),
        "fineweb_raw_metadata_sha256": sha256(web_bytes).hexdigest(),
        "fineweb_raw_revision": web["revision"],
        "ordered_raw_inputs_sha256": _digest(inputs),
        "tokenizer_sha256": lock["tokenizer_sha256"],
        "token_bytes_sha256": lock["token_bytes_sha256"],
    }
    return spec, inputs, pins, {REFERENCE_ARM: weights, COMPARISON_ARM: comparison}


def _cuts(weights, paid_packets, microbatch, context):
    # Match the ordered, floating-point deficit and first-on-tie semantics of stock lossless packing.
    total = sum(float(w) for w in weights.values())
    share = [float(w) / total for w in weights.values()]
    count = [0] * len(share)
    paid = None
    for packet in range(1, paid_packets + (microbatch or 0) + 1):
        positions = packet * context
        lane = max(range(len(share)), key=lambda i: share[i] * positions - count[i])
        count[lane] += context
        if packet == paid_packets:
            paid = dict(zip(weights, count))
    return {"paid": paid, "with_prefetch": dict(zip(weights, count)) if microbatch is not None else None}


@dataclass(frozen=True)
class _Group:
    file: str
    row_group: int
    start: int  # first row's index in the receipt's physical order
    rows: int


def _epoch_order(files, name, epoch, seed, rank, world):
    from nanochat.dataloader import _ordered_indices

    # Same file/group keys and cross-file phases as the fresh _ordered_text_batches cursor.
    row_phase = group_phase = 0
    for file_idx in _ordered_indices(len(files), seed, name, epoch, "files"):
        file = files[file_idx]
        shard_rows = len(file) < world
        for index, group_idx in enumerate(_ordered_indices(len(file), seed, name, epoch, "groups", file_idx)):
            group = file[group_idx]
            if shard_rows:
                first = (rank - row_phase) % world
                row_phase = (row_phase + group.rows) % world
                if first < group.rows:
                    yield group, first, world
            elif (group_phase + index) % world == rank:
                yield group, 0, 1
        if not shard_rows:
            group_phase = (group_phase + len(file)) % world


def _group_offsets(prefix, group, first, stride):
    import numpy as np

    if stride == 1:
        return prefix[group.start:group.start + group.rows + 1]
    start, stop = group.start + first, group.start + group.rows
    offsets = np.empty(len(range(start, stop, stride)) + 1, dtype=prefix.dtype)
    offsets[0] = 0
    np.subtract(prefix[start + 1:stop + 1:stride], prefix[start:stop:stride], out=offsets[1:])
    np.cumsum(offsets[1:], out=offsets[1:])
    return offsets


def _span(group, first, stride, offsets, lo, hi, epoch):
    origin = int(offsets[0])
    left = bisect_right(offsets, origin + lo) - 1
    right = bisect_left(offsets, origin + hi) - 1
    return {
        "epoch": epoch, "file": group.file, "row_group": group.row_group,
        "first_row": first + left * stride, "last_row": first + right * stride, "row_stride": stride,
        "first_token_offset": origin + lo - int(offsets[left]),
        "last_token_exclusive": origin + hi - int(offsets[right]),
        "document_occurrences": right - left + 1,
    }


def _lane(prefix, files, name, rank, world, seed, cuts):
    paid = {arm: cut["paid"][name] for arm, cut in cuts.items()}
    prefetched = {arm: cut["with_prefetch"][name] if cut["with_prefetch"] is not None else None
                  for arm, cut in cuts.items()}
    short, long = sorted(paid.values())
    end = max(long, *(value or 0 for value in prefetched.values())) + 1
    wraps = {cut: 0 for cut in (*paid.values(), *prefetched.values()) if cut is not None}
    spans = []
    position = 0
    first_capacity = None
    for epoch in range(1, MAX_EPOCHS + 1):
        start = position
        for group, first, stride in _epoch_order(files, name, epoch, seed, rank, world):
            offsets = _group_offsets(prefix, group, first, stride)
            stop = position + int(offsets[-1]) - int(offsets[0])
            # Stream index zero (the first epoch's first BOS) is never a target.
            lo, hi = max(short + 1, position), min(long + 1, stop)
            if lo < hi:
                spans.append(_span(group, first, stride, offsets, lo - position, hi - position, epoch))
            position = stop
            if epoch > 1 and position >= end:
                break
        _require(position > start, f"{name}: stock rank {rank} has no rows in epoch {epoch}")
        if epoch == 1:
            first_capacity = position - 1
        for cut in wraps:
            if start <= cut < position:
                wraps[cut] = epoch - 1
        if position >= end:
            break
    else:
        raise ValueError(f"{name}: rank {rank} exceeds the bounded {MAX_EPOCHS}-epoch replay")
    return {
        "first_epoch_targets_before_wrap": first_capacity,
        "arms": {arm: {"paid_targets": paid[arm], "paid_wraps": wraps[paid[arm]],
                       "targets_with_prefetch": prefetched[arm], "wraps_with_prefetch": wraps.get(prefetched[arm])}
                 for arm in cuts},
        "marginal_paid": {"only_in": next((arm for arm in paid if paid[arm] > short), None),
                          "source_target_interval": [short, long], "targets": long - short,
                          "document_occurrences": sum(span["document_occurrences"] for span in spans),
                          "spans": spans},
    }


def _receipt(path, expected, pins, aliases):
    with path.open("rb") as handle:
        payload = handle.read(MAX_RECEIPT_BYTES + 1)
    _require(len(payload) <= MAX_RECEIPT_BYTES, "native receipt metadata exceeds the read bound")
    _require(sha256(payload).hexdigest() == expected, "native receipt SHA-256 mismatch")
    receipt = json.loads(payload)
    _require(isinstance(receipt, dict) and receipt.get("basis") == BASIS,
             "receipt is not a native built-train BOS prefix")
    _require(receipt.get("pins") == pins, "receipt input/tokenizer provenance does not match the reviewed pins")
    sources = receipt.get("sources")
    _require(isinstance(sources, dict) and sources.keys() == aliases,
             "native receipt does not cover exactly the reviewed aliases")
    return sources


def _geometry(base, name, spec, raw, source, suite):
    from pyarrow.parquet import read_metadata

    from scripts.data_audit.built import _files, _manifest
    from nanochat.datapipe import sha256_file

    root = base / "data" / name
    _require(sha256_file(root / "manifest.json") == source["manifest_sha256"], f"{name}: manifest SHA-256 mismatch")
    files = _files(root, "pretrain")
    errors = []
    manifest, declared, counts = _manifest(root, "pretrain", name, spec, suite, files, errors)
    _require(not errors, "; ".join(errors))
    _require(manifest["fingerprint"] == source["fingerprint"], f"{name}: built fingerprint mismatch")
    inputs = manifest["inputs"]
    _require(len(inputs) == len(raw) and all(
        actual["url"] == pin["url"] and actual["sha256"] in (None, pin["sha256"])
        for actual, pin in zip(inputs, raw, strict=True)
    ), f"{name}: manifest raw shard declaration differs from the ordered pins")

    for paths in files.values():
        for path in paths:
            _require(path.stat().st_size == declared[path.relative_to(root).as_posix()]["bytes"],
                     f"{name}: built file size mismatch for {path.name}")

    geometry, footer = [], []
    rows = 0
    for path in files["train"]:
        metadata = read_metadata(path)
        sizes = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
        _require(bool(sizes) and all(n > 0 for n in sizes), f"{name}: empty training file/group in {path.name}")
        groups = []
        for i, n in enumerate(sizes):
            groups.append(_Group(path.name, i, rows, n))
            rows += n
        geometry.append(groups)
        footer.append([path.name, sizes])
    _require(rows == counts["train"], f"{name}: footer row count differs from manifest")
    _require(_digest(footer) == source["layout_sha256"], f"{name}: ordered Parquet geometry differs from native receipt")
    return geometry, rows


def _prefix(directory, source, rows, limit):
    import numpy as np

    leaf = source["prefix_file"]
    _require(leaf == Path(leaf).name and leaf not in ("", ".", ".."), "prefix_file must be a receipt-local basename")
    size = 8 * (rows + 1)
    _require(size <= limit, "native length receipts exceed the cumulative read bound")
    path = directory / leaf
    with path.open("rb") as handle:
        _require(os.fstat(handle.fileno()).st_size == size, f"{leaf}: incorrect prefix byte count")
        prefix = np.fromfile(handle, dtype="<i8", count=rows + 1)
    _require(prefix.size == rows + 1 and sha256(prefix).hexdigest() == source["prefix_sha256"],
             f"{leaf}: native length receipt SHA-256 mismatch")
    _require(prefix[0] == 0, f"{leaf}: prefix does not begin at zero")
    for start in range(0, rows, 1 << 16):
        stop = min(rows, start + (1 << 16))
        _require(not np.any(prefix[start:stop] >= prefix[start + 1:stop + 1]),
                 f"{leaf}: every native document must include a BOS")
    return prefix


def _audit(base, receipt_path, receipt_sha256, microbatch, config=None):
    spec, inputs, pins, weights = _plan(config)
    _require(microbatch is None or (0 < microbatch <= PAID_PACKETS and PAID_PACKETS % microbatch == 0),
             "microbatch must be positive and divide the paid per-rank packet count")
    cuts = {arm: _cuts(share, PAID_PACKETS, microbatch, CONTEXT) for arm, share in weights.items()}
    report = {
        "status": "not_observed", "geometry": {"data_seed": SEED, "world_size": WORLD_SIZE,
            "targets_per_packet_per_rank": CONTEXT, "paid_targets_global": TARGETS,
            "paid_packets_per_rank": PAID_PACKETS, "rows_per_rank_per_microbatch": microbatch},
        "pins": pins, "weights": weights, "scheduled_targets_each_rank": cuts,
    }
    missing = [name for name in spec if not (base / "data" / name / "manifest.json").is_file()]
    blockers = []
    if missing:
        blockers.append("missing approved built manifests: " + ", ".join(missing))
    if receipt_path is None or receipt_sha256 is None or not receipt_path.is_file():
        blockers.append("missing independently pinned native BOS-prefix receipt")
    if microbatch is None:
        blockers.append("missing launched rows per rank per microbatch; native lookahead unavailable")
    if blockers:
        return report | {"blockers": blockers}

    from nanochat.datapipe import sha256_file, suite_signature

    sources = _receipt(receipt_path, receipt_sha256, pins, spec.keys())
    for file, field in (("tokenizer.pkl", "tokenizer_sha256"), ("token_bytes.pt", "token_bytes_sha256")):
        _require(sha256_file(base / "tokenizer" / file) == pins[field], f"{file}: locked tokenizer file mismatch")
    suite = suite_signature([ROOT / "data/val"])
    remaining = MAX_PREFIX_BYTES
    ranked = [{} for _ in range(WORLD_SIZE)]
    for name, source in sources.items():
        files, rows = _geometry(base, name, spec[name], inputs[name], source, suite)
        prefix = _prefix(receipt_path.parent, source, rows, remaining)
        remaining -= prefix.nbytes
        for rank, outcome in enumerate(ranked):
            outcome[name] = _lane(prefix, files, name, rank, WORLD_SIZE, SEED, cuts)
        del prefix
    bounds = {arm: {label: all(not lane["arms"][arm][wraps] for rank in ranked for lane in rank.values())
                    for label, wraps in (("paid", "paid_wraps"), ("with_prefetch", "wraps_with_prefetch"))}
              for arm in cuts}
    return report | {
        "status": "exact_for_pinned_native_receipt", "receipt_sha256": receipt_sha256,
        "source_fingerprints": {name: source["fingerprint"] for name, source in sources.items()},
        "no_wrap": bounds, "ranks": ranked,
        "scope": "Fresh stock lossless target prefixes, including document BOS targets except the initial BOS per lane. "
                 "Marginal spans are rank-local built coordinates (inclusive first/last rows, exclusive terminal token); "
                 "no raw row joins, training or data quality claims. Origin is the independently pinned receipt, "
                 "not a rehash of current raw or built payloads.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path(os.environ.get("NANOCHAT_BASE_DIR")
                                                            or Path.home() / ".cache/nanochat"))
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--microbatch", type=int, help="actual device batch size in rows per rank")
    parser.add_argument("--scored-config", type=Path,
                        help="reviewed PT config with the final FineWeb data_flops declaration")
    args = parser.parse_args()
    try:
        report = _audit(args.base_dir, args.receipt, args.receipt_sha256, args.microbatch, args.scored_config)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report = {"status": "rejected", "reason": str(exc)}
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "exact_for_pinned_native_receipt" else 2


if __name__ == "__main__":
    raise SystemExit(main())
