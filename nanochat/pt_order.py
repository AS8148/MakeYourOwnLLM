"""Preflight and apply an independently pinned, epoch-one FineWeb permutation."""

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

import pyarrow as pa

from nanochat.dataloader import _ordered_indices

SCHEMA = "nanochat-pt-order-v1"
SOURCE = "fineweb_pt15"
_MAX_BYTES = 8 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROOFS = {"preflight_sha256", "worker_sha256", "calibration_sha256", "election_sha256", "combined_replay_sha256"}


def _digest(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _fields(value, fields, label):
    if not isinstance(value, dict) or value.keys() != fields:
        raise ValueError(f"Invalid PT order {label} fields")
    return value


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate PT order field: {key}")
        result[key] = value
    return result


def _checkpoint_metadata(digest):
    return {"schema": SCHEMA, "manifest_sha256": digest}


def validate_pt_order_resume(expected_sha256, *, checkpoint):
    """The current PT stage's loader, trainer and ledger must agree with the pin."""
    stages = (checkpoint.get("compute_ledger") or {}).get("stages", ())
    stage = stages[-1] if stages else {}
    copies = checkpoint["dataloader_state_dict"], checkpoint.get("user_config", {}), stage
    if expected_sha256 is None:
        if all("pt_order" not in copy for copy in copies):
            return
    elif _digest(expected_sha256) and stage.get("stage") == "base_train":
        expected = _checkpoint_metadata(expected_sha256)
        if all(copy.get("pt_order") == expected for copy in copies):
            return
    raise ValueError("Resume requires the checkpoint's exact PT order manifest digest (no manifest for stock)")


@dataclass(frozen=True)
class _GroupOrder:
    key: tuple[int, int, int]  # rank, physical file, physical group
    # Shuffled ordinals and phases followed by the full stock rank-local geometry.
    geometry: tuple[int, int, int, int, int, int, int]
    moves: Mapping[int, tuple[int, str]]  # destination -> (source, source text SHA256)

    def apply(self, column, *, row_start, geometry):
        if self.geometry != geometry or len(column) != geometry[-1]:
            raise ValueError(f"PT order group {self.key} no longer matches the stock traversal")
        _, _, _, _, first, stride, size = geometry
        for source, digest in self.moves.values():
            text = column[first + source * stride].as_py()
            if not isinstance(text, str) or sha256(text.encode("utf-8")).hexdigest() != digest:
                raise ValueError(f"PT order group {self.key} row {source} has different original text bytes")

        def physical_row(destination):
            move = self.moves.get(destination)
            return first + (destination if move is None else move[0]) * stride

        # A resumed suffix may still use donors from before the cursor. Every
        # coordinate in the sparse map refers to the full stock rank slice.
        indices = (physical_row(j) for j in range(row_start, len(range(first, size, stride))))
        return column.take(pa.array(indices, type=pa.int64()))


@dataclass(frozen=True)
class PTOrderPlan:
    manifest_sha256: str
    _groups: Mapping[tuple[int, int, int], _GroupOrder]
    _mixture: tuple[tuple[str, float], ...]
    _source_paths: Mapping[str, tuple]
    _data_seed: int
    _world_size: int
    _context: int
    _device_batch_size: int
    _global_sequences_per_step: int

    def checkpoint_fields(self):
        return {"pt_order": _checkpoint_metadata(self.manifest_sha256)}

    def validate_batch_size(self, global_sequences_per_step):
        if global_sequences_per_step != self._global_sequences_per_step:
            raise ValueError("PT order manifest does not match the resolved global sequences per step")

    def validate_loader(self, *, mixture, source_paths, data_seed, world_size, rank, context, device_batch_size):
        if (tuple(mixture) != self._mixture or data_seed != self._data_seed
                or world_size != self._world_size or not 0 <= rank < world_size
                or context != self._context or device_batch_size != self._device_batch_size
                or source_paths is None or tuple(source_paths) != tuple(self._source_paths)
                or any(tuple(source_paths[name]) != paths for name, paths in self._source_paths.items())):
            raise ValueError("PT order manifest does not match the lossless loader's data, rank or geometry")

    def for_group(self, rank, file, group):
        return self._groups.get((rank, file, group))


def _permutation(moves, local_rows):
    if not isinstance(moves, list) or not 2 <= len(moves) <= local_rows:
        raise ValueError("PT order moves must be a nonempty rank-local permutation")
    permutation = {}
    sources = set()
    previous = -1
    for move in moves:
        if not isinstance(move, list) or len(move) != 3:
            raise ValueError("Invalid PT order move")
        destination, source, digest = move
        if (type(destination) is not int or type(source) is not int
                or not previous < destination < local_rows or not 0 <= source < local_rows
                or source == destination or source in sources or not _digest(digest)):
            raise ValueError("Invalid or unsorted PT order move")
        previous = destination
        permutation[destination] = source, digest
        sources.add(source)
    if permutation.keys() != sources:
        raise ValueError("PT order sources and destinations must cover the same rank-local slots")
    return MappingProxyType(permutation)


def _bind_groups(entries, file_rows, seed, world):
    if not isinstance(entries, list) or not entries:
        raise ValueError("PT order manifest must contain at least one edited group")
    pending = {}
    for entry in entries:
        _fields(entry, {"rank", "file", "group", "first", "stride", "physical_rows", "moves"}, "group")
        rank, file, group, first, stride, size = (entry[k] for k in ("rank", "file", "group", "first", "stride", "physical_rows"))
        if (any(type(value) is not int for value in (rank, file, group, first, stride, size))
                or not 0 <= rank < world or not 0 <= file < len(file_rows)
                or not 0 <= group < len(file_rows[file]) or not 0 <= first < size or stride < 1):
            raise ValueError("Invalid PT order rank, physical group or slice")
        ranks = pending.setdefault((file, group), {})
        if rank in ranks:
            raise ValueError(f"Duplicate PT order group {(rank, file, group)}")
        ranks[rank] = entry

    orders = {}
    group_phase = row_phase = 0
    for pq_idx, file in enumerate(_ordered_indices(len(file_rows), seed, SOURCE, 1, "files")):
        sizes = file_rows[file]
        shard_rows = len(sizes) < world
        for rg_idx, group in enumerate(_ordered_indices(len(sizes), seed, SOURCE, 1, "groups", file)):
            size = sizes[group]
            ranks = pending.pop((file, group), None)
            if ranks is not None:
                for rank, entry in ranks.items():
                    key = rank, file, group
                    if not shard_rows and (group_phase + rg_idx) % world != rank:
                        raise ValueError(f"PT order group {key} is not owned by that stock rank")
                    first, stride = ((rank - row_phase) % world, world) if shard_rows else (0, 1)
                    if (entry["first"], entry["stride"], entry["physical_rows"]) != (first, stride, size):
                        raise ValueError(f"PT order group {key} does not match the stock traversal or footer")
                    geometry = pq_idx, rg_idx, group_phase, row_phase, first, stride, size
                    orders[key] = _GroupOrder(key, geometry, _permutation(entry["moves"], len(range(first, size, stride))))
                if not pending:
                    return MappingProxyType(orders)
            if shard_rows:
                row_phase = (row_phase + size) % world
        if not shard_rows:
            group_phase = (group_phase + len(sizes)) % world
    raise ValueError("Unresolved PT order groups in the stock traversal")


def load_pt_order_manifest(path, expected_sha256, *, mixture, data_seed, world_size, context, device_batch_size,
                           num_iterations, source_paths, file_rows, ordered_identity, fingerprints, fineweb_data_flops):
    """Check manifest bytes and actual ordered-data inputs, without reading Parquet payloads.

    `file_rows` is the FineWeb footer layout collected with `ordered_data_identity`.
    The caller checks the final global batch size after auto-sizing, if applicable.
    """
    if not _digest(expected_sha256):
        raise ValueError("PT order requires a separately supplied lowercase SHA256 digest")
    with open(path, "rb") as f:
        raw = f.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("PT order manifest is too large")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("PT order manifest SHA256 does not match the supplied digest")
    manifest = _fields(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object),
                       {"schema", "run", "data", "proof", "groups"}, "manifest")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported PT order manifest schema")

    mixture = tuple(mixture)
    names = tuple(name for name, _ in mixture)
    if (SOURCE not in names or len(set(names)) != len(names) or tuple(source_paths) != names
            or any(not math.isfinite(w) or w <= 0 for _, w in mixture)
            or len(file_rows) != len(source_paths[SOURCE])):
        raise ValueError("PT order requires the reviewed FineWeb source and its ordered train paths")
    expected_run = {"mixture": [[name, float(weight).hex()] for name, weight in mixture],
                    "data_seed": data_seed, "world_size": world_size, "context": context,
                    "device_batch_size": device_batch_size, "num_iterations": num_iterations}
    run = _fields(manifest["run"], expected_run.keys() | {"global_sequences_per_step"}, "run")
    for field, value in expected_run.items():
        if run[field] != value or (field != "mixture" and type(run[field]) is not int):
            raise ValueError(f"PT order manifest does not match the resolved {field}")
    global_sequences = run["global_sequences_per_step"]
    if (min(world_size, context, device_batch_size, num_iterations) <= 0
            or type(global_sequences) is not int or global_sequences <= 0
            or global_sequences % (world_size * device_batch_size)):
        raise ValueError("Invalid PT order run geometry")

    data = _fields(manifest["data"], {"identity", "fingerprints", "fineweb_data_flops"}, "data")
    if (data["identity"] != ordered_identity or data["fingerprints"] != fingerprints
            or fingerprints.keys() != set(names)):
        raise ValueError("PT order manifest does not match the tokenizer, Parquet layout or source fingerprints")
    sealed_flops = data["fineweb_data_flops"]
    try:
        flops_match = (type(sealed_flops) is int and sealed_flops > 0
                       and type(fineweb_data_flops) in (int, float) and float(sealed_flops) == fineweb_data_flops)
    except OverflowError:
        flops_match = False
    if not flops_match:
        raise ValueError("PT order requires the recorded FineWeb data FLOPs in the standard built manifest")
    if not all(_digest(value) for value in _fields(manifest["proof"], _PROOFS, "proof").values()):
        raise ValueError("Invalid PT order proof digest")

    orders = _bind_groups(manifest["groups"], file_rows, data_seed, world_size)
    paths = MappingProxyType({name: tuple(paths) for name, paths in source_paths.items()})
    return PTOrderPlan(expected_sha256, orders, mixture, paths, data_seed, world_size, context, device_batch_size,
                       global_sequences)
