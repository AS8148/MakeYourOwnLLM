"""Measure pretraining loss on fixed held-out data, separately from official scoring and launch checks."""

from bisect import bisect_left
from contextlib import closing, contextmanager, redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import stat
import sys

from .decision import (_artifact_object, _hashed_object, _pinned_bytes, _pinned_receipt, _receipt,
                       _stat_identity, _stream_sha256, _unique_object, checkpoint_id, count, digest, require, text)
from .release import SEAL_SHA256


_ROOT = Path(__file__).resolve().parents[2]
_FREEZE = "checkpoint-curve-freeze"
_CURVE = "checkpoint-curve"
_DOMAINS = ("web", "math", "python")
_DISTRIBUTED = ("RANK", "LOCAL_RANK", "WORLD_SIZE")


def _domain(alias):
    if alias == "fineweb":
        return "web"
    if alias.startswith(("catalog_finemath_", "quota_finemath_")):
        return "math"
    if alias.startswith("catalog_codeparrot_"):
        return "python"
    raise ValueError(f"focused alias has no validation domain: {alias}")


def _positive(value):
    return count(value) and value > 0


def _cache():
    import torch.distributed as dist

    require(not any(key in os.environ for key in _DISTRIBUTED) and not dist.is_initialized(),
            "checkpoint curves require a single process outside torchrun")
    value = os.environ.get("NANOCHAT_BASE_DIR")
    require(value, "set NANOCHAT_BASE_DIR to the existing focused cache")
    cache = Path(value).resolve(strict=True)
    require(cache.is_dir(), "NANOCHAT_BASE_DIR must be an existing directory")
    return cache


def _checked_identity(path):
    info = path.stat()
    require(stat.S_ISREG(info.st_mode), f"expected regular file: {path}")
    return _stat_identity(info)


@contextmanager
def _stable_file(path):
    resolved = path.resolve(strict=True)
    identity = _checked_identity(resolved)
    with path.open("rb") as stream:
        require(_stat_identity(os.fstat(stream.fileno())) == identity, f"file changed while opening: {path}")
        yield stream
        require(_stat_identity(os.fstat(stream.fileno())) == identity and _checked_identity(path) == identity
                and path.resolve(strict=True) == resolved, f"file changed while reading: {path}")


def _file_snapshot(path):
    return path.resolve(strict=True), _checked_identity(path)


def _validation_alias(cache, alias, fingerprint):
    import pyarrow.parquet as pq
    from nanochat.dataset import list_parquet_files
    from scripts.data_audit.built import _fingerprint

    alias_dir = cache / "data" / alias
    alias_root = alias_dir.resolve(strict=True)
    manifest_path = alias_dir / "manifest.json"
    snapshot = {manifest_path: _file_snapshot(manifest_path)}
    require(snapshot[manifest_path][0] == alias_root / "manifest.json", f"manifest escapes its built alias: {alias}")
    manifest, manifest_sha = _hashed_object(manifest_path)
    require((manifest.get("name"), manifest.get("kind"), manifest.get("fingerprint")) == (alias, "pretrain", fingerprint),
            f"focused built manifest identity differs for {alias}")
    outputs = {}
    for output in manifest["outputs"]:
        name, pin = output["file"], output["content_sha256"]
        require(name not in outputs and isinstance(name, str) and digest(pin), f"invalid manifest output for {alias}")
        outputs[name] = pin
    require(bool(outputs) and list(outputs) == sorted(outputs)
            and _fingerprint(manifest["spec"], manifest["pipeline_version"], outputs) == fingerprint,
            f"focused built manifest declaration digest differs for {alias}")
    declared = [name for name in outputs if name.startswith("val/")]
    actual = tuple(Path(path) for path in list_parquet_files(alias, "val"))
    require(declared == [f"val/{path.name}" for path in actual], f"validation file roster differs for {alias}")
    payloads, total_rows = [], 0
    for name, path in zip(declared, actual, strict=True):
        canonical = alias_root / name
        snapshot[path] = _file_snapshot(path)
        require(snapshot[path][0] == canonical, f"validation payload escapes its built alias: {path}")
        # Stream validation row groups into the stock logical hash: UTF-8
        # text followed by a NUL for each row. Leave training and suite files unopened.
        logical = hashlib.sha256()
        with _stable_file(path) as stream:
            parquet = pq.ParquetFile(stream)
            rows = parquet.metadata.num_rows
            for row_group in range(parquet.num_row_groups):
                for body in parquet.read_row_group(row_group, columns=["text"]).column(0).to_pylist():
                    logical.update(body.encode("utf-8"))
                    logical.update(b"\x00")
        require(rows > 0 and logical.hexdigest() == outputs[name], f"validation logical payload digest differs: {path}")
        total_rows += rows
        payloads.append({"file": name, "resolved_path": str(canonical), "content_sha256": outputs[name], "rows": rows})
    require(count(manifest["counts"]["val"]) and total_rows == manifest["counts"]["val"],
            f"validation row count differs for {alias}")
    return {"fingerprint": fingerprint, "manifest_sha256": manifest_sha,
            "resolved_manifest": str(snapshot[manifest_path][0]), "payloads": payloads}, actual, snapshot


def _freeze(cache, geometry):
    import torch
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.dataset import list_parquet_files, load_mixture
    from nanochat.tokenizer import RustBPETokenizer

    require(geometry.keys() == {"batch_size", "sequence_length", "batches"} and all(map(_positive, geometry.values())),
            "freeze requires positive batch_size, sequence_length and batches")
    batch, length, steps = (geometry[key] for key in ("batch_size", "sequence_length", "batches"))
    require(length > 1, "freeze sequence_length must be at least 2 for native GPT")
    lock = _pinned_receipt(_ROOT / "configs/data/focused.lock.json", SEAL_SHA256, kind="focused lock")
    mixture_pin = lock["pretrain_mixture_sha256"]
    mixture_path = _ROOT / "configs/mixtures/focused.json"
    # The stock file branch unwraps "sources"; the stock dict branch expects bare weights.
    mixture = load_mixture(_pinned_receipt(mixture_path, mixture_pin, kind="focused mixture")["sources"])
    fingerprints = lock["sources"]["pretrain"]
    require(set(fingerprints) == {alias for alias, _ in mixture}, "focused lock and mixture alias rosters differ")

    tokenizer_dir = cache / "tokenizer"
    tokenizer_path, bytes_path = tokenizer_dir / "tokenizer.pkl", tokenizer_dir / "token_bytes.pt"
    snapshots = {path: _file_snapshot(path) for path in (tokenizer_path, bytes_path)}
    # Verify the tokenizer against the repository lock before unpickling it.
    tokenizer = RustBPETokenizer(pickle.loads(_pinned_bytes(tokenizer_path, lock["tokenizer_sha256"], kind="tokenizer")),
                                 "<|bos|>")
    with _stable_file(bytes_path) as stream:
        require(digest(lock["token_bytes_sha256"]) and _stream_sha256(stream) == lock["token_bytes_sha256"],
                "token byte map digest mismatch")
        stream.seek(0)
        token_bytes = torch.load(stream, map_location="cpu", weights_only=True)
    vocab = tokenizer.get_vocab_size()
    require(isinstance(token_bytes, torch.Tensor) and token_bytes.shape == (vocab,)
            and token_bytes.dtype in (torch.int32, torch.int64) and bool((token_bytes >= 0).all())
            and token_bytes[tokenizer.get_bos_token_id()].item() == 0,
            "invalid fixed token byte map")

    aliases, val_paths = {}, {}
    by_domain = {domain: [] for domain in _DOMAINS}
    for alias, weight in mixture:
        aliases[alias], val_paths[alias], snapshot = _validation_alias(cache, alias, fingerprints[alias])
        snapshots.update(snapshot)
        by_domain[_domain(alias)].append((alias, weight))
    streams, packed = {}, {}
    for domain, requested in by_domain.items():
        active = [alias for alias, _ in requested if val_paths[alias]]
        require(bool(active), f"no locked validation payload for {domain}")
        frozen = torch.empty((steps, 2, batch, length), dtype=torch.long)
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, batch, length, "val", requested, device="cpu")
        with closing(loader):
            for i in range(steps):
                x, y, state = next(loader)
                frozen[i, 0].copy_(x)
                frozen[i, 1].copy_(y)
        lengths = token_bytes[frozen[:, 1]]
        positive = lengths > 0
        total_bytes, target_count = lengths.sum().item(), positive.sum().item()
        require(total_bytes > 0, f"{domain} frozen stream has no positive-byte targets; increase batch geometry")
        del lengths
        streams[domain] = {
            "requested_mixture": dict(requested), "active_aliases": active,
            "aliases_without_validation": [alias for alias, _ in requested if not val_paths[alias]],
            "final_fetched_state": state["sources"], "fetched_token_counts": state["tokens"],
            "aliases_fetched_past_epoch_one": [alias for alias in active if state["sources"][alias]["epoch"] > 1],
            "tensor_sha256": hashlib.sha256(frozen.numpy().astype("<i8", copy=False)).hexdigest(),
            "target_positions": steps * batch * length, "positive_byte_targets": target_count, "target_bytes": total_bytes,
        }
        packed[domain] = (frozen, positive)
    require(all(_file_snapshot(path) == before for path, before in snapshots.items())
            and all(tuple(map(Path, list_parquet_files(alias, "val"))) == paths for alias, paths in val_paths.items()),
            "focused cache validation or tokenizer inputs changed while freezing")
    evidence = {"cache_dir": str(cache), "lock_sha256": SEAL_SHA256, "mixture_sha256": mixture_pin,
                "tokenizer_sha256": lock["tokenizer_sha256"], "token_bytes_sha256": lock["token_bytes_sha256"],
                "tokenizer_path": str(snapshots[tokenizer_path][0]), "token_bytes_path": str(snapshots[bytes_path][0]),
                "vocab_size": vocab, "geometry": geometry,
                "tensor_encoding": "little-endian int64 in [batch_index, input_or_target, batch_row, token_position] order",
                "aliases": aliases, "streams": streams}
    return evidence, packed, dict(mixture), fingerprints


def _freeze_command(args):
    geometry = {key: getattr(args, key) for key in ("batch_size", "sequence_length", "batches")}
    evidence, *_ = _freeze(_cache(), geometry)
    return _receipt(args, _FREEZE, "fixed_focused_pretrain_validation_streams", freeze=evidence)


def _point(cache, slot, evidence, mixture, fingerprints, rates):
    import torch
    from nanochat.gpt import GPT, GPTConfig

    step, tag, run = slot["step"], slot["tag"], slot["run_id"]
    ident = f"base:{tag}:{step}"
    require(count(step) and isinstance(tag, str) and tag not in {".", ".."} and text(run) and checkpoint_id(ident),
            "expected explicit registered PT run_id, tag and integer step")
    directory = cache / "base_checkpoints" / tag
    checkpoint_path, metadata_path = (directory / f"{kind}_{step:06d}.{suffix}"
                                      for kind, suffix in (("model", "pt"), ("meta", "json")))
    require(digest(slot["checkpoint_sha256"]) and digest(slot["metadata_sha256"]), f"missing checkpoint pins: {ident}")
    require(all(path.resolve(strict=True) == path for path in (metadata_path, checkpoint_path)),
            f"checkpoint and metadata must be native files in this cache: {ident}")
    # Stock checkpoints can contain Infinity in unused legacy validation stats.
    raw = _pinned_bytes(metadata_path, slot["metadata_sha256"], kind="checkpoint metadata")
    metadata = json.loads(raw, object_pairs_hook=_unique_object)
    ledger, parent = metadata["compute_ledger"], metadata["parent_ledger"]
    require(len(ledger["stages"]) == 1 and parent["stages"] == [] and parent["train_flops"] == 0,
            f"expected focused scratch PT ledger (possibly resumed in place): {ident}")
    record, saved = ledger["stages"][0], metadata["user_config"]
    require(record["stage"] == "base_train" and (record["model_tag"], record["run"], record["step"]) == (tag, saved["run"], step)
            and count(record["step"]) and count(metadata["step"]) and metadata["step"] == step
            and (saved.get("diagnostics_run_id") or saved["run"]) == run and (saved.get("model_tag") or tag) == tag
            and not record.get("init_from") and not saved.get("init_from"), f"checkpoint identity differs: {ident}")
    require(record["data"]["pretrain"] == fingerprints and record["mixture"] == metadata["mixture"] == mixture,
            f"checkpoint data do not match locked focused pretraining: {ident}")
    config = metadata["model_config"]
    require(config["vocab_size"] == evidence["vocab_size"]
            and _positive(config["sequence_len"]) and metadata["max_seq_len"] == config["sequence_len"]
            and evidence["geometry"]["sequence_length"] <= config["sequence_len"], f"tokenizer/context differs: {ident}")
    require("seed" in saved, f"missing native training seed metadata: {ident}")
    saved_seed = saved["seed"]
    # Native compute_init seeds with 42; base_train only overrides it for an explicit seed.
    seed = 42 if saved_seed is None else saved_seed
    require(type(seed) is int and -(2**63) <= seed < 2**64, f"invalid native training seed metadata: {ident}")
    batch, total_batch, planned = metadata["batch_size"], metadata["total_batch_size"], saved["num_iterations"]
    world, micro = metadata.get("world_size"), metadata.get("device_batch_size")
    require(all(map(_positive, (world, micro, batch, total_batch))) and batch % (world * micro) == 0
            and total_batch == batch * config["sequence_len"] and micro == saved.get("device_batch_size"),
            f"checkpoint native training packing layout differs: {ident}")
    layout = {"world_size": world, "device_batch_size": micro, "batch_size": batch,
              "sequence_length": config["sequence_len"], "positions_per_update": total_batch,
              "accumulation": batch // (world * micro)}
    require(_positive(planned) and step <= planned and count(record["tokens"])
            and record["tokens"] == total_batch * step, f"checkpoint completed positions differ: {ident}")
    resume = saved.get("resume_from_step")
    require(type(resume) is int and -1 <= resume <= step, f"invalid native resume boundary: {ident}")
    config_key = json.dumps(config, sort_keys=True)
    if config_key not in rates:
        with torch.device("meta"):
            rates[config_key] = GPT(GPTConfig(**config)).estimate_flops()
    rate = rates[config_key]
    require(_positive(rate), f"checkpoint estimator did not yield integer FLOPs: {ident}")
    charged, planned_charge = rate * record["tokens"], rate * total_batch * planned
    # Check the ledger's rounded float, but match on the exact integer charge:
    # above 2**53 adjacent charges can round to the same float.
    require(all(type(value) in (int, float) and value == (float(charged) if type(value) is float else charged)
                for value in (record["flops"], ledger["train_flops"])), f"checkpoint FLOPs ledger differs: {ident}")
    cap = slot.get("nominal_cap_flops")
    require(cap is None or (_positive(cap) and planned_charge <= cap),
            f"registered PT schedule exceeds its nominal cap: {ident}")
    point = {"checkpoint_id": ident, "checkpoint_sha256": slot["checkpoint_sha256"],
             "metadata_sha256": slot["metadata_sha256"], "run_id": run, "tag": tag, "step": step, "seed": seed,
             "saved_seed": saved_seed, "training_layout": layout, "resumed_from_step": None if resume == -1 else resume,
             "completed_positions": record["tokens"], "flops_per_position": rate, "completed_flops": charged,
             "scheduled_steps": planned, "scheduled_flops": planned_charge, "nominal_cap_flops": cap,
             "unused_at_scheduled_end_flops": None if cap is None else cap - planned_charge}
    return point, checkpoint_path, config


def _score_model(model, packed, streams):
    import torch

    device = model.get_device()
    results = {}
    with torch.inference_mode():
        for domain, (frozen, positive) in packed.items():
            total_nats = torch.zeros((), dtype=torch.float32, device=device)
            for xy, mask in zip(frozen, positive, strict=True):
                x, y = xy.to(device).unbind()
                loss = model(x, y, loss_reduction="none").view_as(y)
                total_nats += torch.where(mask.to(device), loss, 0).sum()
            nats = total_nats.item()
            require(math.isfinite(nats) and nats >= 0, f"non-finite or negative loss for {domain}")
            target_bytes, target_count = (streams[domain][key] for key in ("target_bytes", "positive_byte_targets"))
            results[domain] = {"loss_sum_nats": nats, "loss_target_count": target_count, "target_bytes": target_bytes,
                               "mean_nats_per_target": nats / target_count, "bpb": nats / (math.log(2) * target_bytes)}
    return results


def _load_model(path, pin, config, device):
    import torch
    from nanochat.checkpoint_manager import _patch_missing_keys
    from nanochat.gpt import GPT, GPTConfig

    # Use one open file for both hashing and loading so a path change cannot swap the bytes.
    require(path.resolve(strict=True) == path, f"checkpoint no longer resolves to its native cache path: {path}")
    with _stable_file(path) as stream:
        require(_stream_sha256(stream) == pin, f"checkpoint weights digest mismatch: {path}")
        stream.seek(0)
        weights = torch.load(stream, map_location=device, weights_only=True)
    config = GPTConfig(**config)
    weights = {key.removeprefix("_orig_mod."): value.float() if device.type in {"cpu", "mps"} and value.dtype == torch.bfloat16
               else value for key, value in weights.items()}
    _patch_missing_keys(weights, config)
    with torch.device("meta"):
        model = GPT(config)
    model.load_state_dict(weights, strict=True, assign=True)
    # The checkpoint supplies the weights; only the nonpersistent rotary buffers need initialization.
    model.cos, model.sin = model._precompute_rotary_embeddings(model.rotary_seq_len, config.n_embd // config.n_head)
    return model.eval()


def _evaluate(path, pin, config, device, packed, streams):
    return _score_model(_load_model(path, pin, config, device), packed, streams)


def _training_comparison(left, right):
    a, b = left["training_layout"], right["training_layout"]
    mismatched = [field for field, value in a.items() if value != b[field]]
    if left["seed"] != right["seed"]:
        mismatched.insert(0, "seed")
    interrupted = any(point["resumed_from_step"] is not None for point in (left, right))
    status = ("descriptive_only_interrupted_trajectory" if interrupted else
              "descriptive_only_unmatched_training_controls" if mismatched else "matched_seed_and_packing")
    return {"status": status, "mismatched_fields": mismatched}


def _alignment(left, right):
    def key(point):
        return {field: point[field] for field in ("checkpoint_id", "completed_flops")}

    def brackets(point, other, values):
        pos = bisect_left(values, point["completed_flops"])
        return {"point": key(point), "lower": key(other[pos - 1]) if pos else None,
                "upper": key(other[pos]) if pos < len(other) else None}

    a, b = ([point["completed_flops"] for point in arm] for arm in (left, right))
    common = set(a) & set(b)
    exact = []
    for first in left:
        charge = first["completed_flops"]
        if charge in common:
            second = right[bisect_left(b, charge)]
            exact.append({"left": key(first), "right": key(second), "completed_flops": charge,
                          "training_comparison": _training_comparison(first, second),
                          "right_minus_left_bpb": {d: second["domains"][d]["bpb"] - first["domains"][d]["bpb"]
                                                   for d in _DOMAINS}})
    return {"exact_pairs": exact,
            "unmatched_left": [brackets(x, right, b) for x in left if x["completed_flops"] not in common],
            "unmatched_right": [brackets(x, left, a) for x in right if x["completed_flops"] not in common]}


def _run(args):
    from .runtime import source_revision

    manifest = _pinned_receipt(args.manifest, args.manifest_sha256, kind="curve registration")
    require(type(manifest.get("schema_version")) is int and manifest["schema_version"] == 1,
            "expected v1 curve registration")
    freeze = _artifact_object(args.manifest.parent, manifest["freeze"], "receipt")
    require(freeze.get("tool") == _FREEZE and freeze.get("schema_version") == 1 and freeze.get("status") == "ok"
            and freeze.get("scope") == "fixed_focused_pretrain_validation_streams", "expected a pinned v1 freeze receipt")
    arms = manifest["arms"]
    require(isinstance(arms, list) and len(arms) == 2 and all(text(arm.get("label")) for arm in arms)
            and arms[0]["label"] != arms[1]["label"], "register two distinctly labeled checkpoint arms")
    cache = _cache()
    with redirect_stdout(sys.stderr):
        import torch
        from nanochat.common import COMPUTE_DTYPE

        require(str(COMPUTE_DTYPE) == f"torch.{args.dtype}", "requested dtype does not match nanochat; set NANOCHAT_DTYPE before launch")
        cuda_available = torch.cuda.is_available()
        require(not cuda_available or os.environ.get("HF_HUB_OFFLINE") == "1",
                "set HF_HUB_OFFLINE=1 before launch to prevent fetching optional CUDA attention kernels")
        if args.device == "cuda":
            require(cuda_available, "CUDA is not available")
        device = torch.device("cuda", torch.cuda.current_device()) if args.device == "cuda" else torch.device("cpu")
        from nanochat.flash_attention import USE_FA3

        require(device.type == "cuda" or not USE_FA3, "CPU curves require the stock SDPA backend")
        evidence, packed, mixture, fingerprints = _freeze(cache, freeze["freeze"]["geometry"])
        require(evidence == freeze["freeze"], "focused freeze identity or packed positions changed")
        rates, jobs, schedules, results = {}, {}, {}, []
        for arm in arms:
            points, configurations, trajectory = [], set(), set()
            require(isinstance(arm["checkpoints"], list) and arm["checkpoints"], "each arm needs registered checkpoints")
            for slot in arm["checkpoints"]:
                point, path, config = _point(cache, slot, evidence, mixture, fingerprints, rates)
                ident = point["checkpoint_id"]
                schedule = point["run_id"], point["tag"]
                schedule_data = (config, *(point[key] for key in
                                           ("scheduled_steps", "scheduled_flops", "nominal_cap_flops", "seed", "training_layout")))
                require(schedules.setdefault(schedule, schedule_data) == schedule_data, f"inconsistent schedule: {ident}")
                job = (path, point["checkpoint_sha256"], point["metadata_sha256"], config)
                require(jobs.setdefault(ident, job) == job, f"conflicting pins for {ident}")
                points.append(point)
                configurations.add(json.dumps(config, sort_keys=True))
                trajectory.add(schedule)
            require(len(configurations) == 1, "within an arm, keep model config fixed")
            require(len({p["completed_flops"] for p in points}) == len(points), "within an arm, register only one point per charge")
            points.sort(key=lambda p: p["completed_flops"])
            disposition = ("independent_schedules" if len(trajectory) > 1 else
                           "interrupted_schedule" if any(p["resumed_from_step"] is not None for p in points) else
                           "single_registered_schedule")
            results.append({"label": arm["label"], "model_config": json.loads(configurations.pop()),
                            "trajectory": disposition,
                            "points": points})
        require(len(jobs) > 1, "register at least two distinct checkpoints across arms")
        measured = {ident: _evaluate(path, pin, config, device, packed, evidence["streams"])
                    for ident, (path, pin, _, config) in jobs.items()}
        for arm in results:
            for point in arm["points"]:
                point["domains"] = measured[point["checkpoint_id"]]
            points = arm["points"]
            if len(points) > 1:
                first, last = points[0], points[-1]
                disposition = {
                    "single_registered_schedule": "within_registered_schedule",
                    "interrupted_schedule": "interrupted_schedule_descriptive_only",
                    "independent_schedules": "independent_schedules_descriptive_only",
                }[arm["trajectory"]]
                arm["observed_endpoint_change"] = {
                    "from_checkpoint_id": first["checkpoint_id"], "to_checkpoint_id": last["checkpoint_id"],
                    "disposition": disposition,
                    "training_comparison": _training_comparison(first, last),
                    "last_minus_first_bpb": {d: last["domains"][d]["bpb"] - first["domains"][d]["bpb"] for d in _DOMAINS},
                }
        alignment = _alignment(*(arm["points"] for arm in results))
    return _receipt(args, _CURVE, "diagnostic_only_not_official_ranking_or_budget_adjudication",
                    manifest_sha256=args.manifest_sha256, freeze_sha256=manifest["freeze"]["receipt_sha256"],
                    source_revision=source_revision(), runtime={"device": str(device), "dtype": args.dtype,
                    "backend": "FA3" if USE_FA3 else "PyTorch SDPA", "torch": str(torch.__version__),
                    "float32_matmul_precision": torch.get_float32_matmul_precision()},
                    streams=evidence["streams"], geometry=evidence["geometry"], arms=results, alignment=alignment)


def register(subparsers):
    freeze = subparsers.add_parser(_FREEZE, help="pin bounded Web/math/Python held-out streams before reading checkpoints")
    for flag in ("batch-size", "sequence-length", "batches"):
        freeze.add_argument(f"--{flag}", type=int, required=True)
    freeze.set_defaults(handler=_freeze_command)
    curve = subparsers.add_parser(_CURVE, help="measure registered PT checkpoints on the same frozen streams")
    curve.add_argument("--manifest", type=Path, required=True)
    curve.add_argument("--manifest-sha256", required=True)
    curve.add_argument("--device", choices=("cpu", "cuda"), required=True)
    curve.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), required=True)
    curve.set_defaults(handler=_run)
