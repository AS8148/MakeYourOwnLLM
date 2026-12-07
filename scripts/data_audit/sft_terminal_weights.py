"""Compile reviewed terminal TinyGSM loss weights from an existing native SFT cache."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import os
from pathlib import Path
import pickle

import numpy as np

from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from nanochat.tokenizer import RustBPETokenizer
from scripts.data_v1_sft import require_exact_endpoint
from scripts.diagnostics.release import SEAL_SHA256
from scripts.sft_selected_roster import _read_roster, add_roster_arguments, build_sft_roster, sft_roster_options
from scripts.sft_terminal_weight import batch_sha256
from scripts.sft_validation import match_validation

from .built import _catalog_declaration
from .qwen_sft_preflight import _new_private_file, _publisher_join
from .qwen_sft_selection import _checked_bytes, _json, _load, _require
from .reviewed_sft_closure_repair import _prompt_marks, _protection, _protection_reason, _tiny_material
from .sft_holdout import _alias_file, _stable_file
from .tinygsm_paid_domain import paid_domain_contradiction


_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "data"
_SCHEMA = "sft-terminal-weight-v1"
_EARLY = 80
_HORIZON = 128

# Independently frozen post-overlay fitted controls. Both overlays retain the
# earlier locks and add the reviewed replacements; neither is a roster input.
_REVIEWED_PROTECTION_PINS = {
    "registry_bounded:11": "483e3cee248bcaa73051d36d6fdeaf309542ae1ceab592a144f87ff491dc8c7a",
    "registered_bounded:19": "57e09dc0c74ce347f894bd2d2f57e0d83cf7b47822b6385b3935fce4d211c982",
}
_FITTED_LAYOUT_FIELDS = {
    "capacity", "charged", "donors", "guards", "held_exact_prompt", "held_families",
    "layout", "locked", "native_and_optional_families", "native_uses", "paid", "rows",
}
_RULES = frozenset(("off_integer_lattice", "below_zero"))


@dataclass(frozen=True)
class _Layout:
    seq_len: int
    microbatch: int
    batch_size: int
    world_size: int
    num_iterations: int = _HORIZON

    def __post_init__(self):
        _require(all(type(value) is int and value > 0 for value in asdict(self).values())
                 and self.seq_len >= 2 and self.num_iterations == _HORIZON,
                 "require context >= 2, positive batch sizes and ranks, and the exact 128-update horizon")
        _require(self.batch_size % (self.microbatch * self.world_size) == 0,
                 "batch size must be a multiple of microbatch x world size")

    @property
    def accumulation(self):
        return self.batch_size // (self.microbatch * self.world_size)


@dataclass(frozen=True)
class _ProofInputs:
    lock_sha256: str
    tokenizer_sha256: str
    publisher_train: Path
    publisher_sha256: str


def _source_manifests(base, pins, specs):
    sources, tiny_aliases = {}, set()
    for alias, pin in pins.items():
        _require(alias in specs, f"not a declared reviewed SFT alias: {alias}")
        path = (base / "data" / "sft" / alias).resolve(strict=True) / "manifest.json"
        with _alias_file(path) as file:
            raw = file.read()
        manifest = _load(raw)
        spec = specs[alias]
        _require(manifest["spec"] == spec and manifest["fingerprint"] == pin,
                 f"reviewed SFT manifest spec or fingerprint mismatch: {alias}")
        declaration = _catalog_declaration("sft", alias, spec, manifest.get("inputs"))
        _require(declaration["status"] == "passed", f"invalid reviewed catalog source declaration: {alias}")
        registry = spec["registry"]
        if registry == "tinygsm":
            tiny_aliases.add(alias)
        sources[alias] = {"registry": registry, "manifest_sha256": sha256(raw).hexdigest(),
                          "outputs": {item["file"]: item["content_sha256"] for item in manifest["outputs"]}}
    _require(tiny_aliases, "explicit roster declares no reviewed TinyGSM source")
    return sources, tiny_aliases


def _read_native(base, mixture, roster, roster_pin):
    # The trainer's native roster API resolves its cache through NANOCHAT_BASE_DIR.
    saved_base = os.environ.get("NANOCHAT_BASE_DIR")
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    try:
        return build_sft_roster(mixture, path=roster, expected_sha256=roster_pin)[:2]
    finally:
        if saved_base is None:
            del os.environ["NANOCHAT_BASE_DIR"]
        else:
            os.environ["NANOCHAT_BASE_DIR"] = saved_base


def _shifted_interval(tokenizer, doc, start, end, x, y, bos):
    ids, mask = tokenizer.render_conversation(doc, max_tokens=None)
    seq_len = len(y)
    _require(0 <= start < end <= seq_len + 1 and len(ids) == len(mask) == end - start,
             "terminal original render does not match its complete native placement")
    first = mask.index(1) if 1 in mask else 0
    _require(first > 0 and all(mask[first:]) and not any(mask[:first]) and ids[0] == bos,
             "terminal TinyGSM original must have a contiguous assistant-only target suffix")
    begin, stop = start + first - 1, end - 1
    input_end = min(end, seq_len)
    _require(np.array_equal(x[start:input_end], ids[:input_end - start])
             and not np.any(x[end:] != bos)
             and not np.any(y[max(0, start - 1):begin] != -1)
             and np.array_equal(y[begin:stop], ids[first:])
             and not np.any(y[stop:] != -1),
             "full rendered original disagrees with native inputs, shifted labels or terminal padding")
    return begin, stop


def _replay(dataset, tokenizer, rows, tiny_aliases, guards, layout):
    batches, originals, funnel = [], {}, Counter()
    original_targets = removed_targets = 0
    digests = set()
    bos = tokenizer.get_bos_token_id()
    for rank in range(layout.world_size):
        state = SFTPackingState()
        terminals = [None] * layout.microbatch

        def stage_span(index, row, start, end, truncated):
            if _EARLY < update < _HORIZON:
                # Even an unscored later original makes the previous one nonterminal.
                terminals[row] = (index, start, end, truncated) if rows[index][0] in tiny_aliases else None

        def stage_batch(_inputs, _targets, *, mask):
            nonlocal denominator
            denominator = int(np.count_nonzero(mask))

        stream = sft_data_generator_bos_bestfit(
            "train", dataset, tokenizer, seq_len=layout.seq_len, microbatch=layout.microbatch,
            rank=rank, world_size=layout.world_size, accumulation=layout.accumulation,
            num_iterations=layout.num_iterations, device="cpu", state=state, finite=True,
            stage_span=stage_span, stage_batch=stage_batch,
        )
        with closing(stream):
            for update in range(1, layout.num_iterations + 1):
                for micro in range(layout.accumulation):
                    denominator = 0
                    batch = next(stream, None)
                    if batch is None:
                        require_exact_endpoint(update - 1, layout.num_iterations,
                                               f" (rank {rank} has {micro} of {layout.accumulation} required microbatches)")
                    _require(state.current_epoch == 1, "terminal weights require the finite first SFT epoch")
                    _require(denominator > 0, f"no supervised targets at update {update}, rank {rank}, micro {micro}")
                    original_targets += denominator
                    if not _EARLY < update < _HORIZON:
                        continue
                    inputs, targets = batch
                    occurrences = []
                    for row, span in enumerate(terminals):
                        terminals[row] = None
                        if span is None:
                            continue
                        index, start, end, truncated = span
                        if truncated:
                            funnel["truncated"] += 1
                            continue
                        doc = dataset[index]
                        material = _tiny_material(doc)
                        if material is None:
                            funnel["noncanonical"] += 1
                            continue
                        alias, ordinal, key = rows[index]
                        question, response = material
                        exact, family = _prompt_marks(question)
                        if reason := _protection_reason(key, exact, family, guards):
                            funnel[reason] += 1
                            continue
                        rule = paid_domain_contradiction(question, response)
                        if rule not in _RULES:
                            funnel["no_reviewed_contradiction"] += 1
                            continue
                        _require(index % layout.world_size == rank, "native packer reported an occurrence on the wrong rank")
                        begin, stop = _shifted_interval(tokenizer, doc, start, end, inputs.numpy()[row],
                                                        targets.numpy()[row], bos)
                        removed = stop - begin
                        occurrences.append(dict(index=index, alias=alias, ordinal=ordinal, key=key, row=row,
                                                begin=begin, end=stop, removed=removed, rule=rule))
                        originals[(alias, ordinal, key)] = doc
                        removed_targets += removed
                        funnel["selected"] += 1
                    if occurrences:
                        _require(denominator == np.count_nonzero(targets.numpy() >= 0)
                                 and sum(occurrence["removed"] for occurrence in occurrences) <= denominator,
                                 "native shifted labels disagree with the original microbatch denominator")
                        digest = batch_sha256(inputs, targets)
                        _require(digest not in digests, "duplicate selected native SFT batch digest")
                        digests.add(digest)
                        batches.append(dict(rank=rank, update=update, micro=micro, row_batch_sha256=digest,
                                            original_targets=denominator, occurrences=occurrences))
    return batches, originals, funnel, original_targets, removed_targets


def _publisher_evidence(proof_inputs, originals, batches, guards):
    path, pin = proof_inputs.publisher_train, proof_inputs.publisher_sha256
    if not originals:
        # A no-op still needs the immutable proof inputs to be present and match.
        with _stable_file(path) as stream:
            digest = sha256()
            while block := stream.read(1 << 20):
                digest.update(block)
            _require(digest.hexdigest() == pin, "official TinyGSM train shard SHA-256 mismatch")
        return []
    joined = _publisher_join(path, pin, originals)
    proof = []
    for batch in batches:
        for o in batch["occurrences"]:
            locator = (o["alias"], o["ordinal"], o["key"])
            ordinal, raw_question = joined[locator]
            exact, family = _prompt_marks(raw_question)
            _require(_protection_reason(o["key"], exact, family, guards) is None,
                     "publisher original overlaps held or protected inventory")
            proof.append(dict(index=o["index"], publisher_train_ordinal=ordinal, rule=o["rule"]))
    return proof


def _reviewed_held_sources(held_sources):
    sources = tuple(held_sources)
    _require(len(sources) == len(_REVIEWED_PROTECTION_PINS)
             and {label: pin for label, _, pin in sources} == _REVIEWED_PROTECTION_PINS,
             "require every independently pinned full reviewed protection layout")
    for label, path, pin in sources:
        value = _load(_checked_bytes(path, pin, f"reviewed protection layout {label}"))
        _require(isinstance(value, dict) and value.keys() == _FITTED_LAYOUT_FIELDS and value["layout"] == label
                 and all(isinstance(value[field], list) and value[field]
                         for field in ("rows", "locked", "native_and_optional_families")),
                 f"expected full reviewed protection inventory: {label}")
    return sources


def _compile(base, mixture, roster, roster_pin, held_sources, layout, proof_inputs):
    base = Path(base).resolve(strict=True)
    held_sources = _reviewed_held_sources(held_sources)
    config_raw = (_CONFIG / "reviewed_sft.json").read_bytes()
    pins, rows = _read_roster(roster, roster_pin)
    _require(len(set(pins.values())) == len(pins), "duplicate reviewed SFT source fingerprints")
    manifests, tiny_aliases = _source_manifests(base, pins, _load(config_raw)["sft"])
    dataset, validation = _read_native(base, mixture, roster, roster_pin)
    _require(dataset.source_fingerprints == pins and len(dataset) == len(rows) >= layout.world_size,
             "native first-epoch roster does not match the explicit pinned order or ranks")
    match_validation(dataset, validation, world_size=layout.world_size)
    encoding = _checked_bytes(base / "tokenizer" / "tokenizer.pkl", proof_inputs.tokenizer_sha256, "native tokenizer")
    tokenizer = RustBPETokenizer(pickle.loads(encoding), "<|bos|>")
    guards, protection = _protection(held_sources, validation, rows)
    batches, originals, funnel, original, removed = _replay(dataset, tokenizer, rows, tiny_aliases, guards, layout)
    evidence = _publisher_evidence(proof_inputs, originals, batches, guards)
    binding = dict(roster_sha256=roster_pin, source_fingerprints=pins, tokenizer_sha256=proof_inputs.tokenizer_sha256,
                   layout=asdict(layout))
    receipt = _json({
        **binding,
        "schema": "sft-terminal-weight-proof-v1",
        "decision": "terminal_weights" if batches else "no_eligible_terminal_occurrence",
        "reviewed_config_sha256": sha256(config_raw).hexdigest(),
        "source_lock_sha256": proof_inputs.lock_sha256,
        "source_manifests": manifests,
        "publisher": {"registry": "tinygsm", "role": "train", "sha256": proof_inputs.publisher_sha256,
                      "proofs": evidence},
        "protection": protection,
        "funnel": dict(funnel),
        "batches_sha256": sha256(_json(batches)).hexdigest(),
        "batch_counts": [dict(rank=b["rank"], update=b["update"], micro=b["micro"],
                              original_scored_targets=b["original_targets"],
                              effective_scored_targets=b["original_targets"] - sum(o["removed"] for o in b["occurrences"]))
                         for b in batches],
        "scored_targets": {"original": original, "effective": original - removed, "removed": removed},
        "unchanged": {"train_inputs_and_packing": True, "surviving_causal_contexts": True,
                      "surviving_direct_coefficients": True, "denominator": "original_rank_local_microbatch"},
    })
    plan = _json({**binding, "schema": _SCHEMA, "proof_sha256": sha256(receipt).hexdigest(),
                  "batches": batches}) if batches else None
    return plan, receipt


def build(base, mixture, roster, roster_pin, held_sources, layout):
    """Return (activating plan bytes or None, proof receipt bytes); do not publish files."""
    lock = _load(_checked_bytes(_CONFIG / "focused.lock.json", SEAL_SHA256, "official source lock"))
    raw, = lock["raw_inputs"]["sft"]["tinygsm"]["train"]
    proof_inputs = _ProofInputs(SEAL_SHA256, lock["tokenizer_sha256"],
                                Path(base) / "task_data" / "TinyGSM--TinyGSM" / raw["file"], raw["sha256"])
    return _compile(base, mixture, roster, roster_pin, held_sources, layout, proof_inputs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_roster_arguments(parser)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--held", nargs=3, action="append", required=True, metavar=("LAYOUT", "PATH", "SHA256"),
                        help="one label/path/digest per independently pinned full reviewed protection layout")
    parser.add_argument("--max-seq-len", required=True, type=int)
    parser.add_argument("--device-batch-size", required=True, type=int)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--world-size", required=True, type=int)
    parser.add_argument("--out-plan", required=True, type=Path)
    parser.add_argument("--out-receipt", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        roster = sft_roster_options(args)
        _require(roster is not None, "--sft-roster and --sft-roster-sha256 are required")
        paths = args.out_plan, args.out_receipt
        _require(paths[0].resolve() != paths[1].resolve()
                 and not any(p.exists() or p.is_symlink() for p in paths), "plan and receipt must be distinct new paths")
        _require(all(p.parent.is_dir() for p in paths), "plan and receipt directories must already exist")
        layout = _Layout(args.max_seq_len, args.device_batch_size, args.batch_size, args.world_size)
        plan, receipt = build(args.base_dir, args.mixture, roster["path"], roster["expected_sha256"], args.held, layout)
        _new_private_file(args.out_receipt, receipt)
        if plan is not None:
            _new_private_file(args.out_plan, plan)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(_json({"plan_sha256": None if plan is None else sha256(plan).hexdigest(),
                 "proof_sha256": sha256(receipt).hexdigest()}).decode(), end="")


if __name__ == "__main__":
    main()
