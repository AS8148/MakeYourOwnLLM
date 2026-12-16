"""Audit the training data that `scripts.prepare_data` built under `$NANOCHAT_BASE_DIR/data`.

For every source of a build config the audit checks the manifest (fields, counts, output hashes
and data fingerprint), reads every built record once and measures:

- exact and whitespace-normalized overlap between the train and validation records of a stage;
- hits of the official n-gram contamination check against the released validation questions;
- for SFT sources, how many assistant targets (answers, code, tool calls) fit in the context;
- for pretraining sources, a replay of the first batches of the official best-fit loader, which
  shows how many fetched tokens reach the model and how many are cropped.

It only reads: nothing is rebuilt or edited. The replay covers the best-fit loader; the delivered
recipe trains with the lossless loader (`PT_PACKING=lossless` in `runs/experiment.sh`), which this
audit does not replay. The report is a JSON object (stdout or `--output`).

Called by `scripts/data_audit/__main__.py`:
    python -m scripts.data_audit built --config configs/data/final_sft_stageC.json \
        --sources final_gsm8k,final_mbpp --output results/audit-built.json
"""

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import sqlite3
import sys
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.datapipe import (
    NGRAM,
    NGRAM_SHORT,
    PIPELINE_VERSION,
    doc_key,
    doc_text,
    sha256_file,
    suite_signature,
)
from scripts import prepare_data
from scripts.decontaminate import build_index, doc_hits
from tasks.eval_suite import load_suite

SUITE_DIR = Path(__file__).resolve().parents[2] / "data" / "val"
COUNT_FIELDS = ("raw", "empty", "filtered", "duplicates", "contaminated", "train", "val")
TRAINING_BATCHES = 8
ROWS_PER_BATCH = 4
CURRICULUM_VOCAB_SIZE = 32768
IDENTITY_BATCH_SIZE = 128
DECONTAM_BATCH_SIZE = 128
_WORKER_SUITE_INDEX = None
FENCE = re.compile(rb"^[ \t]*(`{3,}|~{3,})([^\r\n]*)")
BARE_CODE = re.compile(
    rb"^[ \t]*(?:async[ \t]+def\b|def\b|class\b|import\b|from[ \t]+\S+[ \t]+import\b)", re.MULTILINE
)
MARKED_ANSWER = re.compile(rb"####\s*[^\n]+|answer is[: \t]+[^\n]+|\\boxed\{[^}]+\}", re.IGNORECASE)
READ_ERRORS = (OSError, ValueError, TypeError, KeyError, pa.ArrowException)


def _not_observed(reason):
    """Return the report entry of a measurement that could not be made."""
    return {"status": "not_observed", "reason": reason}


def _integer(value):
    """True for a non-negative int (not a bool)."""
    return type(value) is int and value >= 0


def _hash_string(value):
    """True for a 64-character lowercase hex SHA-256 digest."""
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _fingerprint(spec, version, outputs):
    """Recompute the data fingerprint the way `nanochat.datapipe` writes it."""
    payload = {"spec": spec, "version": version, "outputs": list(outputs.items())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _files(root, kind):
    """Return the built output files of one source, per split (parquet shards or one JSONL)."""
    if kind == "pretrain":
        return {split: sorted((root / split).glob("*.parquet")) for split in ("val", "train")}
    return {
        split: [p] if (p := root / f"{split}.jsonl").is_file() else [] for split in ("val", "train")
    }


def _catalog_declaration(kind, name, spec, inputs):
    """Check declarations without fetching raw data or trusting a URL as evidence of membership."""
    try:
        if not isinstance(spec, dict):
            raise ValueError("manifest spec is not an object")  # noqa: TRY004
        prepare_data.check_catalog(kind, name, spec)
        if kind != "pretrain":
            parts, _ = prepare_data.sft_parts(
                name, spec
            )  # constructs reader closures, not datasets
            if inputs != [info for info, _ in parts]:
                raise ValueError(
                    "input does not match the official conversation catalog declaration"
                )
        else:
            if not isinstance(inputs, list) or not inputs:
                raise ValueError("pretraining input list must be nonempty")
            catalog = prepare_data.SOURCES[spec["registry"]]
            repo = catalog["repo"].split("/")
            expected_split = [catalog["config"], catalog["split"]]
            shards = set()
            cap = int(spec.get("num_shards", -1))
            if cap > 0 and len(inputs) > cap:
                raise ValueError("more input shards than requested by config")
            for part in inputs:
                if (
                    not isinstance(part, dict)
                    or not isinstance(part.get("url"), str)
                    or "sha256" not in part
                ):
                    raise ValueError("invalid pretraining input entry")
                if part["sha256"] is not None and not _hash_string(part["sha256"]):
                    raise ValueError("invalid declared raw input hash")
                url = urlsplit(part["url"])
                path = [unquote(seg) for seg in url.path.removeprefix("/").split("/")]
                api = (
                    len(path) == 8
                    and path[:5] == ["api", "datasets", *repo, "parquet"]
                    and path[5:7] == expected_split
                    and re.fullmatch(r"[0-9]+\.parquet", path[7])
                )
                resolved = (
                    len(path) >= 8
                    and path[:4] == ["datasets", *repo, "resolve"]
                    and path[4] not in {"", ".", ".."}
                    and path[5:7] == expected_split
                    and all(
                        seg not in {"", ".", ".."} and "/" not in seg and "\\" not in seg
                        for seg in path[7:]
                    )
                    and path[-1].endswith(".parquet")
                )
                shard = tuple(path)
                if (
                    url.scheme != "https"
                    or url.netloc != "huggingface.co"
                    or url.query
                    or url.fragment
                    or not (api or resolved)
                    or shard in shards
                ):
                    raise ValueError(
                        "input URL is duplicate or not a catalog repo/config/split parquet "
                        "declaration"
                    )
                shards.add(shard)
    except (AssertionError, KeyError, TypeError, ValueError) as exc:
        return {"status": "failed", "reason": str(exc)}
    return {"status": "passed", "declared_parts": len(inputs)}


def _required_conversation_val(spec, survivors):
    """Number of validation rows `prepare_data` must have written for this SFT source."""
    if survivors <= 20:
        return 0
    return min(500, max(1, int(float(spec.get("val_fraction", 0.05)) * survivors)))


def _manifest(root, kind, name, spec, suite_sig, files, errors):
    """Read a source manifest and check its fields, counts and file hashes against the config."""
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        errors.append(f"{root}: manifest unavailable: {exc}")
        return None, {}, {}
    if not isinstance(manifest, dict):
        errors.append(f"{root}: manifest is not an object")
        return None, {}, {}

    def require(condition, message):
        if not condition:
            errors.append(f"{root}: {message}")

    require(
        (manifest.get("name"), manifest.get("kind")) == (name, kind),
        "manifest source identity mismatch",
    )
    require(
        manifest.get("pipeline_version") == PIPELINE_VERSION, "manifest pipeline version mismatch"
    )
    require(manifest.get("spec") == spec, "manifest spec differs from requested build config")
    require(
        isinstance(manifest.get("built_at"), str) and bool(manifest["built_at"]),
        "missing manifest build timestamp",
    )
    data_flops = manifest.get("data_flops")
    require(
        type(data_flops) in (int, float)
        and math.isfinite(data_flops)
        and data_flops == float(spec.get("data_flops", 0)),
        "manifest data_flops mismatch",
    )
    counts = manifest.get("counts")
    expected_counts = {}
    if isinstance(counts, dict) and all(_integer(counts.get(key)) for key in COUNT_FIELDS):
        require(
            counts["train"] > 0 and sum(counts[key] for key in COUNT_FIELDS[1:]) <= counts["raw"],
            "manifest counts do not reconcile",
        )
        # Conversation holdouts use survivors *before* max_docs caps training.
        survivors = counts["raw"] - sum(counts[key] for key in COUNT_FIELDS[1:-2])
        cap = int(spec.get("max_docs", -1))
        expected_val = counts["val"]
        if kind != "pretrain" and survivors >= 0:
            expected_val = _required_conversation_val(spec, survivors)
            require(
                counts["val"] == expected_val,
                f"manifest holdout count {counts['val']} differs from required {expected_val}",
            )
            expected_counts["val"] = expected_val
        available_train = survivors - expected_val
        expected_train = min(cap, available_train) if cap > 0 else available_train
        require(
            counts["train"] == expected_train,
            f"manifest train count {counts['train']} differs from required {expected_train}",
        )
        expected_counts["train"] = expected_train
    else:
        errors.append(f"{root}: invalid manifest counts")
    require(_integer(manifest.get("train_chars")), "invalid manifest train_chars")
    decont = manifest.get("decontamination")
    if isinstance(decont, dict):
        require(
            (decont.get("ngram"), decont.get("ngram_short")) == (NGRAM, NGRAM_SHORT),
            "manifest decontamination thresholds differ from official thresholds",
        )
        require(
            isinstance(counts, dict)
            and _integer(decont.get("removed"))
            and decont["removed"] == counts.get("contaminated"),
            "decontamination removal count mismatch",
        )
        sig = decont.get("suites")
        if suite_sig is not None:
            require(
                isinstance(sig, list) and all(entry in sig for entry in suite_sig),
                "manifest suite signatures do not include the current released validation suite",
            )
    else:
        errors.append(f"{root}: invalid manifest decontamination section")

    declared = {}
    outputs = manifest.get("outputs")
    if isinstance(outputs, list):
        for output in outputs:
            if not isinstance(output, dict):
                break
            file = output.get("file")
            valid = isinstance(file, str) and (
                re.fullmatch(r"(?:train/part_[0-9]{5,}|val/part_00000)\.parquet", file)
                if kind == "pretrain"
                else file in {"train.jsonl", "val.jsonl"}
            )
            if (
                not valid
                or file in declared
                or not _integer(output.get("bytes"))
                or not _hash_string(output.get("content_sha256"))
            ):
                break
            declared[file] = output
        require(
            len(outputs) == len(declared) and bool(declared),
            "invalid or duplicate manifest output entries",
        )
        require(
            list(declared) == sorted(declared), "manifest outputs are not in official sorted order"
        )
    else:
        errors.append(f"{root}: invalid manifest outputs")

    actual = {p.relative_to(root).as_posix() for paths in files.values() for p in paths}
    missing, extra = sorted(declared.keys() - actual), sorted(actual - declared.keys())
    require(not missing, f"{len(missing)} missing manifest outputs; first: {missing[:5]}")
    require(not extra, f"{len(extra)} unmanifested loader-visible outputs; first: {extra[:5]}")
    require(bool(files["train"]), "no training output files")
    require(
        _hash_string(manifest.get("fingerprint"))
        and manifest["fingerprint"]
        == _fingerprint(
            manifest.get("spec"),
            manifest.get("pipeline_version"),
            {file: o["content_sha256"] for file, o in declared.items()},
        ),
        "fingerprint disagrees with declared output digests",
    )
    return manifest, declared, expected_counts


def _records(path, digest):
    """Yield the official logical hash inputs and decode one record at a time."""
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as parquet:
            if "text" not in parquet.schema_arrow.names:
                raise ValueError("parquet output has no text column")
            for batch in parquet.iter_batches(columns=["text"], batch_size=1024):
                for text in batch.column(0).to_pylist():
                    if not isinstance(text, str):
                        raise ValueError(  # noqa: TRY004
                            "parquet text column contains a non-string record"
                        )
                    digest.update(text.encode("utf-8"))
                    digest.update(b"\x00")
                    yield text, None
    else:
        with path.open("rb") as file:
            for line in file:
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    doc = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeError) as exc:
                    yield None, str(exc)
                else:
                    yield doc, None


def _fenced_end(text):
    """Last fenced block's end byte (including a closing fence when present)."""
    if b"```" not in text and b"~~~" not in text:
        return 0
    opening, offset, last_end = None, 0, 0
    for line in text.splitlines(keepends=True):
        match = FENCE.match(line)
        if match:
            run, trailing = match.groups()
            if opening is None:
                opening = run
            elif run[0] == opening[0] and len(run) >= len(opening) and not trailing.strip():
                last_end = offset + match.end(1)
                opening = None
        offset += len(line)
    return len(text.rstrip()) if opening is not None else last_end


class _SFTMetrics:
    """Counters of what the official SFT rendering keeps of each built conversation."""

    def __init__(self, tokenizer, max_seq_len, registry):
        """Prepare the counters and the special token ids used to measure SFT rows."""
        self.tokenizer = tokenizer
        self.limit = max_seq_len + 1
        self.registry = registry
        self.start_code = tokenizer.encode_special("<|python_start|>")
        self.end_code = tokenizer.encode_special("<|python_end|>")
        self.end_answer = tokenizer.encode_special("<|assistant_end|>")
        self.special = {tokenizer.encode_special(token) for token in tokenizer.get_special_tokens()}
        self.counts = Counter(
            dict.fromkeys(
                (
                    "records_rendered",
                    "loss_bearing_targets",
                    "assistant_payload_targets",
                    "assistant_end_targets",
                    "tool_delimiter_targets",
                    "records_without_loss_targets",
                    "records_without_payload_targets",
                    "records_truncated",
                    "loss_bearing_targets_truncated",
                    "records_with_answer_payload_truncated",
                    "records_with_all_answer_payload_truncated",
                    "records_with_assistant_end_truncated",
                    "records_with_marked_answer",
                    "records_with_marked_answer_truncated",
                    "records_with_identified_code",
                    "records_with_identified_code_truncated",
                ),
                0,
            )
        )

    def add(self, doc):
        """Render one conversation and count its supervised, truncated and code targets."""
        # Official SFT packs whole rendered prefixes and then uses mask[1:] for Y.
        # The only position a row shift drops at start is BOS, which is never supervised.
        ids, mask = self.tokenizer.render_conversation(doc, max_tokens=sys.maxsize)
        limit = min(len(ids), self.limit)
        c = self.counts
        c["records_rendered"] += 1
        supervised = sum(mask[1:limit])
        c["loss_bearing_targets"] += supervised
        c["records_without_loss_targets"] += supervised == 0
        c["records_truncated"] += limit < len(ids)
        c["loss_bearing_targets_truncated"] += sum(mask[limit:])
        payload = lost_payload = end_count = end_lost = tools = 0
        marked = marked_lost = code = code_lost = in_tool = False
        i = 1
        while i < len(ids):
            if not mask[i]:
                i += 1
                continue
            token = ids[i]
            if token in self.special:
                if token == self.end_answer:
                    end_count += i < limit
                    end_lost += i >= limit
                if token in (self.start_code, self.end_code):
                    tools += i < limit
                    code = True
                    code_lost |= i >= limit
                    in_tool = token == self.start_code
                i += 1
                continue
            start = i
            while i < len(ids) and mask[i] and ids[i] not in self.special:
                i += 1
            kept = max(0, min(i, limit) - start)
            payload += kept
            lost_payload += i - start - kept
            if in_tool:
                # the structured code delimiters already establish code presence and truncation
                continue
            text = self.tokenizer.enc.decode_bytes(ids[start:i])
            byte_limit = (
                len(text)
                if i <= limit
                else len(self.tokenizer.enc.decode_bytes(ids[start : start + kept]))
            )
            for match in MARKED_ANSWER.finditer(text):
                marked = True
                marked_lost |= match.end() > byte_limit
            fence_end = _fenced_end(text)
            if fence_end:
                code = True
                code_lost |= fence_end > byte_limit
            elif self.registry in {"mbpp", "tinygsm", "magicoder"} and BARE_CODE.search(text):
                code = True
                code_lost |= len(text.rstrip()) > byte_limit
        c["assistant_payload_targets"] += payload
        c["assistant_end_targets"] += end_count
        c["tool_delimiter_targets"] += tools
        c["records_without_payload_targets"] += payload == 0
        c["records_with_answer_payload_truncated"] += lost_payload > 0
        c["records_with_all_answer_payload_truncated"] += lost_payload > 0 and payload == 0
        c["records_with_assistant_end_truncated"] += end_lost > 0
        c["records_with_marked_answer"] += marked
        c["records_with_marked_answer_truncated"] += marked_lost
        c["records_with_identified_code"] += code
        c["records_with_identified_code_truncated"] += code_lost


def _exact_key(doc):
    """SHA-256 of a pretraining text or of the canonical JSON of SFT messages."""
    text = doc if isinstance(doc, str) else json.dumps(doc["messages"], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).digest()


def _conditioning_keys(doc):
    """Hash each prior message sequence without including that target's assistant response."""
    messages = doc["messages"]
    last_target = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "assistant"), -1
    )
    prefix = hashlib.sha256()
    contexts = []
    for i in range(last_target + 1):
        message = messages[i]
        role = message["role"]
        if role == "assistant":
            contexts.append((i + 1, prefix.digest()))
        if i == last_target:
            break
        content = message["content"]
        if isinstance(content, list):
            content = [(part["type"], part["text"]) for part in content]
        data = json.dumps((role, content)).encode("utf-8")
        prefix.update(len(data).to_bytes(8, "big"))
        prefix.update(data)
    return contexts


def _locator(name, path, ordinal):
    """Where a record is: source, file and one-based record number."""
    return {"source": name, "file": str(path), "record": ordinal}


def _identity_batch(db, root, kind, name, split, rows, has_heldout, summary, sample_limit):
    """Record exact and normalized keys of a batch of rows and count train/val overlaps."""
    scope = f"{kind}/{name}"
    db.execute("DELETE FROM pending")
    placeholders = ",".join(["(?,?,?,?)"] * len(rows))
    db.execute(
        f"INSERT INTO pending VALUES {placeholders}",
        tuple(
            value
            for i, (digest, file, ordinal, _, _) in enumerate(rows)
            for value in (i, digest, file, ordinal)
        ),
    )
    written = db.execute(
        "INSERT OR IGNORE INTO seen SELECT ?, digest, file, ordinal FROM pending ORDER BY pos",
        (scope,),
    ).rowcount
    duplicate_examples = summary["normalized_duplicate_examples"]
    duplicates = (
        ()
        if written == len(rows)
        else db.execute(
            "SELECT p.pos, s.file, s.ordinal FROM pending p CROSS JOIN seen s "
            "ON s.scope = ? AND s.digest = p.digest WHERE p.file != s.file OR p.ordinal != "
            "s.ordinal",
            (scope,),
        )
    )
    for pos, other_file, other_ordinal in duplicates:
        summary["per_source_normalized_duplicates"] += 1
        if len(duplicate_examples) < sample_limit:
            _, file, ordinal, _, _ = rows[pos]
            duplicate_examples.append(
                {
                    "duplicate": _locator(name, root / file, ordinal),
                    "first": _locator(name, root / other_file, other_ordinal),
                }
            )

    if split == "val":
        db.executemany(
            "INSERT OR IGNORE INTO heldout VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                (kind, mode, digest, name, str(root / file), ordinal, turn)
                for normalized, file, ordinal, doc, contexts in rows
                for mode, turn, digest in (
                    ("normalized", None, normalized),
                    ("exact", None, _exact_key(doc)),
                    *(("conditioning", turn, key) for turn, key in contexts),
                )
            ),
        )
        return
    if not has_heldout:
        return

    matches = {}
    for pos, source, file, ordinal in db.execute(
        "SELECT p.pos, h.source, h.file, h.ordinal FROM pending p CROSS JOIN heldout h "
        "ON h.kind = ? AND h.mode = 'normalized' AND h.digest = p.digest",
        (kind,),
    ):
        matches[pos] = {"normalized": _locator(source, file, ordinal)}
    if kind == "pretrain" and not matches:
        return

    db.execute("DELETE FROM probes")
    db.executemany(
        "INSERT INTO probes VALUES (?, ?, ?, ?)",
        ((pos, "exact", _exact_key(rows[pos][3]), None) for pos in matches),
    )
    db.executemany(
        "INSERT INTO probes VALUES (?, ?, ?, ?)",
        ((pos, "conditioning", key, turn) for pos, row in enumerate(rows) for turn, key in row[4]),
    )
    for pos, mode, source, file, ordinal, train_turn, val_turn in db.execute(
        "SELECT p.pos, p.mode, h.source, h.file, h.ordinal, p.turn, h.turn "
        "FROM probes p CROSS JOIN heldout h ON h.kind = ? AND h.mode = p.mode AND h.digest = "
        "p.digest",
        (kind,),
    ):
        match = _locator(source, file, ordinal)
        if mode == "conditioning":
            match.update(train_target_turn=train_turn, validation_target_turn=val_turn)
        matches.setdefault(pos, {}).setdefault(mode, match)

    for pos, matched in sorted(matches.items()):
        summary["exact_train_matches"] += "exact" in matched
        summary["official_normalized_train_matches"] += "normalized" in matched
        if summary["conditioning_train_matches"] is not None:
            summary["conditioning_train_matches"] += "conditioning" in matched
        examples = summary["overlap_examples"]
        if len(examples) < sample_limit:
            _, file, ordinal, _, _ = rows[pos]
            examples.append(
                {"train": _locator(name, root / file, ordinal), "validation_matches": matched}
            )


def _init_decontam_worker(index_path):
    """Load the released-suite n-gram index once in each worker process."""
    global _WORKER_SUITE_INDEX
    with index_path.open(encoding="utf-8") as index_file:
        _WORKER_SUITE_INDEX = json.load(index_file)


def _decontam_batch(texts):
    """Return the positions and suite item ids of the texts that hit the n-gram index."""
    return [
        (pos, sorted(hits)[:5])
        for pos, text in enumerate(texts)
        if (hits := doc_hits(text, _WORKER_SUITE_INDEX, NGRAM, NGRAM_SHORT))
    ]


def _scan(db, root, kind, name, registry, split, paths, declared, checks, args, errors, pool=None):
    """Read every record of one split of one source and fill its integrity and overlap metrics."""
    suite_index, tokenizer, tokenizer_reason, has_heldout = checks
    split_result = {
        "status": "observed" if paths else "not_observed",
        "files": len(paths),
        "records": 0 if paths else None,
        "valid_records": 0 if paths else None,
        "exact_train_matches": 0 if paths and split == "train" and has_heldout else None,
        "official_normalized_train_matches": 0
        if paths and split == "train" and has_heldout
        else None,
        "conditioning_train_matches": 0
        if kind != "pretrain" and paths and split == "train" and has_heldout
        else None,
        "conditioning_contexts_checked": 0
        if kind != "pretrain" and paths and (split == "val" or has_heldout)
        else None,
        "per_source_normalized_duplicates": 0 if paths else None,
        "normalized_duplicate_examples": [],
        "released_suite_hits": 0 if paths and suite_index is not None else None,
        "samples": [],
        "suite_hit_examples": [],
        "overlap_examples": [],
    }
    if not paths:
        split_result["reason"] = "no loader-visible files"
    rows = []
    records = valid_records = render_errors = bad_records = chars = 0
    mismatches, hashes = [], {}
    # Independent deterministic reservoir per source and split, in official file order.
    rng = random.Random(f"{args.seed}:{kind}:{name}:{split}")
    sft = (
        _SFTMetrics(tokenizer, args.max_seq_len, registry)
        if kind == "sft" and tokenizer is not None
        else None
    )
    pending = deque()
    texts, locators = [], []
    window = 2 * getattr(args, "scan_workers", 1)

    def record_hit(path, ordinal, item_ids):
        """Count one released-suite hit and keep its locator as an example."""
        split_result["released_suite_hits"] += 1
        examples = split_result["suite_hit_examples"]
        if len(examples) < args.sample_size:
            examples.append({**_locator(name, path, ordinal), "item_ids": item_ids})

    def batch_failed(locations, exc):
        """Mark the released-suite check of this split as partial after a worker error."""
        path, ordinal = locations[0]
        split_result["released_suite_status"] = "partial"
        split_result.setdefault(
            "released_suite_error",
            f"{path}:{ordinal}: released-suite batch failed: {type(exc).__name__}: {exc}",
        )

    def submit_batch():
        """Send the collected texts to the decontamination pool and start a new batch."""
        nonlocal texts, locators
        batch, locations = texts, locators
        texts, locators = [], []
        try:
            future = pool.submit(_decontam_batch, batch)
        except Exception as exc:  # noqa: BLE001
            batch_failed(locations, exc)
        else:
            pending.append((future, locations))

    def drain():
        """Wait for the oldest decontamination batch and record its hits."""
        future, locations = pending.popleft()
        try:
            hits = future.result()
        except Exception as exc:  # noqa: BLE001
            batch_failed(locations, exc)
            return
        for pos, item_ids in hits:
            path, ordinal = locations[pos]
            record_hit(path, ordinal, item_ids)

    for path in paths:
        file = path.relative_to(root).as_posix()
        digest = hashlib.sha256()
        try:
            size = path.stat().st_size
            for ordinal, (doc, invalid) in enumerate(_records(path, digest), start=1):
                records += 1
                try:
                    if invalid is not None or not isinstance(
                        doc, str if kind == "pretrain" else dict
                    ):
                        raise ValueError(invalid or "unexpected record type")
                    text = doc_text(doc)
                    if not text.strip():
                        raise ValueError("empty formatted record")
                    normalized = bytes.fromhex(doc_key(text))
                    contexts = (
                        _conditioning_keys(doc)
                        if kind != "pretrain" and (split == "val" or has_heldout)
                        else ()
                    )
                except (ValueError, TypeError, KeyError) as exc:
                    bad_records += 1
                    if bad_records <= 3:
                        errors.append(f"{path}:{ordinal}: invalid built record: {exc}")
                    continue
                valid_records += 1
                chars += len(text)
                if split_result["conditioning_contexts_checked"] is not None:
                    split_result["conditioning_contexts_checked"] += len(contexts)
                rows.append(
                    (
                        normalized,
                        file,
                        ordinal,
                        doc if split == "val" or has_heldout else None,
                        contexts,
                    )
                )
                if len(rows) == IDENTITY_BATCH_SIZE:
                    _identity_batch(
                        db,
                        root,
                        kind,
                        name,
                        split,
                        rows,
                        has_heldout,
                        split_result,
                        args.sample_size,
                    )
                    rows.clear()
                if pool is not None:
                    if "released_suite_error" not in split_result:
                        texts.append(text)
                        locators.append((path, ordinal))
                        if len(texts) == DECONTAM_BATCH_SIZE:
                            submit_batch()
                            if len(pending) == window:
                                drain()
                elif suite_index is not None:
                    hits = doc_hits(text, suite_index, NGRAM, NGRAM_SHORT)
                    if hits:
                        record_hit(path, ordinal, sorted(hits)[:5])
                if sft is not None:
                    try:
                        sft.add(doc)
                    except (AssertionError, IndexError, KeyError, TypeError, ValueError) as exc:
                        render_errors += 1
                        if render_errors <= 3:
                            errors.append(f"{path}:{ordinal}: official SFT rendering failed: {exc}")
                samples = split_result["samples"]
                index = (
                    valid_records - 1
                    if len(samples) < args.sample_size
                    else rng.randrange(valid_records)
                )
                if index < args.sample_size:
                    entry = {**_locator(name, path, ordinal), "text_excerpt": text[:500]}
                    if index == len(samples):
                        samples.append(entry)
                    else:
                        samples[index] = entry
        except READ_ERRORS as exc:
            mismatches.append(f"could not read {file}: {exc}")
            split_result["status"] = "partial"
            continue
        hashes[file] = digest.hexdigest()
        claim = declared.get(file)
        if claim is not None:
            if claim["bytes"] != size:
                mismatches.append(f"byte-size mismatch in {file}")
            if claim["content_sha256"] != hashes[file]:
                mismatches.append(f"content SHA-256 mismatch in {file}")
    if texts:
        submit_batch()
    while pending:
        drain()
    if rows:
        _identity_batch(
            db, root, kind, name, split, rows, has_heldout, split_result, args.sample_size
        )
    if split_result["per_source_normalized_duplicates"]:
        errors.append(
            f"{kind}/{name}/{split}: {split_result['per_source_normalized_duplicates']} "
            "duplicate records under the official per-source normalized key"
        )
    if bad_records or render_errors:
        split_result["status"] = "partial"
        errors.append(
            f"{kind}/{name}/{split}: {bad_records} invalid records and {render_errors} failed SFT "
            f"renders"
        )
    if mismatches:
        errors.append(
            f"{kind}/{name}/{split}: {len(mismatches)} output issues; first: {mismatches[:5]}"
        )
    if paths:
        split_result.update(records=records, valid_records=valid_records)
    if kind == "sft":
        if sft is not None and sft.counts["records_rendered"]:
            split_result["sft"] = {"status": split_result["status"], **sft.counts}
        else:
            split_result["sft"] = _not_observed(
                tokenizer_reason or "no valid conversations rendered"
            )
    return split_result, hashes, chars


def _requested_weights(request):
    """Read official CLI syntax without requiring manifests for out-of-scope sources."""
    if request.lstrip().startswith("{"):
        raw = json.loads(request)
    elif Path(request).is_file():
        raw = json.loads(Path(request).read_text(encoding="utf-8"))
        raw = raw.get("sources", raw)
    else:
        raw = {}
        for part in request.split(","):
            name, _, weight = part.strip().partition(":")
            raw[name] = float(weight) if weight else 1.0
    weights = {name: float(weight) for name, weight in raw.items() if float(weight) > 0}
    if not weights or not math.isfinite(sum(weights.values())):
        raise ValueError("mixture must have finite positive weights")
    return weights


@contextmanager
def _replaced_attribute(owner, name, value):
    """Set `owner.name` to `value` inside a `with` block and restore the original afterwards."""
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


@contextmanager
def _environment_variable(name, value):
    """Set one environment variable inside a `with` block and restore it afterwards."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _replay_packer(dataloader, tokenizer, split, mixture, seq_len):
    """Capture untouched official tokenization calls; replay placements and compare Y and X."""
    source_queue, fetched_batches, buffer = deque(), deque(), []
    packed_fields = (
        "fetched_docs",
        "fetched_tokens",
        "packed_docs",
        "packed_row_tokens",
        "model_input_tokens",
        "next_token_targets",
        "cropped_docs",
        "discarded_crop_tokens",
        "final_buffer_docs",
        "final_buffer_tokens",
    )
    stats = {name: Counter(dict.fromkeys(packed_fields, 0)) for name, _ in mixture}
    source_batches = dataloader._source_batches

    def traced_batches(name, *args, **kwargs):
        """Yield the official source batches while noting which source each came from."""
        for texts, state in source_batches(name, *args, **kwargs):
            source_queue.append(name)
            yield texts, state

    class RecordingTokenizer:
        """Tokenizer wrapper that records which source each tokenized batch came from."""

        def get_bos_token_id(self):
            return tokenizer.get_bos_token_id()

        def encode(self, texts, **kwargs):
            """Tokenize like the official tokenizer and keep the tokens for the replay."""
            tokens = tokenizer.encode(texts, **kwargs)
            fetched_batches.append((source_queue.popleft(), tokens))
            return tokens

    # The official validation loader renormalizes even when none of its sources is dropped.
    if split == "val":
        weight_sum = sum(weight for _, weight in mixture)
        replay_mixture = [(name, weight / weight_sum) for name, weight in mixture]
    else:
        replay_mixture = mixture

    bos = tokenizer.get_bos_token_id()
    capacity, buffer_size = seq_len + 1, 1000
    with (
        _replaced_attribute(dataloader, "_source_batches", traced_batches),
        closing(
            dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
                RecordingTokenizer(),
                ROWS_PER_BATCH,
                seq_len,
                split,
                mixture,
                device="cpu",
                buffer_size=buffer_size,
            )
        ) as loader,
    ):
        for batch_no in range(1, TRAINING_BATCHES + 1):
            inputs, targets, state = next(loader)
            if tuple(inputs.shape) != (ROWS_PER_BATCH, seq_len) or tuple(targets.shape) != (
                ROWS_PER_BATCH,
                seq_len,
            ):
                raise ValueError(f"batch {batch_no}: official tensors have unexpected shapes")
            for x, y in zip(inputs.tolist(), targets.tolist()):
                row = []
                while len(row) < capacity:
                    while len(buffer) < buffer_size:
                        if not fetched_batches:
                            raise ValueError(
                                f"batch {batch_no}: replay needs a refill not made by official "
                                f"loader"
                            )
                        name, token_lists = fetched_batches.popleft()
                        total = sum(c["fetched_tokens"] for c in stats.values())
                        chosen = max(
                            replay_mixture,
                            key=lambda pair: pair[1] * (total + 1)
                            - stats[pair[0]]["fetched_tokens"],
                        )[0]
                        if name != chosen:
                            raise ValueError(
                                f"batch {batch_no}: refill differs from official weighted scheduler"
                            )
                        for tokens in token_lists:
                            if not tokens or tokens[0] != bos:
                                raise ValueError(
                                    f"batch {batch_no}: tokenized document is missing BOS"
                                )
                            buffer.append((name, tokens))
                            stats[name]["fetched_docs"] += 1
                            stats[name]["fetched_tokens"] += len(tokens)
                    start = len(row)
                    remaining = capacity - start
                    best = shortest = 0
                    best_len, shortest_len = 0, len(buffer[0][1])
                    for i, (_, tokens) in enumerate(buffer):
                        length = len(tokens)
                        if best_len < length <= remaining:
                            best, best_len = i, length
                        if length < shortest_len:
                            shortest, shortest_len = i, length
                    name, tokens = buffer.pop(best if best_len else shortest)
                    take = min(len(tokens), remaining)
                    end = start + take
                    row.extend(tokens if take == len(tokens) else tokens[:take])
                    counts = stats[name]
                    counts["packed_docs"] += 1
                    counts["packed_row_tokens"] += take
                    counts["model_input_tokens"] += min(end, seq_len) - start
                    counts["next_token_targets"] += end - max(start, 1)
                    counts["cropped_docs"] += take < len(tokens)
                    counts["discarded_crop_tokens"] += len(tokens) - take
                if row[0] != bos or row[:-1] != x or row[1:] != y:
                    raise ValueError(
                        f"batch {batch_no}: replay disagrees with official BOS/next-token tensors"
                    )
            if (
                fetched_batches
                or source_queue
                or state["tokens"] != {name: c["fetched_tokens"] for name, c in stats.items()}
            ):
                raise ValueError(
                    f"batch {batch_no}: replay does not reconcile with official refills"
                )
    for name, tokens in buffer:
        stats[name]["final_buffer_docs"] += 1
        stats[name]["final_buffer_tokens"] += len(tokens)
    totals = Counter()
    for name, c in stats.items():
        if (
            c["fetched_docs"] != c["packed_docs"] + c["final_buffer_docs"]
            or c["fetched_tokens"]
            != c["packed_row_tokens"] + c["discarded_crop_tokens"] + c["final_buffer_tokens"]
        ):
            raise ValueError(
                f"{name}: fetched, packed, discarded and buffered tokens do not reconcile"
            )
        totals.update(c)
    targets_total = TRAINING_BATCHES * ROWS_PER_BATCH * seq_len
    if (
        totals["model_input_tokens"] != targets_total
        or totals["next_token_targets"] != targets_total
    ):
        raise ValueError(
            "realized target or input token count differs from batches × rows × sequence length"
        )
    return {
        "status": "observed",
        "batches": TRAINING_BATCHES,
        "rows_per_batch": ROWS_PER_BATCH,
        "context": seq_len,
        "row_capacity": capacity,
        "buffer_size": buffer_size,
        "tokenizer_batch_size": 128,
        "rank": 0,
        "world_size": 1,
        "device": "cpu",
        "resume": False,
        "verified_against": "every input/target tensor from official loader, in emitted order",
        "totals": dict(totals),
        "sources": {
            name: {
                **c,
                "requested_weight_after_split_filter": weight,
                "realized_target_share": c["next_token_targets"] / targets_total,
                "final_source_state": state["sources"][name],
            }
            for name, weight in replay_mixture
            for c in (stats[name],)
        },
    }


def _validate_pretrain_request(args, config, selected_sources, errors):
    """Parse `--pretrain-mixture` and check that every weighted source was built."""
    request = getattr(args, "pretrain_mixture", None)
    explicit = request is not None
    result = {
        "requested_mixture": request,
        "scope": "first batches from beginning of each split",
        "weight_basis": "requested official mixture"
        if explicit
        else "equal-weight diagnostic, not a candidate run",
    }
    try:
        requested = (
            _requested_weights(request) if explicit else dict.fromkeys(selected_sources, 1.0)
        )
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        errors.append(f"pretraining replay: invalid requested mixture: {exc}")
        return {**result, "status": "not_observed", "reason": "invalid mixture"}, None
    result["requested_sources"] = list(requested)
    invalid, excluded = {}, set()
    if explicit:
        for name in requested:
            if name not in config.get("pretrain", {}):
                other = [kind for kind in ("sft", "rl") if name in config.get(kind, {})]
                invalid[name] = (
                    f"configured only as {', '.join(other)}"
                    if other
                    else "not in the pretraining build config"
                )
                continue
            root = args.base_dir / "data" / name
            if not (root / "manifest.json").is_file() or not any(
                p.is_file() for p in (root / "train").glob("*.parquet")
            ):
                invalid[name] = "pretraining manifest or training output missing"
            elif name not in selected_sources:
                excluded.add(name)
    if excluded:
        result["excluded_source_evidence"] = (
            "manifest and training parquet present; contents and integrity not audited"
        )
    if invalid:
        errors.append(f"pretraining replay: invalid positive-weight sources: {invalid}")
        return {
            **result,
            "status": "not_observed",
            "reason": "requested mixture contains invalid sources",
            "invalid_sources": invalid,
            "built_sources_excluded_by_filter": sorted(excluded),
        }, None
    result["built_sources_excluded_by_filter"] = sorted(excluded)
    return result, requested


def _pretrain_replay(args, result, requested, sources, tokenizer, tokenizer_reason, errors):
    """Replay the official pretraining loader on each split and measure what it keeps."""
    result["splits"] = {}
    if tokenizer is not None and requested:
        from nanochat import dataloader
    for split in ("train", "val"):
        skipped, eligible = {}, {}
        for name, weight in requested.items():
            source = sources.get(name)
            if source is None:
                skipped[name] = (
                    "excluded by --sources; manifest and training parquet present but unaudited"
                )
            elif source["integrity_status"] != "passed":
                skipped[name] = "built artifact integrity did not pass"
            elif not source[split]["valid_records"]:
                skipped[name] = (
                    "empty parquet split (official loader sees the files, not the row count)"
                    if source[split]["files"]
                    else "no parquet split files"
                )
            else:
                eligible[name] = weight
        # Official validation skips absent files, but an empty parquet file would stall refills.
        matches_split_mixture = all(
            split == "val" and reason == "no parquet split files" for reason in skipped.values()
        )
        if not requested:
            report = _not_observed("no pretraining sources selected")
        elif tokenizer is None:
            report = _not_observed(tokenizer_reason)
        elif not eligible:
            report = _not_observed("no readable nonempty requested pretraining split")
        elif dataloader.get_dist_info() != (False, 0, 0, 1):
            report = _not_observed(
                "CPU replay requires a process without distributed rank settings"
            )
        else:
            total = sum((requested if matches_split_mixture else eligible).values())
            mixture = [(name, weight / total) for name, weight in eligible.items()]
            try:
                # The official loader finds the built parquet files through NANOCHAT_BASE_DIR
                with _environment_variable("NANOCHAT_BASE_DIR", str(args.base_dir)):
                    report = _replay_packer(dataloader, tokenizer, split, mixture, args.max_seq_len)
            except (AssertionError, OSError, ValueError, RuntimeError, pa.ArrowException) as exc:
                errors.append(f"pretraining replay/{split}: {exc}")
                report = _not_observed("official loader or replay verification failed")
        report.update(
            skipped_sources=skipped,
            covers_all_requested_sources=(not skipped and report["status"] == "observed"),
            matches_requested_split_mixture=report["status"] == "observed"
            and matches_split_mixture,
            realized_target_sources=[
                name for name, metrics in report["sources"].items() if metrics["next_token_targets"]
            ]
            if report["status"] == "observed"
            else None,
        )
        result["splits"][split] = report
    return result


def _load_released_suite(errors):
    """Load the released validation suite and build its decontamination index."""
    try:
        items = load_suite(SUITE_DIR)
        families = dict(Counter(item["family"] for item in items))
        if set(families) != {"math", "code"}:
            raise ValueError("released validation suite must include math and code")
        suite_sig = suite_signature([str(SUITE_DIR)])
        suite_index = build_index(items, NGRAM, NGRAM_SHORT)
        return (
            suite_sig,
            suite_index,
            {
                "status": "loaded",
                "path": str(SUITE_DIR),
                "items_by_family": families,
                "signatures": suite_sig,
                "ngram": NGRAM,
                "ngram_short": NGRAM_SHORT,
            },
        )
    except (OSError, AssertionError, ValueError, KeyError) as exc:
        errors.append(f"released validation suite unavailable: {exc}")
        return None, None, _not_observed(str(exc))


def _load_audit_tokenizer(tokenizer_path: Path):
    """Load the cached official tokenizer, or explain why token metrics are skipped."""
    reason = f"official tokenizer artifact missing at {tokenizer_path}"
    if not tokenizer_path.is_file():
        return None, reason, _not_observed(reason)
    try:
        from nanochat.tokenizer import RustBPETokenizer

        candidate = RustBPETokenizer.from_directory(str(tokenizer_path.parent))
        if candidate.get_vocab_size() != CURRICULUM_VOCAB_SIZE:
            raise ValueError(
                f"vocab {candidate.get_vocab_size()} does not match curriculum vocab "
                f"{CURRICULUM_VOCAB_SIZE}"
            )
        digest = sha256_file(tokenizer_path)
        info = {
            "status": "loaded",
            "path": str(tokenizer_path),
            "vocab_size": candidate.get_vocab_size(),
            "sha256": digest,
            "provenance": "curriculum-sized cache artifact; training history not embedded",
        }
        return candidate, None, info
    except (ImportError, OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        reason = f"official tokenizer could not be loaded: {exc}"
        return None, reason, _not_observed(reason)


def _collect_source_metadata(base_dir: Path, selected: dict, suite_sig, report: dict) -> dict:
    """Read the manifest, catalog declaration and files of every selected source."""
    metadata = {}
    for (kind, name), spec in selected.items():
        root = base_dir / "data" / name if kind == "pretrain" else base_dir / "data" / kind / name
        paths = _files(root, kind)
        source_errors = []
        manifest, declared, expected_counts = _manifest(
            root, kind, name, spec, suite_sig, paths, source_errors
        )
        catalog = (
            _catalog_declaration(kind, name, manifest.get("spec"), manifest.get("inputs"))
            if manifest is not None
            else _not_observed("manifest unavailable")
        )
        if catalog["status"] == "failed":
            source_errors.append(
                f"{kind}/{name}: manifest catalog declaration invalid: {catalog['reason']}"
            )
        summary = {
            "manifest_path": str(root / "manifest.json"),
            "registry": spec.get("registry"),
            "declared_counts": {key: manifest.get("counts", {}).get(key) for key in COUNT_FIELDS}
            if manifest and isinstance(manifest.get("counts"), dict)
            else None,
            "required_counts_from_declared_survivors": expected_counts,
            "declared_fingerprint": manifest.get("fingerprint") if manifest else None,
            "declared_output_files": len(declared),
            "catalog_input_declaration": catalog,
            "raw_revision_and_row_membership": _not_observed(
                "built outputs and manifest declarations do not independently verify raw inputs"
            ),
        }
        report["sources"].setdefault(kind, {})[name] = summary
        metadata[kind, name] = (root, paths, manifest, declared, source_errors, summary)
    return metadata


def _summarize_overlap_coverage(sources_by_kind: dict) -> dict:
    """Say, per stage, which sources the train/val overlap check covered."""
    coverage = {}
    for kind, sources in sources_by_kind.items():
        indexed = [name for name, source in sources.items() if source["val"]["valid_records"]]
        compared = [
            name for name, source in sources.items() if indexed and source["train"]["valid_records"]
        ]
        incomplete_val = [
            name for name, source in sources.items() if not source["val"]["coverage_complete"]
        ]
        incomplete_train = [
            name for name, source in sources.items() if not source["train"]["coverage_complete"]
        ]
        coverage[kind] = {
            "status": ("partial" if incomplete_val or incomplete_train else "observed")
            if compared
            else "not_observed",
            "validation_sources_indexed": indexed,
            "validation_sources_incomplete": incomplete_val,
            "training_sources_compared": compared,
            "training_sources_incomplete": incomplete_train,
        }
    return coverage


def audit(args: argparse.Namespace) -> dict:
    """Audit built pretraining and SFT parquet shards against manifests, context limits, and
    decontamination."""
    errors = []
    report = {
        "errors": errors,
        "sources": {},
        "scope": {
            "base_dir": str(args.base_dir),
            "config": str(args.config),
            "source_filter": args.sources,
            "seed": args.seed,
            "sample_size_per_source_split": args.sample_size,
            "context": args.max_seq_len,
        },
        "overlap_semantics": {
            "exact": "verbatim pretraining text or canonical SFT/RL messages across same-stage "
            "train and val; hard internal holdout leakage",
            "official_normalized": "equal whitespace-normalized flattened-text keys; "
            "normalized-only overlap across sources is diagnostic",
            "per_source_normalized_duplicates": "official build integrity error if any normalized "
            "key repeats within one source, across all splits "
            "and files",
            "conditioning": "diagnostic exact prior message sequence at any assistant target, "
            "preserving system and all previous turns but excluding that target "
            "response",
            "near_duplicate": "not measured; semantic, paraphrase and approximate overlap are out "
            "of scope",
            "official_contamination": "released validation prompts/questions using official "
            "normalized n-grams, on both built splits; not a "
            "hidden-test check",
            "locators": "one-based record ordinal within the output file (nonblank lines for "
            "JSONL)",
        },
        "sft_semantics": {
            "scope": "once per built conversation, before mixture repetition/subsampling; not "
            "training-run totals",
            "targets": "official render_conversation prefix of context + 1; next-token mask "
            "excludes initial BOS and all padding",
            "answer_payload": "supervised non-special assistant content; marked answer is a ####, "
            "answer is, or boxed span, not correctness",
            "code": "structured python tool calls (including delimiters), fenced assistant "
            "blocks, and heuristic bare code for code catalogs",
        },
    }
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(
            not isinstance(config.get(kind, {}), dict)
            or any(
                not isinstance(spec, dict) or Path(name).name != name or name in {"", ".", ".."}
                for name, spec in config.get(kind, {}).items()
            )
            for kind in ("pretrain", "sft", "rl")
        ):
            raise ValueError("expected build config sections mapping source names to specs")
    except (OSError, UnicodeError, ValueError) as exc:
        errors.append(f"configuration unavailable: {exc}")
        report["status"] = "not_observed"
        return report
    selected = {
        (kind, name): spec
        for kind in ("pretrain", "sft", "rl")
        for name, spec in config.get(kind, {}).items()
        if args.sources is None or name in args.sources
    }
    if not selected:
        errors.append("no sources in the requested built audit scope")
    unknown = sorted(set(args.sources or ()) - {name for _, name in selected})
    if unknown:
        errors.append(f"sources not in build config: {unknown}")
    pretrain_request, weights = _validate_pretrain_request(
        args,
        config,
        [name for kind, name in selected if kind == "pretrain"],
        errors,
    )
    if weights is None:
        report["pretrain_replay"] = pretrain_request
        report["status"] = "failed"
        return report

    suite_sig, suite_index, report["released_suite"] = _load_released_suite(errors)
    tokenizer, tokenizer_reason, report["tokenizer"] = _load_audit_tokenizer(
        args.base_dir / "tokenizer" / "tokenizer.pkl"
    )
    metadata = _collect_source_metadata(args.base_dir, selected, suite_sig, report)

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    workers = getattr(args, "scan_workers", 1)
    with ExitStack() as stack:
        temp = Path(
            stack.enter_context(TemporaryDirectory(prefix="built-audit-", dir=args.scratch_dir))
        )
        pool = None
        if (
            workers > 1
            and suite_index is not None
            and any(any(entry[1].values()) for entry in metadata.values())
        ):
            # Pass a path so the parent does not block writing the index into each launch pipe
            index_path = temp / "suite-index.json"
            with index_path.open("w", encoding="utf-8") as index_file:
                json.dump(suite_index, index_file, separators=(",", ":"))
            # Do not fork the scanning process after loading native libraries
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=get_context("forkserver" if sys.platform == "linux" else "spawn"),
                    initializer=_init_decontam_worker,
                    initargs=(index_path,),
                )
            )
        db = stack.enter_context(closing(sqlite3.connect(temp / "heldout.sqlite")))
        db.executescript("""
            PRAGMA journal_mode = OFF;
            PRAGMA temp_store = MEMORY;
            CREATE TABLE heldout (
                kind TEXT, mode TEXT, digest BLOB, source TEXT, file TEXT, ordinal INTEGER, turn INTEGER,
                PRIMARY KEY (kind, mode, digest)
            ) WITHOUT ROWID;
            CREATE TABLE seen (
                scope TEXT, digest BLOB, file TEXT, ordinal INTEGER, PRIMARY KEY (scope, digest)
            ) WITHOUT ROWID;
            CREATE TEMP TABLE pending (pos INTEGER PRIMARY KEY, digest BLOB, file TEXT, ordinal INTEGER);
            CREATE TEMP TABLE probes (pos INTEGER, mode TEXT, digest BLOB, turn INTEGER);
        """)
        heldout_kinds = set()
        for (kind, name), (
            root,
            paths,
            manifest,
            declared,
            source_errors,
            summary,
        ) in metadata.items():
            val, hashes, _ = _scan(
                db,
                root,
                kind,
                name,
                summary["registry"],
                "val",
                paths["val"],
                declared,
                (suite_index, tokenizer, tokenizer_reason, False),
                args,
                source_errors,
                pool,
            )
            summary["val"] = val
            metadata[kind, name] += (hashes,)
            if val["valid_records"]:
                heldout_kinds.add(kind)
        db.commit()
        for (kind, name), (
            root,
            paths,
            manifest,
            declared,
            source_errors,
            summary,
            hashes,
        ) in metadata.items():
            train, train_hashes, chars = _scan(
                db,
                root,
                kind,
                name,
                summary["registry"],
                "train",
                paths["train"],
                declared,
                (suite_index, tokenizer, tokenizer_reason, kind in heldout_kinds),
                args,
                source_errors,
                pool,
            )
            db.execute("DELETE FROM seen WHERE scope = ?", (f"{kind}/{name}",))
            db.commit()
            summary["train"] = train
            hashes.update(train_hashes)
            complete = bool(declared) and hashes.keys() == declared.keys()
            summary["observed_fingerprint"] = None
            summary["observed_train_chars"] = chars if train["records"] is not None else None
            summary["declared_train_chars"] = manifest.get("train_chars") if manifest else None
            if manifest:
                if complete:
                    computed = _fingerprint(
                        manifest.get("spec"),
                        manifest.get("pipeline_version"),
                        {file: hashes[file] for file in declared},
                    )
                    summary["observed_fingerprint"] = computed
                    if computed != manifest.get("fingerprint"):
                        source_errors.append(f"{kind}/{name}: observed output fingerprint mismatch")
                if chars != manifest.get("train_chars"):
                    source_errors.append(
                        f"{kind}/{name}: train character count mismatch, observed {chars}"
                    )
                for split in ("train", "val"):
                    observed = summary[split]["records"]
                    counts = summary["declared_counts"]
                    if (
                        counts is not None
                        and _integer(counts[split])
                        and counts[split] != (observed or 0)
                    ):
                        source_errors.append(
                            f"{kind}/{name}/{split}: declared {counts[split]} records, observed "
                            f"{observed or 0}"
                        )
            summary["output_hashes_observed"] = len(hashes)
            if train["exact_train_matches"]:
                source_errors.append(
                    f"{kind}/{name}: {train['exact_train_matches']} exact training records also in "
                    f"built validation"
                )
            train["normalized_only_train_matches"] = (
                train["official_normalized_train_matches"] - train["exact_train_matches"]
                if train["official_normalized_train_matches"] is not None
                else None
            )
            for split in ("train", "val"):
                data = summary[split]
                declared_count = (summary["declared_counts"] or {}).get(split)
                expected_count = summary["required_counts_from_declared_survivors"].get(
                    split, declared_count
                )
                observed_files = {p.relative_to(root).as_posix() for p in paths[split]}
                declared_files = {
                    file
                    for file in declared
                    if file.startswith(f"{split}/") or file == f"{split}.jsonl"
                }
                data["coverage_complete"] = (
                    _integer(declared_count)
                    and declared_count == expected_count == (data["valid_records"] or 0)
                    and observed_files == declared_files
                    and (
                        data["status"] == "observed"
                        or (split == "val" and declared_count == 0 and not observed_files)
                    )
                )
                if failure := data.get("released_suite_error"):
                    source_errors.append(failure)
                hits = data["released_suite_hits"]
                if hits:
                    source_errors.append(
                        f"{kind}/{name}/{split}: {hits} records flagged by official released-suite "
                        f"checker"
                    )
            summary["integrity_status"] = "failed" if source_errors else "passed"
            errors.extend(source_errors)

    report["train_val_overlap_coverage"] = _summarize_overlap_coverage(report["sources"])
    report["pretrain_replay"] = _pretrain_replay(
        args,
        pretrain_request,
        weights,
        report["sources"].get("pretrain", {}),
        tokenizer,
        tokenizer_reason,
        errors,
    )
    report["status"] = "failed" if errors else "completed"
    return report
