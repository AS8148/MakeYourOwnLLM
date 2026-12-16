"""Behaviour of the Qwen data selection on toy FineMath shards, without a model or a server.

The selection writes one queue of questions per candidate document (`qwen_prepack_cli`), Qwen
answers them elsewhere, and a selector turns the replies into an allowlist of doc_keys
(`qwen_finemath_prepack`). These tests check that both ends are deterministic: the queues are
byte-identical whatever the number of worker processes, and the same replies and seed give the
same allowlist, which holds only documents that Qwen judged good. The pages are hand-written.
"""

import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.datapipe import doc_key
from scripts.data_audit import qwen_prepack_cli as cli
from scripts.data_audit.qwen_finemath_complement_check import FINEMATH_COMPLEMENT_CHECK_SCHEMA
from scripts.data_audit.qwen_finemath_prepack import (
    FineMathCandidate,
    length_bucket,
    select_finemath_complement_prepack,
)

# Reply fields of a document Qwen judges correct and useful, and of one it does not.
GOOD_REPLY = {
    "status": "scored",
    "answers_asked_question": "na",
    "reasoning_valid": "valid",
    "educational_substance": "high",
}
BAD_REPLY = {
    "status": "scored",
    "answers_asked_question": "no",
    "reasoning_valid": "flawed",
    "educational_substance": "low",
}


def complement_page(index):
    """Return a clean FineMath page without a checked equation (the complement tier)."""
    return (
        f"# Lecture note {index}: linear maps\n"
        "A linear map T from a vector space V to a vector space W preserves sums and scalar "
        "multiples.\n"
        "Its kernel is the subspace of vectors sent to zero, and its image is the range of T.\n"
        f"By the rank-nullity theorem, for the map number {index}, the dimension of the kernel "
        "plus the dimension of the image equals the dimension of V.\n"
    )


def checked_page(index):
    """Return a clean FineMath page with an explained, exactly right equation (checked tier)."""
    books, price = 12 + index % 37, 7 + index // 37
    return (
        f"Worked example {index}: a class orders {books} workbooks at {price} dollars each. "
        f"Therefore we compute the cost: {books} * {price} = {books * price}. "
        "The final cost is checked step by step."
    )


def write_shards(directory, pages_per_shard):
    """Write one parquet shard per list of pages, with a `url` column, and return their paths."""
    directory.mkdir()
    paths = []
    for shard, pages in enumerate(pages_per_shard):
        urls = [f"https://host-{shard}-{i % 7}.edu/page/{i}" for i in range(len(pages))]
        path = directory / f"{shard:05d}.parquet"
        pq.write_table(pa.table({"text": pages, "url": urls}), path)
        paths.append(path)
    return paths


def emitted_files(manifest):
    """Return the bytes of every queue and metadata file listed in an emitter manifest."""
    entries = manifest.get("shards", []) + [manifest.get("pilot") or {}, manifest]
    paths = [entry[key] for entry in entries for key in ("path", "metadata_path") if key in entry]
    return [Path(path).read_bytes() for path in paths]


def test_checked_queue_is_identical_with_one_or_two_workers(tmp_path):
    first = [checked_page(i) for i in range(40)]
    # Repeated pages across shards are queued once.
    shards = [first, first[:20] + [checked_page(100 + i) for i in range(30)]]
    paths = write_shards(tmp_path / "shards", shards)
    runs = [
        cli.stream_emit_finemath_checked_queue(
            paths, tmp_path / f"workers_{workers}", exact_bpe=False, workers=workers
        )
        for workers in (1, 2)
    ]
    assert runs[0]["case_count"] == 70
    assert runs[0]["queue_sha256"] == runs[1]["queue_sha256"]
    assert emitted_files(runs[0]) == emitted_files(runs[1])


def test_complement_queues_are_identical_with_one_or_two_workers(tmp_path):
    shards = [[complement_page(1_000 * shard + i) for i in range(40)] for shard in range(3)]
    paths = write_shards(tmp_path / "shards", shards)
    runs = [
        cli.stream_emit_finemath_complement_queues(
            paths,
            tmp_path / f"workers_{workers}",
            n_draw=60,
            num_shards=2,
            pilot_n=6,
            seed=7,
            exact_bpe=False,
            workers=workers,
        )
        for workers in (1, 2)
    ]
    assert runs[0]["total_docs"] == 60
    assert runs[0]["metadata_sha256"] == runs[1]["metadata_sha256"]
    assert emitted_files(runs[0]) == emitted_files(runs[1])


def toy_candidates_and_replies():
    """Return 1,200 complement candidates of four lengths and a fixed mix of Qwen replies."""
    rng = random.Random(2029)
    candidates, replies = [], {}
    for i in range(1_200):
        tokens = 350 if i < 360 else 950 if i < 840 else 2_200 if i < 1_100 else 5_000
        page = complement_page(i)
        doc_id = f"page_{i:04d}"
        candidates.append(
            FineMathCandidate(
                doc_id=doc_id,
                host=f"math{i % 40:02d}.edu",
                token_count=tokens,
                length_bucket=length_bucket(tokens),
                int_score=5 if i % 3 == 0 else 4,
                windowed_excerpt=tokens > 1_500,
                is_known_good=i < 40,
                doc_key=doc_key(page),
            )
        )
        draw = rng.random()
        if i < 40 or draw >= 0.40:
            replies[doc_id] = GOOD_REPLY
        elif draw < 0.38:
            replies[doc_id] = BAD_REPLY
        else:
            replies[doc_id] = {"status": "abstain"}
    return candidates, replies


def test_complement_selection_is_deterministic_and_keeps_only_pages_judged_good():
    candidates, replies = toy_candidates_and_replies()
    # Ask for about 40% of the candidate tokens, so the selector has to choose.
    target = int(sum(c.token_count for c in candidates) / 2.45)
    passed_check = {"schema": FINEMATH_COMPLEMENT_CHECK_SCHEMA, "passed": True}
    runs = [
        select_finemath_complement_prepack(
            candidates, replies, target_tokens=target, check_report=passed_check, seed=42
        )
        for _ in range(2)
    ]
    selected = runs[0]["build_allowlist_doc_ids"]
    assert selected
    assert selected == runs[1]["build_allowlist_doc_ids"]
    assert runs[0]["build_allowlist_doc_keys"] == runs[1]["build_allowlist_doc_keys"]
    assert all(replies[doc_id] == GOOD_REPLY for doc_id in selected)
