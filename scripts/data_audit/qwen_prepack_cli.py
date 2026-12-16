"""Command line of the Qwen data selection: write the queues, then compile the allowlists.

The selection keeps, from four catalog sources, only the documents that Qwen4-35B-A3B (an
open-weight model run locally, see `runs/qwen_h100_serve.sh`) judges correct and useful. Qwen
never writes training text: it only answers questions about unchanged originals. Each source is
one selection track, named with `--lane`:

    tinygsm              SFT: TinyGSM problems; Qwen answers the question without the code
    python_synth         SFT: Python programs from SmolTalk and Magicoder; Qwen reviews them
    finemath_checked     pretraining: FineMath documents whose arithmetic the deterministic
                         filter could check; Qwen reviews an excerpt of each
    finemath_complement  pretraining: a stratified draw of the other FineMath documents

Steps, each a subcommand:

1. `emit-check` builds the check suite of a track (planted defects and controls with known
   answers, see the `qwen_*_check` modules) and writes it as a queue.
2. `emit-queues` writes the production queue of a track (one case per candidate document) and a
   metadata JSONL with the facts the selectors need. FineMath queues are written by streaming the
   parquet shards in worker processes (`_qwen_emit_worker`), in at most about 1 GB of memory.
3. `rearm-queue` copies queues with other thinking or completion caps, for a second run.
4. Scoring is done outside this module, by `qwen_fast_runner` on each queue.
5. `compile` reads the reply logs, checks that Qwen passed the gates of each check suite, runs
   the selectors (`qwen_*_prepack`), and writes one allowlist of `doc_key`s per track, an
   `allowlists.env`, staging data configs, and the data FLOPs of every track (C_data =
   2 * active parameters * tokens of all reply logs, checks included). A track that was not run
   falls back to its deterministic filter with 0 FLOPs.

The two FineMath allowlists of `configs/allowlists/` are the output of `compile` (stored with
`gzip -9 -n`). The three SFT allowlists come from `qwen_sft_allowlists`. Usage:

    python -m scripts.data_audit.qwen_prepack_cli emit-check --lane finemath_checked \\
        --base-dir "$NANOCHAT_BASE_DIR" --out-dir WORK/checks
    python -m scripts.data_audit.qwen_prepack_cli emit-queues --lane finemath_complement \\
        --base-dir "$NANOCHAT_BASE_DIR" --out-dir WORK/queues/finemath_complement \\
        --enable-thinking false --workers 16
    python -m scripts.data_audit.qwen_prepack_cli compile --out-dir WORK/compiled \\
        --snapshot-config SNAPSHOT/config.json --finemath-checked-benchmark ... (see README)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shlex
import shutil
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

from nanochat.tokenizer import RustBPETokenizer, get_tokenizer
from scripts.data_audit._qwen_common import (
    json_canonical as _json_canonical,
)
from scripts.data_audit._qwen_common import (
    resolve_active_params,
)
from scripts.data_audit._qwen_emit_worker import (
    _doc_digest_bytes,
    _extract_host,
    _make_finemath_complement_prompt,
    _make_finemath_prompt,
)
from scripts.data_audit.reviewed_pretrain import (
    FineMathTier,
    classify_finemath,
    emit_qwen_pt_data_config,
    finemath_content_junk_reason,
    keep_finemath_checked_clean,
    keep_finemath_complement_clean,
    write_pt_allowlist,
)

CLI_SCHEMA = "qwen-prepack-cli-v1"
ALL_LANES = ("tinygsm", "python_synth", "finemath_checked", "finemath_complement")
_BPE_BATCH_SIZE = 512
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Pure-stdlib / zero-torch canonical constants (keep module import zero-torch so
# `python -m scripts.data_audit.qwen_prepack_cli emit-queues --workers N` spawns
# zero-torch workers even when Python multiprocessing re-imports `__mp_main__`).
FINEMATH_PROMPT_MODE = "finemath-prepack-semantic-audit-v1"
FINEMATH_COMPLEMENT_PROMPT_MODE = "finemath-complement-prepack-semantic-audit-v1"
DEFAULT_COMPLEMENT_DRAW_DOCS = 1_600_000
DEFAULT_COMPLEMENT_PILOT_DOCS = 1_000
TARGET_CHECKED_MATH_TOKENS = 458_898_801
TARGET_COMPLEMENT_MATH_TOKENS = 994_280_735
DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION = 0.003


def _doc_key(text: str) -> str:
    return _doc_digest_bytes(text).hex()


def _resolve_tokenizer(base_dir: Path | None = None) -> Any:
    """The nanochat tokenizer of `base_dir` if it has one, else the default one."""
    if base_dir is not None:
        tok_dir = Path(base_dir) / "tokenizer"
        if (tok_dir / "tokenizer.pkl").exists():
            return RustBPETokenizer.from_directory(str(tok_dir))
    return get_tokenizer()


def _resolve_tokenizer_base_dir(base_dir: Path | None = None) -> str:
    """The base directory whose tokenizer `_resolve_tokenizer` would load."""
    if base_dir is not None:
        tok_dir = Path(base_dir) / "tokenizer"
        if (tok_dir / "tokenizer.pkl").exists():
            return str(Path(base_dir))
    from nanochat.common import get_base_dir

    return str(get_base_dir())


def _positive_int_arg(value: str) -> int:
    """Parse a positive integer CLI argument."""
    try:
        num = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected positive integer, got {value!r}") from exc
    if num < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer (got {num})")
    return num


def _batch_bpe_token_counts(
    texts: list[str],
    *,
    exact_bpe: bool,
    tokenizer: Any = None,
) -> list[int]:
    """Token counts of the texts: exact BPE, or bytes / 4 as a fast estimate."""
    if not texts:
        return []
    if not exact_bpe:
        return [max(1, len(t.encode("utf-8")) // 4) for t in texts]
    tok = tokenizer if tokenizer is not None else get_tokenizer()
    encoded = tok.encode(texts, num_threads=8)
    return [max(1, len(ids)) for ids in encoded]


def _assert_distinct_receipt_paths(named_paths: list[tuple[str, Path | None]]) -> None:
    """Refuse two reply-log arguments that point to the same file."""
    seen: dict[Path, str] = {}
    for label, path in named_paths:
        if path is None:
            continue
        res = path.resolve()
        if res in seen:
            raise ValueError(f"{label} must differ from {seen[res]} (both resolve to {res})")
        seen[res] = label


# ---------------------------------------------------------------------------
# Canonical Deterministic Benchmark Source Builders
# ---------------------------------------------------------------------------

# ===========================================================================
# Section 1: Benchmark Builders & Candidate Emitters
# ===========================================================================


def collect_canonical_finemath_benchmark_sources(
    base_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect the deterministic source documents of the two FineMath check suites.

    Samples all 64 FineMath parquets and GSM8K train-minus-1 deterministically so
    `qwen_prepack_cli.py emit-check` reproduces the exact `benchmark_sha256`
    recorded in `docs/prepack-verification-receipt.json`.
    """
    import pyarrow.parquet as pq

    from scripts.data_audit import reviewed_pretrain
    from scripts.data_audit.reviewed_sft import keep_gsm8k
    from tasks.gsm8k import GSM8K

    base_str = str(Path(base_dir))
    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    changed_env = prev_env != base_str
    if changed_env:
        os.environ["NANOCHAT_BASE_DIR"] = base_str
        reviewed_pretrain._CACHED_BPE_TOKENIZER = None
    try:
        fm_files = sorted(
            (Path(base_str) / "raw/HuggingFaceTB--finemath/finemath-4plus/train").glob("*.parquet")
        )
        if not fm_files:
            raise RuntimeError(f"FineMath parquets not found under {base_str}")
        fm_checked_docs: list[dict[str, Any]] = []
        fm_comp_docs: list[dict[str, Any]] = []
        for fpath in fm_files:
            pf = pq.ParquetFile(fpath, memory_map=False)
            n_rgs = pf.num_row_groups
            rg_idxs = sorted({int(i * n_rgs / 5) for i in range(5)})
            for rgi in rg_idxs:
                texts = pf.read_row_group(rgi, columns=["text"]).column("text").to_pylist()
                step = max(1, len(texts) // 40)
                for loc_i in range(0, len(texts), step)[:40]:
                    text = texts[loc_i]
                    tier = classify_finemath(text, {"text": text})
                    if (
                        tier in (FineMathTier.CHECKED_ARITHMETIC, FineMathTier.COMPLEMENT)
                        and finemath_content_junk_reason(text) is None
                    ):
                        if tier == FineMathTier.CHECKED_ARITHMETIC:
                            fm_checked_docs.append({"text": text})
                        else:
                            fm_comp_docs.append({"text": text})

        fw_files = sorted(
            (Path(base_str) / "raw/HuggingFaceFW--fineweb/sample-10BT/train").glob("*.parquet")
        )
        fw_noise_docs: list[dict[str, Any]] = []
        for fpath in fw_files:
            if len(fw_noise_docs) >= 200:
                break
            pf = pq.ParquetFile(fpath, memory_map=False)
            n_rgs = pf.num_row_groups
            rg_idxs = sorted({int(i * n_rgs / 10) for i in range(10)})
            for rgi in rg_idxs:
                if len(fw_noise_docs) >= 200:
                    break
                texts = pf.read_row_group(rgi, columns=["text"]).column("text").to_pylist()
                step = max(1, len(texts) // 300)
                for text in texts[::step][:300]:
                    if len(fw_noise_docs) < 200 and 150 <= len(text) <= 2500 and "=" not in text:
                        fw_noise_docs.append({"text": text})

        gsm_raw = GSM8K(subset="main", split="train")
        gsm_clean_all = [gsm_raw[i] for i in range(len(gsm_raw)) if keep_gsm8k(gsm_raw[i])]
        gsm_docs = gsm_clean_all[:-1]
    finally:
        if changed_env:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env
            reviewed_pretrain._CACHED_BPE_TOKENIZER = None

    return fm_checked_docs, fm_comp_docs, fw_noise_docs, gsm_docs


def build_canonical_finemath_checked_benchmark(
    base_dir: Path,
    *,
    seed: int = 42,
    checked_finemath_docs: list[dict[str, Any]] | None = None,
    gsm8k_docs: list[dict[str, Any]] | None = None,
    fineweb_noise_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the canonical frozen `finemath_checked` check suite matching the reply log
    SHA-256."""
    from scripts.data_audit.qwen_finemath_check import (
        build_finemath_check_benchmark,
        load_audited_finemath_controls,
    )

    if checked_finemath_docs is None or gsm8k_docs is None or fineweb_noise_docs is None:
        chk_src, _, fw_src, gsm_src = collect_canonical_finemath_benchmark_sources(base_dir)
        checked_finemath_docs = chk_src if checked_finemath_docs is None else checked_finemath_docs
        fineweb_noise_docs = fw_src if fineweb_noise_docs is None else fineweb_noise_docs
        gsm8k_docs = gsm_src if gsm8k_docs is None else gsm8k_docs
    pos_u, neg_u = load_audited_finemath_controls(
        base_dir, max_positives=50, max_negatives=35, include_urls=True
    )
    return build_finemath_check_benchmark(
        checked_finemath_docs=[{"text": d["text"]} for d in checked_finemath_docs],
        gsm8k_docs=gsm8k_docs,
        fineweb_noise_docs=fineweb_noise_docs,
        natural_negatives=[(lbl, txt) for lbl, txt, _ in neg_u],
        natural_positives=[(lbl, txt) for lbl, txt, _ in pos_u],
        per_planted_class=16,
        clean_gsm8k_positives=25,
        seed=seed,
    )


def build_canonical_finemath_complement_benchmark(
    base_dir: Path,
    *,
    seed: int = 42,
    complement_finemath_docs: list[dict[str, Any]] | None = None,
    gsm8k_docs: list[dict[str, Any]] | None = None,
    fineweb_noise_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the canonical frozen `finemath_complement` check suite matching the reply log
    SHA-256."""
    from scripts.data_audit.qwen_finemath_complement_check import (
        build_finemath_complement_check_benchmark,
        load_audited_complement_controls,
    )

    if complement_finemath_docs is None or gsm8k_docs is None or fineweb_noise_docs is None:
        _, comp_src, fw_src, gsm_src = collect_canonical_finemath_benchmark_sources(base_dir)
        complement_finemath_docs = (
            comp_src if complement_finemath_docs is None else complement_finemath_docs
        )
        fineweb_noise_docs = fw_src if fineweb_noise_docs is None else fineweb_noise_docs
        gsm8k_docs = gsm_src if gsm8k_docs is None else gsm8k_docs
    proof_pos_u, worked_pos_u, neg_u = load_audited_complement_controls(base_dir, include_urls=True)
    return build_finemath_complement_check_benchmark(
        complement_finemath_docs=[{"text": d["text"]} for d in complement_finemath_docs],
        gsm8k_docs=gsm8k_docs,
        fineweb_noise_docs=fineweb_noise_docs,
        natural_negatives=[(lbl, txt) for lbl, txt, _ in neg_u],
        conceptual_proof_positives=[(lbl, txt) for lbl, txt, _ in proof_pos_u],
        real_worked_positives=[(lbl, txt) for lbl, txt, _ in worked_pos_u],
        per_planted_class=16,
        clean_gsm8k_positives=30,
        seed=seed,
    )


def _write_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Write rows as JSONL atomically; return the path, SHA-256 and byte count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    h = sha256()
    n_bytes = 0
    try:
        with tmp_path.open("wb") as fh:
            for row in rows:
                line = (_json_canonical(row) + "\n").encode("utf-8")
                fh.write(line)
                h.update(line)
                n_bytes += len(line)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {"path": str(path), "count": len(rows), "sha256": h.hexdigest(), "bytes": n_bytes}


def build_canonical_tinygsm_check_benchmark(
    base_dir: Path,
    *,
    seed: int = 42,
    workers: int = 8,
) -> dict[str, Any]:
    """Build the canonical frozen `tinygsm` check suite matching the reply log SHA-256."""
    from scripts.data_audit import reviewed_pretrain
    from scripts.data_audit._qwen_prepack_workers import _prescan_raw_tinygsm_chunk
    from scripts.data_audit.qwen_tinygsm_check import build_tinygsm_check_benchmark
    from scripts.data_audit.reviewed_sft import keep_gsm8k
    from tasks.gsm8k import GSM8K
    from tasks.tinygsm import TinyGSM

    base_str = str(Path(base_dir))
    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    changed_env = prev_env != base_str
    if changed_env:
        os.environ["NANOCHAT_BASE_DIR"] = base_str
        reviewed_pretrain._CACHED_BPE_TOKENIZER = None
    try:
        gsm_raw = GSM8K(subset="main", split="train")
        gsm_clean_all = [gsm_raw[i] for i in range(len(gsm_raw)) if keep_gsm8k(gsm_raw[i])]
        gsm_docs = gsm_clean_all[:-1]

        raw_tg = TinyGSM()
        raw_n = len(raw_tg)
        raw_chunks = [
            [raw_tg[j] for j in range(i, min(i + 25_000, raw_n))] for i in range(0, raw_n, 25_000)
        ]
        prescanned_tg: list[dict[str, Any]] = []
        n_procs = max(1, min(int(workers), os.cpu_count() or 1))
        if n_procs == 1:
            for chunk in raw_chunks:
                prescanned_tg.extend(_prescan_raw_tinygsm_chunk(chunk))
        else:
            with mp.get_context("spawn").Pool(n_procs) as pool:
                for part in pool.map(_prescan_raw_tinygsm_chunk, raw_chunks):
                    prescanned_tg.extend(part)

        return build_tinygsm_check_benchmark(
            prescanned_tg,
            gsm_docs,
            per_mutation_class=20,
            max_natural_correct=100,
            max_natural_wrong_semantic=100,
            max_natural_wrong_domain=60,
            gsm8k_easy_count=100,
            gsm8k_hard_count=100,
            unit_scale_probes=30,
            arithmetic_scale_traps=20,
            max_convention_controls=15,
            require_proved_planted_parents=True,
            seed=seed,
        )
    finally:
        if changed_env:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env
            reviewed_pretrain._CACHED_BPE_TOKENIZER = None


def emit_tinygsm_candidates_jsonl(
    base_dir: Path,
    out_meta_path: Path,
    *,
    max_candidates: int = 60_000,
    scan_limit: int = 76_000,
    seed: int = 42,
    workers: int = 8,
) -> dict[str, Any]:
    """Extract canonical sandbox-verified TinyGSM production candidates to metadata JSONL."""
    import random
    from fractions import Fraction

    from scripts.data_audit import reviewed_pretrain
    from scripts.data_audit._qwen_prepack_workers import _exec_tinygsm_worker
    from scripts.data_audit.qwen_tinygsm_check import (
        _is_natural_proved_correct,
        extract_dual_static_return,
    )
    from scripts.data_audit.qwen_tinygsm_prepack import extract_tinygsm_candidate
    from scripts.data_audit.reviewed_sft import _TINY_PREFIX, tinygsm_reason
    from scripts.data_audit.reviewed_sft_clean import MAX_SFT_BPE_TOKENS
    from scripts.data_v1_filters import sft_partition
    from tasks.tinygsm import TinyGSM

    base_str = str(Path(base_dir))
    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    changed_env = prev_env != base_str
    if changed_env:
        os.environ["NANOCHAT_BASE_DIR"] = base_str
        reviewed_pretrain._CACHED_BPE_TOKENIZER = None
    try:
        tokenizer = _resolve_tokenizer(Path(base_str))
        raw_tg = TinyGSM()
        raw_n = len(raw_tg)
        pool_indices = list(range(raw_n))
        random.Random(seed).shuffle(pool_indices)
        scan_slice = pool_indices[: min(int(scan_limit), raw_n)]

        from nanochat.datapipe import doc_key as _datapipe_doc_key

        nonstatic_exec_jobs: list[tuple[str, str]] = []
        scan_docs: list[tuple[int, dict[str, Any]]] = []
        seen_tg_keys: set[str] = set()
        for idx in scan_slice:
            d = raw_tg[idx]
            if sft_partition(d) != "train":
                continue
            dk = _datapipe_doc_key(d)
            if dk in seen_tg_keys:
                continue
            seen_tg_keys.add(dk)
            scan_docs.append((idx, d))
            resp = d["messages"][1]["content"]
            if (
                tinygsm_reason(d, include_parity=True) is None
                and extract_dual_static_return(resp) is None
            ):
                nonstatic_exec_jobs.append((dk, resp))

        exec_return_map: dict[str, Fraction] = {}
        n_procs = max(1, min(int(workers), os.cpu_count() or 1))
        if n_procs == 1:
            for item in nonstatic_exec_jobs:
                dk, val_str = _exec_tinygsm_worker(item)
                if val_str is not None:
                    exec_return_map[dk] = Fraction(val_str)
        else:
            with mp.get_context("spawn").Pool(n_procs) as pool:
                for dk, val_str in pool.map(_exec_tinygsm_worker, nonstatic_exec_jobs):
                    if val_str is not None:
                        exec_return_map[dk] = Fraction(val_str)

        rows: list[dict[str, Any]] = []
        for idx, d in scan_docs:
            if len(rows) >= int(max_candidates):
                break
            prompt = d["messages"][0]["content"]
            question = (prompt.removeprefix(_TINY_PREFIX)).strip()
            resp = d["messages"][1]["content"]
            rid = f"rtg_{idx}"
            proved_ok = _is_natural_proved_correct(question, resp) is not None
            cand = extract_tinygsm_candidate(
                rid,
                d,
                is_known_good=proved_ok,
                exec_return_map=exec_return_map,
                allow_live_exec=False,
                tokenizer=tokenizer,
                max_bpe_tokens=MAX_SFT_BPE_TOKENS,
            )
            if cand is None:
                continue
            r_code_str: str | None = None
            if cand.r_code is not None:
                r_code_str = (
                    str(cand.r_code.numerator)
                    if cand.r_code.denominator == 1
                    else f"{cand.r_code.numerator}/{cand.r_code.denominator}"
                )
            rows.append(
                {
                    "row_id": cand.row_id,
                    "doc_key": cand.doc_key,
                    "question": cand.question,
                    "family": cand.family,
                    "stratum": list(cand.stratum),
                    "r_code": r_code_str,
                    "unbound_convention": bool(cand.unbound_convention),
                    "is_known_good": bool(cand.is_known_good),
                    "return_source": str(cand.return_source),
                    "has_cryptic_single_letter_vars": bool(cand.has_cryptic_single_letter_vars),
                }
            )

        return _write_jsonl_rows(out_meta_path, rows)
    finally:
        if changed_env:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env
            reviewed_pretrain._CACHED_BPE_TOKENIZER = None


def build_canonical_python_synth_benchmark_and_candidates(
    base_dir: Path,
    *,
    seed: int = 42,
    workers: int = 8,
    max_smoltalk: int = 28_500,
    max_magicoder: int = 9_000,
    build_candidates: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build canonical frozen `python_synth` check suite (matching reply log SHA-256) and
    candidate rows."""
    import random

    from scripts.data_audit import reviewed_pretrain
    from scripts.data_audit._qwen_prepack_workers import (
        AUDITED_MAGICODER_CLEAN_POSITIVE_INDICES,
        AUDITED_SMOLTALK_CLEAN_POSITIVE_INDICES,
        _detect_bug_worker,
        _exec_prompt_harness_worker,
        _exec_snippet_worker,
        _has_pass_stub_def,
        _is_clean_in_fn_bug,
    )
    from scripts.data_audit.qwen_python_synth_check import (
        build_python_synth_check_benchmark,
        classify_mbpp_rule_family,
    )
    from scripts.data_audit.qwen_python_synth_prepack import (
        extract_python_synth_candidate,
    )
    from scripts.data_audit.reviewed_sft import mbpp_reason
    from scripts.data_audit.reviewed_sft_clean import (
        MAX_SFT_BPE_TOKENS,
        analyze_python_synth_code,
        assistant_python_conciseness_ok,
        extract_prompt_example_harness,
        extract_python_unit_test_harness,
        has_comment_annotated_placeholder_stub,
        has_diverse_test_harness,
        is_docstring_only_prompt,
        is_trivial_constant_return_stub,
        is_unit_test_writing_prompt,
    )
    from scripts.data_v1_filters import sft_partition
    from scripts.decontaminate import build_index, doc_hits
    from tasks.common import load_hub_dataset
    from tasks.eval_suite import extract_program, load_suite
    from tasks.magicoder import Magicoder
    from tasks.mbpp import MBPP

    base_str = str(Path(base_dir))
    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    changed_env = prev_env != base_str
    if changed_env:
        os.environ["NANOCHAT_BASE_DIR"] = base_str
        reviewed_pretrain._CACHED_BPE_TOKENIZER = None
    try:
        tokenizer = _resolve_tokenizer(Path(base_str))
        n_procs = max(1, min(int(workers), os.cpu_count() or 1))
        val_code_items = load_suite(str(_REPO_ROOT / "data" / "val"), families=("code",))
        val_code_idx = build_index(val_code_items, 13, 8)

        mbpp_raw = MBPP(splits=("train", "prompt", "validation"))
        verified_py_parents: list[dict[str, Any]] = []
        natural_static_proof_negs: list[dict[str, Any]] = []
        natural_unit_test_fail_negs: list[dict[str, Any]] = []
        for i in range(len(mbpp_raw)):
            doc = mbpp_raw[i]
            row = mbpp_raw.rows[i]
            code = extract_program(doc["messages"][1]["content"])
            if analyze_python_synth_code(code) is None:
                continue
            reason = mbpp_reason(doc)
            if reason is not None:
                natural_static_proof_negs.append(
                    {
                        "id": f"mbpp_bad_{i}",
                        "source": "mbpp",
                        "problem": row["text"],
                        "code": code,
                        "subtype": "mbpp_static_proof_defect",
                        "channel": "natural_static_proof_defect",
                        "verified_fails_tests": False,
                        "mbpp_rule_family": reason,
                        "mbpp_rule_category": classify_mbpp_rule_family(reason),
                    }
                )
            elif sft_partition(doc) == "train":
                tests = "\n".join(row["test_list"])
                setup = row.get("test_setup_code") or ""
                harness = (setup + "\n" + tests).strip()
                verified_py_parents.append(
                    {
                        "id": f"mbpp_ok_{i}",
                        "source": "mbpp",
                        "problem": row["text"],
                        "code": code,
                        "test_harness": harness,
                    }
                )

        smol_ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", split="train")
        smol_all_clean: list[tuple[str, dict[str, Any]]] = []
        smol_exec_ut_jobs: list[tuple[str, str, str, str, str]] = []
        smol_top_call_jobs: list[tuple[str, str, str]] = []
        smol_prompt_assert_jobs: list[tuple[str, str, str, str]] = []
        for i in range(len(smol_ds)):
            row = smol_ds[i]
            msgs = row["messages"]
            if len(msgs) != 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
                continue
            user_txt, asst = msgs[0]["content"], msgs[1]["content"]
            if "```python" not in asst:
                continue
            doc = {"messages": msgs}
            if sft_partition(doc) != "train":
                continue
            if is_unit_test_writing_prompt(user_txt) or is_docstring_only_prompt(user_txt):
                continue
            code = extract_program(asst)
            if is_trivial_constant_return_stub(code) or has_comment_annotated_placeholder_stub(
                code
            ):
                continue
            info = analyze_python_synth_code(code)
            if info is None:
                continue
            start_f = asst.find("```python")
            end_f = asst.find("```", start_f + 9)
            if start_f < 0 or end_f < 0:
                continue
            fb_bpe = len(tokenizer.encode(asst[: end_f + 3]))
            if fb_bpe > 512:
                continue
            ids, _ = tokenizer.render_conversation(doc, max_tokens=None)
            if len(ids) > MAX_SFT_BPE_TOKENS:
                continue
            pre_bpe = len(tokenizer.encode(asst[:start_f])) if start_f > 0 else 0
            if pre_bpe > 100:
                continue
            if doc_hits(user_txt + "\n" + asst, val_code_idx, 13, 8):
                continue
            rid = f"smol_{i}"
            smol_all_clean.append((rid, doc))
            if info["has_executable_assert"]:
                ext = extract_python_unit_test_harness(code)
                if ext is not None:
                    smol_exec_ut_jobs.append((rid, user_txt, code, ext[0], ext[1]))
                else:
                    smol_top_call_jobs.append((rid, user_txt, code))
            elif info["has_top_level_call"]:
                smol_top_call_jobs.append((rid, user_txt, code))
            elif i in AUDITED_SMOLTALK_CLEAN_POSITIVE_INDICES and not _has_pass_stub_def(code):
                p_ext = extract_prompt_example_harness(user_txt, code)
                if p_ext is not None and p_ext[1] >= 2 and has_diverse_test_harness(p_ext[0]):
                    smol_prompt_assert_jobs.append((rid, user_txt, code, p_ext[0]))

        with ExitStack() as pool_stack:
            shared_pool: Any = None

            def _run_pool(fn: Any, items: list[Any]) -> dict[str, Any]:
                """Map a sandbox worker over items, in a shared process pool if n_procs > 1."""
                nonlocal shared_pool
                if not items:
                    return {}
                if n_procs == 1:
                    return dict(fn(it) for it in items)
                if shared_pool is None:
                    shared_pool = pool_stack.enter_context(mp.get_context("spawn").Pool(n_procs))
                return dict(shared_pool.map(fn, items))

            smol_ut_res = _run_pool(
                _exec_snippet_worker, [(r, raw_c) for r, _, raw_c, _, _ in smol_exec_ut_jobs]
            )
            smol_tc_res = _run_pool(
                _exec_snippet_worker, [(r, c) for r, _, c in smol_top_call_jobs]
            )
            smol_tc_fail_jobs = [(r, c) for r, _, c in smol_top_call_jobs if not smol_tc_res.get(r)]
            smol_tc_bugs = _run_pool(_detect_bug_worker, smol_tc_fail_jobs)
            smol_pa_res = _run_pool(
                _exec_prompt_harness_worker, [(r, c, h) for r, _, c, h in smol_prompt_assert_jobs]
            )

            smol_ut_pass_ids = {rid for rid, ok in smol_ut_res.items() if ok}
            smol_ut_fail_ids = {rid for rid, ok in smol_ut_res.items() if not ok}
            smol_tc_fail_ids = {rid for rid, ok in smol_tc_res.items() if not ok}

            extra_clean_positives: list[dict[str, Any]] = []
            for rid, prob, code, _harness in smol_prompt_assert_jobs:
                if smol_pa_res.get(rid):
                    extra_clean_positives.append(
                        {
                            "id": rid,
                            "source": "smoltalk",
                            "problem": prob,
                            "code": code,
                            "subtype": "smoltalk_prompt_assert_verified",
                        }
                    )
            for rid, prob, raw_code in smol_top_call_jobs:
                if rid in smol_tc_fail_ids and _is_clean_in_fn_bug(
                    raw_code, prob, smol_tc_bugs.get(rid)
                ):
                    natural_unit_test_fail_negs.append(
                        {
                            "id": rid,
                            "source": "smoltalk",
                            "problem": prob,
                            "code": raw_code,
                            "subtype": "smoltalk_in_fn_runtime_bug",
                            "channel": "natural_unit_test_fail",
                            "verified_fails_tests": True,
                        }
                    )

            mag_ds = Magicoder()
            mag_all_clean: list[tuple[str, dict[str, Any]]] = []
            mag_exec_ut_jobs: list[tuple[str, str, str, str, str]] = []
            mag_top_call_jobs: list[tuple[str, str, str]] = []
            mag_prompt_assert_jobs: list[tuple[str, str, str, str]] = []
            for i in range(len(mag_ds)):
                doc = mag_ds[i]
                if sft_partition(doc) != "train":
                    continue
                user_txt, asst = doc["messages"][0]["content"], doc["messages"][1]["content"]
                if "```python" not in asst:
                    continue
                if is_unit_test_writing_prompt(user_txt) or is_docstring_only_prompt(user_txt):
                    continue
                code = extract_program(asst)
                if is_trivial_constant_return_stub(code) or has_comment_annotated_placeholder_stub(
                    code
                ):
                    continue
                info = analyze_python_synth_code(code)
                if info is None:
                    continue
                if not assistant_python_conciseness_ok(asst, tokenizer=tokenizer):
                    continue
                ids, _ = tokenizer.render_conversation(doc, max_tokens=None)
                if len(ids) > MAX_SFT_BPE_TOKENS:
                    continue
                if doc_hits(user_txt + "\n" + asst, val_code_idx, 13, 8):
                    continue
                rid = f"mag_{i}"
                mag_all_clean.append((rid, doc))
                if info["has_executable_assert"]:
                    ext = extract_python_unit_test_harness(code)
                    if ext is not None:
                        mag_exec_ut_jobs.append((rid, user_txt, code, ext[0], ext[1]))
                    else:
                        mag_top_call_jobs.append((rid, user_txt, code))
                elif info["has_top_level_call"]:
                    mag_top_call_jobs.append((rid, user_txt, code))
                if (
                    i in AUDITED_MAGICODER_CLEAN_POSITIVE_INDICES
                    and not info["has_top_level_call"]
                    and not _has_pass_stub_def(code)
                ):
                    p_ext = extract_prompt_example_harness(user_txt, code)
                    if p_ext is not None and p_ext[1] >= 2 and has_diverse_test_harness(p_ext[0]):
                        mag_prompt_assert_jobs.append((rid, user_txt, code, p_ext[0]))

            mag_ut_res = _run_pool(
                _exec_snippet_worker, [(r, raw_c) for r, _, raw_c, _, _ in mag_exec_ut_jobs]
            )
            mag_tc_res = _run_pool(_exec_snippet_worker, [(r, c) for r, _, c in mag_top_call_jobs])
            mag_tc_fail_jobs = [(r, c) for r, _, c in mag_top_call_jobs if not mag_tc_res.get(r)]
            mag_tc_bugs = _run_pool(_detect_bug_worker, mag_tc_fail_jobs)
            mag_pa_res = _run_pool(
                _exec_prompt_harness_worker, [(r, c, h) for r, _, c, h in mag_prompt_assert_jobs]
            )

        mag_ut_pass_ids = {rid for rid, ok in mag_ut_res.items() if ok}
        mag_ut_fail_ids = {rid for rid, ok in mag_ut_res.items() if not ok}
        mag_tc_fail_ids = {rid for rid, ok in mag_tc_res.items() if not ok}

        for rid, prob, code, _harness in mag_prompt_assert_jobs:
            if rid not in mag_ut_fail_ids and mag_pa_res.get(rid):
                extra_clean_positives.append(
                    {
                        "id": rid,
                        "source": "magicoder",
                        "problem": prob,
                        "code": code,
                        "subtype": "magicoder_prompt_assert_verified",
                    }
                )
        for rid, prob, raw_code in mag_top_call_jobs:
            if rid in mag_tc_fail_ids and _is_clean_in_fn_bug(raw_code, prob, mag_tc_bugs.get(rid)):
                natural_unit_test_fail_negs.append(
                    {
                        "id": rid,
                        "source": "magicoder",
                        "problem": prob,
                        "code": raw_code,
                        "subtype": "magicoder_in_fn_runtime_bug",
                        "channel": "natural_unit_test_fail",
                        "verified_fails_tests": True,
                    }
                )

        all_natural_negs = natural_unit_test_fail_negs + natural_static_proof_negs[:60]
        py_bench = build_python_synth_check_benchmark(
            verified_py_parents,
            natural_negatives=all_natural_negs,
            extra_clean_positives=extra_clean_positives,
            per_planted_class=25,
            max_planted_per_source={"mbpp": 100, "smoltalk": 0, "magicoder": 0},
            max_clean_mbpp=100,
            max_clean_smoltalk=50,
            max_clean_magicoder=50,
            seed=seed,
        )

        cand_rows: list[dict[str, Any]] = []
        if build_candidates:
            smol_eligible = [
                (rid, doc)
                for rid, doc in smol_all_clean
                if rid not in smol_ut_fail_ids and rid not in smol_tc_fail_ids
            ]
            random.Random(seed).shuffle(smol_eligible)
            for rid, doc in smol_eligible[: min(int(max_smoltalk), len(smol_eligible))]:
                cand = extract_python_synth_candidate(
                    rid, "smoltalk", doc, is_assert_verified=(rid in smol_ut_pass_ids)
                )
                if cand is not None:
                    cand_rows.append(
                        {
                            "row_id": cand.row_id,
                            "doc_key": cand.doc_key,
                            "source": cand.source,
                            "problem": cand.problem,
                            "code": cand.code,
                            "family": cand.family,
                            "stratum": list(cand.stratum),
                            "is_assert_verified": bool(cand.is_assert_verified),
                            "has_top_level_trailing_print": bool(cand.has_top_level_trailing_print),
                            "is_multi_block": bool(cand.is_multi_block),
                        }
                    )

            mag_eligible = [
                (rid, doc)
                for rid, doc in mag_all_clean
                if rid not in mag_ut_fail_ids and rid not in mag_tc_fail_ids
            ]
            random.Random(seed).shuffle(mag_eligible)
            for rid, doc in mag_eligible[: min(int(max_magicoder), len(mag_eligible))]:
                cand = extract_python_synth_candidate(
                    rid, "magicoder", doc, is_assert_verified=(rid in mag_ut_pass_ids)
                )
                if cand is not None:
                    cand_rows.append(
                        {
                            "row_id": cand.row_id,
                            "doc_key": cand.doc_key,
                            "source": cand.source,
                            "problem": cand.problem,
                            "code": cand.code,
                            "family": cand.family,
                            "stratum": list(cand.stratum),
                            "is_assert_verified": bool(cand.is_assert_verified),
                            "has_top_level_trailing_print": bool(cand.has_top_level_trailing_print),
                            "is_multi_block": bool(cand.is_multi_block),
                        }
                    )

        return py_bench, cand_rows
    finally:
        if changed_env:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env
            reviewed_pretrain._CACHED_BPE_TOKENIZER = None


def _parse_bool(value: str) -> bool:
    """Parse a true/false CLI argument."""
    low = value.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected boolean value, got {value!r}")


def _write_json(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Write a JSON report atomically; return the path, SHA-256 and byte count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_bytes(raw)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {"path": str(path), "sha256": sha256(raw).hexdigest(), "bytes": len(raw)}


# ===========================================================================
# Section 2: Streaming FineMath Queue & Metadata Emitters
# ===========================================================================


def _make_finemath_queue_line(
    case_id: str,
    prompt: str,
    *,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    enable_thinking: bool,
) -> bytes:
    """One `finemath_audit` queue line for a prompt, with its token caps."""
    row = {
        "id": case_id,
        "prompt": prompt,
        "type": "finemath_audit",
        "mode": FINEMATH_PROMPT_MODE,
        "max_prompt_tokens": int(max_prompt_tokens),
        "max_completion_tokens": int(max_completion_tokens),
        "enable_thinking": bool(enable_thinking),
    }
    return (_json_canonical(row) + "\n").encode("utf-8")


class _MetaBpeBatchWriter:
    """Batched metadata JSONL writer with eager or lazy BPE token counting."""

    def __init__(
        self,
        meta_file: Any,
        meta_hasher: Any,
        *,
        exact_bpe: bool,
        base_dir: Path | None,
        eager_tokenizer: bool,
    ) -> None:
        """Write metadata rows, counting tokens in batches before writing."""
        self._meta_file = meta_file
        self._meta_hasher = meta_hasher
        self._exact_bpe = exact_bpe
        self._base_dir = base_dir
        self._tokenizer = _resolve_tokenizer(base_dir) if (exact_bpe and eager_tokenizer) else None
        self._pending: list[tuple[dict[str, Any], str]] = []

    def write_immediate(self, m_row: dict[str, Any]) -> None:
        """Write a metadata row that needs no token count."""
        m_line = (_json_canonical(m_row) + "\n").encode("utf-8")
        self._meta_file.write(m_line)
        self._meta_hasher.update(m_line)

    def enqueue(self, m_row: dict[str, Any], text: str) -> None:
        """Buffer a metadata row until its token count is known."""
        self._pending.append((m_row, text))
        if len(self._pending) >= _BPE_BATCH_SIZE:
            self.flush()

    def flush(self) -> None:
        """Count the tokens of the buffered rows and write them."""
        if not self._pending:
            return
        if self._exact_bpe and self._tokenizer is None:
            self._tokenizer = _resolve_tokenizer(self._base_dir)
        tok_counts = _batch_bpe_token_counts(
            [txt for _, txt in self._pending], exact_bpe=self._exact_bpe, tokenizer=self._tokenizer
        )
        for (m_row, _), tok_count in zip(self._pending, tok_counts, strict=True):
            m_row["token_count"] = int(tok_count)
            self.write_immediate(m_row)
        self._pending.clear()


class _ComplementStreamWriter:
    """Streaming sharded queue, pilot, and metadata writer for FineMath complement."""

    def __init__(
        self,
        out_dir: Path,
        *,
        prefix: str,
        resolved_shards: int,
        docs_per_shard_cap: int,
        pilot_n: int,
        max_prompt_tokens: int,
        eff_max_comp: int,
        eff_enable_thinking: bool,
        exact_bpe: bool,
        base_dir: Path | None,
        eager_tokenizer: bool,
    ) -> None:
        """Open the shard queues, the pilot queue and the metadata file of the complement."""
        self.resolved_shards = resolved_shards
        self.docs_per_shard_cap = docs_per_shard_cap
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.eff_max_comp = eff_max_comp
        self.eff_enable_thinking = eff_enable_thinking

        self.shard_paths = [
            out_dir / f"{prefix}_{s:02d}_of_{resolved_shards:02d}.jsonl"
            for s in range(resolved_shards)
        ]
        self.shard_files = [p.open("wb") for p in self.shard_paths]
        self.shard_hashers = [sha256() for _ in range(resolved_shards)]
        self.shard_counts = [0] * resolved_shards

        self.pilot_path = out_dir / f"{prefix}_pilot.jsonl"
        self.pilot_file = self.pilot_path.open("wb") if pilot_n > 0 else None
        self.pilot_hasher = sha256()
        self.pilot_count = 0

        self.meta_path = out_dir / f"{prefix}_metadata.jsonl"
        self.meta_file = self.meta_path.open("wb")
        self.meta_hasher = sha256()
        self.meta_writer = _MetaBpeBatchWriter(
            self.meta_file,
            self.meta_hasher,
            exact_bpe=exact_bpe,
            base_dir=base_dir,
            eager_tokenizer=eager_tokenizer,
        )
        self.active_shard = 0
        self.total_emitted = 0

    def emit_pilot(self, *, pq_idx: int, cur_row: int, dk: str, prompt: str) -> None:
        """Write one document to the pilot queue."""
        assert self.pilot_file is not None
        p_cid = f"fmc_pilot:s{pq_idx:02d}_r{cur_row}:{dk[:10]}"
        p_line = _make_finemath_queue_line(
            p_cid,
            prompt,
            max_prompt_tokens=self.max_prompt_tokens,
            max_completion_tokens=self.eff_max_comp,
            enable_thinking=self.eff_enable_thinking,
        )
        self.pilot_file.write(p_line)
        self.pilot_hasher.update(p_line)
        self.pilot_count += 1

    def emit_main(
        self,
        *,
        pq_idx: int,
        cur_row: int,
        dk: str,
        host: str,
        char_len: int,
        prompt: str,
        token_count: int | None = None,
        text: str | None = None,
    ) -> None:
        """Write one document to its shard queue and its metadata row."""
        while (
            self.active_shard < self.resolved_shards - 1
            and self.shard_counts[self.active_shard] >= self.docs_per_shard_cap
        ):
            self.active_shard += 1
        cid = f"fmc:s{pq_idx:02d}_r{cur_row}:{dk[:10]}"
        q_line = _make_finemath_queue_line(
            cid,
            prompt,
            max_prompt_tokens=self.max_prompt_tokens,
            max_completion_tokens=self.eff_max_comp,
            enable_thinking=self.eff_enable_thinking,
        )
        self.shard_files[self.active_shard].write(q_line)
        self.shard_hashers[self.active_shard].update(q_line)
        self.shard_counts[self.active_shard] += 1

        m_row: dict[str, Any] = {
            "doc_id": cid,
            "doc_key": dk,
            "host": host,
            "char_len": int(char_len),
            "source_shard": pq_idx,
            "source_row": int(cur_row),
            "queue_shard": self.active_shard,
        }
        if token_count is not None:
            m_row["token_count"] = int(token_count)
            self.meta_writer.write_immediate(m_row)
        else:
            assert text is not None
            self.meta_writer.enqueue(m_row, text)
        self.total_emitted += 1

    def flush(self) -> None:
        self.meta_writer.flush()

    def close(self) -> None:
        """Close every queue and metadata file."""
        for fh in self.shard_files:
            fh.close()
        if self.pilot_file is not None:
            self.pilot_file.close()
        self.meta_file.close()


class _CheckedStreamWriter:
    """Streaming single-file queue and metadata writer for checked FineMath."""

    def __init__(
        self,
        qf: Any,
        mf: Any,
        *,
        max_prompt_tokens: int,
        eff_max_comp: int,
        eff_enable_thinking: bool,
        exact_bpe: bool,
        base_dir: Path | None,
        eager_tokenizer: bool,
    ) -> None:
        """Write the checked-FineMath queue and metadata files."""
        self._qf = qf
        self.q_hasher = sha256()
        self.m_hasher = sha256()
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.eff_max_comp = eff_max_comp
        self.eff_enable_thinking = eff_enable_thinking
        self.meta_writer = _MetaBpeBatchWriter(
            mf,
            self.m_hasher,
            exact_bpe=exact_bpe,
            base_dir=base_dir,
            eager_tokenizer=eager_tokenizer,
        )
        self.emitted = 0

    def emit(
        self,
        *,
        pq_idx: int,
        cur_row: int,
        dk: str,
        host: str,
        char_len: int,
        prompt: str,
        token_count: int | None = None,
        text: str | None = None,
    ) -> None:
        """Write one document to the queue and its metadata row."""
        cid = f"fm:s{pq_idx:02d}_r{cur_row}:{dk[:10]}"
        q_line = _make_finemath_queue_line(
            cid,
            prompt,
            max_prompt_tokens=self.max_prompt_tokens,
            max_completion_tokens=self.eff_max_comp,
            enable_thinking=self.eff_enable_thinking,
        )
        self._qf.write(q_line)
        self.q_hasher.update(q_line)
        m_row: dict[str, Any] = {
            "doc_id": cid,
            "doc_key": dk,
            "host": host,
            "char_len": int(char_len),
            "source_shard": pq_idx,
            "source_row": int(cur_row),
        }
        if token_count is not None:
            m_row["token_count"] = int(token_count)
            self.meta_writer.write_immediate(m_row)
        else:
            assert text is not None
            self.meta_writer.enqueue(m_row, text)
        self.emitted += 1

    def flush(self) -> None:
        self.meta_writer.flush()


@contextmanager
def _iter_ordered_parquet_pool(
    n_parquets: int,
    *,
    workers: int,
    make_task: Callable[[int], dict[str, Any]],
    worker_fn: Callable[[dict[str, Any]], dict[str, Any]],
    tok_base_dir: str | None,
    exact_bpe: bool,
    should_stop: Callable[[], bool] | None = None,
) -> Iterator[Iterator[tuple[int, dict[str, Any]]]]:
    """Run spawned zero-torch parquet workers in bounded pipeline and yield results in strict shard
    order.

    Cancels unconsumed futures and shuts down the pool synchronously before exiting the
    context manager so callers can safely clean up temporary directories in an outer `finally`.
    """
    from scripts.data_audit._qwen_emit_worker import _init_emit_worker

    if n_parquets <= 0:
        yield iter(())
        return

    actual_workers = min(workers, n_parquets)
    max_in_flight = actual_workers * 2
    in_flight: dict[int, Future[dict[str, Any]]] = {}
    with ProcessPoolExecutor(
        max_workers=actual_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_emit_worker,
        initargs=(tok_base_dir, exact_bpe),
    ) as pool:

        def _ordered_iter() -> Iterator[tuple[int, dict[str, Any]]]:
            """Yield worker results in parquet order while keeping a bounded number in flight."""
            next_submit = 0
            for pq_idx in range(n_parquets):
                if should_stop is not None and should_stop():
                    break
                while next_submit < n_parquets and len(in_flight) < max_in_flight:
                    in_flight[next_submit] = pool.submit(worker_fn, make_task(next_submit))
                    next_submit += 1
                res = in_flight.pop(pq_idx).result()
                if should_stop is None or not should_stop():
                    while next_submit < n_parquets and len(in_flight) < max_in_flight:
                        in_flight[next_submit] = pool.submit(worker_fn, make_task(next_submit))
                        next_submit += 1
                yield pq_idx, res

        try:
            yield _ordered_iter()
        finally:
            for fut in in_flight.values():
                fut.cancel()


def stream_emit_finemath_complement_queues(
    parquet_paths: list[Path],
    out_dir: Path,
    *,
    n_draw: int = DEFAULT_COMPLEMENT_DRAW_DOCS,
    num_shards: int | None = None,
    pilot_n: int = DEFAULT_COMPLEMENT_PILOT_DOCS,
    seed: int = 42,
    max_prompt_tokens: int = 3_072,
    max_completion_tokens: int = 96,
    enable_thinking: bool = False,
    prefix: str = "finemath_complement_shard",
    exact_bpe: bool = True,
    base_dir: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Stream parquet files row-by-row to emit uniform stratified FineMath complement track sharded
    queues in O(1)
    document RAM.

    Never materializes all `1.60M` documents in memory:
      - Pass 1 (optional lightweight count/per-shard quota, or uniform per-parquet quota
      `ceil(n_draw / num_parquets)`):
        each parquet shard draws a deterministic hash-ordered uniform sample up to its exact
        per-parquet
        quota using a bounded hash-threshold / per-shard quota stream, writing queue JSONL rows and
        compact
        metadata JSONL rows directly to disk and updating incremental SHA-256 hashers.
      - Emits `pilot_n` (default `1,000`) uniform pilot rows across all parquet shards into
        `<prefix>_pilot.jsonl` (strictly disjoint IDs or first-drawn pilot slice with separate
        `fmc_pilot:` IDs)
        AND splits the `n_draw` production rows evenly across `num_shards` output shard files (`<=
        400K` docs/shard)
        plus `<prefix>_manifest.json` and `<prefix>_metadata.jsonl`.
      - When `workers > 1`, parallelizes per-parquet scanning + BPE counting across zero-torch
      spawned
        workers and merges in strict `pq_idx = 0..N-1` order for 100% bit-for-bit parity with
        `workers == 1`.
    """
    import pyarrow.parquet as pq

    if not parquet_paths:
        raise ValueError("parquet_paths must be non-empty")
    if n_draw <= 0:
        raise ValueError(f"n_draw must be positive (got {n_draw!r})")
    if pilot_n < 0:
        raise ValueError(f"pilot_n must be non-negative (got {pilot_n!r})")
    if type(workers) is not int or workers < 1:
        raise ValueError(f"workers must be a positive integer (got {workers!r})")

    eff_enable_thinking = bool(enable_thinking)
    eff_max_comp = (
        max(256, int(max_completion_tokens)) if eff_enable_thinking else int(max_completion_tokens)
    )

    resolved_shards = max(1, math.ceil(n_draw / 250_000)) if num_shards is None else int(num_shards)
    if resolved_shards <= 0:
        raise ValueError(f"num_shards must be positive (got {resolved_shards!r})")
    if math.ceil(n_draw / resolved_shards) > 400_000:
        raise ValueError(
            f"num_shards={resolved_shards} puts {math.ceil(n_draw / resolved_shards):,} docs/shard "
            f"> 400,000 RAM ceiling"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    n_parquets = len(parquet_paths)
    base_pq_quota, rem_pq = divmod(n_draw, n_parquets)
    base_pilot_q, rem_pilot = divmod(pilot_n, n_parquets)
    docs_per_shard_cap = math.ceil(n_draw / resolved_shards)

    writer = _ComplementStreamWriter(
        out_dir,
        prefix=prefix,
        resolved_shards=resolved_shards,
        docs_per_shard_cap=docs_per_shard_cap,
        pilot_n=pilot_n,
        max_prompt_tokens=max_prompt_tokens,
        eff_max_comp=eff_max_comp,
        eff_enable_thinking=eff_enable_thinking,
        exact_bpe=exact_bpe,
        base_dir=base_dir,
        eager_tokenizer=(workers == 1),
    )

    total_scanned = 0
    total_clean_seen = 0
    tmp_dir: Path | None = None
    try:
        if workers == 1:
            seen_doc_keys: set[str] = set()
            for pq_idx, ppath in enumerate(parquet_paths):
                pq_quota = base_pq_quota + (1 if pq_idx < rem_pq else 0)
                pq_pilot_quota = base_pilot_q + (1 if pq_idx < rem_pilot else 0)
                pq_emitted = 0
                pq_pilot_emitted = 0

                pf = pq.ParquetFile(ppath)
                # Determine uniform acceptance threshold for this parquet so rows are drawn evenly
                # across the entire file.
                # Include a +32 minimum cushion alongside 1.60x oversampling so small per-shard
                # quotas never suffer
                # Poisson starvation, plus a deterministic streaming fallback pass if a shard has
                # lower clean rate.
                est_rows = max(1, pf.metadata.num_rows)
                est_clean = max(1, int(est_rows * 0.85))
                target_total = pq_quota + pq_pilot_quota
                oversample = max(target_total + 32, math.ceil(target_total * 1.60))
                accept_prob = min(1.0, oversample / est_clean)
                hash_cutoff = int(accept_prob * (1 << 32))
                pilot_cutoff = (
                    int((pq_pilot_quota / max(1, target_total)) * (1 << 32))
                    if pq_pilot_quota > 0
                    else 0
                )

                def _scan_parquet_pass(
                    fallback_pass: bool,
                    *,
                    _pf: Any = pf,
                    _pq_idx: int = pq_idx,
                    _pq_quota: int = pq_quota,
                    _pq_pilot_quota: int = pq_pilot_quota,
                    _hash_cutoff: int = hash_cutoff,
                    _pilot_cutoff: int = pilot_cutoff,
                ) -> None:
                    """Scan one parquet file serially: hashed draw or fallback pass."""
                    nonlocal pq_emitted, pq_pilot_emitted, total_scanned, total_clean_seen
                    row_offset = 0
                    for batch in _pf.iter_batches(batch_size=2048, columns=["text", "url"]):
                        texts = batch.column("text").to_pylist()
                        urls = batch.column("url").to_pylist()
                        for text, url in zip(texts, urls, strict=True):
                            cur_row = row_offset
                            row_offset += 1
                            if pq_emitted >= _pq_quota and pq_pilot_emitted >= _pq_pilot_quota:
                                return
                            if not fallback_pass:
                                total_scanned += 1
                            if not isinstance(text, str) or not text:
                                continue
                            url_s = url if isinstance(url, str) else ""
                            h_bytes = sha256(f"{seed}:{_pq_idx}:{cur_row}".encode()).digest()
                            h_val = int.from_bytes(h_bytes[:4], "big")
                            if not fallback_pass and h_val >= _hash_cutoff:
                                continue
                            if fallback_pass and h_val < _hash_cutoff:
                                continue
                            if not keep_finemath_complement_clean(text, {"url": url_s}):
                                continue
                            total_clean_seen += 1
                            dk = _doc_key(text)
                            if dk in seen_doc_keys:
                                continue
                            seen_doc_keys.add(dk)

                            prompt = _make_finemath_complement_prompt(text)
                            h_pilot = int.from_bytes(h_bytes[4:8], "big")
                            want_pilot = (
                                writer.pilot_file is not None
                                and pq_pilot_emitted < _pq_pilot_quota
                                and (pq_emitted >= _pq_quota or h_pilot < _pilot_cutoff)
                            )
                            if want_pilot:
                                writer.emit_pilot(
                                    pq_idx=_pq_idx, cur_row=cur_row, dk=dk, prompt=prompt
                                )
                                pq_pilot_emitted += 1
                                continue

                            if pq_emitted < _pq_quota:
                                writer.emit_main(
                                    pq_idx=_pq_idx,
                                    cur_row=cur_row,
                                    dk=dk,
                                    host=_extract_host(url_s),
                                    char_len=len(text),
                                    prompt=prompt,
                                    text=text,
                                )
                                pq_emitted += 1

                _scan_parquet_pass(fallback_pass=False)
                if (pq_emitted < pq_quota or pq_pilot_emitted < pq_pilot_quota) and hash_cutoff < (
                    1 << 32
                ):
                    _scan_parquet_pass(fallback_pass=True)
                writer.flush()
            writer.flush()
        else:
            from scripts.data_audit._qwen_emit_worker import (
                _emit_complement_parquet_worker,
            )

            tmp_dir = out_dir / ".tmp_emit"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tok_base_dir = _resolve_tokenizer_base_dir(base_dir) if exact_bpe else None
            seen_doc_keys_bytes: set[bytes] = set()

            def _make_task(idx: int) -> dict[str, Any]:
                """The task of the worker that scans one parquet file, with its quotas."""
                return {
                    "pq_idx": idx,
                    "parquet_path": str(parquet_paths[idx]),
                    "tmp_path": str(tmp_dir / f"pq_{idx:04d}.jsonl"),
                    "pq_quota": base_pq_quota + (1 if idx < rem_pq else 0),
                    "pq_pilot_quota": base_pilot_q + (1 if idx < rem_pilot else 0),
                    "seed": seed,
                    "exact_bpe": exact_bpe,
                }

            with _iter_ordered_parquet_pool(
                n_parquets,
                workers=workers,
                make_task=_make_task,
                worker_fn=_emit_complement_parquet_worker,
                tok_base_dir=tok_base_dir,
                exact_bpe=exact_bpe,
            ) as ordered_results:
                for pq_idx, res in ordered_results:
                    pq_quota = base_pq_quota + (1 if pq_idx < rem_pq else 0)
                    pq_pilot_quota = base_pilot_q + (1 if pq_idx < rem_pilot else 0)
                    pq_emitted = 0
                    pq_pilot_emitted = 0
                    last_pass_id = -1
                    last_cur_row = -1
                    tmp_path = Path(res["tmp_path"])

                    try:
                        with tmp_path.open("rb") as tfh:
                            for raw_line in tfh:
                                if pq_emitted >= pq_quota and pq_pilot_emitted >= pq_pilot_quota:
                                    break
                                if not raw_line.strip():
                                    continue
                                (
                                    pass_id,
                                    cur_row,
                                    h_pilot_ok,
                                    dk,
                                    host,
                                    char_len,
                                    tok_count,
                                    prompt,
                                ) = json.loads(raw_line)
                                dk_bytes = bytes.fromhex(dk)
                                if dk_bytes in seen_doc_keys_bytes:
                                    continue
                                seen_doc_keys_bytes.add(dk_bytes)

                                want_pilot = (
                                    writer.pilot_file is not None
                                    and pq_pilot_emitted < pq_pilot_quota
                                    and (pq_emitted >= pq_quota or bool(h_pilot_ok))
                                )
                                if want_pilot:
                                    writer.emit_pilot(
                                        pq_idx=pq_idx, cur_row=int(cur_row), dk=dk, prompt=prompt
                                    )
                                    pq_pilot_emitted += 1
                                    last_pass_id = int(pass_id)
                                    last_cur_row = int(cur_row)
                                    continue

                                if pq_emitted < pq_quota:
                                    writer.emit_main(
                                        pq_idx=pq_idx,
                                        cur_row=int(cur_row),
                                        dk=dk,
                                        host=host,
                                        char_len=int(char_len),
                                        prompt=prompt,
                                        token_count=int(tok_count),
                                    )
                                    pq_emitted += 1
                                    last_pass_id = int(pass_id)
                                    last_cur_row = int(cur_row)
                    finally:
                        tmp_path.unlink(missing_ok=True)

                    # Rare reserve-exhaustion fallback (>5% cross-parquet duplicates on this
                    # parquet):
                    # resume exact serial scan strictly after the worker's stop position.
                    if (pq_emitted < pq_quota or pq_pilot_emitted < pq_pilot_quota) and res[
                        "stopped_early"
                    ]:
                        pf = pq.ParquetFile(parquet_paths[pq_idx])
                        hash_cutoff = int(res["hash_cutoff"])
                        pilot_cutoff = int(res["pilot_cutoff"])
                        stop_pass = int(res["stop_pass"])
                        stop_row = int(res["stop_row"])

                        def _resume_serial_pass(
                            pass_id: int,
                            min_row_exclusive: int,
                            *,
                            _pf: Any = pf,
                            _pq_idx: int = pq_idx,
                            _pq_quota: int = pq_quota,
                            _pq_pilot_quota: int = pq_pilot_quota,
                            _hash_cutoff: int = hash_cutoff,
                            _pilot_cutoff: int = pilot_cutoff,
                        ) -> None:
                            """Continue a worker's scan serially after its stop position."""
                            nonlocal pq_emitted, pq_pilot_emitted, last_pass_id, last_cur_row
                            fallback_pass = pass_id == 1
                            row_offset = 0
                            for batch in _pf.iter_batches(batch_size=2048, columns=["text", "url"]):
                                texts = batch.column("text").to_pylist()
                                urls = batch.column("url").to_pylist()
                                for text, url in zip(texts, urls, strict=True):
                                    cur_row = row_offset
                                    row_offset += 1
                                    if cur_row <= min_row_exclusive:
                                        continue
                                    if (
                                        pq_emitted >= _pq_quota
                                        and pq_pilot_emitted >= _pq_pilot_quota
                                    ):
                                        return
                                    if not isinstance(text, str) or not text:
                                        continue
                                    url_s = url if isinstance(url, str) else ""
                                    h_bytes = sha256(
                                        f"{seed}:{_pq_idx}:{cur_row}".encode()
                                    ).digest()
                                    h_val = int.from_bytes(h_bytes[:4], "big")
                                    if not fallback_pass and h_val >= _hash_cutoff:
                                        continue
                                    if fallback_pass and h_val < _hash_cutoff:
                                        continue
                                    if not keep_finemath_complement_clean(text, {"url": url_s}):
                                        continue
                                    dk = _doc_key(text)
                                    dk_bytes = bytes.fromhex(dk)
                                    if dk_bytes in seen_doc_keys_bytes:
                                        continue
                                    seen_doc_keys_bytes.add(dk_bytes)

                                    prompt = _make_finemath_complement_prompt(text)
                                    h_pilot = int.from_bytes(h_bytes[4:8], "big")
                                    want_pilot = (
                                        writer.pilot_file is not None
                                        and pq_pilot_emitted < _pq_pilot_quota
                                        and (pq_emitted >= _pq_quota or h_pilot < _pilot_cutoff)
                                    )
                                    if want_pilot:
                                        writer.emit_pilot(
                                            pq_idx=_pq_idx, cur_row=cur_row, dk=dk, prompt=prompt
                                        )
                                        pq_pilot_emitted += 1
                                        last_pass_id = pass_id
                                        last_cur_row = cur_row
                                        continue

                                    if pq_emitted < _pq_quota:
                                        writer.emit_main(
                                            pq_idx=_pq_idx,
                                            cur_row=cur_row,
                                            dk=dk,
                                            host=_extract_host(url_s),
                                            char_len=len(text),
                                            prompt=prompt,
                                            text=text,
                                        )
                                        pq_emitted += 1
                                        last_pass_id = pass_id
                                        last_cur_row = cur_row

                        if stop_pass == 0:
                            _resume_serial_pass(0, stop_row)
                            if (
                                pq_emitted < pq_quota or pq_pilot_emitted < pq_pilot_quota
                            ) and hash_cutoff < (1 << 32):
                                _resume_serial_pass(1, -1)
                        else:
                            _resume_serial_pass(1, stop_row)
                        writer.flush()

                    # Exact serial total_scanned parity:
                    # - If target_total == 0, serial returns at cur_row=0 before incrementing
                    # total_scanned.
                    # - If quota was filled during pass 0 at last_cur_row, serial scanned
                    # 0..last_cur_row (last_cur_row + 1).
                    # - Otherwise pass 0 scanned every row in the parquet (est_rows), and pass 1
                    # does not increment total_scanned.
                    target_total = pq_quota + pq_pilot_quota
                    if target_total > 0:
                        if (
                            pq_emitted >= pq_quota
                            and pq_pilot_emitted >= pq_pilot_quota
                            and last_pass_id == 0
                        ):
                            total_scanned += last_cur_row + 1
                        else:
                            total_scanned += int(res["est_rows"])
    finally:
        writer.close()
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    shard_entries: list[dict[str, Any]] = []
    for s_idx in range(resolved_shards):
        if writer.shard_counts[s_idx] == 0:
            writer.shard_paths[s_idx].unlink(missing_ok=True)
            continue
        shard_entries.append(
            {
                "shard_index": len(shard_entries),
                "path": str(writer.shard_paths[s_idx]),
                "queue_sha256": writer.shard_hashers[s_idx].hexdigest(),
                "case_count": writer.shard_counts[s_idx],
                "enable_thinking": eff_enable_thinking,
                "max_prompt_tokens_total": writer.shard_counts[s_idx] * int(max_prompt_tokens),
                "max_completion_tokens_total": writer.shard_counts[s_idx] * eff_max_comp,
            }
        )

    manifest: dict[str, Any] = {
        "schema": "qwen-finemath-complement-sharded-queue-manifest-v1",
        "streaming_emitter": True,
        "exact_bpe": exact_bpe,
        "prompt_mode": FINEMATH_COMPLEMENT_PROMPT_MODE,
        "worker_queue_mode": FINEMATH_PROMPT_MODE,
        "enable_thinking": eff_enable_thinking,
        "requested_n_draw": n_draw,
        "total_docs": writer.total_emitted,
        "total_scanned_rows": total_scanned,
        "num_source_parquets": n_parquets,
        "num_shards": len(shard_entries),
        "max_docs_per_shard_observed": max((e["case_count"] for e in shard_entries), default=0),
        "max_prompt_tokens_total": sum(e["max_prompt_tokens_total"] for e in shard_entries),
        "max_completion_tokens_total": sum(e["max_completion_tokens_total"] for e in shard_entries),
        "metadata_path": str(writer.meta_path),
        "metadata_sha256": writer.meta_hasher.hexdigest(),
        "pilot": (
            {
                "path": str(writer.pilot_path),
                "queue_sha256": writer.pilot_hasher.hexdigest(),
                "case_count": writer.pilot_count,
                "enable_thinking": eff_enable_thinking,
                "max_prompt_tokens_total": writer.pilot_count * int(max_prompt_tokens),
                "max_completion_tokens_total": writer.pilot_count * eff_max_comp,
            }
            if pilot_n > 0
            else None
        ),
        "shards": shard_entries,
    }
    manifest_path = out_dir / f"{prefix}_manifest.json"
    m_info = _write_json(manifest_path, manifest)
    manifest["manifest_path"] = m_info["path"]
    manifest["manifest_sha256"] = m_info["sha256"]
    return manifest


def stream_emit_finemath_checked_queue(
    parquet_paths: list[Path],
    out_dir: Path,
    *,
    max_docs: int | None = None,
    max_prompt_tokens: int = 3_072,
    max_completion_tokens: int = 96,
    enable_thinking: bool = False,
    exact_bpe: bool = True,
    base_dir: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Stream FineMath parquets row-by-row to emit checked FineMath queue + metadata
    manifest."""
    import pyarrow.parquet as pq

    if type(workers) is not int or workers < 1:
        raise ValueError(f"workers must be a positive integer (got {workers!r})")

    eff_enable_thinking = bool(enable_thinking)
    eff_max_comp = (
        max(256, int(max_completion_tokens)) if eff_enable_thinking else int(max_completion_tokens)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / "finemath_checked_prod.jsonl"
    m_path = out_dir / "finemath_checked_metadata.jsonl"

    if workers == 1 or not parquet_paths:
        seen: set[str] = set()
        with q_path.open("wb") as qf, m_path.open("wb") as mf:
            writer = _CheckedStreamWriter(
                qf,
                mf,
                max_prompt_tokens=max_prompt_tokens,
                eff_max_comp=eff_max_comp,
                eff_enable_thinking=eff_enable_thinking,
                exact_bpe=exact_bpe,
                base_dir=base_dir,
                eager_tokenizer=True,
            )
            for pq_idx, ppath in enumerate(parquet_paths):
                pf = pq.ParquetFile(ppath)
                row_offset = 0
                for batch in pf.iter_batches(batch_size=2048, columns=["text", "url"]):
                    for text, url in zip(
                        batch.column("text").to_pylist(),
                        batch.column("url").to_pylist(),
                        strict=True,
                    ):
                        cur_row = row_offset
                        row_offset += 1
                        if max_docs is not None and writer.emitted >= max_docs:
                            break
                        if not isinstance(text, str) or not text:
                            continue
                        url_s = url if isinstance(url, str) else ""
                        if not keep_finemath_checked_clean(text, {"url": url_s}):
                            continue
                        dk = _doc_key(text)
                        if dk in seen:
                            continue
                        seen.add(dk)
                        writer.emit(
                            pq_idx=pq_idx,
                            cur_row=cur_row,
                            dk=dk,
                            host=_extract_host(url_s),
                            char_len=len(text),
                            prompt=_make_finemath_prompt(text),
                            text=text,
                        )
                    if max_docs is not None and writer.emitted >= max_docs:
                        break
                writer.flush()
                if max_docs is not None and writer.emitted >= max_docs:
                    break
            writer.flush()
    else:
        from scripts.data_audit._qwen_emit_worker import _emit_checked_parquet_worker

        n_parquets = len(parquet_paths)
        tok_base_dir = _resolve_tokenizer_base_dir(base_dir) if exact_bpe else None
        tmp_dir = out_dir / ".tmp_emit"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        seen_bytes: set[bytes] = set()

        def _make_checked_task(idx: int) -> dict[str, Any]:
            """The task of the worker that scans one parquet file."""
            return {
                "pq_idx": idx,
                "parquet_path": str(parquet_paths[idx]),
                "tmp_path": str(tmp_dir / f"chk_{idx:04d}.jsonl"),
                "exact_bpe": exact_bpe,
                "max_docs": max_docs,
            }

        try:
            with q_path.open("wb") as qf, m_path.open("wb") as mf:
                writer = _CheckedStreamWriter(
                    qf,
                    mf,
                    max_prompt_tokens=max_prompt_tokens,
                    eff_max_comp=eff_max_comp,
                    eff_enable_thinking=eff_enable_thinking,
                    exact_bpe=exact_bpe,
                    base_dir=base_dir,
                    eager_tokenizer=False,
                )

                def _reached_max_docs() -> bool:
                    return max_docs is not None and writer.emitted >= max_docs

                with _iter_ordered_parquet_pool(
                    n_parquets,
                    workers=workers,
                    make_task=_make_checked_task,
                    worker_fn=_emit_checked_parquet_worker,
                    tok_base_dir=tok_base_dir,
                    exact_bpe=exact_bpe,
                    should_stop=_reached_max_docs,
                ) as ordered_results:
                    for pq_idx, res in ordered_results:
                        tmp_path = Path(res["tmp_path"])
                        try:
                            with tmp_path.open("rb") as tfh:
                                for raw_line in tfh:
                                    if _reached_max_docs():
                                        break
                                    if not raw_line.strip():
                                        continue
                                    cur_row, dk, host, char_len, tok_count, prompt = json.loads(
                                        raw_line
                                    )
                                    dk_bytes = bytes.fromhex(dk)
                                    if dk_bytes in seen_bytes:
                                        continue
                                    seen_bytes.add(dk_bytes)
                                    writer.emit(
                                        pq_idx=pq_idx,
                                        cur_row=int(cur_row),
                                        dk=dk,
                                        host=host,
                                        char_len=int(char_len),
                                        prompt=prompt,
                                        token_count=int(tok_count),
                                    )
                        finally:
                            tmp_path.unlink(missing_ok=True)

                        # Rare fallback if max_docs cap + cross-parquet duplicates exhausted worker
                        # reserve
                        if (
                            max_docs is not None
                            and writer.emitted < max_docs
                            and res.get("stopped_early")
                        ):
                            pf = pq.ParquetFile(parquet_paths[pq_idx])
                            stop_row = int(res["stop_row"])
                            row_offset = 0
                            for batch in pf.iter_batches(batch_size=2048, columns=["text", "url"]):
                                for text, url in zip(
                                    batch.column("text").to_pylist(),
                                    batch.column("url").to_pylist(),
                                    strict=True,
                                ):
                                    cur_row = row_offset
                                    row_offset += 1
                                    if cur_row <= stop_row:
                                        continue
                                    if writer.emitted >= max_docs:
                                        break
                                    if not isinstance(text, str) or not text:
                                        continue
                                    url_s = url if isinstance(url, str) else ""
                                    if not keep_finemath_checked_clean(text, {"url": url_s}):
                                        continue
                                    dk = _doc_key(text)
                                    dk_bytes = bytes.fromhex(dk)
                                    if dk_bytes in seen_bytes:
                                        continue
                                    seen_bytes.add(dk_bytes)
                                    writer.emit(
                                        pq_idx=pq_idx,
                                        cur_row=cur_row,
                                        dk=dk,
                                        host=_extract_host(url_s),
                                        char_len=len(text),
                                        prompt=_make_finemath_prompt(text),
                                        text=text,
                                    )
                                if writer.emitted >= max_docs:
                                    break
                            writer.flush()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest = {
        "schema": "qwen-finemath-checked-queue-manifest-v1",
        "exact_bpe": exact_bpe,
        "path": str(q_path),
        "queue_sha256": writer.q_hasher.hexdigest(),
        "case_count": writer.emitted,
        "enable_thinking": eff_enable_thinking,
        "max_prompt_tokens_total": writer.emitted * int(max_prompt_tokens),
        "max_completion_tokens_total": writer.emitted * eff_max_comp,
        "metadata_path": str(m_path),
        "metadata_sha256": writer.m_hasher.hexdigest(),
    }
    m_info = _write_json(out_dir / "finemath_checked_manifest.json", manifest)
    manifest["manifest_path"] = m_info["path"]
    return manifest


# ===========================================================================
# Section 3: CLI Subcommands (emit-check, emit-queues, rearm-queue)
# ===========================================================================


def cmd_emit_check(args: argparse.Namespace) -> dict[str, Any]:
    """Handle the `emit-check` subcommand by writing check benchmarks and worker queues."""
    out_cands_arg = getattr(args, "out_candidates_jsonl", None)
    if out_cands_arg is not None:
        if args.lane != "python_synth":
            raise ValueError(
                "--out-candidates-jsonl in emit-check is only supported with --lane python_synth"
            )
        if getattr(args, "python_synth_benchmark", None) or getattr(args, "benchmark", None):
            raise ValueError(
                "--out-candidates-jsonl cannot be combined with a prebuilt benchmark in emit-check"
            )
    lanes = list(ALL_LANES) if args.lane == "all" else [args.lane]
    base_dir = Path(args.base_dir).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: dict[str, Any] = {}

    fm_sources_cache: (
        tuple[
            list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
        ]
        | None
    ) = None

    def _get_fm_sources() -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
    ]:
        """Collect the FineMath check sources once and reuse them."""
        nonlocal fm_sources_cache
        if fm_sources_cache is None:
            fm_sources_cache = collect_canonical_finemath_benchmark_sources(base_dir)
        return fm_sources_cache

    for lane in lanes:
        if lane == "finemath_complement":
            from scripts.data_audit.qwen_finemath_complement_check import (
                write_finemath_complement_worker_queue,
            )

            _, comp_docs, fw_noise, gsm_docs = _get_fm_sources()
            bench = build_canonical_finemath_complement_benchmark(
                base_dir,
                seed=args.seed,
                complement_finemath_docs=comp_docs,
                gsm8k_docs=gsm_docs,
                fineweb_noise_docs=fw_noise,
            )
            b_info = _write_json(out_dir / "finemath_complement_check.json", bench)
            comp_items = [(c["case_id"], c["document"]) for c in bench["cases"]]
            q_info = write_finemath_complement_worker_queue(
                comp_items,
                out_dir / "finemath_complement_check.jsonl",
                enable_thinking=False,
            )
            q_true_info = write_finemath_complement_worker_queue(
                comp_items,
                out_dir / "finemath_complement_check_think_true.jsonl",
                enable_thinking=True,
                max_completion_tokens=384,
            )
            emitted["finemath_complement"] = {
                "benchmark": b_info,
                "benchmark_sha256": bench["benchmark_sha256"],
                "case_count": len(bench["cases"]),
                "queue": q_info,
                "queue_think_true": q_true_info,
            }
        elif lane == "finemath_checked":
            from scripts.data_audit.qwen_finemath_check import (
                write_finemath_worker_queue,
            )

            chk_docs, _, fw_noise, gsm_docs = _get_fm_sources()
            bench = build_canonical_finemath_checked_benchmark(
                base_dir,
                seed=args.seed,
                checked_finemath_docs=chk_docs,
                gsm8k_docs=gsm_docs,
                fineweb_noise_docs=fw_noise,
            )
            b_info = _write_json(out_dir / "finemath_checked_check.json", bench)
            chk_items = [(c["case_id"], c["document"]) for c in bench["cases"]]
            q_info = write_finemath_worker_queue(
                chk_items,
                out_dir / "finemath_checked_check.jsonl",
                enable_thinking=False,
            )
            q_true_info = write_finemath_worker_queue(
                chk_items,
                out_dir / "finemath_checked_check_think_true.jsonl",
                enable_thinking=True,
                max_completion_tokens=384,
            )
            emitted["finemath_checked"] = {
                "benchmark": b_info,
                "benchmark_sha256": bench["benchmark_sha256"],
                "case_count": len(bench["cases"]),
                "queue": q_info,
                "queue_think_true": q_true_info,
            }
        elif lane in ("tinygsm", "python_synth"):
            lane_bench = (
                getattr(args, "tinygsm_benchmark", None)
                if lane == "tinygsm"
                else getattr(args, "python_synth_benchmark", None)
            ) or args.benchmark
            out_cands = getattr(args, "out_candidates_jsonl", None)
            chk_workers = getattr(args, "workers", 8)
            b_info: dict[str, Any] | None = None
            cand_meta_info: dict[str, Any] | None = None
            if lane_bench:
                bench = json.loads(Path(lane_bench).read_text(encoding="utf-8"))
            elif lane == "tinygsm":
                bench = build_canonical_tinygsm_check_benchmark(
                    base_dir, seed=args.seed, workers=chk_workers
                )
                b_info = _write_json(out_dir / "tinygsm_check.json", bench)
            else:
                bench, cand_rows = build_canonical_python_synth_benchmark_and_candidates(
                    base_dir,
                    seed=args.seed,
                    workers=chk_workers,
                    build_candidates=bool(out_cands),
                )
                b_info = _write_json(out_dir / "python_synth_check.json", bench)
                if out_cands:
                    cand_meta_info = _write_jsonl_rows(Path(out_cands), cand_rows)
            if lane == "tinygsm":
                from scripts.data_audit.qwen_tinygsm_check import (
                    write_tinygsm_worker_queue,
                )

                items = [(c["case_id"], c["question"]) for c in bench["cases"]]
                tg_think_comp = getattr(args, "max_completion_tokens", None) or 1024
                q_false = write_tinygsm_worker_queue(
                    items,
                    out_dir / "tinygsm_check_think_false.jsonl",
                    enable_thinking=False,
                    max_completion_tokens=96,
                )
                q_true = write_tinygsm_worker_queue(
                    items,
                    out_dir / "tinygsm_check_think_true.jsonl",
                    enable_thinking=True,
                    max_completion_tokens=tg_think_comp,
                )
            else:
                from scripts.data_audit.qwen_python_synth_check import (
                    write_python_synth_worker_queue,
                )

                items = [
                    (
                        c["case_id"],
                        c["problem"],
                        c["python_code"] if "python_code" in c else c["code"],
                    )
                    for c in bench["cases"]
                ]
                py_think_comp = getattr(args, "max_completion_tokens", None) or 1536
                q_false = write_python_synth_worker_queue(
                    items,
                    out_dir / "python_synth_check_think_false.jsonl",
                    enable_thinking=False,
                    max_completion_tokens=96,
                )
                q_true = write_python_synth_worker_queue(
                    items,
                    out_dir / "python_synth_check_think_true.jsonl",
                    enable_thinking=True,
                    max_completion_tokens=py_think_comp,
                )
            lane_rec: dict[str, Any] = {
                "benchmark_sha256": bench.get("benchmark_sha256"),
                "case_count": len(bench["cases"]),
                "queue_think_false": q_false,
                "queue_think_true": q_true,
            }
            if b_info is not None:
                lane_rec["benchmark"] = b_info
            if cand_meta_info is not None:
                lane_rec["candidates_metadata"] = cand_meta_info
            emitted[lane] = lane_rec

    summary = {"schema": CLI_SCHEMA, "command": "emit-check", "lanes": emitted}
    _write_json(out_dir / "emit_check_manifest.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Subcommand 2: emit-queues
# ---------------------------------------------------------------------------


def cmd_emit_queues(args: argparse.Namespace) -> dict[str, Any]:
    """Handle the `emit-queues` subcommand by streaming production scoring queues and metadata."""
    out_cands_arg = getattr(args, "out_candidates_jsonl", None)
    if out_cands_arg is not None:
        if args.lane not in ("tinygsm", "python_synth"):
            raise ValueError(
                "--out-candidates-jsonl in emit-queues is only supported with --lane tinygsm or "
                "--lane python_synth"
            )
        pre_cands = (
            getattr(args, "tinygsm_candidates_jsonl", None)
            if args.lane == "tinygsm"
            else getattr(args, "python_synth_candidates_jsonl", None)
        ) or getattr(args, "candidates_jsonl", None)
        if pre_cands is not None:
            raise ValueError(
                "--out-candidates-jsonl cannot be combined with pre-extracted candidates input in "
                "emit-queues"
            )
    lanes = list(ALL_LANES) if args.lane == "all" else [args.lane]
    base_dir = Path(args.base_dir).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: dict[str, Any] = {}

    fm_root = base_dir / "raw" / "HuggingFaceTB--finemath" / "finemath-4plus" / "train"
    for lane in lanes:
        if lane == "finemath_complement":
            parquets = sorted(fm_root.glob("*.parquet"))
            if not parquets:
                raise RuntimeError(f"FineMath parquets not found under {fm_root}")
            emitted["finemath_complement"] = stream_emit_finemath_complement_queues(
                parquets,
                out_dir / "finemath_complement",
                n_draw=args.n_draw,
                num_shards=args.num_shards,
                pilot_n=args.pilot_n,
                seed=args.seed,
                enable_thinking=args.enable_thinking,
                exact_bpe=args.exact_bpe,
                base_dir=base_dir,
                workers=args.workers,
            )
        elif lane == "finemath_checked":
            parquets = sorted(fm_root.glob("*.parquet"))
            if not parquets:
                raise RuntimeError(f"FineMath parquets not found under {fm_root}")
            emitted["finemath_checked"] = stream_emit_finemath_checked_queue(
                parquets,
                out_dir / "finemath_checked",
                max_docs=args.max_finemath_checked_docs,
                enable_thinking=args.enable_thinking,
                exact_bpe=args.exact_bpe,
                base_dir=base_dir,
                workers=args.workers,
            )
        elif lane in ("tinygsm", "python_synth"):
            lane_cands = (
                getattr(args, "tinygsm_candidates_jsonl", None)
                if lane == "tinygsm"
                else getattr(args, "python_synth_candidates_jsonl", None)
            ) or args.candidates_jsonl
            out_cands = getattr(args, "out_candidates_jsonl", None)
            if not lane_cands:
                auto_meta = Path(out_cands) if out_cands else (out_dir / f"{lane}_metadata.jsonl")
                if lane == "tinygsm":
                    emit_tinygsm_candidates_jsonl(
                        base_dir,
                        auto_meta,
                        seed=args.seed,
                        workers=args.workers,
                    )
                else:
                    _, cand_rows = build_canonical_python_synth_benchmark_and_candidates(
                        base_dir,
                        seed=args.seed,
                        workers=args.workers,
                        build_candidates=True,
                    )
                    _write_jsonl_rows(auto_meta, cand_rows)
                lane_cands = auto_meta
            rows = _load_jsonl(Path(lane_cands))
            if lane == "tinygsm":
                from scripts.data_audit.qwen_tinygsm_check import (
                    write_tinygsm_worker_queue,
                )

                items = [(r["row_id"], r["question"]) for r in rows]
                tg_comp = getattr(args, "max_completion_tokens", None) or (
                    1024 if args.enable_thinking else 96
                )
                q = write_tinygsm_worker_queue(
                    items,
                    out_dir / "tinygsm_prod.jsonl",
                    enable_thinking=args.enable_thinking,
                    max_completion_tokens=tg_comp,
                )
            else:
                from scripts.data_audit.qwen_python_synth_check import (
                    write_python_synth_worker_queue,
                )

                items = [
                    (r["row_id"], r["problem"], r["code"] if "code" in r else r["python_code"])
                    for r in rows
                ]
                py_comp = getattr(args, "max_completion_tokens", None) or (
                    1536 if args.enable_thinking else 96
                )
                q = write_python_synth_worker_queue(
                    items,
                    out_dir / "python_synth_prod.jsonl",
                    enable_thinking=args.enable_thinking,
                    max_completion_tokens=py_comp,
                )
            emitted[lane] = q

    summary = {"schema": CLI_SCHEMA, "command": "emit-queues", "lanes": emitted}
    _write_json(out_dir / "emit_queues_manifest.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Subcommand 2.5: rearm-queue (O(1)-RAM isolated thinking/completion re-arm)
# ---------------------------------------------------------------------------


def _rearm_single_jsonl(
    src_path: Path,
    dst_path: Path,
    *,
    enable_thinking: bool,
    max_completion_tokens: int,
) -> dict[str, Any]:
    """Stream one JSONL queue in O(1) RAM, mutating only enable_thinking and
    max_completion_tokens."""
    if not src_path.is_file():
        raise ValueError(f"input queue file not found: {src_path}")
    if dst_path.resolve() == src_path.resolve():
        raise ValueError(
            f"rearm-queue must write to a new isolated directory (refusing in-place overwrite of "
            f"{src_path})"
        )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = sha256()
    case_count = 0
    prompt_total = 0
    comp_total = 0
    eff_think = bool(enable_thinking)
    eff_comp = int(max_completion_tokens)
    with src_path.open("rb") as in_fh, dst_path.open("wb") as out_fh:
        for raw_line in in_fh:
            if not raw_line.strip():
                continue
            row = json.loads(raw_line.decode("utf-8"))
            row["enable_thinking"] = eff_think
            row["max_completion_tokens"] = eff_comp
            out_line = (_json_canonical(row) + "\n").encode("utf-8")
            out_fh.write(out_line)
            hasher.update(out_line)
            case_count += 1
            prompt_total += int(row["max_prompt_tokens"])
            comp_total += eff_comp
    return {
        "path": str(dst_path),
        "queue_sha256": hasher.hexdigest(),
        "case_count": case_count,
        "enable_thinking": eff_think,
        "max_prompt_tokens_total": prompt_total,
        "max_completion_tokens_total": comp_total,
    }


def rearm_queue(
    *,
    out_dir: Path,
    enable_thinking: bool,
    max_completion_tokens: int,
    in_queue: Path | None = None,
    in_manifest: Path | None = None,
) -> dict[str, Any]:
    """Copy a queue, or a sharded manifest and its pilot, into a new directory with new thinking
    and completion caps, streaming line by line."""
    if (in_queue is None) == (in_manifest is None):
        raise ValueError("rearm-queue requires exactly one of --in-queue or --in-manifest")
    if type(max_completion_tokens) is not int or max_completion_tokens <= 0:
        raise ValueError(
            f"max_completion_tokens must be a positive int (got {max_completion_tokens!r})"
        )
    if enable_thinking and max_completion_tokens < 256:
        raise ValueError(
            f"rearm-queue with enable_thinking=True requires max_completion_tokens >= 256 (got "
            f"{max_completion_tokens})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if in_queue is not None:
        dst_path = out_dir / in_queue.name
        meta = _rearm_single_jsonl(
            in_queue,
            dst_path,
            enable_thinking=enable_thinking,
            max_completion_tokens=max_completion_tokens,
        )
        summary = {
            "schema": "qwen-rearm-queue-v1",
            "mode": "single_queue",
            "source_queue": str(in_queue),
            **meta,
        }
        m_info = _write_json(out_dir / "rearm_manifest.json", summary)
        summary["manifest_path"] = m_info["path"]
        summary["manifest_sha256"] = m_info["sha256"]
        return summary

    assert in_manifest is not None
    if not in_manifest.is_file():
        raise ValueError(f"input manifest file not found: {in_manifest}")
    dst_manifest_path = out_dir / in_manifest.name
    if dst_manifest_path.resolve() == in_manifest.resolve():
        raise ValueError(
            f"rearm-queue must write to a new isolated directory (refusing in-place overwrite of "
            f"{in_manifest})"
        )
    orig = json.loads(in_manifest.read_text(encoding="utf-8"))
    updated = dict(orig)
    updated.pop("manifest_path", None)
    updated.pop("manifest_sha256", None)

    def _resolve_manifest_src(raw_path: str) -> Path:
        """Resolve a queue path of a manifest, relative to the manifest if needed."""
        p = Path(raw_path)
        if not p.is_absolute() and not p.is_file():
            candidate = in_manifest.parent / p
            if candidate.is_file():
                return candidate
        return p

    if isinstance(orig.get("shards"), list):
        new_shards: list[dict[str, Any]] = []
        for entry in orig["shards"]:
            src_shard = _resolve_manifest_src(entry["path"])
            dst_shard = out_dir / src_shard.name
            meta = _rearm_single_jsonl(
                src_shard,
                dst_shard,
                enable_thinking=enable_thinking,
                max_completion_tokens=max_completion_tokens,
            )
            new_entry = dict(entry)
            new_entry.update(meta)
            new_shards.append(new_entry)
        updated["shards"] = new_shards
        updated["enable_thinking"] = bool(enable_thinking)
        updated["max_prompt_tokens_total"] = sum(e["max_prompt_tokens_total"] for e in new_shards)
        updated["max_completion_tokens_total"] = sum(
            e["max_completion_tokens_total"] for e in new_shards
        )
        if isinstance(orig.get("pilot"), dict) and orig["pilot"].get("path"):
            src_pilot = _resolve_manifest_src(orig["pilot"]["path"])
            dst_pilot = out_dir / src_pilot.name
            p_meta = _rearm_single_jsonl(
                src_pilot,
                dst_pilot,
                enable_thinking=enable_thinking,
                max_completion_tokens=max_completion_tokens,
            )
            new_pilot = dict(orig["pilot"])
            new_pilot.update(p_meta)
            updated["pilot"] = new_pilot
    elif orig.get("path"):
        src_q = _resolve_manifest_src(orig["path"])
        dst_q = out_dir / src_q.name
        q_meta = _rearm_single_jsonl(
            src_q,
            dst_q,
            enable_thinking=enable_thinking,
            max_completion_tokens=max_completion_tokens,
        )
        updated.update(q_meta)
    else:
        raise ValueError(f"unsupported manifest structure in {in_manifest}")

    # Preserve original metadata_path & metadata_sha256 bit-for-bit.
    if "metadata_path" in orig:
        updated["metadata_path"] = orig["metadata_path"]
    if "metadata_sha256" in orig:
        updated["metadata_sha256"] = orig["metadata_sha256"]

    m_info = _write_json(dst_manifest_path, updated)
    updated["manifest_path"] = m_info["path"]
    updated["manifest_sha256"] = m_info["sha256"]
    return updated


def cmd_rearm_queue(args: argparse.Namespace) -> dict[str, Any]:
    """Handle the `rearm-queue` subcommand by rewriting thinking and completion-cap fields."""
    return rearm_queue(
        out_dir=Path(args.out_dir),
        enable_thinking=args.enable_thinking,
        max_completion_tokens=args.max_completion_tokens,
        in_queue=args.in_queue,
        in_manifest=args.in_manifest,
    )


# ---------------------------------------------------------------------------
# Subcommand 3: compile
# ---------------------------------------------------------------------------

# ===========================================================================
# Section 4: Artifact Compilation & CLI Entrypoint
# ===========================================================================


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries, skipping blank lines."""
    rows: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        for raw_line in fh:
            if raw_line.strip():
                rows.append(json.loads(raw_line.decode("utf-8")))
    return rows


def _read_receipt_thinking_budget(receipt_path: Path | None) -> int | None:
    """Read optional integer `thinking_budget` from a qwen-selection-v1 reply log run header."""
    if receipt_path is None or not receipt_path.is_file():
        return None
    with receipt_path.open("rb") as fh:
        for raw_line in fh:
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line.decode("utf-8"))
            except ValueError:
                return None
            if rec.get("event") in ("run", "start"):
                tb = rec.get("thinking_budget")
                if type(tb) is int and tb > 0:
                    return tb
            return None
    return None


def _compile_tinygsm(
    *,
    allow_dir: Path,
    active_params: int,
    check_benchmark: Path | None,
    check_receipt: Path | None,
    ab_check_receipt: Path | None,
    prod_receipt: Path | None,
    metadata: Path | None,
    target_dose: int,
    oversupplied_val_fraction: float,
    seed: int,
) -> tuple[bool, int, int, dict[str, Any], dict[str, Any] | None]:
    """Verify TinyGSM check + prod reply logs and write its pinned allowlist."""
    from fractions import Fraction

    from scripts.data_audit.qwen_tinygsm_check import (
        evaluate_tinygsm_check,
        load_tinygsm_replies_from_receipt,
    )
    from scripts.data_audit.qwen_tinygsm_prepack import (
        TinyCandidate,
        select_tinygsm_prepack,
    )
    from scripts.data_audit.reviewed_sft_clean import (
        required_datapipe_val_buffer,
        write_pinned_allowlist,
    )

    if not (check_benchmark and check_receipt and prod_receipt and metadata):
        return (
            False,
            0,
            0,
            {"passed": False, "reason": "not_run_fallback_deterministic", "data_flops": 0},
            None,
        )

    _assert_distinct_receipt_paths(
        [
            ("tinygsm_check_receipt", check_receipt),
            ("tinygsm_ab_check_receipt", ab_check_receipt),
            ("tinygsm_prod_receipt", prod_receipt),
        ]
    )
    bench = json.loads(check_benchmark.read_text(encoding="utf-8"))
    chk_replies, chk_usage = load_tinygsm_replies_from_receipt(
        check_receipt, active_params=active_params
    )
    chk_rep = evaluate_tinygsm_check(bench, chk_replies)
    if not chk_rep["passed"]:
        return (
            False,
            0,
            0,
            {
                "passed": False,
                "check_passed": False,
                "failures": chk_rep["failures"],
                "data_flops": 0,
            },
            None,
        )

    prod_replies, prod_usage = load_tinygsm_replies_from_receipt(
        prod_receipt, active_params=active_params
    )
    cands = [
        TinyCandidate(
            row_id=r["row_id"],
            doc_key=r["doc_key"],
            question=r["question"],
            family=r["family"],
            stratum=tuple(r["stratum"]),
            r_code=Fraction(r["r_code"]) if r.get("r_code") is not None else None,
            unbound_convention=bool(r.get("unbound_convention", False)),
            is_known_good=bool(r.get("is_known_good", False)),
            return_source=str(r.get("return_source", "static")),
            has_cryptic_single_letter_vars=bool(r.get("has_cryptic_single_letter_vars", False)),
        )
        for r in _load_jsonl(metadata)
    ]
    dk_by_id = {c.row_id: c.doc_key for c in cands}
    buf_n = required_datapipe_val_buffer(target_dose, oversupplied_val_fraction)
    sel = select_tinygsm_prepack(
        cands,
        prod_replies,
        target_dose=target_dose,
        val_buffer_count=buf_n,
        check_report=chk_rep,
        seed=seed,
    )
    passed = bool(sel["guards_passed"])
    flops = 0
    ab_flops = 0
    allowlist_info: dict[str, Any] | None = None
    if passed:
        if ab_check_receipt is not None:
            _, ab_usage = load_tinygsm_replies_from_receipt(
                ab_check_receipt, active_params=active_params
            )
            ab_flops = int(ab_usage["c_data_flops"])
        flops = int(chk_usage["c_data_flops"]) + int(prod_usage["c_data_flops"])
        allowlist_info = write_pinned_allowlist(
            allow_dir / "tinygsm_allowlist.json",
            [dk_by_id[rid] for rid in sel["selected_row_ids"]],
            val_buffer_keys=[dk_by_id[rid] for rid in sel["val_buffer_row_ids"]],
        )
    status = {
        "passed": passed,
        "check_passed": True,
        "guards_passed": sel["guards_passed"],
        "guard_failures": list(sel.get("guard_failures") or []),
        "data_flops": flops,
        "ab_check_data_flops": ab_flops,
    }
    return passed, flops, ab_flops, status, allowlist_info


def _compile_python_synth(
    *,
    allow_dir: Path,
    active_params: int,
    check_benchmark: Path | None,
    check_receipt: Path | None,
    ab_check_receipt: Path | None,
    prod_receipt: Path | None,
    metadata: Path | None,
    smoltalk_target: int,
    magicoder_target: int,
    oversupplied_val_fraction: float,
    seed: int,
) -> tuple[bool, int, int, int, dict[str, Any], dict[str, dict[str, Any]]]:
    """Verify Python check + prod reply logs and write SmolTalk/Magicoder allowlists."""
    from scripts.data_audit.qwen_python_synth_check import (
        evaluate_python_synth_check,
        load_python_synth_replies_from_receipt,
    )
    from scripts.data_audit.qwen_python_synth_prepack import (
        PythonSynthCandidate,
        select_python_synth_prepack,
    )
    from scripts.data_audit.reviewed_sft_clean import (
        required_datapipe_val_buffer,
        write_pinned_allowlist,
    )

    if not (check_benchmark and check_receipt and prod_receipt and metadata):
        return (
            False,
            0,
            0,
            0,
            {"passed": False, "reason": "not_run_fallback_deterministic", "data_flops": 0},
            {},
        )

    _assert_distinct_receipt_paths(
        [
            ("python_synth_check_receipt", check_receipt),
            ("python_synth_ab_check_receipt", ab_check_receipt),
            ("python_synth_prod_receipt", prod_receipt),
        ]
    )
    bench = json.loads(check_benchmark.read_text(encoding="utf-8"))
    chk_replies, chk_usage = load_python_synth_replies_from_receipt(
        check_receipt, active_params=active_params
    )
    chk_rep = evaluate_python_synth_check(bench, chk_replies)
    if not chk_rep["passed"]:
        return (
            False,
            0,
            0,
            0,
            {
                "passed": False,
                "check_passed": False,
                "failures": chk_rep["failures"],
                "data_flops": 0,
            },
            {},
        )

    prod_replies, prod_usage = load_python_synth_replies_from_receipt(
        prod_receipt, active_params=active_params
    )
    cands = [
        PythonSynthCandidate(
            row_id=r["row_id"],
            doc_key=r["doc_key"],
            source=r["source"],
            problem=r["problem"],
            code=r["code"],
            family=r["family"],
            stratum=tuple(r["stratum"]),
            is_assert_verified=bool(r.get("is_assert_verified", False)),
            has_top_level_trailing_print=bool(r.get("has_top_level_trailing_print", False)),
            is_multi_block=bool(r.get("is_multi_block", False)),
        )
        for r in _load_jsonl(metadata)
    ]
    dk_by_id = {c.row_id: c.doc_key for c in cands}
    src_by_id = {c.row_id: c.source for c in cands}
    s_buf = required_datapipe_val_buffer(smoltalk_target, oversupplied_val_fraction)
    m_buf = required_datapipe_val_buffer(magicoder_target, oversupplied_val_fraction)
    sel = select_python_synth_prepack(
        cands,
        prod_replies,
        source_targets={"smoltalk": smoltalk_target, "magicoder": magicoder_target},
        source_val_buffer_counts={"smoltalk": s_buf, "magicoder": m_buf},
        check_report=chk_rep,
        seed=seed,
    )
    passed = bool(sel["guards_passed"])
    smol_flops = mag_flops = ab_flops = 0
    lane_allowlists: dict[str, dict[str, Any]] = {}
    if passed:
        if ab_check_receipt is not None:
            _, ab_usage = load_python_synth_replies_from_receipt(
                ab_check_receipt, active_params=active_params
            )
            ab_flops = int(ab_usage["c_data_flops"])
        py_total = int(chk_usage["c_data_flops"]) + int(prod_usage["c_data_flops"])
        n_smol = sum(1 for c in cands if c.source == "smoltalk")
        smol_flops = (py_total * n_smol) // max(1, len(cands))
        mag_flops = py_total - smol_flops
        lane_allowlists["smoltalk_py"] = write_pinned_allowlist(
            allow_dir / "smoltalk_py_allowlist.json",
            [dk_by_id[rid] for rid in sel["selected_row_ids"] if src_by_id[rid] == "smoltalk"],
            val_buffer_keys=[
                dk_by_id[rid] for rid in sel["val_buffer_row_ids_by_source"]["smoltalk"]
            ],
        )
        lane_allowlists["magicoder_py"] = write_pinned_allowlist(
            allow_dir / "magicoder_py_allowlist.json",
            [dk_by_id[rid] for rid in sel["selected_row_ids"] if src_by_id[rid] == "magicoder"],
            val_buffer_keys=[
                dk_by_id[rid] for rid in sel["val_buffer_row_ids_by_source"]["magicoder"]
            ],
        )
    status = {
        "passed": passed,
        "check_passed": True,
        "guards_passed": sel["guards_passed"],
        "guard_failures": list(sel.get("guard_failures") or []),
        "data_flops": smol_flops + mag_flops,
        "ab_check_data_flops": ab_flops,
    }
    return passed, smol_flops, mag_flops, ab_flops, status, lane_allowlists


def _compile_finemath_checked(
    *,
    allow_dir: Path,
    active_params: int,
    benchmark: Path | None,
    check_receipt: Path | None,
    ab_check_receipt: Path | None,
    prod_receipts: list[Path] | None,
    metadata: Path | None,
    target_tokens: int,
    seed: int,
) -> tuple[bool, int, int, int | None, dict[str, Any], dict[str, Any] | None]:
    """Verify checked FineMath reply logs and write its pinned PT allowlist."""
    from scripts.data_audit.qwen_finemath_check import (
        evaluate_finemath_check,
        load_finemath_replies_from_receipt,
    )
    from scripts.data_audit.qwen_finemath_prepack import (
        FineMathCandidate,
        length_bucket,
        select_finemath_checked_prepack,
    )

    if not (benchmark and check_receipt and prod_receipts and metadata):
        return (
            False,
            0,
            0,
            None,
            {"passed": False, "reason": "not_run_fallback_deterministic", "data_flops": 0},
            None,
        )

    _assert_distinct_receipt_paths(
        [
            ("finemath_checked_check_receipt", check_receipt),
            ("finemath_checked_ab_check_receipt", ab_check_receipt),
            *((f"finemath_checked_prod_receipt[{i}]", p) for i, p in enumerate(prod_receipts)),
        ]
    )
    bench = json.loads(benchmark.read_text(encoding="utf-8"))
    chk_replies, chk_usage = load_finemath_replies_from_receipt(
        check_receipt, active_params=active_params
    )
    chk_rep = evaluate_finemath_check(bench, chk_replies, usage_summary=chk_usage)
    if not chk_rep["passed"]:
        return (
            False,
            0,
            0,
            None,
            {
                "passed": False,
                "check_passed": False,
                "failures": chk_rep["failures"],
                "data_flops": 0,
            },
            None,
        )

    prod_replies, prod_usage = load_finemath_replies_from_receipt(
        prod_receipts, active_params=active_params
    )
    cands = [
        FineMathCandidate(
            doc_id=r["doc_id"],
            host=r["host"],
            token_count=int(r["token_count"]),
            length_bucket=r.get("length_bucket") or length_bucket(int(r["token_count"])),
            int_score=int(r.get("int_score", 4)),
            windowed_excerpt=bool(r.get("char_len", 0) > 3500),
            doc_key=r["doc_key"],
        )
        for r in _load_jsonl(metadata)
    ]
    sel = select_finemath_checked_prepack(
        cands, prod_replies, target_tokens=target_tokens, check_report=chk_rep, seed=seed
    )
    passed = bool(sel["guards_passed"])
    flops = ab_flops = 0
    thinking_budget: int | None = None
    allowlist_info: dict[str, Any] | None = None
    if passed:
        if ab_check_receipt is not None:
            _, ab_usage = load_finemath_replies_from_receipt(
                ab_check_receipt, active_params=active_params
            )
            ab_flops = int(ab_usage["c_data_flops"])
        flops = int(chk_usage["c_data_flops"]) + ab_flops + int(prod_usage["c_data_flops"])
        thinking_budget = _read_receipt_thinking_budget(
            prod_receipts[0]
        ) or _read_receipt_thinking_budget(check_receipt)
        allowlist_info = write_pt_allowlist(
            allow_dir / "finemath_checked_allowlist.json",
            sel["build_allowlist_doc_keys"],
            metadata={"tier": "checked_arithmetic"},
        )
    status = {
        "passed": passed,
        "check_passed": True,
        "guards_passed": sel["guards_passed"],
        "guard_failures": list(sel.get("guard_failures") or []),
        "target_tokens": target_tokens,
        "thinking_budget": thinking_budget,
        "ab_check_data_flops": ab_flops,
        "data_flops": flops,
    }
    return passed, flops, ab_flops, thinking_budget, status, allowlist_info


def _compile_finemath_complement(
    *,
    allow_dir: Path,
    active_params: int,
    benchmark: Path | None,
    check_receipt: Path | None,
    ab_check_receipt: Path | None,
    pilot_receipt: Path | None,
    prod_receipts: list[Path] | None,
    metadata: Path | None,
    target_tokens: int,
    complement_pilot_report: Path | None,
    seed: int,
) -> tuple[bool, int, int, int, int | None, Path | None, dict[str, Any], dict[str, Any] | None]:
    """Verify FineMath complement pilot/check/prod reply logs and write its PT allowlist."""
    from scripts.data_audit.qwen_finemath_check import (
        load_finemath_replies_from_receipt,
    )
    from scripts.data_audit.qwen_finemath_complement_check import (
        evaluate_finemath_complement_check,
    )
    from scripts.data_audit.qwen_finemath_prepack import (
        FineMathCandidate,
        length_bucket,
        select_finemath_complement_prepack,
    )

    pilot_ok = True
    pilot_reason = None
    pilot_report_flops: int | None = None
    if complement_pilot_report is not None:
        p_data = json.loads(complement_pilot_report.read_text(encoding="utf-8"))
        dec_obj = p_data.get("pilot_decision", p_data)
        pilot_ok = bool(dec_obj.get("enable_lane4", False))
        p_sum = dec_obj.get("pilot_receipt_summary") or p_data.get("pilot_receipt_summary")
        if isinstance(p_sum, dict) and p_sum.get("pilot_c_data_flops") is not None:
            raw_pf = p_sum["pilot_c_data_flops"]
            if type(raw_pf) is not int or raw_pf < 0:
                raise ValueError(
                    f"pilot_receipt_summary.pilot_c_data_flops must be non-negative int (got "
                    f"{raw_pf!r})"
                )
            pilot_report_flops = raw_pf
        if not pilot_ok:
            pilot_reason = f"complement_pilot_disabled_lane4 ({dec_obj.get('fallback_reasons')})"

    pilot_flops = 0
    if pilot_receipt is not None:
        p_res = pilot_receipt.resolve()
        if check_receipt and p_res == check_receipt.resolve():
            raise ValueError(
                "finemath_complement_pilot_receipt must differ from "
                "finemath_complement_check_receipt"
            )
        if ab_check_receipt and p_res == ab_check_receipt.resolve():
            raise ValueError(
                "finemath_complement_pilot_receipt must differ from "
                "finemath_complement_ab_check_receipt"
            )
        if prod_receipts and any(p_res == r.resolve() for r in prod_receipts):
            raise ValueError(
                "finemath_complement_pilot_receipt must differ from "
                "finemath_complement_prod_receipts"
            )
        _, pilot_usage = load_finemath_replies_from_receipt(
            pilot_receipt, active_params=active_params
        )
        pilot_flops = int(pilot_usage["c_data_flops"])
    elif pilot_report_flops is not None:
        pilot_flops = pilot_report_flops

    if not (pilot_ok and benchmark and check_receipt and prod_receipts and metadata):
        status = {
            "passed": False,
            "reason": pilot_reason or "not_run_fallback_deterministic",
            "unapplied_pilot_data_flops": pilot_flops,
            "data_flops": 0,
        }
        return False, 0, 0, pilot_flops, None, None, status, None

    _assert_distinct_receipt_paths(
        [
            ("finemath_complement_check_receipt", check_receipt),
            ("finemath_complement_ab_check_receipt", ab_check_receipt),
            ("finemath_complement_pilot_receipt", pilot_receipt),
            *((f"finemath_complement_prod_receipt[{i}]", p) for i, p in enumerate(prod_receipts)),
        ]
    )
    bench = json.loads(benchmark.read_text(encoding="utf-8"))
    chk_replies, chk_usage = load_finemath_replies_from_receipt(
        check_receipt, active_params=active_params
    )
    chk_rep = evaluate_finemath_complement_check(bench, chk_replies, usage_summary=chk_usage)
    if not chk_rep["passed"]:
        status = {
            "passed": False,
            "check_passed": False,
            "failures": chk_rep["failures"],
            "data_flops": 0,
        }
        return False, 0, 0, pilot_flops, None, None, status, None

    prod_replies, prod_usage = load_finemath_replies_from_receipt(
        prod_receipts, active_params=active_params
    )
    cands = [
        FineMathCandidate(
            doc_id=r["doc_id"],
            host=r["host"],
            token_count=int(r["token_count"]),
            length_bucket=r.get("length_bucket") or length_bucket(int(r["token_count"])),
            int_score=int(r.get("int_score", 4)),
            windowed_excerpt=bool(r.get("char_len", 0) > 3500),
            doc_key=r["doc_key"],
        )
        for r in _load_jsonl(metadata)
    ]
    sel = select_finemath_complement_prepack(
        cands, prod_replies, target_tokens=target_tokens, check_report=chk_rep, seed=seed
    )
    passed = bool(sel["guards_passed"])
    flops = ab_flops = 0
    thinking_budget: int | None = None
    allow_path: Path | None = None
    allowlist_info: dict[str, Any] | None = None
    if passed:
        if ab_check_receipt is not None:
            _, ab_usage = load_finemath_replies_from_receipt(
                ab_check_receipt, active_params=active_params
            )
            ab_flops = int(ab_usage["c_data_flops"])
        flops = (
            int(chk_usage["c_data_flops"])
            + ab_flops
            + int(prod_usage["c_data_flops"])
            + pilot_flops
        )
        thinking_budget = _read_receipt_thinking_budget(
            prod_receipts[0]
        ) or _read_receipt_thinking_budget(check_receipt)
        allow_path = allow_dir / "finemath_complement_allowlist.json"
        allowlist_info = write_pt_allowlist(
            allow_path,
            sel["build_allowlist_doc_keys"],
            metadata={"tier": "complement"},
        )
    status = {
        "passed": passed,
        "check_passed": True,
        "guards_passed": sel["guards_passed"],
        "guard_failures": list(sel.get("guard_failures") or []),
        "target_tokens": target_tokens,
        "thinking_budget": thinking_budget,
        "ab_check_data_flops": ab_flops,
        "pilot_data_flops": pilot_flops if passed else 0,
        "data_flops": flops,
    }
    return passed, flops, ab_flops, pilot_flops, thinking_budget, allow_path, status, allowlist_info


def compile_prepack_artifacts(
    *,
    out_dir: Path,
    snapshot_config: Path | None = None,
    active_params_override: float | None = None,
    tinygsm_check_benchmark: Path | None = None,
    tinygsm_check_receipt: Path | None = None,
    tinygsm_ab_check_receipt: Path | None = None,
    tinygsm_prod_receipt: Path | None = None,
    tinygsm_metadata: Path | None = None,
    tinygsm_target_dose: int = 23_000,
    python_synth_check_benchmark: Path | None = None,
    python_synth_check_receipt: Path | None = None,
    python_synth_ab_check_receipt: Path | None = None,
    python_synth_prod_receipt: Path | None = None,
    python_synth_metadata: Path | None = None,
    smoltalk_target: int = 11_850,
    magicoder_target: int = 3_650,
    finemath_checked_benchmark: Path | None = None,
    finemath_checked_check_receipt: Path | None = None,
    finemath_checked_ab_check_receipt: Path | None = None,
    finemath_checked_prod_receipts: list[Path] | None = None,
    finemath_checked_metadata: Path | None = None,
    finemath_checked_target_tokens: int | None = TARGET_CHECKED_MATH_TOKENS,
    finemath_complement_benchmark: Path | None = None,
    finemath_complement_check_receipt: Path | None = None,
    finemath_complement_ab_check_receipt: Path | None = None,
    finemath_complement_pilot_receipt: Path | None = None,
    finemath_complement_prod_receipts: list[Path] | None = None,
    finemath_complement_metadata: Path | None = None,
    finemath_complement_target_tokens: int | None = TARGET_COMPLEMENT_MATH_TOKENS,
    complement_pilot_report: Path | None = None,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify reply logs + check gates, write allowlists, emit staging final_pt.json +
    final_sft.json,
    verify exact C_data."""
    from scripts.data_audit.reviewed_sft_clean import emit_qwen_sft_data_config

    out_dir.mkdir(parents=True, exist_ok=True)
    allow_dir = out_dir / "allowlists"
    allow_dir.mkdir(parents=True, exist_ok=True)

    resolved_fm_checked_target = (
        TARGET_CHECKED_MATH_TOKENS
        if finemath_checked_target_tokens is None
        else finemath_checked_target_tokens
    )
    resolved_fm_comp_target = (
        TARGET_COMPLEMENT_MATH_TOKENS
        if finemath_complement_target_tokens is None
        else finemath_complement_target_tokens
    )
    if type(resolved_fm_checked_target) is not int or resolved_fm_checked_target <= 0:
        raise ValueError(
            f"finemath_checked_target_tokens must be a positive integer (got "
            f"{resolved_fm_checked_target!r})"
        )
    if type(resolved_fm_comp_target) is not int or resolved_fm_comp_target <= 0:
        raise ValueError(
            f"finemath_complement_target_tokens must be a positive integer (got "
            f"{resolved_fm_comp_target!r})"
        )

    parsed_active_params: int | None = None
    if active_params_override is not None:
        if isinstance(active_params_override, bool):
            raise ValueError(
                f"--active-params must be a finite positive number (got {active_params_override!r})"
            )
        val = float(active_params_override)
        if not math.isfinite(val) or val <= 0:
            raise ValueError(
                f"--active-params must be a finite positive number (got {active_params_override!r})"
            )
        parsed_active_params = round(val)
        if parsed_active_params <= 0:
            raise ValueError(f"--active-params must round to >= 1 (got {active_params_override!r})")
    active_params, ap_source, _ = resolve_active_params(
        active_params=parsed_active_params,
        snapshot_config_path=snapshot_config,
        prefer_explicit=True,
        explicit_source="explicit_cli_override",
        default_source="pre_run_reference_estimate",
    )

    lane_status: dict[str, dict[str, Any]] = {}
    allowlists: dict[str, Any] = {}

    tg_passed, tg_flops, tg_ab_flops, lane_status["tinygsm"], tg_allow = _compile_tinygsm(
        allow_dir=allow_dir,
        active_params=active_params,
        check_benchmark=tinygsm_check_benchmark,
        check_receipt=tinygsm_check_receipt,
        ab_check_receipt=tinygsm_ab_check_receipt,
        prod_receipt=tinygsm_prod_receipt,
        metadata=tinygsm_metadata,
        target_dose=tinygsm_target_dose,
        oversupplied_val_fraction=oversupplied_val_fraction,
        seed=seed,
    )
    if tg_allow is not None:
        allowlists["tinygsm"] = tg_allow

    py_passed, smol_flops, mag_flops, py_ab_flops, lane_status["python_synth"], py_allows = (
        _compile_python_synth(
            allow_dir=allow_dir,
            active_params=active_params,
            check_benchmark=python_synth_check_benchmark,
            check_receipt=python_synth_check_receipt,
            ab_check_receipt=python_synth_ab_check_receipt,
            prod_receipt=python_synth_prod_receipt,
            metadata=python_synth_metadata,
            smoltalk_target=smoltalk_target,
            magicoder_target=magicoder_target,
            oversupplied_val_fraction=oversupplied_val_fraction,
            seed=seed,
        )
    )
    allowlists.update(py_allows)

    (
        fm_chk_passed,
        fm_chk_flops,
        fm_chk_ab_flops,
        fm_chk_thinking_budget,
        lane_status["finemath_checked"],
        fm_chk_allow,
    ) = _compile_finemath_checked(
        allow_dir=allow_dir,
        active_params=active_params,
        benchmark=finemath_checked_benchmark,
        check_receipt=finemath_checked_check_receipt,
        ab_check_receipt=finemath_checked_ab_check_receipt,
        prod_receipts=finemath_checked_prod_receipts,
        metadata=finemath_checked_metadata,
        target_tokens=resolved_fm_checked_target,
        seed=seed,
    )
    if fm_chk_allow is not None:
        allowlists["finemath_checked"] = fm_chk_allow

    (
        fm_comp_passed,
        fm_comp_flops,
        fm_comp_ab_flops,
        fm_comp_pilot_flops,
        fm_comp_thinking_budget,
        fm_comp_allow_path,
        lane_status["finemath_complement"],
        fm_comp_allow,
    ) = _compile_finemath_complement(
        allow_dir=allow_dir,
        active_params=active_params,
        benchmark=finemath_complement_benchmark,
        check_receipt=finemath_complement_check_receipt,
        ab_check_receipt=finemath_complement_ab_check_receipt,
        pilot_receipt=finemath_complement_pilot_receipt,
        prod_receipts=finemath_complement_prod_receipts,
        metadata=finemath_complement_metadata,
        target_tokens=resolved_fm_comp_target,
        complement_pilot_report=complement_pilot_report,
        seed=seed,
    )
    if fm_comp_allow is not None:
        allowlists["finemath_complement"] = fm_comp_allow

    metered_active_flops = (
        (tg_flops + tg_ab_flops)
        + (smol_flops + mag_flops + py_ab_flops)
        + fm_chk_flops
        + fm_comp_flops
    )

    pt_cfg_path = out_dir / "final_pt.json"
    sft_cfg_path = out_dir / "final_sft.json"
    l3_notes = ""
    if fm_chk_passed:
        l3_mode = (
            f"enable_thinking=True, thinking_budget={fm_chk_thinking_budget}"
            if fm_chk_thinking_budget is not None
            else "enable_thinking=False"
        )
        l3_notes = (
            f"Lane 3 Qwen4-35B-A3B ({l3_mode}, 3,500-char head+mid+tail excerpts) "
            "pre-packing zero-wrap build allowlist over 100% of deterministically cleaned FineMath "
            "CHECKED_ARITHMETIC"
        )
    l4_notes = ""
    if fm_comp_passed:
        l4_mode = (
            f"enable_thinking=True, thinking_budget={fm_comp_thinking_budget}"
            if fm_comp_thinking_budget is not None
            else "enable_thinking=False"
        )
        allow_note = (
            f" (allowlist_path={fm_comp_allow_path})" if fm_comp_allow_path is not None else ""
        )
        l4_notes = (
            f"Lane 4 Qwen4-35B-A3B ({l4_mode}, 3,500-char head+mid+tail excerpts) "
            "pre-packing stratified zero-wrap build allowlist over uniform stratified 1.60M-doc "
            "draw "
            f"of deterministically cleaned FineMath COMPLEMENT{allow_note}"
        )
    pt_cfg = emit_qwen_pt_data_config(
        pt_cfg_path,
        finemath_checked_data_flops=fm_chk_flops if fm_chk_passed else 0,
        finemath_qwen_passed=fm_chk_passed,
        finemath_complement_qwen_passed=fm_comp_passed,
        finemath_complement_data_flops=fm_comp_flops if fm_comp_passed else 0,
        finemath_complement_allowlist_path=fm_comp_allow_path,
        notes=l3_notes,
        complement_notes=l4_notes,
    )
    total_sft_ab_flops = tg_ab_flops + py_ab_flops
    total_pt_ab_flops = fm_chk_ab_flops + fm_comp_ab_flops
    sft_cfg = emit_qwen_sft_data_config(
        sft_cfg_path,
        tinygsm_data_flops=tg_flops if tg_passed else 0,
        smoltalk_py_data_flops=smol_flops if py_passed else 0,
        magicoder_py_data_flops=mag_flops if py_passed else 0,
        tinygsm_qwen_passed=tg_passed,
        python_synth_qwen_passed=py_passed,
        ab_preflight_data_flops=total_sft_ab_flops,
        tinygsm_ab_data_flops=tg_ab_flops if tg_passed else 0,
        python_synth_ab_data_flops=py_ab_flops if py_passed else 0,
        oversupplied_val_fraction=oversupplied_val_fraction,
    )

    declared_pt = sum(int(s.get("data_flops", 0)) for s in pt_cfg["pretrain"].values())
    declared_sft = sum(int(s.get("data_flops", 0)) for s in sft_cfg["sft"].values())
    declared_total = declared_pt + declared_sft
    exact_parity = declared_total == metered_active_flops
    if not exact_parity:
        raise RuntimeError(
            f"C_data parity mismatch: declared ({declared_total}) != metered "
            f"({metered_active_flops})"
        )

    allowlists_env_path = out_dir / "allowlists.env"
    env_lines = [
        "# Generated by scripts/data_audit/qwen_prepack_cli.py compile",
        "# Source before running scripts.prepare_data with compiled staging final_pt.json / "
        "final_sft.json (or Stage C configs).",
    ]
    env_specs: list[tuple[str, tuple[str, ...], str]] = [
        (
            "finemath_checked",
            ("CS433_FINEMATH_CHECKED_ALLOWLIST",),
            "CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256",
        ),
        (
            "finemath_complement",
            ("CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH", "CS433_FINEMATH_COMPLEMENT_ALLOWLIST"),
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256",
        ),
        ("tinygsm", ("CS433_TINYGSM_ALLOWLIST",), "CS433_TINYGSM_ALLOWLIST_SHA256"),
        ("smoltalk_py", ("CS433_SMOLTALK_PY_ALLOWLIST",), "CS433_SMOLTALK_PY_ALLOWLIST_SHA256"),
        ("magicoder_py", ("CS433_MAGICODER_PY_ALLOWLIST",), "CS433_MAGICODER_PY_ALLOWLIST_SHA256"),
    ]
    for lane_key, path_vars, sha_var in env_specs:
        entry = allowlists.get(lane_key)
        if not isinstance(entry, dict):
            continue
        p_val = str(Path(entry["path"]).resolve())
        s_val = str(entry["sha256"])
        for pv in path_vars:
            env_lines.append(f"export {pv}={shlex.quote(p_val)}")
        env_lines.append(f"export {sha_var}={shlex.quote(s_val)}")
    allowlists_env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    summary = {
        "schema": CLI_SCHEMA,
        "command": "compile",
        "active_params": active_params,
        "active_params_source": ap_source,
        "lanes": lane_status,
        "allowlists": allowlists,
        "allowlists_env_path": str(allowlists_env_path),
        "final_pt_path": str(pt_cfg_path),
        "final_sft_path": str(sft_cfg_path),
        "c_data_parity": {
            "declared_pt_flops": declared_pt,
            "declared_sft_flops": declared_sft,
            "declared_total_flops": declared_total,
            "metered_active_flops": metered_active_flops,
            "sft_ab_preflight_flops": total_sft_ab_flops,
            "pt_ab_preflight_flops": total_pt_ab_flops,
            "lane4_pilot_flops": fm_comp_pilot_flops if fm_comp_passed else 0,
            "exact_integer_parity": exact_parity,
        },
    }
    _write_json(out_dir / "compile_summary.json", summary)
    return summary


def cmd_compile(args: argparse.Namespace) -> dict[str, Any]:
    """Handle the `compile` subcommand by verifying reply logs and emitting allowlists and
    configs."""
    return compile_prepack_artifacts(
        out_dir=Path(args.out_dir),
        snapshot_config=args.snapshot_config,
        active_params_override=args.active_params,
        tinygsm_check_benchmark=args.tinygsm_check_benchmark,
        tinygsm_check_receipt=args.tinygsm_check_receipt,
        tinygsm_ab_check_receipt=args.tinygsm_ab_check_receipt,
        tinygsm_prod_receipt=args.tinygsm_prod_receipt,
        tinygsm_metadata=args.tinygsm_metadata,
        tinygsm_target_dose=args.tinygsm_target_dose,
        python_synth_check_benchmark=args.python_synth_check_benchmark,
        python_synth_check_receipt=args.python_synth_check_receipt,
        python_synth_ab_check_receipt=args.python_synth_ab_check_receipt,
        python_synth_prod_receipt=args.python_synth_prod_receipt,
        python_synth_metadata=args.python_synth_metadata,
        smoltalk_target=args.smoltalk_target,
        magicoder_target=args.magicoder_target,
        finemath_checked_benchmark=args.finemath_checked_benchmark,
        finemath_checked_check_receipt=args.finemath_checked_check_receipt,
        finemath_checked_ab_check_receipt=args.finemath_checked_ab_check_receipt,
        finemath_checked_prod_receipts=args.finemath_checked_prod_receipt,
        finemath_checked_metadata=args.finemath_checked_metadata,
        finemath_checked_target_tokens=args.finemath_checked_target_tokens,
        finemath_complement_benchmark=args.finemath_complement_benchmark,
        finemath_complement_check_receipt=args.finemath_complement_check_receipt,
        finemath_complement_ab_check_receipt=args.finemath_complement_ab_check_receipt,
        finemath_complement_pilot_receipt=args.finemath_complement_pilot_receipt,
        finemath_complement_prod_receipts=args.finemath_complement_prod_receipt,
        finemath_complement_metadata=args.finemath_complement_metadata,
        finemath_complement_target_tokens=args.finemath_complement_target_tokens,
        complement_pilot_report=args.complement_pilot_report,
        oversupplied_val_fraction=args.oversupplied_val_fraction,
        seed=args.seed,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the 4-lane Qwen pre-packing workflow."""
    parser = argparse.ArgumentParser(
        description="Unified CLI for 4-lane Qwen4-35B-A3B check emission, streaming queue "
        "generation, and manifest compilation."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. emit-check
    p_chk = sub.add_parser(
        "emit-check", help="Emit frozen check-suite benchmark JSON + queue JSONL"
    )
    p_chk.add_argument("--lane", choices=(*ALL_LANES, "all"), required=True)
    p_chk.add_argument(
        "--base-dir",
        default=os.environ.get("NANOCHAT_BASE_DIR", os.path.expanduser("~/.cache/nanochat")),
    )
    p_chk.add_argument("--out-dir", type=Path, required=True)
    p_chk.add_argument(
        "--benchmark", type=Path, help="Optional prebuilt benchmark JSON (for tinygsm/python_synth)"
    )
    p_chk.add_argument(
        "--tinygsm-benchmark",
        type=Path,
        help="Prebuilt TinyGSM benchmark JSON (for --lane all/tinygsm)",
    )
    p_chk.add_argument(
        "--python-synth-benchmark",
        type=Path,
        help="Prebuilt Python-Synth benchmark JSON (for --lane all/python_synth)",
    )
    p_chk.add_argument(
        "--out-candidates-jsonl",
        type=Path,
        help="Optional path to also write extracted candidate metadata JSONL (python_synth)",
    )
    p_chk.add_argument(
        "--workers",
        type=_positive_int_arg,
        default=8,
        help="Parallel CPU workers for sandbox-verified check emission (default: 8)",
    )
    p_chk.add_argument(
        "--max-completion-tokens",
        type=_positive_int_arg,
        default=None,
        help="Optional think_true max_completion_tokens override (tinygsm default: 1024, "
        "python_synth default: 1536)",
    )
    p_chk.add_argument("--seed", type=int, default=42)

    # 2. emit-queues
    p_q = sub.add_parser(
        "emit-queues",
        help="Emit production scoring queues + metadata manifests (streaming for FineMath "
             "complement track)",
    )
    p_q.add_argument("--lane", choices=(*ALL_LANES, "all"), required=True)
    p_q.add_argument(
        "--base-dir",
        default=os.environ.get("NANOCHAT_BASE_DIR", os.path.expanduser("~/.cache/nanochat")),
    )
    p_q.add_argument("--out-dir", type=Path, required=True)
    p_q.add_argument(
        "--n-draw",
        type=int,
        default=DEFAULT_COMPLEMENT_DRAW_DOCS,
        help="FineMath complement draw size",
    )
    p_q.add_argument(
        "--num-shards",
        type=int,
        help="FineMath complement track output shard count (auto <=250K docs/shard)",
    )
    p_q.add_argument(
        "--pilot-n",
        type=int,
        default=DEFAULT_COMPLEMENT_PILOT_DOCS,
        help="FineMath complement track pilot queue size",
    )
    p_q.add_argument(
        "--max-finemath-checked-docs",
        type=int,
        help="Optional cap on checked FineMath track CHECKED docs",
    )
    p_q.add_argument("--enable-thinking", type=_parse_bool, default=False)
    p_q.add_argument(
        "--max-completion-tokens",
        type=_positive_int_arg,
        default=None,
        help="Optional per-row max_completion_tokens override (tinygsm think_true default: 1024, "
        "python_synth think_true default: 1536)",
    )
    p_q.add_argument(
        "--candidates-jsonl",
        type=Path,
        help="Pre-extracted candidates JSONL (for tinygsm/python_synth)",
    )
    p_q.add_argument(
        "--tinygsm-candidates-jsonl",
        type=Path,
        help="Pre-extracted TinyGSM candidates JSONL (for --lane all/tinygsm)",
    )
    p_q.add_argument(
        "--python-synth-candidates-jsonl",
        type=Path,
        help="Pre-extracted Python-Synth candidates JSONL (for --lane all/python_synth)",
    )
    p_q.add_argument(
        "--out-candidates-jsonl",
        type=Path,
        help="Optional path to save auto-extracted candidate metadata JSONL (tinygsm/python_synth)",
    )
    bpe_grp = p_q.add_mutually_exclusive_group()
    bpe_grp.add_argument(
        "--exact-bpe",
        dest="exact_bpe",
        action="store_true",
        default=True,
        help="Compute exact batched nanochat BPE per doc in metadata (default: enabled)",
    )
    bpe_grp.add_argument(
        "--fast-proxy-bpe",
        dest="exact_bpe",
        action="store_false",
        help="Use fast utf8//4 proxy token count strictly for tiny unit tests (NOT for production)",
    )
    p_q.add_argument("--seed", type=int, default=42)
    p_q.add_argument(
        "--workers",
        type=_positive_int_arg,
        default=1,
        help="Parallel zero-torch worker processes for checked FineMath track/4 FineMath parquet "
             "emission "
        "(default: 1)",
    )

    # 2.5 rearm-queue
    p_rearm = sub.add_parser(
        "rearm-queue",
        help="Stream queue(s) or sharded manifest+pilot in O(1) RAM into an isolated dir "
        "with updated thinking/completion caps",
    )
    rearm_in = p_rearm.add_mutually_exclusive_group(required=True)
    rearm_in.add_argument("--in-queue", type=Path, help="Single input queue JSONL to re-arm")
    rearm_in.add_argument(
        "--in-manifest", type=Path, help="Input queue/shard manifest JSON to re-arm"
    )
    p_rearm.add_argument(
        "--out-dir", type=Path, required=True, help="New isolated output directory"
    )
    p_rearm.add_argument(
        "--enable-thinking",
        type=_parse_bool,
        required=True,
        help="Target enable_thinking flag (true|false)",
    )
    p_rearm.add_argument(
        "--max-completion-tokens",
        type=_positive_int_arg,
        required=True,
        help="Target per-row max_completion_tokens (>= 256 when --enable-thinking true)",
    )

    # 3. compile
    p_c = sub.add_parser(
        "compile",
        help="Verify reply logs & check gates, write allowlists, emit staging final_pt.json & "
        "final_sft.json",
    )
    p_c.add_argument("--out-dir", type=Path, required=True)
    p_c.add_argument("--snapshot-config", type=Path)
    p_c.add_argument(
        "--active-params",
        type=float,
        default=None,
        help="Optional explicit active_params override (int/float) for C_data metering",
    )
    p_c.add_argument("--tinygsm-check-benchmark", type=Path)
    p_c.add_argument("--tinygsm-check-receipt", type=Path)
    p_c.add_argument("--tinygsm-ab-check-receipt", type=Path)
    p_c.add_argument("--tinygsm-prod-receipt", type=Path)
    p_c.add_argument("--tinygsm-metadata", type=Path)
    p_c.add_argument("--tinygsm-target-dose", type=int, default=23_000)
    p_c.add_argument("--python-synth-check-benchmark", type=Path)
    p_c.add_argument("--python-synth-check-receipt", type=Path)
    p_c.add_argument("--python-synth-ab-check-receipt", type=Path)
    p_c.add_argument("--python-synth-prod-receipt", type=Path)
    p_c.add_argument("--python-synth-metadata", type=Path)
    p_c.add_argument("--smoltalk-target", type=int, default=11_850)
    p_c.add_argument("--magicoder-target", type=int, default=3_650)
    p_c.add_argument("--finemath-checked-benchmark", type=Path)
    p_c.add_argument("--finemath-checked-check-receipt", type=Path)
    p_c.add_argument("--finemath-checked-ab-check-receipt", type=Path)
    p_c.add_argument("--finemath-checked-prod-receipt", action="append", type=Path)
    p_c.add_argument("--finemath-checked-metadata", type=Path)
    p_c.add_argument(
        "--finemath-checked-target-tokens", type=int, default=TARGET_CHECKED_MATH_TOKENS
    )
    p_c.add_argument("--finemath-complement-benchmark", type=Path)
    p_c.add_argument("--finemath-complement-check-receipt", type=Path)
    p_c.add_argument("--finemath-complement-ab-check-receipt", type=Path)
    p_c.add_argument("--finemath-complement-pilot-receipt", type=Path)
    p_c.add_argument("--finemath-complement-prod-receipt", action="append", type=Path)
    p_c.add_argument("--finemath-complement-metadata", type=Path)
    p_c.add_argument(
        "--finemath-complement-target-tokens", type=int, default=TARGET_COMPLEMENT_MATH_TOKENS
    )
    p_c.add_argument("--complement-pilot-report", type=Path)
    p_c.add_argument(
        "--oversupplied-val-fraction", type=float, default=DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION
    )
    p_c.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, dispatch the selected pre-packing subcommand, and print JSON output."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "emit-check":
            res = cmd_emit_check(args)
        elif args.command == "emit-queues":
            res = cmd_emit_queues(args)
        elif args.command == "rearm-queue":
            res = cmd_rearm_queue(args)
        else:
            res = cmd_compile(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"qwen prepack cli: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(json.dumps(res, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
