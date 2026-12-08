"""
Zero-leakage holdout dev-loss exporter and evaluator for RegMix & checkpoint diagnostics.

Modes:
  1. Export clean zero-leakage holdout slices (`sft_partition == "holdout"` + `data/val`
     decontamination + exact domain quality predicates):
       python -m scripts.evaluate_dev_loss --export-holdout /path/to/holdout_dir

  2. Evaluate an SFT checkpoint via single-conversation right-padded masked BPB:
       dev_loss = 0.50 * gsm8k + 0.25 * tinygsm + 0.25 * (0.50 * mbpp + 0.50 * python_synth)
     and optionally a PT checkpoint via deterministic sequential lossless `fineweb_pt15/val` BPB:
       python -m scripts.evaluate_dev_loss --model sft:d12 --pt-model base:d12 \\
           --holdout-dir /path/to/holdout_dir --output results/d12/d12_dev_loss.json

Why single-conversation right-padded masked BPB?
  In a causal model, right-padding each conversation independently with ignore_index=-1
  gives zero cross-conversation attention leakage and exact invariance to device_batch_size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import (
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
)
from nanochat.dataloader import _SourceTokenStream
from nanochat.datapipe import NGRAM, NGRAM_SHORT, doc_key, doc_text
from nanochat.dataset import list_parquet_files
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes
from scripts.data_audit.reviewed_sft import gsm8k_reason, mbpp_reason, tinygsm_reason
from scripts.data_audit.reviewed_sft_clean import (
    _TINY_PREFIX,
    MAX_SFT_BPE_TOKENS,
    _python_synth_quality_ok,
    execute_tinygsm_solution,
    extract_dual_static_return,
    paid_domain_contradiction,
    rendered_sft_token_length,
    tinygsm_hygiene_defect_reason,
)
from scripts.data_audit.reviewed_sft_mbpp_rules import reference_reason
from scripts.data_v1_filters import sft_partition, verify_external_holdout
from scripts.decontaminate import build_index, doc_hits
from tasks.eval_suite import load_suite

DEV_LOSS_SUFFIX = "dev_loss.json"
HOLDOUT_SLICES: tuple[str, ...] = ("gsm8k", "tinygsm", "mbpp", "python_synth")
DEV_SET_WEIGHTS: dict[str, float] = {
    "gsm8k": 0.50,
    "tinygsm": 0.25,
    "mbpp": 0.125,
    "python_synth": 0.125,
}
DEFAULT_FINEWEB_VAL_SOURCE = "fineweb_pt15"
DEFAULT_FINEWEB_EVAL_TOKENS = 4 * 524288  # 2,097,152 tokens


# -----------------------------------------------------------------------------
# Weighted Dev-Loss Aggregation


def compute_weighted_dev_loss(slice_bpbs: dict[str, float]) -> float:
    """Compute 0.50*gsm8k + 0.25*tinygsm + 0.25*(0.50*mbpp + 0.50*python_synth)."""
    missing = [k for k in HOLDOUT_SLICES if k not in slice_bpbs]
    if missing:
        raise ValueError(f"Missing holdout slice BPBs for dev_loss: {missing}")
    return (
        0.50 * float(slice_bpbs["gsm8k"])
        + 0.25 * float(slice_bpbs["tinygsm"])
        + 0.25 * (0.50 * float(slice_bpbs["mbpp"]) + 0.50 * float(slice_bpbs["python_synth"]))
    )


# -----------------------------------------------------------------------------
# Holdout Quality Predicates & Zero-Leakage Exporter


def tinygsm_holdout_quality_ok(document: dict[str, Any], *, check_token_length: bool = True) -> bool:
    """Deterministic TinyGSM quality predicate (mirroring keep_tinygsm_clean_pool without train partition)."""
    if tinygsm_reason(document, None, include_parity=True) is not None:
        return False
    prompt = document["messages"][0]["content"]
    resp = document["messages"][1]["content"]
    question = prompt.removeprefix(_TINY_PREFIX).strip()
    if not question:
        return False
    if paid_domain_contradiction(question, resp) is not None:
        return False
    if tinygsm_hygiene_defect_reason(question, resp) is not None:
        return False
    if check_token_length and rendered_sft_token_length(document) > MAX_SFT_BPE_TOKENS:
        return False
    if extract_dual_static_return(resp) is not None:
        return True
    return execute_tinygsm_solution(resp) is not None


def _cheap_python_synth_prefilter(document: dict[str, Any]) -> bool:
    """Zero-cost structural prefilter mirroring the opening guards of _python_synth_quality_ok."""
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2:
        return False
    if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
        return False
    user_text = msgs[0].get("content")
    asst_text = msgs[1].get("content")
    return isinstance(user_text, str) and isinstance(asst_text, str) and "```python" in asst_text


def _select_clean_holdout_sorted(
    docs: Iterable[dict[str, Any]],
    val_index: dict[str, Any],
    quality_fn: Any,
    max_rows: int | None,
    *,
    prefilter_fn: Any = None,
) -> list[dict[str, Any]]:
    """Collect holdout docs sorted by doc_key and stop once max_rows clean docs are found.

    Produces the exact same deterministic lowest-doc_key clean slice as filtering all rows
    before sorting/capping, while avoiding unnecessary decontamination and sandbox work on
    rows past max_rows.
    """
    candidates: list[tuple[str, dict[str, Any]]] = []
    for doc in docs:
        if prefilter_fn is not None and not prefilter_fn(doc):
            continue
        if sft_partition(doc) != "holdout":
            continue
        candidates.append((doc_key(doc), doc))
    candidates.sort(key=lambda item: item[0])

    selected: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    limit = max_rows if (max_rows is not None and max_rows > 0) else None
    for key, doc in candidates:
        if key in seen_keys:
            continue
        if doc_hits(doc_text(doc), val_index, NGRAM, NGRAM_SHORT):
            continue
        if not quality_fn(doc):
            continue
        seen_keys.add(key)
        selected.append(doc)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def _write_jsonl_with_sha256(path: Path, docs: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as f:
        for doc in docs:
            raw = (json.dumps(doc, ensure_ascii=False) + "\n").encode("utf-8")
            h.update(raw)
            f.write(raw)
    return {"file": path.name, "rows": len(docs), "sha256": h.hexdigest()}


def export_holdout_slices(
    out_dir: str | Path,
    *,
    suite_dir: str = "data/val",
    max_tinygsm: int | None = 2000,
    max_python_synth: int | None = 2000,
    train_jsonl_paths: Iterable[str | Path] | None = None,
    gsm8k_docs: Iterable[dict[str, Any]] | None = None,
    mbpp_items: Iterable[tuple[dict[str, Any], dict[str, Any] | None]] | None = None,
    tinygsm_docs: Iterable[dict[str, Any]] | None = None,
    python_synth_docs: Iterable[dict[str, Any]] | None = None,
    check_tinygsm_token_length: bool = True,
) -> dict[str, Any]:
    """Export clean zero-leakage holdout JSONLs for gsm8k, mbpp, tinygsm, and python_synth."""
    val_items = load_suite(suite_dir)
    val_index = build_index(val_items, NGRAM, NGRAM_SHORT)

    # Lazy task loading so unit tests can inject synthetic iterables without hub/cache downloads.
    if gsm8k_docs is None:
        from tasks.gsm8k import GSM8K

        gsm8k_task = GSM8K(subset="main", split="train")
        gsm8k_docs = (gsm8k_task[i] for i in range(len(gsm8k_task)))
    if mbpp_items is None:
        from tasks.mbpp import MBPP

        mbpp_task = MBPP(splits=("train", "prompt", "validation"))
        mbpp_items = ((mbpp_task.get_example(i), mbpp_task.rows[i]) for i in range(len(mbpp_task)))
    if tinygsm_docs is None:
        from tasks.tinygsm import TinyGSM

        tinygsm_task = TinyGSM()
        tinygsm_docs = (tinygsm_task[i] for i in range(len(tinygsm_task)))
    if python_synth_docs is None:
        from tasks.magicoder import Magicoder
        from tasks.smoltalk import SmolTalk

        smol = SmolTalk(split="train")
        mag = Magicoder()

        def _iter_py() -> Iterable[dict[str, Any]]:
            for i in range(len(smol)):
                yield smol[i]
            for i in range(len(mag)):
                yield mag[i]

        python_synth_docs = _iter_py()

    clean_gsm8k = _select_clean_holdout_sorted(
        gsm8k_docs,
        val_index,
        lambda d: gsm8k_reason(d) is None,
        None,
    )
    mbpp_candidates: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = []
    for doc, raw_row in mbpp_items:
        if sft_partition(doc) != "holdout":
            continue
        mbpp_candidates.append((doc_key(doc), doc, raw_row))
    mbpp_candidates.sort(key=lambda item: item[0])
    clean_mbpp: list[dict[str, Any]] = []
    seen_mbpp: set[str] = set()
    for key, doc, raw_row in mbpp_candidates:
        if key in seen_mbpp:
            continue
        if doc_hits(doc_text(doc), val_index, NGRAM, NGRAM_SHORT):
            continue
        if mbpp_reason(doc) is not None:
            continue
        if raw_row is not None and reference_reason(raw_row) is not None:
            continue
        seen_mbpp.add(key)
        clean_mbpp.append(doc)

    clean_tinygsm = _select_clean_holdout_sorted(
        tinygsm_docs,
        val_index,
        lambda d: tinygsm_holdout_quality_ok(d, check_token_length=check_tinygsm_token_length),
        max_tinygsm,
    )
    clean_python_synth = _select_clean_holdout_sorted(
        python_synth_docs,
        val_index,
        _python_synth_quality_ok,
        max_python_synth,
        prefilter_fn=_cheap_python_synth_prefilter,
    )

    slices = {
        "gsm8k": clean_gsm8k,
        "mbpp": clean_mbpp,
        "tinygsm": clean_tinygsm,
        "python_synth": clean_python_synth,
    }

    # Verify strict partition invariant on every exported row
    all_exported = [doc for docs in slices.values() for doc in docs]
    for doc in all_exported:
        if sft_partition(doc) != "holdout":
            raise ValueError("Exported document is not in sft_partition == 'holdout'")

    disjoint_report: dict[str, int] | None = None
    if train_jsonl_paths:
        train_docs: list[dict[str, Any]] = []
        for p in train_jsonl_paths:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        train_docs.append(json.loads(line))
        disjoint_report = verify_external_holdout(train_docs, all_exported)

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    files_meta = {
        name: _write_jsonl_with_sha256(root / f"{name}.jsonl", docs) for name, docs in slices.items()
    }
    manifest = {
        "suite_decontaminated_against": str(suite_dir),
        "weights": DEV_SET_WEIGHTS,
        "slices": files_meta,
        "train_disjoint_check": disjoint_report,
    }
    with (root / "holdout_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


# -----------------------------------------------------------------------------
# Single-Conversation Right-Padded Masked BPB Evaluation


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def evaluate_conversations_bpb(
    model: torch.nn.Module,
    tokenizer: Any,
    conversations: list[dict[str, Any]],
    token_bytes: torch.Tensor,
    *,
    max_seq_len: int,
    device_batch_size: int = 8,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate exact batch-size-invariant single-conversation right-padded masked BPB."""
    if device_batch_size <= 0:
        raise ValueError(f"device_batch_size must be positive, got {device_batch_size}")
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    if device is None:
        device = model.get_device() if hasattr(model, "get_device") else next(model.parameters()).device
    device = torch.device(device)
    token_bytes_padded = F.pad(token_bytes.to(device), (0, 1))  # index -1 -> 0 bytes
    bos_id = int(tokenizer.get_bos_token_id())

    rendered: list[tuple[list[int], list[int]]] = []
    truncated = 0
    row_capacity = max_seq_len + 1
    for doc in conversations:
        ids, mask = tokenizer.render_conversation(doc, max_tokens=None)
        if len(ids) > row_capacity:
            truncated += 1
            ids = ids[:row_capacity]
            mask = mask[:row_capacity]
        if len(ids) < 2:
            continue
        x = ids[:-1]
        y = [tok if m else -1 for tok, m in zip(ids[1:], mask[1:], strict=True)]
        rendered.append((x, y))

    total_nats = 0.0
    total_bytes = 0
    scored_tokens = 0

    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(rendered), device_batch_size):
            batch = rendered[start : start + device_batch_size]
            seq_len = max(len(x) for x, _ in batch)
            x_t = torch.full((len(batch), seq_len), bos_id, dtype=torch.long, device=device)
            y_t = torch.full((len(batch), seq_len), -1, dtype=torch.long, device=device)
            for row_idx, (x_i, y_i) in enumerate(batch):
                n = len(x_i)
                x_t[row_idx, :n] = torch.tensor(x_i, dtype=torch.long, device=device)
                y_t[row_idx, :n] = torch.tensor(y_i, dtype=torch.long, device=device)
            loss = model(x_t, y_t, loss_reduction="none").view(-1)
            y_flat = y_t.view(-1)
            tb = token_bytes_padded[y_flat]
            mask_pos = tb > 0
            total_nats += float(loss.float()[mask_pos].sum().item())
            total_bytes += int(tb.sum().item())
            scored_tokens += int(mask_pos.sum().item())
    finally:
        if was_training:
            model.train()

    bpb = float("inf") if total_bytes == 0 else total_nats / (math.log(2.0) * total_bytes)
    return {
        "bpb": bpb,
        "conversations": len(conversations),
        "scored_conversations": len(rendered),
        "scored_tokens": scored_tokens,
        "scored_bytes": total_bytes,
        "truncated_conversations": truncated,
    }


# -----------------------------------------------------------------------------
# Deterministic Sequential Lossless FineWeb Val Prose BPB


def _sequential_parquet_batches(parquet_paths: list[str | Path], batch_size: int = 128):
    """Deterministic unshuffled infinite iterator over parquet text batches."""
    if not parquet_paths:
        raise ValueError("No validation parquet files provided")
    epoch = 1
    while True:
        for pq_idx, path in enumerate(parquet_paths):
            pf = pq.ParquetFile(path)
            for rg_idx in range(pf.num_row_groups):
                texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
                for row in range(0, len(texts), batch_size):
                    yield texts[row : row + batch_size], {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch, "row": row}
        epoch += 1


def _lossless_val_batches(
    tokenizer: Any,
    parquet_paths: list[str | Path],
    B: int,
    T: int,
    device: torch.device,
    *,
    tokenizer_threads: int = 4,
    tokenizer_batch_size: int = 128,
):
    batches = _sequential_parquet_batches(parquet_paths, batch_size=tokenizer_batch_size)
    stream = _SourceTokenStream(tokenizer, tokenizer_threads, batches, None)
    row_buf = torch.empty((B, T + 1), dtype=torch.long)
    try:
        while True:
            for row_idx in range(B):
                stream.fill(row_buf[row_idx])
            x = row_buf[:, :-1].contiguous().to(device)
            y = row_buf[:, 1:].contiguous().to(device)
            yield x, y
    finally:
        batches.close()


@torch.no_grad()
def evaluate_fineweb_val_bpb(
    model: torch.nn.Module,
    tokenizer: Any,
    token_bytes: torch.Tensor,
    *,
    max_seq_len: int,
    device_batch_size: int = 8,
    eval_tokens: int = DEFAULT_FINEWEB_EVAL_TOKENS,
    source_name: str = DEFAULT_FINEWEB_VAL_SOURCE,
    parquet_paths: list[str | Path] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Score deterministic sequential lossless prose BPB on fineweb_pt15/val."""
    if parquet_paths is None:
        parquet_paths = list_parquet_files(source_name, "val")
    if not parquet_paths:
        raise ValueError(f"No val parquet files found for prose source '{source_name}'")
    if device is None:
        device = model.get_device() if hasattr(model, "get_device") else next(model.parameters()).device
    device = torch.device(device)
    tokens_per_batch = device_batch_size * max_seq_len
    eval_steps = max(1, eval_tokens // tokens_per_batch)
    actual_tokens = eval_steps * tokens_per_batch

    was_training = model.training
    model.eval()
    gen = _lossless_val_batches(tokenizer, parquet_paths, device_batch_size, max_seq_len, device)
    try:
        bpb = float(evaluate_bpb(model, gen, eval_steps, token_bytes.to(device), masked_targets=False))
    finally:
        gen.close()
        if was_training:
            model.train()

    return {
        "fineweb_val_bpb": bpb,
        "fineweb_val_source": source_name,
        "fineweb_val_steps": eval_steps,
        "fineweb_val_tokens": actual_tokens,
    }


def _extract_pt_mixture_from_meta(meta: dict[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(meta, dict):
        return None
    ledger = meta.get("compute_ledger")
    if isinstance(ledger, dict):
        for stage in reversed(ledger.get("stages", [])):
            if stage.get("stage") == "base_train" and isinstance(stage.get("mixture"), dict):
                return stage["mixture"]
    if isinstance(meta.get("mixture"), dict):
        return meta["mixture"]
    return None


# -----------------------------------------------------------------------------
# CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage holdout dev-loss exporter & evaluator")
    parser.add_argument("--export-holdout", type=str, default=None, help="export clean holdout slices into this dir")
    parser.add_argument("--suite", type=str, default="data/val", help="evaluation suite for decontamination")
    parser.add_argument("--max-tinygsm", type=int, default=2000, help="cap exported tinygsm holdout rows (<=0 = all)")
    parser.add_argument("--max-python-synth", type=int, default=2000, help="cap exported python_synth holdout rows (<=0 = all)")
    parser.add_argument("--verify-train-jsonl", nargs="*", default=None, help="optional train JSONLs to verify disjointness")

    parser.add_argument("--model", type=str, default=None, help="SFT checkpoint spec (e.g. sft:d12)")
    parser.add_argument("--pt-model", type=str, default=None, help="optional PT checkpoint spec for fineweb_val_bpb")
    parser.add_argument("--holdout-dir", type=str, default=None, help="directory containing exported holdout JSONLs")
    parser.add_argument("--device-batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=None, help="override model context length")
    parser.add_argument("--fineweb-source", type=str, default=DEFAULT_FINEWEB_VAL_SOURCE)
    parser.add_argument("--fineweb-eval-tokens", type=int, default=DEFAULT_FINEWEB_EVAL_TOKENS)
    parser.add_argument("--output", type=str, default=None, help=f"write JSON report (typically *{DEV_LOSS_SUFFIX})")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    args = parser.parse_args(argv)

    if args.export_holdout:
        manifest = export_holdout_slices(
            args.export_holdout,
            suite_dir=args.suite,
            max_tinygsm=args.max_tinygsm if args.max_tinygsm > 0 else None,
            max_python_synth=args.max_python_synth if args.max_python_synth > 0 else None,
            train_jsonl_paths=args.verify_train_jsonl,
        )
        print(f"Exported clean holdout slices to {args.export_holdout}:")
        for name, info in manifest["slices"].items():
            print(f"  {name:14s}: {info['rows']:,} rows (sha256={info['sha256'][:12]}...)")
        if not args.model and not args.pt_model:
            return

    if not args.model and not args.pt_model:
        parser.error("Provide --export-holdout, --model, and/or --pt-model")

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, _, _, _, device = compute_init(device_type)
    if ddp:
        raise RuntimeError("scripts.evaluate_dev_loss runs single-process only")

    result: dict[str, Any] = {}
    token_bytes = get_token_bytes(device=device)

    if args.model:
        holdout_dir = Path(args.holdout_dir or args.export_holdout or (Path(get_base_dir()) / "dev_holdout"))
        model, tokenizer, meta = load_model_spec(args.model, device, phase="eval")
        seq_len = args.max_seq_len or int(model.config.sequence_len)
        sets_report: dict[str, Any] = {}
        slice_bpbs: dict[str, float] = {}
        for name in HOLDOUT_SLICES:
            path = holdout_dir / f"{name}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Holdout slice not found: {path}. Run --export-holdout first.")
            convs = read_jsonl(path)
            metrics = evaluate_conversations_bpb(
                model,
                tokenizer,
                convs,
                token_bytes,
                max_seq_len=seq_len,
                device_batch_size=args.device_batch_size,
                device=device,
            )
            if metrics["scored_bytes"] == 0 or not math.isfinite(metrics["bpb"]):
                raise ValueError(f"Holdout slice '{name}' at {path} has 0 scored bytes")
            sets_report[name] = metrics
            slice_bpbs[name] = metrics["bpb"]
            print(f"  {name:14s}: bpb={metrics['bpb']:.6f} ({metrics['scored_conversations']:,} convs, {metrics['scored_tokens']:,} tok)")
        dev_loss = compute_weighted_dev_loss(slice_bpbs)
        print(f"Weighted dev_loss: {dev_loss:.6f}")
        result.update(
            model=args.model,
            max_seq_len=seq_len,
            holdout_dir=str(holdout_dir),
            weights=DEV_SET_WEIGHTS,
            sets=sets_report,
            dev_loss=dev_loss,
        )
        pt_mix = _extract_pt_mixture_from_meta(meta)
        if pt_mix is not None:
            result["mixture"] = pt_mix
        del model

    if args.pt_model:
        pt_model, pt_tokenizer, pt_meta = load_model_spec(args.pt_model, device, phase="eval")
        pt_seq_len = args.max_seq_len or int(pt_model.config.sequence_len)
        fw_report = evaluate_fineweb_val_bpb(
            pt_model,
            pt_tokenizer,
            token_bytes,
            max_seq_len=pt_seq_len,
            device_batch_size=args.device_batch_size,
            eval_tokens=args.fineweb_eval_tokens,
            source_name=args.fineweb_source,
            device=device,
        )
        print(
            f"Prose val ({fw_report['fineweb_val_source']}): "
            f"fineweb_val_bpb={fw_report['fineweb_val_bpb']:.6f} ({fw_report['fineweb_val_tokens']:,} tok)"
        )
        result["pt_model"] = args.pt_model
        result.update(fw_report)
        pt_mix = _extract_pt_mixture_from_meta(pt_meta)
        if pt_mix is not None and "mixture" not in result:
            result["mixture"] = pt_mix
        del pt_model

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(f"Wrote {args.output}")

    compute_cleanup()


if __name__ == "__main__":
    main()
