"""Write the Qwen allowlists of the three SFT sources: TinyGSM, SmolTalk-Python, Magicoder-Python.

Last step of the Qwen selection of SFT data. Before it, the candidate rows of each source were
written to a queue with one metadata JSONL row per candidate (its `doc_key` and the facts the
deterministic filters computed), and `qwen_fast_runner` asked Qwen4-35B-A3B about every queued
row, writing JSONL reply logs. This script reads the metadata and the reply logs and writes, per
source, the allowlist of `doc_key`s that `scripts.prepare_data` keeps:

- SmolTalk-Python and Magicoder-Python: rows where Qwen says that the code matches the task, that
  its logic is correct, and that the task is relevant to MBPP-style problems (high or medium).
- TinyGSM: rows where the answer Qwen gives without seeing the code ("blind") equals the value
  that the TinyGSM Python solution returns.

Within an allowlist the keys go from best to worst (higher relevance and cleaner code first; for
TinyGSM, solutions without one-letter variable names first). The last `int(0.003 * total)` keys
are stored as a separate buffer: `prepare_data` puts that many rows of a source with
`val_fraction=0.003` into its validation split, and the buffer keeps every selected row in the
training split.

It also prints the data FLOPs (C_data) of each source: `2 * active parameters * tokens`, summed
over every reply log, including the two control runs (thinking on and off) that measured Qwen on
the check suite. The two Python sources share their cost in proportion to their queued rows.
These are the `data_flops` declared in `configs/data/final_sft_stageC.json`.

The repository stores the allowlists compressed with `gzip -9 -n` (no name, no time stamp): the
result is byte-identical to `configs/allowlists/*_qwen_full_allowlist.json.gz`, whose SHA-256 are
in `configs/allowlists/allowlists.env`.

Usage (the reply logs of a source may be given in any order; controls: thinking on, then off):
    python -m scripts.data_audit.qwen_sft_allowlists --out-dir OUT \\
        --python-queue python_synth_metadata.jsonl \\
        --python-replies python_synth_prod.jsonl \\
        --python-controls python_synth_check_on.jsonl python_synth_check_off.jsonl \\
        --tinygsm-queue tinygsm_all_metadata.jsonl \\
        --tinygsm-replies tinygsm_prod.jsonl tinygsm_rem_c0.jsonl ... tinygsm_rem_c5.jsonl \\
        --tinygsm-controls tinygsm_check_on.jsonl tinygsm_check_off.jsonl
    gzip -9 -n OUT/*_qwen_full_allowlist.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts.data_audit.qwen_python_synth_check import (
    load_python_synth_replies_from_receipt,
    parse_python_synth_verdict,
)
from scripts.data_audit.qwen_tinygsm_check import (
    classify_qwen_vs_code,
    load_tinygsm_replies_from_receipt,
)
from scripts.data_audit.reviewed_sft_clean import write_pinned_allowlist

# Active (per-token) parameters of Qwen4-35B-A3B, computed from the config.json of the served
# snapshot by `_qwen_snapshot_config.load_active_params_from_snapshot_config`.
ACTIVE_PARAMS = 2_862_366_720
# The `val_fraction` of the three sources in configs/data/final_sft_stageC.json.
VAL_FRACTION = 0.003


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries, skipping blank lines."""
    rows = []
    with path.open("rb") as fh:
        for raw in fh:
            if raw.strip():
                rows.append(json.loads(raw.decode("utf-8")))
    return rows


def unique_by_doc_key(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first queue row of every `doc_key`."""
    seen = set()
    unique = []
    for row in rows:
        if row["doc_key"] not in seen:
            seen.add(row["doc_key"])
            unique.append(row)
    return unique


def datapipe_val_count(total_keys: int) -> int:
    """Number of rows `prepare_data` sends to the validation split (same formula as the
    datapipe)."""
    if total_keys <= 20:
        return 0
    return min(500, max(1, int(float(VAL_FRACTION) * total_keys)))


def write_allowlist(path: Path, ordered_keys: list[str]) -> dict[str, Any]:
    """Write an allowlist whose last `datapipe_val_count` keys form the validation buffer."""
    n_val = datapipe_val_count(len(ordered_keys))
    selected = ordered_keys[:-n_val] if n_val > 0 else ordered_keys
    buffer = ordered_keys[-n_val:] if n_val > 0 else []
    info = write_pinned_allowlist(path, selected, val_buffer_keys=buffer)
    assert info["total_keys"] == len(ordered_keys), f"duplicate doc_keys in {path}"
    return info


def python_allowlists(args: argparse.Namespace) -> dict[str, Any]:
    """Write the SmolTalk-Python and Magicoder-Python allowlists and return counts and C_data."""
    replies, usage = load_python_synth_replies_from_receipt(
        args.python_replies, active_params=ACTIVE_PARAMS
    )
    control_flops = []
    for path in args.python_controls:
        _, control_usage = load_python_synth_replies_from_receipt(path, active_params=ACTIVE_PARAMS)
        control_flops.append(int(control_usage["c_data_flops"]))
    rows = unique_by_doc_key(load_jsonl(args.python_queue))

    # Rank admitted rows: relevance high before medium, then single clean code block first
    admitted = {"smoltalk": [], "magicoder": []}
    counts = {"smoltalk": Counter(), "magicoder": Counter()}
    for row in rows:
        assert row["row_id"] in replies, f"no Qwen reply for queued row {row['row_id']}"
        decision, fields = parse_python_synth_verdict(replies[row["row_id"]])
        counts[row["source"]][decision] += 1
        if decision == "admit" and fields is not None:
            multi_block = 1 if row.get("is_multi_block") else 0
            trailing_print = 1 if row.get("has_top_level_trailing_print") else 0
            rank = (
                0 if fields["mbpp_relevance"] == "high" else 1,
                max(multi_block, trailing_print),
                multi_block,
                trailing_print,
            )
            admitted[row["source"]].append((rank, row["doc_key"]))

    # Split C_data between the two sources in proportion to their queued rows (thinking-on control
    # and full run together, thinking-off control apart)
    shared = control_flops[0] + int(usage["c_data_flops"])
    n_smoltalk = sum(1 for row in rows if row["source"] == "smoltalk")
    smoltalk_core = (shared * n_smoltalk) // max(1, len(rows))
    smoltalk_extra = (control_flops[1] * smoltalk_core) // max(1, shared)
    data_flops = {
        "smoltalk": smoltalk_core + smoltalk_extra,
        "magicoder": (shared - smoltalk_core) + (control_flops[1] - smoltalk_extra),
    }

    summary = {}
    for source, name in (("smoltalk", "smoltalk_py"), ("magicoder", "magicoder_py")):
        keys = [key for _, key in sorted(admitted[source])]
        info = write_allowlist(args.out_dir / f"{name}_qwen_full_allowlist.json", keys)
        summary[source] = {
            "verdicts": dict(counts[source]),
            "allowlist": info,
            "data_flops": data_flops[source],
        }
    return summary


def tinygsm_allowlist(args: argparse.Namespace) -> dict[str, Any]:
    """Write the TinyGSM allowlist and return counts and C_data."""
    replies = {}
    total_flops = 0
    for path in args.tinygsm_replies:
        log_replies, usage = load_tinygsm_replies_from_receipt(path, active_params=ACTIVE_PARAMS)
        overlap = replies.keys() & log_replies.keys()
        assert not overlap, f"{len(overlap)} rows of {path} were already answered in another log"
        replies.update(log_replies)
        total_flops += int(usage["c_data_flops"])
    for path in args.tinygsm_controls:
        _, usage = load_tinygsm_replies_from_receipt(path, active_params=ACTIVE_PARAMS)
        total_flops += int(usage["c_data_flops"])
    rows = unique_by_doc_key(load_jsonl(args.tinygsm_queue))

    # Keep rows whose blind Qwen answer equals the value the Python solution returns
    verdicts = Counter()
    corroborated = []
    for row in rows:
        assert row["row_id"] in replies, f"no Qwen reply for queued row {row['row_id']}"
        if row.get("r_code") is None:
            verdicts["no_code_value"] += 1
            continue
        if row.get("unbound_convention", False):
            verdicts["unbound_convention"] += 1
            continue
        verdict = classify_qwen_vs_code(
            replies[row["row_id"]], Fraction(str(row["r_code"])), question=row["question"]
        )
        verdicts[verdict] += 1
        if verdict == "corroborated":
            one_letter_names = 1 if row.get("has_cryptic_single_letter_vars") else 0
            corroborated.append((one_letter_names, row["doc_key"]))

    keys = [key for _, key in sorted(corroborated)]
    info = write_allowlist(args.out_dir / "tinygsm_qwen_full_allowlist.json", keys)
    return {"verdicts": dict(verdicts), "allowlist": info, "data_flops": total_flops}


def main() -> None:
    """Parse the command line, write the three allowlists and print their summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True, help="folder for the allowlists")
    parser.add_argument("--python-queue", type=Path, required=True, help="Python queue metadata")
    parser.add_argument("--python-replies", type=Path, required=True, help="Python reply log")
    parser.add_argument(
        "--python-controls",
        type=Path,
        nargs=2,
        required=True,
        help="control reply logs: thinking on, then thinking off",
    )
    parser.add_argument("--tinygsm-queue", type=Path, required=True, help="TinyGSM queue metadata")
    parser.add_argument(
        "--tinygsm-replies", type=Path, nargs="+", required=True, help="TinyGSM reply logs"
    )
    parser.add_argument(
        "--tinygsm-controls",
        type=Path,
        nargs=2,
        required=True,
        help="control reply logs: thinking on, then thinking off",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = python_allowlists(args)
    summary["tinygsm"] = tinygsm_allowlist(args)
    summary["total_data_flops"] = sum(summary[s]["data_flops"] for s in list(summary))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
