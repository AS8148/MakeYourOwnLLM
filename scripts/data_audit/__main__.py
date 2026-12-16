"""Command line of the read-only data audits: raw pretraining, raw SFT, and built data.

`pretrain` scans the cached raw pretraining shards, `sft` the cached raw SFT rows, and `built`
the outputs of `scripts.prepare_data` (see `scripts/data_audit/built.py`). Each prints a JSON
report.

Usage:
    python -m scripts.data_audit pretrain --config configs/data/final_pt_stageC.json \
        --sources fineweb_pt15
    python -m scripts.data_audit built --config configs/data/final_sft_stageC.json \
        --sources final_gsm8k,final_mbpp --output results/audit-built.json
"""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from tempfile import gettempdir


def _sources(value: str) -> list[str]:
    """Parse a comma-separated list of source names."""
    names = [name.strip() for name in value.split(",")]
    if not all(names):
        raise argparse.ArgumentTypeError("expected comma-separated, nonempty source names")
    return names


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the selected read-only pretrain, SFT, or built-data audit."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.data_audit",
        description="Audit cached inputs, raw sources, or built training data.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", required=True, type=Path, help="official JSON build config")
    common.add_argument(
        "--base-dir",
        type=Path,
        help="official cache (default: $NANOCHAT_BASE_DIR or ~/.cache/nanochat)",
    )
    common.add_argument("--output", type=Path, help="JSON report path (default: stdout)")
    scan = argparse.ArgumentParser(add_help=False, parents=[common])
    scan.add_argument(
        "--sources",
        type=_sources,
        help="comma-separated names (default: configured sources for this stage)",
    )
    scan.add_argument(
        "--sample-size", type=int, default=50, help="review sample size (default: 50)"
    )
    scan.add_argument("--seed", type=int, default=1337, help="sampling seed (default: 1337)")
    scan.add_argument(
        "--max-seq-len", type=int, default=1024, help="context length in tokens (default: 1024)"
    )
    scan.add_argument(
        "--scratch-dir",
        type=Path,
        help="workspace for temporary files (default: system temp directory)",
    )

    stages = parser.add_subparsers(dest="stage", required=True)
    pretrain = stages.add_parser("pretrain", parents=[scan], help="audit raw pretraining sources")
    sft = stages.add_parser("sft", parents=[scan], help="audit raw SFT sources")
    built = stages.add_parser("built", parents=[scan], help="audit built training data")
    built.add_argument(
        "--pretrain-mixture",
        help="pretraining mixture: JSON file, inline JSON, or source:weight,... (default: "
        "equal-weight diagnostic)",
    )
    available_cpus = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    )
    for parallel_stage, worker_cap in ((pretrain, 4), (sft, 4), (built, 8)):
        parallel_stage.add_argument(
            "--scan-workers",
            type=int,
            default=min(worker_cap, available_cpus or 1),
            help="parallel scan workers (default: %(default)s; 1 runs serially)",
        )
    args = parser.parse_args(argv)
    if args.sample_size < 0:
        parser.error("--sample-size must be nonnegative")
    if args.max_seq_len < 1:
        parser.error("--max-seq-len must be positive")
    if args.scan_workers < 1:
        parser.error("--scan-workers must be positive")

    args.base_dir = (
        (
            args.base_dir
            or Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache" / "nanochat")
        )
        .expanduser()
        .resolve()
    )
    if args.scratch_dir is None:
        args.scratch_dir = Path(gettempdir())
    else:
        args.scratch_dir = args.scratch_dir.expanduser()
        args.scratch_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NANOCHAT_BASE_DIR"] = str(args.base_dir)
    # Send helper output to stderr so stdout contains only the JSON report.
    with redirect_stdout(sys.stderr):
        stage = import_module(f".{args.stage}", package=__package__)
        report = stage.audit(args)

    errors = report["errors"]
    if not isinstance(errors, list):
        raise TypeError("audit report 'errors' must be a list")
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(payload)
    else:
        args.output.write_text(payload, encoding="utf-8")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
