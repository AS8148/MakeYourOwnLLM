"""Offline diagnostics commands. Receipts are JSON; human diagnostics go to stderr."""

import argparse
import json
import sys
from pathlib import Path

from . import (
    curves,
    decision,
    defaults_probe,
    diagnosis,
    exposure,
    probes,
    release,
    rl_accounting,
    runtime,
    telemetry,
)


def main(argv=None):
    """Parse CLI arguments, dispatch the selected diagnostic command, and emit its v1 JSON receipt."""
    parser = argparse.ArgumentParser(prog="python -m scripts.diagnostics")
    parser.add_argument("--run-id", required=True, help="recorded launch or comparison ID")
    parser.add_argument("--output", type=Path, help="write a new JSON receipt to this path instead of stdout")
    commands = parser.add_subparsers(dest="command", required=True)
    for module in (runtime, exposure, telemetry, curves, decision, diagnosis, probes,
                   defaults_probe, rl_accounting, release):
        module.register(commands)
    args = parser.parse_args(argv)
    if not args.run_id.strip():
        parser.error("--run-id cannot be blank")
    try:
        if args.output is not None:
            if args.output.exists() or args.output.is_symlink():
                raise ValueError(f"output already exists: {args.output}")
            if not args.output.parent.is_dir():
                raise ValueError(f"output parent is not a directory: {args.output.parent}")
        result = args.handler(args)
        if (not isinstance(result, dict) or result.get("schema_version") != 1
                or result.get("run_id") != args.run_id or result.get("tool") != args.command
                or not result.get("scope") or result.get("status") not in {"ok", "failed", "partial", "not_observed"}):
            raise ValueError("command did not return a v1 diagnostic receipt")
        payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            sys.stdout.write(payload)
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, AttributeError) as exc:
        print(f"{parser.prog} {args.command}: {exc}", file=sys.stderr)
        return 2
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
