"""Measure a real data-preparation command on Linux without changing its inputs.

Example: python -m scripts.profile_data_build --scratch /path/to/source.spill \
    --scratch /path/to/source.building -- python -m scripts.prepare_data ...

The final JSON line reports sampled peaks, which are lower bounds in time. RSS
sums individual processes and can double-count shared pages. Scratch counts
logical file bytes under the specified, non-overlapping paths only.
"""

import argparse
import json
import os
from pathlib import Path
import stat
import time

import psutil


def _directory_bytes(path):
    total = 0
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        total += _directory_bytes(entry.path)
                    else:
                        total += entry.stat(follow_symlinks=False).st_size
                except (FileNotFoundError, NotADirectoryError):
                    continue
    except (FileNotFoundError, NotADirectoryError):
        # A spill directory can disappear while its siblings are still present.
        pass
    return total


def file_bytes(path):
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return 0
    return _directory_bytes(path) if stat.S_ISDIR(info.st_mode) else info.st_size


def sample_bytes(paths):
    return sum(map(file_bytes, paths))


def tree_rss(root):
    try:
        processes = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required after --")

    interval = 0.1
    started = time.monotonic()
    process = psutil.Popen(command)
    peak_rss = peak_scratch = 0
    samples = 0
    while True:
        peak_rss = max(peak_rss, tree_rss(process))
        peak_scratch = max(peak_scratch, sample_bytes(args.scratch))
        samples += 1
        returncode = process.poll()
        if returncode is not None:
            break
        time.sleep(interval)

    print(json.dumps({
        "command": command,
        "base_dir": os.environ.get("NANOCHAT_BASE_DIR"),
        "returncode": returncode,
        "wall_seconds": round(time.monotonic() - started, 3),
        "sample_interval_seconds": interval,
        "samples": samples,
        "peak_tree_rss_bytes": peak_rss,
        "scratch_paths": [str(path) for path in args.scratch],
        "peak_scratch_file_bytes": peak_scratch if args.scratch else None,
    }), flush=True)
    return returncode if returncode >= 0 else 128 - returncode


if __name__ == "__main__":
    raise SystemExit(main())
