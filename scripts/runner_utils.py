"""Typed helper CLI replacing inline Python heredocs in `runs/experiment.sh`."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any


def is_valid_pt_file(path: Path) -> bool:
    """Return True if `path` is a non-empty PyTorch zip or pickle checkpoint file."""
    try:
        if path.stat().st_size <= 0:
            return False
        with path.open("rb") as fh:
            head = fh.read(4)
        return head.startswith((b"PK\x03\x04", b"\x80"))
    except OSError:
        return False


def validate_final_mixture_start(raw: str) -> None:
    """Validate that `FINAL_MIXTURE_START` is a finite float strictly inside (0, 1)."""
    try:
        val = float(raw)
    except ValueError as exc:
        raise SystemExit(f"ERROR: FINAL_MIXTURE_START must be a float in (0, 1) (got {raw!r})") from exc
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise SystemExit(f"ERROR: FINAL_MIXTURE_START must be a float in (0, 1) (got {raw!r})")


_FLOAT_SPECS: tuple[tuple[str, float, float | None, bool, bool], ...] = (
    ("WEIGHT_DECAY", 0.0, None, False, True),
    ("WARMDOWN_RATIO", 0.0, 1.0, False, True),
    ("FINAL_LR_FRAC", 0.0, 1.0, False, True),
    ("ANNEAL_FINAL_LR_FRAC", 0.0, 1.0, False, True),
    ("PT_MATRIX_LR", 0.0, None, True, True),
    ("PT_EMBEDDING_LR", 0.0, None, True, True),
    ("PT_UNEMBEDDING_LR", 0.0, None, True, True),
    ("PT_SCALAR_LR", 0.0, None, True, True),
    ("SFT_INIT_LR_FRAC", 0.0, None, True, False),
    ("SFT_WARMUP_RATIO", 0.0, 1.0, False, False),
    ("SFT_WARMDOWN_RATIO", 0.0, 1.0, False, True),
    ("SFT_FINAL_LR_FRAC", 0.0, 1.0, False, True),
    ("SFT_EMBEDDING_LR", 0.0, None, True, True),
    ("SFT_UNEMBEDDING_LR", 0.0, None, True, True),
    ("SFT_MATRIX_LR", 0.0, None, True, True),
    ("SFT_WEIGHT_DECAY", 0.0, None, False, True),
    ("SFT_SWA_START_FRAC", 0.0, 1.0, False, True),
)


def validate_floats(values: list[str] | None = None, *, from_env: bool = False) -> None:
    """Validate all numeric float environment knobs used by `runs/experiment.sh`."""
    if from_env:
        raw_values = [os.environ.get(name, "") for name, *_ in _FLOAT_SPECS]
    else:
        if values is None or len(values) != len(_FLOAT_SPECS):
            got = 0 if values is None else len(values)
            raise SystemExit(f"ERROR: expected {len(_FLOAT_SPECS)} float arguments, got {got}")
        raw_values = values
    for (name, lo, hi, strict_lo, optional), raw in zip(_FLOAT_SPECS, raw_values, strict=True):
        if optional and raw == "":
            continue
        try:
            val = float(raw)
        except ValueError as exc:
            raise SystemExit(f"ERROR: {name} must be a finite float (got {raw!r})") from exc
        if not math.isfinite(val):
            raise SystemExit(f"ERROR: {name} must be finite (got {raw!r})")
        if strict_lo and not (val > lo):
            raise SystemExit(f"ERROR: {name} must be > {lo} (got {raw!r})")
        if not strict_lo and val < lo:
            raise SystemExit(f"ERROR: {name} must be >= {lo} (got {raw!r})")
        if hi is not None and val > hi:
            raise SystemExit(f"ERROR: {name} must be <= {hi} (got {raw!r})")


def stage_readonly_tree(src_root: Path, dst_root: Path) -> None:
    """Mirror directory hierarchy with writable subdirs and leaf file symlinks."""
    src = src_root.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    if src == dst_root.resolve():
        return
    visited: set[tuple[int, int]] = set()
    for root, dirs, files in os.walk(src, followlinks=True):
        try:
            st = os.stat(root)
            key = (st.st_dev, st.st_ino)
        except OSError:
            dirs[:] = []
            continue
        if key in visited:
            dirs[:] = []
            continue
        visited.add(key)
        rel = Path(root).relative_to(src)
        target_dir = dst_root / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            src_file = Path(root) / fname
            dst_file = target_dir / fname
            if dst_file.is_symlink() and not dst_file.exists():
                dst_file.unlink()
            if not dst_file.exists() and not dst_file.is_symlink():
                os.symlink(src_file, dst_file)


def sync_new_real_files(src_root: Path, dst_root: Path) -> None:
    """Atomically persist real staged files to `dst_root` (NFSv4-safe) and symlink back."""
    dst_root.mkdir(parents=True, exist_ok=True)
    dst_resolved = dst_root.resolve()
    if src_root.resolve() == dst_resolved:
        return
    pid = os.getpid()

    for root, dirs, files in os.walk(src_root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
        rel = Path(root).relative_to(src_root)
        target_dir = dst_resolved / rel
        ordered = sorted(files, key=lambda n: (n == "manifest.json", n))
        for fname in ordered:
            if fname.endswith((".lock", ".tmp")) or ".tmp." in fname or ".link." in fname:
                continue
            src_file = Path(root) / fname
            if src_file.is_symlink() or not src_file.is_file():
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
            dst_file = target_dir / fname
            tmp_dst = target_dir / f".{fname}.tmp.{pid}"
            try:
                # Pure copyfile (no chmod/chown/utime) to stay NFSv4-safe on root-squashed PVCs.
                shutil.copyfile(src_file, tmp_dst)
                os.replace(tmp_dst, dst_file)
            except BaseException:
                try:
                    tmp_dst.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            for orphan in target_dir.glob(f".{fname}.tmp.*"):
                try:
                    orphan.unlink(missing_ok=True)
                except OSError:
                    pass
            tmp_link = src_file.with_name(f".{fname}.link.{pid}")
            try:
                tmp_link.unlink(missing_ok=True)
                os.symlink(dst_file, tmp_link)
                os.replace(tmp_link, src_file)
            except BaseException:
                try:
                    tmp_link.unlink(missing_ok=True)
                except OSError:
                    pass
                raise


def list_config_sources(config_path: str, kind: str) -> list[str]:
    """Return ordered source names for `kind` from either RL registry or JSON config."""
    if kind == "rl":
        from nanochat.rl import PROBLEM_SOURCES

        return list(PROBLEM_SOURCES.keys())
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return list((cfg.get(kind) or {}).keys())


_ALLOWLIST_NOTE_RE = re.compile(r"\(allowlist_path=([^)]+)\)")


def _norm_spec(spec: Any) -> Any:
    if not isinstance(spec, dict):
        return spec
    return {k: v for k, v in spec.items() if not (k == "data_flops" and v == 0)}


def _specs_equivalent(old_spec: Any, new_spec: Any) -> bool:
    a = _norm_spec(old_spec)
    b = _norm_spec(new_spec)
    if a == b:
        return True
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    a_rest = {k: v for k, v in a.items() if k != "notes"}
    b_rest = {k: v for k, v in b.items() if k != "notes"}
    if a_rest != b_rest:
        return False
    na, nb = a.get("notes"), b.get("notes")
    if not (isinstance(na, str) and isinstance(nb, str)):
        return False
    ma, mb = _ALLOWLIST_NOTE_RE.search(na), _ALLOWLIST_NOTE_RE.search(nb)
    if not (ma and mb):
        return False
    if _ALLOWLIST_NOTE_RE.sub("(allowlist_path=<ALLOWLIST>)", na) != _ALLOWLIST_NOTE_RE.sub(
        "(allowlist_path=<ALLOWLIST>)", nb
    ):
        return False
    pa, pb = Path(ma.group(1)), Path(mb.group(1))
    try:
        if not (pa.is_file() and pb.is_file()):
            return False
        return hashlib.sha256(pa.read_bytes()).hexdigest() == hashlib.sha256(pb.read_bytes()).hexdigest()
    except OSError:
        return False


def source_is_up_to_date(kind: str, name: str, config_path: str = "") -> bool:
    """Return True if the built data source manifest and outputs match current specs."""
    from nanochat.datapipe import (
        PIPELINE_VERSION,
        exclude_signature,
        read_manifest,
        source_root,
        suite_signature,
    )

    if kind == "rl":
        from nanochat.rl import PROBLEM_SOURCES, excluded_problems

        spec = PROBLEM_SOURCES.get(name)
        exclude_sig = exclude_signature(excluded_problems(name))
    else:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        spec = (cfg.get(kind) or {}).get(name)
        exclude_sig = None

    if spec is None:
        return False

    try:
        old = read_manifest(name, kind)
    except (OSError, json.JSONDecodeError, ValueError):
        return False
    if not isinstance(old, dict):
        return False
    if not _specs_equivalent(old.get("spec"), spec):
        return False
    if old.get("pipeline_version") != PIPELINE_VERSION:
        return False
    decontam = old.get("decontamination") or {}
    if decontam.get("suites") != suite_signature(["data/val"]):
        return False
    if decontam.get("exclude") != exclude_sig:
        return False

    outputs = old.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        return False
    root = Path(source_root(name, kind))
    for item in outputs:
        if not isinstance(item, dict) or not item.get("file"):
            return False
        fpath = root / item["file"]
        try:
            st = fpath.stat()
        except OSError:
            return False
        expected_bytes = item.get("bytes")
        if not isinstance(expected_bytes, int) or st.st_size != expected_bytes:
            return False
    return True


_META_STEP_RE = re.compile(r"meta_(\d+)\.json")
_CKPT_FILE_RE = re.compile(r"^(?:meta|model|optim)_(\d+)(?:_rank\d+)?\.(?:json|pt)$")


def find_highest_valid_base_ckpt(ckpt_dir: Path, expected_nproc: int, max_step: int | None = None) -> int:
    """Return the highest valid resumable base checkpoint step <= max_step, or -1."""
    if not ckpt_dir.is_dir():
        return -1

    candidates: list[tuple[int, Path]] = []
    for meta_path in ckpt_dir.glob("meta_*.json"):
        m = _META_STEP_RE.fullmatch(meta_path.name)
        if m:
            step = int(m.group(1))
            if max_step is not None and step > max_step:
                continue
            candidates.append((step, meta_path))
    candidates.sort(key=lambda x: x[0], reverse=True)

    for step, meta_path in candidates:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        if meta.get("step") != step or meta.get("world_size") != expected_nproc:
            continue
        if not is_valid_pt_file(ckpt_dir / f"model_{step:06d}.pt"):
            continue
        shard_prefix = f"optim_{step:06d}_rank"
        actual_shards = {p.name for p in ckpt_dir.glob(f"{shard_prefix}*.pt")}
        expected_shards = {f"{shard_prefix}{r}.pt" for r in range(expected_nproc)}
        if actual_shards != expected_shards:
            continue
        if not all(is_valid_pt_file(ckpt_dir / name) for name in expected_shards):
            continue
        return step
    return -1


def prune_base_checkpoints(ckpt_dir: Path, keep_last: int, final_step: int, keep_steps_raw: str = "") -> None:
    """Keep the latest `keep_last` steps, `final_step`, and `keep_steps_raw`; delete older files."""
    if keep_last < 0:
        raise SystemExit(f"ERROR: keep_last must be a non-negative integer (got {keep_last})")
    if not ckpt_dir.is_dir():
        return

    steps: set[int] = set()
    for p in ckpt_dir.iterdir():
        m = _CKPT_FILE_RE.match(p.name)
        if m:
            steps.add(int(m.group(1)))

    ordered = sorted(steps, reverse=True)
    keep = set(ordered[:keep_last])
    keep.add(final_step)
    for tok in keep_steps_raw.split(","):
        tok = tok.strip()
        if tok:
            keep.add(int(tok))

    for p in ckpt_dir.iterdir():
        m = _CKPT_FILE_RE.match(p.name)
        if m and int(m.group(1)) not in keep:
            try:
                p.unlink()
            except OSError:
                pass


def is_valid_sft_ckpt(ckpt_dir: Path, target_step: int) -> bool:
    """Return True if `ckpt_dir` holds a valid SFT checkpoint at `target_step`."""
    meta_path = ckpt_dir / f"meta_{target_step:06d}.json"
    model_path = ckpt_dir / f"model_{target_step:06d}.pt"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("step") != target_step:
            return False
        return is_valid_pt_file(model_path)
    except (OSError, json.JSONDecodeError, ValueError):
        return False


_SFT_MIXTURE_SLOTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("final_tinygsm_qwen_full", "final_tinygsm_clean"), "1.9368"),
    (("final_magicoder_py_qwen_purebare", "final_magicoder_py_clean"), "2.0757"),
    (("final_smoltalk_py_qwen_1def_mbpp", "final_smoltalk_py_clean"), "3.6482"),
    (("final_mbpp",), "6.7303"),
    (("final_gsm8k",), "6.1013"),
)


def resolve_sft_mixture(sft_cfg_path: Path) -> str:
    """Derive the Stage C canonical SFT mixture spec from keys present in `sft_cfg_path`."""
    cfg = json.loads(sft_cfg_path.read_text(encoding="utf-8"))
    keys = set((cfg.get("sft") or {}).keys())
    parts: list[str] = []
    for candidates, weight in _SFT_MIXTURE_SLOTS:
        for key in candidates:
            if key in keys:
                parts.append(f"{key}:{weight}")
                break
    if not parts:
        raise SystemExit(f"No recognized SFT mixture keys in {sft_cfg_path} (found {sorted(keys)})")
    return ",".join(parts)


def inspect_rl_progress(rl_root: Path, tag: str, target_math: float, target_code: float) -> str:
    """Inspect RL checkpoints for `tag` and `{tag}_resume_src` and return progress line."""
    best: tuple[tuple[float, int, int], str, int, int, int] | None = None
    for priority, cand_tag in ((1, tag), (0, f"{tag}_resume_src")):
        ckpt_dir = rl_root / cand_tag
        if not ckpt_dir.is_dir():
            continue
        for meta_path in ckpt_dir.glob("meta_*.json"):
            m = _META_STEP_RE.fullmatch(meta_path.name)
            if not m:
                continue
            step = int(m.group(1))
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(meta, dict):
                continue
            if not is_valid_pt_file(ckpt_dir / f"model_{step:06d}.pt"):
                continue
            stages = (meta.get("compute_ledger") or {}).get("stages") or []
            done_math = sum(float(s.get("math_tokens", 0.0)) for s in stages if isinstance(s, dict) and s.get("stage") == "rl")
            done_code = sum(float(s.get("code_tokens", 0.0)) for s in stages if isinstance(s, dict) and s.get("stage") == "rl")
            rem_math = max(0, round(target_math - done_math))
            rem_code = max(0, round(target_code - done_code))
            score = (done_math + done_code, priority, step)
            if best is None or score > best[0]:
                best = (score, cand_tag, step, rem_math, rem_code)

    if best is None:
        return f"fresh {tag} -1 {int(target_math)} {int(target_code)}"

    _, best_tag, best_step, rem_math, rem_code = best
    if rem_math == 0 and rem_code == 0:
        return f"done {best_tag} {best_step} 0 0"
    return f"resume {best_tag} {best_step} {rem_math} {rem_code}"


def stage_rl_resume_source(rl_root: Path, src_tag: str, dst_tag: str, step: int, main_tag: str) -> None:
    """Copy RL checkpoint `step` from `src_tag` to `dst_tag` and clear stale files in `main_tag`."""
    src_dir = rl_root / src_tag
    dst_dir = rl_root / dst_tag
    main_dir = rl_root / main_tag

    model_name = f"model_{step:06d}.pt"
    meta_name = f"meta_{step:06d}.json"
    if src_dir.resolve() != dst_dir.resolve():
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in (model_name, meta_name):
            tmp = dst_dir / f".{name}.tmp"
            shutil.copyfile(src_dir / name, tmp)
            tmp.replace(dst_dir / name)
        for p in dst_dir.iterdir():
            if p.name not in (model_name, meta_name) and (p.is_file() or p.is_symlink()):
                p.unlink(missing_ok=True)

    # Clear stale lower-progress checkpoints from main_dir so resumed chat_rl (which resets step=0)
    # cannot be shadowed by an earlier preempted checkpoint with a higher step number.
    if main_dir.is_dir() and main_dir.resolve() != dst_dir.resolve():
        for p in main_dir.iterdir():
            if p.is_file() or p.is_symlink():
                p.unlink(missing_ok=True)


def check_budget(plan_path: Path, *, print_full_report: bool = False) -> str:
    """Validate plan FLOPs against B = 3.0e18 and the 98.05% default-plan cap."""
    from scripts.plan_budget import cost, print_report

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    report = cost(plan)
    if print_full_report:
        print_report(plan, report)
    total = float(report["total"])
    budget = float(report["budget"])
    ratio = total / budget
    if not report.get("within"):
        raise SystemExit(f"ERROR: plan {plan_path} exceeds compute budget ({ratio:.4%})")
    if plan_path.as_posix().endswith("configs/plans/final_w6b_stageC.json") and ratio > 0.9805:
        raise SystemExit(f"ERROR: default plan {plan_path} exceeds 98.05% cap ({ratio:.4%})")
    return f"Budget check PASSED: {total:.3e} / {budget:.3e} ({ratio:.4%})"


def _cmd_validate_final_mixture_start(args: argparse.Namespace) -> int:
    validate_final_mixture_start(args.value)
    return 0


def _cmd_validate_floats(args: argparse.Namespace) -> int:
    validate_floats(args.values, from_env=args.from_env)
    return 0


def _cmd_stage_readonly_tree(args: argparse.Namespace) -> int:
    stage_readonly_tree(args.src, args.dst)
    return 0


def _cmd_sync_new_real_files(args: argparse.Namespace) -> int:
    sync_new_real_files(args.src, args.dst)
    return 0


def _cmd_list_config_sources(args: argparse.Namespace) -> int:
    for name in list_config_sources(args.config_path, args.kind):
        print(name)
    return 0


def _cmd_source_is_up_to_date(args: argparse.Namespace) -> int:
    return 0 if source_is_up_to_date(args.kind, args.name, args.config_path) else 1


def _cmd_find_highest_valid_base_ckpt(args: argparse.Namespace) -> int:
    max_step = int(args.max_step) if args.max_step else None
    print(find_highest_valid_base_ckpt(args.ckpt_dir, args.expected_nproc, max_step))
    return 0


def _cmd_prune_base_checkpoints(args: argparse.Namespace) -> int:
    prune_base_checkpoints(args.ckpt_dir, args.keep_last, args.final_step, args.keep_steps)
    return 0


def _cmd_is_valid_sft_ckpt(args: argparse.Namespace) -> int:
    return 0 if is_valid_sft_ckpt(args.ckpt_dir, args.target_step) else 1


def _cmd_resolve_sft_mixture(args: argparse.Namespace) -> int:
    print(resolve_sft_mixture(args.sft_cfg_path))
    return 0


def _cmd_inspect_rl_progress(args: argparse.Namespace) -> int:
    print(inspect_rl_progress(args.rl_root, args.tag, args.target_math, args.target_code))
    return 0


def _cmd_stage_rl_resume_source(args: argparse.Namespace) -> int:
    stage_rl_resume_source(args.rl_root, args.src_tag, args.dst_tag, args.step, args.main_tag)
    return 0


def _cmd_check_budget(args: argparse.Namespace) -> int:
    print(check_budget(args.plan_path, print_full_report=args.print_report))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.runner_utils")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fms = sub.add_parser("validate-final-mixture-start")
    p_fms.add_argument("value")
    p_fms.set_defaults(handler=_cmd_validate_final_mixture_start)

    p_flt = sub.add_parser("validate-floats")
    p_flt.add_argument("--from-env", action="store_true")
    p_flt.add_argument("values", nargs="*")
    p_flt.set_defaults(handler=_cmd_validate_floats)

    p_stage = sub.add_parser("stage-readonly-tree")
    p_stage.add_argument("src", type=Path)
    p_stage.add_argument("dst", type=Path)
    p_stage.set_defaults(handler=_cmd_stage_readonly_tree)

    p_sync = sub.add_parser("sync-new-real-files")
    p_sync.add_argument("src", type=Path)
    p_sync.add_argument("dst", type=Path)
    p_sync.set_defaults(handler=_cmd_sync_new_real_files)

    p_list = sub.add_parser("list-config-sources")
    p_list.add_argument("config_path")
    p_list.add_argument("kind")
    p_list.set_defaults(handler=_cmd_list_config_sources)

    p_upd = sub.add_parser("source-is-up-to-date")
    p_upd.add_argument("kind")
    p_upd.add_argument("name")
    p_upd.add_argument("config_path", nargs="?", default="")
    p_upd.set_defaults(handler=_cmd_source_is_up_to_date)

    p_find = sub.add_parser("find-highest-valid-base-ckpt")
    p_find.add_argument("ckpt_dir", type=Path)
    p_find.add_argument("expected_nproc", type=int)
    p_find.add_argument("max_step", nargs="?", default="")
    p_find.set_defaults(handler=_cmd_find_highest_valid_base_ckpt)

    p_prune = sub.add_parser("prune-base-checkpoints")
    p_prune.add_argument("ckpt_dir", type=Path)
    p_prune.add_argument("keep_last", type=int)
    p_prune.add_argument("final_step", type=int)
    p_prune.add_argument("keep_steps", nargs="?", default="")
    p_prune.set_defaults(handler=_cmd_prune_base_checkpoints)

    p_sft = sub.add_parser("is-valid-sft-ckpt")
    p_sft.add_argument("ckpt_dir", type=Path)
    p_sft.add_argument("target_step", type=int)
    p_sft.set_defaults(handler=_cmd_is_valid_sft_ckpt)

    p_mix = sub.add_parser("resolve-sft-mixture")
    p_mix.add_argument("sft_cfg_path", type=Path)
    p_mix.set_defaults(handler=_cmd_resolve_sft_mixture)

    p_rl = sub.add_parser("inspect-rl-progress")
    p_rl.add_argument("rl_root", type=Path)
    p_rl.add_argument("tag")
    p_rl.add_argument("target_math", type=float)
    p_rl.add_argument("target_code", type=float)
    p_rl.set_defaults(handler=_cmd_inspect_rl_progress)

    p_rl_stage = sub.add_parser("stage-rl-resume-source")
    p_rl_stage.add_argument("rl_root", type=Path)
    p_rl_stage.add_argument("src_tag")
    p_rl_stage.add_argument("dst_tag")
    p_rl_stage.add_argument("step", type=int)
    p_rl_stage.add_argument("main_tag")
    p_rl_stage.set_defaults(handler=_cmd_stage_rl_resume_source)

    p_budget = sub.add_parser("check-budget")
    p_budget.add_argument("--print-report", action="store_true")
    p_budget.add_argument("plan_path", type=Path)
    p_budget.set_defaults(handler=_cmd_check_budget)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected `runner_utils` subcommand."""
    args = _build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
