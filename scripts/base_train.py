"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

The training length is --num-iterations (optimizer steps); each step trains on --batch-size sequences of --max-seq-len
tokens. Every FLOP spent here is recorded in the checkpoint's compute ledger (see nanochat/compute.py).
"""

import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import argparse
import gc
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
import wandb

from nanochat.checkpoint_manager import (
    _patch_missing_config_keys,
    _patch_missing_keys,
    find_last_step,
    load_checkpoint,
    save_checkpoint,
)
from nanochat.common import (
    COMPUTE_DTYPE,
    COMPUTE_DTYPE_REASON,
    DummyWandb,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
    get_peak_flops,
    is_ddp_initialized,
    print0,
    print_banner,
)
from nanochat.compute import (
    TOTAL_BUDGET_FLOPS,
    ledger_add_stage,
    ledger_from_meta,
    new_ledger,
)
from nanochat.dataloader import (
    ordered_data_identity,
    summarize_lossless_packing,
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_lossless,
)
from nanochat.datapipe import fingerprints
from nanochat.dataset import format_mixture, list_parquet_files, load_mixture
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3, USE_FA3
from nanochat.gpt import (
    GPT,
    MODEL_ARCHITECTURE_DEFAULTS,
    GPTConfig,
    Linear,
    add_model_architecture_arguments,
    build_model_config,
    build_scaling_reference_config,
)
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes, get_tokenizer
from scripts.diagnostics.telemetry import (
    add_training_arguments,
    open_training_telemetry,
)
from scripts.pt_schedule import DEFAULT_MUON_MOMENTUM_WARMUP_STEPS, muon_momentum


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `scripts.base_train`."""
    parser = argparse.ArgumentParser(description="Pretrain base model")
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
    parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe")
    parser.add_argument("--mixture", type=str, default="configs/mixtures/baseline.json", help="data mixture: json file, inline json, or 'source:weight,...'")
    parser.add_argument("--final-mixture", type=str, default=None, help="optional phase-2 annealing mixture")
    parser.add_argument("--final-mixture-start", type=float, default=None, help="fraction of --num-iterations in (0, 1) to switch to --final-mixture")
    parser.add_argument("--lossless-packing", action="store_true", default=argparse.SUPPRESS, help="preserve document tails and balance actual targets")
    parser.add_argument("--data-seed", type=int, default=argparse.SUPPRESS, help="shuffle training files and row groups before rank sharding")
    add_model_architecture_arguments(parser)
    parser.add_argument("--seed", type=int, default=None, help="explicit initialization seed (default: existing seed 42)")
    parser.add_argument("--init-from", type=str, default=None, help="initialize weights from a base checkpoint '<model_tag>[:<step>]'")
    parser.add_argument("--num-iterations", type=int, required=True, help="number of optimization steps")
    parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: 32 for fresh runs, saved size for resume)")
    parser.add_argument("--batch-size", type=int, default=-1, help="sequences per optimization step (-1 = auto from model size)")
    parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
    parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
    parser.add_argument("--weight-decay", type=float, default=None, help="reference Muon matrix decay before scaling and scheduling (default: 0.28)")
    parser.add_argument("--matrix-lr", type=float, default=None, help="matrix learning rate before batch scaling and scheduling (default: 0.02)")
    parser.add_argument("--matrix-optimizer", choices=("muon", "adamw"), default=None, help="matrix optimizer (default: Muon, or saved kind on resume)")
    parser.add_argument("--matrix-weight-decay", type=float, default=None, help="static AdamW matrix decay (required for fresh AdamW; not scaled)")
    parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
    parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
    parser.add_argument(
        "--muon-momentum-warmup-steps",
        type=int,
        default=None,
        help=f"Muon momentum ramp length (default: {DEFAULT_MUON_MOMENTUM_WARMUP_STEPS} for fresh runs, saved length for resume; 0 skips)",
    )
    parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
    parser.add_argument("--anneal-final-lr-frac", type=float, default=argparse.SUPPRESS, help="optional phase-2 linear LR decay target fraction in [0, 1]")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
    parser.add_argument("--stop-at-step", type=int, default=argparse.SUPPRESS, help="stop early at this step, saving checkpoint+optimizer+dataloader")
    parser.add_argument("--branch-from", type=str, default=argparse.SUPPRESS, help="branch from an un-annealed lossless base checkpoint '<parent_tag>:<step>'")
    parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
    parser.add_argument("--eval-tokens", type=int, default=20 * 524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
    parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
    parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
    add_training_arguments(parser)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict:
    """Validate CLI arguments and return parsed control-flow and data options."""
    if args.num_iterations <= 0 or args.resume_from_step < -1 or args.resume_from_step > args.num_iterations:
        parser.error("--num-iterations must be positive and not less than --resume-from-step (-1 disables resume)")
    if args.muon_momentum_warmup_steps is not None and args.muon_momentum_warmup_steps < 0:
        parser.error("--muon-momentum-warmup-steps must be nonnegative")
    if args.resume_from_step == -1 and args.device_batch_size is None:
        args.device_batch_size = 32

    user_config = vars(args).copy()
    lossless_packing = getattr(args, "lossless_packing", False)
    data_seed = getattr(args, "data_seed", None)
    stop_at_step = getattr(args, "stop_at_step", None)
    branch_from = getattr(args, "branch_from", None)
    anneal_final_lr_frac = getattr(args, "anneal_final_lr_frac", None)
    # Strip control-flow-only flags so branched/stopped checkpoints match single-pass user_config.
    user_config.pop("stop_at_step", None)
    user_config.pop("branch_from", None)

    resuming = args.resume_from_step != -1
    branching = branch_from is not None
    branch_parent_tag = None
    branch_step = None
    if branching:
        if resuming:
            parser.error("--branch-from is mutually exclusive with --resume-from-step")
        if args.init_from is not None:
            parser.error("--branch-from is mutually exclusive with --init-from")
        if not lossless_packing:
            parser.error("--branch-from requires --lossless-packing")
        if not args.model_tag or not args.model_tag.strip():
            parser.error("--branch-from requires a non-empty --model-tag")
        if branch_from.count(":") != 1:
            parser.error("--branch-from must have format '<parent_tag>:<step>'")
        branch_parent_tag, branch_step_str = branch_from.split(":", 1)
        if not branch_parent_tag or not branch_parent_tag.strip():
            parser.error("--branch-from must have a non-empty parent tag")
        try:
            branch_step = int(branch_step_str)
        except ValueError:
            parser.error(f"--branch-from step must be an integer (got {branch_step_str!r})")
        if not (0 < branch_step < args.num_iterations):
            parser.error(f"--branch-from step ({branch_step}) must satisfy 0 < branch_step < --num-iterations ({args.num_iterations})")

    start_step = args.resume_from_step if resuming else (branch_step if branching else 0)
    if stop_at_step is not None and not (start_step < stop_at_step < args.num_iterations):
        parser.error(f"--stop-at-step ({stop_at_step}) must satisfy start_step ({start_step}) < --stop-at-step < --num-iterations ({args.num_iterations})")
    if (args.final_mixture is None) != (args.final_mixture_start is None):
        parser.error("--final-mixture and --final-mixture-start must be supplied together")
    if anneal_final_lr_frac is not None:
        if not math.isfinite(anneal_final_lr_frac) or not (0.0 <= anneal_final_lr_frac <= 1.0):
            parser.error("--anneal-final-lr-frac must be a finite float in [0.0, 1.0]")
        if args.final_mixture is None or args.final_mixture_start is None:
            parser.error("--anneal-final-lr-frac requires --final-mixture and --final-mixture-start")

    return {
        "user_config": user_config,
        "lossless_packing": lossless_packing,
        "data_seed": data_seed,
        "stop_at_step": stop_at_step,
        "anneal_final_lr_frac": anneal_final_lr_frac,
        "resuming": resuming,
        "branching": branching,
        "branch_parent_tag": branch_parent_tag,
        "branch_step": branch_step,
        "start_step": start_step,
    }


@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation."""
    fp8_locations = []
    for name, module in model.named_modules():
        if "Float8" in type(module).__name__:
            if "." in name:
                parent_name, attr_name = name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent, attr_name = model, name
            fp8_locations.append((parent, attr_name, module))
    if not fp8_locations:
        yield
        return
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)
    try:
        yield
    finally:
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)


def _get_scaling_params(counts: dict) -> int:
    return counts["transformer_matrices"] + counts["lm_head"]


def _verify_optimizer_rank_roster(
    ckpt_dir: str | Path,
    step: int,
    ddp_world_size: int,
    *,
    error_message: str,
) -> None:
    """Verify `ckpt_dir` contains optimizer shards for every rank `0..ddp_world_size-1` at `step`."""
    shard_prefix = f"optim_{step:06d}_rank"
    shards = {p.name for p in Path(ckpt_dir).glob(f"{shard_prefix}*.pt")}
    if shards != {f"{shard_prefix}{r}.pt" for r in range(ddp_world_size)}:
        raise ValueError(error_message)


def _resolve_checkpoint_and_config(args, ctx, *, base_dir, device, ddp_rank, ddp_world_size, parser):
    """Load any resumed/branched/init checkpoint and verify mixtures, architecture, and optimizer flags."""
    resuming, branching = ctx["resuming"], ctx["branching"]
    lossless_packing, data_seed = ctx["lossless_packing"], ctx["data_seed"]
    anneal_final_lr_frac = ctx["anneal_final_lr_frac"]
    branch_parent_tag, branch_step = ctx["branch_parent_tag"], ctx["branch_step"]
    user_config = ctx["user_config"]

    model_data = optimizer_data = init_meta = meta_data = None
    output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)

    if resuming:
        _verify_optimizer_rank_roster(
            checkpoint_dir,
            args.resume_from_step,
            ddp_world_size,
            error_message="Resume requires the checkpoint's exact optimizer rank roster",
        )
        print0(f"Resuming optimization from step {args.resume_from_step}")
        model_data, optimizer_data, meta_data = load_checkpoint(
            checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank,
        )
        if meta_data.get("step") != args.resume_from_step or meta_data.get("world_size", ddp_world_size) != ddp_world_size:
            raise ValueError("Resume step or world size does not match checkpoint metadata")
        saved_data_options = meta_data.get("user_config", {})
        if lossless_packing and not saved_data_options.get("lossless_packing", False):
            raise ValueError("Resume cannot switch from best-fit to lossless packing")
        if data_seed is not None and data_seed != saved_data_options.get("data_seed"):
            raise ValueError("Resume requires the checkpoint's --data-seed")
        lossless_packing = saved_data_options.get("lossless_packing", False)
        data_seed = saved_data_options.get("data_seed")
        if lossless_packing:
            user_config["lossless_packing"] = lossless_packing
        if data_seed is not None:
            user_config["data_seed"] = data_seed
        saved_device_batch, saved_batch = meta_data["device_batch_size"], meta_data["batch_size"]
        if args.device_batch_size not in (None, saved_device_batch) or args.batch_size not in (-1, saved_batch):
            raise ValueError("Resume requires the checkpoint's batch and device-batch sizes")
        args.device_batch_size, args.batch_size = saved_device_batch, saved_batch
    elif branching:
        parent_dir = os.path.join(base_dir, "base_checkpoints", branch_parent_tag)
        if Path(checkpoint_dir).resolve() == Path(parent_dir).resolve():
            raise ValueError("--branch-from parent directory must differ from --model-tag output checkpoint directory")
        _verify_optimizer_rank_roster(
            parent_dir,
            branch_step,
            ddp_world_size,
            error_message="--branch-from requires the parent checkpoint's exact optimizer rank roster",
        )
        print0(f"Branching optimization from {parent_dir} at step {branch_step} -> {checkpoint_dir}")
        model_data, optimizer_data, meta_data = load_checkpoint(
            parent_dir, branch_step, device, load_optimizer=True, rank=ddp_rank,
        )
        if meta_data.get("step") != branch_step or meta_data.get("world_size") != ddp_world_size:
            raise ValueError("--branch-from step or world size does not match parent checkpoint metadata")
        saved_data_options = meta_data.get("user_config", {})
        if not saved_data_options.get("lossless_packing", False):
            raise ValueError("--branch-from requires a parent checkpoint trained with --lossless-packing")
        if (
            meta_data.get("final_mixture") is not None
            or meta_data.get("anneal_final_lr_frac") is not None
            or saved_data_options.get("anneal_final_lr_frac") is not None
        ):
            raise ValueError("--branch-from requires an un-annealed trunk checkpoint (final_mixture and anneal_final_lr_frac must be None)")
        if data_seed != saved_data_options.get("data_seed"):
            raise ValueError(f"--branch-from requires --data-seed ({data_seed}) to match parent ({saved_data_options.get('data_seed')})")
        if args.device_batch_size != meta_data["device_batch_size"]:
            raise ValueError(f"--branch-from requires --device-batch-size ({args.device_batch_size}) to match parent ({meta_data['device_batch_size']})")
    elif args.init_from is not None:
        init_tag, _, init_step = args.init_from.partition(":")
        init_dir = os.path.join(base_dir, "base_checkpoints", init_tag)
        init_step = int(init_step) if init_step else find_last_step(init_dir)
        print0(f"Initializing from base checkpoint {init_dir} at step {init_step}")
        model_data, _, init_meta = load_checkpoint(init_dir, init_step, device, load_optimizer=False)

    mixture = load_mixture(args.mixture)
    final_mixture = final_mixture_step = None
    if args.final_mixture is not None:
        if not math.isfinite(args.final_mixture_start) or not (0.0 < args.final_mixture_start < 1.0):
            parser.error("--final-mixture-start must be a finite float strictly between 0 and 1")
        final_mixture = load_mixture(args.final_mixture)
        final_mixture_step = round(args.final_mixture_start * args.num_iterations)
        if not (0 < final_mixture_step < args.num_iterations):
            parser.error("--final-mixture-start must resolve to a step strictly between 0 and --num-iterations")
        if anneal_final_lr_frac is not None and final_mixture_step < args.warmup_steps:
            parser.error(f"--anneal-final-lr-frac requires final_mixture_step ({final_mixture_step}) >= --warmup-steps ({args.warmup_steps})")

    if resuming:
        if meta_data.get("mixture") is not None and meta_data["mixture"] != dict(mixture):
            raise ValueError("Resume requires the checkpoint's training mixture")
        saved_fm, saved_fm_step = meta_data.get("final_mixture"), meta_data.get("final_mixture_step")
        if (saved_fm is None) != (final_mixture is None):
            raise ValueError("Resume requires the checkpoint's final_mixture configuration")
        if saved_fm is not None and (saved_fm != dict(final_mixture) or saved_fm_step != final_mixture_step):
            raise ValueError("Resume requires the checkpoint's final_mixture and final_mixture_step")
        saved_uc = meta_data.get("user_config", {})
        if meta_data.get("anneal_final_lr_frac", saved_uc.get("anneal_final_lr_frac")) != anneal_final_lr_frac:
            raise ValueError("Resume requires matching --anneal-final-lr-frac")
        for key in ("num_iterations", "warmup_steps", "warmdown_ratio", "final_lr_frac", "embedding_lr", "unembedding_lr", "scalar_lr", "fp8", "fp8_recipe"):
            if key in saved_uc and getattr(args, key) != saved_uc[key]:
                raise ValueError(f"Resume requires matching --{key.replace('_', '-')}")
    if branching:
        if meta_data.get("mixture") != dict(mixture):
            raise ValueError("--branch-from requires the parent checkpoint's training mixture")
        if final_mixture is not None:
            if not (set(dict(final_mixture)) <= set(dict(mixture))):
                raise ValueError("--branch-from --final-mixture sources must be a subset of parent --mixture sources")
            if final_mixture_step != branch_step:
                raise ValueError(f"--branch-from requires final_mixture_step ({final_mixture_step}) == branch_step ({branch_step})")
        saved_uc = meta_data.get("user_config", {})
        for key in ("num_iterations", "warmup_steps", "warmdown_ratio", "final_lr_frac", "embedding_lr", "unembedding_lr", "scalar_lr", "seed", "batch_size", "fp8", "fp8_recipe"):
            if getattr(args, key) != saved_uc.get(key):
                raise ValueError(f"--branch-from requires matching --{key.replace('_', '-')}")

    ctx.update(
        lossless_packing=lossless_packing,
        data_seed=data_seed,
        mixture=mixture,
        final_mixture=final_mixture,
        final_mixture_step=final_mixture_step,
        all_sources=list(dict.fromkeys(name for name, _ in [*mixture, *(final_mixture or ())])),
        model_data=model_data,
        optimizer_data=optimizer_data,
        init_meta=init_meta,
        meta_data=meta_data,
        output_dirname=output_dirname,
        checkpoint_dir=checkpoint_dir,
    )


def _resolve_model_and_optimizer_args(args, ctx, vocab_size: int) -> tuple[GPTConfig, float | None]:
    """Resolve `GPTConfig` and matrix optimizer arguments against resumed/branched/init metadata."""
    resuming, branching = ctx["resuming"], ctx["branching"]
    meta_data, init_meta = ctx["meta_data"], ctx["init_meta"]
    source_meta = meta_data if (resuming or branching) else init_meta

    if source_meta is None:
        model_config = build_model_config(vocab_size=vocab_size, **{name: getattr(args, name) for name in MODEL_ARCHITECTURE_DEFAULTS})
    else:
        checkpoint_config = dict(source_meta["model_config"])
        _patch_missing_config_keys(checkpoint_config)
        model_config = GPTConfig(**checkpoint_config)
        if model_config.vocab_size != vocab_size:
            raise ValueError(f"Checkpoint vocab size {model_config.vocab_size} does not match tokenizer size {vocab_size}")
        if branching:
            requested_config = build_model_config(vocab_size=vocab_size, **{name: getattr(args, name) for name in MODEL_ARCHITECTURE_DEFAULTS})
            if requested_config != model_config:
                raise ValueError("--branch-from requires CLI model architecture to match parent checkpoint")
            saved_ratio = source_meta.get("user_config", {}).get("aspect_ratio")
            if saved_ratio is not None and args.aspect_ratio != saved_ratio:
                raise ValueError(f"--branch-from requires --aspect-ratio ({args.aspect_ratio}) to match parent ({saved_ratio})")
            if args.max_seq_len != source_meta["max_seq_len"]:
                raise ValueError(f"--branch-from requires --max-seq-len ({args.max_seq_len}) to match parent ({source_meta['max_seq_len']})")
            args.init_from = source_meta.get("user_config", {}).get("init_from", args.init_from)
        else:
            args.depth = model_config.n_layer
            args.max_seq_len = model_config.sequence_len
            args.head_dim = model_config.n_embd // model_config.n_head
            saved_ratio = source_meta.get("user_config", {}).get("aspect_ratio")
            if type(saved_ratio) is int and saved_ratio > 0 and -(-args.depth * saved_ratio // args.head_dim) == model_config.n_head:
                args.aspect_ratio = saved_ratio
            else:
                args.aspect_ratio = max(1, model_config.n_embd // model_config.n_layer)
            if resuming:
                args.init_from = source_meta.get("user_config", {}).get("init_from", args.init_from)
                saved_seed = source_meta.get("user_config", {}).get("seed")
                if args.seed is not None and args.seed != (42 if saved_seed is None else saved_seed):
                    raise ValueError("--seed does not match the resumed checkpoint")
                if args.seed is None:
                    args.seed = saved_seed

    explicit_matrix_lr = args.matrix_lr
    if resuming:
        saved_uc = meta_data.get("user_config", {})
        saved_kind = meta_data.get("matrix_optimizer", "muon")
        saved_matrix_decay = meta_data.get("matrix_weight_decay")
        saved_muon_decay = saved_uc.get("weight_decay", 0.28)
        if args.matrix_optimizer not in (None, saved_kind):
            raise ValueError("--matrix-optimizer does not match the resumed checkpoint")
        if args.matrix_weight_decay not in (None, saved_matrix_decay):
            raise ValueError("--matrix-weight-decay does not match the resumed checkpoint")
        if args.weight_decay not in (None, saved_muon_decay):
            raise ValueError("--weight-decay does not match the resumed checkpoint")
        args.matrix_optimizer = saved_kind
        args.matrix_weight_decay = saved_matrix_decay
        args.weight_decay = saved_muon_decay if saved_kind == "muon" else None
        if saved_kind == "muon":
            saved_warmup = saved_uc.get("muon_momentum_warmup_steps", DEFAULT_MUON_MOMENTUM_WARMUP_STEPS)
            if args.muon_momentum_warmup_steps not in (None, saved_warmup):
                raise ValueError("--muon-momentum-warmup-steps does not match the resumed checkpoint")
            args.muon_momentum_warmup_steps = saved_warmup
        if args.matrix_lr is None:
            args.matrix_lr = saved_uc.get("matrix_lr", 0.02)
    elif branching:
        saved_uc = meta_data.get("user_config", {})
        saved_kind = meta_data.get("matrix_optimizer", "muon")
        saved_matrix_decay = meta_data.get("matrix_weight_decay")
        saved_muon_decay = saved_uc.get("weight_decay", 0.28)
        saved_matrix_lr = saved_uc.get("matrix_lr", 0.02)
        resolved_kind = "muon" if args.matrix_optimizer is None else args.matrix_optimizer
        resolved_matrix_lr = 0.02 if args.matrix_lr is None else args.matrix_lr
        resolved_muon_decay = (0.28 if args.weight_decay is None else args.weight_decay) if resolved_kind == "muon" else args.weight_decay
        resolved_warmup = (DEFAULT_MUON_MOMENTUM_WARMUP_STEPS if args.muon_momentum_warmup_steps is None else args.muon_momentum_warmup_steps) if resolved_kind == "muon" else args.muon_momentum_warmup_steps
        if resolved_kind != saved_kind:
            raise ValueError(f"--branch-from requires matching --matrix-optimizer (parent={saved_kind}, got={resolved_kind})")
        if args.matrix_weight_decay != saved_matrix_decay:
            raise ValueError(f"--branch-from requires matching --matrix-weight-decay (parent={saved_matrix_decay}, got={args.matrix_weight_decay})")
        if resolved_muon_decay != (saved_muon_decay if saved_kind == "muon" else None):
            raise ValueError(f"--branch-from requires matching --weight-decay (parent={saved_muon_decay}, got={resolved_muon_decay})")
        if resolved_matrix_lr != saved_matrix_lr:
            raise ValueError(f"--branch-from requires matching --matrix-lr (parent={saved_matrix_lr}, got={resolved_matrix_lr})")
        if saved_kind == "muon":
            saved_warmup = saved_uc.get("muon_momentum_warmup_steps", DEFAULT_MUON_MOMENTUM_WARMUP_STEPS)
            if resolved_warmup != saved_warmup:
                raise ValueError(f"--branch-from requires matching --muon-momentum-warmup-steps (parent={saved_warmup}, got={resolved_warmup})")
        args.matrix_optimizer = resolved_kind
        args.matrix_lr = resolved_matrix_lr
        args.weight_decay = resolved_muon_decay
        args.muon_momentum_warmup_steps = resolved_warmup
    else:
        if args.matrix_optimizer is None:
            args.matrix_optimizer = "muon"
        if args.matrix_lr is None:
            args.matrix_lr = 0.02

    if not math.isfinite(args.matrix_lr) or args.matrix_lr <= 0:
        raise ValueError("--matrix-lr must be finite and positive")
    if args.matrix_optimizer == "adamw":
        if args.weight_decay is not None:
            raise ValueError("--weight-decay applies only to Muon")
        if args.muon_momentum_warmup_steps is not None:
            raise ValueError("--muon-momentum-warmup-steps applies only to Muon")
        if args.matrix_weight_decay is None or not math.isfinite(args.matrix_weight_decay) or args.matrix_weight_decay < 0:
            raise ValueError("AdamW requires a finite nonnegative --matrix-weight-decay")
    elif args.matrix_optimizer == "muon":
        if args.matrix_weight_decay is not None:
            raise ValueError("--matrix-weight-decay applies only to AdamW")
        if args.weight_decay is None:
            args.weight_decay = 0.28
        if args.muon_momentum_warmup_steps is None:
            args.muon_momentum_warmup_steps = DEFAULT_MUON_MOMENTUM_WARMUP_STEPS
    else:
        raise ValueError("Unknown checkpoint matrix optimizer")

    ctx["user_config"].update(
        aspect_ratio=args.aspect_ratio,
        init_from=args.init_from,
        seed=args.seed,
        device_batch_size=args.device_batch_size,
        matrix_optimizer=args.matrix_optimizer,
        matrix_lr=args.matrix_lr,
        matrix_weight_decay=args.matrix_weight_decay,
        weight_decay=args.weight_decay,
        muon_momentum_warmup_steps=args.muon_momentum_warmup_steps,
    )
    return model_config, explicit_matrix_lr


def _build_dataloaders(args, ctx, *, tokenizer, device, grad_accum_steps):
    """Build training dataloader and validation loader factory."""
    final_mixture_start_batch = (
        ctx["final_mixture_step"] * grad_accum_steps if ctx["final_mixture_step"] is not None else None
    )
    if ctx["lossless_packing"]:
        train_loader = tokenizing_distributed_data_loader_with_state_lossless(
            tokenizer,
            args.device_batch_size,
            args.max_seq_len,
            ctx["mixture"],
            device=device,
            resume_state_dict=ctx["dataloader_resume_state_dict"],
            data_seed=ctx["data_seed"],
            source_paths=ctx["train_paths"],
            final_mixture=ctx["final_mixture"],
            final_mixture_start_batch=final_mixture_start_batch,
        )
    else:
        train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer,
            args.device_batch_size,
            args.max_seq_len,
            split="train",
            mixture=ctx["mixture"],
            device=device,
            resume_state_dict=ctx["dataloader_resume_state_dict"],
            source_paths=ctx["train_paths"],
            data_seed=ctx["data_seed"],
            final_mixture=ctx["final_mixture"],
            final_mixture_start_batch=final_mixture_start_batch,
        )

    def build_val_loader():
        return tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, args.device_batch_size, args.max_seq_len, split="val", mixture=ctx["mixture"], device=device,
        )

    return train_loader, build_val_loader


def _save_base_checkpoint(
    args,
    ctx,
    *,
    step: int,
    flops_so_far: float,
    total_batch_size: int,
    batch_size: int,
    orig_model,
    optimizer,
    model_config_kwargs: dict,
    matrix_initial_lr: float,
    parent_ledger: dict,
    val_bpb,
    min_val_bpb: float,
    smooth_train_loss: float,
    total_training_time: float,
    dataloader_state_dict,
    completed_data_state,
    ddp_rank: int,
    ddp_world_size: int,
    master_process: bool,
) -> None:
    """Gather dataloader states, append the compute ledger stage, and write checkpoint files."""
    checkpoint_data_state = dataloader_state_dict
    packing_meta = {}
    if ctx["ordered_training"]:
        rank_states = [None] * ddp_world_size if master_process else None
        if ddp_world_size > 1:
            dist.gather_object(completed_data_state, rank_states, dst=0)
        else:
            rank_states[0] = completed_data_state
        checkpoint_data_state = {"by_rank": rank_states, "identity": ctx["data_identity"]}
        if ctx["lossless_packing"] and master_process:
            summary = summarize_lossless_packing(rank_states)
            packing_meta["lossless_packing"] = summary
            print0(f"Step {step:05d} | Lossless packing: {json.dumps(summary)}")

    final_mixture_meta = (
        {
            "final_mixture": dict(ctx["final_mixture"]),
            "final_mixture_step": ctx["final_mixture_step"],
            **({"anneal_final_lr_frac": ctx["anneal_final_lr_frac"]} if ctx["anneal_final_lr_frac"] is not None else {}),
        }
        if ctx["final_mixture"] is not None
        else {}
    )
    ledger = ledger_add_stage(
        ledger_from_meta({"compute_ledger": parent_ledger}),
        "base_train",
        flops_so_far,
        run=args.run,
        model_tag=ctx["output_dirname"],
        step=step,
        tokens=total_batch_size * step,
        mixture=dict(ctx["mixture"]),
        init_from=args.init_from,
        data={"pretrain": ctx["pretrain_fingerprints"] if ctx["ordered_training"] else fingerprints(ctx["all_sources"], "pretrain")},
        **final_mixture_meta,
    )
    save_checkpoint(
        ctx["checkpoint_dir"],
        step,
        orig_model.state_dict(),
        optimizer.state_dict(),
        {
            "step": step,
            "val_bpb": val_bpb,
            "model_config": model_config_kwargs,
            "user_config": ctx["user_config"],
            "matrix_optimizer": args.matrix_optimizer,
            "matrix_weight_decay": args.matrix_weight_decay,
            "matrix_initial_lr": matrix_initial_lr,
            "device_batch_size": args.device_batch_size,
            "max_seq_len": args.max_seq_len,
            "batch_size": batch_size,
            "world_size": ddp_world_size,
            "total_batch_size": total_batch_size,
            "dataloader_state_dict": checkpoint_data_state,
            **packing_meta,
            "mixture": dict(ctx["mixture"]),
            **final_mixture_meta,
            "compute_ledger": ledger,
            "parent_ledger": parent_ledger,
            "loop_state": {
                "min_val_bpb": min_val_bpb,
                "smooth_train_loss": smooth_train_loss,
                "total_training_time": total_training_time,
            },
        },
        rank=ddp_rank,
    )


def _make_base_schedules(args, ctx, *, weight_decay_scaled: float | None):
    """Build learning-rate multiplier and cosine Muon weight-decay schedules."""
    num_iterations = args.num_iterations
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters

    def _stock_lr_multiplier(it: int) -> float:
        if it < args.warmup_steps:
            return (it + 1) / args.warmup_steps
        if it <= warmdown_start:
            return 1.0
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

    def get_lr_multiplier(it: int) -> float:
        if ctx["anneal_final_lr_frac"] is not None and it >= ctx["final_mixture_step"]:
            start_lrm = _stock_lr_multiplier(ctx["final_mixture_step"])
            progress = (num_iterations - it) / (num_iterations - ctx["final_mixture_step"])
            return progress * start_lrm + (1.0 - progress) * ctx["anneal_final_lr_frac"]
        return _stock_lr_multiplier(it)

    def get_weight_decay(it: int) -> float:
        return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

    return warmdown_iters, warmdown_start, get_lr_multiplier, get_weight_decay


def _resolve_ordered_training_state(ctx, *, base_dir, ddp_rank: int, ddp_world_size: int) -> None:
    """Verify source order/fingerprints and per-rank dataloader state for lossless or seeded training."""
    resuming, branching = ctx["resuming"], ctx["branching"]
    meta_data = ctx["meta_data"]
    ordered_training = ctx["lossless_packing"] or ctx["data_seed"] is not None
    pretrain_fingerprints = data_identity = saved_rank_states = train_paths = None
    dataloader_resume_state_dict = meta_data["dataloader_state_dict"] if (resuming or branching) else None
    if ordered_training:
        if ddp_world_size > 1 and not is_ddp_initialized():
            raise ValueError("Distributed lossless or seeded training requires an initialized process group")
        pretrain_fingerprints = fingerprints(ctx["all_sources"], "pretrain")
        if resuming and (
            list(meta_data["mixture"].items()) != list(ctx["mixture"])
            or (ctx["final_mixture"] is not None and list(meta_data["final_mixture"].items()) != list(ctx["final_mixture"]))
            or meta_data["compute_ledger"]["stages"][-1]["data"]["pretrain"] != pretrain_fingerprints
        ):
            raise ValueError("Resume requires the checkpoint's exact training source order and fingerprints")
        if branching and (
            list(meta_data["mixture"].items()) != list(ctx["mixture"])
            or meta_data["compute_ledger"]["stages"][-1]["data"]["pretrain"] != pretrain_fingerprints
        ):
            raise ValueError("--branch-from requires the parent checkpoint's exact training source order and fingerprints")
        train_paths = {name: list_parquet_files(name, "train") for name in ctx["all_sources"]}
        data_identity = ordered_data_identity(
            train_paths, Path(base_dir) / "tokenizer" / "tokenizer.pkl", resume_state_dict=dataloader_resume_state_dict
        )
        if resuming or branching:
            if not isinstance(dataloader_resume_state_dict, dict) or "by_rank" not in dataloader_resume_state_dict:
                raise ValueError("Checkpoint is missing lossless per-rank dataloader state")
            saved_rank_states = dataloader_resume_state_dict["by_rank"]
            if len(saved_rank_states) != ddp_world_size:
                raise ValueError("Checkpoint requires one loader state per rank")
            dataloader_resume_state_dict = saved_rank_states[ddp_rank]
    ctx.update(
        ordered_training=ordered_training,
        pretrain_fingerprints=pretrain_fingerprints,
        data_identity=data_identity,
        train_paths=train_paths,
        dataloader_resume_state_dict=dataloader_resume_state_dict,
        saved_rank_states=saved_rank_states,
    )


def _build_model_and_optimizer(
    args,
    ctx,
    *,
    model_config: GPTConfig,
    explicit_matrix_lr: float | None,
    device,
    device_type: str,
    ddp_world_size: int,
):
    """Initialize model, optional FP8/compile, scaling batch size, and optimizer preserving exact RNG order."""
    resuming, branching = ctx["resuming"], ctx["branching"]
    meta_data, init_meta = ctx["meta_data"], ctx["init_meta"]

    # Preserve exact RNG order: compute_init -> torch.manual_seed -> GPT -> to_empty -> init_weights
    if args.seed is not None:
        torch.manual_seed(args.seed)

    with torch.device("meta"):
        model = GPT(model_config)
    model_config_kwargs = asdict(model_config)
    print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
    model.to_empty(device=device)
    model.init_weights()
    if ctx["model_data"] is not None:
        state = {k.removeprefix("_orig_mod."): v for k, v in ctx["model_data"].items()}
        with torch.device(device):
            _patch_missing_keys(state, model_config)
        model.load_state_dict(state, strict=True, assign=True)
        ctx["model_data"] = None

    parent_ledger = ledger_from_meta(init_meta) if init_meta is not None else new_ledger()
    if resuming or branching:
        parent_ledger = ledger_from_meta({"compute_ledger": meta_data["parent_ledger"]})

    if args.fp8:
        if device_type != "cuda":
            print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
        else:
            from torch import nn

            from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training

            def fp8_module_filter(mod: nn.Module, _fqn: str) -> bool:
                return isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and min(mod.in_features, mod.out_features) >= 128

            convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name(args.fp8_recipe), module_filter_fn=fp8_module_filter)

    orig_model = model
    model = torch.compile(model, dynamic=False)

    param_counts = model.num_scaling_params()
    num_flops_per_token = model.estimate_flops()
    num_scaling_params = _get_scaling_params(param_counts)
    ratio_for_scaling = 12
    target_tokens = int(ratio_for_scaling * num_scaling_params)
    with torch.device("meta"):
        d12_ref = GPT(build_scaling_reference_config(model_config, aspect_ratio=args.aspect_ratio))
    d_ref = ratio_for_scaling * _get_scaling_params(d12_ref.num_scaling_params())
    b_ref = 2**19

    batch_size = args.batch_size
    if batch_size == -1:
        predicted_batch_size = b_ref * (target_tokens / d_ref) ** 0.383
        batch_size = max(1, 2 ** round(math.log2(predicted_batch_size)) // args.max_seq_len)
    total_batch_size = batch_size * args.max_seq_len
    if resuming or branching:
        expected_step = args.resume_from_step if resuming else ctx["branch_step"]
        if (
            batch_size <= 0
            or args.device_batch_size <= 0
            or batch_size % (args.device_batch_size * ddp_world_size)
            or meta_data["max_seq_len"] != args.max_seq_len
            or meta_data["batch_size"] != batch_size
            or meta_data["total_batch_size"] != total_batch_size
        ):
            raise ValueError("Checkpoint has an inconsistent training layout")
        positions = total_batch_size * expected_step
        if meta_data.get("compute_ledger") is not None:
            stages = meta_data["compute_ledger"]["stages"]
            terminal = stages[-1] if stages else {}
            if (
                terminal.get("stage") != "base_train"
                or terminal.get("step") != expected_step
                or terminal.get("tokens") != positions
                or terminal.get("flops") != float(num_flops_per_token * positions)
            ):
                raise ValueError("Checkpoint has inconsistent charged positions or FLOPs")

    batch_ratio = total_batch_size / b_ref
    batch_lr_scale = batch_ratio**0.5 if batch_ratio != 1.0 else 1.0
    weight_decay_scaled = (
        args.weight_decay * math.sqrt(total_batch_size / b_ref) * (d_ref / target_tokens)
        if args.matrix_optimizer == "muon"
        else None
    )

    optimizer = model.setup_optimizer(
        unembedding_lr=args.unembedding_lr * batch_lr_scale,
        embedding_lr=args.embedding_lr * batch_lr_scale,
        scalar_lr=args.scalar_lr * batch_lr_scale,
        matrix_lr=args.matrix_lr * batch_lr_scale,
        matrix_optimizer=args.matrix_optimizer,
        weight_decay=weight_decay_scaled if args.matrix_optimizer == "muon" else args.matrix_weight_decay,
    )
    if resuming or branching:
        optimizer_data = ctx["optimizer_data"]
        saved_groups = optimizer_data["param_groups"]
        if [g["kind"] for g in saved_groups] != [g["kind"] for g in optimizer.param_groups]:
            raise ValueError("Saved optimizer groups do not match the resolved matrix optimizer")
        saved_matrix = saved_groups[-1]
        if args.matrix_optimizer == "adamw" and saved_matrix["weight_decay"] != args.matrix_weight_decay:
            raise ValueError("Saved AdamW group decay does not match checkpoint metadata")
        if explicit_matrix_lr is not None and saved_matrix["initial_lr"] != explicit_matrix_lr * batch_lr_scale:
            raise ValueError("--matrix-lr does not match the checkpoint")
        if branching and saved_matrix["initial_lr"] != args.matrix_lr * batch_lr_scale:
            raise ValueError("--matrix-lr does not match the parent checkpoint")
        optimizer.load_state_dict(optimizer_data)
        ctx["optimizer_data"] = None
    matrix_initial_lr = optimizer.param_groups[-1]["initial_lr"]
    return (
        model,
        orig_model,
        model_config_kwargs,
        parent_ledger,
        num_flops_per_token,
        batch_size,
        total_batch_size,
        weight_decay_scaled,
        optimizer,
        matrix_initial_lr,
    )


def _run_base_validation_bpb(
    args,
    *,
    step: int,
    flops_so_far: float,
    total_training_time: float,
    model,
    build_val_loader,
    token_bytes,
    ddp_world_size: int,
    wandb_run,
    telemetry,
    measured: bool,
    min_val_bpb: float,
) -> tuple[float, float]:
    """Evaluate validation BPB, log metrics, and return updated `(val_bpb, min_val_bpb)`."""
    if measured:
        telemetry.phase_start("validation_bpb_host")
    model.eval()
    val_loader = build_val_loader()
    eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
    with disable_fp8(model):
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes, masked_targets=False)
    print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
    min_val_bpb = min(min_val_bpb, val_bpb)
    wandb_run.log({"step": step, "total_training_flops": flops_so_far, "total_training_time": total_training_time, "val/bpb": val_bpb})
    model.train()
    if measured:
        telemetry.phase_end("validation_bpb_host")
    return val_bpb, min_val_bpb


def _run_base_sample_generation(*, orig_model, tokenizer, model, telemetry, measured: bool) -> None:
    """Generate deterministic fixed-prompt preview samples on the master process."""
    if measured:
        telemetry.phase_start("sample_generation_host")
    model.eval()
    prompts = [
        "The capital of France is",
        "If yesterday was Friday, then tomorrow will be",
        "If 5*x + 3 = 13, then x is",
        "Tom has 3 apples and buys 4 more. Now he has",
        "def fibonacci(n):",
        'def is_prime(n):\n    """Return True if n is a prime number."""\n',
    ]
    engine = Engine(orig_model, tokenizer)
    for prompt in prompts:
        tokens = tokenizer(prompt, prepend="<|bos|>")
        with disable_fp8(orig_model):
            sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
        print0(tokenizer.decode(sample[0]))
    model.train()
    if measured:
        telemetry.phase_end("sample_generation_host")


def _run_base_train_step(
    args,
    ctx,
    *,
    step: int,
    model,
    orig_model,
    optimizer,
    scaler,
    train_loader,
    x,
    y,
    dataloader_state_dict,
    completed_data_state,
    grad_accum_steps: int,
    total_batch_size: int,
    get_lr_multiplier,
    get_weight_decay,
    warmdown_start: int,
    warmdown_iters: int,
    synchronize,
    telemetry,
    measured: bool,
):
    """Execute one base pretraining optimizer step and return next prefetched batch + telemetry values."""
    ordered_training = ctx["ordered_training"]
    if measured:
        telemetry.phase_start("pre_step_synchronize_host")
    synchronize()
    if measured:
        telemetry.phase_end("pre_step_synchronize_host")
    t0 = time.perf_counter()
    for _ in range(grad_accum_steps):
        if measured:
            telemetry.phase_start("forward_backward_host", event=True)
        loss = model(x, y)
        train_loss = loss.detach()
        loss = loss / grad_accum_steps
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if measured:
            telemetry.phase_end("forward_backward_host", event=True)
            telemetry.loss(train_loss, y)
            telemetry.phase_start("input_prefetch_host")
        if ordered_training:
            completed_data_state = dataloader_state_dict
        x, y, dataloader_state_dict = next(train_loader)
        if measured:
            telemetry.phase_end("input_prefetch_host")

    if measured:
        telemetry.phase_start("optimizer_host", event=True)
    lrm = get_lr_multiplier(step)
    if args.matrix_optimizer == "muon":
        momentum = muon_momentum(step, args.muon_momentum_warmup_steps, warmdown_start, warmdown_iters)
        muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for val in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(val, op=dist.ReduceOp.MAX)
        if measured:
            telemetry.before_update()
        scaler.step(optimizer)
        scaler.update()
    else:
        if measured:
            telemetry.before_update()
        optimizer.step()
    orig_model.update_moe_bias()
    if measured:
        telemetry.phase_end("optimizer_host", event=True)
        telemetry.phase_start("end_step_synchronize_host")
    model.zero_grad(set_to_none=True)
    train_loss_f = train_loss.item()
    synchronize()
    dt = time.perf_counter() - t0
    if measured:
        telemetry.phase_end("end_step_synchronize_host")
        telemetry.finish(
            step_seconds=dt,
            charged_positions=total_batch_size,
            accumulation=grad_accum_steps,
            scaler_enabled=scaler is not None,
            last_microbatch_loss=train_loss_f,
            lr_multiplier=lrm,
        )
    return x, y, dataloader_state_dict, completed_data_state, train_loss_f, lrm, dt


def main(argv: list[str] | None = None) -> None:
    """Run base pretraining end-to-end."""
    gc_was_enabled = gc.isenabled()
    try:
        _main_impl(argv)
    finally:
        if gc_was_enabled:
            gc.unfreeze()
            gc.enable()


def _main_impl(argv: list[str] | None = None) -> None:
    print_banner()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    ctx = validate_args(parser, args)

    # Preserve exact RNG order: compute_init -> torch.manual_seed -> GPT -> to_empty -> init_weights
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _ddp, ddp_rank, _ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    master_process = ddp_rank == 0
    synchronize = torch.cuda.synchronize if device_type == "cuda" else (lambda: None)
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else (lambda: 0)
    if device_type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_peak_flops = get_peak_flops(gpu_name)
        print0(f"GPU: {gpu_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
    else:
        gpu_peak_flops = float("inf")
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
    if USE_FA3:
        print0("✓ Using Flash Attention 3: efficient, new and awesome.")
    else:
        msg = (
            f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback"
            if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16
            else "WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback"
        )
        print0(msg)

    base_dir = get_base_dir()
    _resolve_checkpoint_and_config(args, ctx, base_dir=base_dir, device=device, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size, parser=parser)
    _resolve_ordered_training_state(ctx, base_dir=base_dir, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size)

    resuming, branching = ctx["resuming"], ctx["branching"]
    meta_data = ctx["meta_data"]

    print0(f"Data mixture (token proportions): {format_mixture(ctx['mixture'])}")
    if ctx["final_mixture"] is not None:
        print0(f"Final annealing mixture (from step {ctx['final_mixture_step']}/{args.num_iterations}): {format_mixture(ctx['final_mixture'])}")

    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device=device)
    vocab_size = tokenizer.get_vocab_size()
    print0(f"Vocab size: {vocab_size:,}")

    model_config, explicit_matrix_lr = _resolve_model_and_optimizer_args(args, ctx, vocab_size)
    if not (resuming or branching):
        ctx["output_dirname"] = args.model_tag if args.model_tag else f"d{args.depth}"
        ctx["checkpoint_dir"] = os.path.join(base_dir, "base_checkpoints", ctx["output_dirname"])

    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm", name=args.run, config=ctx["user_config"])

    (
        model,
        orig_model,
        model_config_kwargs,
        parent_ledger,
        num_flops_per_token,
        batch_size,
        total_batch_size,
        weight_decay_scaled,
        optimizer,
        matrix_initial_lr,
    ) = _build_model_and_optimizer(
        args,
        ctx,
        model_config=model_config,
        explicit_matrix_lr=explicit_matrix_lr,
        device=device,
        device_type=device_type,
        ddp_world_size=ddp_world_size,
    )

    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
    num_iterations = args.num_iterations
    warmdown_iters, warmdown_start, get_lr_multiplier, get_weight_decay = _make_base_schedules(
        args, ctx, weight_decay_scaled=weight_decay_scaled
    )

    if not (resuming or branching):
        step, val_bpb, min_val_bpb, smooth_train_loss, total_training_time = 0, None, float("inf"), 0.0, 0.0
    else:
        step = meta_data["step"]
        loop_state = meta_data["loop_state"]
        val_bpb = meta_data["val_bpb"]
        min_val_bpb = loop_state["min_val_bpb"]
        smooth_train_loss = loop_state["smooth_train_loss"]
        total_training_time = loop_state["total_training_time"]

    tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    assert batch_size % (args.device_batch_size * ddp_world_size) == 0, (
        f"--batch-size ({batch_size}) must be a multiple of --device-batch-size x GPUs ({args.device_batch_size} x {ddp_world_size})"
    )
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
    if branching:
        expected_batch_index = ctx["branch_step"] * grad_accum_steps
        for rank_idx, rstate in enumerate(ctx["saved_rank_states"]):
            got_idx = rstate.get("next_batch_index") if isinstance(rstate, dict) else None
            if not isinstance(rstate, dict) or type(got_idx) is not int or got_idx != expected_batch_index:
                raise ValueError(f"--branch-from rank {rank_idx} dataloader state has next_batch_index={got_idx!r}, expected {expected_batch_index}")

    telemetry = open_training_telemetry(
        args,
        stage="base_train",
        start_index=step,
        optimizer=optimizer,
        model=orig_model,
        device=device,
        rank=ddp_rank,
        world_size=ddp_world_size,
        dtype=COMPUTE_DTYPE,
        checkpoint_tag=ctx["output_dirname"],
        loss_contract="all_next_tokens" if type(orig_model) is GPT else None,
        resumed_from_step=ctx["start_step"] if (resuming or branching) else None,
    )
    train_loader, build_val_loader = _build_dataloaders(args, ctx, tokenizer=tokenizer, device=device, grad_accum_steps=grad_accum_steps)
    completed_data_state = ctx["dataloader_resume_state_dict"]
    x, y, dataloader_state_dict = next(train_loader)

    while True:
        last_step = step == num_iterations
        reached_stop = ctx["stop_at_step"] is not None and step == ctx["stop_at_step"]
        is_resume_boundary = ctx["start_step"] > 0 and step == ctx["start_step"]
        flops_so_far = num_flops_per_token * total_batch_size * step
        measured = telemetry is not None and telemetry.begin(step)

        if args.eval_every > 0 and (last_step or (not is_resume_boundary and step % args.eval_every == 0)):
            val_bpb, min_val_bpb = _run_base_validation_bpb(
                args,
                step=step,
                flops_so_far=flops_so_far,
                total_training_time=total_training_time,
                model=model,
                build_val_loader=build_val_loader,
                token_bytes=token_bytes,
                ddp_world_size=ddp_world_size,
                wandb_run=wandb_run,
                telemetry=telemetry,
                measured=measured,
                min_val_bpb=min_val_bpb,
            )

        if args.sample_every > 0 and master_process and (last_step or (step > 0 and not is_resume_boundary and step % args.sample_every == 0)):
            _run_base_sample_generation(orig_model=orig_model, tokenizer=tokenizer, model=model, telemetry=telemetry, measured=measured)

        if last_step or reached_stop or (step > 0 and not is_resume_boundary and args.save_every > 0 and step % args.save_every == 0):
            if measured:
                telemetry.phase_start("checkpoint_host")
            _save_base_checkpoint(
                args,
                ctx,
                step=step,
                flops_so_far=flops_so_far,
                total_batch_size=total_batch_size,
                batch_size=batch_size,
                orig_model=orig_model,
                optimizer=optimizer,
                model_config_kwargs=model_config_kwargs,
                matrix_initial_lr=matrix_initial_lr,
                parent_ledger=parent_ledger,
                val_bpb=val_bpb,
                min_val_bpb=min_val_bpb,
                smooth_train_loss=smooth_train_loss,
                total_training_time=total_training_time,
                dataloader_state_dict=dataloader_state_dict,
                completed_data_state=completed_data_state,
                ddp_rank=ddp_rank,
                ddp_world_size=ddp_world_size,
                master_process=master_process,
            )
            if measured:
                telemetry.phase_end("checkpoint_host")

        if last_step or reached_stop:
            if last_step and measured:
                telemetry.finish_terminal()
            break

        x, y, dataloader_state_dict, completed_data_state, train_loss_f, lrm, dt = _run_base_train_step(
            args,
            ctx,
            step=step,
            model=model,
            orig_model=orig_model,
            optimizer=optimizer,
            scaler=scaler,
            train_loader=train_loader,
            x=x,
            y=y,
            dataloader_state_dict=dataloader_state_dict,
            completed_data_state=completed_data_state,
            grad_accum_steps=grad_accum_steps,
            total_batch_size=total_batch_size,
            get_lr_multiplier=get_lr_multiplier,
            get_weight_decay=get_weight_decay,
            warmdown_start=warmdown_start,
            warmdown_iters=warmdown_iters,
            synchronize=synchronize,
            telemetry=telemetry,
            measured=measured,
        )

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = 100 * step / num_iterations
        tok_per_sec = int(total_batch_size / dt)
        mfu = 100 * (num_flops_per_token * total_batch_size / dt) / (gpu_peak_flops * ddp_world_size)
        if step > 10:
            total_training_time += dt
        steps_done = step - 10
        eta_str = f" | eta: {(num_iterations - step) * (total_training_time / steps_done) / 60:.1f}m" if steps_done > 0 else ""
        if ctx["lossless_packing"]:
            epochs = {name: wraps + 1 for name, wraps in completed_data_state["wraps"].items()}
        else:
            epochs = {name: state["epoch"] for name, state in dataloader_state_dict["sources"].items()}
        epoch_str = " ".join(f"{name}={count}" for name, count in epochs.items())
        print0(
            f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | "
            f"lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | "
            f"epoch: {epoch_str} | total time: {total_training_time / 60:.2f}m{eta_str}"
        )
        if step % 100 == 0:
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "train/loss": debiased_smooth_loss,
                "train/lrm": lrm,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/mfu": mfu,
                **{f"train/epoch/{name}": count for name, count in epochs.items()},
            })

        first_step_of_run = step == ctx["start_step"]
        step += 1
        if first_step_of_run:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif step % 5000 == 0:
            gc.collect()

    if telemetry is not None:
        telemetry.close()
    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
    print0(f"Total training time: {total_training_time / 60:.2f}m")
    final_run_flops = num_flops_per_token * total_batch_size * step
    print0(
        f"Training FLOPs of this run: {final_run_flops:.3e} | cumulative incl. parents: "
        f"{parent_ledger['train_flops'] + final_run_flops:.3e} ({100 * (parent_ledger['train_flops'] + final_run_flops) / TOTAL_BUDGET_FLOPS:.1f}% of budget)"
    )
    if val_bpb is not None:
        print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
    wandb_run.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
