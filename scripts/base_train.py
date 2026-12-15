"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --batch-size=1 --num-iterations=20

The training length is --num-iterations (optimizer steps); each step trains on --batch-size sequences of --max-seq-len
tokens (default batch size: chosen from the model size, 512 sequences of 1,024 tokens for a d12).

The data mixture is given by --mixture (see nanochat/dataset.py), e.g.
python -m scripts.base_train --mixture configs/mixtures/baseline.json
python -m scripts.base_train --mixture "fineweb:0.7,finemath:0.2,codeparrot:0.1"

Every FLOP spent here is recorded in the checkpoint's compute ledger (see nanochat/compute.py).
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
from nanochat.datapipe import fingerprints, read_manifest
from nanochat.dataset import format_mixture, list_parquet_files, load_mixture
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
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
from nanochat.pt_order import SOURCE as PT_ORDER_SOURCE
from nanochat.pt_order import load_pt_order_manifest, validate_pt_order_resume
from nanochat.tokenizer import get_token_bytes, get_tokenizer
from scripts.diagnostics.telemetry import (
    add_training_arguments,
    open_training_telemetry,
)
from scripts.mini_views import add_view_arguments, view_for_args
from scripts.pt_schedule import DEFAULT_MUON_MOMENTUM_WARMUP_STEPS, muon_momentum

print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
# Data
parser.add_argument("--mixture", type=str, default="configs/mixtures/baseline.json", help="data mixture: json file, inline json, or 'source:weight,...'")
parser.add_argument("--final-mixture", type=str, default=None, help="optional phase-2 annealing mixture: json file, inline json, or 'source:weight,...'")
parser.add_argument("--final-mixture-start", type=float, default=None, help="fraction of --num-iterations in (0, 1) at which to switch to --final-mixture")
parser.add_argument("--lossless-packing", action="store_true", default=argparse.SUPPRESS,
                    help="preserve document tails and balance actual targets in training only")
parser.add_argument("--data-seed", type=int, default=argparse.SUPPRESS,
                    help="shuffle training files and row groups before rank sharding (default: existing order)")
parser.add_argument("--pt-order-manifest", default=argparse.SUPPRESS, help="apply an independently reviewed FineWeb order")
parser.add_argument("--pt-order-manifest-sha256", default=argparse.SUPPRESS, help="independently supplied SHA256 of the PT order manifest")
add_view_arguments(parser)
# Model architecture
add_model_architecture_arguments(parser)
# Initialization
parser.add_argument("--seed", type=int, default=None, help="explicit initialization seed (default: existing seed 42)")
parser.add_argument("--init-from", type=str, default=None, help="initialize weights from a base checkpoint '<model_tag>[:<step>]' with a fresh optimizer (architecture is taken from the checkpoint)")
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num-iterations", type=int, required=True, help="number of optimization steps (the training length)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: 32 for fresh runs, saved size for resume)")
parser.add_argument("--batch-size", type=int, default=-1, help="sequences per optimization step, each of --max-seq-len tokens (-1 = chosen from the model size: 512 for a d12)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=None, help="reference Muon matrix decay before scaling and scheduling (default: 0.28)")
parser.add_argument("--matrix-lr", type=float, default=None, help="matrix learning rate before batch scaling and scheduling (default: 0.02)")
parser.add_argument("--matrix-optimizer", choices=("muon", "adamw"), default=None, help="matrix optimizer (default: Muon, or the saved kind on resume)")
parser.add_argument("--matrix-weight-decay", type=float, default=None, help="static AdamW matrix decay (required for a fresh AdamW optimizer; not scaled)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--muon-momentum-warmup-steps", type=int, default=None,
                    help=f"Muon momentum ramp length (default: {DEFAULT_MUON_MOMENTUM_WARMUP_STEPS} for fresh runs, saved length for resume; 0 skips the ramp)")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--anneal-final-lr-frac", type=float, default=argparse.SUPPRESS,
                    help="optional phase-2 linear LR decay target fraction in [0, 1] starting at --final-mixture-start")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
parser.add_argument("--stop-at-step", type=int, default=argparse.SUPPRESS,
                    help="stop early at this step (preserves --num-iterations schedule, saves checkpoint+optimizer+dataloader and exits cleanly)")
parser.add_argument("--branch-from", type=str, default=argparse.SUPPRESS,
                    help="branch from an un-annealed lossless base checkpoint '<parent_tag>:<step>' into a new --model-tag")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=20*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
parser.add_argument("--consumed-terminal-only", action="store_true", default=argparse.SUPPRESS,
                    help="record the complete consumed stream but only seal its terminal checkpoint")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
add_training_arguments(parser)
args = parser.parse_args()
if args.num_iterations <= 0 or args.resume_from_step < -1 or args.resume_from_step > args.num_iterations:
    parser.error("--num-iterations must be positive and not less than --resume-from-step (-1 disables resume)")
if args.muon_momentum_warmup_steps is not None and args.muon_momentum_warmup_steps < 0:
    parser.error("--muon-momentum-warmup-steps must be nonnegative")
if args.resume_from_step == -1 and args.device_batch_size is None:
    args.device_batch_size = 32
user_config = vars(args).copy()  # for logging
consumed_terminal_only = getattr(args, "consumed_terminal_only", False)
lossless_packing = getattr(args, "lossless_packing", False)
data_seed = getattr(args, "data_seed", None)
pt_order_manifest = getattr(args, "pt_order_manifest", None)
pt_order_sha256 = getattr(args, "pt_order_manifest_sha256", None)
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
    if pt_order_manifest is not None:
        parser.error("--branch-from does not support --pt-order-manifest")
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
if anneal_final_lr_frac is not None:
    if not math.isfinite(anneal_final_lr_frac) or not (0.0 <= anneal_final_lr_frac <= 1.0):
        parser.error("--anneal-final-lr-frac must be a finite float in [0.0, 1.0]")
    if args.final_mixture is None or args.final_mixture_start is None:
        parser.error("--anneal-final-lr-frac requires --final-mixture and --final-mixture-start")
if (pt_order_manifest is None) != (pt_order_sha256 is None):
    parser.error("--pt-order-manifest and --pt-order-manifest-sha256 must be supplied together")
if pt_order_manifest is not None:
    if args.init_from is not None:
        parser.error("--pt-order-manifest does not support --init-from")
    # Record content identity, not the original location of the sidecar.
    del user_config["pt_order_manifest"], user_config["pt_order_manifest_sha256"]

def check_data_options():
    if (lossless_packing or data_seed is not None) and (
        hasattr(args, "train_view") or hasattr(args, "train_view_sha256")
        or args.consumed_receipts is not None or consumed_terminal_only
    ):
        parser.error("--lossless-packing and --data-seed do not support PT train views or consumed receipts")
    if (args.final_mixture is None) != (args.final_mixture_start is None):
        parser.error("--final-mixture and --final-mixture-start must be supplied together")
    if args.final_mixture is not None and (
        pt_order_manifest is not None
        or hasattr(args, "train_view")
        or hasattr(args, "train_view_sha256")
        or args.consumed_receipts is not None
        or consumed_terminal_only
    ):
        parser.error("--final-mixture does not support --pt-order-manifest, PT train views, or consumed receipts")

check_data_options()
train_view = None
if hasattr(args, "train_view") or hasattr(args, "train_view_sha256"):
    mixture = load_mixture(args.mixture)
    train_view = view_for_args(args, kind="pt", mixture=mixture)
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

# Flash Attention status
from nanochat.flash_attention import USE_FA3

using_fa3 = USE_FA3
if using_fa3:
    print0("✓ Using Flash Attention 3: efficient, new and awesome.")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
    print0("WARNING: Training will be less efficient without FA3")
    print0("!" * 80)

# Build the saved graph before applying its checkpoint weights. Architecture
# flags apply to fresh models; on resume the CLI model tag selects the checkpoint.
base_dir = get_base_dir()
model_data, init_meta, meta_data = None, None, None
if resuming:
    output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
    shard_prefix = f"optim_{args.resume_from_step:06d}_rank"
    shards = {path.name for path in Path(checkpoint_dir).glob(f"{shard_prefix}*.pt")}
    expected_shards = {f"{shard_prefix}{rank}.pt" for rank in range(ddp_world_size)}
    if shards != expected_shards:
        raise ValueError("Resume requires the checkpoint's exact optimizer rank roster")
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(
        checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank,
    )
    if meta_data.get("step") != args.resume_from_step or meta_data.get("world_size", ddp_world_size) != ddp_world_size:
        raise ValueError("Resume step or world size does not match checkpoint metadata")
    saved_data_options = meta_data.get("user_config", {})
    validate_pt_order_resume(pt_order_sha256, checkpoint=meta_data)
    if lossless_packing and not saved_data_options.get("lossless_packing", False):
        raise ValueError("Resume cannot switch from best-fit to lossless packing")
    if data_seed is not None and data_seed != saved_data_options.get("data_seed"):
        raise ValueError("Resume requires the checkpoint's --data-seed")
    lossless_packing = saved_data_options.get("lossless_packing", False)
    data_seed = saved_data_options.get("data_seed")
    check_data_options()
    if lossless_packing:
        user_config["lossless_packing"] = lossless_packing
    if data_seed is not None:
        user_config["data_seed"] = data_seed
    saved_device_batch, saved_batch = meta_data["device_batch_size"], meta_data["batch_size"]
    if args.device_batch_size not in (None, saved_device_batch) or args.batch_size not in (-1, saved_batch):
        raise ValueError("Resume requires the checkpoint's batch and device-batch sizes")
    args.device_batch_size, args.batch_size = saved_device_batch, saved_batch
elif branching:
    output_dirname = args.model_tag
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
    parent_dir = os.path.join(base_dir, "base_checkpoints", branch_parent_tag)
    if Path(checkpoint_dir).resolve() == Path(parent_dir).resolve():
        raise ValueError("--branch-from parent directory must differ from --model-tag output checkpoint directory")
    shard_prefix = f"optim_{branch_step:06d}_rank"
    shards = {path.name for path in Path(parent_dir).glob(f"{shard_prefix}*.pt")}
    expected_shards = {f"{shard_prefix}{rank}.pt" for rank in range(ddp_world_size)}
    if shards != expected_shards:
        raise ValueError("--branch-from requires the parent checkpoint's exact optimizer rank roster")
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
    if meta_data.get("pt_order_manifest_sha256") is not None or saved_data_options.get("pt_order_manifest_sha256") is not None:
        raise ValueError("--branch-from does not support parent checkpoints with --pt-order-manifest")
    if saved_data_options.get("train_view_sha256") is not None:
        raise ValueError("--branch-from does not support parent checkpoints with PT train views")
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

# Verify checkpoint data inputs before loading the tokenizer or constructing the model.
if train_view is None:
    mixture = load_mixture(args.mixture)
if (args.final_mixture is None) != (args.final_mixture_start is None):
    parser.error("--final-mixture and --final-mixture-start must be supplied together")
final_mixture = None
final_mixture_step = None
if args.final_mixture is not None:
    if (
        pt_order_manifest is not None
        or train_view is not None
        or hasattr(args, "train_view")
        or hasattr(args, "train_view_sha256")
        or args.consumed_receipts is not None
        or consumed_terminal_only
    ):
        parser.error("--final-mixture does not support --pt-order-manifest, PT train views, or consumed receipts")
    if not math.isfinite(args.final_mixture_start) or not (0.0 < args.final_mixture_start < 1.0):
        parser.error("--final-mixture-start must be a finite float strictly between 0 and 1")
    final_mixture = load_mixture(args.final_mixture)
    final_mixture_step = round(args.final_mixture_start * args.num_iterations)
    if not (0 < final_mixture_step < args.num_iterations):
        parser.error("--final-mixture-start must resolve to a step strictly between 0 and --num-iterations")
    if anneal_final_lr_frac is not None and final_mixture_step < args.warmup_steps:
        parser.error(
            f"--anneal-final-lr-frac requires final_mixture_step ({final_mixture_step}) >= --warmup-steps ({args.warmup_steps})"
        )
all_sources = list(dict.fromkeys(name for name, _ in [*mixture, *(final_mixture or ())]))
if pt_order_manifest is not None and (
    not lossless_packing or data_seed is None or all(name != PT_ORDER_SOURCE for name, _ in mixture)
):
    parser.error("--pt-order-manifest requires seeded lossless packing with the reviewed FineWeb source")
if resuming and meta_data.get("mixture") is not None and meta_data["mixture"] != dict(mixture):
    raise ValueError("Resume requires the checkpoint's training mixture")
if resuming:
    saved_final_mixture = meta_data.get("final_mixture")
    saved_final_mixture_step = meta_data.get("final_mixture_step")
    if (saved_final_mixture is None) != (final_mixture is None):
        raise ValueError("Resume requires the checkpoint's final_mixture configuration")
    if saved_final_mixture is not None:
        if saved_final_mixture != dict(final_mixture):
            raise ValueError("Resume requires the checkpoint's final_mixture")
        if saved_final_mixture_step != final_mixture_step:
            raise ValueError("Resume requires the checkpoint's final_mixture_step")
    saved_user_config = meta_data.get("user_config", {})
    saved_anneal_lr = meta_data.get("anneal_final_lr_frac", saved_user_config.get("anneal_final_lr_frac"))
    if saved_anneal_lr != anneal_final_lr_frac:
        raise ValueError(
            f"Resume requires matching --anneal-final-lr-frac (checkpoint={saved_anneal_lr}, got={anneal_final_lr_frac})"
        )
    for key in ("num_iterations", "warmup_steps", "warmdown_ratio", "final_lr_frac",
                "embedding_lr", "unembedding_lr", "scalar_lr", "fp8", "fp8_recipe"):
        if key in saved_user_config and getattr(args, key) != saved_user_config[key]:
            raise ValueError(
                f"Resume requires matching --{key.replace('_', '-')} "
                f"(checkpoint={saved_user_config[key]}, got={getattr(args, key)})"
            )
if resuming and meta_data.get("user_config", {}).get("train_view_sha256") != getattr(args, "train_view_sha256", None):
    raise ValueError("Resume requires the checkpoint's PT train view digest")
if branching:
    if meta_data.get("mixture") != dict(mixture):
        raise ValueError("--branch-from requires the parent checkpoint's training mixture")
    if final_mixture is not None:
        if not (set(dict(final_mixture)) <= set(dict(mixture))):
            raise ValueError("--branch-from --final-mixture sources must be a subset of parent --mixture sources")
        if final_mixture_step != branch_step:
            raise ValueError(
                f"--branch-from requires final_mixture_step ({final_mixture_step}) == branch_step ({branch_step})"
            )
    saved_user_config = meta_data.get("user_config", {})
    for key in ("num_iterations", "warmup_steps", "warmdown_ratio", "final_lr_frac",
                "embedding_lr", "unembedding_lr", "scalar_lr", "seed", "batch_size", "fp8", "fp8_recipe"):
        if getattr(args, key) != saved_user_config.get(key):
            raise ValueError(
                f"--branch-from requires matching --{key.replace('_', '-')} "
                f"(parent={saved_user_config.get(key)}, got={getattr(args, key)})"
            )
ordered_training = lossless_packing or data_seed is not None
pretrain_fingerprints = data_identity = None
order_plan = None
order_metadata = {}
saved_rank_states = None
dataloader_resume_state_dict = meta_data["dataloader_state_dict"] if (resuming or branching) else None
if ordered_training:
    if ddp_world_size > 1 and not is_ddp_initialized():
        raise ValueError("Distributed lossless or seeded training requires an initialized process group")
    pretrain_fingerprints = fingerprints(all_sources, "pretrain")
    if resuming and (
        list(meta_data["mixture"].items()) != list(mixture)
        or (
            final_mixture is not None
            and list(meta_data["final_mixture"].items()) != list(final_mixture)
        )
        or meta_data["compute_ledger"]["stages"][-1]["data"]["pretrain"] != pretrain_fingerprints
    ):
        raise ValueError("Resume requires the checkpoint's exact training source order and fingerprints")
    if branching and (
        list(meta_data["mixture"].items()) != list(mixture)
        or meta_data["compute_ledger"]["stages"][-1]["data"]["pretrain"] != pretrain_fingerprints
    ):
        raise ValueError("--branch-from requires the parent checkpoint's exact training source order and fingerprints")
    train_paths = {name: list_parquet_files(name, "train") for name in all_sources}
    file_rows = {PT_ORDER_SOURCE: []} if pt_order_manifest is not None else None
    data_identity = ordered_data_identity(
        train_paths, Path(base_dir) / "tokenizer" / "tokenizer.pkl", resume_state_dict=dataloader_resume_state_dict,
        file_rows=file_rows,
    )
    if pt_order_manifest is not None:
        order_plan = load_pt_order_manifest(
            pt_order_manifest, pt_order_sha256, mixture=mixture, data_seed=data_seed, world_size=ddp_world_size,
            context=meta_data["max_seq_len"] if resuming else args.max_seq_len,
            device_batch_size=args.device_batch_size, num_iterations=args.num_iterations, source_paths=train_paths,
            file_rows=file_rows[PT_ORDER_SOURCE], ordered_identity=data_identity, fingerprints=pretrain_fingerprints,
            fineweb_data_flops=read_manifest(PT_ORDER_SOURCE, "pretrain").get("data_flops"),
        )
        if ddp_world_size > 1:
            digests = [None] * ddp_world_size
            dist.all_gather_object(digests, order_plan.manifest_sha256)
            if any(digest != order_plan.manifest_sha256 for digest in digests):
                raise ValueError("All ranks must use the same independently pinned PT order manifest")
        order_metadata = order_plan.checkpoint_fields()
        user_config.update(order_metadata)
    if resuming or branching:
        if not isinstance(dataloader_resume_state_dict, dict) or "by_rank" not in dataloader_resume_state_dict:
            raise ValueError("Checkpoint is missing lossless per-rank dataloader state")
        saved_rank_states = dataloader_resume_state_dict["by_rank"]
        if len(saved_rank_states) != ddp_world_size:
            raise ValueError("Checkpoint requires one loader state per rank")
        dataloader_resume_state_dict = saved_rank_states[ddp_rank]
else:
    train_paths = train_view.pt_paths(ddp_world_size) if train_view is not None else None
print0(f"Data mixture (token proportions): {format_mixture(mixture)}")
if final_mixture is not None:
    print0(f"Final annealing mixture (from step {final_mixture_step}/{args.num_iterations}): {format_mixture(final_mixture)}")

# The vocabulary size is also needed to initialize the model.
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

source_meta = meta_data if (resuming or branching) else init_meta
if source_meta is None:
    model_config = build_model_config(
        vocab_size=vocab_size, **{name: getattr(args, name) for name in MODEL_ARCHITECTURE_DEFAULTS},
    )
else:
    checkpoint_config = dict(source_meta["model_config"])
    _patch_missing_config_keys(checkpoint_config)
    model_config = GPTConfig(**checkpoint_config)
    if model_config.vocab_size != vocab_size:
        raise ValueError(f"Checkpoint vocab size {model_config.vocab_size} does not match tokenizer size {vocab_size}")
    if branching:
        requested_config = build_model_config(
            vocab_size=vocab_size, **{name: getattr(args, name) for name in MODEL_ARCHITECTURE_DEFAULTS},
        )
        if requested_config != model_config:
            raise ValueError(
                f"--branch-from requires CLI model architecture to match parent checkpoint: "
                f"requested {asdict(requested_config)} != parent {asdict(model_config)}"
            )
        saved_ratio = source_meta.get("user_config", {}).get("aspect_ratio")
        if saved_ratio is not None and args.aspect_ratio != saved_ratio:
            raise ValueError(
                f"--branch-from requires --aspect-ratio ({args.aspect_ratio}) to match parent ({saved_ratio})"
            )
        if args.max_seq_len != source_meta["max_seq_len"]:
            raise ValueError(
                f"--branch-from requires --max-seq-len ({args.max_seq_len}) to match parent ({source_meta['max_seq_len']})"
            )
        args.init_from = source_meta.get("user_config", {}).get("init_from", args.init_from)
    else:
        args.depth = model_config.n_layer
        args.max_seq_len = model_config.sequence_len
        args.head_dim = model_config.n_embd // model_config.n_head
        # The d12 anchor uses the aspect ratio before head alignment. If a saved
        # init-from ratio doesn't match the checkpoint graph, infer it from the
        # checkpoint shape as in the stock init-from path.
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

if not using_fa3 and "S" in model_config.window_pattern.upper():
    print0(f"WARNING: PyTorch SDPA honors the resolved sliding window pattern "
           f"{model_config.window_pattern!r} with a mask, but may still compute masked attention pairs.")

# Exact resume inherits optimizer settings. Init-from loads weights and
# configures the optimizer as a fresh run would.
explicit_matrix_lr = args.matrix_lr
if resuming:
    saved_user_config = meta_data.get("user_config", {})
    saved_kind = meta_data.get("matrix_optimizer", "muon")
    saved_matrix_decay = meta_data.get("matrix_weight_decay")
    saved_muon_decay = saved_user_config.get("weight_decay", 0.28)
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
        saved_warmup = saved_user_config.get("muon_momentum_warmup_steps", DEFAULT_MUON_MOMENTUM_WARMUP_STEPS)
        if args.muon_momentum_warmup_steps not in (None, saved_warmup):
            raise ValueError("--muon-momentum-warmup-steps does not match the resumed checkpoint")
        args.muon_momentum_warmup_steps = saved_warmup
    if args.matrix_lr is None:
        args.matrix_lr = saved_user_config.get("matrix_lr", 0.02)
elif branching:
    saved_user_config = meta_data.get("user_config", {})
    saved_kind = meta_data.get("matrix_optimizer", "muon")
    saved_matrix_decay = meta_data.get("matrix_weight_decay")
    saved_muon_decay = saved_user_config.get("weight_decay", 0.28)
    saved_matrix_lr = saved_user_config.get("matrix_lr", 0.02)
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
        saved_warmup = saved_user_config.get("muon_momentum_warmup_steps", DEFAULT_MUON_MOMENTUM_WARMUP_STEPS)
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
if not (resuming or branching):
    output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
user_config.update(aspect_ratio=args.aspect_ratio, init_from=args.init_from, seed=args.seed,
                   device_batch_size=args.device_batch_size, matrix_optimizer=args.matrix_optimizer,
                   matrix_lr=args.matrix_lr, matrix_weight_decay=args.matrix_weight_decay,
                   weight_decay=args.weight_decay, muon_momentum_warmup_steps=args.muon_momentum_warmup_steps)

use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm", name=args.run, config=user_config)

if args.seed is not None:
    # All DDP ranks must begin with the same model initialization.
    torch.manual_seed(args.seed)

with torch.device("meta"):
    model = GPT(model_config)
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device)
model.init_weights()
if model_data is not None:
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    with torch.device(device):
        _patch_missing_keys(model_data, model_config)
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data

# Resume/branch charges this run from its original start; init-from starts a new stage.
parent_ledger = ledger_from_meta(init_meta) if init_meta is not None else new_ledger()
if resuming or branching:
    parent_ledger = ledger_from_meta({"compute_ledger": meta_data["parent_ledger"]})

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        from torch import nn

        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            return not min(mod.in_features, mod.out_features) < 128

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
model = torch.compile(model, dynamic=False) # the inputs to model will never change shape so dynamic=False is safe

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
param_counts = model.num_scaling_params()
print0("Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
print0(f"Matrix weights: {model.num_stored_matmul_params():,} stored, {model.num_matmul_params():,} executed uses/position")
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the compute-optimal training horizon in tokens (it sets the default batch size and the
# weight decay below; the actual training length is --num-iterations). Compute-optimal models have ~12 tokens per
# scaling parameter (nanochat's measured ratio), so the optimal horizon is 12 * Params.
# Transformer matrices + lm_head give the cleanest scaling laws (see dev/LOG.md Jan 27, 2026).
def get_scaling_params(counts):
    return counts['transformer_matrices'] + counts['lm_head']


num_scaling_params = get_scaling_params(param_counts)
ratio_for_scaling = 12 # the data:param ratio used for these extrapolations
target_tokens = int(ratio_for_scaling * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12, this is where a lot of hyperparameters are tuned and then transfered to higher depths (muP style)
with torch.device("meta"):
    d12_ref = GPT(build_scaling_reference_config(model_config, aspect_ratio=args.aspect_ratio))
D_REF = ratio_for_scaling * get_scaling_params(d12_ref.num_scaling_params()) # compute-optimal d12 training horizon in tokens (measured empirically)
B_REF = 2**19 # optimal batch size at d12 ~= 524,288 tokens (measured empirically)

# 2) Now that we have the token horizon, we can calculate the optimal batch size
# We follow the Power Lines paper (Bopt ∝ D^0.383), ref: https://arxiv.org/abs/2505.13738
# The optimal batch size grows as approximately D^0.383, so e.g. if D doubles from d12 to d24, B should grow by 2^0.383 ≈ 1.3x.
batch_size = args.batch_size # sequences per step; user-provided override is possible
if batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio ** 0.383
    batch_size = max(1, 2 ** round(math.log2(predicted_batch_size)) // args.max_seq_len) # nearest power of 2 (tokens), in sequences
    print0(f"Auto-computed optimal batch size: {batch_size:,} sequences of {args.max_seq_len:,} tokens")
if order_plan is not None:
    order_plan.validate_batch_size(batch_size)
total_batch_size = batch_size * args.max_seq_len # tokens per optimization step
if resuming or branching:
    expected_step = args.resume_from_step if resuming else branch_step
    if (batch_size <= 0 or args.device_batch_size <= 0 or batch_size % (args.device_batch_size * ddp_world_size)
            or meta_data["max_seq_len"] != args.max_seq_len
            or meta_data["batch_size"] != batch_size
            or meta_data["total_batch_size"] != total_batch_size):
        raise ValueError("Checkpoint has an inconsistent training layout")
    positions = total_batch_size * expected_step
    if meta_data.get("compute_ledger") is not None:
        stages = meta_data["compute_ledger"]["stages"]
        terminal = stages[-1] if stages else {}
        if (terminal.get("stage") != "base_train" or terminal.get("step") != expected_step
                or terminal.get("tokens") != positions or terminal.get("flops") != float(num_flops_per_token * positions)):
            raise ValueError("Checkpoint has inconsistent charged positions or FLOPs")

# 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF # B/B_ref
if batch_ratio != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
    batch_lr_scale = batch_ratio ** 0.5 # η ∝ √(B/B_ref)
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

# 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
# We adopt the T_epoch framework from https://arxiv.org/abs/2405.13698
# Central idea of the paper is that T_epoch = B/(η·λ·D) should remain constant.
# Above, we used learning rate scaling η ∝ √(B/B_ref). So it's a matter of ~10 lines of math to derive that to keep T_epoch constant, we need:
# λ = λ_ref · √(B/B_ref) · (D_ref/D)
# Note that these papers study AdamW, *not* Muon. We are blindly following AdamW theory for scaling hoping it ~works for Muon too.
weight_decay_scaled = None
if args.matrix_optimizer == "muon":
    weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
    if weight_decay_scaled != args.weight_decay:
        print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    matrix_lr=args.matrix_lr * batch_lr_scale,
    matrix_optimizer=args.matrix_optimizer,
    weight_decay=weight_decay_scaled if args.matrix_optimizer == "muon" else args.matrix_weight_decay,
)

if resuming or branching:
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
    del optimizer_data
matrix_initial_lr = optimizer.param_groups[-1]["initial_lr"]
matrix_decay_note = (f"static decay {args.matrix_weight_decay:g}" if args.matrix_optimizer == "adamw"
                     else f"initial cosine-decayed weight decay {weight_decay_scaled:g}")
print0(f"Matrix optimizer: {args.matrix_optimizer} | initial LR {matrix_initial_lr:g} | {matrix_decay_note}")

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Validation keeps the legacy, unseeded best-fit loader.
val_paths = train_view.validation_paths() if train_view is not None and args.eval_every > 0 else None
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, args.device_batch_size, args.max_seq_len, split="val", mixture=mixture, device=device, source_paths=val_paths,
)

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: the training length, always given (--num-iterations)
num_iterations = args.num_iterations
print0(f"Number of iterations: {num_iterations:,} steps of {batch_size:,} sequences x {args.max_seq_len:,} tokens")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")
print0(f"Compute budget: this run {100 * num_flops_per_token * total_tokens / TOTAL_BUDGET_FLOPS:.1f}% of B={TOTAL_BUDGET_FLOPS:.1e}, "
       f"parent checkpoint(s) {100 * parent_ledger['train_flops'] / TOTAL_BUDGET_FLOPS:.1f}%")

warmdown_iters = round(args.warmdown_ratio * num_iterations)
warmdown_start = num_iterations - warmdown_iters

# Learning rate schedule (linear warmup, constant, linear warmdown; optional phase-2 linear anneal)
def _stock_lr_multiplier(it):
    warmup_iters = args.warmup_steps
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= warmdown_start:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

def get_lr_multiplier(it):
    if anneal_final_lr_frac is not None and it >= final_mixture_step:
        start_lrm = _stock_lr_multiplier(final_mixture_step)
        progress = (num_iterations - it) / (num_iterations - final_mixture_step)
        return progress * start_lrm + (1.0 - progress) * anneal_final_lr_frac
    return _stock_lr_multiplier(it)

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
def get_weight_decay(it):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Training loop

# Loop state (variables updated by the training loop)
if not (resuming or branching):
    step = 0
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # total wall-clock time of training
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert batch_size % (args.device_batch_size * ddp_world_size) == 0, (
    f"--batch-size ({batch_size}) must be a multiple of --device-batch-size x GPUs ({args.device_batch_size} x {ddp_world_size})")
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
if branching:
    expected_batch_index = branch_step * grad_accum_steps
    for rank_idx, rstate in enumerate(saved_rank_states):
        got_idx = rstate.get("next_batch_index") if isinstance(rstate, dict) else None
        if not isinstance(rstate, dict) or type(got_idx) is not int or got_idx != expected_batch_index:
            raise ValueError(
                f"--branch-from rank {rank_idx} dataloader state has next_batch_index={got_idx!r}, "
                f"expected {expected_batch_index} (branch_step={branch_step} * grad_accum_steps={grad_accum_steps})"
            )
final_mixture_start_batch = (
    final_mixture_step * grad_accum_steps if final_mixture_step is not None else None
)
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

telemetry = open_training_telemetry(
    args, stage="base_train", start_index=step, optimizer=optimizer, model=orig_model, device=device,
    rank=ddp_rank, world_size=ddp_world_size, dtype=COMPUTE_DTYPE, checkpoint_tag=output_dirname,
    loss_contract="all_next_tokens" if type(orig_model) is GPT else None,
    resumed_from_step=start_step if (resuming or branching) else None,
)
consumed = None
if args.consumed_receipts is not None:
    from scripts.diagnostics.exposure import open_consumed_writer

    consumed = open_consumed_writer(args, stage="base", rank=ddp_rank, world_size=ddp_world_size,
                                    accumulation=grad_accum_steps, start_step=step, resolved_mixture=mixture,
                                    train_view=train_view)
if lossless_packing:
    train_loader = tokenizing_distributed_data_loader_with_state_lossless(
        tokenizer, args.device_batch_size, args.max_seq_len, mixture, device=device,
        resume_state_dict=dataloader_resume_state_dict, data_seed=data_seed, source_paths=train_paths,
        order_plan=order_plan,
        final_mixture=final_mixture, final_mixture_start_batch=final_mixture_start_batch,
    )
else:
    train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, args.device_batch_size, args.max_seq_len, split="train", mixture=mixture, device=device,
        resume_state_dict=dataloader_resume_state_dict, source_paths=train_paths, data_seed=data_seed,
        stage_batch=consumed.stage_batch if consumed is not None and train_view is not None else None,
        final_mixture=final_mixture, final_mixture_start_batch=final_mixture_start_batch,
    )
# The pending batch is already prefetched at an optimizer-step boundary. Save
# the cursor after the last trained batch so resume regenerates, not skips, it.
completed_data_state = dataloader_resume_state_dict
x, y, dataloader_state_dict = next(train_loader)  # initial native prefetch

# Go!
while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    reached_stop = stop_at_step is not None and step == stop_at_step
    is_resume_boundary = start_step > 0 and step == start_step
    flops_so_far = num_flops_per_token * total_batch_size * step
    measured = telemetry is not None and telemetry.begin(step)

    # once in a while: evaluate the val bpb (all ranks participate)
    if args.eval_every > 0 and (last_step or (not is_resume_boundary and step % args.eval_every == 0)):
        if measured:
            telemetry.phase_start("validation_bpb_host")
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        with disable_fp8(model):
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes, masked_targets=False)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        min_val_bpb = min(min_val_bpb, val_bpb)
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()
        if measured:
            telemetry.phase_end("validation_bpb_host")

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and master_process and (last_step or (step > 0 and not is_resume_boundary and step % args.sample_every == 0)):
        if measured:
            telemetry.phase_start("sample_generation_host")
        model.eval()
        prompts = [
            "The capital of France is",
            "If yesterday was Friday, then tomorrow will be",
            "If 5*x + 3 = 13, then x is",
            "Tom has 3 apples and buys 4 more. Now he has",
            "def fibonacci(n):",
            "def is_prime(n):\n    \"\"\"Return True if n is a prime number.\"\"\"\n",
        ]
        engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with disable_fp8(orig_model):
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            print0(tokenizer.decode(sample[0]))
        model.train()
        if measured:
            telemetry.phase_end("sample_generation_host")

    # save checkpoint: at the end of the run, at --stop-at-step, or every save_every steps, except at the first/resume/branch step
    if last_step or reached_stop or (step > 0 and not is_resume_boundary and args.save_every > 0 and step % args.save_every == 0):
        if measured:
            telemetry.phase_start("checkpoint_host")
        coordinated_save = (consumed is not None and (last_step or not consumed_terminal_only)
                            and consumed.covers(step))
        checkpoint_data_state = dataloader_state_dict  # preserve the legacy receipt/replay contract
        packing_meta = {}
        if ordered_training:
            rank_states = [None] * ddp_world_size if master_process else None
            if ddp_world_size > 1:
                dist.gather_object(completed_data_state, rank_states, dst=0)
            else:
                rank_states[0] = completed_data_state
            checkpoint_data_state = {"by_rank": rank_states, "identity": data_identity, **order_metadata}
            if lossless_packing and master_process:
                summary = summarize_lossless_packing(rank_states)
                packing_meta["lossless_packing"] = summary
                print0(f"Step {step:05d} | Lossless packing: {json.dumps(summary)}")
        final_mixture_meta = (
            {
                "final_mixture": dict(final_mixture),
                "final_mixture_step": final_mixture_step,
                **({"anneal_final_lr_frac": anneal_final_lr_frac} if anneal_final_lr_frac is not None else {}),
            }
            if final_mixture is not None else {}
        )
        checkpoint_save_error = None
        try:
            ledger = ledger_add_stage(ledger_from_meta({"compute_ledger": parent_ledger}), "base_train", flops_so_far,
                                      run=args.run, model_tag=output_dirname, step=step, tokens=total_batch_size * step,
                                      mixture=dict(mixture), init_from=args.init_from,
                                      data={"pretrain": pretrain_fingerprints if ordered_training else
                                            fingerprints(all_sources, "pretrain")},
                                      **order_metadata, **final_mixture_meta)
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(), # model parameters
                optimizer.state_dict(), # optimizer state
                { # metadata saved as json
                    "step": step,
                    "val_bpb": val_bpb, # loss at last step
                    "model_config": model_config_kwargs,
                    "user_config": user_config, # inputs to the training script
                    "matrix_optimizer": args.matrix_optimizer,
                    "matrix_weight_decay": args.matrix_weight_decay,
                    "matrix_initial_lr": matrix_initial_lr,
                    "device_batch_size": args.device_batch_size,
                    "max_seq_len": args.max_seq_len,
                    "batch_size": batch_size, # sequences per step
                    "world_size": ddp_world_size,
                    "total_batch_size": total_batch_size, # tokens per step
                    "dataloader_state_dict": checkpoint_data_state,
                    **packing_meta,
                    "mixture": dict(mixture),
                    **final_mixture_meta,
                    "compute_ledger": ledger, # cumulative training compute of this checkpoint (incl. parents)
                    "parent_ledger": parent_ledger, # compute of the parent checkpoint (needed to resume)
                    "loop_state": { # all loop state (other than step) so that we can resume training
                        "min_val_bpb": min_val_bpb,
                        "smooth_train_loss": smooth_train_loss,
                        "total_training_time": total_training_time,
                    },
                },
                rank=ddp_rank,
            )
        except Exception as exc:
            if not coordinated_save:
                raise
            checkpoint_save_error = exc
        if measured:
            telemetry.phase_end("checkpoint_host")
        if coordinated_save:
            consumed.seal(checkpoint_dir, step, checkpoint_save_error=checkpoint_save_error)

    # termination conditions
    if last_step or reached_stop:
        if last_step and measured:
            telemetry.finish_terminal()
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    if measured:
        telemetry.phase_start("pre_step_synchronize_host")
    synchronize()
    if measured:
        telemetry.phase_end("pre_step_synchronize_host")
    t0 = time.perf_counter()
    for micro_step in range(grad_accum_steps):
        if consumed is not None:
            consumed.observe(x, y)
        if measured:
            telemetry.phase_start("forward_backward_host", event=True)
        loss = model(x, y)
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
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
        x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
        if measured:
            telemetry.phase_end("input_prefetch_host")
    # step the optimizer
    if measured:
        telemetry.phase_start("optimizer_host", event=True)
    lrm = get_lr_multiplier(step)
    if args.matrix_optimizer == "muon":
        momentum = muon_momentum(step, args.muon_momentum_warmup_steps, warmdown_start, warmdown_iters)
        muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        scaler.unscale_(optimizer)
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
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
    train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
    synchronize()
    t1 = time.perf_counter()
    dt = t1 - t0
    if measured:
        telemetry.phase_end("end_step_synchronize_host")
        telemetry.finish(step_seconds=dt, charged_positions=total_batch_size, accumulation=grad_accum_steps,
                         scaler_enabled=scaler is not None, last_microbatch_loss=train_loss_f, lr_multiplier=lrm)
    # -------------------------------------------------------------------------

    # logging (CPU action only)
    ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * step / num_iterations
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    # Calculate ETA based on average time per step (excluding first 10 steps)
    steps_done = step - 10
    if steps_done > 0:
        avg_time_per_step = total_training_time / steps_done
        remaining_steps = num_iterations - step
        eta_seconds = remaining_steps * avg_time_per_step
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    if lossless_packing:
        epochs = {name: wraps + 1 for name, wraps in completed_data_state["wraps"].items()}
    else:
        epochs = {name: state["epoch"] for name, state in dataloader_state_dict["sources"].items()}
    epoch = " ".join(f"{name}={count}" for name, count in epochs.items())
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
    if step % 100 == 0:
        log_data = {
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            **{f"train/epoch/{name}": count for name, count in epochs.items()},
        }
        wandb_run.log(log_data)

    # state update
    first_step_of_run = (step == start_step)
    step += 1
    if consumed is not None:
        consumed.complete(step)

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

if telemetry is not None:
    telemetry.close()

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
final_run_flops = num_flops_per_token * total_batch_size * step
print0(f"Training FLOPs of this run: {final_run_flops:.3e} | cumulative incl. parents: {parent_ledger['train_flops'] + final_run_flops:.3e} ({100 * (parent_ledger['train_flops'] + final_run_flops) / TOTAL_BUDGET_FLOPS:.1f}% of budget)")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
