"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.chat_sft --model-tag d12

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --model-tag d12 --device-batch-size=16

The SFT data mixture is given by --mixture (see tasks/registry.py), e.g.
    --mixture "gsm8k:4,mbpp:8,smoltalk:0.1,jsonl:/path/to/my_synthetic_data.jsonl:1"
Every --val-every steps the model is scored on (a subset of) the validation suite with greedy
decoding, and with --save-every you keep intermediate checkpoints for checkpoint selection.
The training FLOPs are added to the compute ledger inherited from the parent checkpoint.
"""

import argparse
import copy
import gc
import math
import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import random
import time
from dataclasses import asdict

import torch
import torch.distributed as dist
import wandb

from nanochat.checkpoint_manager import load_model, save_checkpoint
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
    is_ddp_requested,
    print0,
)
from nanochat.compute import TOTAL_BUDGET_FLOPS, ledger_add_stage, ledger_from_meta
from nanochat.datapipe import fingerprints, sha256_file
from nanochat.flash_attention import HAS_FA3
from nanochat.gpt import GPT, SortedMoESwiGLU, build_sft_doc_mask_kwargs
from nanochat.inference import MeteredLM, load_solver_class
from nanochat.loss_eval import evaluate_bpb
from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from nanochat.tokenizer import get_token_bytes
from scripts.data_v1_sft import (
    ExactSFTStream,
    SFTExposure,
    add_exposure_arguments,
    load_sft_optimizer_state,
    new_exposure_path,
    write_exposure,
)
from scripts.diagnostics.telemetry import (
    add_training_arguments,
    open_training_telemetry,
)
from scripts.evaluate import run_suite, summarize
from scripts.mini_views import add_view_arguments, build_sft_view, view_for_args
from scripts.sft_selected_roster import (
    add_roster_arguments,
    build_sft_roster,
    sft_roster_options,
)
from scripts.sft_terminal_weight import (
    add_terminal_weight_arguments,
    load_terminal_weights,
    require_terminal_weight_agreement,
    terminal_weight_options,
    terminal_weighted_loss,
)
from scripts.sft_validation import match_validation
from tasks.eval_suite import format_summary, load_suite
from tasks.registry import build_sft_mixture, mixture_sources, parse_sft_mixture

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--source", type=str, default="base", help="where to load the model from: base|sft (sft allows multi-stage SFT)")
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
parser.add_argument("--output-tag", type=str, default=None, help="tag of the output checkpoint directory (default: same as --model-tag)")
parser.add_argument("--load-optimizer", type=int, default=1, help="load parent optimizer state and group settings, keeping SFT learning rates (0=no, 1=yes; use 0 for AdamW pretraining parents)")
parser.add_argument("--require-optimizer-state", action="store_true", default=argparse.SUPPRESS,
                    help="fail if any requested parent optimizer shard is unavailable (requires --load-optimizer=1)")
# Training horizon
parser.add_argument("--num-iterations", type=int, default=-1, help="requested step cap (-1 = mixture-driven stop; prefetch can stop accumulation-one runs a step early)")
parser.add_argument("--require-exact-steps", action="store_true", default=argparse.SUPPRESS,
                    help="require a positive step cap and fail before terminal save if the SFT roster runs out early")
# Batch sizes (default: inherit from pretrained checkpoint)
parser.add_argument("--max-seq-len", type=int, default=None, help="SFT sequence length (2 to the parent model context; default: inherit from parent)")
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain)")
parser.add_argument("--batch-size", type=int, default=None, help="sequences per optimization step, each of --max-seq-len tokens (default: inherit from pretrain)")
# Optimization (default: inherit from pretrained checkpoint)
parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)")
parser.add_argument("--weight-decay", type=float, default=None, help="explicit Muon weight decay override (None = 0.0 for fresh optimizer, or inherit saved parent decay when --load-optimizer=1)")
parser.add_argument("--muon-momentum-warmup-steps", type=int, default=300, help="steps to ramp Muon momentum from 0.85 to 0.95 (<=0 holds 0.95 immediately)")
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
parser.add_argument("--freeze-moe-router", action="store_true", default=False, help="freeze MoE router weights and expert_bias during SFT")
parser.add_argument("--doc-mask", action="store_true", default=False, help="isolate packed SFT conversations via block-diagonal doc masking, per-doc RoPE reset, and BOS bigram smear barrier")
parser.add_argument("--swa-last-k", type=int, default=0, help="number of warmdown SWA snapshots to average in CPU fp32 at terminal step (0 disables)")
parser.add_argument("--swa-start-frac", type=float, default=0.75, help="fraction of --num-iterations at which warmdown SWA begins collecting snapshots")
parser.add_argument("--swa-save-live", action="store_true", default=False, help="when SWA is active, also save live terminal weights to sibling <output_tag>_live directory")
# Evaluation and checkpointing
parser.add_argument("--eval-every", type=int, default=200, help="evaluate internal validation BPB every N steps (nonpositive = terminal only)")
parser.add_argument("--eval-tokens", type=int, default=10*524288, help="packed positions per validation BPB pass, rounded down to a whole distributed microbatch")
parser.add_argument("--val-every", type=int, default=0, help="score on the validation suite every N steps (0 = only at the end, -1 = never)")
parser.add_argument("--val-max-problems", type=int, default=400, help="greedy validation suite subset size (fixed seed; nonpositive = use all)")
parser.add_argument("--val-suite", type=str, default="data/val", help="validation suite directory")
parser.add_argument("--save-every", type=int, default=-1, help="save a checkpoint every N steps (-1 = only at the end)")
# Data mixture
parser.add_argument("--mixture", type=str, default="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1", help="SFT mixture over built SFT sources, see tasks/registry.py")
parser.add_argument("--seed", type=int, default=None, help="backward-compatible alias for --data-seed")
add_exposure_arguments(parser)
add_roster_arguments(parser)
add_terminal_weight_arguments(parser)
add_view_arguments(parser)
add_training_arguments(parser)
args = parser.parse_args()
user_config = vars(args).copy()
optimizer_required = getattr(args, "require_optimizer_state", False)


def prepare_startup_data():
    if optimizer_required and args.load_optimizer != 1:
        raise ValueError("--require-optimizer-state requires --load-optimizer=1")
    has_data_seed = hasattr(args, "data_seed")
    data_seed = getattr(args, "data_seed", None)
    seed_alias = getattr(args, "seed", None)
    if seed_alias is not None:
        if has_data_seed and data_seed != seed_alias:
            raise ValueError(f"--seed ({seed_alias}) conflicts with --data-seed ({data_seed})")
        data_seed = seed_alias
    roster_options = sft_roster_options(args)
    explicit_roster = roster_options is not None
    weight_options = terminal_weight_options(args, explicit_roster=explicit_roster)
    if args.doc_mask and weight_options is not None:
        raise ValueError("--doc-mask cannot be combined with --sft-terminal-weights")
    if args.weight_decay is not None and (not math.isfinite(args.weight_decay) or args.weight_decay < 0.0):
        raise ValueError(f"--weight-decay must be finite and >= 0 (got {args.weight_decay})")
    if args.swa_last_k < 0:
        raise ValueError(f"--swa-last-k must be >= 0 (got {args.swa_last_k})")
    if not math.isfinite(args.swa_start_frac) or not (0.0 <= args.swa_start_frac <= 1.0):
        raise ValueError(f"--swa-start-frac must be in [0.0, 1.0] (got {args.swa_start_frac})")
    if args.swa_last_k > 0 and args.num_iterations <= 0:
        raise ValueError("--swa-last-k > 0 requires a positive --num-iterations")
    exact_steps = getattr(args, "require_exact_steps", False) or explicit_roster
    exposure_arg = getattr(args, "sft_exposure", None)
    exact_rows = any(isinstance(weight, int) for _, weight in parse_sft_mixture(args.mixture))
    study_data = data_seed is not None or exact_rows or exact_steps or exposure_arg is not None
    if study_data and (hasattr(args, "train_view") or hasattr(args, "train_view_sha256")):
        raise ValueError("--data-seed, exact row counts, --require-exact-steps and --sft-exposure require native SFT, not --train-view")
    if study_data and args.consumed_receipts is not None:
        raise ValueError("study SFT data options cannot be combined with legacy --consumed-receipts; use --sft-exposure")
    if exact_steps and args.num_iterations <= 0:
        exact_option = "--sft-roster" if explicit_roster else "--require-exact-steps"
        raise ValueError(f"{exact_option} requires a positive --num-iterations")
    if exposure_arg is not None and not exact_steps:
        raise ValueError("--sft-exposure requires --require-exact-steps")
    exposure_path = new_exposure_path(exposure_arg) if exposure_arg is not None else None
    terminal_weights = load_terminal_weights(**weight_options) if weight_options is not None else None
    selected_data = build_sft_roster(args.mixture, **roster_options) if explicit_roster else None
    train_view = view_for_args(args, kind="sft", mixture=args.mixture)
    return data_seed, explicit_roster, exact_steps, exposure_path, terminal_weights, selected_data, train_view


startup_error = None
try:
    data_seed, explicit_roster, exact_steps, exposure_path, terminal_weights, selected_data, train_view = prepare_startup_data()
except Exception as exc:
    if not is_ddp_requested():
        if isinstance(exc, (OSError, ValueError)):
            parser.error(str(exc))
        raise
    # Do not let a local parse, pin or file error strand peers at startup.
    startup_error, terminal_weights = exc, None
# -----------------------------------------------------------------------------

# Compute init
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
if ddp:
    require_terminal_weight_agreement(terminal_weights.digest if terminal_weights is not None else None,
                                      error=startup_error)
master_process = ddp_rank == 0
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS


def check_rank_error(error, context):
    if not ddp:
        if error is not None:
            raise error
        return
    failed = torch.tensor(error is not None, dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        errors = [None] * ddp_world_size
        dist.all_gather_object(errors, None if error is None else f"{type(error).__name__}: {error}")
        detail = "; ".join(f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None)
        raise RuntimeError(f"{context}: {detail}")

# Flash Attention status
if not HAS_FA3:
    print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback. Training will be less efficient.")

# Load the model and tokenizer
model, tokenizer, meta = load_model(args.source, device, phase="train", model_tag=args.model_tag, step=args.model_step)
if args.load_optimizer and args.source == "base" and meta.get("matrix_optimizer") == "adamw":
    parser.error("cannot warm-start SFT from an AdamW pretraining optimizer; pass --load-optimizer 0 to start a fresh SFT optimizer")
parent_ledger = ledger_from_meta(meta)
print0(f"Parent checkpoint training compute: {parent_ledger['train_flops']:.3e} FLOPs ({100 * parent_ledger['train_flops'] / TOTAL_BUDGET_FLOPS:.1f}% of budget)")

# Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value = override)
def _inherit_parent_arg(name, fallback, source):
    arg_val = getattr(args, name)
    parent_val = source.get(name)
    if arg_val is None:
        resolved = parent_val if parent_val is not None else fallback
        setattr(args, name, resolved)
        print0(f"Inherited {name}={resolved} from parent checkpoint")
    elif parent_val is not None and arg_val != parent_val:
        print0(f"NOTE: --{name.replace('_', '-')}={arg_val} overrides parent value of {parent_val}")
    else:
        print0(f"Using {name}={arg_val}")


parent_context = model.config.sequence_len
_inherit_parent_arg("max_seq_len", parent_context, meta)
if not 2 <= args.max_seq_len <= parent_context:
    parser.error(f"--max-seq-len must be between 2 and the parent model context ({parent_context}); got {args.max_seq_len}")

pretrain_user_config = meta.get("user_config", {})
for name, fallback, source in [
    ("device_batch_size", 32,    meta),
    ("batch_size",        meta.get("total_batch_size", 524288) // meta.get("max_seq_len", 1024), meta), # sequences per step
    ("embedding_lr",      0.3,   pretrain_user_config),
    ("unembedding_lr",    0.004, pretrain_user_config),
    ("matrix_lr",         0.02,  pretrain_user_config),
]:
    _inherit_parent_arg(name, fallback, source)
user_config = vars(args).copy()
user_config.pop("sft_exposure", None)
user_config.pop("swa_save_live", None)

# wandb logging init (after parent inheritance so W&B and saved meta record resolved values)
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm-sft", name=args.run, config=user_config)
if terminal_weights is not None:
    weight_error = None
    try:
        if type(model) is not GPT:
            raise ValueError("SFT terminal weighting requires the stock GPT cross-entropy objective")
        weight_layout = {"seq_len": args.max_seq_len, "microbatch": args.device_batch_size, "batch_size": args.batch_size,
                             "world_size": ddp_world_size, "num_iterations": args.num_iterations}
        tokenizer = terminal_weights.bind(selected_data[0], layout=weight_layout,
                                          tokenizer_path=os.path.join(get_base_dir(), "tokenizer", "tokenizer.pkl"))
        if tokenizer.get_vocab_size() != model.config.vocab_size:
            raise ValueError("SFT terminal weighting tokenizer vocabulary differs from the model")
    except Exception as exc:  # noqa: BLE001
        weight_error = exc
    check_rank_error(weight_error, "SFT terminal weighting inputs failed verification")

orig_model = model
model = torch.compile(model, dynamic=False)
depth = model.config.n_layer
num_flops_per_token = model.estimate_flops()
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
total_batch_size = args.batch_size * args.max_seq_len # tokens per optimization step
assert args.batch_size % (args.device_batch_size * ddp_world_size) == 0, (
    f"--batch-size ({args.batch_size}) must be a multiple of --device-batch-size x GPUs ({args.device_batch_size} x {ddp_world_size})")
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
token_bytes = get_token_bytes(device=device)

# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
# Fresh SFT uses zero Muon decay unless --weight-decay is set; warm-start can carry or override the parent's saved decay.
init_weight_decay = 0.0 if args.weight_decay is None else args.weight_decay
optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr, embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr, weight_decay=init_weight_decay)

# Warm-start loads both optimizer state and parameter-group settings from the parent.
# Keep the fresh SFT group LRs (and any explicit --weight-decay override for Muon) instead of the parent's scheduled values.
base_dir = get_base_dir()
if args.load_optimizer:
    optimizer_error = None
    try:
        optimizer_data = load_sft_optimizer_state(args.source, device, rank=ddp_rank, model_tag=args.model_tag,
                                                  step=args.model_step, required=optimizer_required)
    except Exception as exc:
        if not optimizer_required:
            raise
        optimizer_error = exc
    if optimizer_required:
        check_rank_error(optimizer_error, "SFT optimizer warm-start failed")
    if optimizer_data is not None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
            if args.weight_decay is not None and group.get("kind") == "muon":
                group["weight_decay"] = args.weight_decay
        # Keep the log prefix used by the experiment runner's warm-start check.
        print0(f"Loaded optimizer state from pretrained checkpoint (source={args.source}; saved state and group settings loaded, SFT LRs restored)")
    else:
        print0("WARNING: optimizer checkpoint not found, starting with fresh optimizer")

# GradScaler for fp16 training (bf16/fp32 don't need it)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# Override the initial learning rate as a fraction of the base learning rate
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]
if args.freeze_moe_router:
    router_param_ids = {
        id(block.mlp.router.weight)
        for block in orig_model.transformer.h
        if isinstance(block.mlp, SortedMoESwiGLU)
    }
    for group in optimizer.param_groups:
        if router_param_ids and group["params"] and all(id(p) in router_param_ids for p in group["params"]):
            group["lr"] = 0.0
            group["initial_lr"] = 0.0
            group["weight_decay"] = 0.0

# SFT data mixture and DataLoader
if selected_data is not None:
    train_dataset, val_dataset, mixture_desc = selected_data
elif train_view is None:
    train_dataset, val_dataset, mixture_desc = build_sft_mixture(args.mixture, data_seed=data_seed)
else:
    train_dataset, val_dataset, mixture_desc = build_sft_view(train_view)
if len(train_dataset) < ddp_world_size:
    roster = "Native" if train_view is None else "Viewed"
    raise ValueError(f"{roster} SFT train must have at least one row per rank")
print0(f"Training mixture: {len(train_dataset):,} rows: {mixture_desc}")
val_dataset, val_source_rows, no_holdout_rows = match_validation(
    train_dataset, val_dataset, view=train_view, world_size=ddp_world_size,
)
if val_source_rows:
    print0(f"Internal validation for BPB (training-row shares): {val_source_rows}; "
           f"{no_holdout_rows:,} training rows without holdout")
else:
    print0(f"No internal holdout; BPB is a training-set proxy ({len(val_dataset):,} rows)")

# Validation-suite scoring (greedy decoding) for checkpoint selection
val_items = []
if args.val_every != -1:
    val_items = load_suite(args.val_suite)
    if 0 < args.val_max_problems < len(val_items):
        val_items = random.Random(0).sample(val_items, args.val_max_problems)
    print0(f"Validation suite: {len(val_items)} problems from {args.val_suite}")
    if val_items:
        GreedySolver = load_solver_class("solvers/default.py")
packing_state = SFTPackingState()
exposure = SFTExposure(train_dataset, seq_len=args.max_seq_len, microbatch=args.device_batch_size) if exposure_path else None


def build_loader(split, dataset, stage_batch=None):
    return sft_data_generator_bos_bestfit(
        split, dataset, tokenizer, seq_len=args.max_seq_len, microbatch=args.device_batch_size,
        rank=ddp_rank, world_size=ddp_world_size, accumulation=grad_accum_steps,
        num_iterations=args.num_iterations, device=device, state=packing_state, stage_batch=stage_batch,
    )


progress = 0 # will go from 0 to 1 over the course of the epoch

# Learning rate schedule (linear warmup, constant, linear warmdown)
# Same shape as base_train but uses progress (0→1) instead of absolute step counts,
# because SFT doesn't always know num_iterations in advance (dataset-driven stopping).
def get_lr_multiplier(progress):
    if progress < args.warmup_ratio:
        return (progress + 1e-8) / args.warmup_ratio
    elif progress <= 1.0 - args.warmdown_ratio:
        return 1.0
    else:
        decay = (progress - (1.0 - args.warmdown_ratio)) / args.warmdown_ratio
        return (1 - decay) * 1.0 + decay * args.final_lr_frac

if terminal_weights is not None:
    schedule_error = None
    try:
        initial_lrs = [group["initial_lr"] for group in optimizer.param_groups]
        if any(not math.isfinite(lr) or lr < 0 for lr in initial_lrs):
            raise ValueError("SFT terminal weighting requires finite, nonnegative optimizer learning rates")
        max_initial_lr = max(initial_lrs)
        terminal_weights.require_positive_schedule(lambda progress: max_initial_lr * get_lr_multiplier(progress))
    except ValueError as exc:
        schedule_error = exc
    check_rank_error(schedule_error, "SFT terminal weighting schedule failed verification")

# Momentum scheduler for Muon optimizer
def get_muon_momentum(it):
    if args.muon_momentum_warmup_steps <= 0:
        return 0.95
    frac = min(it / args.muon_momentum_warmup_steps, 1.0)
    momentum = (1 - frac) * 0.85 + frac * 0.95
    return momentum

bos_id = tokenizer.get_bos_token_id()
doc_mask_fn = (lambda bx: build_sft_doc_mask_kwargs(bx, bos_id)) if args.doc_mask else None
if args.doc_mask:
    print0(f"Document isolation (--doc-mask) enabled (bos_id={bos_id})")

def _compute_swa_snapshot_steps(num_iterations, swa_last_k, swa_start_frac):
    if swa_last_k <= 0 or num_iterations <= 0:
        return ()
    if swa_last_k == 1:
        return (num_iterations,)
    start = max(1, min(num_iterations, round(swa_start_frac * num_iterations)))
    span_len = num_iterations - start + 1
    if swa_last_k >= span_len:
        return tuple(range(start, num_iterations + 1))
    steps = {round(start + i * (num_iterations - start) / (swa_last_k - 1)) for i in range(swa_last_k)}
    steps.add(num_iterations)
    return tuple(sorted(steps))

swa_snapshot_steps = _compute_swa_snapshot_steps(args.num_iterations, args.swa_last_k, args.swa_start_frac)
swa_snapshot_set = frozenset(swa_snapshot_steps)
swa_accum = {}
swa_count = 0
swa_recorded_steps = []
live_state_dict = None
if swa_snapshot_steps:
    print0(f"Warmdown SWA enabled: {len(swa_snapshot_steps)} snapshots at steps {list(swa_snapshot_steps)} (CPU fp32)")

# -----------------------------------------------------------------------------
# Training loop
val_bpb = float("inf")
min_val_bpb = float("inf")
smooth_train_loss = 0 # EMA of training loss
ema_beta = 0.9 # EMA decay factor
total_training_time = 0 # total wall-clock time of training
step = 0
telemetry = open_training_telemetry(
    args, stage="sft", start_index=step, optimizer=optimizer, model=orig_model, device=device,
    rank=ddp_rank, world_size=ddp_world_size, dtype=COMPUTE_DTYPE,
    checkpoint_tag=args.output_tag or args.model_tag or f"d{depth}",
    # Weighted losses use the original denominator, not the mean over surviving targets.
    loss_contract="cross_entropy_ignore_minus_one" if type(orig_model) is GPT and terminal_weights is None else None,
)
consumed = None
if args.consumed_receipts is not None:
    from scripts.diagnostics.exposure import open_consumed_writer

    consumed = open_consumed_writer(args, stage="sft", rank=ddp_rank, world_size=ddp_world_size,
                                    accumulation=grad_accum_steps, start_step=step, resolved_mixture=args.mixture,
                                    train_view=train_view)
if exact_steps:
    train_loader = ExactSFTStream(
        train_dataset, tokenizer, seq_len=args.max_seq_len, microbatch=args.device_batch_size,
        rank=ddp_rank, world_size=ddp_world_size, accumulation=grad_accum_steps,
        num_iterations=args.num_iterations, device=device, state=packing_state, exposure=exposure,
        target_transform=terminal_weights.transform if terminal_weights is not None else None,
    )
else:
    train_loader = build_loader("train", train_dataset,
                                consumed.stage_batch if consumed is not None and train_view is not None else None)
    x, y = next(train_loader)  # initial stock prefetch
while True:
    flops_so_far = num_flops_per_token * total_batch_size * step
    measured = telemetry is not None and telemetry.begin(step)

    # In legacy mode, the stop flag includes the prefetched batch and is rank-specific.
    if exact_steps:
        packing_state.last_step = step == args.num_iterations
    elif ddp:
        if measured:
            telemetry.phase_start("stop_flag_reduce_host")
        last_step_tensor = torch.tensor(packing_state.last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        packing_state.last_step = bool(last_step_tensor.item())
        if measured:
            telemetry.phase_end("stop_flag_reduce_host")

    # At terminal step only, swap in warmdown SWA weights (preserving each tensor's dtype) before eval/save
    if packing_state.last_step and swa_count > 0:
        if args.swa_save_live and master_process:
            live_state_dict = {k: v.detach().cpu().clone() for k, v in orig_model.state_dict().items()}
        with torch.no_grad():
            orig_state = orig_model.state_dict()
            for k, tensor in orig_state.items():
                if k in swa_accum:
                    if tensor.is_floating_point():
                        avg = (swa_accum[k] / swa_count).to(device=tensor.device, dtype=tensor.dtype)
                        tensor.copy_(avg)
                    else:
                        tensor.copy_(swa_accum[k].to(device=tensor.device, dtype=tensor.dtype))
        swa_accum.clear()
        print0(f"Applied warmdown SWA average over {swa_count} snapshots: steps={swa_recorded_steps}")

    # once in a while: evaluate the val bpb (all ranks participate)
    if packing_state.last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        if packing_state.last_step:
            train_loader.close()
            if train_view is not None:
                train_dataset.close()
        if measured:
            telemetry.phase_start("validation_bpb_host")
        model.eval()
        val_loader = build_loader("val", val_dataset)
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes, masked_targets=True, doc_mask_fn=doc_mask_fn)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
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

    # once in a while: score the model on the validation suite (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    if val_items and (packing_state.last_step or (args.val_every > 0 and step > 0 and step % args.val_every == 0)):
        if measured:
            telemetry.phase_start("validation_suite_host")
        model.eval()
        lms = {"policy": MeteredLM(orig_model, tokenizer)}
        solver = GreedySolver(lms, {"num_samples": 1, "temperature": 0.0, "max_new_tokens": 512})
        with torch.inference_mode():
            val_summary = summarize(run_suite(lms, solver, val_items))
        print0(f"Step {step:05d} | validation suite:\n{format_summary(val_summary)}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "val/score": val_summary["final_score"],
            **{f"val/{family}": acc for family, acc in val_summary["families"].items()},
            **{f"val/{name}": s_["accuracy"] for name, s_ in val_summary["subsets"].items()},
        })
        model.train()
        if measured:
            telemetry.phase_end("validation_suite_host")

    # save checkpoint at the end of the run, or every save_every steps (all ranks participate so each saves its optimizer shard)
    if packing_state.last_step or (args.save_every > 0 and step > 0 and step % args.save_every == 0):
        if measured:
            telemetry.phase_start("checkpoint_host")
        output_dirname = args.output_tag or args.model_tag or f"d{depth}" # e.g. d12
        checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", output_dirname)
        coordinated_save = consumed is not None and consumed.covers(step)
        checkpoint_save_error = None
        try:
            sft_fingerprints = (train_dataset.source_fingerprints if explicit_roster
                                else fingerprints(mixture_sources(args.mixture), "sft"))
            ledger = ledger_add_stage(ledger_from_meta({"compute_ledger": parent_ledger}), "sft", flops_so_far,
                                      run=args.run, model_tag=output_dirname, step=step, tokens=total_batch_size * step,
                                      mixture=args.mixture, parent=f"{args.source}:{args.model_tag}:{args.model_step}",
                                      data={"sft": sft_fingerprints})
            if terminal_weights is not None:
                ledger["stages"][-1]["sft_terminal_weights_sha256"] = terminal_weights.digest
            meta_payload = {
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": asdict(orig_model.config),
                "user_config": user_config, # inputs to the training script
                "max_seq_len": args.max_seq_len,
                "device_batch_size": args.device_batch_size,
                "batch_size": args.batch_size, # sequences per step
                "total_batch_size": total_batch_size, # tokens per step
                "compute_ledger": ledger, # cumulative training compute of this checkpoint (incl. parents)
            }
            if packing_state.last_step and swa_count > 0:
                meta_payload["swa_snapshots"] = {
                    "count": swa_count,
                    "steps": list(swa_recorded_steps),
                }
            if packing_state.last_step and swa_count > 0 and args.swa_save_live and master_process and live_state_dict is not None:
                live_tag = f"{output_dirname}_live"
                live_checkpoint_dir = os.path.join(os.path.dirname(checkpoint_dir), live_tag)
                live_user_config = dict(user_config)
                live_user_config["output_tag"] = live_tag
                live_user_config["swa_last_k"] = 0
                live_user_config.pop("swa_start_frac", None)
                live_ledger = copy.deepcopy(ledger)
                if live_ledger.get("stages"):
                    live_ledger["stages"][-1]["model_tag"] = live_tag
                live_meta = {k: v for k, v in meta_payload.items() if k != "swa_snapshots"}
                live_meta["val_bpb"] = None
                live_meta["user_config"] = live_user_config
                live_meta["compute_ledger"] = live_ledger
                save_checkpoint(
                    live_checkpoint_dir,
                    step,
                    live_state_dict,
                    None,
                    live_meta,
                    rank=0,
                )
                live_state_dict = None
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(),
                optimizer.state_dict(),
                meta_payload,
                rank=ddp_rank,
            )
        except Exception as exc:
            if not coordinated_save and not exact_steps:
                raise
            checkpoint_save_error = exc
        if measured:
            telemetry.phase_end("checkpoint_host")
        if coordinated_save:
            consumed.seal(checkpoint_dir, step, checkpoint_save_error=checkpoint_save_error)
        if exact_steps:
            check_rank_error(checkpoint_save_error, "SFT checkpoint save failed")

    if packing_state.last_step:
        if exposure is not None:
            rank_summary = exposure.rank_summary()
            if ddp:
                rank_summaries = [None] * ddp_world_size if master_process else None
                dist.gather_object(rank_summary, rank_summaries, dst=0)
            else:
                rank_summaries = [rank_summary]
            report_error = None
            if master_process:
                try:
                    layout = {"seq_len": args.max_seq_len, "microbatch": args.device_batch_size, "batch_size": args.batch_size,
                                  "world_size": ddp_world_size, "accumulation": grad_accum_steps}
                    report = exposure.report(rank_summaries, mode="training", mixture=args.mixture, data_seed=data_seed,
                                             layout=layout, requested_steps=args.num_iterations, completed_steps=step,
                                             source_fingerprints=sft_fingerprints)
                    if terminal_weights is not None:
                        report["terminal_weighting"] = terminal_weights.exposure_summary(
                            report["consumed"]["assistant_targets"])
                    report["checkpoint_meta_sha256"] = sha256_file(os.path.join(checkpoint_dir, f"meta_{step:06d}.json"))
                    write_exposure(exposure_path, report)
                except Exception as exc:  # noqa: BLE001
                    report_error = exc
            check_rank_error(report_error, "SFT exposure receipt failed")
        if measured:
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
    if exact_steps:
        if measured:
            telemetry.phase_start("input_prefetch_host")
        load_error = None
        try:
            exact_batches = train_loader.read_update(step)
        except Exception as exc:  # noqa: BLE001
            load_error = exc
        check_rank_error(load_error, "SFT paid update unavailable")
        if measured:
            telemetry.phase_end("input_prefetch_host")
    loss_normalizers = train_loader.loss_normalizers if terminal_weights is not None else None
    for micro_step in range(grad_accum_steps):
        if exact_steps:
            x, y = exact_batches[micro_step]
        if consumed is not None:
            consumed.observe(x, y)
        if exposure is not None:
            exposure.pay_batch()
        if measured:
            telemetry.phase_start("forward_backward_host", event=True)
        original_targets = loss_normalizers.get(micro_step) if loss_normalizers else None
        if original_targets is None:
            if args.doc_mask:
                doc_kwargs = build_sft_doc_mask_kwargs(x, bos_id)
                loss = model(x, y, **doc_kwargs)
            else:
                loss = model(x, y)
        else:
            loss = terminal_weighted_loss(model, x, y, original_targets)
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if measured:
            telemetry.phase_end("forward_backward_host", event=True)
            telemetry.loss(train_loss, y)
        if not exact_steps:
            if measured:
                telemetry.phase_start("input_prefetch_host")
            x, y = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
            if measured:
                telemetry.phase_end("input_prefetch_host")
        progress = min(max(progress, packing_state.approx_progress), 1.0) # only increase progress monotonically (the loader prefetches, so clamp at 1)
    if exact_steps:
        del exact_batches
    # step the optimizer
    if measured:
        telemetry.phase_start("optimizer_host", event=True)
    lr_progress = (step + 0.5) / args.num_iterations if (exact_steps and terminal_weights is None) else progress
    lrm = get_lr_multiplier(lr_progress)
    muon_momentum = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
    if scaler is not None:
        scaler.unscale_(optimizer)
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
    if not args.freeze_moe_router:
        orig_model.update_moe_bias()
    if measured:
        telemetry.phase_end("optimizer_host", event=True)
        telemetry.phase_start("end_step_synchronize_host")
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.perf_counter()
    dt = t1 - t0
    if measured:
        telemetry.phase_end("end_step_synchronize_host")
    # -------------------------------------------------------------------------

    # State
    step += 1
    if swa_snapshot_set and step in swa_snapshot_set:
        with torch.no_grad():
            for k, v in orig_model.state_dict().items():
                if v.is_floating_point():
                    t = v.detach().to(device="cpu", dtype=torch.float32)
                    if k not in swa_accum:
                        swa_accum[k] = t.clone()
                    else:
                        swa_accum[k].add_(t)
                else:
                    swa_accum[k] = v.detach().to(device="cpu").clone()
        swa_count += 1
        swa_recorded_steps.append(step)
        print0(f"SWA snapshot {swa_count}/{len(swa_snapshot_steps)} accumulated at step {step}")
    if consumed is not None:
        consumed.complete(step)

    # logging
    train_loss_f = train_loss.item()
    if measured:
        telemetry.finish(step_seconds=dt, charged_positions=total_batch_size, accumulation=grad_accum_steps,
                         scaler_enabled=scaler is not None, last_microbatch_loss=train_loss_f, lr_multiplier=lrm)
    if not math.isfinite(train_loss_f):
        raise RuntimeError(f"Non-finite training loss at step {step}: check the data (e.g. batches without any supervised token) and the learning rates")
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**step) # debias the EMA
    pct_done = 100 * progress
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | epoch: {packing_state.current_epoch} | total time: {total_training_time/60:.2f}m")
    if step % 10 == 0:
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": packing_state.current_epoch,
        })

    # The garbage collector spends ~500ms scanning for cycles quite frequently.
    # We manually manage it to avoid these pauses during training.
    if step == 1:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # freeze all currently surviving objects and exclude them from GC
        gc.disable() # disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very long runs

if telemetry is not None:
    telemetry.close()

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")
print0(f"Training FLOPs of this run: {num_flops_per_token * total_batch_size * step:.3e} | cumulative incl. parents: {parent_ledger['train_flops'] + num_flops_per_token * total_batch_size * step:.3e}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
