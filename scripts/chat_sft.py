"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.chat_sft --model-tag d12

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --model-tag d12 \
    --device-batch-size=16

The SFT data mixture is given by --mixture (see tasks/registry.py), e.g.
    --mixture "gsm8k:4,mbpp:8,smoltalk:0.1,jsonl:/path/to/my_synthetic_data.jsonl:1"
Every --val-every steps the model is scored on (a subset of) the validation suite with greedy
decoding, and with --save-every you keep intermediate checkpoints for checkpoint selection.
The training FLOPs are added to the compute ledger inherited from the parent checkpoint.

A run of a fixed number of steps, with packed conversations isolated from each other, e.g.
python -m scripts.chat_sft --model-tag d12 --mixture "gsm8k:4,mbpp:8" --data-seed 42 \
    --num-iterations 1280 --require-exact-steps --doc-mask --load-optimizer 0 --weight-decay 0.1
"""

import gc
import math
import argparse
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
import random
from dataclasses import asdict

import wandb
import torch
import torch.distributed as dist

from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, get_base_dir
from nanochat.common import autodetect_device_type, get_peak_flops, is_ddp_initialized
from nanochat.common import COMPUTE_DTYPE, COMPUTE_DTYPE_REASON
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_model
from nanochat.loss_eval import evaluate_bpb
from nanochat.flash_attention import HAS_FA3
from nanochat.compute import ledger_from_meta, ledger_add_stage, TOTAL_BUDGET_FLOPS
from nanochat.datapipe import fingerprints
from nanochat.gpt import build_sft_doc_mask_kwargs
from nanochat.inference import MeteredLM, load_solver_class
from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from scripts.data_v1_sft import ExactSFTStream, load_sft_optimizer_state
from scripts.evaluate import run_suite, summarize
from scripts.sft_validation import match_validation
from tasks.eval_suite import load_suite, format_summary
from tasks.registry import DEFAULT_SFT_DATA_SEED, build_sft_mixture, mixture_sources

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
# Logging
parser.add_argument("--run", type=str, default="dummy",
                    help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--source", type=str, default="base",
                    help="where to load the model from: base|sft (sft allows multi-stage SFT)")
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
parser.add_argument("--output-tag", type=str, default=None,
                    help="tag of the output checkpoint directory (default: same as --model-tag)")
parser.add_argument("--load-optimizer", type=int, default=1,
                    help="load parent optimizer state and group settings, keeping SFT learning "
                         "rates (0=no, 1=yes; use 0 for AdamW pretraining parents)")
parser.add_argument("--require-optimizer-state", action="store_true",
                    help="fail if a parent optimizer shard is missing (requires "
                         "--load-optimizer=1; default: warn and start a fresh optimizer)")
# Training horizon
parser.add_argument("--num-iterations", type=int, default=-1,
                    help="requested step cap (-1 = one pass over the mixture; the loader "
                         "prefetches, so a run can stop a step early)")
parser.add_argument("--require-exact-steps", action="store_true",
                    help="train exactly --num-iterations steps and fail if the mixture runs out "
                         "early; the LR schedule then reads the middle of each step")
# Batch sizes (default: inherit from pretrained checkpoint)
parser.add_argument("--max-seq-len", type=int, default=None,
                    help="SFT sequence length (2 to the parent model context; "
                         "default: inherit from parent)")
parser.add_argument("--device-batch-size", type=int, default=None,
                    help="per-device batch size (default: inherit from pretrain)")
parser.add_argument("--batch-size", type=int, default=None,
                    help="sequences per optimization step, each of --max-seq-len tokens "
                         "(default: inherit from pretrain)")
# Optimization (default: inherit from pretrained checkpoint)
parser.add_argument("--embedding-lr", type=float, default=None,
                    help="learning rate for embedding parameters (Adam) (default: inherit from "
                         "pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None,
                    help="learning rate for unembedding parameters (Adam) (default: inherit from "
                         "pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None,
                    help="learning rate for matrix parameters (Muon) (default: inherit from "
                         "pretrain)")
parser.add_argument("--weight-decay", type=float, default=None,
                    help="Muon weight decay (default: 0.0 for a fresh optimizer, the parent's "
                         "saved decay with --load-optimizer=1)")
parser.add_argument("--muon-momentum-warmup-steps", type=int, default=300,
                    help="steps to ramp Muon momentum from 0.85 to 0.95 (<=0 holds 0.95)")
parser.add_argument("--init-lr-frac", type=float, default=0.8,
                    help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0,
                    help="ratio of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5,
                    help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0,
                    help="final LR as fraction of initial LR")
parser.add_argument("--doc-mask", action="store_true",
                    help="isolate packed SFT conversations: block-diagonal attention mask, "
                         "per-conversation RoPE positions, no bigram smear across BOS")
# Evaluation and checkpointing
parser.add_argument("--eval-every", type=int, default=200,
                    help="evaluate internal validation BPB every N steps (nonpositive = only at "
                         "the end)")
parser.add_argument("--eval-tokens", type=int, default=10*524288,
                    help="packed positions per validation BPB pass, rounded down to a whole "
                         "distributed microbatch")
parser.add_argument("--val-every", type=int, default=0,
                    help="score on the validation suite every N steps (0 = only at the end, "
                         "-1 = never)")
parser.add_argument("--val-max-problems", type=int, default=400,
                    help="greedy validation suite subset size (fixed seed; nonpositive = use all)")
parser.add_argument("--val-suite", type=str, default="data/val", help="validation suite directory")
parser.add_argument("--save-every", type=int, default=-1,
                    help="save a checkpoint every N steps (-1 = only at the end)")
# Data mixture
parser.add_argument("--mixture", type=str, default="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1",
                    help="SFT mixture over built SFT sources, see tasks/registry.py")
parser.add_argument("--data-seed", type=int, default=DEFAULT_SFT_DATA_SEED,
                    help="seed of the order of the training conversations and of exact row counts "
                         f"(default: {DEFAULT_SFT_DATA_SEED}, the order of the starter)")
args = parser.parse_args()
if args.require_optimizer_state and args.load_optimizer != 1:
    parser.error("--require-optimizer-state requires --load-optimizer=1")
if args.weight_decay is not None and not (math.isfinite(args.weight_decay)
                                         and args.weight_decay >= 0):
    parser.error(f"--weight-decay must be finite and >= 0 (got {args.weight_decay})")
if args.require_exact_steps and args.num_iterations <= 0:
    parser.error("--require-exact-steps requires a positive --num-iterations")
exact_steps = args.require_exact_steps
# -----------------------------------------------------------------------------

# Compute init
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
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
    """Raise on every rank if any rank failed, so that no rank waits forever for the others."""
    if not ddp:
        if error is not None:
            raise error
        return
    failed = torch.tensor(error is not None, dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        errors = [None] * ddp_world_size
        message = None if error is None else f"{type(error).__name__}: {error}"
        dist.all_gather_object(errors, message)
        detail = "; ".join(f"rank {rank}: {message}" for rank, message in enumerate(errors)
                           if message is not None)
        raise RuntimeError(f"{context}: {detail}")


# Flash Attention status
if not HAS_FA3:
    print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback. "
           "Training will be less efficient.")

# Load the model and tokenizer
model, tokenizer, meta = load_model(args.source, device, phase="train", model_tag=args.model_tag,
                                    step=args.model_step)
if args.load_optimizer and args.source == "base" and meta.get("matrix_optimizer") == "adamw":
    parser.error("cannot warm-start SFT from an AdamW pretraining optimizer; pass "
                 "--load-optimizer 0 to start a fresh SFT optimizer")
parent_ledger = ledger_from_meta(meta)
print0(f"Parent checkpoint training compute: {parent_ledger['train_flops']:.3e} FLOPs "
       f"({100 * parent_ledger['train_flops'] / TOTAL_BUDGET_FLOPS:.1f}% of budget)")


# Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value =
# override)
def inherit_parent_arg(name, fallback, source):
    """Set args.<name> from the parent's value (or fallback) if not given; report overrides."""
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
inherit_parent_arg("max_seq_len", parent_context, meta)
if not 2 <= args.max_seq_len <= parent_context:
    parser.error(f"--max-seq-len must be between 2 and the parent model context "
                 f"({parent_context}); got {args.max_seq_len}")
pretrain_user_config = meta.get("user_config", {})
parent_batch_size = meta.get("total_batch_size", 524288) // meta.get("max_seq_len", 1024)
for name, fallback, source in [
    ("device_batch_size", 32,    meta),
    ("batch_size",        parent_batch_size, meta), # sequences per step
    ("embedding_lr",      0.3,   pretrain_user_config),
    ("unembedding_lr",    0.004, pretrain_user_config),
    ("matrix_lr",         0.02,  pretrain_user_config),
]:
    inherit_parent_arg(name, fallback, source)
user_config = vars(args).copy() # after the inheritance, so the saved meta records resolved values

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm-sft", name=args.run,
                                                             config=user_config)

orig_model = model
model = torch.compile(model, dynamic=False)
depth = model.config.n_layer
num_flops_per_token = model.estimate_flops()
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for one rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration, all ranks
total_batch_size = args.batch_size * args.max_seq_len # tokens per optimization step
assert args.batch_size % (args.device_batch_size * ddp_world_size) == 0, (
    f"--batch-size ({args.batch_size}) must be a multiple of --device-batch-size x GPUs "
    f"({args.device_batch_size} x {ddp_world_size})")
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = "
       f"{tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
token_bytes = get_token_bytes(device=device)

# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
# A fresh SFT optimizer uses zero Muon decay unless --weight-decay is set; a warm start keeps the
# parent's saved decay unless --weight-decay overrides it.
init_weight_decay = 0.0 if args.weight_decay is None else args.weight_decay
optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr,
                                  embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr,
                                  weight_decay=init_weight_decay)

# Warm-start loads both optimizer state and parameter-group settings from the parent. Keep the
# fresh SFT group LRs (and any explicit --weight-decay for Muon) instead of the parent's
# scheduled values, which the pretraining warmdown brought to ~0.
base_dir = get_base_dir()
if args.load_optimizer:
    optimizer_error = None
    optimizer_data = None
    try:
        optimizer_data = load_sft_optimizer_state(args.source, device, rank=ddp_rank,
                                                  model_tag=args.model_tag, step=args.model_step,
                                                  required=args.require_optimizer_state)
    except Exception as exc:
        if not args.require_optimizer_state:
            raise
        optimizer_error = exc
    if args.require_optimizer_state:
        check_rank_error(optimizer_error, "SFT optimizer warm-start failed")
    if optimizer_data is not None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
            if args.weight_decay is not None and group.get("kind") == "muon":
                group["weight_decay"] = args.weight_decay
        print0(f"Loaded optimizer state from pretrained checkpoint (source={args.source}; saved "
               "state and group settings loaded, SFT LRs restored)")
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

# SFT data mixture, and held-out conversations in the same source shares for the validation bpb
train_dataset, val_dataset, mixture_desc = build_sft_mixture(args.mixture, data_seed=args.data_seed)
assert len(train_dataset) >= ddp_world_size, \
    f"The SFT mixture has {len(train_dataset)} training rows, fewer than the {ddp_world_size} ranks"
print0(f"Training mixture: {len(train_dataset):,} rows: {mixture_desc}")
val_dataset, val_source_rows, no_holdout_rows = match_validation(train_dataset, val_dataset,
                                                                 world_size=ddp_world_size)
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

# DataLoader: emits inputs, targets of shape (device_batch_size, max_seq_len). The packing state
# carries the end of the data and the progress from the loader to the loop.
packing_state = SFTPackingState()
def build_loader(split, dataset):
    """Return the best-fit packing loader of this rank over dataset."""
    return sft_data_generator_bos_bestfit(
        split, dataset, tokenizer, seq_len=args.max_seq_len, microbatch=args.device_batch_size,
        rank=ddp_rank, world_size=ddp_world_size, accumulation=grad_accum_steps,
        num_iterations=args.num_iterations, device=device, state=packing_state)
progress = 0 # will go from 0 to 1 over the course of the epoch

# Learning rate schedule (linear warmup, constant, linear warmdown)
# Same shape as base_train but uses progress (0→1) instead of absolute step counts,
# because SFT doesn't always know num_iterations in advance (dataset-driven stopping).
def get_lr_multiplier(progress):
    """Return the LR multiplier at training progress in [0, 1]."""
    if progress < args.warmup_ratio:
        return (progress + 1e-8) / args.warmup_ratio
    elif progress <= 1.0 - args.warmdown_ratio:
        return 1.0
    else:
        decay = (progress - (1.0 - args.warmdown_ratio)) / args.warmdown_ratio
        return (1 - decay) * 1.0 + decay * args.final_lr_frac

# Momentum scheduler for Muon optimizer
def get_muon_momentum(it):
    """Return the Muon momentum at step it."""
    if args.muon_momentum_warmup_steps <= 0:
        return 0.95
    frac = min(it / args.muon_momentum_warmup_steps, 1.0)
    momentum = (1 - frac) * 0.85 + frac * 0.95
    return momentum

bos_id = tokenizer.get_bos_token_id()
doc_mask_fn = (lambda bx: build_sft_doc_mask_kwargs(bx, bos_id)) if args.doc_mask else None
if args.doc_mask:
    print0(f"Document isolation (--doc-mask) enabled (bos_id={bos_id})")

# -----------------------------------------------------------------------------
# Training loop
val_bpb = float("inf")
min_val_bpb = float("inf")
smooth_train_loss = 0 # EMA of training loss
ema_beta = 0.9 # EMA decay factor
total_training_time = 0 # total wall-clock time of training
step = 0
if exact_steps:
    # Each step reads its whole accumulation window up front (see scripts/data_v1_sft.py)
    train_loader = ExactSFTStream(
        train_dataset, tokenizer, seq_len=args.max_seq_len, microbatch=args.device_batch_size,
        rank=ddp_rank, world_size=ddp_world_size, accumulation=grad_accum_steps,
        num_iterations=args.num_iterations, device=device, state=packing_state)
else:
    train_loader = build_loader("train", train_dataset)
    x, y = next(train_loader) # prefetch the very first batch of data
while True:
    flops_so_far = num_flops_per_token * total_batch_size * step

    # With exact steps the run ends at --num-iterations. Otherwise the stop flag comes from the
    # prefetching loader and is rank-specific: synchronize it across ranks to avoid hangs.
    if exact_steps:
        packing_state.last_step = step == args.num_iterations
    elif ddp:
        last_step_tensor = torch.tensor(packing_state.last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        packing_state.last_step = bool(last_step_tensor.item())
    last_step = packing_state.last_step

    # once in a while: evaluate the val bpb (all ranks participate)
    if last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        if last_step:
            train_loader.close()
        model.eval()
        val_loader = build_loader("val", val_dataset)
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len
                                          * ddp_world_size)
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes, masked_targets=True,
                               doc_mask_fn=doc_mask_fn)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        min_val_bpb = min(min_val_bpb, val_bpb)
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # once in a while: score the model on the validation suite (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    if val_items and (last_step or (args.val_every > 0 and step > 0
                                    and step % args.val_every == 0)):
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

    # save checkpoint at the end of the run, or every save_every steps (all ranks participate so
    # each saves its optimizer shard)
    if last_step or (args.save_every > 0 and step > 0 and step % args.save_every == 0):
        output_dirname = args.output_tag or args.model_tag or f"d{depth}" # e.g. d12
        checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", output_dirname)
        save_error = None
        try:
            sft_fingerprints = fingerprints(mixture_sources(args.mixture), "sft")
            ledger = ledger_add_stage(ledger_from_meta({"compute_ledger": parent_ledger}), "sft",
                                      flops_so_far, run=args.run, model_tag=output_dirname,
                                      step=step, tokens=total_batch_size * step,
                                      mixture=args.mixture,
                                      parent=f"{args.source}:{args.model_tag}:{args.model_step}",
                                      data={"sft": sft_fingerprints})
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(),
                optimizer.state_dict(),
                {
                    "step": step,
                    "val_bpb": val_bpb, # loss at last step
                    "model_config": asdict(orig_model.config),
                    "user_config": user_config, # inputs to the training script
                    "max_seq_len": args.max_seq_len,
                    "device_batch_size": args.device_batch_size,
                    "batch_size": args.batch_size, # sequences per step
                    "total_batch_size": total_batch_size, # tokens per step
                    "compute_ledger": ledger, # cumulative training compute (incl. parents)
                },
                rank=ddp_rank,
            )
        except Exception as exc:
            if not exact_steps:
                raise
            save_error = exc
        if exact_steps:
            # A rank that failed to save must stop the other ranks too
            check_rank_error(save_error, "SFT checkpoint save failed")

    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    synchronize()
    t0 = time.perf_counter()
    if exact_steps:
        load_error = None
        try:
            exact_batches = train_loader.read_update(step)
        except Exception as exc:
            load_error = exc
        check_rank_error(load_error, "SFT batches of this step unavailable")
    for micro_step in range(grad_accum_steps):
        if exact_steps:
            x, y = exact_batches[micro_step]
        if args.doc_mask:
            loss = model(x, y, **build_sft_doc_mask_kwargs(x, bos_id))
        else:
            loss = model(x, y)
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if not exact_steps:
            x, y = next(train_loader) # prefetch the next batch while the GPU is busy
        # only increase progress monotonically (the loader prefetches, so clamp at 1)
        progress = min(max(progress, packing_state.approx_progress), 1.0)
    if exact_steps:
        del exact_batches
    # step the optimizer
    # With exact steps the LR schedule reads the middle of each step, (step + 0.5) / num_iterations,
    # so the first and last steps get a nonzero LR even with a full warmup and warmdown to zero.
    lr_progress = (step + 0.5) / args.num_iterations if exact_steps else progress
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
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.perf_counter()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # State
    step += 1

    # logging
    train_loss_f = train_loss.item()
    if not math.isfinite(train_loss_f):
        raise RuntimeError(f"Non-finite training loss at step {step}: check the data (e.g. batches "
                           "without any supervised token) and the learning rates")
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the loss
    # debias the EMA: step was already incremented, so step updates have been averaged
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**step)
    pct_done = 100 * progress
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | "
           f"lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | "
           f"epoch: {packing_state.current_epoch} | total time: {total_training_time/60:.2f}m")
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

# print a few more stats
run_flops = num_flops_per_token * total_batch_size * step
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")
print0(f"Training FLOPs of this run: {run_flops:.3e} | cumulative incl. parents: "
       f"{parent_ledger['train_flops'] + run_flops:.3e}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
