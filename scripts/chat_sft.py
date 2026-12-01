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

import gc
import math
import argparse
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
import wandb
import torch
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_model, load_optimizer_state
from nanochat.gpt import GPT
from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from nanochat.loss_eval import evaluate_bpb
import torch.distributed as dist
from nanochat.flash_attention import HAS_FA3
from nanochat.compute import ledger_from_meta, ledger_add_stage, TOTAL_BUDGET_FLOPS
from nanochat.inference import MeteredLM, load_solver_class
from scripts.evaluate import run_suite, summarize
from scripts.diagnostics.telemetry import add_training_arguments, open_training_telemetry
from scripts.mini_views import add_view_arguments, build_sft_view, view_for_args
from scripts.sft_validation import match_validation
from tasks.eval_suite import load_suite, format_summary
from tasks.registry import build_sft_mixture, mixture_sources
from nanochat.datapipe import fingerprints
import random
from dataclasses import asdict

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
# Training horizon
parser.add_argument("--num-iterations", type=int, default=-1, help="requested step cap (-1 = mixture-driven stop; prefetch can stop accumulation-one runs a step early)")
# Batch sizes (default: inherit from pretrained checkpoint)
parser.add_argument("--max-seq-len", type=int, default=None, help="SFT sequence length (2 to the parent model context; default: inherit from parent)")
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain)")
parser.add_argument("--batch-size", type=int, default=None, help="sequences per optimization step, each of --max-seq-len tokens (default: inherit from pretrain)")
# Optimization (default: inherit from pretrained checkpoint)
parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)")
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
# Evaluation and checkpointing
parser.add_argument("--eval-every", type=int, default=200, help="evaluate internal validation BPB every N steps (nonpositive = terminal only)")
parser.add_argument("--eval-tokens", type=int, default=10*524288, help="packed positions per validation BPB pass, rounded down to a whole distributed microbatch")
parser.add_argument("--val-every", type=int, default=0, help="score on the validation suite every N steps (0 = only at the end, -1 = never)")
parser.add_argument("--val-max-problems", type=int, default=400, help="greedy validation suite subset size (fixed seed; nonpositive = use all)")
parser.add_argument("--val-suite", type=str, default="data/val", help="validation suite directory")
parser.add_argument("--save-every", type=int, default=-1, help="save a checkpoint every N steps (-1 = only at the end)")
# Data mixture
parser.add_argument("--mixture", type=str, default="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1", help="SFT mixture over built SFT sources, see tasks/registry.py")
add_view_arguments(parser)
add_training_arguments(parser)
args = parser.parse_args()
user_config = vars(args).copy()
train_view = view_for_args(args, kind="sft", mixture=args.mixture)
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

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm-sft", name=args.run, config=user_config)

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
# Fresh SFT uses zero Muon decay; warm-start can carry the parent's saved decay.
optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr, embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr, weight_decay=0.0)

# Warm-start loads both optimizer state and parameter-group settings from the parent.
# Keep the fresh SFT group LRs instead of the parent's scheduled LRs.
base_dir = get_base_dir()
if args.load_optimizer:
    optimizer_data = load_optimizer_state(args.source, device, rank=ddp_rank, model_tag=args.model_tag, step=args.model_step)
    if optimizer_data is not None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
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

# SFT data mixture and DataLoader
if train_view is None:
    train_dataset, val_dataset, mixture_desc = build_sft_mixture(args.mixture)
else:
    train_dataset, val_dataset, mixture_desc = build_sft_view(train_view)
    if len(train_dataset) < ddp_world_size:
        raise ValueError("Viewed SFT train must have at least one row per rank")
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

# Momentum scheduler for Muon optimizer
def get_muon_momentum(it):
    frac = min(it / 300, 1)
    momentum = (1 - frac) * 0.85 + frac * 0.95
    return momentum

# -----------------------------------------------------------------------------
# Training loop
min_val_bpb = float("inf")
smooth_train_loss = 0 # EMA of training loss
ema_beta = 0.9 # EMA decay factor
total_training_time = 0 # total wall-clock time of training
step = 0
telemetry = open_training_telemetry(
    args, stage="sft", start_index=step, optimizer=optimizer, model=orig_model, device=device,
    rank=ddp_rank, world_size=ddp_world_size, dtype=COMPUTE_DTYPE,
    checkpoint_tag=args.output_tag or args.model_tag or f"d{depth}",
    loss_contract="cross_entropy_ignore_minus_one" if type(orig_model) is GPT else None,
)
consumed = None
if args.consumed_receipts is not None:
    from scripts.diagnostics.exposure import open_consumed_writer

    consumed = open_consumed_writer(args, stage="sft", rank=ddp_rank, world_size=ddp_world_size,
                                    accumulation=grad_accum_steps, start_step=step, resolved_mixture=args.mixture,
                                    train_view=train_view)
train_loader = build_loader("train", train_dataset,
                            consumed.stage_batch if consumed is not None and train_view is not None else None)
x, y = next(train_loader)  # initial native prefetch
while True:
    flops_so_far = num_flops_per_token * total_batch_size * step
    measured = telemetry is not None and telemetry.begin(step)

    # The stop flag includes the prefetched batch. This can undershoot an
    # explicit cap by one update at accumulation 1, or finish an accumulation
    # window after nominal roster exhaustion. The runner requires accumulation
    # >= 2 and the exact saved endpoint. Changing this boundary or the LR
    # progress below requires requalifying emitted and consumed exposure.

    # Synchronize last_step across all ranks to avoid hangs in the distributed setting
    if ddp:
        if measured:
            telemetry.phase_start("stop_flag_reduce_host")
        last_step_tensor = torch.tensor(packing_state.last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        packing_state.last_step = bool(last_step_tensor.item())
        if measured:
            telemetry.phase_end("stop_flag_reduce_host")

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
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes, masked_targets=True)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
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
            ledger = ledger_add_stage(ledger_from_meta({"compute_ledger": parent_ledger}), "sft", flops_so_far,
                                      run=args.run, model_tag=output_dirname, step=step, tokens=total_batch_size * step,
                                      mixture=args.mixture, parent=f"{args.source}:{args.model_tag}:{args.model_step}",
                                      data={"sft": fingerprints(mixture_sources(args.mixture), "sft")})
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
                    "compute_ledger": ledger, # cumulative training compute of this checkpoint (incl. parents)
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

    if packing_state.last_step:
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
        x, y = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
        if measured:
            telemetry.phase_end("input_prefetch_host")
        progress = min(max(progress, packing_state.approx_progress), 1.0) # only increase progress monotonically (the loader prefetches, so clamp at 1)
    # step the optimizer
    if measured:
        telemetry.phase_start("optimizer_host", event=True)
    lrm = get_lr_multiplier(progress)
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
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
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
