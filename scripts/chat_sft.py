"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.chat_sft --model-tag d12

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --model-tag d12 --device-batch-size=16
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
from nanochat.datapipe import fingerprints
from nanochat.flash_attention import HAS_FA3
from nanochat.gpt import GPT, SortedMoESwiGLU, build_sft_doc_mask_kwargs
from nanochat.inference import MeteredLM, load_solver_class
from nanochat.loss_eval import evaluate_bpb
from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from nanochat.tokenizer import get_token_bytes
from scripts.data_v1_sft import ExactSFTStream, load_sft_optimizer_state
from scripts.diagnostics.telemetry import (
    add_training_arguments,
    open_training_telemetry,
)
from scripts.evaluate import run_suite, summarize
from scripts.sft_validation import match_validation
from tasks.eval_suite import format_summary, load_suite
from tasks.registry import DEFAULT_SFT_DATA_SEED, build_sft_mixture, mixture_sources


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `scripts.chat_sft`."""
    parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--source", type=str, default="base", help="where to load the model from: base|sft")
    parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
    parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
    parser.add_argument("--output-tag", type=str, default=None, help="tag of the output checkpoint directory (default: same as --model-tag)")
    parser.add_argument("--load-optimizer", type=int, default=1, help="load parent optimizer state (0=no, 1=yes)")
    parser.add_argument("--require-optimizer-state", action="store_true", default=argparse.SUPPRESS, help="fail if any parent optimizer shard is missing")
    parser.add_argument("--num-iterations", type=int, default=-1, help="requested step cap (-1 = mixture-driven stop)")
    parser.add_argument("--require-exact-steps", action="store_true", default=argparse.SUPPRESS, help="fail before terminal save if SFT stream runs out early")
    parser.add_argument("--max-seq-len", type=int, default=None, help="SFT sequence length (default: inherit from parent)")
    parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from parent)")
    parser.add_argument("--batch-size", type=int, default=None, help="sequences per optimization step (default: inherit from parent)")
    parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam)")
    parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam)")
    parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon)")
    parser.add_argument("--weight-decay", type=float, default=None, help="explicit Muon weight decay override")
    parser.add_argument("--muon-momentum-warmup-steps", type=int, default=300, help="steps to ramp Muon momentum from 0.85 to 0.95 (<=0 holds 0.95)")
    parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
    parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
    parser.add_argument("--freeze-moe-router", action="store_true", default=False, help="freeze MoE router weights and expert_bias during SFT")
    parser.add_argument("--doc-mask", action="store_true", default=False, help="isolate packed SFT conversations via block-diagonal doc mask + RoPE reset")
    parser.add_argument("--swa-last-k", type=int, default=0, help="number of warmdown SWA snapshots to average in CPU fp32 at terminal step (0 disables)")
    parser.add_argument("--swa-start-frac", type=float, default=0.75, help="fraction of --num-iterations at which warmdown SWA begins")
    parser.add_argument("--swa-save-live", action="store_true", default=False, help="also save live terminal weights to sibling <output_tag>_live directory")
    parser.add_argument("--eval-every", type=int, default=200, help="evaluate internal validation BPB every N steps (nonpositive = terminal only)")
    parser.add_argument("--eval-tokens", type=int, default=10 * 524288, help="packed positions per validation BPB pass")
    parser.add_argument("--val-every", type=int, default=0, help="score on the validation suite every N steps (0 = only at end, -1 = never)")
    parser.add_argument("--val-max-problems", type=int, default=400, help="greedy validation suite subset size (nonpositive = use all)")
    parser.add_argument("--val-suite", type=str, default="data/val", help="validation suite directory")
    parser.add_argument("--save-every", type=int, default=-1, help="save a checkpoint every N steps (-1 = only at end)")
    parser.add_argument("--mixture", type=str, default="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1", help="SFT mixture over built SFT sources")
    parser.add_argument("--seed", type=int, default=None, help="backward-compatible alias for --data-seed")
    parser.add_argument(
        "--data-seed",
        type=int,
        default=argparse.SUPPRESS,
        help=f"training row selection and shuffle seed (default: legacy order, seed {DEFAULT_SFT_DATA_SEED})",
    )
    add_training_arguments(parser)
    return parser


def validate_args(args: argparse.Namespace) -> tuple[int | None, bool, bool]:
    """Validate SFT startup options and return `(data_seed, exact_steps, optimizer_required)`."""
    optimizer_required = getattr(args, "require_optimizer_state", False)
    if optimizer_required and args.load_optimizer != 1:
        raise ValueError("--require-optimizer-state requires --load-optimizer=1")
    has_data_seed = hasattr(args, "data_seed")
    data_seed = getattr(args, "data_seed", None)
    seed_alias = getattr(args, "seed", None)
    if seed_alias is not None:
        if has_data_seed and data_seed != seed_alias:
            raise ValueError(f"--seed ({seed_alias}) conflicts with --data-seed ({data_seed})")
        data_seed = seed_alias
    if args.weight_decay is not None and (not math.isfinite(args.weight_decay) or args.weight_decay < 0.0):
        raise ValueError(f"--weight-decay must be finite and >= 0 (got {args.weight_decay})")
    if args.swa_last_k < 0:
        raise ValueError(f"--swa-last-k must be >= 0 (got {args.swa_last_k})")
    if not math.isfinite(args.swa_start_frac) or not (0.0 <= args.swa_start_frac <= 1.0):
        raise ValueError(f"--swa-start-frac must be in [0.0, 1.0] (got {args.swa_start_frac})")
    if args.swa_last_k > 0 and args.num_iterations <= 0:
        raise ValueError("--swa-last-k > 0 requires a positive --num-iterations")
    exact_steps = getattr(args, "require_exact_steps", False)
    if exact_steps and args.num_iterations <= 0:
        raise ValueError("--require-exact-steps requires a positive --num-iterations")
    return data_seed, exact_steps, optimizer_required


def _compute_swa_snapshot_steps(num_iterations: int, swa_last_k: int, swa_start_frac: float) -> tuple[int, ...]:
    """Compute sorted 1-based step indices at which to accumulate warmdown SWA snapshots."""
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


def _save_sft_checkpoint(
    args,
    *,
    base_dir: str,
    depth: int,
    step: int,
    flops_so_far: float,
    total_batch_size: int,
    val_bpb: float,
    orig_model,
    optimizer,
    user_config: dict,
    parent_ledger: dict,
    last_step: bool,
    swa_count: int,
    swa_recorded_steps: list[int],
    live_state_dict: dict | None,
    ddp_rank: int,
    master_process: bool,
) -> None:
    """Write SFT checkpoint weights, optimizer shard, compute ledger, and optional live SWA copy."""
    output_dirname = args.output_tag or args.model_tag or f"d{depth}"
    checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", output_dirname)
    sft_fingerprints = fingerprints(mixture_sources(args.mixture), "sft")
    ledger = ledger_add_stage(
        ledger_from_meta({"compute_ledger": parent_ledger}),
        "sft",
        flops_so_far,
        run=args.run,
        model_tag=output_dirname,
        step=step,
        tokens=total_batch_size * step,
        mixture=args.mixture,
        parent=f"{args.source}:{args.model_tag}:{args.model_step}",
        data={"sft": sft_fingerprints},
    )
    meta_payload = {
        "step": step,
        "val_bpb": val_bpb,
        "model_config": asdict(orig_model.config),
        "user_config": user_config,
        "max_seq_len": args.max_seq_len,
        "device_batch_size": args.device_batch_size,
        "batch_size": args.batch_size,
        "total_batch_size": total_batch_size,
        "compute_ledger": ledger,
    }
    if last_step and swa_count > 0:
        meta_payload["swa_snapshots"] = {"count": swa_count, "steps": list(swa_recorded_steps)}
    if last_step and swa_count > 0 and args.swa_save_live and master_process and live_state_dict is not None:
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
        save_checkpoint(live_checkpoint_dir, step, live_state_dict, None, live_meta, rank=0)
    save_checkpoint(checkpoint_dir, step, orig_model.state_dict(), optimizer.state_dict(), meta_payload, rank=ddp_rank)


def _check_rank_error(error, context: str, *, ddp: bool, device, ddp_world_size: int) -> None:
    """Propagate any single-rank exception cleanly across all DDP ranks."""
    if not ddp:
        if error is not None:
            raise error
        return
    failed = torch.tensor(error is not None, dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        errors = [None] * ddp_world_size
        dist.all_gather_object(errors, None if error is None else f"{type(error).__name__}: {error}")
        detail = "; ".join(f"rank {r}: {msg}" for r, msg in enumerate(errors) if msg is not None)
        raise RuntimeError(f"{context}: {detail}")


def _inherit_parent_hyperparams(args, model, meta: dict, parser) -> None:
    """Resolve unspecified SFT sequence length, batch sizes, and LRs from parent checkpoint metadata."""
    def _inherit_parent_arg(name: str, fallback, source: dict) -> None:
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
        ("device_batch_size", 32, meta),
        ("batch_size", meta.get("total_batch_size", 524288) // meta.get("max_seq_len", 1024), meta),
        ("embedding_lr", 0.3, pretrain_user_config),
        ("unembedding_lr", 0.004, pretrain_user_config),
        ("matrix_lr", 0.02, pretrain_user_config),
    ]:
        _inherit_parent_arg(name, fallback, source)


def _setup_sft_optimizer(
    args,
    *,
    model,
    orig_model,
    device,
    ddp: bool,
    ddp_rank: int,
    ddp_world_size: int,
    optimizer_required: bool,
):
    """Build the SFT optimizer, optionally warm-start from parent state, and configure GradScaler/router freeze."""
    init_weight_decay = 0.0 if args.weight_decay is None else args.weight_decay
    optimizer = model.setup_optimizer(
        unembedding_lr=args.unembedding_lr,
        embedding_lr=args.embedding_lr,
        matrix_lr=args.matrix_lr,
        weight_decay=init_weight_decay,
    )
    if args.load_optimizer:
        optimizer_error = None
        optimizer_data = None
        try:
            optimizer_data = load_sft_optimizer_state(
                args.source, device, rank=ddp_rank, model_tag=args.model_tag, step=args.model_step, required=optimizer_required,
            )
        except Exception as exc:
            if not optimizer_required:
                raise
            optimizer_error = exc
        if optimizer_required:
            _check_rank_error(optimizer_error, "SFT optimizer warm-start failed", ddp=ddp, device=device, ddp_world_size=ddp_world_size)
        if optimizer_data is not None:
            base_lrs = [group["lr"] for group in optimizer.param_groups]
            optimizer.load_state_dict(optimizer_data)
            del optimizer_data
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr
                if args.weight_decay is not None and group.get("kind") == "muon":
                    group["weight_decay"] = args.weight_decay
            print0(f"Loaded optimizer state from pretrained checkpoint (source={args.source}; saved state and group settings loaded, SFT LRs restored)")
        else:
            print0("WARNING: optimizer checkpoint not found, starting with fresh optimizer")

    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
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
                group["lr"] = group["initial_lr"] = group["weight_decay"] = 0.0
    return optimizer, scaler


def _apply_swa_average(
    orig_model,
    swa_accum: dict[str, torch.Tensor],
    swa_count: int,
    swa_recorded_steps: list[int],
    *,
    swa_save_live: bool,
    master_process: bool,
) -> dict[str, torch.Tensor] | None:
    """Copy the accumulated CPU fp32 SWA weight average into `orig_model` and return optional live weights."""
    live_state_dict = None
    if swa_save_live and master_process:
        live_state_dict = {k: v.detach().cpu().clone() for k, v in orig_model.state_dict().items()}
    with torch.no_grad():
        for key, tensor in orig_model.state_dict().items():
            if key in swa_accum:
                if tensor.is_floating_point():
                    tensor.copy_((swa_accum[key] / swa_count).to(device=tensor.device, dtype=tensor.dtype))
                else:
                    tensor.copy_(swa_accum[key].to(device=tensor.device, dtype=tensor.dtype))
    swa_accum.clear()
    print0(f"Applied warmdown SWA average over {swa_count} snapshots: steps={swa_recorded_steps}")
    return live_state_dict


def _accumulate_swa_snapshot(
    orig_model,
    swa_accum: dict[str, torch.Tensor],
    *,
    step: int,
    swa_count: int,
    swa_recorded_steps: list[int],
    total_snapshots: int,
) -> int:
    """Add the current `orig_model` state into the CPU fp32 SWA accumulator."""
    with torch.no_grad():
        for key, val in orig_model.state_dict().items():
            if val.is_floating_point():
                snap = val.detach().to(device="cpu", dtype=torch.float32)
                swa_accum[key] = snap.clone() if key not in swa_accum else swa_accum[key].add_(snap)
            else:
                swa_accum[key] = val.detach().to(device="cpu").clone()
    swa_count += 1
    swa_recorded_steps.append(step)
    print0(f"SWA snapshot {swa_count}/{total_snapshots} accumulated at step {step}")
    return swa_count


def _run_sft_validations(
    args,
    *,
    step: int,
    last_step: bool,
    flops_so_far: float,
    total_training_time: float,
    model,
    orig_model,
    tokenizer,
    train_loader,
    build_loader,
    val_dataset,
    token_bytes,
    doc_mask_fn,
    ddp_world_size: int,
    val_items,
    greedy_solver_cls,
    wandb_run,
    telemetry,
    measured: bool,
    val_bpb: float,
    min_val_bpb: float,
) -> tuple[float, float]:
    """Run scheduled SFT validation BPB and greedy suite checks, closing `train_loader` on `last_step`."""
    if last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        if last_step:
            train_loader.close()
        if measured:
            telemetry.phase_start("validation_bpb_host")
        model.eval()
        val_loader = build_loader("val", val_dataset)
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes, masked_targets=True, doc_mask_fn=doc_mask_fn)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        min_val_bpb = min(min_val_bpb, val_bpb)
        wandb_run.log({"step": step, "total_training_flops": flops_so_far, "total_training_time": total_training_time, "val/bpb": val_bpb})
        model.train()
        if measured:
            telemetry.phase_end("validation_bpb_host")

    if val_items and greedy_solver_cls is not None and (last_step or (args.val_every > 0 and step > 0 and step % args.val_every == 0)):
        if measured:
            telemetry.phase_start("validation_suite_host")
        model.eval()
        lms = {"policy": MeteredLM(orig_model, tokenizer)}
        solver = greedy_solver_cls(lms, {"num_samples": 1, "temperature": 0.0, "max_new_tokens": 512})
        with torch.inference_mode():
            val_summary = summarize(run_suite(lms, solver, val_items))
        print0(f"Step {step:05d} | validation suite:\n{format_summary(val_summary)}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "val/score": val_summary["final_score"],
            **{f"val/{fam}": acc for fam, acc in val_summary["families"].items()},
            **{f"val/{name}": sub["accuracy"] for name, sub in val_summary["subsets"].items()},
        })
        model.train()
        if measured:
            telemetry.phase_end("validation_suite_host")
    return val_bpb, min_val_bpb


def _run_sft_step(
    args,
    *,
    step: int,
    exact_steps: bool,
    model,
    orig_model,
    optimizer,
    scaler,
    train_loader,
    x,
    y,
    packing_state: SFTPackingState,
    progress: float,
    grad_accum_steps: int,
    bos_id: int,
    get_lr_multiplier,
    get_muon_momentum,
    synchronize,
    telemetry,
    measured: bool,
    ddp: bool,
    device,
    ddp_world_size: int,
):
    """Execute one SFT optimizer update and return `(x, y, progress, lrm, dt, train_loss)`."""
    if measured:
        telemetry.phase_start("pre_step_synchronize_host")
    synchronize()
    if measured:
        telemetry.phase_end("pre_step_synchronize_host")
    t0 = time.perf_counter()
    exact_batches = []
    if exact_steps:
        if measured:
            telemetry.phase_start("input_prefetch_host")
        load_error = None
        try:
            exact_batches = train_loader.read_update(step)
        except Exception as exc:  # noqa: BLE001
            load_error = exc
        _check_rank_error(load_error, "SFT paid update unavailable", ddp=ddp, device=device, ddp_world_size=ddp_world_size)
        if measured:
            telemetry.phase_end("input_prefetch_host")

    for micro_step in range(grad_accum_steps):
        if exact_steps:
            x, y = exact_batches[micro_step]
        if measured:
            telemetry.phase_start("forward_backward_host", event=True)
        loss = model(x, y, **build_sft_doc_mask_kwargs(x, bos_id)) if args.doc_mask else model(x, y)
        train_loss = loss.detach()
        loss = loss / grad_accum_steps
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
            x, y = next(train_loader)
            if measured:
                telemetry.phase_end("input_prefetch_host")
        progress = min(max(progress, packing_state.approx_progress), 1.0)
    if exact_steps:
        del exact_batches

    if measured:
        telemetry.phase_start("optimizer_host", event=True)
    # Preserve Stage C midpoint LR schedule `(step + 0.5) / num_iterations` when exact_steps is enabled.
    lr_progress = (step + 0.5) / args.num_iterations if exact_steps else progress
    lrm = get_lr_multiplier(lr_progress)
    muon_mom = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = muon_mom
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
    if not args.freeze_moe_router:
        orig_model.update_moe_bias()
    if measured:
        telemetry.phase_end("optimizer_host", event=True)
        telemetry.phase_start("end_step_synchronize_host")
    model.zero_grad(set_to_none=True)
    synchronize()
    dt = time.perf_counter() - t0
    if measured:
        telemetry.phase_end("end_step_synchronize_host")
    return x, y, progress, lrm, dt, train_loss


def main(argv: list[str] | None = None) -> None:
    """Run supervised fine-tuning (SFT) end-to-end."""
    gc_was_enabled = gc.isenabled()
    try:
        _main_impl(argv)
    finally:
        if gc_was_enabled:
            gc.unfreeze()
            gc.enable()


def _main_impl(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    startup_error = None
    data_seed, exact_steps, optimizer_required = None, False, False
    try:
        data_seed, exact_steps, optimizer_required = validate_args(args)
    except Exception as exc:
        if not is_ddp_requested():
            if isinstance(exc, (OSError, ValueError)):
                parser.error(str(exc))
            raise
        startup_error = exc

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, _ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    _check_rank_error(startup_error, "SFT startup failed", ddp=ddp, device=device, ddp_world_size=ddp_world_size)

    master_process = ddp_rank == 0
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
    synchronize = torch.cuda.synchronize if device_type == "cuda" else (lambda: None)
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else (lambda: 0)
    if device_type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_peak_flops = get_peak_flops(gpu_name)
        print0(f"GPU: {gpu_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
    else:
        gpu_peak_flops = float("inf")
    if not HAS_FA3:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback. Training will be less efficient.")

    model, tokenizer, meta = load_model(args.source, device, phase="train", model_tag=args.model_tag, step=args.model_step)
    if args.load_optimizer and args.source == "base" and meta.get("matrix_optimizer") == "adamw":
        parser.error("cannot warm-start SFT from an AdamW pretraining optimizer; pass --load-optimizer 0 to start a fresh SFT optimizer")
    parent_ledger = ledger_from_meta(meta)
    print0(f"Parent checkpoint training compute: {parent_ledger['train_flops']:.3e} FLOPs ({100 * parent_ledger['train_flops'] / TOTAL_BUDGET_FLOPS:.1f}% of budget)")

    _inherit_parent_hyperparams(args, model, meta, parser)

    # Refresh user_config AFTER _inherit_parent_hyperparams so saved meta records resolved values.
    user_config = vars(args).copy()
    user_config.pop("swa_save_live", None)

    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm-sft", name=args.run, config=user_config)

    orig_model = model
    model = torch.compile(model, dynamic=False)
    depth = model.config.n_layer
    num_flops_per_token = model.estimate_flops()
    tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    total_batch_size = args.batch_size * args.max_seq_len
    assert args.batch_size % (args.device_batch_size * ddp_world_size) == 0, (
        f"--batch-size ({args.batch_size}) must be a multiple of --device-batch-size x GPUs ({args.device_batch_size} x {ddp_world_size})"
    )
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
    token_bytes = get_token_bytes(device=device)
    base_dir = get_base_dir()

    optimizer, scaler = _setup_sft_optimizer(
        args,
        model=model,
        orig_model=orig_model,
        device=device,
        ddp=ddp,
        ddp_rank=ddp_rank,
        ddp_world_size=ddp_world_size,
        optimizer_required=optimizer_required,
    )

    train_dataset, val_dataset, mixture_desc = build_sft_mixture(args.mixture, data_seed=data_seed)
    if len(train_dataset) < ddp_world_size:
        raise ValueError("Native SFT train must have at least one row per rank")
    print0(f"Training mixture: {len(train_dataset):,} rows: {mixture_desc}")
    val_dataset, val_source_rows, no_holdout_rows = match_validation(train_dataset, val_dataset, world_size=ddp_world_size)
    if val_source_rows:
        print0(f"Internal validation for BPB (training-row shares): {val_source_rows}; {no_holdout_rows:,} training rows without holdout")
    else:
        print0(f"No internal holdout; BPB is a training-set proxy ({len(val_dataset):,} rows)")

    val_items = []
    greedy_solver_cls = None
    if args.val_every != -1:
        val_items = load_suite(args.val_suite)
        if 0 < args.val_max_problems < len(val_items):
            val_items = random.Random(0).sample(val_items, args.val_max_problems)
        if val_items:
            greedy_solver_cls = load_solver_class("solvers/default.py")

    packing_state = SFTPackingState()

    def build_loader(split: str, dataset):
        return sft_data_generator_bos_bestfit(
            split,
            dataset,
            tokenizer,
            seq_len=args.max_seq_len,
            microbatch=args.device_batch_size,
            rank=ddp_rank,
            world_size=ddp_world_size,
            accumulation=grad_accum_steps,
            num_iterations=args.num_iterations,
            device=device,
            state=packing_state,
        )

    def get_lr_multiplier(progress: float) -> float:
        if progress < args.warmup_ratio:
            return (progress + 1e-8) / args.warmup_ratio
        if progress <= 1.0 - args.warmdown_ratio:
            return 1.0
        decay = (progress - (1.0 - args.warmdown_ratio)) / args.warmdown_ratio
        return (1 - decay) * 1.0 + decay * args.final_lr_frac

    def get_muon_momentum(it: int) -> float:
        if args.muon_momentum_warmup_steps <= 0:
            return 0.95
        frac = min(it / args.muon_momentum_warmup_steps, 1.0)
        return (1 - frac) * 0.85 + frac * 0.95

    bos_id = tokenizer.get_bos_token_id()
    doc_mask_fn = (lambda bx: build_sft_doc_mask_kwargs(bx, bos_id)) if args.doc_mask else None
    if args.doc_mask:
        print0(f"Document isolation (--doc-mask) enabled (bos_id={bos_id})")

    swa_snapshot_steps = _compute_swa_snapshot_steps(args.num_iterations, args.swa_last_k, args.swa_start_frac)
    swa_snapshot_set = frozenset(swa_snapshot_steps)
    swa_accum: dict[str, torch.Tensor] = {}
    swa_count = 0
    swa_recorded_steps: list[int] = []
    live_state_dict = None
    if swa_snapshot_steps:
        print0(f"Warmdown SWA enabled: {len(swa_snapshot_steps)} snapshots at steps {list(swa_snapshot_steps)} (CPU fp32)")

    val_bpb = min_val_bpb = float("inf")
    smooth_train_loss = total_training_time = progress = 0.0
    ema_beta = 0.9
    step = 0
    telemetry = open_training_telemetry(
        args,
        stage="sft",
        start_index=step,
        optimizer=optimizer,
        model=orig_model,
        device=device,
        rank=ddp_rank,
        world_size=ddp_world_size,
        dtype=COMPUTE_DTYPE,
        checkpoint_tag=args.output_tag or args.model_tag or f"d{depth}",
        loss_contract="cross_entropy_ignore_minus_one" if type(orig_model) is GPT else None,
    )
    x = y = None
    if exact_steps:
        train_loader = ExactSFTStream(
            train_dataset,
            tokenizer,
            seq_len=args.max_seq_len,
            microbatch=args.device_batch_size,
            rank=ddp_rank,
            world_size=ddp_world_size,
            accumulation=grad_accum_steps,
            num_iterations=args.num_iterations,
            device=device,
            state=packing_state,
        )
    else:
        train_loader = build_loader("train", train_dataset)
        x, y = next(train_loader)

    while True:
        flops_so_far = num_flops_per_token * total_batch_size * step
        measured = telemetry is not None and telemetry.begin(step)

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

        if packing_state.last_step and swa_count > 0:
            live_state_dict = _apply_swa_average(
                orig_model,
                swa_accum,
                swa_count,
                swa_recorded_steps,
                swa_save_live=args.swa_save_live,
                master_process=master_process,
            )

        val_bpb, min_val_bpb = _run_sft_validations(
            args,
            step=step,
            last_step=packing_state.last_step,
            flops_so_far=flops_so_far,
            total_training_time=total_training_time,
            model=model,
            orig_model=orig_model,
            tokenizer=tokenizer,
            train_loader=train_loader,
            build_loader=build_loader,
            val_dataset=val_dataset,
            token_bytes=token_bytes,
            doc_mask_fn=doc_mask_fn,
            ddp_world_size=ddp_world_size,
            val_items=val_items,
            greedy_solver_cls=greedy_solver_cls,
            wandb_run=wandb_run,
            telemetry=telemetry,
            measured=measured,
            val_bpb=val_bpb,
            min_val_bpb=min_val_bpb,
        )

        if packing_state.last_step or (args.save_every > 0 and step > 0 and step % args.save_every == 0):
            if measured:
                telemetry.phase_start("checkpoint_host")
            save_error = None
            try:
                _save_sft_checkpoint(
                    args,
                    base_dir=base_dir,
                    depth=depth,
                    step=step,
                    flops_so_far=flops_so_far,
                    total_batch_size=total_batch_size,
                    val_bpb=val_bpb,
                    orig_model=orig_model,
                    optimizer=optimizer,
                    user_config=user_config,
                    parent_ledger=parent_ledger,
                    last_step=packing_state.last_step,
                    swa_count=swa_count,
                    swa_recorded_steps=swa_recorded_steps,
                    live_state_dict=live_state_dict,
                    ddp_rank=ddp_rank,
                    master_process=master_process,
                )
                live_state_dict = None
            except Exception as exc:
                if not exact_steps:
                    raise
                save_error = exc
            if measured:
                telemetry.phase_end("checkpoint_host")
            if exact_steps:
                _check_rank_error(save_error, "SFT checkpoint save failed", ddp=ddp, device=device, ddp_world_size=ddp_world_size)

        if packing_state.last_step:
            if measured:
                telemetry.finish_terminal()
            break

        x, y, progress, lrm, dt, train_loss = _run_sft_step(
            args,
            step=step,
            exact_steps=exact_steps,
            model=model,
            orig_model=orig_model,
            optimizer=optimizer,
            scaler=scaler,
            train_loader=train_loader,
            x=x,
            y=y,
            packing_state=packing_state,
            progress=progress,
            grad_accum_steps=grad_accum_steps,
            bos_id=bos_id,
            get_lr_multiplier=get_lr_multiplier,
            get_muon_momentum=get_muon_momentum,
            synchronize=synchronize,
            telemetry=telemetry,
            measured=measured,
            ddp=ddp,
            device=device,
            ddp_world_size=ddp_world_size,
        )

        step += 1
        if swa_snapshot_set and step in swa_snapshot_set:
            swa_count = _accumulate_swa_snapshot(
                orig_model,
                swa_accum,
                step=step,
                swa_count=swa_count,
                swa_recorded_steps=swa_recorded_steps,
                total_snapshots=len(swa_snapshot_steps),
            )

        train_loss_f = train_loss.item()
        if measured:
            telemetry.finish(
                step_seconds=dt,
                charged_positions=total_batch_size,
                accumulation=grad_accum_steps,
                scaler_enabled=scaler is not None,
                last_microbatch_loss=train_loss_f,
                lr_multiplier=lrm,
            )
        if not math.isfinite(train_loss_f):
            raise RuntimeError(f"Non-finite training loss at step {step}: check data and learning rates")
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**step)
        tok_per_sec = int(total_batch_size / dt)
        mfu = 100 * (num_flops_per_token * total_batch_size / dt) / (gpu_peak_flops * ddp_world_size)
        if step > 10:
            total_training_time += dt
        print0(
            f"step {step:05d} ({100 * progress:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | "
            f"dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | "
            f"epoch: {packing_state.current_epoch} | total time: {total_training_time / 60:.2f}m"
        )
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

        if step == 1:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif step % 5000 == 0:
            gc.collect()

    if telemetry is not None:
        telemetry.close()
    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
    print0(f"Total training time: {total_training_time / 60:.2f}m")
    print0(f"Minimum validation bpb: {min_val_bpb:.4f}")
    print0(f"Training FLOPs of this run: {num_flops_per_token * total_batch_size * step:.3e} | cumulative incl. parents: {parent_ledger['train_flops'] + num_flops_per_token * total_batch_size * step:.3e}")
    wandb_run.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
