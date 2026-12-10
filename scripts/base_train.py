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

Documents longer than a row are cropped, as in nanochat, unless --long-documents split. A second
mixture can take over for the last part of the run, e.g. from 80% of the steps:
python -m scripts.base_train --mixture "fineweb:0.7,finemath:0.2,codeparrot:0.1" \
    --final-mixture "fineweb:0.3,finemath:0.4,codeparrot:0.3" --final-mixture-start 0.8

Every FLOP spent here is recorded in the checkpoint's compute ledger (see nanochat/compute.py).
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import time
import math
import argparse
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear, MLP_TYPES
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.dataloader import STARTER_SEED, LONG_DOCUMENT_MODES, token_shares
from nanochat.dataset import load_mixture, format_mixture
from nanochat.compute import new_ledger, ledger_from_meta, ledger_add_stage, TOTAL_BUDGET_FLOPS
from nanochat.datapipe import fingerprints
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint, find_last_step
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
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
parser.add_argument("--long-documents", type=str, default="crop", choices=LONG_DOCUMENT_MODES,
                    help="rest of a document cut to fill a row: crop = discard it (starter), "
                         "split = pack it later without a BOS")
parser.add_argument("--final-mixture", type=str, default=None,
                    help="mixture of the last part of the run, same formats as --mixture "
                         "(default: none, --mixture for the whole run)")
parser.add_argument("--final-mixture-start", type=float, default=None,
                    help="fraction of --num-iterations at which --final-mixture takes over, "
                         "e.g. 0.8 for the last 20%% of the steps")
# Model architecture
parser.add_argument("--depth", type=int, default=12, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--max-seq-len", type=int, default=1024, help="max context length")
parser.add_argument("--window-pattern", type=str, default="L", help="sliding window pattern tiled across layers: L=full, S=quarter context (e.g. 'SSSL'). Use S only with Flash Attention 3 (H100)")
parser.add_argument("--mlp-type", type=str, default="relu2", choices=MLP_TYPES,
                    help="MLP of every block: relu2 (starter) or swiglu (same FLOPs per token)")
# Initialization
parser.add_argument("--init-from", type=str, default=None, help="continue from a base checkpoint '<model_tag>[:<step>]' (architecture args are then taken from it)")
parser.add_argument("--seed", type=int, default=STARTER_SEED,
                    help="seed of the initial weights and of the data order (default = starter's)")
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num-iterations", type=int, required=True, help="number of optimization steps (the training length)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
parser.add_argument("--batch-size", type=int, default=-1, help="sequences per optimization step, each of --max-seq-len tokens (-1 = chosen from the model size: 512 for a d12)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=20*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
args = parser.parse_args()
user_config = vars(args).copy()  # for logging
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
# Same seed on every rank, so that all ranks build the same initial model. compute_init has just
# seeded torch with 42 and drawn nothing since, so --seed 42 gives the starter's initial weights.
torch.manual_seed(args.seed) # also seeds every CUDA device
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

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm", name=args.run, config=user_config)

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
    if args.window_pattern != "L":
        print0(f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible.")
        print0("WARNING: Recommend using --window-pattern L for full context attention without alternating sliding window patterns.")
    print0("!" * 80)

# -----------------------------------------------------------------------------
# Tokenizer will be useful for evaluation and also we need the vocab size to init the model
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model

def build_model_meta(depth):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=args.window_pattern, mlp_type=args.mlp_type,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta

# If we continue from another base checkpoint, its architecture overrides the CLI arguments
base_dir = get_base_dir()
init_data, init_meta = None, None
if args.init_from is not None:
    init_tag, _, init_step = args.init_from.partition(":")
    init_dir = os.path.join(base_dir, "base_checkpoints", init_tag)
    init_step = int(init_step) if init_step else find_last_step(init_dir)
    print0(f"Initializing from base checkpoint {init_dir} at step {init_step}")
    init_data, _, init_meta = load_checkpoint(init_dir, init_step, device, load_optimizer=False)
    init_data = {k.removeprefix("_orig_mod."): v for k, v in init_data.items()}
    init_cfg = init_meta["model_config"]
    args.depth, args.max_seq_len, args.window_pattern = init_cfg["n_layer"], init_cfg["sequence_len"], init_cfg["window_pattern"]
    args.mlp_type = init_cfg["mlp_type"]
    args.head_dim = init_cfg["n_embd"] // init_cfg["n_head"]
    args.aspect_ratio = init_cfg["n_embd"] // init_cfg["n_layer"] # rounds back up to n_embd in build_model_meta

# Build the model, move to device, init the weights
model = build_model_meta(args.depth) # 1) Build on meta device (only shapes/dtypes, no data)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device) # 2) All tensors get storage on target device but with uninitialized (garbage) data
model.init_weights() # 3) All tensors get initialized
if init_data is not None:
    assert init_meta["model_config"] == model_config_kwargs, f"Architecture mismatch with --init-from checkpoint: {init_meta['model_config']}"
    model.load_state_dict(init_data, strict=True, assign=True)
    del init_data

# The compute ledger: everything that was spent to produce the parent checkpoint (if any)
parent_ledger = ledger_from_meta(init_meta) if init_meta is not None else new_ledger()

# If we are resuming, overwrite the model parameters with those of the checkpoint
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}" # e.g. d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resuming = args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank)
    # The data order depends on the seed: resuming with another seed would read different data
    checkpoint_seed = meta_data["user_config"].get("seed", STARTER_SEED) # the starter saved no seed
    assert checkpoint_seed == args.seed, (
        f"Step {args.resume_from_step} of {checkpoint_dir} was trained with --seed "
        f"{checkpoint_seed}, not {args.seed}: resume with --seed {checkpoint_seed}, "
        f"or start a new --model-tag")
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data # free up this memory after the copy
    parent_ledger = ledger_from_meta({"compute_ledger": meta_data["parent_ledger"]})

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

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
    import torch.nn as nn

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
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the compute-optimal training horizon in tokens (it sets the default batch size and the
# weight decay below; the actual training length is --num-iterations). Compute-optimal models have ~12 tokens per
# scaling parameter (nanochat's measured ratio), so the optimal horizon is 12 * Params.
def get_scaling_params(m):
    # As for which params to use exactly, transformer matrices + lm_head gives cleanest scaling laws (see dev/LOG.md Jan 27, 2026)
    params_counts = m.num_scaling_params()
    scaling_params = params_counts['transformer_matrices'] + params_counts['lm_head']
    return scaling_params
num_scaling_params = get_scaling_params(model)
ratio_for_scaling = 12 # the data:param ratio used for these extrapolations
target_tokens = int(ratio_for_scaling * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12, this is where a lot of hyperparameters are tuned and then transfered to higher depths (muP style)
d12_ref = build_model_meta(12) # creates the model on meta device
D_REF = ratio_for_scaling * get_scaling_params(d12_ref) # compute-optimal d12 training horizon in tokens (measured empirically)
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
total_batch_size = batch_size * args.max_seq_len # tokens per optimization step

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
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
if weight_decay_scaled != args.weight_decay:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    # Muon hyperparameters
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)

if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
mixture = load_mixture(args.mixture)
print0(f"Data mixture (token proportions): {format_mixture(mixture)}")
# Mixture schedule: the loader counts micro-batches per rank, so the switch step becomes the index
# of the first micro-batch of that step (micro_batches_per_step is grad_accum_steps below)
assert (args.final_mixture is None) == (args.final_mixture_start is None), (
    "--final-mixture and --final-mixture-start go together")
final_mixture, final_mixture_step, final_mixture_start_batch = None, None, None
if args.final_mixture is not None:
    final_mixture = load_mixture(args.final_mixture)
    final_mixture_step = round(args.final_mixture_start * args.num_iterations)
    assert 0 < final_mixture_step < args.num_iterations, (
        f"--final-mixture-start {args.final_mixture_start} puts the switch at step "
        f"{final_mixture_step} of {args.num_iterations}: choose a fraction that leaves steps "
        f"to both mixtures")
    micro_batches_per_step = batch_size // (args.device_batch_size * ddp_world_size)
    final_mixture_start_batch = final_mixture_step * micro_batches_per_step
    print0(f"Final data mixture from step {final_mixture_step:,} (micro-batch "
           f"{final_mixture_start_batch:,} of each rank): {format_mixture(final_mixture)}")
# Every source the run may read, for the compute ledger
pretrain_sources = list(dict.fromkeys(name for name, _ in mixture + (final_mixture or [])))
# Loader options that differ from the starter's, saved in the ledger stage and the metadata
loader_options = {}
if args.long_documents != "crop":
    loader_options["long_documents"] = args.long_documents
if final_mixture is not None:
    loader_options.update(final_mixture=dict(final_mixture), final_mixture_step=final_mixture_step)
if resuming:
    # Other data options would change the balance of the sources, and the ledger would miss
    # the sources read before the resume
    for key, saved, given in [
        ("mixture", meta_data["mixture"], dict(mixture)),
        ("final_mixture", meta_data.get("final_mixture"), loader_options.get("final_mixture")),
        ("final_mixture_step", meta_data.get("final_mixture_step"), final_mixture_step),
        ("long_documents", meta_data.get("long_documents", "crop"), args.long_documents),
    ]:
        assert saved == given, (
            f"Step {args.resume_from_step} of {checkpoint_dir} was trained with {key} {saved}, "
            f"not {given}: resume with the same --mixture, --final-mixture, --final-mixture-start, "
            f"--long-documents and --num-iterations, or start a new --model-tag")
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, args.device_batch_size, args.max_seq_len, split="train", mixture=mixture,
    device=device, resume_state_dict=dataloader_resume_state_dict, seed=args.seed,
    long_documents=args.long_documents, final_mixture=final_mixture,
    final_mixture_start_batch=final_mixture_start_batch)
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", mixture=mixture, device=device)
x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: the training length, always given (--num-iterations)
assert args.num_iterations > 0, "--num-iterations must be positive"
num_iterations = args.num_iterations
print0(f"Number of iterations: {num_iterations:,} steps of {batch_size:,} sequences x {args.max_seq_len:,} tokens")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")
print0(f"Compute budget: this run {100 * num_flops_per_token * total_tokens / TOTAL_BUDGET_FLOPS:.1f}% of B={TOTAL_BUDGET_FLOPS:.1e}, "
       f"parent checkpoint(s) {100 * parent_ledger['train_flops'] / TOTAL_BUDGET_FLOPS:.1f}%")

# Learning rate schedule (linear warmup, constant, linear warmdown)
def get_lr_multiplier(it):
    warmup_iters = args.warmup_steps
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
def get_muon_momentum(it):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
def get_weight_decay(it):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Training loop

# Loop state (variables updated by the training loop)
if not resuming:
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
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# Go!
while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    flops_so_far = num_flops_per_token * total_batch_size * step

    # once in a while: evaluate the val bpb (all ranks participate)
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        with disable_fp8(model):
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and master_process and (last_step or (step > 0 and step % args.sample_every == 0)):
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

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    if last_step or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
        ledger = ledger_add_stage(ledger_from_meta({"compute_ledger": parent_ledger}), "base_train", flops_so_far,
                                  run=args.run, model_tag=output_dirname, step=step, tokens=total_batch_size * step,
                                  mixture=dict(mixture), **loader_options, init_from=args.init_from,
                                  seed=args.seed,
                                  data={"pretrain": fingerprints(pretrain_sources, "pretrain")})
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
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "batch_size": batch_size, # sequences per step
                "total_batch_size": total_batch_size, # tokens per step
                "dataloader_state_dict": dataloader_state_dict,
                "mixture": dict(mixture),
                **loader_options,
                "token_shares": token_shares(dataloader_state_dict), # fetched and delivered, rank 0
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

    # termination conditions
    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    synchronize()
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        loss = model(x, y)
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
    # step the optimizer
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        scaler.unscale_(optimizer)
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
    synchronize()
    t1 = time.time()
    dt = t1 - t0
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
    epoch = " ".join(f"{name}={s['epoch']}" for name, s in dataloader_state_dict["sources"].items())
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
            **{f"train/epoch/{name}": s["epoch"] for name, s in dataloader_state_dict["sources"].items()},
        }
        wandb_run.log(log_data)

    # state update
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Training FLOPs of this run: {num_flops_per_token * total_batch_size * num_iterations:.3e} | cumulative incl. parents: {parent_ledger['train_flops'] + num_flops_per_token * total_batch_size * num_iterations:.3e} ({100 * (parent_ledger['train_flops'] + num_flops_per_token * total_batch_size * num_iterations) / TOTAL_BUDGET_FLOPS:.1f}% of budget)")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
# The mixture weights apply to the fetched tokens; cropped documents make the delivered ones differ
shares = token_shares(dataloader_state_dict)
print0("Token shares of rank 0, fetched -> delivered: " + ", ".join(
    f"{name} {shares['fetched'][name]:.3f} -> {shares['delivered'][name]:.3f}"
    for name in shares["fetched"]))

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
