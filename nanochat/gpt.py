"""
GPT decoder-only Transformer model for CS433.

Notable features:
- Rotary position embeddings (RoPE) with configurable base and QK RMSNorm + scaling
- Untied token embedding and lm_head weights with configurable logit softcap
- Configurable MLP activation (`relu2` or SwiGLU) and optional MoE routing
- Grouped-Query Attention (GQA) with tiled sliding-window patterns (`L` / `S`)
- Block Attention Residuals (`attn_res_blocks`) and optional residual/depth-skip variants
- Flash Attention 3 (FA3) on Hopper GPUs with SDPA fallback and FlexAttention `--doc-mask`
  per-document isolation for packed SFT sequences
- Analytic parameter and FLOP accounting (`num_scaling_params`, `estimate_flops`)
"""

from __future__ import annotations

import struct
from argparse import BooleanOptionalAction
from dataclasses import dataclass
from sys import float_info
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from nanochat.common import COMPUTE_DTYPE, print0

# Our custom Flash Attention module that automatically uses FA3 when compatible and SDPA fallback otherwise
from nanochat.flash_attention import flash_attn
from nanochat.optim import MuonAdamW

_COMPILED_CREATE_BLOCK_MASK = None


def _get_compiled_create_block_mask():
    global _COMPILED_CREATE_BLOCK_MASK
    if _COMPILED_CREATE_BLOCK_MASK is None:
        from torch.nn.attention.flex_attention import create_block_mask
        _COMPILED_CREATE_BLOCK_MASK = torch.compile(create_block_mask)
    return _COMPILED_CREATE_BLOCK_MASK


def build_sft_doc_mask_kwargs(x: torch.Tensor, bos_id: int) -> dict[str, Any]:
    """Build per-document isolation kwargs (`block_mask`, `doc_pos`, `doc_start`) for SFT.

    Runs outside `torch.compile(model, dynamic=False)` once per microbatch using pure
    tensor operations with zero host synchronization.
    """
    B, T = x.shape
    doc_start = (x == bos_id)
    doc_ids = doc_start.to(torch.int32).cumsum(dim=1)
    pos = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0)
    start_pos = torch.where(doc_start, pos, torch.zeros_like(pos))
    doc_pos = pos - start_pos.cummax(dim=1).values
    if x.is_cuda:
        def mask_mod(b, h, q_idx, kv_idx):
            return (doc_ids[b, q_idx] == doc_ids[b, kv_idx]) & (q_idx >= kv_idx)

        block_mask = _get_compiled_create_block_mask()(
            mask_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=x.device
        )
    else:
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device))
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
        block_mask = (same_doc & causal.unsqueeze(0)).unsqueeze(1)
    return {
        "block_mask": block_mask,
        "doc_pos": doc_pos,
        "doc_start": doc_start,
    }

def _ensure_dynamo_cache_limit(required):
    if required > torch._dynamo.config.cache_size_limit:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, required + 8)


def _validate_qk_scale(value, dtype):
    """Reject gains that underflow or overflow even for a unit Q/K activation."""
    limits = torch.finfo(dtype)
    if type(value) not in (int, float) or not limits.tiny <= value <= limits.max:
        raise ValueError(f"qk_scale must fit the normal {dtype} range")


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6 # number of query heads
    n_kv_head: int = 6 # number of key/value heads (GQA)
    n_embd: int = 768
    # Sliding window attention pattern string, tiled across layers. Final layer always L.
    # Characters: L=long (full context), S=short (quarter context)
    # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    window_pattern: str = "SSSL"
    mlp_type: str = "relu2"
    shared_depth: bool = False
    mid_depth_read: bool = False
    full_depth_cycle: bool = False
    laplacian_heads: int = 0
    rope_base: float | None = 100000.0
    qk_norm: bool = True
    qk_scale: float = 1.2
    attn_output_init_std: float = 0.0
    mlp_output_init_std: float = 0.0
    logit_softcap: float | None = 15.0
    attn_gate: str = "none"
    gated_residual: bool = False
    attn_res_blocks: int = 0
    v0_residual: bool = False
    unet_skips: bool = False
    moe_experts: int = 0
    moe_top_k: int = 2
    moe_shared_width: int = 1024
    moe_expert_width: int = 512
    moe_dense_layer0: bool = True

    def __post_init__(self):
        if self.mlp_type not in ("relu2", "swiglu"):
            raise ValueError(f"Unknown MLP type: {self.mlp_type}")
        if type(self.shared_depth) is not bool:
            raise ValueError("shared_depth must be a boolean")
        if self.shared_depth and self.n_layer != 12:
            raise ValueError("Shared depth requires 12 logical slots (2 + 4 × 2 + 2)")
        if type(self.full_depth_cycle) is not bool:
            raise ValueError("full_depth_cycle must be a boolean")
        if self.full_depth_cycle and self.shared_depth:
            raise ValueError("Full depth cycle and shared middle depth are mutually exclusive")
        if self.full_depth_cycle and self.n_layer != 12:
            raise ValueError("Full depth cycle requires 12 logical slots (6 × 2)")
        if type(self.mid_depth_read) is not bool:
            raise ValueError("mid_depth_read must be a boolean")
        if self.mid_depth_read and self.n_layer - 2 <= self.n_layer // 2:
            raise ValueError("Mid-depth read needs its penultimate slot after the retained midpoint")
        if type(self.laplacian_heads) is not int or not 0 <= self.laplacian_heads <= self.n_head:
            raise ValueError("laplacian_heads must be an integer between 0 and the query head count")
        if self.laplacian_heads and self.n_kv_head != self.n_head:
            raise ValueError("Laplacian heads currently require multi-head attention (matching query and KV head counts)")
        if self.attn_gate not in ("none", "headwise", "gated_laplacian"):
            raise ValueError(f"Unknown attn_gate: {self.attn_gate}")
        if self.attn_gate == "gated_laplacian" and self.laplacian_heads != 0:
            raise ValueError("attn_gate='gated_laplacian' is mutually exclusive with laplacian_heads")
        if type(self.gated_residual) is not bool:
            raise ValueError("gated_residual must be a boolean")
        if type(self.attn_res_blocks) is not int or not 0 <= self.attn_res_blocks <= 2 * self.n_layer:
            raise ValueError("attn_res_blocks must be an integer between 0 and 2 * n_layer")
        if self.gated_residual and self.attn_res_blocks > 0:
            raise ValueError("gated_residual and attn_res_blocks are mutually exclusive")
        if type(self.v0_residual) is not bool:
            raise ValueError("v0_residual must be a boolean")
        if self.v0_residual and self.n_layer < 3:
            raise ValueError("v0_residual requires at least 3 layers")
        if type(self.unet_skips) is not bool:
            raise ValueError("unet_skips must be a boolean")
        if self.unet_skips and self.n_layer < 2:
            raise ValueError("unet_skips requires at least 2 layers")
        if self.gated_residual or self.attn_res_blocks > 0:
            if self.shared_depth or self.full_depth_cycle:
                raise ValueError("gated_residual and attn_res_blocks cannot be combined with shared_depth or full_depth_cycle")
            if self.mid_depth_read:
                raise ValueError("gated_residual and attn_res_blocks cannot be combined with mid_depth_read")
            if self.unet_skips:
                raise ValueError("gated_residual and attn_res_blocks cannot be combined with unet_skips")
        if type(self.moe_experts) is not int or self.moe_experts < 0:
            raise ValueError("moe_experts must be a nonnegative integer")
        if type(self.moe_top_k) is not int or self.moe_top_k <= 0:
            raise ValueError("moe_top_k must be a positive integer")
        if type(self.moe_shared_width) is not int or self.moe_shared_width < 0:
            raise ValueError("moe_shared_width must be a nonnegative integer")
        if type(self.moe_expert_width) is not int or self.moe_expert_width <= 0:
            raise ValueError("moe_expert_width must be a positive integer")
        if type(self.moe_dense_layer0) is not bool:
            raise ValueError("moe_dense_layer0 must be a boolean")
        if self.moe_experts > 0:
            if not 1 <= self.moe_top_k <= self.moe_experts:
                raise ValueError("moe_top_k must be between 1 and moe_experts")
            if self.mlp_type != "swiglu":
                raise ValueError("MoE requires mlp_type='swiglu'")
            if self.moe_dense_layer0 and self.n_layer < 2:
                raise ValueError("moe_dense_layer0 requires at least 2 layers")
            if self.shared_depth or self.full_depth_cycle:
                raise ValueError("MoE cannot be combined with shared_depth or full_depth_cycle")
        if type(self.qk_norm) is not bool:
            raise ValueError("qk_norm must be a boolean")
        for name, allow_none, allow_zero in (
            ("rope_base", True, False),
            ("qk_scale", False, False),
            ("attn_output_init_std", False, True),
            ("mlp_output_init_std", False, True),
            ("logit_softcap", True, False),
        ):
            value = getattr(self, name)
            if value is None and allow_none:
                continue
            if type(value) not in (int, float) or not 0 <= value <= float_info.max or (value == 0 and not allow_zero):
                requirement = "nonnegative" if allow_zero else "positive"
                suffix = " or None" if allow_none else ""
                raise ValueError(f"{name} must be a {requirement} finite number{suffix}")
            if name == "qk_scale":
                _validate_qk_scale(value, torch.float32)
            elif name != "rope_base" and value != 0:
                limits = torch.finfo(torch.float32)
                # Avoid subnormal flushing and, for the soft cap, overflow
                # when a backend forms the reciprocal before multiplying.
                if not limits.tiny <= value <= limits.max:
                    raise ValueError(f"{name} must fit the normal FP32 range when nonzero")
            setattr(self, name, float(value))


MODEL_ARCHITECTURE_DEFAULTS = {
    "depth": 12,
    "aspect_ratio": 64,
    "head_dim": 128,
    "max_seq_len": 1024,
    "window_pattern": "L",
    "n_kv_head": None,
    "mlp_type": "relu2",
    "shared_depth": False,
    "mid_depth_read": False,
    "full_depth_cycle": False,
    "laplacian_heads": 0,
    "rope_base": GPTConfig.rope_base,
    "qk_norm": GPTConfig.qk_norm,
    "qk_scale": GPTConfig.qk_scale,
    "attn_output_init_std": GPTConfig.attn_output_init_std,
    "mlp_output_init_std": GPTConfig.mlp_output_init_std,
    "logit_softcap": GPTConfig.logit_softcap,
    "attn_gate": GPTConfig.attn_gate,
    "gated_residual": GPTConfig.gated_residual,
    "attn_res_blocks": GPTConfig.attn_res_blocks,
    "v0_residual": GPTConfig.v0_residual,
    "unet_skips": GPTConfig.unet_skips,
    "moe_experts": GPTConfig.moe_experts,
    "moe_top_k": GPTConfig.moe_top_k,
    "moe_shared_width": GPTConfig.moe_shared_width,
    "moe_expert_width": GPTConfig.moe_expert_width,
    "moe_dense_layer0": GPTConfig.moe_dense_layer0,
}


def _float_or_none(value):
    return None if value.lower() == "none" else float(value)


def add_model_architecture_arguments(parser, **defaults):
    """Register the same architecture options for training and measurement."""
    defaults = _architecture_options(defaults)
    parser.add_argument("--depth", type=int, default=defaults["depth"], help="logical Transformer depth")
    parser.add_argument("--aspect-ratio", type=int, default=defaults["aspect_ratio"], help="model_dim = depth * aspect_ratio before head alignment")
    parser.add_argument("--head-dim", type=int, default=defaults["head_dim"], help="attention head width")
    parser.add_argument("--max-seq-len", type=int, default=defaults["max_seq_len"], help="maximum context length")
    parser.add_argument("--window-pattern", default=defaults["window_pattern"], help="sliding-window pattern: L=full, S=quarter context (use S with Flash Attention 3)")
    parser.add_argument("--n-kv-head", type=int, default=defaults["n_kv_head"], help="number of KV heads (default: one per query head)")
    parser.add_argument("--mlp-type", choices=("relu2", "swiglu"), default=defaults["mlp_type"], help="ReLU² or 64-aligned SwiGLU")
    recurrence = parser.add_mutually_exclusive_group()
    recurrence.add_argument("--shared-depth", action="store_true", default=defaults["shared_depth"], help="repeat four middle projection sets at depth 12")
    recurrence.add_argument("--full-depth-cycle", action="store_true", default=defaults["full_depth_cycle"], help="run six projection sets twice across all 12 logical slots")
    parser.add_argument("--mid-depth-read", action="store_true", default=defaults["mid_depth_read"], help="add a two-source residual read in the penultimate slot")
    parser.add_argument("--laplacian-heads", type=int, default=defaults["laplacian_heads"], help="number of heads in each MHA layer using local value minus context instead of context")
    parser.add_argument("--rope-base", type=_float_or_none, default=defaults["rope_base"], help="rotary frequency base, or 'none' to disable rotation")
    parser.add_argument("--qk-norm", action=BooleanOptionalAction, default=defaults["qk_norm"], help="RMS-normalize each query and key head")
    parser.add_argument("--qk-scale", type=float, default=defaults["qk_scale"], help="scale applied separately to queries and keys")
    parser.add_argument("--attn-output-init-std", type=float, default=defaults["attn_output_init_std"], help="scratch attention output init standard deviation (0 means zeros)")
    parser.add_argument("--mlp-output-init-std", type=float, default=defaults["mlp_output_init_std"], help="scratch MLP output init standard deviation (0 means zeros)")
    parser.add_argument("--logit-softcap", type=_float_or_none, default=defaults["logit_softcap"], help="final logit soft cap, or 'none' for raw FP32 logits")
    parser.add_argument("--attn-gate", choices=("none", "headwise", "gated_laplacian"), default=defaults["attn_gate"], help="post-SDPA attention gating mode")
    parser.add_argument("--gated-residual", action=BooleanOptionalAction, default=defaults["gated_residual"], help="enable 4-branch Qwen3.8-Next gated residual stream")
    parser.add_argument("--attn-res-blocks", type=int, default=defaults["attn_res_blocks"], help="number of blocks for Kimi Block AttnRes (0 disables)")
    parser.add_argument("--v0-residual", action=BooleanOptionalAction, default=defaults["v0_residual"], help="inject layer-0 value residual on even layers without value embeddings")
    parser.add_argument("--unet-skips", action=BooleanOptionalAction, default=defaults["unet_skips"], help="add learnable U-Net encoder-to-decoder residual skip connections")
    parser.add_argument("--moe-experts", type=int, default=defaults["moe_experts"], help="number of routed SwiGLU experts for SortedMoESwiGLU (0 disables)")
    parser.add_argument("--moe-top-k", type=int, default=defaults["moe_top_k"], help="number of active routed experts per token")
    parser.add_argument("--moe-shared-width", type=int, default=defaults["moe_shared_width"], help="hidden width of the always-active shared SwiGLU expert (0 disables)")
    parser.add_argument("--moe-expert-width", type=int, default=defaults["moe_expert_width"], help="hidden width of each routed SwiGLU expert")
    parser.add_argument("--moe-dense-layer0", action=BooleanOptionalAction, default=defaults["moe_dense_layer0"], help="keep layer 0 as a dense SwiGLU MLP when MoE is enabled")


def _architecture_options(overrides):
    unknown = overrides.keys() - MODEL_ARCHITECTURE_DEFAULTS.keys()
    if unknown:
        raise TypeError(f"Unknown architecture fields: {', '.join(sorted(unknown))}")
    return {**MODEL_ARCHITECTURE_DEFAULTS, **overrides}


def build_model_config(*, vocab_size: int = 32768, **architecture: Any) -> GPTConfig:
    """Resolve base-train-style options to the exact checkpoint model configuration."""
    spec = _architecture_options(architecture)
    depth, aspect_ratio, head_dim, seq_len = (spec[k] for k in ("depth", "aspect_ratio", "head_dim", "max_seq_len"))
    if min(depth, aspect_ratio, head_dim, seq_len) <= 0 or head_dim % 2:
        raise ValueError("Depth, aspect ratio and context must be positive, and head width must be positive and even")
    n_head = -(-depth * aspect_ratio // head_dim)
    n_kv_head = n_head if spec["n_kv_head"] is None else spec["n_kv_head"]
    if n_kv_head <= 0 or n_head % n_kv_head:
        raise ValueError(f"KV head count {n_kv_head} must be a positive divisor of {n_head} query heads")
    return GPTConfig(
        sequence_len=seq_len, vocab_size=vocab_size, n_layer=depth, n_embd=n_head * head_dim,
        n_head=n_head, n_kv_head=n_kv_head, window_pattern=spec["window_pattern"],
        mlp_type=spec["mlp_type"], shared_depth=spec["shared_depth"],
        mid_depth_read=spec["mid_depth_read"], full_depth_cycle=spec["full_depth_cycle"],
        laplacian_heads=spec["laplacian_heads"],
        rope_base=spec["rope_base"], qk_norm=spec["qk_norm"], qk_scale=spec["qk_scale"],
        attn_output_init_std=spec["attn_output_init_std"], mlp_output_init_std=spec["mlp_output_init_std"],
        logit_softcap=spec["logit_softcap"],
        attn_gate=spec["attn_gate"], gated_residual=spec["gated_residual"],
        attn_res_blocks=spec["attn_res_blocks"], v0_residual=spec["v0_residual"],
        unet_skips=spec["unet_skips"], moe_experts=spec["moe_experts"],
        moe_top_k=spec["moe_top_k"], moe_shared_width=spec["moe_shared_width"],
        moe_expert_width=spec["moe_expert_width"], moe_dense_layer0=spec["moe_dense_layer0"],
    )


def model_architecture_argv(**architecture: Any) -> list[str]:
    """Render base trainer flags without losing non-stock architecture settings."""
    spec = _architecture_options(architecture)
    argv = ["--depth", str(spec["depth"])]
    for name, default in MODEL_ARCHITECTURE_DEFAULTS.items():
        if name == "depth" or spec[name] == default:
            continue
        value = spec[name]
        flag = name.replace("_", "-")
        if type(default) is bool:
            argv.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            argv.extend((f"--{flag}", "none" if value is None else str(value)))
    return argv


def build_scaling_reference_config(config: GPTConfig, *, aspect_ratio: int) -> GPTConfig:
    """Resolve the stock d12 scaling anchor at the run's shape settings."""
    return build_model_config(
        aspect_ratio=aspect_ratio, head_dim=config.n_embd // config.n_head,
        max_seq_len=config.sequence_len, window_pattern=config.window_pattern, vocab_size=config.vocab_size,
    )


@dataclass
class _LoopObservations:
    visits: list[tuple[int, int, torch.Tensor, torch.Tensor]]
    second_pass_delta_rms: torch.Tensor | None = None


def _rms(x):
    return torch.linalg.vector_norm(x) / x.numel()**0.5


def norm(x):
    return F.rms_norm(x, (x.size(-1),)) # note that this will run in bf16, seems ok

class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


class _ZeroInitLinear(Linear):
    def reset_parameters(self):
        # Unlike the default Linear constructor, don't advance the stock RNG.
        nn.init.zeros_(self.weight)


_MidDepthReadGate = _ZeroInitLinear


def _attn_res_schedule(n_layer, n_blocks):
    """Partition 2 * n_layer sublayers into n_blocks contiguous blocks.

    Returns (block_ends, sublayer_ks, final_k):
    - block_ends: frozenset of sublayer indices s in [0, 2*n_layer) that complete a block
    - sublayer_ks: tuple of length 2*n_layer giving source counts k_s at each sublayer
    - final_k: source count attended by the final readout (n_blocks + 1)
    """
    total = 2 * n_layer
    base, rem = divmod(total, n_blocks)
    block_ends = set()
    cursor = 0
    for b in range(n_blocks):
        cursor += base + (1 if b < rem else 0)
        block_ends.add(cursor - 1)
    completed = 1  # b_0 = x0
    has_partial = False
    sublayer_ks = []
    for s in range(total):
        sublayer_ks.append(completed + (1 if has_partial else 0))
        if s in block_ends:
            completed += 1
            has_partial = False
        else:
            has_partial = True
    return frozenset(block_ends), tuple(sublayer_ks), completed


def has_ve(layer_idx, n_layer):
    """Returns True if GPT layer should have Value Embedding (alternating, last layer always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x, cos, sin):
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx, *, owns_projections=True):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.laplacian_heads = config.laplacian_heads
        self.attn_gate = config.attn_gate
        self.qk_norm = config.qk_norm
        self.qk_scale = config.qk_scale
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        if owns_projections:
            self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
            self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
            self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
            self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
            if self.attn_gate == "headwise":
                self.c_attn_gate = _ZeroInitLinear(self.n_embd, self.n_head, bias=False)
            elif self.attn_gate == "gated_laplacian":
                self.c_attn_gate = _ZeroInitLinear(self.n_embd, 2 * self.n_head, bias=False)
            else:
                self.c_attn_gate = None
        else:
            self.c_attn_gate = None
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, kv_cache, source=None, defaults_observer=None,
                *, v0=None, v0_lambda=None, capture_v0=None, block_mask=None):
        if block_mask is not None and kv_cache is not None:
            raise ValueError("block_mask is incompatible with kv_cache")
        source = self if source is None else source
        B, T, _C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        q = source.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = source.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = source.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 3)
            v = v + gate.unsqueeze(-1) * ve

        # Optional layer-0 value residual (stateless across decode steps)
        if capture_v0 is not None:
            capture_v0.append(v)
        if v0 is not None and v0_lambda is not None:
            v = v + v0_lambda.to(v.dtype) * v0

        # Rotary position encoding precedes the optional per-head normalization.
        if cos_sin is not None:
            cos, sin = cos_sin
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.qk_norm:
            q, k = norm(q), norm(k)
        if self.qk_scale != 1.0:
            q = q * self.qk_scale  # split the dot-product gain between Q and K
            k = k * self.qk_scale
        if defaults_observer is not None:
            defaults_observer.attention(self.layer_idx, q, k, window_size)

        # Flash Attention (FA3 or SDPA fallback)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None:
            # Training: causal attention with optional sliding window (or document block_mask)
            if block_mask is None:
                y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
            else:
                if window_size[0] >= 0 and window_size[0] < q.size(1):
                    raise ValueError("block_mask does not support sliding window attention")
                q_bhtd = q.transpose(1, 2)
                k_bhtd = k.transpose(1, 2)
                v_bhtd = v.transpose(1, 2)
                enable_gqa = q_bhtd.size(1) != k_bhtd.size(1)
                if q.is_cuda and not isinstance(block_mask, torch.Tensor):
                    from torch.nn.attention.flex_attention import flex_attention
                    y = flex_attention(q_bhtd, k_bhtd, v_bhtd, block_mask=block_mask, enable_gqa=enable_gqa)
                else:
                    y = F.scaled_dot_product_attention(
                        q_bhtd, k_bhtd, v_bhtd, attn_mask=block_mask, is_causal=False, enable_gqa=enable_gqa
                    )
                y = y.transpose(1, 2)
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
                ragged=kv_cache.ragged,
            )

        # Use the gated current-token value for the local term, including on
        # cached decode. The attention output may be saved by its backward op.
        if self.laplacian_heads:
            if self.laplacian_heads == self.n_head:
                y = v - y
            else:
                n = self.laplacian_heads
                y = torch.cat((v[:, :, :n] - y[:, :, :n], y[:, :, n:]), dim=2)

        # Post-SDPA Qwen3 G1 headwise gate or gated local-vs-context mix
        if self.attn_gate == "headwise":
            g = source.c_attn_gate(x).view(B, T, self.n_head, 1) * (self.n_embd ** -0.5)
            y = y * torch.sigmoid(g)
        elif self.attn_gate == "gated_laplacian":
            g = source.c_attn_gate(x).view(B, T, self.n_head, 2) * (self.n_embd ** -0.5)
            g_ctx, g_loc = g.unbind(dim=-1)
            g_ctx = g_ctx.unsqueeze(-1)
            g_loc = g_loc.unsqueeze(-1)
            if self.n_kv_head != self.n_head:
                v_exp = v.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
            else:
                v_exp = v
            y = torch.sigmoid(g_ctx) * y + torch.tanh(g_loc) * v_exp

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        y = source.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        gated = config.mlp_type == "swiglu"
        width = ((8 * d // 3 + 63) // 64) * 64 if gated else 4 * d
        self.c_fc = Linear(d, width, bias=False)
        self.c_gate = Linear(d, width, bias=False) if gated else None
        self.c_proj = Linear(width, d, bias=False)

    def forward(self, x):
        up = self.c_fc(x)
        x = F.relu(up).square() if self.c_gate is None else F.silu(self.c_gate(x)) * up
        return self.c_proj(x)


class _SwiGLUExpert(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.c_fc = Linear(d, width, bias=False)
        self.c_gate = Linear(d, width, bias=False)
        self.c_proj = Linear(width, d, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class SortedMoESwiGLU(nn.Module):
    """Fine-grained shared + routed SwiGLU MoE with exact nn.Linear sorted dispatch."""

    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        self.n_experts = config.moe_experts
        self.top_k = config.moe_top_k
        self.shared = _SwiGLUExpert(d, config.moe_shared_width) if config.moe_shared_width > 0 else None
        self.experts = nn.ModuleList([_SwiGLUExpert(d, config.moe_expert_width) for _ in range(self.n_experts)])
        self.router = Linear(d, self.n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.n_experts, dtype=torch.float32), persistent=True)
        self.register_buffer("_load_accum", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)

    def inactive_matmul_params(self):
        expert_params = sum(p.numel() for p in self.experts[0].parameters())
        return (self.n_experts - self.top_k) * expert_params

    @torch.compiler.disable
    def _dispatch(self, x, topk_idx, topk_weights):
        B, T, d = x.shape
        N = B * T
        K = self.top_k
        E = self.n_experts

        xf = x.reshape(N, d)
        flat_idx = topk_idx.reshape(-1)
        flat_weights = topk_weights.reshape(-1)

        counts_int = torch.bincount(flat_idx, minlength=E)
        if self.training and torch.is_grad_enabled():
            counts_f = counts_int.to(dtype=torch.float32)
            if self._load_accum.device != counts_f.device:
                self._load_accum = torch.zeros(E, dtype=torch.float32, device=counts_f.device)
            self._load_accum.add_(counts_f.detach())

        order = torch.argsort(flat_idx, stable=True)
        sorted_tok_idx = order // K
        sorted_x = xf.index_select(0, sorted_tok_idx)
        sorted_w = flat_weights.index_select(0, order).unsqueeze(-1)

        counts_list = counts_int.tolist()
        chunks_x = sorted_x.split(counts_list, dim=0)
        chunks_w = sorted_w.split(counts_list, dim=0)

        out_chunks = []
        empty_touch = None
        for expert, count, cx, cw in zip(self.experts, counts_list, chunks_x, chunks_w):
            if count > 0:
                out_chunks.append(expert(cx) * cw)
            elif self.training and torch.is_grad_enabled():
                touch = 0.0 * expert(xf[:0]).sum()
                empty_touch = touch if empty_touch is None else empty_touch + touch

        if out_chunks:
            sorted_out = torch.cat(out_chunks, dim=0)
        else:
            sorted_out = sorted_x.new_zeros((0, d))

        routed = xf.new_zeros((N, d)).index_add(0, sorted_tok_idx, sorted_out)
        if empty_touch is not None:
            routed = routed + empty_touch.to(routed.dtype)
        return routed.view(B, T, d)

    def forward(self, x):
        out = self.shared(x) if self.shared is not None else None
        router_logits = self.router(x)
        scores = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        biased_scores = scores + self.expert_bias.to(dtype=torch.float32)
        topk_idx = torch.topk(biased_scores, self.top_k, dim=-1).indices
        topk_scores = scores.gather(-1, topk_idx)
        topk_weights = (topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp_min(1e-20)).to(x.dtype)
        routed = self._dispatch(x, topk_idx, topk_weights)
        return routed if out is None else out + routed


class Block(nn.Module):
    def __init__(self, config, layer_idx, *, owns_projections=True):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx, owns_projections=owns_projections)
        if not owns_projections:
            self.mlp = None
        elif config.moe_experts > 0 and not (config.moe_dense_layer0 and layer_idx == 0):
            self.mlp = SortedMoESwiGLU(config)
        else:
            self.mlp = MLP(config)
        if config.gated_residual:
            self.attn_read_proj = _ZeroInitLinear(config.n_embd, 4, bias=False)
            self.mlp_read_proj = _ZeroInitLinear(config.n_embd, 4, bias=False)
        else:
            self.attn_read_proj = None
            self.mlp_read_proj = None
        if config.attn_res_blocks > 0:
            self.attn_res_q = _ZeroInitLinear(config.n_embd, 1, bias=False) if layer_idx > 0 else None
            self.mlp_res_q = _ZeroInitLinear(config.n_embd, 1, bias=False)
            self.attn_res_final_q = _ZeroInitLinear(config.n_embd, 1, bias=False) if layer_idx == config.n_layer - 1 else None
        else:
            self.attn_res_q = None
            self.mlp_res_q = None
            self.attn_res_final_q = None

    def forward(self, x, ve, cos_sin, window_size, kv_cache, source=None, defaults_observer=None,
                *, v0=None, v0_lambda=None, capture_v0=None, block_mask=None):
        if block_mask is not None and kv_cache is not None:
            raise ValueError("block_mask is incompatible with kv_cache")
        # Shared projections deliberately keep a separate activation-dtype cast
        # per visit so each gradient accumulates into the FP32 master separately.
        if source is None:
            source_attn, mlp = None, self.mlp
        else:
            source_attn, mlp = source.attn, source.mlp
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache, source_attn, defaults_observer,
                          v0=v0, v0_lambda=v0_lambda, capture_v0=capture_v0, block_mask=block_mask)
        x = x + mlp(norm(x))
        return x

    def projection_count(self):
        """Count the large projection weights, excluding the logical-slot gate."""
        attn_layers = [self.attn.c_q, self.attn.c_k, self.attn.c_v, self.attn.c_proj]
        if self.attn.c_attn_gate is not None:
            attn_layers.append(self.attn.c_attn_gate)
        return sum(layer.weight.numel() for layer in attn_layers) + sum(
            parameter.numel() for parameter in self.mlp.parameters()
        )


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        self.config = config
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        # Every slot owns its gates, scalars and KV. Repeated slots borrow only
        # the large projections from the indicated first-pass owner.
        if config.full_depth_cycle:
            self.block_sources = tuple(range(6)) * 2
            self._loop_slots = range(12)
        elif config.shared_depth:
            self.block_sources = (0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 10, 11)
            self._loop_slots = range(2, 10)
        else:
            self.block_sources = tuple(range(config.n_layer))
            self._loop_slots = None
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([
                Block(config, i, owns_projections=i == source) for i, source in enumerate(self.block_sources)
            ]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        # x0_lambdas: blends initial embedding back in at each layer (init 0.0 = disabled)
        # Separate parameters so they can have different optimizer treatment
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        # Value embeddings (ResFormer-style): alternating layers, last layer always included
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # Two-source residual retrieval reuses the activation retained for backout.
        self.mid_depth_read_layer = config.n_layer - 2 if config.mid_depth_read else None
        self.mid_depth_gate = _MidDepthReadGate(config.n_embd, 1, bias=False) if config.mid_depth_read else None
        self.mid_depth_gate_scale = config.n_embd ** -0.5 if config.mid_depth_read else None
        # Optional residual-stream and structural memory upgrades
        self.gated_residual_readout = _ZeroInitLinear(config.n_embd, 4, bias=False) if config.gated_residual else None
        if config.attn_res_blocks > 0:
            self._attn_res_block_ends, self._attn_res_sublayer_ks, self._attn_res_final_k = _attn_res_schedule(
                config.n_layer, config.attn_res_blocks,
            )
        else:
            self._attn_res_block_ends = None
            self._attn_res_sublayer_ks = None
            self._attn_res_final_k = 0
        self.v0_lambdas = nn.Parameter(torch.zeros(config.n_layer)) if config.v0_residual else None
        self.skip_lambdas = nn.Parameter(torch.zeros(config.n_layer // 2)) if config.unet_skips else None
        # The topology is fixed. FP8 swaps nn.Linear implementations, not weights
        # or GEMM shapes, and executes the same forward and two backward matmuls.
        self._stored_matmul_params = self._count_linear_weights()
        self._repeated_matmul_params = sum(
            self.transformer.h[source].projection_count()
            for i, source in enumerate(self.block_sources) if i != source
        )
        if config.attn_res_blocks > 0:
            d = config.n_embd
            self._repeated_matmul_params += d * (
                sum(k - 1 for k in self._attn_res_sublayer_ks) + (self._attn_res_final_k - 1)
            )
        self._inactive_moe_matmul_params = sum(
            block.mlp.inactive_matmul_params()
            for block in self.transformer.h
            if isinstance(block.mlp, SortedMoESwiGLU)
        )
        # Fixed nanochat/optim.py compiles both adamw_step_fused and muon_step_fused with
        # dynamic=False, fullgraph=True. Models with >8 distinct parameter shapes/dtypes
        # (e.g. MoE + dense layer 0, GQA + upgrades, or matrix_optimizer="adamw") would
        # otherwise hit Dynamo's default cache_size_limit=8 on step 1.
        all_param_shapes = {p.shape for p in self.parameters()}
        # wte and value_embeds are cast to COMPUTE_DTYPE in init_weights(), adding up to 2 dtype variants.
        _ensure_dynamo_cache_limit(len(all_param_shapes) + 2)
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute is enough
        cos, sin = (None, None) if config.rope_base is None else self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros or normal with the configured std
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros or normal with the configured std
        """

        # Plans may be priced in another precision. Check the executed dtype
        # only when materializing weights, including native checkpoint loads.
        _validate_qk_scale(self.config.qk_scale, COMPUTE_DTYPE)

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        # Seed independent device-local streams from the run seed and a stable
        # family name. Turning either family on leaves every stock draw intact.
        attn_std = self.config.attn_output_init_std
        mlp_std = self.config.mlp_output_init_std
        attn_rng = None if not attn_std else torch.Generator(device=self.get_device()).manual_seed(
            torch.initial_seed() ^ int.from_bytes(b"attn_out", "little")
        )
        mlp_rng = None if not mlp_std else torch.Generator(device=self.get_device()).manual_seed(
            torch.initial_seed() ^ int.from_bytes(b"mlp_out", "little")
        )
        for block in self.transformer.h:
            if block.mlp is None:
                continue
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            if attn_rng is None:
                torch.nn.init.zeros_(block.attn.c_proj.weight)
            else:
                torch.nn.init.normal_(block.attn.c_proj.weight, std=attn_std, generator=attn_rng)
            if isinstance(block.mlp, SortedMoESwiGLU):
                if block.mlp.shared is not None:
                    torch.nn.init.uniform_(block.mlp.shared.c_fc.weight, -s * 0.4, s * 0.4)
                    torch.nn.init.uniform_(block.mlp.shared.c_gate.weight, -s * 0.4, s * 0.4)
                    if mlp_rng is None:
                        torch.nn.init.zeros_(block.mlp.shared.c_proj.weight)
                    else:
                        torch.nn.init.normal_(block.mlp.shared.c_proj.weight, std=mlp_std, generator=mlp_rng)
                for expert in block.mlp.experts:
                    torch.nn.init.uniform_(expert.c_fc.weight, -s * 0.4, s * 0.4)
                    torch.nn.init.uniform_(expert.c_gate.weight, -s * 0.4, s * 0.4)
                    if mlp_rng is None:
                        torch.nn.init.zeros_(expert.c_proj.weight)
                    else:
                        torch.nn.init.normal_(expert.c_proj.weight, std=mlp_std, generator=mlp_rng)
                torch.nn.init.normal_(block.mlp.router.weight, mean=0.0, std=0.02)
                block.mlp.expert_bias.zero_()
                block.mlp._load_accum.zero_()
            else:
                torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x init scale for c_fc
                if block.mlp.c_gate is not None:
                    torch.nn.init.uniform_(block.mlp.c_gate.weight, -s * 0.4, s * 0.4)
                if mlp_rng is None:
                    torch.nn.init.zeros_(block.mlp.c_proj.weight)
                else:
                    torch.nn.init.normal_(block.mlp.c_proj.weight, std=mlp_std, generator=mlp_rng)

        # Per-layer scalars
        # Per-layer resid init: stronger residual at early layers, weaker at deep layers
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # Decaying x0 init: earlier layers get more input embedding blending
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        # Smear/backout scalars and smear gate must be explicitly initialized 
        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        # Value embeddings (init like c_v: uniform with same std)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)

        # Gate weights init with small positive values so gates start slightly above neutral
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)

        # Do this after the stock draws; the optional gates and structural scalars begin at zero.
        if self.mid_depth_gate is not None:
            torch.nn.init.zeros_(self.mid_depth_gate.weight)
        for block in self.transformer.h:
            if block.attn.c_attn_gate is not None:
                torch.nn.init.zeros_(block.attn.c_attn_gate.weight)
            if block.attn_read_proj is not None:
                torch.nn.init.zeros_(block.attn_read_proj.weight)
            if block.mlp_read_proj is not None:
                torch.nn.init.zeros_(block.mlp_read_proj.weight)
            if block.attn_res_q is not None:
                torch.nn.init.zeros_(block.attn_res_q.weight)
            if block.mlp_res_q is not None:
                torch.nn.init.zeros_(block.mlp_res_q.weight)
            if block.attn_res_final_q is not None:
                torch.nn.init.zeros_(block.attn_res_final_q.weight)
        if self.gated_residual_readout is not None:
            torch.nn.init.zeros_(self.gated_residual_readout.weight)
        if self.v0_lambdas is not None:
            torch.nn.init.zeros_(self.v0_lambdas)
        if self.skip_lambdas is not None:
            torch.nn.init.zeros_(self.skip_lambdas)

        if self.config.rope_base is not None:
            head_dim = self.config.n_embd // self.config.n_head
            self.cos, self.sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)

        # Cast embeddings to COMPUTE_DTYPE: optimizer can tolerate reduced-precision
        # embeddings and it saves memory. Exception: fp16 requires fp32 embeddings
        # because GradScaler cannot unscale fp16 gradients.
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, device=None):
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        dtype = torch.float32
        base = self.config.rope_base
        fp32_max = torch.finfo(dtype).max
        if 1.0 <= base <= fp32_max:
            # Preserve the stock arithmetic for conventional bases.
            channel_range = torch.arange(0, head_dim, 2, dtype=dtype, device=device)
            inv_freq = 1.0 / (base ** (channel_range / head_dim))
        else:
            channels = range(0, head_dim, 2)
            if base < 1.0:
                # The highest channel has the largest inverse frequency. Bound
                # the rounded frequency and the phase at the last cached position.
                error = "rope_base produces a frequency or phase outside the finite FP32 range for this rotary cache"
                try:
                    fastest = base ** (-channels[-1] / head_dim)
                    last, fastest = struct.unpack("=ff", struct.pack("=ff", seq_len - 1, fastest))
                except (OverflowError, struct.error) as exc:
                    raise ValueError(error) from exc
                if fastest > fp32_max or last * fastest > fp32_max:
                    raise ValueError(error)
            # Compute each frequency before rounding it, so casting the base
            # itself to FP32 cannot turn it into zero or infinity.
            inv_freq = torch.tensor([base ** (-i / head_dim) for i in channels], dtype=dtype, device=device)
        # stride the time steps
        t = torch.arange(seq_len, dtype=dtype, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def _compute_window_sizes(self, config):
        """
        Compute per-layer window sizes for sliding window attention.

        Returns list of (left, right) tuples for FA3's window_size parameter:
        - left: how many tokens before current position to attend to (-1 = unlimited)
        - right: how many tokens after current position to attend to (0 for causal)

        Pattern string is tiled across layers. Final layer always gets L (full context).
        Characters: L=long (full context), S=short (quarter context)
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        # Map characters to window sizes
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128  # round quarter context up to a multiple of 128
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # Tile pattern across layers
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Final layer always gets full context
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def _ledger_attention_width(self, left, tokens):
        if left < 0:
            return tokens
        # A local left radius excludes the current key. Keep the long-window
        # ledger capped at the configured context as in the course baseline.
        return min(tokens, left + (left < self.config.sequence_len))

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        The course convention charges 12 * h * q * effective_seq_len for QK and AV
        across forward and backward. Use the maximum key count, including the current
        token, rather than a causal average or a count of physical kernel operations.
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 12 * h * q * sum(self._ledger_attention_width(left, t) for left, _ in self.window_sizes)
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def _active_matmul_params(self):
        """Executed matrix weight uses per token (stored + repeated - inactive MoE experts)."""
        return self.num_stored_matmul_params() + self._repeated_matmul_params - self._inactive_moe_matmul_params

    def num_matmul_params(self):
        """Matrix weight uses per token, including repeated shared projections and active MoE experts."""
        return self._active_matmul_params()

    def num_stored_matmul_params(self):
        """Distinct matrix weights, excluding embedding lookups and scalars."""
        # A graph subclass may register additional projections after GPT.__init__.
        if type(self) is not GPT:
            return self._count_linear_weights()
        return self._stored_matmul_params

    def _count_linear_weights(self):
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear))

    def estimate_decode_flops(self, context_len):
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over retained keys (including the current token).
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 4 * h * q * sum(self._ledger_attention_width(left, context_len) for left, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens):
        """Forward FLOPs to prefill a prompt, counting the causal pairs in each window."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        for left, _ in self.window_sizes:
            w = self._ledger_attention_width(left, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        return prefill_flops

    def kv_bytes_per_token(self):
        """Bytes to *store* one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize # the KV cache is kept in the compute dtype
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len):
        """Logical bytes of retained KV per decode step and row, not physical memory traffic."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        for left, _ in self.window_sizes:
            total += 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes * self._ledger_attention_width(left, context_len)
        return total

    def num_scaling_params(self):
        """
        Return detailed parameter counts for scaling law analysis.
        Different papers use different conventions:
        - Kaplan et al. excluded embedding parameters
        - Chinchilla included all parameters
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper)
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper)

        Returns a dict with counts for each parameter group, so downstream analysis
        can experiment with which combination gives the cleanest scaling laws.
        """
        # Count each group separately (mirrors the grouping in setup_optimizers)
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        if self.gated_residual_readout is not None:
            transformer_matrices += self.gated_residual_readout.weight.numel()
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        if self.mid_depth_gate is not None:
            scalars += self.mid_depth_gate.weight.numel()
        if self.v0_lambdas is not None:
            scalars += self.v0_lambdas.numel()
        if self.skip_lambdas is not None:
            scalars += self.skip_lambdas.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'value_embeds': value_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }

    @torch.no_grad()
    def update_moe_bias(self, gamma=1e-3):
        """Step-end auxiliary-loss-free load balancing (DeepSeek-V3 ALF-LB)."""
        moe_layers = [
            block.mlp for block in self.transformer.h
            if isinstance(block.mlp, SortedMoESwiGLU) and block.mlp._load_accum.device.type != "meta"
        ]
        if not moe_layers:
            return
        stacked = torch.stack([mlp._load_accum for mlp in moe_layers], dim=0)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM)
        has_load = (stacked.sum(dim=-1, keepdim=True) > 0).to(dtype=stacked.dtype)
        avg = stacked.mean(dim=-1, keepdim=True)
        delta = has_load * gamma * torch.sign(avg - stacked)
        for idx, mlp in enumerate(moe_layers):
            mlp.expert_bias.add_(delta[idx].to(dtype=mlp.expert_bias.dtype))
            mlp._load_accum.zero_()

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, scalar_lr=0.5, *, matrix_optimizer="muon"):
        # Your optimizer, for pretraining and SFT (README §5.3): every group is Muon ('muon', matrices only) or AdamW
        # ('adamw'); change the groups and their hyperparameters here. RL does not use this (nanochat/rl.py).
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        attn_res_params = []
        moe_router_params = []
        for block in self.transformer.h:
            if block.attn_res_q is not None:
                attn_res_params.append(block.attn_res_q.weight)
            if block.mlp_res_q is not None:
                attn_res_params.append(block.mlp_res_q.weight)
            if block.attn_res_final_q is not None:
                attn_res_params.append(block.attn_res_final_q.weight)
            if isinstance(block.mlp, SortedMoESwiGLU):
                moe_router_params.append(block.mlp.router.weight)
        special_h_ids = {id(p) for p in attn_res_params + moe_router_params}
        matrix_params = [p for p in self.transformer.h.parameters() if id(p) not in special_h_ids]
        if self.gated_residual_readout is not None:
            matrix_params.append(self.gated_residual_readout.weight)
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        small_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        if self.mid_depth_gate is not None:
            small_params.append(self.mid_depth_gate.weight)
        mem_scalar_params = []
        if self.v0_lambdas is not None:
            mem_scalar_params.append(self.v0_lambdas)
        if self.skip_lambdas is not None:
            mem_scalar_params.append(self.skip_lambdas)
        all_grouped = (
            matrix_params + embedding_params + lm_head_params + value_embeds_params
            + resid_params + x0_params + small_params
            + mem_scalar_params + attn_res_params + moe_router_params
        )
        assert len(list(self.parameters())) == len(all_grouped)
        assert len({id(p) for p in all_grouped}) == len(all_grouped)

        # Scale the stock embedding and unembedding rates by ∝1/√dmodel.
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the embedding and unembedding LRs ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit.
        # All AdamW groups MUST precede the Muon loop (base_train indexes param_groups[-1]).
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            {"kind": 'adamw', "params": lm_head_params, "lr": unembedding_lr * dmodel_lr_scale, "betas": (0.8, 0.96), "eps": 1e-10, "weight_decay": 0.01},
            {"kind": 'adamw', "params": embedding_params, "lr": embedding_lr * dmodel_lr_scale, "betas": (0.8, 0.995), "eps": 1e-10, "weight_decay": 0.001},
            {"kind": 'adamw', "params": value_embeds_params, "lr": embedding_lr * dmodel_lr_scale * 0.5, "betas": (0.8, 0.995), "eps": 1e-10, "weight_decay": 0.01},
            {"kind": 'adamw', "params": resid_params, "lr": scalar_lr * 0.01, "betas": (0.8, 0.95), "eps": 1e-10, "weight_decay": 0.05},
            {"kind": 'adamw', "params": x0_params, "lr": scalar_lr, "betas": (0.96, 0.95), "eps": 1e-10, "weight_decay": 0.0},  # higher beta1 for x0
            {"kind": 'adamw', "params": small_params, "lr": 0.2, "betas": (0.8, 0.95), "eps": 1e-10, "weight_decay": 0.0},
        ]
        if mem_scalar_params:
            param_groups.append({
                "kind": 'adamw', "params": mem_scalar_params, "lr": scalar_lr * 0.01,
                "betas": (0.8, 0.95), "eps": 1e-10, "weight_decay": 0.01,
            })
        if attn_res_params:
            param_groups.append({
                "kind": 'adamw', "params": attn_res_params, "lr": 0.01,
                "betas": (0.8, 0.95), "eps": 1e-10, "weight_decay": 0.01,
            })
        if moe_router_params:
            param_groups.append({
                "kind": 'adamw', "params": moe_router_params, "lr": unembedding_lr * dmodel_lr_scale,
                "betas": (0.9, 0.95), "eps": 1e-10, "weight_decay": 0.01,
            })
        if matrix_optimizer == "adamw":
            param_groups.append({
                "kind": 'adamw', "params": matrix_params, "lr": matrix_lr,
                "betas": (0.9, 0.95), "eps": 1e-10, "weight_decay": weight_decay,
            })
        elif matrix_optimizer == "muon":
            # Muon batches weights of the same shape for stacking.
            for shape in sorted({p.shape for p in matrix_params}):
                group_params = [p for p in matrix_params if p.shape == shape]
                param_groups.append({
                    "kind": 'muon', "params": group_params, "lr": matrix_lr,
                    "momentum": 0.95, "ns_steps": 5, "beta2": 0.9, "weight_decay": weight_decay,
                })
        else:
            raise ValueError(f"Unknown matrix optimizer: {matrix_optimizer}")

        adamw_sigs = {(p.shape, p.dtype) for g in param_groups if g["kind"] == "adamw" for p in g["params"]}
        muon_sigs = {(len(g["params"]), g["params"][0].shape, g["params"][0].dtype) for g in param_groups if g["kind"] == "muon"}
        _ensure_dynamo_cache_limit(max(len(adamw_sigs), len(muon_sigs)))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean',
                block_mask=None, doc_pos=None, doc_start=None):
        logits = self._forward_logits(idx, kv_cache, block_mask=block_mask, doc_pos=doc_pos, doc_start=doc_start)
        if targets is not None:
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=loss_reduction)
        return logits

    @property
    def diagnostic_loop_logits(self):
        # A stock graph is not recurrent; the diagnostic tool detects no hook.
        return self._diagnostic_loop_logits if self._loop_slots is not None else None

    @torch.inference_mode()
    def _diagnostic_loop_logits(self, tokens, *, passes, return_metrics=False):
        """Teacher-forced loop ablation; metrics are opt-in and do not affect logits."""
        if type(passes) is not int or passes not in (1, 2):
            raise ValueError("Loop diagnostics require one or two passes")
        observations = _LoopObservations([]) if return_metrics else None
        logits = self._forward_logits(tokens, None, skip_second_pass=passes == 1, loop_observations=observations)
        if observations is None:
            return logits
        scalars = [scalar for _, _, output, change in observations.visits for scalar in (output, change)]
        if observations.second_pass_delta_rms is not None:
            scalars.append(observations.second_pass_delta_rms)
        numbers = torch.stack(scalars).tolist()  # one batched host transfer for the arm
        visits = tuple(
            {"slot": slot, "matrix_owner": owner, "output_rms": numbers[2 * i], "residual_change_rms": numbers[2 * i + 1]}
            for i, (slot, owner, _, _) in enumerate(observations.visits)
        )
        return {
            "logits": logits,
            "logical_visits": visits,
            "visit_activation_rms": tuple(visit["output_rms"] for visit in visits if visit["slot"] in self._loop_slots),
            "second_pass_delta_rms": numbers[-1] if passes == 2 else None,
        }

    def _forward_logits(self, idx, kv_cache, *, skip_second_pass=False, loop_observations=None, defaults_observer=None,
                        block_mask=None, doc_pos=None, doc_start=None):
        """Optionally expose actual uncached Q/K operands and readout as read-only tensors."""
        if (block_mask is not None or doc_pos is not None or doc_start is not None) and kv_cache is not None:
            raise ValueError("doc-mask kwargs are incompatible with kv_cache")
        if defaults_observer is not None and kv_cache is not None:
            raise ValueError("Defaults observations require an uncached forward")
        _B, T = idx.size()

        cos_sin = None
        if self.cos is not None:
            # Rotary embeddings have shape (1, seq_len, 1, head_dim/2).
            assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
            assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
            assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
            if doc_pos is not None:
                cos_sin = self.cos[0, doc_pos], self.sin[0, doc_pos] # (B, T, 1, head_dim/2)
            elif kv_cache is not None and kv_cache.ragged:
                # Every row is at its own position in batched generation.
                pos = kv_cache.cache_seqlens.long().unsqueeze(1) + torch.arange(T, device=idx.device).unsqueeze(0) # (B, T)
                cos_sin = self.cos[0, pos], self.sin[0, pos] # (B, T, 1, head_dim/2)
            else:
                T0 = 0 if kv_cache is None else kv_cache.get_pos()
                cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]

        # Embed the tokens
        x = self.transformer.wte(idx) # embed current token
        x = x.to(COMPUTE_DTYPE) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        x = norm(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        first = x[:, :1]
        if kv_cache is None:
            assert T > 1, "Training forward pass should have T > 1"
        else:
            # Capture the pre-smear embedding for the next decode or chunk.
            prev_embedding = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if prev_embedding is not None:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(first[..., :24]))
                first = first + gate * prev_embedding
        if T > 1:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            if doc_start is not None:
                gate = gate * (~doc_start[:, 1:]).to(x.dtype).unsqueeze(-1)
            x = torch.cat([first, x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            x = first

        # Forward the trunk of the Transformer
        x0 = x  # save initial normalized embedding for x0 residual
        n_layer = self.config.n_layer
        backout_layer = n_layer // 2  # cache at halfway point
        x_backout = x
        blocks = self.transformer.h
        block_sources = self.block_sources
        value_embeds = self.value_embeds
        read_layer = self.mid_depth_read_layer
        use_v0 = self.v0_lambdas is not None
        v0_holder = [] if use_v0 else None
        if self.config.gated_residual:
            branches = [x0, x0, x0, x0]
            for i, block in enumerate(blocks):
                key = str(i)
                ve = value_embeds[key](idx).to(x.dtype) if key in value_embeds else None
                # Attention sublayer (s = 2 * i)
                R = torch.stack(branches, dim=2)
                logits_a = block.attn_read_proj(norm(R.mean(dim=2)))
                weights_a = F.softmax(logits_a, dim=-1).unsqueeze(-1)
                h_in_a = (weights_a * R).sum(dim=2)
                v0_arg = v0_holder[0] if (use_v0 and i > 0 and not has_ve(i, n_layer)) else None
                v0_lam = self.v0_lambdas[i] if v0_arg is not None else None
                cap_v0 = v0_holder if (use_v0 and i == 0) else None
                delta_a = block.attn(norm(h_in_a), ve, cos_sin, self.window_sizes[i], kv_cache, None, defaults_observer,
                                     v0=v0_arg, v0_lambda=v0_lam, capture_v0=cap_v0, block_mask=block_mask)
                idx_a = (2 * i) % 4
                branches[idx_a] = branches[idx_a] + delta_a
                # MLP sublayer (s = 2 * i + 1)
                R = torch.stack(branches, dim=2)
                logits_m = block.mlp_read_proj(norm(R.mean(dim=2)))
                weights_m = F.softmax(logits_m, dim=-1).unsqueeze(-1)
                h_in_m = (weights_m * R).sum(dim=2)
                delta_m = block.mlp(norm(h_in_m))
                idx_m = (2 * i + 1) % 4
                branches[idx_m] = branches[idx_m] + delta_m
                if i == backout_layer:
                    x_backout = (branches[0] + branches[1] + branches[2] + branches[3]) * 0.25
            R = torch.stack(branches, dim=2)
            logits_f = self.gated_residual_readout(norm(R.mean(dim=2)))
            weights_f = F.softmax(logits_f, dim=-1).unsqueeze(-1)
            x = (weights_f * R).sum(dim=2)
            # Keep bypassed stock scalars in autograd with exact +0.0 so strict checkpointing & optim never see None grads.
            x = x + 0.0 * (self.resid_lambdas.sum() + self.x0_lambdas.sum()).to(x.dtype)
        elif self.config.attn_res_blocks > 0:
            completed = [x0]
            partial_block = None
            block_ends = self._attn_res_block_ends
            attn_res_scale = self.config.n_embd ** -0.5
            for i, block in enumerate(blocks):
                key = str(i)
                ve = value_embeds[key](idx).to(x.dtype) if key in value_embeds else None
                # Attention sublayer (s = 2 * i)
                s_a = 2 * i
                if block.attn_res_q is None:
                    h_in_a = completed[0]
                else:
                    sources_a = completed if partial_block is None else completed + [partial_block]
                    V_a = torch.stack(sources_a, dim=0)
                    logits_a = block.attn_res_q(norm(V_a)).squeeze(-1) * attn_res_scale
                    alpha_a = F.softmax(logits_a, dim=0)
                    h_in_a = (alpha_a.unsqueeze(-1) * V_a).sum(dim=0)
                v0_arg = v0_holder[0] if (use_v0 and i > 0 and not has_ve(i, n_layer)) else None
                v0_lam = self.v0_lambdas[i] if v0_arg is not None else None
                cap_v0 = v0_holder if (use_v0 and i == 0) else None
                delta_a = block.attn(norm(h_in_a), ve, cos_sin, self.window_sizes[i], kv_cache, None, defaults_observer,
                                     v0=v0_arg, v0_lambda=v0_lam, capture_v0=cap_v0, block_mask=block_mask)
                partial_block = delta_a if partial_block is None else partial_block + delta_a
                if s_a in block_ends:
                    completed.append(partial_block)
                    partial_block = None
                # MLP sublayer (s = 2 * i + 1)
                s_m = 2 * i + 1
                sources_m = completed if partial_block is None else completed + [partial_block]
                V_m = torch.stack(sources_m, dim=0)
                logits_m = block.mlp_res_q(norm(V_m)).squeeze(-1) * attn_res_scale
                alpha_m = F.softmax(logits_m, dim=0)
                h_in_m = (alpha_m.unsqueeze(-1) * V_m).sum(dim=0)
                delta_m = block.mlp(norm(h_in_m))
                partial_block = delta_m if partial_block is None else partial_block + delta_m
                if s_m in block_ends:
                    completed.append(partial_block)
                    partial_block = None
                if i == backout_layer:
                    x_backout = h_in_m
            V_f = torch.stack(completed, dim=0)
            logits_f = blocks[-1].attn_res_final_q(norm(V_f)).squeeze(-1) * attn_res_scale
            alpha_f = F.softmax(logits_f, dim=0)
            x = (alpha_f.unsqueeze(-1) * V_f).sum(dim=0)
            x = x + 0.0 * (self.resid_lambdas.sum() + self.x0_lambdas.sum()).to(x.dtype)
        else:
            use_unet = self.skip_lambdas is not None
            unet_half = n_layer // 2
            unet_saved = [] if use_unet else None
            if loop_observations is not None:
                cycle_start = (self._loop_slots.start + self._loop_slots.stop) // 2
                cycle_end = self._loop_slots.stop - 1
            for i, block in enumerate(blocks):
                source = block_sources[i]
                if skip_second_pass and i != source:
                    if i == backout_layer:
                        x_backout = x  # use the residual entering the bypassed backout slot
                    continue
                if loop_observations is not None:
                    visit_input = x.float()  # residual before this slot's scale and x0 blend
                    if i == cycle_start:
                        cycle_input = visit_input
                x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
                if i == read_layer:
                    score = self.mid_depth_gate(x_backout - x) * self.mid_depth_gate_scale
                    x = x + (0.2 * torch.tanh(score)) * x_backout
                key = str(i)
                ve = value_embeds[key](idx).to(x.dtype) if key in value_embeds else None
                v0_arg = v0_holder[0] if (use_v0 and i > 0 and not has_ve(i, n_layer)) else None
                v0_lam = self.v0_lambdas[i] if v0_arg is not None else None
                cap_v0 = v0_holder if (use_v0 and i == 0) else None
                x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache, None if i == source else blocks[source],
                          defaults_observer, v0=v0_arg, v0_lambda=v0_lam, capture_v0=cap_v0, block_mask=block_mask)
                if use_unet:
                    if i < unet_half:
                        unet_saved.append(x)
                    elif i >= n_layer - unet_half:
                        mirror = n_layer - 1 - i
                        x = x + self.skip_lambdas[mirror].to(x.dtype) * unet_saved[mirror]
                if loop_observations is not None:
                    visit_output = x.float()
                    loop_observations.visits.append((i, source, _rms(visit_output), _rms(visit_output - visit_input)))
                    if i == cycle_end:
                        loop_observations.second_pass_delta_rms = _rms(visit_output - cycle_input)
                if i == backout_layer:
                    x_backout = x
        if kv_cache is not None:
            kv_cache.advance(T)
        # Subtract mid-layer residual to remove low-level features before logit projection
        x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)

        # Crop and cast the readout without retaining the padded projection
        # through the soft cap when the projection is in a lower precision.
        raw = self.lm_head(x)[..., :self.config.vocab_size].float()
        softcap = self.config.logit_softcap
        effective = raw if softcap is None else softcap * torch.tanh(raw / softcap)
        if defaults_observer is not None:
            defaults_observer.logits(raw, effective)
        return effective

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
