"""
GPT decoder-only Transformer: the nanochat starter's model, plus the two options of our delivered
model (d16, width 768, 6 heads, window "L", mlp_type="swiglu", attn_res_blocks=8).

Notable features:
- rotary embeddings (and no positional embeddings), QK RMSNorm, untied token embedding and lm_head
- MLP: the starter's relu^2, or SwiGLU (GPTConfig.mlp_type, see class MLP)
- Block Attention Residuals (GPTConfig.attn_res_blocks, see GPT._attn_res_trunk): every sublayer
  reads a learned softmax mix of the earlier block outputs instead of one residual stream
- Group-Query Attention (GQA), sliding-window patterns ("L" / "S"), Flash Attention 3 on Hopper
  GPUs with an SDPA fallback
- per-document attention for packed SFT rows (build_sft_doc_mask_kwargs)
- FLOP and parameter counts (estimate_flops, num_scaling_params) used for the compute budget

The default GPTConfig is the starter's model, weight for weight. The model is built by
scripts/base_train.py and nanochat/checkpoint_manager.py; scripts/check_flops.py and
scripts/plan_budget.py price it.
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

MLP_TYPES = ("relu2", "swiglu")
# The SwiGLU width is rounded up to a multiple of 64 for the tensor cores
SWIGLU_WIDTH_MULTIPLE = 64
# AdamW learning rate and weight decay of the AttnRes queries, set by hand. AdamW rather than
# Muon, which would turn the update of a 1 x n_embd matrix into a fixed-norm vector.
ATTN_RES_LR = 0.01
ATTN_RES_WEIGHT_DECAY = 0.01
# GPTConfig fields of architectures that this code does not build. They stay so that every saved
# checkpoint config loads with GPTConfig(**model_config), and must hold their default value.
UNUSED_CONFIG_FIELDS = (
    "shared_depth", "mid_depth_read", "full_depth_cycle", "laplacian_heads", "attn_gate",
    "gated_residual", "v0_residual", "unet_skips",
    "moe_experts", "moe_top_k", "moe_shared_width", "moe_expert_width", "moe_dense_layer0",
)

_COMPILED_CREATE_BLOCK_MASK = None


def _get_compiled_create_block_mask():
    """FlexAttention's create_block_mask, compiled once (it is slow in eager mode)."""
    global _COMPILED_CREATE_BLOCK_MASK
    if _COMPILED_CREATE_BLOCK_MASK is None:
        from torch.nn.attention.flex_attention import create_block_mask
        _COMPILED_CREATE_BLOCK_MASK = torch.compile(create_block_mask)
    return _COMPILED_CREATE_BLOCK_MASK


def build_sft_doc_mask_kwargs(x: torch.Tensor, bos_id: int) -> dict[str, Any]:
    """Build per-document isolation kwargs (`block_mask`, `doc_pos`, `doc_start`) for SFT.

    Every <|bos|> starts a new document: tokens attend only inside their document, rotary
    positions restart at 0 and the smear does not cross the boundary. Runs outside
    `torch.compile(model, dynamic=False)` once per microbatch, with tensor operations only (no
    host synchronization). On CUDA the mask is a FlexAttention BlockMask, on CPU a boolean
    (B, 1, T, T) mask for SDPA.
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
    """Raise Dynamo's cache size limit to at least `required` compiled variants.

    The fixed nanochat/optim.py compiles its AdamW and Muon steps with dynamic=False and
    fullgraph=True: one variant per parameter shape and dtype, more than Dynamo's default of 8
    for some models (e.g. GQA or the AttnRes queries).
    """
    limit = torch._dynamo.config.cache_size_limit
    if required > limit:
        torch._dynamo.config.cache_size_limit = max(limit, required + 8)


def _validate_qk_scale(value, dtype):
    """Reject gains that underflow or overflow even for a unit Q/K activation."""
    limits = torch.finfo(dtype)
    if type(value) not in (int, float) or not limits.tiny <= value <= limits.max:
        raise ValueError(f"qk_scale must fit the normal {dtype} range")


def _validated_number(name, value, *, allow_none, allow_zero):
    """Return `value` as a float after checking that it is a usable finite number (or None)."""
    if value is None and allow_none:
        return None
    usable = type(value) in (int, float) and 0 <= value <= float_info.max
    if not usable or (value == 0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        suffix = " or None" if allow_none else ""
        raise ValueError(f"{name} must be a {requirement} finite number{suffix}")
    if name == "qk_scale":
        _validate_qk_scale(value, torch.float32)
    elif name != "rope_base" and value != 0:
        limits = torch.finfo(torch.float32)
        # Avoid subnormal flushing and, for the soft cap, overflow when a backend forms the
        # reciprocal before multiplying.
        if not limits.tiny <= value <= limits.max:
            raise ValueError(f"{name} must fit the normal FP32 range when nonzero")
    return float(value)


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
    # MLP of every block: "relu2" (the starter's) or "swiglu" (see class MLP)
    mlp_type: str = "relu2"
    shared_depth: bool = False  # unused (UNUSED_CONFIG_FIELDS)
    mid_depth_read: bool = False  # unused
    full_depth_cycle: bool = False  # unused
    laplacian_heads: int = 0  # unused
    # The starter's constants as options, at the starter's values: rotary base (None: no
    # rotation), QK RMSNorm and the gain applied to Q and K, init std of the attention and MLP
    # output projections (0: zeros), logit soft cap (None: raw FP32 logits)
    rope_base: float | None = 100000.0
    qk_norm: bool = True
    qk_scale: float = 1.2
    attn_output_init_std: float = 0.0
    mlp_output_init_std: float = 0.0
    logit_softcap: float | None = 15.0
    attn_gate: str = "none"  # unused
    gated_residual: bool = False  # unused
    # Blocks of Block Attention Residuals over the 2 * n_layer sublayers (see
    # GPT._attn_res_trunk); 0 keeps the starter's residual stream
    attn_res_blocks: int = 0
    v0_residual: bool = False  # unused
    unet_skips: bool = False  # unused
    moe_experts: int = 0  # unused
    moe_top_k: int = 2  # unused
    moe_shared_width: int = 1024  # unused
    moe_expert_width: int = 512  # unused
    moe_dense_layer0: bool = True  # unused

    def __post_init__(self):
        """Check the option values and store the numeric ones as floats."""
        changed = [name for name in UNUSED_CONFIG_FIELDS
                   if getattr(self, name) != self.__dataclass_fields__[name].default]
        if changed:
            raise ValueError(f"These GPTConfig fields are not used by this model code and must keep "
                             f"their default value: {', '.join(changed)}")
        if self.mlp_type not in MLP_TYPES:
            raise ValueError(f"Unknown MLP type: {self.mlp_type}")
        blocks = self.attn_res_blocks
        if type(blocks) is not int or not 0 <= blocks <= 2 * self.n_layer:
            raise ValueError("attn_res_blocks must be an integer between 0 and 2 * n_layer")
        if type(self.qk_norm) is not bool:
            raise ValueError("qk_norm must be a boolean")
        for name, allow_none, allow_zero in (
            ("rope_base", True, False),
            ("qk_scale", False, False),
            ("attn_output_init_std", False, True),
            ("mlp_output_init_std", False, True),
            ("logit_softcap", True, False),
        ):
            value = _validated_number(name, getattr(self, name), allow_none=allow_none,
                                      allow_zero=allow_zero)
            setattr(self, name, value)


# Defaults of the architecture options shared by base_train, check_flops and plan_budget (the
# starter's d12 with full-context windows); the keys are the argparse destinations
MODEL_ARCHITECTURE_DEFAULTS = {
    "depth": 12,
    "aspect_ratio": 64,
    "head_dim": 128,
    "max_seq_len": 1024,
    "window_pattern": "L",
    "n_kv_head": None,
    "mlp_type": "relu2",
    "rope_base": GPTConfig.rope_base,
    "qk_norm": GPTConfig.qk_norm,
    "qk_scale": GPTConfig.qk_scale,
    "attn_output_init_std": GPTConfig.attn_output_init_std,
    "mlp_output_init_std": GPTConfig.mlp_output_init_std,
    "logit_softcap": GPTConfig.logit_softcap,
    "attn_res_blocks": GPTConfig.attn_res_blocks,
}


def _float_or_none(value):
    """argparse type: a float, or None for the string 'none'."""
    return None if value.lower() == "none" else float(value)


def add_model_architecture_arguments(parser, **defaults):
    """Register the same architecture options for training and measurement."""
    defaults = _architecture_options(defaults)
    add = parser.add_argument
    add("--depth", type=int, default=defaults["depth"], help="number of Transformer layers")
    add("--aspect-ratio", type=int, default=defaults["aspect_ratio"],
        help="model_dim = depth * aspect_ratio before head alignment")
    add("--head-dim", type=int, default=defaults["head_dim"], help="attention head width")
    add("--max-seq-len", type=int, default=defaults["max_seq_len"], help="maximum context length")
    add("--window-pattern", default=defaults["window_pattern"],
        help="sliding-window pattern: L=full, S=quarter context (use S with Flash Attention 3)")
    add("--n-kv-head", type=int, default=defaults["n_kv_head"],
        help="number of KV heads (default: one per query head)")
    add("--mlp-type", choices=MLP_TYPES, default=defaults["mlp_type"],
        help="ReLU² or 64-aligned SwiGLU")
    add("--rope-base", type=_float_or_none, default=defaults["rope_base"],
        help="rotary frequency base, or 'none' to disable rotation")
    add("--qk-norm", action=BooleanOptionalAction, default=defaults["qk_norm"],
        help="RMS-normalize each query and key head")
    add("--qk-scale", type=float, default=defaults["qk_scale"],
        help="scale applied separately to queries and keys")
    add("--attn-output-init-std", type=float, default=defaults["attn_output_init_std"],
        help="attention output projection init standard deviation (0 means zeros)")
    add("--mlp-output-init-std", type=float, default=defaults["mlp_output_init_std"],
        help="MLP output projection init standard deviation (0 means zeros)")
    add("--logit-softcap", type=_float_or_none, default=defaults["logit_softcap"],
        help="final logit soft cap, or 'none' for raw FP32 logits")
    add("--attn-res-blocks", type=int, default=defaults["attn_res_blocks"],
        help="number of blocks of Block Attention Residuals (0 disables)")


def _architecture_options(overrides):
    """MODEL_ARCHITECTURE_DEFAULTS updated with `overrides`, refusing unknown names."""
    unknown = overrides.keys() - MODEL_ARCHITECTURE_DEFAULTS.keys()
    if unknown:
        raise TypeError(f"Unknown architecture fields: {', '.join(sorted(unknown))}")
    return {**MODEL_ARCHITECTURE_DEFAULTS, **overrides}


def build_model_config(*, vocab_size: int = 32768, **architecture: Any) -> GPTConfig:
    """Resolve base-train-style options to the exact checkpoint model configuration."""
    spec = _architecture_options(architecture)
    depth, aspect_ratio, head_dim, seq_len = (
        spec[k] for k in ("depth", "aspect_ratio", "head_dim", "max_seq_len"))
    if min(depth, aspect_ratio, head_dim, seq_len) <= 0 or head_dim % 2:
        raise ValueError("Depth, aspect ratio and context must be positive, "
                         "and head width must be positive and even")
    n_head = -(-depth * aspect_ratio // head_dim)  # model_dim rounded up to whole heads
    n_kv_head = n_head if spec["n_kv_head"] is None else spec["n_kv_head"]
    if n_kv_head <= 0 or n_head % n_kv_head:
        raise ValueError(f"KV head count {n_kv_head} must be a positive divisor "
                         f"of {n_head} query heads")
    return GPTConfig(
        sequence_len=seq_len, vocab_size=vocab_size, n_layer=depth, n_embd=n_head * head_dim,
        n_head=n_head, n_kv_head=n_kv_head, window_pattern=spec["window_pattern"],
        mlp_type=spec["mlp_type"], rope_base=spec["rope_base"], qk_norm=spec["qk_norm"],
        qk_scale=spec["qk_scale"], attn_output_init_std=spec["attn_output_init_std"],
        mlp_output_init_std=spec["mlp_output_init_std"], logit_softcap=spec["logit_softcap"],
        attn_res_blocks=spec["attn_res_blocks"],
    )


def model_architecture_argv(**architecture: Any) -> list[str]:
    """Render base_train flags for `architecture`, listing only the options off their default."""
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
    """Resolve the starter's d12 scaling anchor at the run's shape settings."""
    return build_model_config(
        aspect_ratio=aspect_ratio, head_dim=config.n_embd // config.n_head,
        max_seq_len=config.sequence_len, window_pattern=config.window_pattern,
        vocab_size=config.vocab_size,
    )


def _adamw_group(params, lr, betas, weight_decay):
    """A MuonAdamW parameter group trained by AdamW, with every field explicit."""
    return {"kind": "adamw", "params": params, "lr": lr, "betas": betas, "eps": 1e-10,
            "weight_decay": weight_decay}


def norm(x):
    return F.rms_norm(x, (x.size(-1),)) # note that this will run in bf16, seems ok

class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


class _ZeroInitLinear(Linear):
    """A Linear that starts at zero.

    Unlike nn.Linear it draws nothing from the global random generator when it is built, so
    adding these layers leaves every random draw of the starter's weights unchanged.
    """
    def reset_parameters(self):
        nn.init.zeros_(self.weight)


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


def _document_attention(q, k, v, block_mask, window_size):
    """Causal attention restricted to each packed document, by `block_mask` (full windows only).

    q is (B, T, H, D) and k, v are (B, T, H_kv, D); returns (B, T, H, D). On CUDA the mask is a
    FlexAttention BlockMask, on CPU a boolean tensor for SDPA (see build_sft_doc_mask_kwargs).
    """
    if window_size[0] >= 0 and window_size[0] < q.size(1):
        raise ValueError("block_mask does not support sliding window attention")
    q_bhtd, k_bhtd, v_bhtd = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q_bhtd.size(1) != k_bhtd.size(1)
    if q.is_cuda and not isinstance(block_mask, torch.Tensor):
        from torch.nn.attention.flex_attention import flex_attention
        y = flex_attention(q_bhtd, k_bhtd, v_bhtd, block_mask=block_mask, enable_gqa=enable_gqa)
    else:
        y = F.scaled_dot_product_attention(
            q_bhtd, k_bhtd, v_bhtd, attn_mask=block_mask, is_causal=False, enable_gqa=enable_gqa
        )
    return y.transpose(1, 2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.qk_norm = config.qk_norm
        self.qk_scale = config.qk_scale
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, kv_cache, block_mask=None):
        """Attention output (B, T, C) of x (B, T, C); `block_mask` keeps packed documents apart."""
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 3)
            v = v + gate.unsqueeze(-1) * ve

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding, then
        # QK norm and the gain (split between Q and K) that sharpens attention
        if cos_sin is not None:
            cos, sin = cos_sin
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.qk_norm:
            q, k = norm(q), norm(k)
        if self.qk_scale != 1.0:
            q = q * self.qk_scale
            k = k * self.qk_scale

        # Flash Attention (FA3 or SDPA fallback)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is not None:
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
        elif block_mask is not None:
            # Packed SFT rows: causal attention inside each document only
            y = _document_attention(q, k, v, block_mask, window_size)
        else:
            # Training: causal attention with optional sliding window
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    """
    The MLP of a block, chosen by config.mlp_type:
    - "relu2": c_proj(relu(c_fc(x))^2), width 4 * n_embd (the starter's).
    - "swiglu": c_proj(silu(c_gate(x)) * c_fc(x)), the gated MLP of Shazeer 2020, "GLU Variants
      Improve Transformer", https://arxiv.org/abs/2002.05202. Its width is 8/3 * n_embd, rounded
      up to a multiple of SWIGLU_WIDTH_MULTIPLE: three matrices then hold the parameters of the
      two of "relu2", so the FLOPs per token stay the same, exactly at width 768
      (3 x 768 x 2048 = 2 x 768 x 3072).
    """
    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        swiglu = config.mlp_type == "swiglu"
        width = 4 * d
        if swiglu:
            multiple = SWIGLU_WIDTH_MULTIPLE
            width = (8 * d // 3 + multiple - 1) // multiple * multiple
        self.c_fc = Linear(d, width, bias=False)
        self.c_gate = Linear(d, width, bias=False) if swiglu else None
        self.c_proj = Linear(width, d, bias=False)

    def forward(self, x):
        up = self.c_fc(x)
        if self.c_gate is None:
            x = F.relu(up).square()
        else:
            x = F.silu(self.c_gate(x)) * up
        return self.c_proj(x)


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        # Block Attention Residuals: one learned query (a 1 x n_embd matrix) per sublayer that
        # reads the depth sources, none for the first sublayer (its only source is the
        # embedding), and one more in the last block for the final readout
        self.attn_res_q = None
        self.mlp_res_q = None
        self.attn_res_final_q = None
        if config.attn_res_blocks > 0:
            if layer_idx > 0:
                self.attn_res_q = _ZeroInitLinear(config.n_embd, 1, bias=False)
            self.mlp_res_q = _ZeroInitLinear(config.n_embd, 1, bias=False)
            if layer_idx == config.n_layer - 1:
                self.attn_res_final_q = _ZeroInitLinear(config.n_embd, 1, bias=False)

    def forward(self, x, ve, cos_sin, window_size, kv_cache, block_mask=None):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache, block_mask=block_mask)
        x = x + self.mlp(norm(x))
        return x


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
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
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
        # Matrix weights used per token. Counted once here: FP8 training later swaps the Linear
        # classes but not the weights. Each AttnRes query (stored once) multiplies its k sources,
        # i.e. k uses of its n_embd weights per token, so k - 1 uses are added.
        self._stored_matmul_params = sum(
            m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear))
        self._attn_res_extra_matmul_params = 0
        if config.attn_res_blocks > 0:
            self._attn_res_block_ends, sublayer_ks, final_k = _attn_res_schedule(
                config.n_layer, config.attn_res_blocks)
            extra_uses = sum(k - 1 for k in sublayer_ks) + (final_k - 1)
            self._attn_res_extra_matmul_params = config.n_embd * extra_uses
        # wte and value_embeds are cast to COMPUTE_DTYPE in init_weights(): up to 2 more variants
        _ensure_dynamo_cache_limit(len({p.shape for p in self.parameters()}) + 2)
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute is enough
        cos, sin = None, None
        if config.rope_base is not None:
            cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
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
            attn.c_proj:     zeros, or normal with config.attn_output_init_std
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_gate:      uniform, std=1/sqrt(n_embd) (SwiGLU only)
            mlp.c_proj:      zeros, or normal with config.mlp_output_init_std
            AttnRes queries: zeros (every sublayer starts from the plain mean of its sources)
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
        # Nonzero output projections draw from their own generators, seeded from the run seed and a
        # fixed name, so that turning them on leaves every other draw of the starter intact.
        attn_std = self.config.attn_output_init_std
        mlp_std = self.config.mlp_output_init_std
        attn_rng = self._named_generator(b"attn_out", attn_std)
        mlp_rng = self._named_generator(b"mlp_out", mlp_std)
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            self._init_output_projection(block.attn.c_proj.weight, attn_std, attn_rng)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x init scale for c_fc
            if block.mlp.c_gate is not None:
                torch.nn.init.uniform_(block.mlp.c_gate.weight, -s * 0.4, s * 0.4)
            self._init_output_projection(block.mlp.c_proj.weight, mlp_std, mlp_rng)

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

        # AttnRes queries start at zero, after all the starter's random draws
        for block in self.transformer.h:
            for query in (block.attn_res_q, block.mlp_res_q, block.attn_res_final_q):
                if query is not None:
                    torch.nn.init.zeros_(query.weight)

        # Rotary embeddings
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

    def _named_generator(self, name, std):
        """A generator seeded from the run seed and `name`, or None when `std` is 0 (zeros)."""
        if not std:
            return None
        seed = torch.initial_seed() ^ int.from_bytes(name, "little")
        return torch.Generator(device=self.get_device()).manual_seed(seed)

    @staticmethod
    def _init_output_projection(weight, std, rng):
        """Zeros (the starter's init) when rng is None, otherwise normal with `std`."""
        if rng is None:
            torch.nn.init.zeros_(weight)
        else:
            torch.nn.init.normal_(weight, std=std, generator=rng)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, device=None):
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        dtype = torch.float32
        base = self.config.rope_base
        if 1.0 <= base <= torch.finfo(dtype).max:
            # stride the channels (the starter's arithmetic for conventional bases)
            channel_range = torch.arange(0, head_dim, 2, dtype=dtype, device=device)
            inv_freq = 1.0 / (base ** (channel_range / head_dim))
        else:
            inv_freq = self._unusual_base_inverse_frequencies(base, seq_len, head_dim, device)
        # stride the time steps
        t = torch.arange(seq_len, dtype=dtype, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    @staticmethod
    def _unusual_base_inverse_frequencies(base, seq_len, head_dim, device):
        """FP32 inverse frequencies for a rotary base below 1 or above the FP32 range.

        Each frequency is computed in float64 before rounding, so casting the base itself to FP32
        cannot turn it into zero or infinity. Below 1 the highest channel has the largest
        frequency: it and the phase at the last cached position must stay finite in FP32.
        """
        channels = range(0, head_dim, 2)
        fp32_max = torch.finfo(torch.float32).max
        if base < 1.0:
            error = ("rope_base produces a frequency or phase outside the finite FP32 range "
                     "for this rotary cache")
            try:
                fastest = base ** (-channels[-1] / head_dim)
                last, fastest = struct.unpack("=ff", struct.pack("=ff", seq_len - 1, fastest))
            except (OverflowError, struct.error) as exc:
                raise ValueError(error) from exc
            if fastest > fp32_max or last * fastest > fp32_max:
                raise ValueError(error)
        return torch.tensor([base ** (-i / head_dim) for i in channels], dtype=torch.float32,
                            device=device)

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
        short_window = -(-long_window // 4 // 128) * 128  # ceil to FA3 tile size (2048 -> 768)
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
        """Keys attended by the last of `tokens` positions in a layer with left window `left`."""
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
        keys = sum(self._ledger_attention_width(left, t) for left, _ in self.window_sizes)
        attn_flops = 12 * h * q * keys
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self):
        """Matrix weight uses per token: a Linear weight once, an AttnRes query once per source."""
        return self._stored_matmul_params + self._attn_res_extra_matmul_params

    def num_stored_matmul_params(self):
        """Distinct matrix weights, excluding embedding lookups and scalars."""
        return self._stored_matmul_params

    def estimate_decode_flops(self, context_len):
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over retained keys (including the current token).
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        keys = sum(self._ledger_attention_width(left, context_len) for left, _ in self.window_sizes)
        attn_flops = 4 * h * q * keys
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
            width = self._ledger_attention_width(left, context_len)
            total += 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes * width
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
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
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

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, scalar_lr=0.5, *, matrix_optimizer="muon"):
        """The MuonAdamW optimizer of pretraining and SFT, with every parameter in one group."""
        # Your optimizer, for pretraining and SFT (README §5.3): every group is Muon ('muon', matrices only) or AdamW
        # ('adamw'); change the groups and their hyperparameters here. RL does not use this (nanochat/rl.py).
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        attn_res_params = [
            query.weight
            for block in self.transformer.h
            for query in (block.attn_res_q, block.mlp_res_q, block.attn_res_final_q)
            if query is not None
        ]
        attn_res_ids = {id(p) for p in attn_res_params}
        matrix_params = [p for p in self.transformer.h.parameters() if id(p) not in attn_res_ids]
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        all_grouped = (matrix_params + embedding_params + lm_head_params + value_embeds_params
                       + resid_params + x0_params + smear_params + attn_res_params)
        assert len(list(self.parameters())) == len(all_grouped)
        assert len({id(p) for p in all_grouped}) == len(all_grouped)

        # Scale the stock embedding and unembedding rates by ∝1/√dmodel.
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the embedding and unembedding LRs ∝1/√({model_dim}/768) = "
               f"{dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit.
        # All AdamW groups MUST precede the matrix groups (base_train indexes param_groups[-1]).
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            _adamw_group(lm_head_params, unembedding_lr * dmodel_lr_scale, (0.8, 0.96), 0.01),
            _adamw_group(embedding_params, embedding_lr * dmodel_lr_scale, (0.8, 0.995), 0.001),
            _adamw_group(value_embeds_params, embedding_lr * dmodel_lr_scale * 0.5, (0.8, 0.995),
                         0.01),
            _adamw_group(resid_params, scalar_lr * 0.01, (0.8, 0.95), 0.05),
            _adamw_group(x0_params, scalar_lr, (0.96, 0.95), 0.0),  # higher beta1 for x0
            _adamw_group(smear_params, 0.2, (0.8, 0.95), 0.0),
        ]
        if attn_res_params:
            param_groups.append(_adamw_group(attn_res_params, ATTN_RES_LR, (0.8, 0.95),
                                             ATTN_RES_WEIGHT_DECAY))
        if matrix_optimizer == "adamw":
            param_groups.append(_adamw_group(matrix_params, matrix_lr, (0.9, 0.95), weight_decay))
        elif matrix_optimizer == "muon":
            # Muon groups (matrix params, grouped by shape for stacking)
            for shape in sorted({p.shape for p in matrix_params}):
                group_params = [p for p in matrix_params if p.shape == shape]
                param_groups.append({
                    "kind": "muon", "params": group_params, "lr": matrix_lr,
                    "momentum": 0.95, "ns_steps": 5, "beta2": 0.9, "weight_decay": weight_decay,
                })
        else:
            raise ValueError(f"Unknown matrix optimizer: {matrix_optimizer}")

        adamw_sigs = {(p.shape, p.dtype)
                      for g in param_groups if g["kind"] == "adamw" for p in g["params"]}
        muon_sigs = {(len(g["params"]), g["params"][0].shape, g["params"][0].dtype)
                     for g in param_groups if g["kind"] == "muon"}
        _ensure_dynamo_cache_limit(max(len(adamw_sigs), len(muon_sigs)))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean',
                block_mask=None, doc_pos=None, doc_start=None):
        """
        Logits (B, T, vocab_size) of the token ids idx (B, T), or the cross-entropy loss against
        targets (ignore index -1). block_mask, doc_pos and doc_start come from
        build_sft_doc_mask_kwargs and keep the documents packed in one row apart.
        """
        doc_mask = block_mask is not None or doc_pos is not None or doc_start is not None
        if kv_cache is not None and doc_mask:
            raise ValueError("doc-mask kwargs are incompatible with kv_cache")
        T = idx.size(1)
        cos_sin = self._rotary_for_positions(idx, kv_cache, doc_pos)
        x = self._embed_and_smear(idx, kv_cache, doc_start)

        # Forward the trunk of the Transformer
        if self.config.attn_res_blocks > 0:
            x, x_backout = self._attn_res_trunk(x, idx, cos_sin, kv_cache, block_mask)
        else:
            x, x_backout = self._residual_trunk(x, idx, cos_sin, kv_cache, block_mask)
        if kv_cache is not None:
            kv_cache.advance(T)

        # Subtract mid-layer residual to remove low-level features before logit projection
        x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)

        # Forward the lm_head (compute logits): crop the padding, then switch to fp32 for the
        # logit softcap and the loss
        logits = self.lm_head(x)[..., :self.config.vocab_size].float() # (B, T, vocab_size)
        softcap = self.config.logit_softcap
        if softcap is not None:
            logits = softcap * torch.tanh(logits / softcap) # smoothly cap to [-softcap, softcap]

        if targets is not None:
            # training: given the targets, compute and return the loss
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=loss_reduction)
        # inference: just return the logits directly
        return logits

    def _rotary_for_positions(self, idx, kv_cache, doc_pos):
        """The (cos, sin) rotary tables at the positions of idx (None without rotation)."""
        if self.cos is None:
            return None
        T = idx.size(1)
        # Rotary embeddings have shape (1, seq_len, 1, head_dim/2).
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
        if doc_pos is not None:
            # Packed documents: positions restart at each document
            return self.cos[0, doc_pos], self.sin[0, doc_pos] # (B, T, 1, head_dim/2)
        if kv_cache is not None and kv_cache.ragged:
            # batched generation over several prompts: every row is at its own position
            pos = kv_cache.cache_seqlens.long().unsqueeze(1) + torch.arange(T, device=idx.device).unsqueeze(0) # (B, T)
            return self.cos[0, pos], self.sin[0, pos] # (B, T, 1, head_dim/2)
        # if kv cache exists, offset the rotary embeddings to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        return self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]

    def _embed_and_smear(self, idx, kv_cache, doc_start):
        """Normalized token embeddings (B, T, C), each mixed with the previous token's (smear)."""
        T = idx.size(1)
        x = self.transformer.wte(idx) # embed current token
        x = x.to(COMPUTE_DTYPE) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        x = norm(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        first = x[:, :1]
        if kv_cache is None:
            assert T > 1, "Training forward pass should have T > 1"
        else:
            # KV cache inference: the first position smears with the embedding cached by the
            # previous call (decode step or prefill chunk); store the last one for the next call
            prev_embedding = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if prev_embedding is not None:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(
                    self.smear_gate(first[..., :24]))
                first = first + gate * prev_embedding
        if T == 1:
            return first
        gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
        if doc_start is not None:
            # a document's first token does not mix with the previous document's last one
            gate = gate * (~doc_start[:, 1:]).to(x.dtype).unsqueeze(-1)
        return torch.cat([first, x[:, 1:] + gate * x[:, :-1]], dim=1)

    def _residual_trunk(self, x, idx, cos_sin, kv_cache, block_mask):
        """The starter's residual stream: returns the last block's output and the backout input."""
        x0 = x  # save initial normalized embedding for x0 residual
        backout_layer = self.config.n_layer // 2  # cache at halfway point
        x_backout = x
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache, block_mask=block_mask)
            if i == backout_layer:
                x_backout = x
        return x, x_backout

    def _attn_res_trunk(self, x0, idx, cos_sin, kv_cache, block_mask):
        """
        Block Attention Residuals (Kimi Team, "Attention Residuals",
        https://github.com/MoonshotAI/Attention-Residuals): the 2 * n_layer sublayers
        (attention, MLP, attention, ...) are cut into config.attn_res_blocks contiguous blocks.
        The sources at a sublayer are b_0 = x0 (the embedding), b_n = the sum of the outputs of
        the sublayers of finished block n, and the partial sum of the current block. Sublayer s
        reads h_s = sum_i alpha_{s,i} b_i, with alpha_s = softmax_i(w_s . RMSNorm(b_i) / sqrt(C)),
        and adds its output to the current block; the final readout reads the finished blocks
        with one more query. Returns the readout and the backout residual.
        """
        completed = [x0]  # b_0, then one entry per finished block, each (B, T, C)
        partial = None  # sum of the outputs of the current block so far, (B, T, C)
        block_ends = self._attn_res_block_ends
        backout_layer = self.config.n_layer // 2
        x_backout = x0
        for i, block in enumerate(self.transformer.h):
            key = str(i)
            ve = self.value_embeds[key](idx).to(x0.dtype) if key in self.value_embeds else None
            # Attention sublayer (s = 2 * i); the first one has a single source, the embedding
            if block.attn_res_q is None:
                h_attn = completed[0]
            else:
                h_attn = self._attn_res_read(block.attn_res_q, completed, partial)
            out = block.attn(norm(h_attn), ve, cos_sin, self.window_sizes[i], kv_cache,
                             block_mask=block_mask)
            partial = out if partial is None else partial + out
            if 2 * i in block_ends:
                completed.append(partial)
                partial = None
            # MLP sublayer (s = 2 * i + 1)
            h_mlp = self._attn_res_read(block.mlp_res_q, completed, partial)
            out = block.mlp(norm(h_mlp))
            partial = out if partial is None else partial + out
            if 2 * i + 1 in block_ends:
                completed.append(partial)
                partial = None
            if i == backout_layer:
                # There is no single residual stream to cache: back out what the middle block's
                # MLP reads, its AttnRes mix of the sources
                x_backout = h_mlp
        x = self._attn_res_read(self.transformer.h[-1].attn_res_final_q, completed, None)
        # resid_lambdas and x0_lambdas do not act here but stay: they are checkpoint keys and the
        # fixed RL optimizer (nanochat/rl.py) groups them by name. MuonAdamW stacks the gradients
        # of a group, so a zero-weighted term gives them a zero gradient instead of None.
        x = x + 0.0 * (self.resid_lambdas.sum() + self.x0_lambdas.sum()).to(x.dtype)
        return x, x_backout

    def _attn_res_read(self, query, completed, partial):
        """The softmax mix over depth of the finished blocks and the partial block, (B, T, C)."""
        sources = completed if partial is None else completed + [partial]
        V = torch.stack(sources, dim=0) # (k, B, T, C)
        # Scaled by 1/sqrt(C) as in dot-product attention: RMSNorm(b) has norm sqrt(C)
        logits = query(norm(V)).squeeze(-1) * self.config.n_embd ** -0.5 # (k, B, T)
        alpha = F.softmax(logits, dim=0) # (k, B, T), sums to 1 over the k sources
        return (alpha.unsqueeze(-1) * V).sum(dim=0)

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
