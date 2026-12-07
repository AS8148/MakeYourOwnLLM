"""Pure-stdlib HF snapshot config.json active-parameter derivation for exact C_data.

Zero heavy imports (`torch`, `pyarrow`, `datasets`, `nanochat`) so lightweight
HTTP runners (`qwen_fast_runner.py --backend http`) and container entrypoints
can pin `active_params` directly from a local snapshot's `config.json` without
triggering CUDA initialization or loading ML libraries.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

# Pre-run reference estimate only for Qwen4-35B-A3B before local snapshot config.json is inspected.
# Live C_data metering loads active_params via `load_active_params_from_snapshot_config`.
REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B = 3_800_000_000


def load_active_params_from_snapshot_config(config_path: str | Path) -> dict[str, Any]:
    """Compute exact active non-embedding / transformer MoE parameters from HF config.json.

    Supports both flat Qwen-MoE configs and multimodal/nested `text_config` HF configs, as well as
    hybrid dense/MoE layers (`decoder_sparse_step`, `mlp_only_layers`, `shared_expert_intermediate_size`).
    Returns a dictionary containing `active_params`, `config_sha256`, and breakdown fields so
    C_data declarations are bound by SHA-256 to the served snapshot config rather than an
    unverified hardcoded constant.
    """
    path = Path(config_path)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    root_cfg = json.loads(raw.decode("utf-8"))

    # If the operator/snapshot explicitly publishes verified active_params, validate integer.
    if isinstance(root_cfg.get("num_active_parameters"), int) and root_cfg["num_active_parameters"] > 0:
        return {
            "active_params": int(root_cfg["num_active_parameters"]),
            "source": "config_explicit",
            "config_path": str(path),
            "config_sha256": digest,
        }

    # Unwrap nested `text_config` (standard in Qwen3.5/Qwen4 HF multimodal configs) when present.
    cfg = root_cfg["text_config"] if isinstance(root_cfg.get("text_config"), dict) else root_cfg
    if isinstance(cfg.get("num_active_parameters"), int) and cfg["num_active_parameters"] > 0:
        return {
            "active_params": int(cfg["num_active_parameters"]),
            "source": "config_explicit",
            "config_path": str(path),
            "config_sha256": digest,
        }

    # Otherwise derive analytically from standard Qwen MoE config.json architecture fields.
    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    vocab = int(cfg.get("vocab_size", root_cfg.get("vocab_size", 0)))
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", hidden // n_heads))
    dense_inter = int(cfg.get("intermediate_size", 0))
    moe_inter = int(cfg.get("moe_intermediate_size", dense_inter))
    top_k = int(cfg.get("num_experts_per_tok", 1))
    n_experts = int(cfg.get("num_experts", 1))
    shared_inter = int(cfg.get("shared_expert_intermediate_size", 0))
    sparse_step = int(cfg.get("decoder_sparse_step", 1))
    mlp_only_layers = {int(i) for i in (cfg.get("mlp_only_layers") or ())}
    tie_emb = bool(cfg.get("tie_word_embeddings", root_cfg.get("tie_word_embeddings", False)))

    if min(n_layers, hidden, vocab, n_heads, n_kv, head_dim, moe_inter, top_k, sparse_step) <= 0:
        raise ValueError("invalid or incomplete model config.json architecture fields")

    # Per-layer standard attention: Q, K, V, O projections
    full_attn_per_layer = hidden * (n_heads * head_dim) + 2 * hidden * (n_kv * head_dim) + (n_heads * head_dim) * hidden

    # Inspect hybrid `layer_types` (e.g. Qwen3.5/Qwen4 GatedDeltaNet linear_attention + full_attention)
    # rather than treating linear_attention layers as standard GQA, which would undercount active params.
    layer_types = cfg.get("layer_types")
    n_full_attn_layers = n_layers
    n_linear_attn_layers = 0
    linear_attn_per_layer = 0
    if layer_types is not None:
        if not isinstance(layer_types, list) or len(layer_types) != n_layers:
            raise ValueError(
                f"layer_types length ({len(layer_types) if isinstance(layer_types, list) else type(layer_types)}) "
                f"must equal num_hidden_layers ({n_layers})"
            )
        n_full_attn_layers = 0
        n_linear_attn_layers = 0
        for lt in layer_types:
            if lt in ("full_attention", "sliding_attention", "attention"):
                n_full_attn_layers += 1
            elif lt in ("linear_attention", "gated_delta_net"):
                n_linear_attn_layers += 1
            else:
                raise ValueError(
                    f"unrecognized layer_type {lt!r} in snapshot config.json; "
                    "provide explicit `num_active_parameters` rather than silently undercounting"
                )
        if n_linear_attn_layers > 0:
            lin_k_heads = int(cfg.get("linear_num_key_heads", 0))
            lin_v_heads = int(cfg.get("linear_num_value_heads", 0))
            lin_k_dim = int(cfg.get("linear_key_head_dim", 0))
            lin_v_dim = int(cfg.get("linear_value_head_dim", 0))
            lin_conv = int(cfg.get("linear_conv_kernel_dim", 4))
            if min(lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim) <= 0:
                raise ValueError(
                    "hybrid linear_attention config requires explicit linear_num_key_heads, "
                    "linear_num_value_heads, linear_key_head_dim, and linear_value_head_dim "
                    "(or explicit `num_active_parameters`)"
                )
            key_dim = lin_k_heads * lin_k_dim
            val_dim = lin_v_heads * lin_v_dim
            qkv_dim = 2 * key_dim + val_dim
            # GatedDeltaNet linear-attention active matmul projections:
            # in_proj_qkv + in_proj_z (gate) + in_proj_a + in_proj_b + depthwise conv1d + out_proj
            linear_attn_per_layer = (
                hidden * qkv_dim
                + hidden * val_dim
                + 2 * hidden * lin_v_heads
                + qkv_dim * max(1, lin_conv)
                + val_dim * hidden
            )

    # Per-layer dense vs MoE MLP (SwiGLU: gate, up, down = 3 matrices) + router + optional shared expert
    router_per_moe = hidden * n_experts if n_experts > 1 else 0
    shared_per_moe = (3 * hidden * shared_inter + hidden) if shared_inter > 0 else 0
    active_moe_mlp = router_per_moe + top_k * (3 * hidden * moe_inter) + shared_per_moe
    dense_mlp = 3 * hidden * (dense_inter if dense_inter > 0 else moe_inter)

    n_moe_layers = 0
    n_dense_layers = 0
    for layer_idx in range(n_layers):
        is_moe = (n_experts > 1) and (layer_idx not in mlp_only_layers) and ((layer_idx + 1) % sparse_step == 0)
        if is_moe:
            n_moe_layers += 1
        else:
            n_dense_layers += 1

    # Embeddings / lm_head (active per token: lm_head matmul always runs; include conservative full lm_head)
    lm_head = hidden * vocab
    emb = 0 if tie_emb else hidden * vocab
    # Course C_data formula: 2 * active_params * tokens_scored (standard active matmul params incl. lm_head)
    total_attn = n_full_attn_layers * full_attn_per_layer + n_linear_attn_layers * linear_attn_per_layer
    active_matmul = total_attn + n_moe_layers * active_moe_mlp + n_dense_layers * dense_mlp + lm_head
    return {
        "active_params": int(active_matmul),
        "active_params_incl_emb": int(active_matmul + emb),
        "source": "config_derived",
        "config_path": str(path),
        "config_sha256": digest,
        "arch": {
            "num_hidden_layers": n_layers,
            "n_full_attn_layers": n_full_attn_layers,
            "n_linear_attn_layers": n_linear_attn_layers,
            "n_moe_layers": n_moe_layers,
            "n_dense_layers": n_dense_layers,
            "hidden_size": hidden,
            "num_experts": n_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
        },
    }
