"""
The default GPTConfig of nanochat/gpt.py is the starter's model: relu^2 MLP, one residual stream
and the starter's constants (rotary base 100,000, QK RMSNorm with gain 1.2, zero output
projections, logit soft cap 15). These tests check its parameters, its FLOPs and its forward
against the starter's equations, and the architecture flags shared by base_train, check_flops and
plan_budget (add_model_architecture_arguments).
"""

import argparse

import pytest
import torch
import torch.nn.functional as F

from nanochat import common, flash_attention, gpt
from nanochat.gpt import (
    GPT,
    MODEL_ARCHITECTURE_DEFAULTS,
    GPTConfig,
    add_model_architecture_arguments,
    apply_rotary_emb,
    build_model_config,
    model_architecture_argv,
)

# d12 as scripts/base_train.py builds it by default: width 12 x 64 = 768, heads of 128
D12 = dict(sequence_len=1024, vocab_size=32768, n_layer=12, n_head=6, n_kv_head=6, n_embd=768)
# Small enough for CPU; width 32 >= the 24 channels read by the smear gate
TINY = dict(sequence_len=16, vocab_size=64, n_layer=3, n_head=2, n_kv_head=1, n_embd=32,
            window_pattern="L")
IDS = torch.tensor([[1, 3, 14, 31, 28, 47, 9, 7, 60, 2]])


@pytest.fixture(autouse=True)
def _cpu_fp32_compute(monkeypatch):
    """Run these CPU unit tests in FP32 with SDPA regardless of the host GPU."""
    monkeypatch.setattr(common, "COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr(gpt, "COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr(flash_attention, "USE_FA3", False)


def tiny_model(**overrides):
    """A tiny GPT on CPU, initialized from seed 42, with nonzero output projections and smear."""
    torch.manual_seed(42)
    with torch.device("meta"):
        model = GPT(GPTConfig(**{**TINY, **overrides}))
    model.to_empty(device="cpu")
    model.init_weights()
    with torch.no_grad():
        model.smear_lambda.fill_(0.5)  # zero at init, which would hide the smear
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.1)
            block.mlp.c_proj.weight.normal_(std=0.1)
    return model.eval()


def parse_architecture(argv):
    """The GPTConfig that base_train builds from `argv`."""
    parser = argparse.ArgumentParser()
    add_model_architecture_arguments(parser)
    args = parser.parse_args(argv)
    return build_model_config(**{name: getattr(args, name) for name in MODEL_ARCHITECTURE_DEFAULTS})


def starter_forward(model, idx):
    """The starter's forward (nanochat/gpt.py at a5c7c4a), written out for a full-context model."""
    config = model.config
    B, T = idx.shape
    head_dim = config.n_embd // config.n_head
    cos, sin = model.cos[:, :T], model.sin[:, :T]
    x = F.rms_norm(model.transformer.wte(idx).float(), (config.n_embd,))
    gate = model.smear_lambda * torch.sigmoid(model.smear_gate(x[:, 1:, :24]))
    x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
    x0, x_backout = x, None
    for i, block in enumerate(model.transformer.h):
        x = model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0
        attn, h = block.attn, F.rms_norm(x, (config.n_embd,))
        q = attn.c_q(h).view(B, T, config.n_head, head_dim)
        k = attn.c_k(h).view(B, T, config.n_kv_head, head_dim)
        v = attn.c_v(h).view(B, T, config.n_kv_head, head_dim)
        if str(i) in model.value_embeds:
            ve = model.value_embeds[str(i)](idx).view(B, T, config.n_kv_head, head_dim)
            v = v + 3 * torch.sigmoid(attn.ve_gate(h[..., :12])).unsqueeze(-1) * ve
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = F.rms_norm(q, (head_dim,)) * 1.2, F.rms_norm(k, (head_dim,)) * 1.2
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        x = x + attn.c_proj(y.transpose(1, 2).reshape(B, T, -1))
        h = F.rms_norm(x, (config.n_embd,))
        x = x + block.mlp.c_proj(F.relu(block.mlp.c_fc(h)).square())
        if i == config.n_layer // 2:
            x_backout = x
    x = F.rms_norm(x - model.backout_lambda * x_backout, (config.n_embd,))
    logits = model.lm_head(x)[..., :config.vocab_size].float()
    return 15 * torch.tanh(logits / 15)


def test_default_config_holds_the_starter_constants():
    config = GPTConfig()
    assert (config.mlp_type, config.attn_res_blocks, config.window_pattern) == ("relu2", 0, "SSSL")
    assert (config.rope_base, config.qk_norm, config.qk_scale) == (100000.0, True, 1.2)
    assert (config.attn_output_init_std, config.mlp_output_init_std) == (0.0, 0.0)
    assert config.logit_softcap == 15.0


def test_cli_defaults_build_the_starter_d12_with_full_context():
    assert parse_architecture([]) == GPTConfig(**D12, window_pattern="L")
    assert model_architecture_argv() == ["--depth", "12"]


def test_architecture_flags_round_trip_through_the_cli():
    spec = dict(depth=16, aspect_ratio=48, mlp_type="swiglu", attn_res_blocks=8, rope_base=None,
                qk_norm=False, logit_softcap=20.0)
    argv = model_architecture_argv(**spec)
    assert argv == ["--depth", "16", "--aspect-ratio", "48", "--mlp-type", "swiglu",
                    "--rope-base", "none", "--no-qk-norm", "--logit-softcap", "20.0",
                    "--attn-res-blocks", "8"]
    assert parse_architecture(argv) == build_model_config(**spec)


def test_d12_has_the_starter_parameters_and_flops():
    with torch.device("meta"):
        model = GPT(GPTConfig(**D12, window_pattern="L"))
    names = [name for name, _ in model.named_parameters()]
    assert not any("c_gate" in name or "res_q" in name for name in names)
    # Per layer 4 x 768^2 (attention) + 2 x 768 x 3072 (MLP) = 7,077,888; x 12 layers, plus a
    # 12 x 6 value-embedding gate on the 6 odd layers
    assert model.num_scaling_params()["transformer_matrices"] == 84_935_088
    matmul_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    assert model.num_matmul_params() == matmul_params
    # 6 FLOPs per matrix weight, plus 12 x heads x head width x context per layer for QK and AV
    assert model.estimate_flops() == 6 * matmul_params + 12 * 6 * 128 * 1024 * 12


@torch.no_grad()
def test_default_forward_follows_the_starter_equations():
    model = tiny_model()
    torch.testing.assert_close(model(IDS), starter_forward(model, IDS))


def test_nonzero_output_init_leaves_every_other_starter_weight_unchanged():
    def initial_state(**options):
        torch.manual_seed(42)
        with torch.device("meta"):
            model = GPT(GPTConfig(**TINY, **options))
        model.to_empty(device="cpu")
        model.init_weights()
        return model.state_dict()

    zeros, drawn = initial_state(), initial_state(attn_output_init_std=0.02)
    for name, weight in zeros.items():
        if name.endswith("attn.c_proj.weight"):
            assert torch.count_nonzero(weight) == 0 and torch.count_nonzero(drawn[name]) > 0
        else:
            assert torch.equal(weight, drawn[name]), name


def test_unused_config_fields_must_keep_their_default():
    with pytest.raises(ValueError, match="unet_skips, moe_experts"):
        GPTConfig(unet_skips=True, moe_experts=4)
    GPTConfig(unet_skips=False, moe_experts=0)  # a saved config holds them at their default
