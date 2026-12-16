"""
Behaviour of the delivered architecture of nanochat/gpt.py: SwiGLU MLP and Block Attention
Residuals (--mlp-type swiglu --attn-res-blocks 8 at d16, width 768, window L), as
scripts/base_train.py builds it and nanochat/checkpoint_manager.py loads it. The tests check its
FLOPs, the optimizer groups (ours and the fixed RL one), a strict checkpoint reload, decoding with
the fixed engine's KV cache and per-document masking of packed rows.
"""

from dataclasses import asdict

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from nanochat import common, flash_attention, gpt, rl
from nanochat.checkpoint_manager import build_model as load_checkpoint_model
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.engine import KVCache
from nanochat.gpt import (
    ATTN_RES_LR,
    ATTN_RES_WEIGHT_DECAY,
    GPT,
    build_model_config,
    build_sft_doc_mask_kwargs,
)
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer

DELIVERED = dict(depth=16, aspect_ratio=48, head_dim=128, max_seq_len=1024, window_pattern="L",
                 mlp_type="swiglu", attn_res_blocks=8)
# The same graph, small enough for CPU: width 32, 2 heads, 8 sublayers in 3 blocks of 3, 3, 2
TINY = dict(depth=4, aspect_ratio=8, head_dim=16, max_seq_len=16, window_pattern="L",
            mlp_type="swiglu", attn_res_blocks=3)
IDS = torch.tensor([[5, 3, 14, 31, 28, 47, 9, 7, 60, 2, 33, 18, 41, 6, 25, 50]])
BOS = 1


@pytest.fixture(autouse=True)
def _cpu_fp32_compute(monkeypatch):
    """Run these CPU unit tests in FP32 with SDPA regardless of the host GPU."""
    monkeypatch.setattr(common, "COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr(gpt, "COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr(flash_attention, "USE_FA3", False)


def tiny_model(vocab_size=64, **overrides):
    """A tiny model on CPU with nonzero output projections, smear and AttnRes queries.

    They are zero at initialization, which would hide the AttnRes mixing and half of each block.
    """
    torch.manual_seed(42)
    with torch.device("meta"):
        model = GPT(build_model_config(**{**TINY, **overrides}, vocab_size=vocab_size))
    model.to_empty(device="cpu")
    model.init_weights()
    with torch.no_grad():
        model.smear_lambda.fill_(0.5)
        for name, param in model.named_parameters():
            if "c_proj" in name or "res_q" in name:
                param.normal_(std=0.2)
    return model.eval()


def attn_res_queries(model):
    """The AttnRes query weights, block by block."""
    return [query.weight for block in model.transformer.h
            for query in (block.attn_res_q, block.mlp_res_q, block.attn_res_final_q)
            if query is not None]


def group_of(optimizer, param):
    """The single parameter group of `optimizer` that holds `param`."""
    (group,) = [g for g in optimizer.param_groups if any(p is param for p in g["params"])]
    return group


def test_delivered_model_costs_982_million_flops_per_token():
    with torch.device("meta"):
        model = GPT(build_model_config(**DELIVERED))
    swiglu = model.transformer.h[0].mlp
    assert swiglu.c_fc.weight.shape == swiglu.c_gate.weight.shape == (2048, 768)
    assert model.num_stored_matmul_params() == 138_437_208
    # 8 blocks of 4 sublayers: in block b the sublayers read b+1, b+2, b+2, b+2 sources, i.e.
    # 4b + 3 uses of a query beyond the first; the readout reads 9 sources (8 more)
    extra_query_uses = sum(4 * b + 3 for b in range(8)) + 8
    assert model.num_matmul_params() == 138_437_208 + 768 * extra_query_uses == 138_547_800
    # 6 FLOPs per matrix weight use, plus 12 x heads x head width x context per layer for QK and AV
    assert model.estimate_flops() == 6 * 138_547_800 + 12 * 6 * 128 * 1024 * 16 == 982_281_744


def test_swiglu_keeps_the_flops_of_relu2_at_width_768():
    shapes = dict(DELIVERED, attn_res_blocks=0)
    with torch.device("meta"):
        swiglu = GPT(build_model_config(**shapes))
        relu2 = GPT(build_model_config(**dict(shapes, mlp_type="relu2")))
    assert swiglu.num_scaling_params() == relu2.num_scaling_params()
    assert swiglu.estimate_flops() == relu2.estimate_flops()


def test_measured_training_flops_match_the_estimate():
    model = tiny_model()
    model.train()
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        model(IDS, IDS.roll(-1, dims=1)).backward()
    # The smear gate (24 weights) runs on T - 1 positions only
    assert counter.get_total_flops() == model.estimate_flops() * IDS.size(1) - 6 * 24


def test_every_parameter_gets_a_gradient_and_unused_lambdas_get_zero():
    model = tiny_model()
    model.train()
    model(IDS, IDS.roll(-1, dims=1)).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and param.grad.isfinite().all(), name
    # resid_lambdas and x0_lambdas do not act with AttnRes; the fixed RL optimizer still steps them
    assert torch.count_nonzero(model.resid_lambdas.grad) == 0
    assert torch.count_nonzero(model.x0_lambdas.grad) == 0


def test_attn_res_queries_use_adamw_in_our_optimizer_and_muon_in_the_fixed_rl_one():
    model = tiny_model()
    optimizer = model.setup_optimizer()
    grouped = [p for g in optimizer.param_groups for p in g["params"]]
    assert len(grouped) == len({id(p) for p in grouped}) == len(list(model.parameters()))
    assert optimizer.param_groups[-1]["kind"] == "muon"  # base_train reads the matrix group last
    queries = attn_res_queries(model)
    assert len(queries) == 2 * model.config.n_layer  # 2L - 1 sublayers read, plus the readout
    rl_optimizer = rl.setup_optimizer(model)
    for query in queries:
        group = group_of(optimizer, query)
        assert (group["kind"], group["lr"]) == ("adamw", ATTN_RES_LR)
        assert group["weight_decay"] == ATTN_RES_WEIGHT_DECAY
        assert group_of(rl_optimizer, query)["kind"] == "muon"


def test_checkpoint_reloads_strictly_with_identical_logits(tmp_path):
    tokenizer = RustBPETokenizer.train_from_iterator(["a small hand-written tokenizer text"],
                                                     256 + len(SPECIAL_TOKENS))
    tokenizer.save(str(tmp_path / "tokenizer"))
    model = tiny_model(vocab_size=tokenizer.get_vocab_size())
    meta = {"step": 1, "model_config": asdict(model.config)}
    save_checkpoint(str(tmp_path), 1, model.state_dict(), None, meta)
    restored, _, _ = load_checkpoint_model(str(tmp_path), 1, torch.device("cpu"), "eval",
                                           tokenizer_dir=str(tmp_path / "tokenizer"))
    assert restored.config == model.config
    with torch.no_grad():
        assert torch.equal(restored(IDS), model(IDS))


@pytest.mark.parametrize("attn_res_blocks", [0, 3])
@torch.no_grad()
def test_kv_cache_decoding_matches_the_full_forward(attn_res_blocks):
    model = tiny_model(attn_res_blocks=attn_res_blocks)
    config = model.config
    cache = KVCache(batch_size=1, num_heads=config.n_kv_head, seq_len=config.sequence_len,
                    head_dim=config.n_embd // config.n_head, num_layers=config.n_layer,
                    device="cpu", dtype=torch.float32)
    prefix = 6
    parts = [model(IDS[:, :prefix], kv_cache=cache)]
    parts += [model(IDS[:, t:t + 1], kv_cache=cache) for t in range(prefix, IDS.size(1))]
    torch.testing.assert_close(torch.cat(parts, dim=1), model(IDS), atol=1e-5, rtol=1e-5)
    assert cache.get_pos() == IDS.size(1)


@pytest.mark.parametrize("attn_res_blocks", [0, 3])
@torch.no_grad()
def test_document_mask_isolates_packed_documents(attn_res_blocks):
    model = tiny_model(attn_res_blocks=attn_res_blocks)
    first, second = [5, 3, 14, 31, 28], [47, 9, 7, 60, 2, 33, 18]
    packed = torch.tensor([[BOS] + first + [BOS] + second])
    alone = torch.tensor([[BOS] + second])
    start = 1 + len(first)
    masked = model(packed, **build_sft_doc_mask_kwargs(packed, BOS))[:, start:]
    torch.testing.assert_close(masked, model(alone), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(model(packed)[:, start:], model(alone), atol=1e-3)
