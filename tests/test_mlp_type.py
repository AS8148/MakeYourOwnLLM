"""
Behaviour of GPTConfig.mlp_type in nanochat/gpt.py: "relu2" is the starter's MLP, "swiglu" a gated
MLP with the same FLOPs per token at the d12 width; checkpoints saved without the key load as
"relu2" (nanochat/checkpoint_manager.py).
"""

import math

import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
from nanochat.gpt import GPT, GPTConfig

# d12 as scripts/base_train.py builds it: width 12 x 64 = 768, heads of 128, context 1024
D12 = dict(sequence_len=1024, vocab_size=32768, n_layer=12, n_head=6, n_kv_head=6, n_embd=768)
# A model small enough for a forward pass on CPU
TINY = dict(sequence_len=16, vocab_size=64, n_layer=2, n_head=1, n_kv_head=1, n_embd=32)


def meta_model(mlp_type, **config):
    """A GPT on the meta device (shapes only), with full-context attention as in our runs."""
    with torch.device("meta"):
        return GPT(GPTConfig(**config, window_pattern="L", mlp_type=mlp_type))


def tiny_model(mlp_type):
    """A tiny GPT on CPU with initialized weights."""
    torch.manual_seed(0)
    model = meta_model(mlp_type, **TINY)
    model.to_empty(device="cpu")
    model.init_weights()
    return model


def mlp_shapes(model):
    """Name -> shape of the parameters of the MLP of the first block."""
    return {name: tuple(p.shape) for name, p in model.transformer.h[0].mlp.named_parameters()}


def test_relu2_keeps_the_starter_mlp():
    model = meta_model("relu2", **D12)
    assert mlp_shapes(model) == {"c_fc.weight": (3072, 768), "c_proj.weight": (768, 3072)}
    # Per layer 4 x 768^2 (attention) + 2 x 768 x 3072 (MLP) = 7,077,888; x 12 layers, plus a
    # 12 x 6 value-embedding gate on the 6 odd layers: 84,935,088
    assert model.num_scaling_params()["transformer_matrices"] == 84_935_088


def test_swiglu_has_three_matrices_of_width_2048_at_d12():
    model = meta_model("swiglu", **D12)
    assert mlp_shapes(model) == {
        "c_fc.weight": (2048, 768),
        "c_gate.weight": (2048, 768),
        "c_proj.weight": (768, 2048),
    }


def test_swiglu_has_the_parameters_and_flops_of_relu2_at_d12():
    relu2, swiglu = meta_model("relu2", **D12), meta_model("swiglu", **D12)
    assert swiglu.num_scaling_params() == relu2.num_scaling_params()
    assert swiglu.estimate_flops() == relu2.estimate_flops()


def test_swiglu_gate_is_trained_by_muon_as_the_other_matrices():
    model = tiny_model("swiglu")
    optimizer = model.setup_optimizer()
    muon_params = [p for g in optimizer.param_groups if g["kind"] == "muon" for p in g["params"]]
    assert any(p is model.transformer.h[0].mlp.c_gate.weight for p in muon_params)


def test_swiglu_forward_gives_a_finite_loss():
    model = tiny_model("swiglu")
    idx = torch.randint(0, TINY["vocab_size"], (2, TINY["sequence_len"]))
    loss = model(idx, idx)
    assert math.isfinite(loss.item())


def test_checkpoint_without_mlp_type_loads_as_relu2(tmp_path):
    model = tiny_model("relu2")
    config_without_mlp_type = dict(TINY, window_pattern="L")  # as in the starter's checkpoints
    meta = {"model_config": config_without_mlp_type}
    save_checkpoint(str(tmp_path), 5, model.state_dict(), None, meta)
    model_data, _, meta = load_checkpoint(str(tmp_path), 5, "cpu")
    assert meta["model_config"]["mlp_type"] == "relu2"
    with torch.device("meta"):
        loaded = GPT(GPTConfig(**meta["model_config"]))
    loaded.to_empty(device="cpu")
    loaded.load_state_dict(model_data, strict=True)


def test_unknown_mlp_type_is_refused():
    with pytest.raises(AssertionError, match="Invalid mlp_type: gelu"):
        meta_model("gelu", **TINY)
