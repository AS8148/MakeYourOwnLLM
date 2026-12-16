"""
Check that the analytical FLOP estimates of the model (used for ALL compute accounting)
match the FLOPs actually executed, measured with torch.utils.flop_counter.FlopCounterMode.

Run this whenever you modify the architecture in nanochat/gpt.py:
python -m scripts.check_flops --depth 4 --max-seq-len 256

It checks three things on a small model on CPU:
  1. training:  forward+backward over T tokens   vs  estimate_flops() * T
  2. prefill:   forward over T tokens (no grad)  vs  estimate_prefill_flops(T)
  3. decode:    one token with a KV cache        vs  estimate_decode_flops(context)
Attention is computed with the plain (math) SDPA kernel so that its matmuls are visible to the
counter. With sliding windows ('S' in --window-pattern) the estimate assumes that masked blocks are
skipped (as Flash Attention does), so the measured number will be larger: check with 'L'.
Graders run this check on your final architecture; estimates must be within 5%.
"""

import argparse

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from nanochat import flash_attention
from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import KVCache
from nanochat.gpt import (
    GPT,
    MODEL_ARCHITECTURE_DEFAULTS,
    add_model_architecture_arguments,
    build_model_config,
)

parser = argparse.ArgumentParser(description="Verify the analytical FLOP estimates of the model")
add_model_architecture_arguments(parser, depth=4, max_seq_len=256)
parser.add_argument("--vocab-size", type=int, default=32768)
parser.add_argument("--tolerance", type=float, default=0.05)
args = parser.parse_args()

# This checker runs on CPU even on a host whose CUDA installation selects FA3.
flash_attention.USE_FA3 = False

architecture = {key: getattr(args, key) for key in MODEL_ARCHITECTURE_DEFAULTS}
config = build_model_config(vocab_size=args.vocab_size, **architecture)
with torch.device("meta"):
    model = GPT(config)
model.to_empty(device="cpu")
model.init_weights()
T = args.max_seq_len
idx = torch.randint(0, args.vocab_size, (1, T))

def measure(fn):
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops()

# 1) training
model.train()
def train_step():
    loss = model(idx, idx)
    loss.backward()
measured_train = measure(train_step)
model.zero_grad(set_to_none=True)
estimated_train = model.estimate_flops() * T

# 2) prefill
model.eval()
with torch.no_grad():
    measured_prefill = measure(lambda: model(idx))
estimated_prefill = model.estimate_prefill_flops(T)

# 3) decode one token at context length T//2 + 1
context = T // 2
kv = KVCache(batch_size=1, num_heads=config.n_kv_head, seq_len=T,
             head_dim=config.n_embd // config.n_head, num_layers=config.n_layer, device="cpu",
             dtype=COMPUTE_DTYPE)
with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
    model(idx[:, :context], kv_cache=kv)
    measured_decode = measure(lambda: model(idx[:, context:context + 1], kv_cache=kv))
estimated_decode = model.estimate_decode_flops(context + 1)

ok = True
print(f"Matrix weights: {model.num_stored_matmul_params():,} stored, "
      f"{model.num_matmul_params():,} executed uses/position")
print(f"{'':10s} {'measured':>12s} {'estimated':>12s} {'rel. error':>10s}")
rows = [
    ("train", measured_train, estimated_train),
    ("prefill", measured_prefill, estimated_prefill),
    ("decode", measured_decode, estimated_decode),
]
for name, m, e in rows:
    err = (e - m) / m
    ok &= abs(err) <= args.tolerance
    print(f"{name:10s} {m:12.4e} {e:12.4e} {100 * err:9.2f}%")
if ok:
    print("OK: estimates match the measured FLOPs")
else:
    print(f"MISMATCH: fix the estimate_* methods in nanochat/gpt.py "
          f"(tolerance {100 * args.tolerance:.0f}%)")
raise SystemExit(0 if ok else 1)
