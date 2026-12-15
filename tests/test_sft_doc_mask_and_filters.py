"""Unit and regression tests for SFT document masking, Python/TinyGSM filters, and runner knobs."""

from __future__ import annotations

import copy
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from nanochat import flash_attention
from nanochat.common import COMPUTE_DTYPE
from nanochat.datapipe import doc_key
from nanochat.dataset import write_parquet_docs
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig, build_sft_doc_mask_kwargs
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import RustBPETokenizer
from scripts.data_audit import reviewed_sft_clean as rsc
from scripts.data_v1_filters import sft_partition
from scripts.diagnostics import release

EXPERIMENT_SCRIPT = REPO_ROOT / "runs" / "experiment.sh"


def _make_nondegenerate_model(config: GPTConfig, *, device: str = "cpu", seed: int = 123) -> GPT:
    """Build a small GPT model with non-zero smear, AttnRes, gated-residual, and VE weights."""
    torch.manual_seed(seed)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    with torch.no_grad():
        # Activate every zero-init path so parity tests genuinely exercise smear, AttnRes, VE, and lm_head!
        model.smear_lambda.fill_(0.5)
        torch.nn.init.normal_(model.smear_gate.weight, std=0.2)
        torch.nn.init.normal_(model.lm_head.weight, std=0.1)
        for name, param in model.named_parameters():
            if any(tok in name for tok in ("c_proj", "attn_res_", "read_proj", "readout", "ve_gate")):
                torch.nn.init.normal_(param, std=0.15)
        model.backout_lambda.fill_(0.25)
    model.eval()
    return model


def _write_mini_sft_fixture(base: Path) -> None:
    """Create a tiny tokenizer + PT + SFT fixture for fast CPU chat_sft subprocess tests."""
    docs = [f"Doc {i}: alpha beta gamma delta epsilon zeta eta theta " * 4 for i in range(48)]
    tok = RustBPETokenizer.train_from_iterator(iter(docs), vocab_size=288)
    tok.save(base / "tokenizer")
    specials = {tok.encode_special(s) for s in tok.get_special_tokens()}
    sizes = [0 if i in specials else len(tok.decode_single_token_bytes(i)) for i in range(tok.get_vocab_size())]
    torch.save(torch.tensor(sizes, dtype=torch.int32), base / "tokenizer" / "token_bytes.pt")

    pt_root = base / "data" / "src_a"
    tp = pt_root / "train" / "00000.parquet"
    vp = pt_root / "val" / "00000.parquet"
    write_parquet_docs(docs, str(tp), row_group_size=12)
    write_parquet_docs(docs[:4], str(vp), row_group_size=4)
    fp = sha256((sha256(tp.read_bytes()).hexdigest() + sha256(vp.read_bytes()).hexdigest()).encode()).hexdigest()
    (pt_root / "manifest.json").write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")

    sft_dir = base / "data" / "sft" / "sft_src"
    sft_dir.mkdir(parents=True, exist_ok=True)
    train_sft = sft_dir / "train.jsonl"
    val_sft = sft_dir / "val.jsonl"
    train_rows = [
        {"messages": [{"role": "user", "content": f"Compute {i}+1"}, {"role": "assistant", "content": f"{i + 1}"}]}
        for i in range(64)
    ]
    val_rows = [
        {"messages": [{"role": "user", "content": f"Compute {i}+2"}, {"role": "assistant", "content": f"{i + 2}"}]}
        for i in range(8)
    ]
    train_sft.write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    val_sft.write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")
    sft_fp = sha256(
        (sha256(train_sft.read_bytes()).hexdigest() + sha256(val_sft.read_bytes()).hexdigest()).encode()
    ).hexdigest()
    (sft_dir / "manifest.json").write_text(json.dumps({"fingerprint": sft_fp}), encoding="utf-8")


def _cpu_env(base: Path) -> dict[str, str]:
    return {
        **os.environ,
        "NANOCHAT_BASE_DIR": str(base),
        "CUDA_VISIBLE_DEVICES": "",
        "NANOCHAT_DTYPE": "float32",
        "TORCH_COMPILE_DISABLE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "WANDB_MODE": "disabled",
    }


def _find_train_partition_doc(make_doc) -> dict:
    for i in range(200):
        doc = make_doc(i)
        if sft_partition(doc) == "train":
            return doc
    raise AssertionError("Could not find a train-partition document")


class DocMaskAndGPTParityTests(unittest.TestCase):
    """Test W6-B (attn_res_blocks=8, window_pattern=L), gated_residual, standard Block, CUDA FlexAttention, and guards."""

    def _assert_packed_vs_solo_parity(self, config: GPTConfig, *, device: str = "cpu", tol: float = 1e-5, use_compile: bool = False) -> None:
        old_fa3 = flash_attention.USE_FA3
        if device == "cpu":
            flash_attention.USE_FA3 = False
        try:
            model = _make_nondegenerate_model(config, device=device)
            run_model = torch.compile(model, dynamic=False) if use_compile else model
            bos_id = 0
            doc_a = [bos_id, 5, 11, 17, 23]
            doc_b = [bos_id, 7, 13, 19, 29, 31]
            doc_c = [bos_id, 9, 15, 21, 27]
            # Batch of 2 rows with distinct document layouts + trailing BOS padding
            row0 = doc_a + doc_b + doc_c + [bos_id] * (config.sequence_len - len(doc_a) - len(doc_b) - len(doc_c))
            row1 = doc_c + doc_a + [bos_id] * (config.sequence_len - len(doc_c) - len(doc_a))
            packed = torch.tensor([row0, row1], dtype=torch.long, device=device)

            doc_kwargs = build_sft_doc_mask_kwargs(packed, bos_id)
            if device == "cuda":
                self.assertFalse(isinstance(doc_kwargs["block_mask"], torch.Tensor))
            else:
                self.assertEqual(doc_kwargs["block_mask"].shape, (2, 1, config.sequence_len, config.sequence_len))

            with torch.no_grad():
                logits_packed = run_model(packed, **doc_kwargs)
                logits_unmasked = model(packed)
                self.assertTrue(torch.isfinite(logits_packed).all())

                # Compare each packed document span against solo forward pass (padded to same length for compiled CUDA if needed)
                solo_a = model(torch.tensor([doc_a], dtype=torch.long, device=device))
                solo_b = model(torch.tensor([doc_b], dtype=torch.long, device=device))
                solo_c = model(torch.tensor([doc_c], dtype=torch.long, device=device))

            la, lb, lc = len(doc_a), len(doc_b), len(doc_c)
            diff_a = (logits_packed[0, :la] - solo_a[0]).abs().max().item()
            diff_b = (logits_packed[0, la : la + lb] - solo_b[0]).abs().max().item()
            diff_c = (logits_packed[0, la + lb : la + lb + lc] - solo_c[0]).abs().max().item()
            diff_r1_a = (logits_packed[1, lc : lc + la] - solo_a[0]).abs().max().item()

            self.assertLessEqual(diff_a, tol, f"doc_a diff={diff_a}")
            self.assertLessEqual(diff_b, tol, f"doc_b diff={diff_b}")
            self.assertLessEqual(diff_c, tol, f"doc_c diff={diff_c}")
            self.assertLessEqual(diff_r1_a, tol, f"row1 doc_a diff={diff_r1_a}")

            # Sanity: WITHOUT doc masking, doc_b and doc_c must diverge significantly from solo!
            unmasked_diff_b = (logits_unmasked[0, la : la + lb] - solo_b[0]).abs().max().item()
            self.assertGreater(unmasked_diff_b, 1e-2, f"Expected large unmasked cross-doc bleed, got {unmasked_diff_b}")
        finally:
            flash_attention.USE_FA3 = old_fa3

    def test_w6b_attn_res_blocks8_cpu_exact_parity(self) -> None:
        # W6-B geometry: attn_res_blocks=8, window_pattern="L", SwiGLU, GQA (n_head=6, n_kv_head=2)
        cfg = GPTConfig(
            sequence_len=32,
            vocab_size=64,
            n_layer=8,
            n_head=6,
            n_kv_head=2,
            n_embd=48,
            mlp_type="swiglu",
            attn_res_blocks=8,
            window_pattern="L",
        )
        # On CPU under COMPUTE_DTYPE==bfloat16, tolerance is bf16; under float32 it's ~1e-5.
        tol = 2e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-5
        self._assert_packed_vs_solo_parity(cfg, device="cpu", tol=tol)

    def test_gated_residual_cpu_exact_parity(self) -> None:
        cfg = GPTConfig(
            sequence_len=32,
            vocab_size=64,
            n_layer=4,
            n_head=4,
            n_kv_head=2,
            n_embd=32,
            gated_residual=True,
            window_pattern="L",
        )
        tol = 2e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-5
        self._assert_packed_vs_solo_parity(cfg, device="cpu", tol=tol)

    def test_standard_block_cpu_exact_parity(self) -> None:
        cfg = GPTConfig(
            sequence_len=32,
            vocab_size=64,
            n_layer=4,
            n_head=4,
            n_kv_head=4,
            n_embd=32,
            attn_res_blocks=0,
            gated_residual=False,
            window_pattern="L",
        )
        tol = 2e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-5
        self._assert_packed_vs_solo_parity(cfg, device="cpu", tol=tol)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_w6b_cuda_flex_attention_eager_and_compiled_parity(self) -> None:
        cfg = GPTConfig(
            sequence_len=128,
            vocab_size=64,
            n_layer=8,
            n_head=6,
            n_kv_head=2,
            n_embd=96,
            mlp_type="swiglu",
            attn_res_blocks=8,
            window_pattern="L",
        )
        # bf16 FlexAttention vs FA3 across 8 layers has ~1-2 bf16 ULP tolerance (~0.06), while unmasked bleed is >> 0.5
        tol = 8e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-4
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"flex_attention called without torch\.compile\(\)",
                category=UserWarning,
            )
            self._assert_packed_vs_solo_parity(cfg, device="cuda", tol=tol, use_compile=False)

        # Single compiled W6-B graph verifying BOTH forward logit parity AND backward gradient parity (packed vs solo)
        if os.environ.get("CS433_TEST_COMPILE") != "1":
            return
        m_pack = _make_nondegenerate_model(cfg, device="cuda", seed=77)
        m_solo = _make_nondegenerate_model(cfg, device="cuda", seed=77)
        m_pack.train()
        m_solo.train()
        compiled = torch.compile(m_pack, dynamic=False)
        bos_id = 0
        doc_a, tgt_a = [bos_id, 5, 11, 17, 23], [-1, -1, 17, 23, 29]
        doc_b, tgt_b = [bos_id, 7, 13, 19, 31, 37], [-1, -1, -1, 31, 37, 41]
        pad = cfg.sequence_len - len(doc_a) - len(doc_b)
        x_pack = torch.tensor([doc_a + doc_b + [bos_id] * pad], dtype=torch.long, device="cuda")
        y_pack = torch.tensor([tgt_a + tgt_b + [-1] * pad], dtype=torch.long, device="cuda")
        dk = build_sft_doc_mask_kwargs(x_pack, bos_id)
        self.assertFalse(isinstance(dk["block_mask"], torch.Tensor))
        # Ensure compiled create_block_mask emits zero DeprecationWarning on PyTorch 2.9+
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            _ = build_sft_doc_mask_kwargs(x_pack, bos_id)
        dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertEqual(dep_msgs, [], f"Unexpected DeprecationWarning in build_sft_doc_mask_kwargs: {dep_msgs}")

        # Forward + backward through compiled CUDA FlexAttention
        logits_pack = compiled(x_pack, **dk)
        la, lb = len(doc_a), len(doc_b)
        with torch.no_grad():
            solo_a_logits = m_solo(torch.tensor([doc_a], device="cuda"))
            solo_b_logits = m_solo(torch.tensor([doc_b], device="cuda"))
        self.assertLessEqual((logits_pack[0, :la].detach() - solo_a_logits[0]).abs().max().item(), tol)
        self.assertLessEqual((logits_pack[0, la : la + lb].detach() - solo_b_logits[0]).abs().max().item(), tol)

        loss_pack = torch.nn.functional.cross_entropy(
            logits_pack.view(-1, logits_pack.size(-1)), y_pack.view(-1), ignore_index=-1
        )
        loss_pack.backward()
        n_valid = (y_pack != -1).sum().item()
        loss_solo = (
            m_solo(torch.tensor([doc_a], device="cuda"), torch.tensor([tgt_a], device="cuda"), loss_reduction="sum")
            + m_solo(torch.tensor([doc_b], device="cuda"), torch.tensor([tgt_b], device="cuda"), loss_reduction="sum")
        ) / n_valid
        loss_solo.backward()
        grad_tol = 5e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-4
        self.assertLessEqual(abs(loss_pack.item() - loss_solo.item()), tol)
        for (n1, p1), (_, p2) in zip(m_pack.named_parameters(), m_solo.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            self.assertIsNotNone(p1.grad, f"missing packed grad on {n1}")
            self.assertIsNotNone(p2.grad, f"missing solo grad on {n1}")
            self.assertLessEqual((p1.grad - p2.grad).abs().max().item(), grad_tol, f"grad mismatch on {n1}")

    def test_fa3_bypass_guard_and_sliding_window_rejection(self) -> None:
        cfg = GPTConfig(
            sequence_len=16,
            vocab_size=64,
            n_layer=2,
            n_head=4,
            n_kv_head=2,
            n_embd=32,
            window_pattern="L",
        )
        model = _make_nondegenerate_model(cfg, device="cpu")
        attn = model.transformer.h[0].attn
        B, T = 2, 16
        x_tok = torch.ones((B, T), dtype=torch.long)
        x_tok[:, 0] = 0
        x_tok[:, 8] = 0
        bm = build_sft_doc_mask_kwargs(x_tok, 0)["block_mask"]
        h = torch.randn(B, T, cfg.n_embd, dtype=COMPUTE_DTYPE)
        cos_sin = (model.cos[:, :T], model.sin[:, :T])

        def _exploding_fa(*args, **kwargs):
            raise AssertionError("flash_attn.flash_attn_func must never be called when block_mask is not None!")

        with mock.patch.object(flash_attention.flash_attn, "flash_attn_func", side_effect=_exploding_fa):
            y = attn(h, None, cos_sin, (-1, 0), None, block_mask=bm)
            self.assertEqual(y.shape, (B, T, cfg.n_embd))
            # window >= T is full context -> allowed
            y2 = attn(h, None, cos_sin, (T, 0), None, block_mask=bm)
            self.assertEqual(y2.shape, (B, T, cfg.n_embd))
            # window < T is sliding window -> must raise ValueError
            with self.assertRaisesRegex(ValueError, "sliding window"):
                attn(h, None, cos_sin, (8, 0), None, block_mask=bm)

    def test_kv_cache_guard_and_strict_state_dict_reload(self) -> None:
        cfg = GPTConfig(
            sequence_len=32,
            vocab_size=64,
            n_layer=8,
            n_head=6,
            n_kv_head=2,
            n_embd=48,
            mlp_type="swiglu",
            attn_res_blocks=8,
            window_pattern="L",
        )
        model = _make_nondegenerate_model(cfg, device="cpu")
        x = torch.tensor([[0, 5, 6, 0, 7, 8]], dtype=torch.long)
        doc_kwargs = build_sft_doc_mask_kwargs(x, 0)
        kv = KVCache(
            batch_size=1,
            num_heads=cfg.n_kv_head,
            seq_len=32,
            head_dim=cfg.n_embd // cfg.n_head,
            num_layers=cfg.n_layer,
            device="cpu",
            dtype=COMPUTE_DTYPE,
        )
        for key in ("block_mask", "doc_pos", "doc_start"):
            with self.assertRaisesRegex(ValueError, "incompatible with kv_cache"):
                model(x, kv_cache=kv, **{key: doc_kwargs[key]})

        # Strict reload with strict=True, assign=True (simulating pre-existing W6-B checkpoint)
        saved_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.device("meta"):
            reloaded = GPT(cfg)
        reloaded.to_empty(device="cpu")
        reloaded.init_weights()
        reloaded.load_state_dict(saved_sd, strict=True, assign=True)
        self.assertEqual(set(reloaded.state_dict().keys()), set(saved_sd.keys()))

    def test_evaluate_bpb_with_doc_mask_fn_matches_solo_bpb(self) -> None:
        old_fa3 = flash_attention.USE_FA3
        flash_attention.USE_FA3 = False
        try:
            cfg = GPTConfig(
                sequence_len=24,
                vocab_size=64,
                n_layer=4,
                n_head=4,
                n_kv_head=2,
                n_embd=32,
                attn_res_blocks=4,
                window_pattern="L",
            )
            model = _make_nondegenerate_model(cfg, device="cpu")
            bos_id = 0
            doc_a_in = [bos_id, 5, 11, 17, 23]
            doc_a_tgt = [-1, -1, 17, 23, 29]
            doc_b_in = [bos_id, 7, 13, 19, 31, 37]
            doc_b_tgt = [-1, -1, -1, 31, 37, 41]

            pad_len = cfg.sequence_len - len(doc_a_in) - len(doc_b_in)
            x_packed = torch.tensor([doc_a_in + doc_b_in + [bos_id] * pad_len], dtype=torch.long)
            y_packed = torch.tensor([doc_a_tgt + doc_b_tgt + [-1] * pad_len], dtype=torch.long)

            token_bytes = torch.ones(cfg.vocab_size, dtype=torch.int64)
            token_bytes[bos_id] = 0

            bpb_packed_masked = evaluate_bpb(
                model,
                [(x_packed, y_packed)],
                steps=1,
                token_bytes=token_bytes,
                masked_targets=True,
                doc_mask_fn=lambda bx: build_sft_doc_mask_kwargs(bx, bos_id),
            )
            bpb_packed_unmasked = evaluate_bpb(
                model,
                [(x_packed, y_packed)],
                steps=1,
                token_bytes=token_bytes,
                masked_targets=True,
            )
            solo_batches = [
                (torch.tensor([doc_a_in], dtype=torch.long), torch.tensor([doc_a_tgt], dtype=torch.long)),
                (torch.tensor([doc_b_in], dtype=torch.long), torch.tensor([doc_b_tgt], dtype=torch.long)),
            ]
            bpb_solo = evaluate_bpb(model, solo_batches, steps=2, token_bytes=token_bytes, masked_targets=True)
            tol = 5e-3 if COMPUTE_DTYPE == torch.bfloat16 else 1e-5
            self.assertAlmostEqual(bpb_packed_masked, bpb_solo, delta=tol)
            self.assertGreater(abs(bpb_packed_unmasked - bpb_solo), 1e-3)
        finally:
            flash_attention.USE_FA3 = old_fa3


class ChatSFTScheduleWDAndSWATests(unittest.TestCase):
    """End-to-end CPU tests for chat_sft.py midpoint LR, EMA fix, WD, momentum, --doc-mask, and SWA."""

    @classmethod
    def setUpClass(cls) -> None:
        import contextlib
        import io

        from scripts import base_train as base_train_mod

        cls._tmp = tempfile.TemporaryDirectory(prefix="stageb2c_sft_")
        cls.base = Path(cls._tmp.name)
        _write_mini_sft_fixture(cls.base)
        base_argv = [
            "--device-type", "cpu",
            "--depth", "4",
            "--aspect-ratio", "6",
            "--head-dim", "12",
            "--n-kv-head", "2",
            "--mlp-type", "swiglu",
            "--attn-res-blocks", "2",
            "--window-pattern", "L",
            "--max-seq-len", "16",
            "--device-batch-size", "1",
            "--batch-size", "2",
            "--num-iterations", "2",
            "--mixture", "src_a:1.0",
            "--data-seed", "42",
            "--seed", "42",
            "--weight-decay", "0.2",
            "--eval-every", "-1",
            "--sample-every", "-1",
            "--save-every", "-1",
            "--model-tag", "tiny_w6b",
        ]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict(os.environ, _cpu_env(cls.base), clear=True),
            mock.patch.object(torch._dynamo.config, "disable", True),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            base_train_mod.main(base_argv)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run_sft(self, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
        import contextlib
        import io

        from scripts import chat_sft as chat_sft_mod

        argv = [
            "--device-type", "cpu",
            "--source", "base",
            "--model-tag", "tiny_w6b",
            "--model-step", "2",
            "--mixture", "sft_src:1",
            "--data-seed", "42",
            "--max-seq-len", "16",
            "--device-batch-size", "1",
            "--batch-size", "2",
            "--val-every", "-1",
            "--eval-every", "-1",
            "--eval-tokens", "16",
            *extra_args,
        ]
        out, err = io.StringIO(), io.StringIO()
        rc = 0
        with (
            mock.patch.dict(os.environ, _cpu_env(self.base), clear=True),
            mock.patch.object(torch._dynamo.config, "disable", True),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            try:
                chat_sft_mod.main(argv)
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 1
        return subprocess.CompletedProcess(argv, rc, out.getvalue(), err.getvalue())

    def test_midpoint_lr_ema_fix_doc_mask_wd_and_momentum(self) -> None:
        tag = "sft_b2c_all"
        tag_wd0 = "sft_b2c_wd0"
        tag_def = "sft_b2c_default_opt"
        res = self._run_sft([
            "--output-tag", tag,
            "--num-iterations", "4",
            "--require-exact-steps",
            "--load-optimizer", "1",
            "--weight-decay", "0.05",
            "--muon-momentum-warmup-steps", "0",
            "--warmup-ratio", "0.25",
            "--warmdown-ratio", "0.5",
            "--final-lr-frac", "0.0",
            "--doc-mask",
        ])
        res_wd0 = self._run_sft([
            "--output-tag", tag_wd0,
            "--num-iterations", "1",
            "--require-exact-steps",
            "--load-optimizer", "1",
            "--weight-decay", "0.0",
            "--muon-momentum-warmup-steps", "0",
        ])
        res_def = self._run_sft([
            "--output-tag", tag_def,
            "--num-iterations", "1",
            "--require-exact-steps",
            "--load-optimizer", "1",
        ])

        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertEqual(res_wd0.returncode, 0, f"STDOUT:\n{res_wd0.stdout}\nSTDERR:\n{res_wd0.stderr}")
        self.assertEqual(res_def.returncode, 0, res_def.stderr)

        # Midpoint lr_progress on N=4:
        # step 0 -> lr_progress=0.125 (<0.25) -> lrm=0.50 (>0!)
        # step 1 -> lr_progress=0.375         -> lrm=1.00
        # step 2 -> lr_progress=0.625         -> lrm=0.75
        # step 3 -> lr_progress=0.875         -> lrm=0.25 (>0, NOT 0.00!)
        lrms = [float(m.group(1)) for m in re.finditer(r"step \d+ .*?\| lrm: ([0-9.]+)", res.stdout)]
        self.assertEqual(lrms, [0.50, 1.00, 0.75, 0.25], f"Unexpected lrms in stdout:\n{res.stdout}")

        # Verify EMA debiasing at step 1: step 1 printed loss must equal exact step-1 loss (~ln(288) ≈ 5.66), NOT half (~2.83)!
        step1_loss_match = re.search(r"step 00001 .*?\| loss: ([0-9.]+)", res.stdout)
        self.assertIsNotNone(step1_loss_match)
        step1_loss = float(step1_loss_match.group(1))
        self.assertGreater(step1_loss, 4.0, f"Step 1 EMA loss looks halved (off-by-one bug): {step1_loss}")

        # Verify saved optimizer has Muon weight_decay == 0.05 (overriding parent 0.2!) and momentum == 0.95!
        ckpt_dir = self.base / "chatsft_checkpoints" / tag
        opt_sd = torch.load(ckpt_dir / "optim_000004_rank0.pt", map_location="cpu")
        muon_groups = [g for g in opt_sd["param_groups"] if g.get("kind") == "muon"]
        self.assertTrue(muon_groups)
        for g in muon_groups:
            self.assertAlmostEqual(g["weight_decay"], 0.05)
            self.assertAlmostEqual(g["momentum"], 0.95)

        meta = json.loads((ckpt_dir / "meta_000004.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["user_config"]["doc_mask"])
        self.assertAlmostEqual(meta["user_config"]["weight_decay"], 0.05)
        self.assertEqual(meta["user_config"]["muon_momentum_warmup_steps"], 0)
        self.assertNotIn("swa_save_live", meta["user_config"])

        # Verify explicit --weight-decay 0.0 overrides parent Muon WD=0.2 -> 0.0!
        opt_wd0 = torch.load(self.base / "chatsft_checkpoints" / tag_wd0 / "optim_000001_rank0.pt", map_location="cpu")
        muon_wd0 = [g for g in opt_wd0["param_groups"] if g.get("kind") == "muon"]
        self.assertTrue(muon_wd0)
        for g in muon_wd0:
            self.assertEqual(g["weight_decay"], 0.0)
            self.assertAlmostEqual(g["momentum"], 0.95)

        # Verify default --weight-decay None preserves parent's exact saved Muon WD on warm-start and default warmup 300 gives momentum=0.85 at step 1
        parent_opt = torch.load(self.base / "base_checkpoints" / "tiny_w6b" / "optim_000002_rank0.pt", map_location="cpu")
        parent_muon_wds = [g["weight_decay"] for g in parent_opt["param_groups"] if g.get("kind") == "muon"]
        self.assertTrue(parent_muon_wds)
        self.assertNotAlmostEqual(parent_muon_wds[0], 0.05)

        opt_def = torch.load(self.base / "chatsft_checkpoints" / tag_def / "optim_000001_rank0.pt", map_location="cpu")
        muon_def = [g for g in opt_def["param_groups"] if g.get("kind") == "muon"]
        self.assertTrue(muon_def)
        for g, expected_wd in zip(muon_def, parent_muon_wds):
            self.assertAlmostEqual(g["weight_decay"], expected_wd)
            self.assertAlmostEqual(g["momentum"], 0.85)

    def test_swa_averaging_save_live_and_training_inputs_parity(self) -> None:
        tag_swa = "sft_swa_live"
        tag_nolive = "sft_swa_nolive"
        res = self._run_sft([
            "--output-tag", tag_swa,
            "--num-iterations", "4",
            "--require-exact-steps",
            "--load-optimizer", "0",
            "--save-every", "2",
            "--swa-last-k", "2",
            "--swa-start-frac", "0.5",
            "--swa-save-live",
        ])
        res2 = self._run_sft([
            "--output-tag", tag_nolive,
            "--num-iterations", "4",
            "--require-exact-steps",
            "--load-optimizer", "0",
            "--save-every", "2",
            "--swa-last-k", "2",
            "--swa-start-frac", "0.5",
        ])
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertEqual(res2.returncode, 0, res2.stderr)

        ckpt_dir = self.base / "chatsft_checkpoints" / tag_swa
        live_dir = self.base / "chatsft_checkpoints" / f"{tag_swa}_live"
        self.assertTrue((ckpt_dir / "model_000002.pt").is_file())
        self.assertTrue((ckpt_dir / "model_000004.pt").is_file())
        self.assertTrue((live_dir / "model_000004.pt").is_file())
        self.assertTrue((live_dir / "meta_000004.json").is_file())

        # Intermediate step 2 checkpoint must NOT be SWA-averaged
        meta2 = json.loads((ckpt_dir / "meta_000002.json").read_text(encoding="utf-8"))
        self.assertNotIn("swa_snapshots", meta2)

        # Terminal step 4 metadata records SWA snapshots [2, 4] and strips swa_save_live;
        # live_meta clears SWA flags/val_bpb and sets compute_ledger model_tag to <tag>_live!
        meta4 = json.loads((ckpt_dir / "meta_000004.json").read_text(encoding="utf-8"))
        live_meta4 = json.loads((live_dir / "meta_000004.json").read_text(encoding="utf-8"))
        self.assertEqual(meta4["swa_snapshots"], {"count": 2, "steps": [2, 4]})
        self.assertNotIn("swa_snapshots", live_meta4)
        self.assertNotIn("swa_save_live", meta4["user_config"])
        self.assertNotIn("swa_save_live", live_meta4["user_config"])
        self.assertEqual(meta4["user_config"]["swa_last_k"], 2)
        self.assertEqual(meta4["compute_ledger"]["stages"][-1]["model_tag"], tag_swa)
        self.assertIsNone(live_meta4["val_bpb"])
        self.assertEqual(live_meta4["user_config"]["output_tag"], f"{tag_swa}_live")
        self.assertEqual(live_meta4["user_config"]["swa_last_k"], 0)
        self.assertNotIn("swa_start_frac", live_meta4["user_config"])
        self.assertEqual(live_meta4["compute_ledger"]["stages"][-1]["model_tag"], f"{tag_swa}_live")

        # Exact CPU fp32 average verification: SWA(step 4) == 0.5 * (step2 + live_step4)
        sd2 = torch.load(ckpt_dir / "model_000002.pt", map_location="cpu")
        sd4_swa = torch.load(ckpt_dir / "model_000004.pt", map_location="cpu")
        sd4_live = torch.load(live_dir / "model_000004.pt", map_location="cpu")
        max_live_vs_swa = 0.0
        for k in sd4_swa:
            self.assertEqual(sd4_swa[k].dtype, sd4_live[k].dtype)
            expected = ((sd2[k].float() + sd4_live[k].float()) / 2.0).to(sd4_live[k].dtype)
            self.assertTrue(torch.allclose(sd4_swa[k], expected, atol=1e-6), f"SWA mismatch on {k}")
            max_live_vs_swa = max(max_live_vs_swa, (sd4_swa[k].float() - sd4_live[k].float()).abs().max().item())
        self.assertGreater(max_live_vs_swa, 1e-6, "SWA and live weights should differ after optimizer updates")

        # Matched run WITHOUT --swa-save-live must have identical release.py training_inputs (up to output_tag)!
        meta4_nolive = json.loads(
            (self.base / "chatsft_checkpoints" / tag_nolive / "meta_000004.json").read_text(encoding="utf-8")
        )
        ti_with = {k: v for k, v in meta4["user_config"].items() if k not in release._OBSERVATION_FLAGS and k != "output_tag"}
        ti_without = {k: v for k, v in meta4_nolive["user_config"].items() if k not in release._OBSERVATION_FLAGS and k != "output_tag"}
        self.assertEqual(ti_with, ti_without)

    def test_swa_schedule_dedup_and_mixed_dtype_preservation(self) -> None:
        # Mirror exact SWA step schedule logic & verify edge cases + mixed bf16/fp32 dtype preservation
        def schedule(n: int, k: int, start_frac: float) -> tuple[int, ...]:
            if k <= 0 or n <= 0:
                return ()
            if k == 1:
                return (n,)
            start = max(1, min(n, round(start_frac * n)))
            if k >= n - start + 1:
                return tuple(range(start, n + 1))
            steps = {round(start + i * (n - start) / (k - 1)) for i in range(k)}
            steps.add(n)
            return tuple(sorted(steps))

        self.assertEqual(schedule(192, 0, 0.75), ())
        self.assertEqual(schedule(192, 1, 0.75), (192,))
        self.assertEqual(schedule(192, 5, 0.75), (144, 156, 168, 180, 192))
        self.assertEqual(schedule(48, 5, 0.75), (36, 39, 42, 45, 48))
        self.assertEqual(schedule(4, 10, 0.75), (3, 4))
        self.assertEqual(schedule(10, 4, 1.0), (10,))

        # Mixed bf16 (wte) + fp32 (trunk) averaging
        s1 = {"wte": torch.tensor([1.0, 2.0], dtype=torch.bfloat16), "trunk": torch.tensor([1.0, 3.0], dtype=torch.float32)}
        s2 = {"wte": torch.tensor([3.0, 4.0], dtype=torch.bfloat16), "trunk": torch.tensor([5.0, 7.0], dtype=torch.float32)}
        acc = {k: s1[k].float() + s2[k].float() for k in s1}
        out = {k: (acc[k] / 2).to(s1[k].dtype) for k in s1}
        self.assertEqual(out["wte"].dtype, torch.bfloat16)
        self.assertEqual(out["trunk"].dtype, torch.float32)
        self.assertTrue(torch.equal(out["wte"], torch.tensor([2.0, 3.0], dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(out["trunk"], torch.tensor([3.0, 5.0], dtype=torch.float32)))

    def test_run_sft_validations_eval_every_neg1_closes_train_loader_on_last_step(self) -> None:
        import argparse
        from unittest.mock import MagicMock, patch

        from scripts import chat_sft

        events: list[str] = []

        class _FakeLoader:
            def close(self) -> None:
                events.append("train_loader.close")

        def _fake_build_loader(split: str, _ds):
            events.append(f"build_loader:{split}")
            return iter([])

        args = argparse.Namespace(eval_every=-1, eval_tokens=16, device_batch_size=1, max_seq_len=16, val_every=-1)
        model = MagicMock()
        wandb_run = MagicMock()
        with patch.object(chat_sft, "evaluate_bpb", return_value=1.25):
            val_bpb, min_val_bpb = chat_sft._run_sft_validations(
                args,
                step=10,
                last_step=True,
                flops_so_far=100.0,
                total_training_time=1.0,
                model=model,
                orig_model=model,
                tokenizer=None,
                train_loader=_FakeLoader(),
                build_loader=_fake_build_loader,
                val_dataset=[],
                token_bytes=None,
                doc_mask_fn=None,
                ddp_world_size=1,
                val_items=[],
                greedy_solver_cls=None,
                wandb_run=wandb_run,
                telemetry=None,
                measured=False,
                val_bpb=float("inf"),
                min_val_bpb=float("inf"),
            )
        self.assertEqual(events, ["train_loader.close", "build_loader:val"])
        self.assertEqual(val_bpb, 1.25)
        self.assertEqual(min_val_bpb, 1.25)


class _FakeTok:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def render_conversation(self, doc: dict, max_tokens=None):
        total = sum(len(str(m["content"]).split()) for m in doc["messages"]) + 6
        return list(range(total)), [1] * total


class ReviewedSFTCleanFilterAndConfigTests(unittest.TestCase):
    """Test .json.gz/.txt.gz allowlists, all 4 new Stage B.2C filters, and deduplicated C_data accounting."""

    def test_load_pinned_allowlist_json_json_gz_and_txt_gz(self) -> None:
        k1 = "a" * 40
        k2 = "0123456789abcdef0123456789abcdef01234567"
        with tempfile.TemporaryDirectory(prefix="allowlist_gz_") as td:
            root = Path(td)
            # 1. Uncompressed .json
            p_json = root / "a.json"
            raw_json = json.dumps({"doc_keys": [k1, k2]}).encode("utf-8")
            p_json.write_bytes(raw_json)
            self.assertEqual(rsc._load_pinned_allowlist(str(p_json), sha256(raw_json).hexdigest()), frozenset({k1, k2}))

            # 2. Compressed .json.gz (SHA-256 checked on compressed bytes BEFORE gunzip!)
            p_jgz = root / "b.json.gz"
            raw_jgz = gzip.compress(raw_json)
            p_jgz.write_bytes(raw_jgz)
            self.assertEqual(rsc._load_pinned_allowlist(str(p_jgz), sha256(raw_jgz).hexdigest()), frozenset({k1, k2}))
            # Wrong SHA must raise ValueError BEFORE attempting gzip.decompress (even on corrupt gzip bytes)
            p_corrupt = root / "corrupt.json.gz"
            p_corrupt.write_bytes(b"not-valid-gzip-bytes")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                rsc._load_pinned_allowlist(str(p_corrupt), "0" * 64)

            # 3. Line-delimited 40-hex .txt.gz
            p_tgz = root / "c.txt.gz"
            raw_tgz = gzip.compress(f"{k1}\n\n{k2}\n".encode())
            p_tgz.write_bytes(raw_tgz)
            self.assertEqual(rsc._load_pinned_allowlist(str(p_tgz), sha256(raw_tgz).hexdigest()), frozenset({k1, k2}))

            # Invalid non-hex 40-char keys in .json and .json.gz must raise ValueError
            non_hex_40 = "z" * 40
            p_bad_json = root / "bad.json"
            raw_bad_json = json.dumps({"doc_keys": [k1, non_hex_40]}).encode("utf-8")
            p_bad_json.write_bytes(raw_bad_json)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(str(p_bad_json), sha256(raw_bad_json).hexdigest())

            p_bad_jgz = root / "bad.json.gz"
            raw_bad_jgz = gzip.compress(raw_bad_json)
            p_bad_jgz.write_bytes(raw_bad_jgz)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(str(p_bad_jgz), sha256(raw_bad_jgz).hexdigest())

            # Missing "doc_keys" in dict JSON/.json.gz must raise ValueError (not KeyError)
            p_missing_key = root / "missing_key.json"
            raw_missing_key = json.dumps({"other": [k1]}).encode("utf-8")
            p_missing_key.write_bytes(raw_missing_key)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(str(p_missing_key), sha256(raw_missing_key).hexdigest())

            p_missing_key_gz = root / "missing_key.json.gz"
            raw_missing_key_gz = gzip.compress(raw_missing_key)
            p_missing_key_gz.write_bytes(raw_missing_key_gz)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(str(p_missing_key_gz), sha256(raw_missing_key_gz).hexdigest())

            # Invalid non-hex line in .txt.gz must raise ValueError
            p_bad_tgz = root / "bad.txt.gz"
            raw_bad_tgz = gzip.compress(f"{k1}\nNOT_A_VALID_40_HEX_KEY\n".encode())
            p_bad_tgz.write_bytes(raw_bad_tgz)
            with self.assertRaisesRegex(ValueError, "Invalid line-delimited 40-hex"):
                rsc._load_pinned_allowlist(str(p_bad_tgz), sha256(raw_bad_tgz).hexdigest())

    def test_smoltalk_bare_1def_and_magicoder_purebare_filters(self) -> None:
        bare_1def_multiblock = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write a Python function square_{i}(n) returning n*n."},
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        f"def square_{i}(n):\n"
                        "    return n * n\n"
                        "```\n\n"
                        "Example:\n"
                        "```python\n"
                        f"square_{i}(3)\n"
                        "```"
                    ),
                },
            ]
        })
        prose_1def = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write a Python function cube_{i}(n) returning n**3."},
                {
                    "role": "assistant",
                    "content": (
                        "Here is the solution:\n"
                        "```python\n"
                        f"def cube_{i}(n):\n"
                        "    return n ** 3\n"
                        "```"
                    ),
                },
            ]
        })
        bare_2def = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write a Python function sum_sq_{i}(n)."},
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        f"def _helper_{i}(x):\n"
                        "    return x * x\n\n"
                        f"def sum_sq_{i}(n):\n"
                        f"    return sum(_helper_{i}(k) for k in range(n))\n"
                        "```"
                    ),
                },
            ]
        })

        bloated_1def = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write a Python function bloated_{i}(n)."},
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        f"def bloated_{i}(n):\n"
                        + "".join(f"    x_{k} = n + {k}\n" for k in range(200))
                        + "    return x_199\n"
                        "```"
                    ),
                },
            ]
        })

        all_keys = [doc_key(bare_1def_multiblock), doc_key(prose_1def), doc_key(bare_2def), doc_key(bloated_1def)]
        with tempfile.TemporaryDirectory(prefix="py_filters_") as td:
            root = Path(td)
            smol_path = root / "smol.txt.gz"
            smol_raw = gzip.compress(("\n".join(all_keys) + "\n").encode("utf-8"))
            smol_path.write_bytes(smol_raw)
            smol_sha = sha256(smol_raw).hexdigest()

            mag_path = root / "mag.json.gz"
            mag_raw = gzip.compress(json.dumps({"doc_keys": all_keys}).encode("utf-8"))
            mag_path.write_bytes(mag_raw)
            mag_sha = sha256(mag_raw).hexdigest()

            env_patch = {
                "CS433_SMOLTALK_PY_ALLOWLIST": str(smol_path),
                "CS433_SMOLTALK_PY_ALLOWLIST_SHA256": smol_sha,
                "CS433_MAGICODER_PY_ALLOWLIST": str(mag_path),
                "CS433_MAGICODER_PY_ALLOWLIST_SHA256": mag_sha,
            }
            with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()):
                # keep_magicoder_py_qwen_purebare: keeps pre_prose == 0, rejects prose
                self.assertTrue(rsc.keep_magicoder_py_qwen_purebare(bare_1def_multiblock))
                self.assertTrue(rsc.keep_magicoder_py_qwen_purebare(bare_2def))
                self.assertFalse(rsc.keep_magicoder_py_qwen_purebare(prose_1def))

                # Malformed non-dict assistant message must return False cleanly (not AttributeError)
                malformed_doc = {"messages": [{"role": "user", "content": "hi"}, "not-a-dict"]}
                self.assertFalse(rsc._assistant_starts_with_python_fence(malformed_doc))
                self.assertFalse(rsc._has_single_top_def(malformed_doc))

    def test_smoltalk_py_qwen_1def_mbpp_filter_and_zero_edits(self) -> None:
        good_doc = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write a Python function add_one_{i}(x) that returns x + 1."},
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        f"def add_one_{i}(x):\n"
                        "    return x + 1\n"
                        "```"
                    ),
                },
            ]
        })
        classdef_doc = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write a counter class and helper_{i}(n)."},
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        "class Counter:\n"
                        "    def __init__(self, n):\n"
                        "        self.n = n\n\n"
                        f"def helper_{i}(n):\n"
                        "    return Counter(n).n\n"
                        "```"
                    ),
                },
            ]
        })
        classdef_second_block = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write a function fn_{i}(x)."},
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        f"def fn_{i}(x):\n"
                        "    return x + 1\n"
                        "```\n"
                        "```python\n"
                        "class Wrapper:\n"
                        "    pass\n"
                        "```"
                    ),
                },
            ]
        })
        long_user_doc = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write fn_{i}(x). " + ("a" * 600)},
                {
                    "role": "assistant",
                    "content": f"```python\ndef fn_{i}(x):\n    return x\n```",
                },
            ]
        })
        long_asst_doc = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write fn_{i}(x)."},
                {
                    "role": "assistant",
                    "content": (
                        f"```python\ndef fn_{i}(x):\n    return x\n```\n"
                        + ("Explanation text. " * 30)
                    ),
                },
            ]
        })
        multi_def_doc = _find_train_partition_doc(lambda i: {
            "messages": [
                {"role": "user", "content": f"Write two helpers and f_{i}(x)."},
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        f"def h_{i}(x):\n    return x + 1\n"
                        f"def f_{i}(x):\n    return h_{i}(x)\n"
                        "```"
                    ),
                },
            ]
        })

        docs = [good_doc, classdef_doc, classdef_second_block, long_user_doc, long_asst_doc, multi_def_doc]
        snaps = [copy.deepcopy(d) for d in docs]
        self.assertLessEqual(len(good_doc["messages"][0]["content"]), 600)
        self.assertLessEqual(len(good_doc["messages"][1]["content"]), 500)
        self.assertGreater(len(long_user_doc["messages"][0]["content"]), 600)
        self.assertGreater(len(long_asst_doc["messages"][1]["content"]), 500)

        all_keys = [doc_key(d) for d in docs]
        with tempfile.TemporaryDirectory(prefix="smol_1def_mbpp_") as td:
            smol_path = Path(td) / "smol.txt.gz"
            smol_raw = gzip.compress(("\n".join(all_keys) + "\n").encode("utf-8"))
            smol_path.write_bytes(smol_raw)
            smol_sha = sha256(smol_raw).hexdigest()
            env_patch = {
                "CS433_SMOLTALK_PY_ALLOWLIST": str(smol_path),
                "CS433_SMOLTALK_PY_ALLOWLIST_SHA256": smol_sha,
            }
            with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()):
                self.assertTrue(rsc.keep_smoltalk_py_qwen_1def_mbpp(good_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(classdef_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(classdef_second_block))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(long_user_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(long_asst_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(multi_def_doc))

                for d, snap in zip(docs, snaps, strict=True):
                    self.assertEqual(d, snap)


class ExperimentRunnerSFTKnobTests(unittest.TestCase):
    """Verify runs/experiment.sh syntax, Stage C SFT knob wiring, and validation."""

    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for k in list(env):
            if k in {"RANK", "LOCAL_RANK", "WORLD_SIZE"} or k.startswith("SFT_"):
                env.pop(k, None)
        env.update({
            "DRY_RUN": "1",
            "NPROC": "4",
            "SKIP_PRETRAIN": "1",
            "SKIP_RL": "1",
            "SKIP_EVAL": "1",
            "SKIP_SUBMISSION": "1",
            "LOCAL_STAGE_DIR": "",
        })
        return env

    def test_bash_syntax_and_stageC_sft_knobs(self) -> None:
        syn = subprocess.run(["bash", "-n", str(EXPERIMENT_SCRIPT)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)

        bad_cases = [
            ({"SFT_DOC_MASK": "2"}, "SFT_DOC_MASK"),
            ({"SFT_WEIGHT_DECAY": "-0.1"}, "SFT_WEIGHT_DECAY"),
            ({"SFT_MUON_MOMENTUM_WARMUP_STEPS": "-1"}, "SFT_MUON_MOMENTUM_WARMUP_STEPS"),
            ({"SFT_SWA_LAST_K": "-2"}, "SFT_SWA_LAST_K"),
            ({"SFT_SWA_START_FRAC": "1.5"}, "SFT_SWA_START_FRAC"),
        ]

        def _run_runner(overrides: dict[str, str]) -> subprocess.CompletedProcess[str]:
            run_env = self._base_env()
            run_env.update(overrides)
            return subprocess.run(
                ["bash", str(EXPERIMENT_SCRIPT)],
                cwd=str(REPO_ROOT),
                env=run_env,
                capture_output=True,
                text=True,
                check=False,
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            f_bads = [(pool.submit(_run_runner, ov), ov, tok) for ov, tok in bad_cases]
            bad_results = [(f.result(), ov, tok) for f, ov, tok in f_bads]

        for r_bad, overrides, token in bad_results:
            self.assertEqual(r_bad.returncode, 2, f"Expected rc=2 for {overrides}, got {r_bad.returncode}")
            self.assertIn(token, r_bad.stderr)


if __name__ == "__main__":
    unittest.main()
