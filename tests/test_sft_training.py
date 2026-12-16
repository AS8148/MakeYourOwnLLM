"""Tests of SFT training: the document mask of packed conversations and a tiny end-to-end run.

The document-mask tests check that a packed conversation gets the same logits (and bpb) as the
same conversation alone. The end-to-end test pretrains a tiny model with scripts/base_train.py
and fine-tunes it with scripts/chat_sft.py on CPU, on hand-written conversations.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from hashlib import sha256
from pathlib import Path
from unittest import mock

import torch

from nanochat import flash_attention
from nanochat.common import COMPUTE_DTYPE
from nanochat.dataset import write_parquet_docs
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig, build_sft_doc_mask_kwargs
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import RustBPETokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_nondegenerate_model(config: GPTConfig, *, device: str = "cpu", seed: int = 123) -> GPT:
    """Build a small GPT model with non-zero smear, AttnRes, value-embedding and output weights."""
    torch.manual_seed(seed)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    with torch.no_grad():
        # Activate every zero-init path so the parity tests exercise smear, AttnRes, VE, lm_head
        model.smear_lambda.fill_(0.5)
        torch.nn.init.normal_(model.smear_gate.weight, std=0.2)
        torch.nn.init.normal_(model.lm_head.weight, std=0.1)
        for name, param in model.named_parameters():
            if any(
                tok in name for tok in ("c_proj", "attn_res_", "read_proj", "readout", "ve_gate")
            ):
                torch.nn.init.normal_(param, std=0.15)
        model.backout_lambda.fill_(0.25)
    model.eval()
    return model


def _write_mini_sft_fixture(base: Path) -> None:
    """Create a tiny tokenizer, pretraining source and SFT source for CPU training runs."""
    docs = [f"Doc {i}: alpha beta gamma delta epsilon zeta eta theta " * 4 for i in range(48)]
    tok = RustBPETokenizer.train_from_iterator(iter(docs), vocab_size=288)
    tok.save(base / "tokenizer")
    specials = {tok.encode_special(s) for s in tok.get_special_tokens()}
    sizes = [
        0 if i in specials else len(tok.decode_single_token_bytes(i))
        for i in range(tok.get_vocab_size())
    ]
    torch.save(torch.tensor(sizes, dtype=torch.int32), base / "tokenizer" / "token_bytes.pt")

    pt_root = base / "data" / "src_a"
    tp = pt_root / "train" / "00000.parquet"
    vp = pt_root / "val" / "00000.parquet"
    write_parquet_docs(docs, str(tp), row_group_size=12)
    write_parquet_docs(docs[:4], str(vp), row_group_size=4)
    fp = sha256(
        (sha256(tp.read_bytes()).hexdigest() + sha256(vp.read_bytes()).hexdigest()).encode()
    ).hexdigest()
    (pt_root / "manifest.json").write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")

    sft_dir = base / "data" / "sft" / "sft_src"
    sft_dir.mkdir(parents=True, exist_ok=True)
    train_sft = sft_dir / "train.jsonl"
    val_sft = sft_dir / "val.jsonl"
    train_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Compute {i}+1"},
                {"role": "assistant", "content": f"{i + 1}"},
            ]
        }
        for i in range(64)
    ]
    val_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Compute {i}+2"},
                {"role": "assistant", "content": f"{i + 2}"},
            ]
        }
        for i in range(8)
    ]
    train_sft.write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    val_sft.write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")
    sft_fp = sha256(
        (
            sha256(train_sft.read_bytes()).hexdigest() + sha256(val_sft.read_bytes()).hexdigest()
        ).encode()
    ).hexdigest()
    (sft_dir / "manifest.json").write_text(json.dumps({"fingerprint": sft_fp}), encoding="utf-8")


def _cpu_env(base: Path) -> dict[str, str]:
    """Return the environment of a deterministic CPU training run under base."""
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


class DocMaskParityTests(unittest.TestCase):
    """A packed conversation under the document mask behaves as the same conversation alone."""

    def _assert_packed_vs_solo_parity(
        self,
        config: GPTConfig,
        *,
        device: str = "cpu",
        tol: float = 1e-5,
        use_compile: bool = False,
    ) -> None:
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
            row0 = (
                doc_a
                + doc_b
                + doc_c
                + [bos_id] * (config.sequence_len - len(doc_a) - len(doc_b) - len(doc_c))
            )
            row1 = doc_c + doc_a + [bos_id] * (config.sequence_len - len(doc_c) - len(doc_a))
            packed = torch.tensor([row0, row1], dtype=torch.long, device=device)

            doc_kwargs = build_sft_doc_mask_kwargs(packed, bos_id)
            if device == "cuda":
                self.assertFalse(isinstance(doc_kwargs["block_mask"], torch.Tensor))
            else:
                self.assertEqual(
                    doc_kwargs["block_mask"].shape, (2, 1, config.sequence_len, config.sequence_len)
                )

            with torch.no_grad():
                logits_packed = run_model(packed, **doc_kwargs)
                logits_unmasked = model(packed)
                self.assertTrue(torch.isfinite(logits_packed).all())

                # Compare each packed document span against a solo forward pass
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
            self.assertGreater(
                unmasked_diff_b,
                1e-2,
                f"Expected large unmasked cross-doc bleed, got {unmasked_diff_b}",
            )
        finally:
            flash_attention.USE_FA3 = old_fa3

    def test_packed_conversations_match_solo_with_attn_res_swiglu_and_gqa(self) -> None:
        # Geometry of the delivered model, scaled down: attn_res_blocks=8, window_pattern="L",
        # SwiGLU, grouped-query attention (n_head=6, n_kv_head=2)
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

    def test_packed_conversations_match_solo_with_standard_blocks(self) -> None:
        cfg = GPTConfig(
            sequence_len=32,
            vocab_size=64,
            n_layer=4,
            n_head=4,
            n_kv_head=4,
            n_embd=32,
            attn_res_blocks=0,
            window_pattern="L",
        )
        tol = 2e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-5
        self._assert_packed_vs_solo_parity(cfg, device="cpu", tol=tol)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_flex_attention_doc_mask_parity(self) -> None:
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
        # bf16 FlexAttention vs FA3 across 8 layers differs by ~1-2 bf16 ULP (~0.06), while the
        # unmasked bleed is >> 0.5
        tol = 8e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-4
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"flex_attention called without torch\.compile\(\)",
                category=UserWarning,
            )
            self._assert_packed_vs_solo_parity(cfg, device="cuda", tol=tol, use_compile=False)

        # One compiled graph checks the forward logits and the backward gradients (packed vs solo)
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
        self.assertEqual(
            dep_msgs, [], f"Unexpected DeprecationWarning in build_sft_doc_mask_kwargs: {dep_msgs}"
        )

        # Forward + backward through compiled CUDA FlexAttention
        logits_pack = compiled(x_pack, **dk)
        la, lb = len(doc_a), len(doc_b)
        with torch.no_grad():
            solo_a_logits = m_solo(torch.tensor([doc_a], device="cuda"))
            solo_b_logits = m_solo(torch.tensor([doc_b], device="cuda"))
        self.assertLessEqual(
            (logits_pack[0, :la].detach() - solo_a_logits[0]).abs().max().item(), tol
        )
        self.assertLessEqual(
            (logits_pack[0, la : la + lb].detach() - solo_b_logits[0]).abs().max().item(), tol
        )

        loss_pack = torch.nn.functional.cross_entropy(
            logits_pack.view(-1, logits_pack.size(-1)), y_pack.view(-1), ignore_index=-1
        )
        loss_pack.backward()
        n_valid = (y_pack != -1).sum().item()
        loss_solo = (
            m_solo(
                torch.tensor([doc_a], device="cuda"),
                torch.tensor([tgt_a], device="cuda"),
                loss_reduction="sum",
            )
            + m_solo(
                torch.tensor([doc_b], device="cuda"),
                torch.tensor([tgt_b], device="cuda"),
                loss_reduction="sum",
            )
        ) / n_valid
        loss_solo.backward()
        grad_tol = 5e-2 if COMPUTE_DTYPE == torch.bfloat16 else 1e-4
        self.assertLessEqual(abs(loss_pack.item() - loss_solo.item()), tol)
        for (n1, p1), (_, p2) in zip(m_pack.named_parameters(), m_solo.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            self.assertIsNotNone(p1.grad, f"missing packed grad on {n1}")
            self.assertIsNotNone(p2.grad, f"missing solo grad on {n1}")
            self.assertLessEqual(
                (p1.grad - p2.grad).abs().max().item(), grad_tol, f"grad mismatch on {n1}"
            )

    def test_doc_mask_never_calls_fa3_and_rejects_sliding_windows(self) -> None:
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
            raise AssertionError(
                "flash_attn.flash_attn_func must never be called when block_mask is not None!"
            )

        with mock.patch.object(
            flash_attention.flash_attn, "flash_attn_func", side_effect=_exploding_fa
        ):
            y = attn(h, None, cos_sin, (-1, 0), None, block_mask=bm)
            self.assertEqual(y.shape, (B, T, cfg.n_embd))
            # window >= T is full context -> allowed
            y2 = attn(h, None, cos_sin, (T, 0), None, block_mask=bm)
            self.assertEqual(y2.shape, (B, T, cfg.n_embd))
            # window < T is sliding window -> must raise ValueError
            with self.assertRaisesRegex(ValueError, "sliding window"):
                attn(h, None, cos_sin, (8, 0), None, block_mask=bm)

    def test_doc_mask_rejects_kv_cache_and_checkpoint_reloads_strictly(self) -> None:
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

        # Reload with strict=True, assign=True, as checkpoint_manager.build_model does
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
                model, [(x_packed, y_packed)], steps=1, token_bytes=token_bytes, masked_targets=True
            )
            solo_batches = [
                (
                    torch.tensor([doc_a_in], dtype=torch.long),
                    torch.tensor([doc_a_tgt], dtype=torch.long),
                ),
                (
                    torch.tensor([doc_b_in], dtype=torch.long),
                    torch.tensor([doc_b_tgt], dtype=torch.long),
                ),
            ]
            bpb_solo = evaluate_bpb(
                model, solo_batches, steps=2, token_bytes=token_bytes, masked_targets=True
            )
            tol = 5e-3 if COMPUTE_DTYPE == torch.bfloat16 else 1e-5
            self.assertAlmostEqual(bpb_packed_masked, bpb_solo, delta=tol)
            self.assertGreater(abs(bpb_packed_unmasked - bpb_solo), 1e-3)
        finally:
            flash_attention.USE_FA3 = old_fa3


class ChatSFTEndToEndTests(unittest.TestCase):
    """A tiny pretraining and SFT on CPU: LR schedule, debiased loss, weight decay, momentum."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="sft_training_")
        cls.base = Path(cls._tmp.name)
        _write_mini_sft_fixture(cls.base)
        base_argv = (
            "--device-type cpu --depth 4 --aspect-ratio 6 --head-dim 12 --n-kv-head 2 "
            "--mlp-type swiglu --attn-res-blocks 2 --window-pattern L --max-seq-len 16 "
            "--device-batch-size 1 --batch-size 2 --num-iterations 2 --mixture src_a:1.0 "
            "--data-seed 42 --seed 42 --weight-decay 0.2 --eval-every -1 --sample-every -1 "
            "--save-every -1 --model-tag tiny_base"
        ).split()
        res = cls._run_script("scripts.base_train", base_argv)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def _run_script(cls, module: str, argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", module, *argv],
            cwd=REPO_ROOT,
            env=_cpu_env(cls.base),
            capture_output=True,
            text=True,
            check=False,
        )

    def _run_sft(self, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
        argv = (
            "--device-type cpu --source base --model-tag tiny_base --model-step 2 "
            "--mixture sft_src:1 --data-seed 42 --max-seq-len 16 --device-batch-size 1 "
            "--batch-size 2 --val-every -1 --eval-every -1 --eval-tokens 16"
        ).split()
        argv += extra_args
        return self._run_script("scripts.chat_sft", argv)

    def test_sft_midpoint_lr_debiased_loss_weight_decay_and_momentum(self) -> None:
        tag = "sft_doc_mask"
        tag_wd0 = "sft_wd0"
        tag_def = "sft_default_optimizer"
        res = self._run_sft(
            f"--output-tag {tag} --num-iterations 4 --require-exact-steps --load-optimizer 1 "
            "--weight-decay 0.05 --muon-momentum-warmup-steps 0 --warmup-ratio 0.25 "
            "--warmdown-ratio 0.5 --final-lr-frac 0.0 --doc-mask".split()
        )
        res_wd0 = self._run_sft(
            f"--output-tag {tag_wd0} --num-iterations 1 --require-exact-steps --load-optimizer 1 "
            "--weight-decay 0.0 --muon-momentum-warmup-steps 0".split()
        )
        res_def = self._run_sft(
            f"--output-tag {tag_def} --num-iterations 1 --require-exact-steps "
            "--load-optimizer 1".split()
        )

        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertEqual(
            res_wd0.returncode, 0, f"STDOUT:\n{res_wd0.stdout}\nSTDERR:\n{res_wd0.stderr}"
        )
        self.assertEqual(res_def.returncode, 0, res_def.stderr)

        # Midpoint lr_progress on N=4:
        # step 0 -> lr_progress=0.125 (<0.25) -> lrm=0.50 (>0!)
        # step 1 -> lr_progress=0.375         -> lrm=1.00
        # step 2 -> lr_progress=0.625         -> lrm=0.75
        # step 3 -> lr_progress=0.875         -> lrm=0.25 (>0, NOT 0.00!)
        lrms = [
            float(m.group(1)) for m in re.finditer(r"step \d+ .*?\| lrm: ([0-9.]+)", res.stdout)
        ]
        self.assertEqual(
            lrms, [0.50, 1.00, 0.75, 0.25], f"Unexpected lrms in stdout:\n{res.stdout}"
        )

        # The debiased EMA at step 1 is the step-1 loss itself (~ln(288) ≈ 5.66), not half of it
        step1_loss_match = re.search(r"step 00001 .*?\| loss: ([0-9.]+)", res.stdout)
        self.assertIsNotNone(step1_loss_match)
        step1_loss = float(step1_loss_match.group(1))
        self.assertGreater(
            step1_loss, 4.0, f"Step 1 EMA loss looks halved (off-by-one bug): {step1_loss}"
        )

        # The saved Muon groups have weight decay 0.05 (not the parent's 0.2) and momentum 0.95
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

        # Verify explicit --weight-decay 0.0 overrides parent Muon WD=0.2 -> 0.0!
        opt_wd0 = torch.load(
            self.base / "chatsft_checkpoints" / tag_wd0 / "optim_000001_rank0.pt",
            map_location="cpu",
        )
        muon_wd0 = [g for g in opt_wd0["param_groups"] if g.get("kind") == "muon"]
        self.assertTrue(muon_wd0)
        for g in muon_wd0:
            self.assertEqual(g["weight_decay"], 0.0)
            self.assertAlmostEqual(g["momentum"], 0.95)

        # Without --weight-decay a warm start keeps the parent's saved Muon decay, and the default
        # momentum warmup of 300 steps gives momentum 0.85 at step 1
        parent_opt = torch.load(
            self.base / "base_checkpoints" / "tiny_base" / "optim_000002_rank0.pt",
            map_location="cpu",
        )
        parent_muon_wds = [
            g["weight_decay"] for g in parent_opt["param_groups"] if g.get("kind") == "muon"
        ]
        self.assertTrue(parent_muon_wds)
        self.assertNotAlmostEqual(parent_muon_wds[0], 0.05)

        opt_def = torch.load(
            self.base / "chatsft_checkpoints" / tag_def / "optim_000001_rank0.pt",
            map_location="cpu",
        )
        muon_def = [g for g in opt_def["param_groups"] if g.get("kind") == "muon"]
        self.assertTrue(muon_def)
        for g, expected_wd in zip(muon_def, parent_muon_wds):
            self.assertAlmostEqual(g["weight_decay"], expected_wd)
            self.assertAlmostEqual(g["momentum"], 0.85)


if __name__ == "__main__":
    unittest.main()
