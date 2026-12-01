# Architecture candidates under the CS-433 compute budget

The [architecture arena](experiment-plan.md#architecture-arena) starts with smaller versions of C0–C11 and restricted data. C0 is the starter control. C1 and C2 vary depth and width in opposite directions, motivated by the [upstream nanochat sweep](https://github.com/karpathy/nanochat/blob/dc54a1a3077cab11d68fac4c5d1cd5c51f5d8c7a/dev/LOG.md#L609-L625): at 10¹⁸ FLOPs, aspect ratio 64 beat 128 on validation BPB.

Compare C5 and C9 with C0 at the same executed depth and exposure. Use C0/C3/C4/C7 for the KV × FFN interaction and C0/C6 for the mid-depth read. C8 instead matches C0's PT cap, and C10 needs a same-backend FA3 C0 control.

## What stays fixed

- The [handout](../project_description_BuildYourOwnLLM.pdf) §§2–4, 5.3 and 7 and [starter rules](../README.md#8-rules-on-data-models-and-evaluation) require random initialization, catalog-only data built with the standard pipeline, the fixed 32,768-token tokenizer and a training lineage at or below **3 × 10¹⁸ FLOPs**. Do not budget against checker tolerance. Report exploration and declare data-selection compute separately. PT/SFT can use the existing Muon and AdamW with configurable groups. For optional fixed RL, select only the parent and domain token targets.
- Use the released evaluator, inference wrapper, `Engine` and solver for one greedy answer of at most 512 new tokens with the stock calculator. The hidden suite must finish offline within **two hours on one A100**, without auxiliary models or verifiers. Change layers inside the graph, not the cache protocol or decoding. The local RTX 4070 Ti (12,282 MiB) and historical speed do not establish A100 fit.
- Keep the [data lock](../configs/data/focused.lock.json), [focused mixture](../configs/mixtures/focused.json), tokenizer and V9 SFT fixed. Fetch weights target about 59.6% FineWeb, 20.5% FineMath and 19.9% CodeParrot; [bounded replay](diagnostic-toolbox.md#bounded-pt-context-replay) found different packed shares at contexts 1,024 and 2,048, over 2,097,152 targets each. The one-rank V9 replay covered 127 updates and 4,161,536 padded positions. Long PT replays, 177-update coverage and FineWeb5 used other inputs or comparisons.
- Handout Table 2's d12 trained on FineWeb with different SFT data and 85 SFT updates. Scores were 2.0/7.5/26.0/0.0% on arithmetic/GSM8K-easy/Python-math/MBPP-easy (8.87 overall). Use the official four-subset macro and the [held-back paired confirmation](experiment-plan.md#seeds-splits-and-promotion-rules).

### Starter defaults we carry forward

Use the resolved native `base_train` graph, not a bare `GPTConfig()` (which defaults to context 2,048 and `SSSL`). C0 keeps d12×768, six 128-wide Q/KV heads, all-global attention and ReLU². Depth, aspect ratio and head width jointly determine actual model width; changing depth alone at fixed aspect does not isolate depth.

The slate keeps parameter-free RMS norms, 1.2 scaling on normalized Q and K, RoPE base 100,000, untied input/readout embeddings, alternate-slot gated value tables, smear, residual and backout scalars, zero output-projection initialization and a 15-logit soft cap. These are model defaults, not course rules. Change one in a matched comparison if a measured failure or bottleneck warrants it.

BF16 CUDA SDPA is the planned training layout. The manifest checks the dispatched backend but does not force SDPA or identify its kernel. Keep the scorer layout common across arms and pinned separately; measure training memory and throughput and qualify the packaged A100 path separately.

**Reserve head-geometry contrast.** `--head-dim 64` gives C0 12 Q and 12 KV heads at width 768, with unchanged context, matrix dimensions and KV slab. The extra value gates add 432 weights and 2,592 FLOPs per position; 616 cheap-rung updates still fit. RoPE and QK normalization geometry, attention-map count and kernel shape change together. This is an optional native comparison at matched positions, with D01 ordinary and ragged cache checks.

## 2026 open-weight architecture evidence

Public configs describe mechanisms, while the benchmarks below use different budgets, data or harnesses. Even Flash-Next's 6B active backbone is over 50 times the starter's 110M matrix count, and those figures measure different things.

| Open-weight release and primary evidence | Architecture and evaluation details |
| --- | --- |
| **Qwen3.8-Flash-Next** — [26 Aug release](https://github.com/QwenLM/Qwen3.8-Flash-Next), [config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json), [card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md), [Qwen3.8-Next report](https://arxiv.org/html/2608.30320v1#S2.SS1). This Qwen4 preview has a 125B main model (6B active), 51B off-accelerator n-gram weights and separate 4B MTP. It uses 48 layers at width 2560, a 3:1 GDN/QSA schedule, four gated residual branches, 24Q/2KV × 256 in QSA, and 512 routed experts (10 routed plus one shared per token). | Continued PT switched global layers to QSA. Its 2048-selection limit does not prune a 1024-token prefix by itself. The 1M kernel test is separate from the native 262,144 context. The 25B-A3B GDN vs full-attention ablation (400B at 4K, then 80B at 32K) gains on GSM8K and MultiPL-E but loses on EvalPlus. The overall compute comparison also changes n-grams, residual gating and optimization. |
| **Kimi K3.1 Pro** — [24 Oct announcement](https://www.kimi.com/news/kimi-k3-1-pro), [card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md), [config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json). This 2.8T/104B-active model keeps 69 KDA layers and replaces 24 Gated MLA layers with Gated DSA. Residual blocks stay at size 12 ([K3 report](https://arxiv.org/html/2607.24653v1#S2)); the model also uses joint RL. | KDA carries state across tokens; attention residuals read across depth within a token. Neither ties depth weights. Top-2048 DSA does not imply pruning at 1024. The card defaults to max effort, temperature 1.0 and top-p 0.95; reported tests include agent harnesses. |
| **DeepSeek-V4.1-Flash** — [10 Sep release](https://api-docs.deepseek.com/news/news260910/), [report](https://arxiv.org/html/2609.19969v1#S2), [17 Oct 1017 update](https://api-docs.deepseek.com/news/news261017/) and [config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). A 552B backbone and 196B Engram weights, 8B active at prefill and 16B at decode. Decoder global KV comes from the final encoder state; CSA2 can share global KV, sparse indices or both, with layer-local KV and Q. | Local suffix replay is approximate. The 890 bytes/token figure covers compressed FP4 global KV, not total live state. October harness and self-feedback RL claims are separate from September architecture results. |
| **Qwen3.5-0.8B** — [config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json). Dense FFNs, 24×1024, FFN 3584, 18 GDN and six full-attention layers, 8Q/2KV × 256, tied 248,320 vocabulary and vision stack. | Periodic full attention with token recurrence also appears in a dense model. Its full-attention query width is 2048 and its cache and tokenizer differ from ours. |
| **MiniCPM5-1B** — [19 May release](https://github.com/OpenBMB/MiniCPM#-changelog), [config](https://huggingface.co/openbmb/MiniCPM5-1B/blob/main/config.json), [card](https://huggingface.co/openbmb/MiniCPM5-1B), [training diagram](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/assets/minicpm5/training_recipe.png). 1.081B total/680M non-embedding, dense 24×1536, SwiGLU 4608, 16Q/2KV × 128 (query width 2048), untied 130,560 vocabulary and context 131,072. | 200B mid-training and 400B SFT (half deep-thinking, half hybrid-thinking), plus decay stages and an unspecified stable-stage total. Two-stage reasoning RL and top-k reverse-KL specialist distillation precede the final checkpoint. The [Thinking leaderboard](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/assets/minicpm5/public_leaderboard_en.png) averages three LiveCodeBench-v6 runs and 16 AIME/HMMT runs; it does not isolate GQA or SwiGLU. |
| **MiniCPM5-2B** — [7 Sep release](https://github.com/OpenBMB/MiniCPM#-changelog), [config](https://huggingface.co/openbmb/MiniCPM5-2B/blob/main/config.json), [card](https://huggingface.co/openbmb/MiniCPM5-2B), [training diagram](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/assets/minicpm5/minicpm5_2b_training_recipe.jpg). The 2.517B model (1.982B non-embedding) uses 42×2048 and SwiGLU 6144, with the 1B model's head geometry, vocabulary and context. | The diagram shows 1T mid-training (600B at 32K, 400B at 128K) and 400B deep-thinking SFT after an unquantified base stage. It uses critic-based JustRL II and full-vocabulary reverse-KL distillation from 16 RL specialists, five agentic. Both sizes publish Apache-2.0 stage weights. The [maintainer](https://huggingface.co/openbmb/MiniCPM5-2B/discussions/3) identifies the report with sparse attention and 8T total as MiniCPM4. |
| **Lilavati** — [16 Oct report](https://udgamlabs.com/research/lilavati) and [BF16 weights/config](https://huggingface.co/udgamlabs/Lilavati/tree/main). Apache-2.0, 94.7M from scratch, 12×640, 10Q/2KV, 3:1 local/global, gated GELU, tied output. | GSM8K 54.7% uses one greedy program executed by its harness (55.0% with public weights and code); 72.3% uses a separate checker over 48 tries. Full TinyGSM-scale and other synthetic data; tokens and FLOPs undisclosed. The useful course comparison is program correctness versus formatting on Python-math. |

[Kimi's AttnRes Table 2](https://raw.githubusercontent.com/MoonshotAI/Attention-Residuals/master/Attention_Residuals.pdf) reports validation loss 1.931→1.909 with Block AttnRes in a hybrid MoE (194M active non-embedding, 38.7B tokens, context 8192). [Qwen's Table 6](https://arxiv.org/html/2608.30320v1#S2.T6) reports final training loss of 1.762 for Gated Residual, 1.766 for Block AttnRes (`S=2`) with GatedNorm, and 1.758 for Full AttnRes with GatedNorm at 28 layers. C6 tests a single gate rather than these depth-routing packages.

[LFM2.5-1.2B-Thinking](https://www.liquid.ai/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb) combines short convolutions and full attention with synthetic reasoning SFT and customized RL. Compare answer completion under the 512-token cap rather than its headline score. [Gemma 4 E2B](https://arxiv.org/html/2607.02770v2) uses per-layer embeddings and cross-layer KV sharing at 2.3B effective/~5B total; that cache differs from our fixed slab.

### Hosted claims and other controls

- **Qwen4-Max:** [Alibaba's 16 Nov launch](https://home.alibabagroup.com/en-US/document-2060139246777270272) describes a hosted 2.4T/71B-active MoE at 1M context with attention, residual and embedding changes. It announces smaller open weights, not an identification with Flash-Next. High-effort Work360 cost is for a different inference workload.
- **GLM-5.4:** [Z.ai's 23 Nov launch](https://z.ai/blog/glm-5.4) describes a hosted conversion of a pretrained ~750B base: two passes over 28 shared layers, learned update gates, reused sparse indices, first-pass sparse KV and second-pass local KV. Its 30B iso-parameter comparison uses ~10% more total training compute, 200K long-context SFT and thinking. It mentions 1B and 4B runs without controlled numbers. [GLM-5.3](https://z.ai/blog/glm-5.3) kept the 5.2 base and changed post-training.
- **GLM-5 attention ablation:** [Table 1](https://arxiv.org/html/2602.15763v2#S2.T1) has GQA-8 at 47.6/38.5 GSM8K/HumanEval versus plain MLA at 46.2/33.5 for a 744B/40B-active model. MLA-256 with headwise Muon splitting reaches 47.5/36.6, but also changes optimizer geometry. This contrasts GQA and MLA, not MHA and GQA. DSA was adapted from a dense checkpoint with another 20B tokens after warmup.
- **Smaller scale:** [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json) is 30×576, 9Q/3KV × 64, SwiGLU 1536, tied 49,152 vocabulary. The [FineMath ablation](https://arxiv.org/html/2502.02737v1) is on 1.7B after 3T tokens and 100B annealing; 11T is the 1.7B total. [Petty et al.](https://arxiv.org/html/2310.19956v2#S2.SS1) trade FFN width for depth at fixed residual/attention width and parameter count. [Ainslie et al.](https://arxiv.org/abs/2305.13245) uptrain GQA from an MHA checkpoint.
- **Code and math:** [Qwen2.5-Coder](https://arxiv.org/html/2409.12186v3) and its [0.5B config](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B/blob/8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301/config.json): 24×896, 14Q/2KV × 64, SwiGLU 4864, tied 151,936 vocabulary, 5.5T code/math/general tokens. [Phi-1](https://arxiv.org/html/2306.11644v2) reports 45% HumanEval for the finetuned 350M variant; [Qwen2.5-Math](https://arxiv.org/abs/2409.12122) uses specialized PT and tool/reward-driven post-training. [TinyGSM](https://arxiv.org/abs/2312.09241) reports 81.5% GSM8K with a 1.3B generator **and** 1.3B verifier.

## Candidate shortlist

These are the original 128-wide-head graphs. The arena reduces head and model width but keeps head counts and the intervention. All use the fixed vocabulary and a 1,024-token control context. Use `--window-pattern L` except for C10; `Q/KV × h` gives head counts and head width. Other starter components stay as above unless noted.

| ID | Intervention | Slots × hidden | Q/KV × h | FFN | Construction |
| --- | --- | ---: | ---: | --- | --- |
| [C0](#c0) | Starter graph control | 12 × 768 | 6/6 × 128 | ReLU² 3072 | `--depth 12 --aspect-ratio 64` |
| [C1](#c1) | Deep/narrow, shape only | 16 × 640 | 5/5 × 128 | ReLU² 2560 | `--depth 16 --aspect-ratio 40` |
| [C2](#c2) | Shallow/wide, shape only | 8 × 896 | 7/7 × 128 | ReLU² 3584 | `--depth 8 --aspect-ratio 112` |
| [C3](#c3) | Native KV-width package | 12 × 768 | 6/2 × 128 | ReLU² 3072 | C0 + `--n-kv-head 2`; Q width 768, KV width 256 |
| [C4](#c4) | Matched-matrix gated MLP | 12 × 768 | 6/6 × 128 | SwiGLU 2048 | C0 + `--mlp-type swiglu`; two 768→2048 projections and one 2048→768 projection |
| [C5](#c5) | Middle projection cycle | 12 × 768 | 6/6 × 128 | ReLU² 3072 | C0 + `--shared-depth`; 2 prefix + 4 projection sets visited twice + 2 suffix |
| [C6](#c6) | Token-conditioned mid-depth read | 12 × 768 | 6/6 × 128 | ReLU² 3072 | C0 + `--mid-depth-read`; no depth sharing or extra KV |
| [C7](#c7) | Native KV × gated FFN interaction | 12 × 768 | 6/2 × 128 | SwiGLU 2048 | C0 + `--n-kv-head 2 --mlp-type swiglu` |
| [C8](#c8) | d10 allocation probe | 10 × 640 | 5/5 × 128 | ReLU² 2560 | `--depth 10 --aspect-ratio 64`; same PT cap as C0 |
| [C9](#c9) | Full projection cycle | 12 × 768 | 6/6 × 128 | ReLU² 3072 | C0 + `--full-depth-cycle`; 6 projection sets visited twice, no untied end sets |
| [C10](#c10) | Stock local/global schedule; backend-gated | 12 × 768 | 6/6 × 128 | ReLU² 3072 | C0 with `--window-pattern SSSL`; last layer full |
| [C11](#c11) | Half Laplacian heads | 12 × 768 | 6/6 × 128 | ReLU² 3072 | C0 + `--laplacian-heads 3`; use `V − PV` in the first three heads per layer |

### C0

Use `--head-dim 128 --max-seq-len 1024 --window-pattern L` with the focused mixture and V9 SFT. Both Handout Table 2 and the [stock Web recipe](../runs/baseline.sh) use different inputs. A data-only comparison would hold C0 fixed and vary the recipe.

### C1

C1 adds successive transformations at nearly C0's stored size and nearly C2's FLOPs per position. Increasing depth at the starter aspect ratio would also increase model size. [Petty et al.](https://arxiv.org/html/2310.19956v2#S3) found tapering gains with depth on roughly 131B C4 tokens.

Test composition at common delivered positions; gains only at equal FLOPs could come from extra tokens. Gains just as large on simple items would not support a composition-specific effect. C1 has smaller projections but more attention work and a larger cache than C0.

### C2

C2 uses eight blocks, seven 128-wide heads and a wider FFN at almost C1's per-position cost. Widening d12 would buy fewer positions. Relative to C1, C2 has fewer value tables and a smaller KV cache, but wider activations per slot and a larger vocabulary projection. At matched exposure, compare MBPP signatures and passing tests separately from valid syntax and decode speed. This tests the whole shape, including depth.

### C3

Choose native GQA before MLA if KV allocation or bandwidth is limiting. C3 groups three Q heads per KV head and cuts the slab to one third of C0's without reducing query-side work. It also narrows value tables and gates; the [lookup-only control](#conditional-or-incompatible-directions) can study table capacity but not isolate head sharing within C3.

[MobileLLM Table 13](https://arxiv.org/html/2402.14905v2#A4.T13) trained from scratch with 16 Q heads: reducing KV heads from 16 to four changed average accuracy 44.6→44.7 at 125M and 49.6→49.4 at 350M. Stronger grouping lost more. On our graph, compare at common exposure and measure actual memory and timing; raw slab size alone does not establish a systems gain.

### C4

[Upstream nanochat](https://github.com/karpathy/nanochat/blob/dc54a1a3077cab11d68fac4c5d1cd5c51f5d8c7a/dev/LOG.md#L273-L295) found worse step, FLOP and wall-clock efficiency for the equal-matrix `4d` ReLU² → `8d/3` SwiGLU swap at d12 and d24. C4 tests whether the gate helps combine conditions and operands in short programs on focused data.

Hold tokens and context fixed. FFN matrices match (`3 × 768 × 2048` vs `2 × 768 × 3072`); activations, kernels and Muon scaling may differ. The two incoming maps use `0.4 × sqrt(3/d)` and the output map starts at zero. Record initial feature RMS and early down-projection updates. Compare correctness at similar parseability on condition-heavy Python-math and MBPP.

### C5

Reuse four Q/K/V/O and MLP projection sets at zero-based slots 2–5 and 6–9; keep 0–1 and 10–11 untied. Each slot keeps its residual scalars, value table and gate where applicable, and its own KV history. The backout is unchanged and the cache advances after slot 11. Use full backpropagation and final next-token loss, with all 12 visits in PT, SFT, generation and any fixed RL.

C0 matches executed depth, positions and charge; an eight-layer dense model would not. A nearly idle second pass, a gain confined to fewer missing answers or no preferential improvement on composition items weakens the refinement hypothesis. C9 tests tying the ends as well.

[Mixture-of-Recursions Table 7](https://arxiv.org/html/2507.10524v2#A3.T7) reports NLL 3.0922/3.2058/3.1077 and mean few-shot accuracy 38.30/36.68/36.92 for 135M-class dense, fixed three-pass Middle-Cycle and adaptive models at `2 × 10¹⁸` PT FLOPs. Those intermediate trapezoidal checkpoints saw 6.5B/6.1B/9.2B tokens; the adaptive arm also uses token routing and recursion-wise caches. See [C9](#c9) for two passes.

[Saunshi et al., Tables 1–4](https://arxiv.org/html/2502.17416v1#S2) report 99.6% on synthetic 32-operand addition for one block run 12 times, versus 100% for 12 untied blocks and 0% for one pass. Their 250B-token Pile middle-loop model improves reasoning primitives but drops on math word problems (28.3 vs 29.3).

In a 140M simplified-nanochat sweep from `1 × 10¹⁸` FLOPs, [Parcae](https://arxiv.org/html/2604.12946v1#S4) found plain recurrence diverged. The contractive variant reports PPL 19.06 vs 21.48 at 11.2B tokens while also changing normalization, sampled depth and backward horizon. [Hyperloop](https://arxiv.org/html/2604.21254v1#S4.T1) reports 14.65 dense / 14.85 plain loop / 14.40 four-stream loop at depth 16 on 12.5B FineWeb-Edu tokens.

Record gradient norm and loss spikes, per-visit activation RMS and the second-pass update norm. A finite loss can hide a nearly idle extra pass. Consider a separate branch-mixing intervention only if tying stalls and the per-visit measurements show a clear failure.

[LoopMTP](https://arxiv.org/html/2608.03624v1#S3) adds a future-token alignment loss, a ponder regularizer and a gate combining loop states at inference. A one-seed 260M math expert gets 19.03% vs 7.05% on eight-shot GSM8K with 15 passes and 6.8B math-only tokens. Compute is unmatched: in the general-training comparison three passes cost 2.49× the dense training FLOPs.

[ARLoop Table 2](https://arxiv.org/html/2611.05234v1#S4.T2) tests two passes (140M, 11.2B tokens). Full/sliding depth history moves PPL from 17.48 to 17.27/17.30 and zero-shot accuracy from 42.22 to 41.96/42.27. [Loopback Table 4](https://arxiv.org/html/2611.07226v1#S5.T4) at 191M, 3.82B tokens reports NLL 2.6802 for a plain four-pass loop, 2.6220 with decay and 2.6187 with decay plus a depth read.

Keep normalization and tied-owner LR unchanged in the first comparison. If large pass-boundary updates or instability recur after the usual LR checks, try a separate tied control that normalizes only the update between passes. [Shared Memory Appendix C, Table 5](https://arxiv.org/html/2610.02383v1#A3.T5) reports PPL falling from 16.28 to 16.04 in that two-pass ablation at 20B tokens.

### C6

Let `b` be the activation already saved for backout. After the residual blend and before zero-based block 10, add `a × b` to its input `x`, where `a = 0.2 × tanh(wᵀ(b − x) / sqrt(768))`. The bias-free `768→1` gate starts at zero, giving the C0 function with final backout intact. The read can change the last two KV slots' contents, not their allocation or positions.

This is a narrower test than the [Qwen and Kimi residual comparisons](#2026-open-weight-architecture-evidence). Compare with trained C0 at matched exposure; inspect whether the gate activates and whether composition improves beyond formatting or direct arithmetic. To isolate token conditioning from the extra skip, train a scalar at the same slot. Clamping after training is diagnostic only.

### C7

C7 tests whether SwiGLU offsets retrieval losses from grouped KV. MiniCPM5 combines them without isolating either. At common packed positions, estimate `(C7 − C3) − (C4 − C0)` on the same item IDs. A positive interaction means SwiGLU helps more (or hurts less) under GQA, even if C7 scores below C0. A tight near-zero interval or a negative effect on the named strata argues against the hypothesis. C7−C3 alone measures only SwiGLU under GQA. Match ledger work within each FFN pair; profile activation memory, optimizer behavior and runtime separately. See the [matched-position design](experiment-plan.md#matched-position-mechanism-studies).

### C8

Stock d10 is the intermediate size in [Handout Appendix A, Table 5](../project_description_BuildYourOwnLLM.pdf). At C0's nominal `1.10e18` PT cap, C8 trades about 32% of stored parameters for 781,189,120 additional packed positions without narrowing KV or changing the stock blocks. [Roberts et al.](https://arxiv.org/html/2503.10061v1#S4) find that code often favors more data than aggregate loss suggests, using answer NLL at budgets from `6e18`. [Lovelace et al.](https://arxiv.org/html/2605.01640v1) find regimes where repetition favors a larger model.

Replay the extra positions by source, hold V9 exposure fixed and compare greedy scores on the same items. Extra repeats, no semantic gains, or worse composition despite extra exposure weaken the case for the smaller graph.

### C9

Reuse Q/K/V/O and FFN owners `0–5` at slots `6–11`. Each slot retains its stock residual scalars and, where applicable, its own value table and gate. Backout and cache advancement stay as in C0, with distinct KV histories per slot. Train from scratch and run both cycles for all tokens and stages, with the stock loss.

[Mixture-of-Recursions v2, Table 8](https://arxiv.org/html/2507.10524v2#A5.T8) ranks the two layouts differently at different scales. At 135M and **two passes**, full Cycle beats Middle-Cycle and the dense reference on FineWeb-Edu NLL and six-task few-shot average: **3.0071 / 38.51%** versus **3.0330 / 37.96%** and **3.0323 / 38.19%**, respectively. At 360M and two passes, Middle-Cycle beats Cycle (**2.8295 / 40.91%** versus **2.8487 / 40.08%**). With **three** passes, Middle-Cycle beats Cycle at both scales (135M **3.1048 / 37.26%** vs **3.1154 / 36.94%**; 360M **2.8760 / 40.82%** vs **2.9363 / 39.15%**).

Those runs use 10B PT tokens and vary distinct capacity (53M vs 57M non-embedding weights at 135M and two passes) and sometimes executed depth (30 vs 32 at 360M and three passes). With the [Table 7 results](#c5), they give a reason to test both layouts rather than select one in advance.

At the same charge and 12 visits, C0/C5/C9 store 12/8/6 large projection sets. Measure weight and optimizer residency separately from peak memory and KV. If the C5–C9 difference replicates, a same-capacity comparison can separate placement from capacity; it is outside the initial study.

### C10

At context 1024, native `SSSL` has nine local slots with up to 257 keys (256 left plus current) and three full slots, including the last. The [upstream log](https://github.com/karpathy/nanochat/blob/dc54a1a3077cab11d68fac4c5d1cd5c51f5d8c7a/dev/LOG.md#L911-L925) reports qualitative trials with half-context local windows. A [d12 memory-bench comparison](https://github.com/Robby955/memory-bench#multi-context-results-3-seeds-per-cell-paired-by-seed) at 2048 and 1.32B FineWeb-Edu tokens gets 0.84599 vs 0.84554 BPB for local/global vs all-global, without paired downstream scores. At much larger scale, [Qwen3.8-Next Table 1](https://arxiv.org/html/2608.30320v1#S2.T1) reports better EvalPlus with SWA but worse GSM8K and MATH.

C10 charges 8.22% less than C0 per position. SDPA can still do dense masked work in training, chunked and ragged paths; uniform single-token decode can slice the prefix but the slab stays rectangular. Qualify C10's native windows and run C0 on the same FA3 backend for the [matched-position study](experiment-plan.md#matched-position-mechanism-studies). Check distant constraints and operands at fixed context, data and cache representation.

### C11

In each C0 layer, the first three of six heads emit current-token gated `V − PV` instead of `PV`, with `P` the attention distribution. The other heads, cache tensors and output projection stay unchanged. [Laplacian Mechanism Table 1](https://arxiv.org/html/2602.09297v1#S3.T1) compares five of ten heads at d20/561M after 11.2B FineWeb-Edu tokens and matched post-training: GSM8K pass@10 rises 22.29→24.87; HumanEval stays 12.80. Hold the head fraction fixed in the greedy C0 comparison and keep C3, C7 and C10 out of it.

The ledger, parameter count and cache geometry match C0. Account separately for `12 × 3 × 128 = 4,608` forward subtractions per position, their backward work and memory traffic. Measure runtime on the actual graph.

## Cost model and feasibility gates

Let `L` be executed depth, `d` residual/query width, `k = Hkv × h` KV width, `g = ceil(L/2)` the number of value tables, `T` context and `V = 32768`. Each slot uses `2d² + 2dk` attention weights and `2dm` (ReLU²) or `3dm` (SwiGLU) FFN weights at width `m`. Add `12gHkv` value gates, 24 smear-gate weights, the full `Vd` output matrix and C6's `d` gate weights to the sum over slots to get executed weight uses `N`.

Unique parameters are `P = N + Vd + gVk + 2L + 2` before sharing. For each tied set subtract `12d² = 7,077,888` at width 768 from `P` and the distinct matrix count, not `N`: four sets for C5 and six for C9. Input and value tables cost storage, gradients and optimizer state but are lookups.

For a window keeping up to `w_i` keys including the current token, the [ledger](../nanochat/gpt.py) charges:

- Training per padded position: `Ftrain = 6N + 12d Σ_i min(T,w_i)` (`6N + 12LdT` for all-L). The ledger uses maximum width rather than the causal average.
- Decode at attended length `c`: `2N + 4d Σ_i min(c,w_i)`.
- Prefill at length `p`: `2Np + 4d Σ_i [u_i(u_i+1)/2 + (p−u_i)u_i]`, with `u_i = min(w_i,p)`. For all-L and `p ≤ T`: `2Np + 2Ldp(p+1)`.

The matrix checker omits pointwise work, including C11's subtraction. The fixed [RL ledger](../nanochat/compute.py) adds rollout and policy work; `1.35 × Ftrain × RL tokens` is a sizing heuristic, not a bound.

| ID | Attention proj. / MLP / output (M weights) | Input / value lookups (M weights) | Unique P | Executed N | Attention train FLOPs/position | Total train FLOPs/position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | 28.312 / 56.623 / 25.166 | 25.166 / 150.995 | 286,261,730 | 110,100,936 | 113,246,208 | 773,851,824 |
| C1 | 26.214 / 52.429 / 20.972 | 20.972 / 167.772 | 288,358,938 | 99,615,224 | 125,829,120 | 723,520,464 |
| C2 | 25.690 / 51.380 / 29.360 | 29.360 / 117.441 | 253,231,482 | 106,430,824 | 88,080,384 | 726,665,328 |
| C3 | 18.874 / 56.623 / 25.166 | 25.166 / 50.332 | 176,160,962 | 100,663,464 | 113,246,208 | 717,226,992 |
| C4 | 28.312 / 56.623 / 25.166 | 25.166 / 150.995 | 286,261,730 | 110,100,936 | 113,246,208 | 773,851,824 |
| C5 | 28.312 / 56.623 / 25.166 executed | 25.166 / 150.995 | 257,950,178 | 110,100,936 | 113,246,208 | 773,851,824 |
| C6 | 28.312 / 56.623 / 25.166 | 25.166 / 150.995 | 286,262,498 | 110,101,704 | 113,246,208 | 773,856,432 |
| C7 | 18.874 / 56.623 / 25.166 | 25.166 / 50.332 | 176,160,962 | 100,663,464 | 113,246,208 | 717,226,992 |
| C8 | 16.384 / 32.768 / 20.972 | 20.972 / 104.858 | 195,952,986 | 70,123,844 | 78,643,200 | 499,386,264 |
| C9 | 28.312 / 56.623 / 25.166 executed | 25.166 / 150.995 | 243,794,402 | 110,100,936 | 113,246,208 | 773,851,824 |
| C10 | 28.312 / 56.623 / 25.166 | 25.166 / 150.995 | 286,261,730 | 110,100,936 | 49,628,160 | 710,233,776 |
| C11 | 28.312 / 56.623 / 25.166 | 25.166 / 150.995 | 286,261,730 | 110,100,936 | 113,246,208 | 773,851,824 |

C0/C5/C9 store **110,100,936 / 81,789,384 / 67,633,608** matrix weights including gates and output; all execute 110,100,936 weight uses per position.

At the 1.321B reference, PT costs **1.02242 / 0.95592 / 0.96007 / 0.94760 / 1.02242 / 1.02242 / 1.02242 / 0.94760 × 10¹⁸** in C0–C7 order. C6 adds 4,608 train FLOPs/position (about `6.09e12` at this horizon), 1,536 decode FLOPs/token and `1,536p` prefill FLOPs, excluding subtraction, tanh and the residual update. C1/C2 differ by 0.43% per position. At a common cap, C1/C2/C3 buy about 6.96%/6.49%/7.89% more positions than C0 before whole-update rounding; C7 matches C3. Reserve SFT and fixed RL first. The 177-update replay prices SFT at **4.488/4.196/4.215/4.160/4.488/4.488/4.488/4.160 × 10¹⁵** in the same order; shorter rows do not lower model-configured FLOPs per padded position.

C8 would charge `659,792,008,461,680,640` PT FLOPs at that same reference exposure and `2,896,408,370,479,104` FLOPs for the 177-update SFT coverage replay. Its planned comparison instead spends the [anchor cap at different PT exposures](experiment-plan.md#anchor-only-allocation-probe), with V9 held fixed.

C9 and C11 match C0 on both ledger charges at the reference exposure and every other common endpoint. C10's corresponding charges are `938,364,955,797,749,760` PT and `4,119,310,445,838,336` for the 177-update SFT replay. These are ledger values, not measured savings on a masked backend.

| ID | Prefill at p=512 (GFLOPs) | Decode at c=1024 (MFLOPs/token) | BF16 KV (KiB/token/row) | One row × 1024 BF16 KV (MiB) |
| --- | ---: | ---: | ---: | ---: |
| C0 | 117.585 | 257.951 | 36 | 36 |
| C1 | 107.385 | 241.173 | 40 | 40 |
| C2 | 112.751 | 242.222 | 28 | 28 |
| C3 | 107.921 | 239.076 | 12 | 12 |
| C4 | 117.585 | 257.951 | 36 | 36 |
| C5 | 117.585 | 257.951 | 36 | 36 |
| C6 | 117.585 | 257.952 | 36 | 36 |
| C7 | 107.921 | 239.076 | 12 | 12 |
| C8 | 75.169 | 166.462 | 25 | 25 |
| C9 | 117.585 | 257.951 | 36 | 36 |
| C10 | 116.682 | 236.745 | 36 | 36 |
| C11 | 117.585 | 257.951 | 36 | 36 |

BF16 KV storage uses `4Lk` bytes per token per row, excluding row metadata and the previous embedding. A 256 × 1024 slab occupies **9/10/7/3/9/9/9/3 GiB** in C0–C7 order. The official ragged allocator sizes each row for `max(prompt lengths) + max(output allowances) + 1`, which can differ from model context even if every request fits. Prefill also computes full-vocabulary logits: one `T × V` tensor for a 1024-token row uses 64 MiB at BF16 or 128 MiB at FP32 before softcap or loss intermediates.

At 1024, attention accounts for 14.6% of C0's training ledger. C3/C7 have 38.5% fewer stored parameters and one third of the raw KV. Profile C7's FFN activations separately. Measure offline load, training, prefill, decode and allocated/reserved peaks; use the packaged evaluator for full released-suite timing.

For single-rank BF16, estimate weight bytes as `2 × lookup elements + 4 × non-lookup elements`. Add same-dtype gradients, two same-dtype AdamW moments for lookup tables and unembedding, and FP32 full-size trunk momentum. This gives **0.74/0.72/0.67/0.52/0.74/0.63 GiB** for weights and **2.64/2.60/2.39/1.78/2.64/2.32 GiB** for those training tensors in C0–C5 order. These sums exclude factored Muon second moments, small tensors, activations, temporary buffers, workspaces and allocator overhead. Backward still traverses all 12 visits in C5/C9.

At the same precision, C6 rounds to the C0 component estimates and C7 to C3; neither estimate includes C6's extra saved gate inputs or C7's different FFN activations.

For C8, the rectangular 256 × 1024 KV slab is 6.25 GiB. The same single-rank calculation gives about 0.50 GiB of weights and 1.80 GiB of the counted training tensors.

C9 keeps C0/C5's 9 GiB slab; the same estimate gives 0.58 GiB weights and 2.16 GiB including counted gradients and optimizer tensors. C10 and C11 match C0's parameter storage and raw KV.

**Admission.** Give the trainer and [`scripts.check_flops`](../scripts/check_flops.py) the same flags; the [fixed loader](../nanochat/checkpoint_manager.py) rebuilds the saved `GPTConfig` and loads strictly. Use [D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity) on the selected graph and runtime, including resume, `--init-from` or RL if used. At context 1024, math SDPA counts a dense prefill square, putting all-L measurement 6–9% above the causal estimate; qualify C10 separately. Leave `--fp8` off without separate accounting and runtime checks.

For C5/C9 verify one optimizer owner per tensor and separate logical KV slots after reload. Charging only distinct matrices undercounts by `6 × 4 × 12d²` and `6 × 6 × 12d²` train FLOPs/position. For C6 show zero-gate parity at equal weights, a gate gradient and one optimizer owner, then check caches with a nonzero gate. Measure combined C7 rather than inferring its peaks from C3/C4.

**Cache and optimizer.** The fixed [engine](../nanochat/engine.py) sizes its slab from `n_layer`, `n_kv_head` and `n_embd // n_head`; `n_layer` counts visits. [Fixed RL grouping](../nanochat/rl.py) deduplicates tensor identities and groups by rank and name. C1/C2's aspect ratios change the internal d12 batch/decay reference to width 512/1408 from 768. Auto batch chooses 512/512/256 sequences for C0/C1/C2. Pin batch and context, and report effective batch-scaled LR, width-scaled AdamW LR and Muon decay, or normalize the reference in a separate control. A milestone of a longer schedule is not a separately scheduled short run.

## Smallest isolating comparisons

1. Compare C1/C2/C0 at common packed exposure, layout and schedule, then at common PT FLOPs. Price SFT separately even when its data is identical.
2. Use common positions for mechanisms: C0 against C3, C4, C6, C10 or C11, C0/C5/C9 head to head, and both FFN pairs for C7. C8 instead matches PT cap. Inspect realized exposure before treating budget-derived positions as new examples.
3. Pair official outcomes by item ID. Predeclare strata on development items: carries or operations for arithmetic, operation count or entity selection for GSM8K-easy, numeric execution for Python-math, signatures and passing tests for MBPP-easy. Scorer rows can show missing or wrong numbers and parseability of extracted programs; traces are needed for reasoning, tool use, fence errors, actual truncation or the exact failure stage. Interpret a few MBPP flips in light of its small sample.

Use the predictions below to diagnose results. The [experiment plan](experiment-plan.md) governs eligibility and selects by official macro score.

| ID | Arithmetic | GSM8K-easy | Python-math | MBPP-easy |
| --- | --- | --- | --- | --- |
| C1 | Little change on direct facts; possible gain on carries/borrows | Gain concentrated in two-step problems | Gain where several prompt quantities enter the formula | No general idiom advantage expected |
| C2 | Little change on direct facts | No advantage on two-step items versus C1 | More syntactically valid outputs need not improve computed values | More correct implementations of short functions, not just more code-looking outputs |
| C3 | Near parity on short direct items | Most likely to lose on longer multientity prompts | Near parity on short numeric programs | Watch for losses where distant signatures/tests supply constraints |
| C4 | Small or null gain | Possible gain when conditions change the operation | More correct formulas at similar output validity | Better correctness on explicit conditions and edge cases |
| C5 | Carries/borrows, not simple facts, are the plausible gain | Preferential improvement on two-step items | Preferential improvement on multistep formulas | No gain expected; shared blocks could narrow idiom coverage |
| C6 | Small or null gain on direct operations | More correct answers when several entities or quantities must survive late depth | Better formula/condition binding at similar program validity | Better constraint or edge-case handling, not just more valid Python |
| C7 | Interaction near zero on direct operations | Check whether the FFN specifically offsets narrow-KV losses on multi-entity items | Possible positive interaction on condition-heavy formulas | Possible positive interaction on constraints and edge cases; report syntax and correctness separately |
| C8 | Check that less capacity does not cost routine facts | Watch for composition losses as width and depth fall | More correct numeric programs if the extra tail adds useful examples | More passing implementations, not just valid syntax, if the tail broadens Python coverage |
| C9 | Watch for losses on direct facts when the ends share projections; a gain on carries would better support refinement | Check whether reusing the full stack retains or improves multi-step accuracy at the same exposure | Look for more correct multistep formulas at similar output validity | Watch for narrower idiom and constraint coverage versus C5 and C0 |
| C10 | Near parity on short direct items | Watch for errors involving early quantities or entities | Compare short numeric-program correctness with distant-constraint cases | Watch for constraints lost across long prompts; compare actual prefill and ragged decode separately |
| C11 | Compare carries/borrows and direct facts to distinguish general over- or under-correction | Check entity binding and multi-step correctness, not just number extraction | Look for numeric correctness at matched validity | No expected gain from the published evidence; report passing tests separately from syntax |

## Conditional or incompatible directions

- Qualify C10 on native windows before trying DSA/QSA or MLA. Sparse or latent attention needs its own indexer, selection or latent-cache geometry and an offline path compatible with the fixed engine.
- GDN/KDA carry state across tokens; C5/C9 revisit depth with separate KV histories. A token-recurrent graph needs state, chunking and backward accounting, an offline kernel and parity with the engine's live-prefix copying, ragged positions and reset. Measure memory and bandwidth at 1024. A periodic full-attention control could test whether reduced state loses operands or constraints.
- **Do not skip prefill visits in C5 or C9.** Late-depth decode needs late-depth KV for earlier tokens; a zero-filled slot counts as real context, and earlier same-weight KV represents different states. The [shared-memory loop paper](https://arxiv.org/html/2610.02383v1#S3) trains later queries on first-pass global and local per-pass KV. At ~150M and 20B tokens, the five-pass PPL results (14.91 vs 16.00, decode 4.34× vs 4.32× single-pass) also change the loss. [Table 6](https://arxiv.org/html/2610.02383v1#A4.T6) holds final loss fixed and gives 15.73 vs 16.05 at two passes. Stock `S/L` cannot share learned memory or shrink the slab.
- A small MoE needs charges for routing, executed and padded expert GEMMs, and measurements of load balance while preserving 2D optimizer handling. Tied embeddings would drop `P` but still charge `6Vd` for logits; sharing must survive restore and optimizer grouping. The starter's value tables and previous-token smear make frontier n-gram tables an embedding-capacity question. There is no measured reason to combine these ingredients with the shortlist.
- If training measurements point to AdamW table residency rather than generation KV, consider pairing C0's value tables at zero-based slots `(1,7)`, `(3,9)` and `(5,11)`. Keep each slot's own gate. Registering three tables instead of six preserves MHA, all KV slots and the matrix ledger while removing **75,497,472 weights** (leaving **210,764,258**). On one rank that saves about **0.56 GiB** in BF16 weights, gradients and both AdamW moments before temporaries. The [upstream nanochat log, 17 Jan 2026](https://github.com/karpathy/nanochat/blob/dc54a1a3077cab11d68fac4c5d1cd5c51f5d8c7a/dev/LOG.md#L609-L625) reports negative results from sharing and factorization, so test this reduced lookup capacity only if the measured bottleneck justifies it.
