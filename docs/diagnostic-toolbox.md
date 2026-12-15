# Diagnostic toolbox

Run these commands from the repository root in the project’s Python environment. Start with small D01, D02 and D04 checks, add D03 to the first controlled pilot, use the frozen development panel for D05, and run D07 for the selected lineage. D06 is optional. See the [experiment plan](experiment-plan.md) for when each check matters.

The [course handout](../project_description_BuildYourOwnLLM.pdf) (§§2–5, 7–8 and Appendix C) caps the submitted training lineage at `3e18` FLOPs. Report exploration and declare data-selection FLOPs separately. Keep the tokenizer, data builder and catalog, task formatting, optimizer implementations, RL, solver, generation and evaluator unchanged. Observe existing outputs, permitted PT/SFT loop boundaries or separate calls to the original APIs. Keep released-suite data and diagnostic traces out of training.

| ID | Decision | Inputs → evidence |
|---|---|---|
| [D01](#d01-compute-and-architecture-parity) | Does the architecture fit the budget and actually run through the fixed stack? | Resolved model/phase shapes, steps, ledger and bounded operator counts → `compute.json` |
| [D02](#d02-data-and-token-exposure) | Did each comparison deliver the intended training signal and does it fit greedy output limits? | Sealed inputs, mixture, packing layout, actual update horizon, rendering and masks → `exposure.json` |
| [D03](#d03-stability-and-systems-telemetry) | Is the run stable, and what limits feasible wall time? | Existing training logs plus sampled reductions/timers → `metrics.jsonl`, optional short trace |
| [D04](#d04-replay-resume-and-validation) | Can a result be reproduced, compared, or safely continued? | Checkpoint/shards, tensor-stream IDs, fixed validation inputs → replay and per-domain checkpoint curves |
| [D05](#d05-greedy-evaluation-and-uncertainty) | What changed the official score, and how strong is the evidence? | Official rows plus optional archived traces → paired comparison, recurrence and Python failure diagnostics |
| [D06](#d06-fixed-rl-probes) | Does the parent show usable sampled credit, and can we account for a fixed RL run? | Frozen-pool receipt for admission; whole-run debit and ledger receipts for accounting |
| [D07](#d07-packaging-and-reporting) | Can the submitted model and claims be checked independently? | Pinned manifests, runner, package, ledger and official scores → release audit and report tables |

Use `python -m scripts.diagnostics COMMAND --help` for flags. Create the evidence directory, put `--run-id "$RUN" --output "$EVIDENCE/<new-file>.json"` before the subcommand, and use a distinct ID per launch or comparison. Record the source revision, explicit `stage:tag:step` and metadata SHA-256. Save outputs and digests with the revision that produced them.

Read `status` with `scope`: `ok` means that check passed, `partial` means evidence is incomplete, and `not_observed` means the outcome is unknown.

## D01 Compute and architecture parity

Use [`scripts.plan_budget`](../scripts/plan_budget.py) for projections. Pass the same architecture flags to the trainer and checker. For example, this checks the C5 graph at its actual width and vocabulary, with a short CPU sequence:

```bash
python -m scripts.check_flops --depth 12 --aspect-ratio 64 --head-dim 128 \
  --window-pattern L --shared-depth --max-seq-len 16
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/runtime.json" \
  runtime --checkpoint "$MODEL_ID" --device cpu --length 16
```

For C9, use `--full-depth-cycle` instead of `--shared-depth`. Check the projection-owner map, one optimizer owner per tensor, and 12 attention calls with distinct logical KV slots. C0/C5/C9 have the same train, prefill and decode charges despite different stored matrix counts. Check ordinary and ragged caches after strict reload on the target backend.

Pass `--config CONFIG.json` with all resolved `GPTConfig` fields to check a graph without a checkpoint, and `--tokenizer-dir` for rendering and greedy generation. `--checkpoint` uses the fixed loader and cache tokenizer. `runtime` checks bounded forward/backward, prefill, cached decode and causal/window behavior without an optimizer step.

Uncached one-token calls and cross-chunk smear are unsupported on those paths. CPU math SDPA can count masked attention pairs; report the difference rather than changing the logical ledger.

For C10 use `--window-pattern SSSL`, neither cycling flag, and context 1024. Rerun the checkpoint command above with `--length 259` to cross the native 256-left window. Check nine local and three full calls with the last full, unchanged logical KV shape, and ordinary and ragged cache parity beyond the boundary. The engine still allocates 36 MiB of raw BF16 KV per 1024-token row.

C10's ledger counts 257 retained keys, including the current token. Regenerate any runtime, launch, endpoint, release or RL accounting evidence that used the old 256-key ledger; short CPU parity does not qualify native launch.

For native C10 launch qualification, put the resolved `GPTConfig` JSON in a new file (e.g., via `nanochat.gpt.build_model_config`) and use the same visible hardware, BF16 and rank count as the planned training layout:

```bash
NANOCHAT_DTYPE=bfloat16 python -m scripts.diagnostics --run-id "$RUN" --output "$FA3_RECEIPT" \
  fa3-window --config "$C10_CONFIG" --world-size "$NPROC"
```

Run `fa3-window` from a clean executable checkout and require `status: "ok"`. It checks forward/backward, window behavior and ordinary and ragged cache parity on synthetic production shapes. Measure training, prefill and decode separately on the target GPU, context and batch layout.

For C10 `train`, `sft` or `rl` approval, add `"fa3_window": {"path": "<receipt path>", "sha256": "<receipt digest>"}` with an absolute path or one relative to the approval file. The runner checks the revision, model config, native tests, CUDA BF16 FA3 layout and loaded kernel digest. Matching GPU models alone is insufficient. Keep the 259-token CPU receipt separate.

For C11 use `--laplacian-heads 3` on the unshared all-L graph. Check attention output and gradient against an explicit `V − PV` reference for those heads, stock behavior for the remaining heads and strict reload with ordinary/ragged KV parity. The matrix counter omits the 4,608 forward subtractions per position and their backward/traffic effects; report them separately. Identical ledger and cache shape do not certify equal runtime.

Charge PT/SFT by actual global sequences, stage context and completed loop boundaries, including work on scaler skips. Use the selected graph and runtime, not a stock graph at the same depth. See the [model cost derivation](architecture-candidates.md#cost-model-and-feasibility-gates) and [stage reserves](experiment-plan.md#2-price-the-actual-model-and-packed-layout). Leave `--fp8` off unless independently accounted for.

For a trained C6 gate, `mid_depth_read` on `mid_depth_gate` reports normalized score RMS, coefficient RMS and the fraction with `|tanh(score)| ≥ 0.95`. Small coefficients and saturation are clues about the gate, not score or eligibility findings.

The optional `loop-probe` uses a loaded graph's explicit `diagnostic_loop_logits(tokens, *, passes)` extension:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/loop.json" \
  loop-probe --model "$MODEL_ID" --examples "$FROZEN_TOKEN_EXAMPLES" --device cpu
```

Supply a frozen JSON array of `{id, tokens, mask}` with a binary mask aligned to each sequence. The probe compares NLL and top-1 flips in both directions on the same prefixes and shifted targets and checks two-pass logits against ordinary forward.

For C5/C9, inspect logical slots, projection owners, output RMS and residual changes by visit and over the second cycle. Expect 4/8 visits for C5 and 6/12 for C9 in the one-/two-pass settings. Skipping a pass also changes which states reach the output or backout. This teacher-forced probe does not measure official greedy gains.

### Starter defaults probe

Use `defaults-probe` to observe one pinned checkpoint on frozen development token IDs, not to train or score it:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/defaults.json" \
  defaults-probe --checkpoint "$MODEL_ID" \
  --expect-metadata-sha256 "$METADATA_SHA256" --expect-tokenizer-sha256 "$TOKENIZER_SHA256" \
  --examples "$FROZEN_TOKEN_EXAMPLES" --device cpu
```

Use explicit `stage:tag:step`, its cache and tokenizer, and frozen `{id, tokens, queries}` examples within vocabulary and context. Each query gives a zero-based `position`, zero-based `relevant_keys` in that sequence and optional `target_token_id`. Use the same examples, positions, device, dtype and backend across arms. Never use audit items.

- **Attention:** Reconstructs per-head mass on annotated keys from the kernel's Q and K, accounting for causal windows and grouped KV heads. Compare eligible-key counts, peak mass and the uniform baseline at comparable valid-key counts. Lag is query position minus key position; out-of-window keys cannot test routing among eligible keys.
- **Branch features:** `projection_features` gives the attention and MLP output projections' `input_rms` and `output_rms` by logical slot and physical owner. For initialization, pair this with [named warmup gradients](#named-warmup-gradients).
- **Final logits:** Compare cropped FP32 raw and effective top margins, exact ties, top-token IDs and maximum absolute values. Inspect cap slopes, including the vocabulary share with slope at most one half and any supplied target IDs. These are analytic derivatives, not measured gradients.

The probe sets Hub offline mode before FA3 discovery and records config, rotary buffers, backend, dtype, Torch version and hardware. It is a teacher-forced snapshot, not attribution or kernel parity. `fa3-window` qualifies only the exact stock C10 config.

### Prospective A100 feasibility (optional, before freeze)

Run `eval-feasibility` on one A100-80GB if evaluator fit could change a spending decision. Use the exact rendered config or `--checkpoint "$MODEL_ID"` for strict loading. Declare prompt lengths and post-metering allowances that fit each row's context. This batch stresses context 1,024; it is not an estimate of the evaluation mix:

```bash
NANOCHAT_DTYPE=bfloat16 python -m scripts.diagnostics --run-id "$RUN" \
  --output "$EVIDENCE/eval-feasibility.json" eval-feasibility --config "$MODEL_CONFIG" \
  --device cuda --group 240 128 512 --group 16 896 128 --decode-iterations 2
```

The allocator uses 256 rows and `896 + 512 + 1 = 1409` slots per row: it takes the longest prompt and largest allowance from different rows. The probe runs all 256 prefills and bounded ragged decode with synthetic tokens, without sampling or scoring.

Read `cache`, `timing.workload`, `timing.layout` and `timing.phases` together for attempted and completed work, synchronized phase times, free memory and allocator peaks. `ragged_cache_allocator_oom` identifies allocation failure for that geometry; a later OOM is a different outcome.

Check occupancy before attributing failure to the graph. Only the target layout establishes fit for that layout, and the timings cover this batch alone. Use post-freeze public acceptance for full-suite timing.

## D02 Data and token exposure

Verify the [active Stage C corpus and archival focused payload](../README.md#active-stage-c-corpus--archival-reference-configs) before interpreting loader traces. Use the actual mixture and layout, including accumulation. This example traces two steps at accumulation four with at most nine microbatches per rank:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/pt-exposure.json" \
  exposure-pt --mixture configs/mixtures/focused.json \
  --seq-len 1024 --microbatch 2 --world-size 1 --accumulation 4 --horizon 2 --max-batches 9
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/sft-exposure.json" \
  exposure-sft --mixture "$SFT_MIXTURE" --num-iterations "$ACTUAL_SFT_CAP" \
  --seq-len 1024 --microbatch 2 --world-size 1 --accumulation 4 --horizon 2 --max-batches 9
```

The commands compare stock CPU-loader tensors with reconstruction of the same batches. Packed shares can differ from fetch weights. PT reports packing, crops and repeats; SFT separates padded, masked, supervised and positive-byte positions. Don't sum rank-local distinct counts as global distinct counts.

SFT `--num-iterations` mirrors the trainer (`-1` for no step cap). `--horizon` and `--max-batches` limit observation only. Use D04 to verify what the trainer actually consumed.

Set `NANOCHAT_BASE_DIR` to the locked cache and `DIAGNOSTICS_SOURCE_REVISION` to the plan's exact source revision.

The seed-42 PT pair plans C0/616 and C1/659 updates at accumulation 256. Use `--horizon 616 --max-batches 157696` for C0 and `--horizon 659 --milestone 616 --max-batches 168704` for C1. Both V9/127 traces use the locked `SFT_MIXTURE`, `--num-iterations 127 --accumulation 16 --horizon 127 --max-batches 2033`. Match the run ID and revision, keep the full consumed prefix per rank and exclude the unused SFT fetch.

At matched stage FLOPs, compare both realized endpoints and the shared prefix. Retain digests from batch 1 and include the shorter endpoint as `--milestone` in the longer trace. The [exposure decision](experiment-plan.md#data-at-each-horizon) depends on changes in source and repeats beyond the expected extra positions.

```bash
python -m scripts.diagnostics --run-id "$COMPARISON" --output "$EVIDENCE/exposure-match.json" \
  exposure-match --left "$LEFT_EXPOSURE" --right "$RIGHT_EXPOSURE" \
  --left-checkpoint-meta "$LEFT_META" --right-checkpoint-meta "$RIGHT_META" \
  --left-consumed-receipt "$LEFT_RANK0" --right-consumed-receipt "$RIGHT_RANK0"
```

Repeat both consumed-receipt flags for all ranks. For C0/C1 PT, `--flop-relative-tolerance 0.00025` covers the roughly 0.0225% rounding gap; check the shared tensor prefix separately. V9 has a 6.50% charge gap despite identical exposure. At zero tolerance report `matched_flops.within_tolerance: false` and check for `shared_prefix.scope: "matched_to_consumed_receipts"`, `shared_prefix.complete: true`, `shared_prefix.comparison.result: "match"` and `endpoint_delta.padded_positions_delta: 0`. Incompatible layouts cannot verify a common prefix; emitted-only endpoints remain partial.

Investigate a prefix mismatch first. Consider a position-matched run when descriptors and consumed prefixes match, endpoint positions differ and the FLOP gap is within the declared tolerance.

### Bounded PT context replay

On the same active focused cache, both CPU replays matched the stock loader at their own geometry (`status: ok`; receipt SHA-256 prefixes `dd25ea711202d71a` for 1,024 and `3ff39ef636dfd7251` for 2,048). Each emitted 2,097,152 targets across four updates of 524,288 positions, on one rank with microbatch 2. Global sequence batch changed from 512 to 256, and accumulation from 256 to 128.

| Exposure at equal positions | Context 1,024 | Context 2,048 |
|---|---:|---:|
| Worked FineMath, distinct complete locators | 48 | 83 |
| Broad FineMath, distinct complete locators | 277 | 296 |
| Broad CodeParrot, distinct complete locators | 60 | 121 |
| Web, distinct complete locators | 2,972 | 2,376 |
| Exact-fit FineMath, distinct complete locators | 5 | Unreached |
| Total crops | 1,537 | 615 |

Both narrow CodeParrot aliases went unreached. Fixed mixture weights did not fix packed source shares. This measured emitted exposure at equal positions, not equal FLOPs or actual training consumption.

## D03 Stability and systems telemetry

For existing stdout, use `telemetry --stage base_train --log FILE` or `--stage sft`. Native loss is an EMA of last-microbatch means, the reported LR is rounded, and successful/overflow updates are not known from those logs.

To capture a bounded window, add `--telemetry "$EVIDENCE/metrics.jsonl" --telemetry-start 11 --telemetry-steps 20` to the [planned PT or SFT pilot command](experiment-plan.md#5-final-spend-execution-and-evidence). Set `DIAGNOSTICS_SOURCE_REVISION` to the launch revision and `--run` to the recorded run name (or keep `dummy` if W&B is unwanted and retain the generated launch ID).

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/telemetry.json" \
  telemetry --metrics "$EVIDENCE/metrics.jsonl"
```

Indices are zero-based. Rank zero logs aggregated target counts, loss sums and empty microbatches where the loss contract is known, plus loop boundaries, optimizer calls, scaler skips, group LRs and decay, host timings, and CUDA timings and memory. Completed-call counts restart on resume. `--telemetry-update-elements N` (1–4096) samples the rank-zero prefix of one tensor per optimizer group for unscaled pre-reduction gradients and parameter deltas. An optimizer call need not move weights.

Use the slowest rank for elapsed rates. Host and CUDA spans can overlap; optimizer time includes more than communication. Check when compilation ends rather than assuming the first eleven steps cover it. Validation and save timings appear only if the window covers the boundary. Keep capture off for baseline timing and recheck spikes in a bounded window before changing the [optimizer recipe](experiment-plan.md#common-optimization-recipe-and-its-scope).

### Named warmup gradients

For a preregistered `pt.observe.telemetry` or `sft.observe.telemetry` window, add `gradient_names` as an array of exact physical parameter names from the original model. For direct native invocation, pass `--telemetry-gradient-names` with a literal comma-separated list alongside the telemetry window flags. For example, on C0 use `transformer.h.0.attn.c_proj.weight` and `transformer.h.0.attn.c_v.weight` to compare the attention output map with an upstream projection; for the MLP use `transformer.h.0.mlp.c_proj.weight` and `transformer.h.0.mlp.c_fc.weight`. On tied graphs name the physical owner, not a logical revisit.

In `rank_zero_named_gradients`, inspect the pre-reduction L2 norm and nonfinite and zero counts after accumulation and unscale. `grad_absent` differs from a present all-zero gradient. The norm covers the full named tensor on rank zero, not all ranks or individual visits. Read it with group settings, skips and optimizer calls; use the [snapshot probe](#starter-defaults-probe) for projection RMS. Leave both probes off for throughput measurements.

When the measured D03 receipt is pinned to the analyzed run and revision, `after-round` carries sampled nonfinite gradients into its instability findings with the physical parameter name. Large finite norms, zero gradients and absent gradients alone do not trigger that finding.

## D04 Replay, resume and validation

[Selection-bound manifests](experiment-plan.md#launch-manifests) capture native PT/SFT inputs through the terminal step and pin per-rank receipts in `result.json`. For direct launches use `--consumed-receipts "$EVIDENCE/consumed" --diagnostics-run-id "$RUN" --consumed-max-steps N`. Capture hashes tensors before forward, closes at accumulation boundaries and seals a receipt bound to the saved step and `checkpoint_meta_sha256`. Saves beyond the cap get no receipt. Match the emitted trace's run ID, revision, input descriptor and layout. CUDA capture copies tensors and fences once per accumulation; leave it off for baseline timing.

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/replay.json" \
  replay --left "$REFERENCE_TRACE" --right "$RUN_TRACE" \
  --checkpoint-meta "$CHECKPOINT_META" --consumed-receipt "$RANK0_RECEIPT"
```

Repeat `--consumed-receipt` for every rank and compare through the saved step. With SFT accumulation one, a cap of `N` can complete only `N-1` steps because the last fetch is unused. `replay` compares tensor and mask digests and checks saved metadata and the model and optimizer file roster, not their payloads or the next update.

For stock PT resume, trace with `exposure-pt --resume-meta "$CHECKPOINT_META"` and `replay --expect either`. The stock cursor does not restore buffered or prefetched tokens or exact RNG/scaler state, so a sampled match cannot prove exact continuation. Use `runtime` to check the loaded graph.

For selection, compare two fresh emitted traces at the endpoint with consumed receipts from all ranks. Require D04 `ok`, `comparison.result: "match"` and a complete boundary from fresh step 0. `--expect difference` or `either` can return `ok` for a divergence without establishing parity.

[`evaluate_bpb`](../nanochat/loss_eval.py) divides valid positive-byte loss by `ln(2)` times the bytes of those same targets. Record comparable inputs: the SFT mixture can change the native validation roster. `--val-every -1` prevents SFT from scoring released rows during training, but not terminal BPB. Keep D05 separate.

The focused runner calls PT BPB at step 0, every 250 and terminal (10,485,760 positions per call), and SFT BPB at step 0, every 200 and terminal (5,242,880 positions). At one rank, microbatch 2 and context 1024, those are 5,120 and 2,560 forward batches per call. V9/127 has only initial and terminal SFT calls. Time validation separately; neither native roster establishes family independence.

### Frozen checkpoint curves

Before reading losses, pick saved PT steps and freeze a common single-rank validation layout (context at least two tokens). The freezer checks the active lock, mixture, tokenizer, byte map and declared validation parquet digests and packs `val` with the stock loader. It reads neither training files nor `data/val`.

```bash
NANOCHAT_BASE_DIR="$CACHE" python -m scripts.diagnostics \
  --run-id "$PROBE" --output "$EVIDENCE/curve-freeze.json" \
  checkpoint-curve-freeze --batch-size 2 --sequence-length 1024 --batches 4
```

In `curve-inputs.json`, set `schema_version: 1`, `freeze: {receipt, receipt_sha256}` (relative to the registration file) and two `arms` of `{label, checkpoints}`. Each checkpoint needs `run_id`, `tag`, `step`, `metadata_sha256` and optionally integer `nominal_cap_flops`. Prefer the saved diagnostic run ID; otherwise use the saved native `run`. Get the digest from `meta_STEP.json` under `$CACHE/base_checkpoints/TAG` or the matching runner result. Keep graph and seed fixed within an arm. Use separately scheduled endpoints or milestones from one registered run.

For milestones set `pt.save_every` to a positive integer below the PT endpoint. An interval above half the endpoint adds one interior save. Budget its model, metadata and optimizer-shard writes separately from steady-state timing. Consumed capture still seals only the terminal checkpoint; interior saves do not change the schedule or SFT parent.

```bash
CURVE_PIN=$(sha256sum "$EVIDENCE/curve-inputs.json" | cut -d ' ' -f 1)
HF_HUB_OFFLINE=1 NANOCHAT_BASE_DIR="$CACHE" NANOCHAT_DTYPE="$PROBE_DTYPE" \
  python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/checkpoint-curve.json" \
  checkpoint-curve --manifest "$EVIDENCE/curve-inputs.json" --manifest-sha256 "$CURVE_PIN" \
  --device "$PROBE_DEVICE" --dtype "$PROBE_DTYPE"
```

Hide CUDA for CPU/float32 runs on GPU hosts. Match device, dtype and backend across points. The probe rebuilds and checks the frozen tensors once, then loads one checkpoint at a time. Read requested and active aliases, fetched epoch counters and positive-byte denominators by domain; the bounded batches need not cover every alias or independent document. Zero target bytes is an error.

Compare at `completed_flops`, the exact saved-step charge. `scheduled_flops` prices the whole rounded schedule and `nominal_cap_flops` is its declared ceiling. The probe gives per-domain BPB deltas at equal completed charges or nearest observed points above and below without interpolation.

Treat seed or packing differences, and any resumed point (`resumed_from_step` non-null, including 0), as descriptive only. Native seed `null` means 42. Even equal charge, seed and layout do not establish identical consumed tensors or schedules; the stock resume cursor is approximate.

### Cross-shard PT diagnostic

[`pt_holdout.py`](../scripts/data_audit/pt_holdout.py) profiles stock PT validation and uniform and shard/origin-stratified samples of built train splits. At seed 0 and 4,096 originals per alias, the stock and both alias-matched panels each contain 6,441 rows. Stock covers three initial raw shards; `stratified_matched` covers all 78, with 5,678 rows from later shards. The stratified rows are in the training corpus.

In `stratified_matched`, 3,537 originals fit context 1,024 and another 1,284 fit at 2,048, including 15 exact worked-math originals, 156 with a top-level function and its own logic, and two static code examples. These are unweighted document-length and static-signal counts, not packed exposure.

Full focused-corpus verification took 180.48 s with six readers (SHA-256 `2033d877642f249828a0562ae9b2482f2c9641e6c6bb96740a54e62698bd6d6c`). None of the 6,441 stock rows or 4,096 fifth-shard Web documents (including the 2,000 matched to stock Web) matched a focused PT train document by the exact or stock-normalized keys, or an original or prefix in the tokenizer feed.

The tokenizer replay matched 362 stratified and 397 uniform rows. Stratification reached 64 exact FineMath shards and 55 worked originals, versus 43 and 35 for uniform. Use it to inspect breadth rather than estimate proportions. A broader holdout would need a separate build with exclusions and fresh verification.

The focused cache panel `pt-holdout-panels/fifth-four-shard-v1/panel.json` (SHA-256 `d144671552703ad6e3c1a09ae74a835963f88b3d8dceaedf089520244958f05a`) contains 4,096 originals for the **four-shard focused arm only**. It is not held out from the optional append arm. The prospective `plan.json` (SHA-256 `0f1012c9c047a8b6b43599728b0752a50ab6925725cb4f86a12963d40ee38724`) selected 6,079 of 6,441 stratified rows after excluding 362 Web tokenizer hits. Its seven proposed replacement aliases were not built or qualified.

Use the locked cache and a fresh output path. Add `--fifth-base "$FIFTH_CACHE"` to `profile` only for the optional five-shard FineWeb build. Match ordered output filenames and content digests to the [accepted build descriptor](../configs/data/fineweb_long_horizon_five.holdout.json); `built_at` may differ. The profile uses the repository's witness coordinates and checks the sampled append files and pinned fifth raw shard.

```bash
python -m scripts.data_audit.pt_holdout profile --base-dir "$CACHE" \
  --sample-per-alias 4096 --seed 0 --output "$PT_PROFILE"
python -m scripts.data_audit.pt_holdout verify --profile "$PT_PROFILE" \
  --profile-sha256 "$PT_PROFILE_SHA256" --workers "$PT_SCAN_WORKERS" \
  --output "$PT_VERIFICATION"
```

Set `$PT_SCAN_WORKERS` for available disk and CPU (default one). Reuse a trusted profile when verifying a new arm.

`verify` scans the focused arm by default. Pass one `--arm FILE` per additional arm with its name, cache (`base`), alias weights (`mixture`) and `fingerprints`. Eligible rows need raw provenance and no exact or stock-normalized match in the declared training corpora or tokenizer replay. This does not exclude paraphrases or related families. Report optimizer-only and joint exclusions, removable rows and bytes by alias, and any panel underfill. Keep the canonical tokenizer.

To publish only jointly verified rows, set `$PT_PANEL_DIR` to a new direct child of `$CACHE/pt-holdout-panels` and `$PT_PANEL` to the named panel in the receipts. Keep the requested and realized coverage alongside the output:

```bash
python -m scripts.data_audit.pt_holdout materialize --profile "$PT_PROFILE" \
  --profile-sha256 "$PT_PROFILE_SHA256" --verification "$PT_VERIFICATION" \
  --verification-sha256 "$PT_VERIFICATION_SHA256" --panel "$PT_PANEL" \
  --output-dir "$PT_PANEL_DIR" --verified-subset
```

For a nonempty verified panel, use its arm name from `panel.json`, the trusted panel digest and an explicitly pinned compatible PT checkpoint:

```bash
python -m scripts.data_audit.pt_holdout evaluate --panel-dir "$PT_PANEL_DIR" \
  --panel-sha256 "$PT_PANEL_SHA256" --arm "$PT_ARM" \
  --checkpoint-dir "$PT_CHECKPOINT_DIR" --step "$PT_STEP" \
  --metadata-sha256 "$PT_METADATA_SHA256" \
  --device "$LOSS_DEVICE" --sequence-length "$LOSS_CONTEXT" --batch-size "$LOSS_BATCH" \
  --output "$EVIDENCE/pt-panel-bpb.json"
```

Score finite document-prefix BPB, not packed PT validation. Report per-alias documents, targets and bytes alongside the byte-weighted aggregate, and match length, batch and runtime across arms. To establish that a checkpoint never saw the panel, verify step-zero ancestry and consumed inputs through the saved boundary.

### Screened SFT loss after RL

[`sft_holdout.py`](../scripts/data_audit/sft_holdout.py) freezes corrected stock SFT validation as a leaky control. It screens a second stream against all physical train rows of the 14 locked SFT aliases and all fixed RL train pools, using identities, conditioning and recognized family keys. It keeps at most one usable original per connected component. It does not screen PT or rule out undetected family overlap. Native validation eligibility does not establish consumption.

At context 1024 and batch 2, the receipt retained 1,311 of 1,892 candidates: 851 from the stock roster and 460 optional Magicoder rows. It dropped 520 training identities, 19 recognized training-family matches, two ambiguous rows and 40 over context. The retained rows supplied 278,355 supervised targets, including 276,912 positive-byte targets. Four identified MBPP rows supply 263 targets and 528 bytes; identified math has no support. The other 1,307 rows are family-unresolved (847 math, 460 code). Separately screened alternatives from fixed RL validation did not fill that gap: two TinyGSM rows shared training templates and two MBPP rows were verified byte-for-byte in active SFT train. Neither source adds rows to this diagnostic.

To reproduce the measured geometry from the repository root, set `$CACHE` to the locked cache and `$SFT_HOLDOUT` to a new direct child of `$CACHE/diagnostics/sft-holdout`:

```bash
python -m scripts.data_audit.sft_holdout --base-dir "$CACHE" \
  --output-dir "$SFT_HOLDOUT" --context 1024 --batch-size 2
```

Pin `diagnostics/sft-holdout/context1024-batch2-v2/receipt.json` under the cache (SHA-256 `d96eaa62bc033b62976e674da468265fe840dc4f75d35bd0d37a1171a78ab6f0`) and keep both frozen streams. After [D06](#d06-fixed-rl-probes) reconciles the full RL stream, compare the exact parent and child on the same geometry:

```bash
python -m scripts.data_audit.sft_holdout --base-dir "$CACHE" \
  --evaluate "$SFT_HOLDOUT" --receipt-sha256 "$SFT_HOLDOUT_SHA256" \
  --rl-seal "$RL_SEAL" --rl-seal-sha256 "$RL_SEAL_SHA256" \
  --rl-accounting "$RL_ACCOUNTING" --rl-accounting-sha256 "$RL_ACCOUNTING_SHA256" \
  --device "$LOSS_DEVICE" --batch-size 2 --loss-output "$EVIDENCE/sft-heldout-loss.json"
```

Use the final seal (`capture/manifest.json` for the runner) and reconciled `rl-accounting.json` with their trusted SHA-256 pins. Record device and observed dtype. Read `rl_minus_parent` within each stream by alias, registry, domain and `domain_scope`/`registry_scope`, with supervised-target and byte denominators. Zero support is not a tie. The `all` group pools evidence scopes, and the screened and stock streams have different rows; compare parent-to-child changes on identical rows and masks.

## D05 Greedy evaluation and uncertainty

Freeze the [planned split](experiment-plan.md#seeds-splits-and-promotion-rules) before scoring. Keep `data/val` intact for decontamination and final acceptance. Use a new partition directory; keep its audit child out of development jobs.

```bash
python -m scripts.diagnostics --run-id "$SPLIT_ID" partition --released data/val --write "$PANELS"
python -m scripts.diagnostics --run-id "$SPLIT_ID" partition --released data/val --verify "$PANELS"
```

Record the fixed scorer's launch, inputs and outputs together. Set `MODEL_ID` to an explicit `stage:tag:step` and use new output files outside the suite.

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/official-launch.json" \
  official-eval --model "$MODEL_ID" \
  --panel development --suite "$PANELS/development" --device-type "$EVAL_DEVICE" --world-size "$NPROC" \
  --summary "$EVIDENCE/official-summary.json" --rows "$EVIDENCE/official-rows.jsonl" \
  --stdout "$EVIDENCE/official.log" --execute --isolated-offline
```

`--execute --isolated-offline` attests to isolation; it does not provide it. The fixed [evaluator](../scripts/evaluate.py) runs generated code. The launch records checkpoint, source, scorer and input pins, and compares the live weight file's stats before and after scoring rather than comparing archive bytes.

Match the runtime and layout across arms. The scorer uses batch size 256, one greedy sample, at most 512 new tokens subject to context and allowance, and fixed calculator, extraction and checks. Archived output is postprocessed; the meter and completion length are separate.

The experiment runner checks the planned scorer layout and input bytes before scoring. A direct launch can request the same checks by supplying all five flags together: `--expect-metadata-sha256`, `--expect-tokenizer-sha256`, `--expect-token-bytes-sha256`, `--expect-dtype` (for example, `torch.bfloat16`), and `--expect-backend` (`FA3` or `PyTorch SDPA`).

```bash
python -m scripts.diagnostics --run-id "$COMPARISON" --output "$EVIDENCE/paired.json" \
  paired-eval --manifest "$PANELS/manifest.json" --panel development --pairs "$PAIRS_JSON"
python -m scripts.diagnostics --run-id "$ROUND" --output "$EVIDENCE/round-result.json" \
  after-round --round "$ROUND_MANIFEST"
```

In the v1 pairs manifest, set `source_revision`, `panel_sha256`, `paired_seeds` and `pairs` ordered by seed. Each `reference`/`candidate` names `checkpoint_id`, `checkpoint`, `metadata_sha256`, `run_id`, `layout` and `suite_dir`. Add `metadata` if it isn't the standard sibling of the checkpoint. Pin `summary` and `rows` with their `*_sha256` fields and `launch: {receipt, receipt_sha256}`. The result gives paired wins and losses and stratified item uncertainty on the official macro. Report seed spread separately; a small gap does not establish equivalence.

### C7 four-arm interaction

Preregister C0/C3/C4/C7 at the same PT update count and schedule, seed(s), train and scoring layouts, and warm-started V9 endpoint. Require all-rank terminal PT and SFT consumed capture on each train manifest (`selection_bound` or stage `observe.consumed_max_steps` at the endpoint). Use the existing development `official-eval` archives; do not rescore or run generated programs for this analysis.

The v1 factorial manifest sets `panel: "development"`, `panel_sha256`, `source_revision`, `paired_seeds`, and `seeds` ordered by the declared seeds. Each `seeds` entry is `{seed, arms: {C0, C3, C4, C7}}`. Each arm uses the `paired-eval` arm fields above plus `origin: {receipt, receipt_sha256, attempt, attempt_sha256}` for the native `result.json` and `attempt.json`. *(Note: the legacy V9 `factorial-eval` subcommand was retired after Stage A; use `paired-eval` for current pairwise development comparisons.)*

The command checks matched schedules and controls, complete fresh tensors and masks, and item membership. It reports `C4−C0`, `C7−C3`, `C7−C0` and `(C7−C3)−(C4−C0)` on the official macro, with seed-specific deltas and item intervals from draws shared across arms and seeds within each subset. Separate paired intervals cannot give the interaction interval. These are effects of the native packages, not seed-population uncertainty.

### Item strata and next-round decisions

Use `item-strata` to register within-subset contrasts before scoring. It renders with the pinned tokenizer and joins annotations such as operation count, carry, conditions or constraint spans by `(family, subset, id)`. Leave unknown labels unknown. Constraint distance is characters from the span end to the question end, not a token or attention distance. Hide CUDA to avoid kernel discovery.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/item-strata.json" \
  item-strata --released data/val --tokenizer "$TOKENIZER" --tokenizer-sha256 "$TOKENIZER_SHA256" \
  --annotations "$ANNOTATIONS" --annotations-sha256 "$ANNOTATIONS_SHA256"
```

Pin the item-strata receipt, split, revision, seeds, checkpoint IDs, axis and boundaries in each prerun manifest. On each arm's single `official-eval` launch repeat `--strata-preruns FILE SHA` (runner `evaluate`: top-level `strata_preruns: [{"path":"FILE","sha256":"SHA"}, ...]`). For one contrast use either that form or `--strata-prerun FILE --strata-prerun-sha256 SHA`. Each pairs manifest names `strata_prerun: {manifest, manifest_sha256}` pinned by both launches. This lets C5–C0, C9–C0 and C9–C5 reuse rows. Compare denominators, gains, losses and extraction or syntax transitions without changing the official macro.

Set `strata_prerun_sha256` on the candidate trial in the round manifest to use this evidence in `after-round`. If the candidate lost and you want to diagnose it, set `diagnose_checkpoint` to that candidate's ID. This changes the diagnostic focus, not the freeze.

In the v1 round manifest pin `source_revision`, development `panel_sha256` and each trial's `checkpoint_id`, `metadata_sha256`, run and comparison IDs, feasibility and hashed `evidence`. Pin the completed runner `result.json` as `origin: {receipt, receipt_sha256}` for every scored trial. `after-round` checks the run, revision, active lock and actual seed 42. For a paired launch, give the runner's registered `reference_checkpoint_id` and `reference_metadata_sha256`, including for SFT/RL forks. Leave them unset for a solo launch; use separate `paired-eval` analyses for other pairings.

For a paired audit, add `attempt` and `attempt_sha256` to both trials' `origin` objects to pin the original training `attempt.json`. Add `stages` in order through each scored checkpoint. Give each `checkpoint_id`, `checkpoint` path, `metadata` path and `metadata_sha256`. The round compares planned PT bounds and scored-stage endpoints for independent schedules, or the archived parent ID and metadata digest for an intervention. Reuse the existing development score receipts.

The same-parent 127 vs 177 SFT comparison is valid on development, but the unequal paid positions prevent a same-position paired audit. Missing or invalid reference evidence likewise leaves development ranking intact with no paired audit; check `audit_reference_status` and `audit_reference_invalid_reason`. Mandatory selection evidence must be valid and pinned; selection uses the focused tokenizer and byte map, not D07.

Attach `exposure_matches` where relevant and `examples`/`examples_sha256` for a loop slot. `after-round` ranks eligible checkpoints by exact development macro, ties by charged FLOPs and checkpoint ID, and emits `next_experiment` for between-round review *(note: the earlier `next_spend` / `spending` quote fields were retired from `scripts/diagnostics/decision.py` and are documented below for archival reference only)*. These are not launch approvals. For the authenticated audit pair, run `official-eval --panel audit --suite "$PANELS/audit" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"` with the frozen launch options; pin the freeze in the audit pairs manifest. Do not reopen selection afterward.

For target-scale confirmation, `spending.ladder` names `cheap_rung_ids`, `anchor_rung_id`, `reference_candidate` and `candidate`. Each `spending.history` entry pins development `paired-eval` and `endpoints` by scored seed as `{seed, reference, candidate}`. Pin each arm's `result.json` with `receipt`/`receipt_sha256` and `attempt.json` with `attempt`/`attempt_sha256`. The ladder is separate from arena membership and completion.

The ladder uses charged schedules and fresh all-rank PT/SFT consumed hashes over the common prefix. `exposure-match` adds counts rather than replacing capture. To advance, seed-42 directions must agree and the paired item lower bounds at the last cheap rung and adjacent anchor must both exceed +1 point.

With a weak interval, consider only an unused registered seed at that rung. With a missing adjacent rung, use only its registered seed-42 pair. An index gap between observed rungs, a seed-42 tie or reversal, or missing integrity receipts cannot be repaired by another anchor seed. Stop spending on that confirmation when two calibrated adjacent upper bounds fall below −1 point. The freeze still ranks eligible completed checkpoints independently.

#### Receipt-backed spending quotes

> **Retirement note:** The automated `next_spend` / `spending` receipt-backed quote engine was retired from `scripts/diagnostics/decision.py` (which now emits `next_experiment` only). The schema below is retained solely as historical documentation for archival manifests.

`next_spend` previously priced the registered PT→V9 target-scale branches. Use the separate arena planning budget (`scripts/plan_budget.py`) for active Stage C runs.

Before inspecting scores, register `spending.actions`. Each action sets `kind` (`complete_rung`, `replicate`, or `higher_rung`), `rung_id`, `rung_index` and `seeds`. A replicate buys one unused seed at a time. A higher rung includes 42 and buys a strictly larger whole-update PT endpoint for both roles. You can register `additional_candidate` only on a same-rung replicate, matching the reference's nominal controls and paid positions and compute. It stays out of the two-role ladder estimate.

In `branches`, give one `{manifest, jobs}` per arm and seed, with fresh runner tags and locked PT→V9 and scorer controls. A pin is `{receipt, receipt_sha256}` with a path relative to the round manifest or absolute. Incomplete quotes leave actions unapproved. Use `spending.manual_estimate` for planning notes only.

- Pin an operator-confirmed `calendar`: `schema_version: 1`, `scope: "operator_attested_serial_resource_calendar"`, `source_revision`, `operator`, UTC `start_utc`, `verified_at_utc`, `availability_valid_until_utc`, `deadline_seconds`, `gpu_seconds_limit`, `slot_seconds` and named `resources`. Each resource gives `layout`, `environment_sha256`, `allocated_gpus` and sorted disjoint `windows` as `[start_seconds,end_seconds]` offsets. Include queue and placement, CPU and A100 capacity. The serial quote clips elapsed windows at `as_of_utc`, rounds up to slot granularity and charges all reserved GPUs, including idle time. Optional `incurred_gpu_seconds` debits the limit; omit it if the limit is already net. Missing availability leaves a job unpriced.
- Write each measured job as `{resource, timing}`. Pin a `schema_version: 1`, `scope: "measured_occupied_process"` record with `operator`, `source_revision`, `phase`, `workload_sha256`, `layout`, `environment_sha256`, `log` and `log_sha256`. Save the command and workload behind the immutable log, with `elapsed_seconds=…` and `exit_status=0` on separate lines (GNU `time`, `LC_ALL=C`, format `elapsed_seconds=%e\nexit_status=%x`). Full-process `train` can use the normalized branch workload.

  For `development`, also pin `official_eval` for the matching authorized panel, layout, isolation and inputs. Match scorer and tokenizer and bind checkpoint metadata to the resolved graph. Use measured logs for `fresh_prepare` and `package`.
- To price training without full-process timing, give `jobs.train` its resource and `pt_updates`/`sft_updates`. Per stage, pin the completed runner `attempt` and `result`, the resolved `base.log` or `sft.log` (`log_sha256`), `environment_sha256`, zero-based post-warmup `start` and `window_steps` (at least 20). Use the slowest mean of three adjacent windows agreeing within 10% on the same graph, packing, optimizer and layout.

  Pin timings for `{pt,sft}_setup_and_save` (including excess warmup), `{pt,sft}_validation` (one call), `{pt,sft}_capture_update` when enabled, and `runner_setup`. In-loop telemetry or interior saves require whole-process timing.
- Each branch needs `train` and `development` jobs. A draft quote gives `workload_sha256`, `stage_profiles` and missing job hashes. `development` uses the branch workload and frozen panel digest. Identical resolved work can share a timing estimate; match each overhead to its stage profile (`runner_setup` uses PT).

  Key each possible `release` lineage by its workload digest. Reserve `full_release_eval`, any paired audit, `package`, `fresh_prepare`, `train`, `fresh_full_eval` on the original full scorer layout, and separate `a100_acceptance`. Include eligible checkpoints and proposed branches. Quote one winner at a time and a full restart of one at-risk job before its dependents.

  For `full_release_eval`, `fresh_full_eval` and `a100_acceptance`, use `{resource, booking}`. Pin `schema_version: 1`, `scope: "operator_booked_phase_envelope"`, `status: "booked"`, calendar `operator`, `source_revision`, `phase`, `workload_sha256`, `panel_sha256`, `scorer_protocol_sha256` (`digest_json` of D05 `source_and_tokenizer`), `calendar_sha256`, `resource`, `layout`, `environment_sha256` and sorted `windows` from the pinned calendar. Retry windows may be separate.

  For an optional `paired_audit` entry, use the frozen audit `panel_sha256` and two `{resource, booking}` jobs, `audit_winner` and `audit_reference`, on the frozen development scorer layout. Each `workload_sha256` is `digest_json({release_workload_sha256: work, role: phase})`, using the lineage digest and role name. Both use the same audit panel, scorer and tokenizer and debit the same budget.

  `a100_acceptance` needs one full non-MIG A100-80GB, batch size 256, default `torch.bfloat16` and `PyTorch SDPA`, and a slot of at least 7,200 seconds. Bookings charge whole slots, not measured runtime (`observed_seconds: null`). Missing required phases stay unpriced. A fitting quote is conditional on its bookings; get launch approval and use D07 for actual qualification.

When native rows do not explain a development regression, request bounded diagnosis of selected failed IDs:

```bash
python -m scripts.diagnostics --run-id "$DIAGNOSIS_RUN" --output "$EVIDENCE/diagnosis.json" \
  diagnose --suite "$PANELS/development" --trace-dir "$EVIDENCE/item-traces" \
  --target "$LAUNCH_RECEIPT" "$LAUNCH_SHA256" "$FAILED_ITEM_ID"
```

Repeat `--target` for up to eight items. By default `diagnose` reads archived output and checks extraction, math and Python syntax without running programs. `--replay --isolated-offline` replays matching single-rank batches; use a disposable environment with the network off and no secrets or writable host mounts.

Use formatting, cap and syntax findings only from batches whose full outputs and meters match; drift in a companion item makes that batch inconclusive. `--execute-code` separately enables the fixed executor. Attribute runtime or test failures only when scorer replay matches. Attach the index with `paired-eval --diagnosis`; official correctness is unchanged.

### Competing explanations on the same development items

Compare C9 against C5 and C0 on the same development seed and exact archived C9 launch. Preregister the same `item-strata` annotations and `contrast` in both manifests; e.g. `{"subset":"math/arithmetic","axis":"operation_count","low_max":1,"high_min":3,"min_items":2}`. Use equal charges or preregister identical `max_relative_flop_gap` values, relative to the largest of the three charges.

For the loop probe on those items, freeze up to 16 IDs in `refs.json`: `schema_version: 1`, development `panel_sha256`, `subset: "math/arithmetic"` and `items` with each `id`. Supply `reference` only for a prospective teacher-forced answer; otherwise the helper uses a nonempty string answer when available. Never use model outputs as references.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.diagnostics --run-id "$PROBE" \
  --output "$EVIDENCE/hypothesis-examples.json" hypothesis-examples \
  --references "$REFS" --references-sha256 "$REFS_SHA256" \
  --tokenizer "$TOKENIZER" --tokenizer-sha256 "$TOKENIZER_SHA256" --examples "$LOOP_EXAMPLES"
# Set top-level loop_examples_sha256 to LOOP_EXAMPLES_SHA256 in both prerun manifests.
# Run the probe once the matching C9 checkpoint exists.
python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/same-item-loop.json" \
  loop-probe --model "$C9_CHECKPOINT" --examples "$LOOP_EXAMPLES" --device "$PROBE_DEVICE"
```

In the v1 hypothesis manifest, set `panel: "development"`, `panel_sha256`, `source_revision`, `seed` and `full_vs_dense`/`full_vs_middle` pins (`receipt`, `receipt_sha256`). Under `training_origins`, give `full`, `middle` and `dense` the original fresh training `result.json` and `attempt.json` (`receipt`, `receipt_sha256`, `attempt`, `attempt_sha256`), not evaluation results. These establish model, seed, checkpoint, charge and paid stages, not tensor exposure or optimizer state. Check archived data, policy, updates, layout and shape-adjusted Muon decay separately. Missing or mismatched origin evidence leaves item comparisons descriptive.

Optional `loop` pins the loop-probe `receipt`, frozen `examples` and `tokenizer` (each with its `_sha256`). Use `python_pair: {receipt, receipt_sha256}` to analyze another development pair, or supply just that slot for a Python-only analysis. Otherwise Python uses `full_vs_dense`. To include already captured typed diagnosis, attach its index to the selected `paired-eval --diagnosis`. *(Note: the legacy V9 `hypotheses` subcommand was retired after Stage A; use `paired-eval` and `diagnose` for current analyses.)*

Read high/low operation bins and keyed greedy flips for both controls beside one-/two-pass answer loss. A better second-pass readout need not beat either trained control. Python diagnosis covers **reference correct → candidate wrong**, distinguishing observed generation caps, malformed output, verified test failures or exceptions, and unknown/other. Resource failures are other unless the trace saw an actual cap. Reported length and parseability alone cannot classify truncation or behavior failures.

## D06 Fixed RL probes

Use D05 to compare the SFT parent and terminal RL child. Rewards use parsed math answers or the fixed runnable reference and training-prompt tests. Compute bounds use prompt extrema over every built row of each active source before checkability filtering. See the [same-parent allocation study](experiment-plan.md#target-scale-rl-allocation).

### Before authorizing RL: frozen-pool credit

This gate is for additional target-scale branches. The arena runs both fixed domains for every candidate on the round's roster; observed credit is an outcome, not an admission condition.

Use the exact proposed SFT parent and the prepared official pool in the pinned cache. Freeze the group budgets and prefix selection before sampling. Create a version-1 `POOL_LAUNCH` JSON with these fields:

| Fields | Required value |
| --- | --- |
| `schema_version`, `run_id`, `source_revision` | `1`, the command's run ID, exact clean project revision |
| `parent_checkpoint_id`, `parent_metadata_sha256`, `tokenizer_sha256` | Exact `sft:tag:step`, parent metadata digest and `tokenizer.pkl` digest |
| `data_fingerprints` | The built official fingerprints for exactly the requested domains: `gsm8k` for math; `tinygsm` and `mbpp` for code |
| `groups_per_domain`, `device_type` | `{ "math": 4, "code": 0 }` for a math-only probe; each value can be 0–4, at least one positive. Use the intended device type (`cpu`, `cuda` or `mps`). |
| optional `expected_roster` | `{ "math": [...], "code": [...] }`, exact problem IDs if repeating a previously frozen roster |

Match the intended active domains in this one-process probe. The combined seeds are 1234 for math and 1235 for code; code-only uses 1234. A roster mismatch or a failure to find the requested groups within 32 candidates per domain fails the probe, not the fixed RL stream.

Get separate approval and use a disposable offline environment with no secrets or writable host mounts and read-only pinned inputs. Stock TinyGSM checks and rewards may execute programs; the activation flags only attest to isolation.

```bash
NANOCHAT_BASE_DIR="$CACHE" python -m scripts.diagnostics --run-id "$POOL_RUN" \
  --output "$EVIDENCE/rl-frozen-pool.json" rl-freeze-pool \
  --launch "$POOL_LAUNCH" --execute --isolated-offline
python -m scripts.diagnostics --run-id "$POOL_RUN" --output "$EVIDENCE/rl-pool-credit.json" \
  rl-probe --observations "$EVIDENCE/rl-frozen-pool.json"
```

Pin the launch and both receipts in the RL approval. For each proposed domain, require at least one group in `steps[].groups[]` with `reward_class: "mixed"` and `nonzero_credit_targets > 0`; omit domains without qualifying capture. This prefix shows credit exists, not how often it occurs. Check source-wide prompt bounds, post-debit LR and occupied-time reserve separately.

### Reading saved probes and actual run accounting

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-probe.json" \
  rl-probe --log "$RL_LOG" --metadata "$RL_META"
```

`rl-probe` analyzes saved inputs. Stdout rounds reward, cumulative debit and elapsed time; metadata gives exact endpoint totals, not per-step credit. `--observations` accepts a frozen-pool receipt as `frozen_replay` or a `trajectory` with a complete prefix from step 1, all groups on all ranks, budgets and initial group LRs. See the [v1 reader](../scripts/diagnostics/probes.py).

All-equal rewards give zero centered credit. Forced calculator tokens are masked for policy loss, and a synthetic assistant end is not observed EOS. LR decays by combined debit **after** each update's rollouts; overshoot can set it to zero before the other domain finishes. Nonzero credit at positive LR does not establish weight movement.

For a release-eligible RL run, start with `rl-accounting-preflight`. The v1 launch JSON gives `run_id`, `source_revision`, explicit `parent_checkpoint_id` (`base:tag:step`, `sft:tag:step` or `rl:tag:step`), `parent_metadata_sha256`, `tokenizer_sha256`, fresh `output_tag`, `world_size`, `budget` (`math`, `code`) and active `data_fingerprints`. Use the fixed `scripts.prepare_data --rl` inputs and a fresh shared capture directory. Preflight computes prompt extrema and the conservative lineage bound without loading weights or running rewards.

`rl-accounting-capture` runs the unchanged `scripts.chat_rl`, including code rewards. Use the same offline isolation and read-only inputs as the frozen-pool probe. Pin the preflight and pass both activation flags. Omit `stock_run` or set it to `"dummy"` to disable W&B.

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-preflight.json" \
  rl-accounting-preflight --launch "$RL_LAUNCH"

# This command runs one rank. For multiple ranks, use torchrun as shown below.
python -m scripts.diagnostics --run-id "$RL_RUN" \
  rl-accounting-capture --launch "$RL_LAUNCH" --capture-dir "$RL_CAPTURE" \
  --execute --isolated-offline --preflight "$EVIDENCE/rl-preflight.json" --preflight-sha256 "$RL_PREFLIGHT_SHA256"

# Wait for every rank to exit successfully before sealing.
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-seal.json" \
  rl-accounting-seal --launch "$RL_LAUNCH" --capture-dir "$RL_CAPTURE"
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-accounting.json" \
  rl-accounting --checkpoint "$RL_MODEL_FILE" --metadata "$RL_META" \
  --manifest "$RL_CAPTURE/manifest.json" --manifest-sha256 "$RL_MANIFEST_SHA256" \
  --parent-checkpoint "$PARENT_MODEL_FILE" --parent-metadata "$PARENT_META" \
  --estimator "$RL_RUNTIME_RECEIPT"
```

Set `RL_PREFLIGHT_SHA256` from preflight and `RL_MANIFEST_SHA256` from the seal receipt. For multiple ranks replace `python -m` on capture with `torchrun --standalone --nproc-per-node "$NPROC" --module`; don't share a top-level `--output`. `rl-accounting` reconciles exact debits, generation FLOPs and padded policy FLOPs using the selected checkpoint's D01 estimator. A complete seal can verify an intermediate save on the original schedule. Checkpoint and metadata alone give partial totals, not full accounting. Capture I/O is not timing evidence.

Read per-domain credit from the full accounting receipt:

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-live-credit.json" \
  rl-probe --accounting "$RL_ACCOUNTING" --accounting-sha256 "$RL_ACCOUNTING_SHA256"
```

Use the accounting run ID and digest. Read valid and nonzero-credit targets and positive-LR updates, including which of those updates carry credit. For an intermediate save this covers only its prefix. Older or stock-only accounting leaves credit `not_observed`, not zero.

## D07 Packaging and reporting

Follow the [sealed build order](../README.md#active-stage-c-corpus--archival-reference-configs) and [final execution plan](experiment-plan.md#5-final-spend-execution-and-evidence). After development freeze, commit `runs/experiment.sh` for the frozen lineage. Keep `source_revision` as the archived development commit and pin the runner-bearing `release_revision` separately. D07 verifies that it descends from development and changes only `runs/experiment.sh`, the named release docs (README, experiment plan, toolbox), and `.json`, `.jsonl`, or `.log` evidence under `runs/release-evidence/`. Do not change training or evaluator code, model, configs, data pins or dependencies.

Reserve separate jobs for original full-panel scoring, fresh full-panel scoring on that same layout and packaged A100 acceptance. If doing a paired audit, book both jobs before viewing audit scores. See the archival [spending quote](#receipt-backed-spending-quotes) schema *(retired from `scripts/diagnostics/decision.py`)*.

Before packaging, run D05 `official-eval --panel full --suite data/val --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"` on the frozen checkpoint. If that capture uses the verified release commit, record it in `selected_evaluation.source_revision`. Package the same checkpoint:

```bash
python -m scripts.make_submission --model "$FROZEN_MODEL" --runner "$FROZEN_RUNNER" \
  --data-card "$CARD_INPUT" --out "$PACKAGE"
```

The package must contain one policy checkpoint, the matching metadata and tokenizer, the runner, manifests and a completed data card. Reproduce the frozen lineage from a fresh cache with the recorded training rank layout. Copying the chosen checkpoint doesn't count as reproduction.

Score the package independently and offline with the same full-panel and freeze flags, replacing `--model` with `--submission "$PACKAGE" --checkpoint-id "$FROZEN_MODEL"`. Qualification requires `--device-type cuda --world-size 1`, one full non-MIG A100-80GB, batch size 256, default BF16 and fixed SDPA. Record `torch_version` and `device_memory_bytes` (at least 80,000,000,000). Off-layout scores and times apply only to the observed layout.

```bash
python -m scripts.diagnostics --run-id "$RELEASE" --output "$EVIDENCE/release-audit.json" \
  release-audit --package "$PACKAGE" --manifest "$RELEASE_MANIFEST" \
  --seal configs/data/focused.lock.json --released data/val
```

The v1 manifest records the selected and packaged terminal checkpoint IDs and metadata digests, development `source_revision`, `release_revision`, full panel and freeze. Hash the top-level package files, selected `policy/meta_*.json` and both tokenizer files in `files`; the matching `policy/model_*.pt` must be present but is not in that map.

For each `stages` entry give checkpoint ID and path, metadata path and digest, and an independent stage estimator. Pin the selected and packaged launch receipts and choose `exact_official_rows` or `exact_item_outcomes`. Bind runtime and wall-time evidence to checkpoint ID and metadata digest. Set `fresh_reproduction.source_revision` to the release commit. For RL pin `rl_accounting: {manifest, manifest_sha256}` from D06.

If the full-package process reaches its 7,200-second deadline or exits with `torch.cuda.OutOfMemoryError`, have someone other than the operator archive the process and environment logs and attest to the cause. Keep partial scores out of the release report.

In a separate winner manifest pin `a100_layout` and `a100_failure: {receipt, receipt_sha256}` for the exact grading attempt. Include `stages`, all estimators and any RL accounting: the winner must first be within the strict cap. Omit `package_evaluation`, `runtime` and `fresh_reproduction`.

The observation uses `schema_version: 1`, `scope: "independent_offline_a100_package_observation"`, distinct `operator` and `observer`, `termination` (`deadline_exceeded` or `torch.cuda.OutOfMemoryError`), `deadline_seconds: 7200` and measured `process_elapsed_seconds`. Use the grading layout and record `cuda_capability: [8, 0]`, `device_memory_bytes` (at least `80e9`), `dtype_override_absent: true` and `attention_override_absent: true`.

The observer verifies `network_off`, `external_caches_absent`, `secrets_absent`, `stock_full_package_invocation`, `evaluation_started`, `clean_release_checkout` and `exclusive_gpu`. Pin `process_log` and `environment_log` with their `*_sha256` fields and paths relative to the observation. Record `source_revision`, `release_revision`, `checkpoint_id`, `metadata_sha256`, `freeze_sha256`, `panel_sha256`, `seal_sha256`, `layout` and `package_files_sha256` (hash of `files` as compact sorted-key JSON).

Only `verified_frozen_package_a100_resource_failure` qualifies for substitution. For the next eligible arm, pass `--compliance-failure` and `--compliance-failure-sha256` to full capture and add `compliance_failure: {receipt, receipt_sha256}` to its release manifest. Keep the freeze, document the original winner's package and failure, and run all release checks on the fallback. Off-layout failure, a generic exit, no reservation, a late completion without hard-stop evidence or a repairable package defect cannot change the frozen order.

For fresh reproduction, resolve the frozen ID in the fresh cache with the original freeze. Preregister the tagged runner, fresh stage files, training inputs and original evaluation; leave `fresh_reproduction.evaluation` unset until capture. Check native `user_config` in original and fresh `stages`. Pin each enabled `consumed_receipts: [{path, sha256}, ...]` per rank and `telemetry: {path, sha256}` independently; observer paths do not change training inputs.

Set `EVAL_DEVICE` and `ORIGINAL_EVAL_WORLD_SIZE` from the original scorer layout, not training `NPROC`.

```bash
python -m scripts.diagnostics --run-id "$FRESH_EVAL_RUN" --output "$EVIDENCE/fresh-launch.json" \
  official-eval --panel full --suite data/val --model "$FROZEN_MODEL" \
  --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" \
  --reproduction-manifest "$PREREGISTERED_RELEASE" --reproduction-manifest-sha256 "$REPRODUCTION_SHA256" \
  --reproduction-package "$ORIGINAL_PACKAGE" --device-type "$EVAL_DEVICE" --world-size "$ORIGINAL_EVAL_WORLD_SIZE" \
  --summary "$EVIDENCE/fresh-summary.json" --rows "$EVIDENCE/fresh-rows.jsonl" \
  --stdout "$EVIDENCE/fresh.log" --execute --isolated-offline
```

The launch checks lineage, inputs and the original scorer layout before scoring. `--reproduction-seal PATH` defaults to `configs/data/focused.lock.json`. Keep the preregistered manifest. In the final `fresh_reproduction.evaluation`, record the fresh ID, metadata digest, layout, suite path and pinned summary, rows and launch. Matching scores do not establish identical weight bytes. Missing charge, reproduction, occupied-time or public A100 evidence leaves D07 partial; local runs do not establish [grading-path qualification](../README.md#45-what-the-graders-run).

In the report, separate training lineage FLOPs, declared `C_data` and exploration costs. Count shared prefixes once and show failed runs. Keep development, untouched audit and full-package results labeled separately.

## Implementation checks

In bounded single-thread CPU runs in the existing `.venv`, ordinary and ragged cache results and counts matched. At 16 positions, time fell from 117.048 to 109.166 ms and peak RSS from 341,076 to 334,792 KiB. At 256, time fell from 1,456.810 to 1,330.401 ms and RSS from 598,568 to 517,736 KiB. Integer rollout charges matched on 1,088 edge and mixed cases (median 110.703→5.264 ms). Paired bootstrap was bit-identical on 480 items × 3 seeds over 10,000 draws (494.537→480.100 ms). These timings cover the CPU diagnostics only.

A synthetic-cache integration check ran two CPU updates per stage, warm-started SFT from the explicit PT checkpoint, checked inherited AdamW steps and the ledger, matched emitted and consumed tensors, and reloaded SFT in the fixed engine. A separate PT check advanced the head optimizer from step one to two on resume, reset it to one on `--init-from` and rejected a changed batch layout.

C0–C11 passed `scripts.check_flops` at their configured widths and vocabulary with a 16-token CPU sequence. The short C10 check does not exercise its 256-token window boundary; a separate test checks that edge in ordinary and ragged SDPA decoding. On the small C0 fixture, model tensors, RoPE buffers and logits matched the pinned starter exactly.

Tiny CPU runs tested both loop topologies from PT through warm SFT and a separate AdamW PT→fresh SFT chain. C9–C11 ran one synthetic BF16 forward/backward and ordinary and unequal-length ragged cached decode at context 1,024 on an RTX 4070 Ti with SDPA (maximum cache logit difference 0.000489). Earlier checks covered C3–C7 at the same geometry. These checks do not qualify C10 for FA3 training or establish A100 performance.
