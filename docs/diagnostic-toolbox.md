# Diagnostic toolbox

Start with a small case for D01, D02 and D04, then add D03 to the first controlled pilot. Use the frozen development panel for D05. D06 is optional; run D07 for the selected lineage. The [experiment plan](experiment-plan.md) explains when each check can change a decision. Run the commands from the repository root with the project's installed Python environment.

The [course handout](../project_description_BuildYourOwnLLM.pdf) (§§2–5, 7–8 and Appendix C) sets a `3e18` training FLOP cap on the submitted weight lineage. Report exploration and declare data-selection FLOPs separately. Keep the tokenizer, data builder and catalog, task formatting, optimizer implementations, RL, solver, generation and evaluator unchanged. Gather extra observations from existing outputs, permitted PT/SFT loop boundaries or separate calls to the original APIs. Keep released-suite data and diagnostic traces out of training.

| ID | Decision | Inputs → evidence |
|---|---|---|
| [D01](#d01-compute-and-architecture-parity) | Does the architecture fit the budget and actually run through the fixed stack? | Resolved model/phase shapes, steps, ledger and bounded operator counts → `compute.json` |
| [D02](#d02-data-and-token-exposure) | Did each comparison deliver the intended training signal and does it fit greedy output limits? | Sealed inputs, mixture, packing layout, actual update horizon, rendering and masks → `exposure.json` |
| [D03](#d03-stability-and-systems-telemetry) | Is the run stable, and what limits feasible wall time? | Existing training logs plus sampled reductions/timers → `metrics.jsonl`, optional short trace |
| [D04](#d04-replay-resume-and-validation) | Can a result be reproduced, compared, or safely continued? | Checkpoint/shards, tensor-stream IDs, fixed validation inputs → replay and per-domain checkpoint curves |
| [D05](#d05-greedy-evaluation-and-uncertainty) | What changed the official score, and how strong is the evidence? | Official rows plus optional archived traces → paired comparison, recurrence and Python failure diagnostics |
| [D06](#d06-fixed-rl-probes) | Does the parent show usable sampled credit, and can we account for a fixed RL run? | Frozen-pool receipt for admission; whole-run debit and ledger receipts for accounting |
| [D07](#d07-packaging-and-reporting) | Can the submitted model and claims be checked independently? | Pinned manifests, runner, package, ledger and official scores → release audit and report tables |

Run `python -m scripts.diagnostics --help` or `python -m scripts.diagnostics COMMAND --help` for current flags. Create the evidence directory, then put `--run-id "$RUN" --output "$EVIDENCE/<new-file>.json"` before the subcommand. Give each launch or comparison its own ID. Record the source revision, explicit `stage:tag:step` and metadata SHA-256; keep earlier evidence with the checkout that produced it. Save raw diagnostic outputs and their digests.

Read `status` alongside `scope`. `ok` means the stated check passed, `partial` means the evidence is incomplete, and `not_observed` means the value or outcome is unknown. The commands below are examples; check their prerequisites before running them.

## D01 Compute and architecture parity

Use [`scripts.plan_budget`](../scripts/plan_budget.py) for projections. Pass the same architecture flags to the trainer and checker. For example, this checks the C5 graph at its actual width and vocabulary, with a short CPU sequence:

```bash
python -m scripts.check_flops --depth 12 --aspect-ratio 64 --head-dim 128 \
  --window-pattern L --shared-depth --max-seq-len 16
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/runtime.json" \
  runtime --checkpoint "$MODEL_ID" --device cpu --length 16
```

For C9, replace `--shared-depth` with `--full-depth-cycle`; do not supply both. For either cycle, match the exact config and require the expected projection-owner map, one optimizer owner per tensor, and 12 attention calls with distinct logical KV slots. At production shape C0/C5/C9 have identical train, prefill and decode ledger charges despite different stored matrix counts. Verify both ordinary and ragged cached use after strict reload; a short CPU fixture does not qualify the GPU release path.

To provision a graph directly, pass `--config CONFIG.json` with all resolved `GPTConfig` fields. Add `--tokenizer-dir` for rendering and generation checks. The checkpoint form uses the fixed loader and the cache tokenizer. `runtime` checks bounded training forward/backward, prefill, cached decode, causal/window behavior and, with a tokenizer, greedy engine behavior. It takes no optimizer step. Check the target GPU kernel, production context, ragged batch size and throughput separately.

Treat unsupported one-token calls without a cache and unsupported cross-chunk smear as limitations of those paths, not of the engine. If the dense math counter includes masked attention pairs, report the discrepancy and leave the ledger estimate unchanged.

For C10, use `--window-pattern SSSL` with neither cycling flag and resolve context 1024. The 16-token checker stops before the local window boundary. For the checkpoint-bound receipt, run `python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/runtime.json" runtime --checkpoint "$MODEL_ID" --device cpu --length 259`. This crosses the native 256-left edge. Check for nine local and three full calls with the last slot full, unchanged logical KV shape, and ordinary and ragged cached parity past the window. The protected engine still allocates 36 MiB of raw BF16 KV per 1024-token row.

CPU math SDPA may count dense masked work. Report the difference from the logical ledger. To establish GPU feasibility and cost, qualify native FA3 at production shapes and measure training, prefill and decode on the selected backends.

C10's ledger counts 257 retained keys for the native 256-left window, including the current token. The short CPU parity evidence is historical and not native launch qualification. Don't relabel a receipt made under the old 256-key ledger: regenerate the revision-bound C10 runtime and launch evidence, endpoint ledgers and D07 estimates, and any applicable RL preflight and closure receipts. The corrected arithmetic is not a timing or memory result.

For native C10 launch qualification, put the rendered training plan's exact `.model_config` in a new JSON file and use the same visible hardware, BF16 and rank count as the planned training layout:

```bash
python -m scripts.experiment "$MANIFEST" > "$PLAN_JSON"
jq '.model_config' "$PLAN_JSON" > "$C10_CONFIG"
NANOCHAT_DTYPE=bfloat16 python -m scripts.diagnostics --run-id "$RUN" --output "$FA3_RECEIPT" \
  fa3-window --config "$C10_CONFIG" --world-size "$NPROC"
```

`fa3-window` uses synthetic inputs at production shapes to check forward/backward, window behavior and ordinary and ragged cache parity. Run it from a clean executable checkout and require `status: "ok"`. Leave training, timing and the A100 release check to their own runs.

In a C10 `train`, `sft` or `rl` approval, add `"fa3_window": {"path": "<receipt path>", "sha256": "<receipt digest>"}`. The path can be absolute or relative to the approval file. The runner verifies the hash, scope, revision, model config and native checks before launch. It then verifies the observed CUDA BF16 FA3 hardware layout and, separately, the digest of the loaded FA3 kernel before checking the stage or data. Both must match even if the GPU models are the same. Keep the 259-token CPU receipt separate; other candidates and development evaluation don't use this approval field.

For C11 use `--laplacian-heads 3` on the unshared all-L graph. Check attention output and gradient against an explicit `V − PV` reference for those heads, stock behavior for the remaining heads and strict reload with ordinary/ragged KV parity. The matrix counter omits the 4,608 forward subtractions per position and their backward/traffic effects; report them separately. Identical ledger and cache shape do not certify equal runtime.

For PT/SFT charges use actual global sequences, actual stage context and completed loop boundaries, including forward/backward work on scaler skips. Check strict reload and the selected path on the planned runtime before buying a long rung. A candidate needs its own resolved graph and check; a stock graph at the same depth cannot validate it. See the [model cost derivation](architecture-candidates.md#cost-model-and-feasibility-gates) and the [plan's stage reserves](experiment-plan.md#2-price-the-actual-model-and-packed-layout). Leave `--fp8` off unless independently accounted for.

For a trained C6 depth gate, inspect `mid_depth_read` on the `mid_depth_gate` projection in the runtime counts. It reports normalized score RMS, coefficient RMS and the fraction with `|tanh(score)| ≥ 0.95`. A small coefficient or saturation can explain why a trained gate warrants another diagnostic. Neither establishes a score effect or an eligibility rule.

The optional `loop-probe` uses a loaded graph's explicit `diagnostic_loop_logits(tokens, *, passes)` extension:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/loop.json" \
  loop-probe --model "$MODEL_ID" --examples "$FROZEN_TOKEN_EXAMPLES" --device cpu
```

Supply a frozen JSON array of `{id, tokens, mask}` objects. Align each binary mask with the token sequence. The one- and two-pass settings use the same prefix and shifted targets. The receipt records the checkpoint ID, metadata digest and examples digest, checks two-pass logits against ordinary forward, and reports NLL and both directions of top-1 flips.

For C5 and C9, it records each visit's logical slot, projection owner, output RMS and RMS change from the incoming residual. It also reports RMS change across the second cycle. Expect 4 and 8 recurrent visits for C5 at one and two passes, and 6 and 12 for C9. Omitting a pass changes which states feed the output, including the backout when its source is skipped. The teacher-forced one-pass setting is for diagnosis only. It changes more than the tied weights, runs outside the official prefill and decode paths, and doesn't measure official greedy gains.

### Starter defaults probe

Use `defaults-probe` to observe one pinned checkpoint on frozen development token IDs, not to train or score it:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/defaults.json" \
  defaults-probe --checkpoint "$MODEL_ID" \
  --expect-metadata-sha256 "$METADATA_SHA256" --expect-tokenizer-sha256 "$TOKENIZER_SHA256" \
  --examples "$FROZEN_TOKEN_EXAMPLES" --device cpu
```

Set `MODEL_ID` to `stage:tag:step` and use that checkpoint's pinned cache and tokenizer. Freeze a JSON list of `{id, tokens, queries}` objects before comparing arms. Token IDs must fit the loaded vocabulary and each sequence must fit the model context. Each query supplies a zero-based `position`, zero-based `relevant_keys` in the same sequence and, optionally, a `target_token_id` to inspect at that readout position. Reuse the same examples and positions across arms and match the device, dtype and backend. Never use audit items here.

- **Attention:** For each selected query and logical slot, the probe reconstructs per-head mass on the annotated keys from the actual kernel Q and K inputs. It respects causal windows and grouped KV heads. Compare eligible relevant-key counts, peak mass and the uniform-mass baseline at comparable valid-key counts. Lags are query position minus key position, not a prompt-text proxy. An out-of-window annotation is not evidence of failed routing among eligible keys.
- **Branch features:** `projection_features` reports `input_rms` and `output_rms` for attention and MLP output projections at the selected positions, by logical slot and physical matrix owner. Compare like checkpoints and pair these observations with [named warmup gradients](#named-warmup-gradients) when testing output initialization.
- **Final logits:** Compare cropped FP32 raw and effective top margins, exact maximum ties, top-token IDs and maximum absolute values. Inspect cap slopes and the fraction of vocabulary entries with slope at most one half; provide target IDs to inspect target compression. The slopes are analytic derivatives at the observed logits, not measured gradients.

The probe sets Hub offline mode before FA3 discovery. Its receipt reports the resolved config, rotary buffer presence, observed backend, and `runtime` compute dtype, Torch version and hardware. This is a teacher-forced snapshot on the supplied tokens, not attribution, a native-kernel parity check, or proof of greedy quality. Keep native admission and strict reload checks separate; the current `fa3-window` qualification path accepts only the exact stock C10 config.

### Prospective A100 feasibility (optional, before freeze)

If evaluator fit could change a long-rung spending decision, run `eval-feasibility` on one A100-80GB with the exact rendered model config or `--checkpoint "$MODEL_ID"` for strict loading. Declare a synthetic mix of prompt lengths and post-metering allowances in advance; each row must fit its actual context. This example is a stress geometry for a 1,024-token context, not an estimate of the evaluation distribution:

```bash
NANOCHAT_DTYPE=bfloat16 python -m scripts.diagnostics --run-id "$RUN" \
  --output "$EVIDENCE/eval-feasibility.json" eval-feasibility --config "$MODEL_CONFIG" \
  --device cuda --group 240 128 512 --group 16 896 128 --decode-iterations 2
```

The fixed engine allocates the full rectangular batch of 256 rows (one sample each). The long prompt and largest allowance occur in different rows, so the cache has `896 + 512 + 1 = 1409` slots per row, even though no individual prompt plus allowance exceeds 1,024. The probe uses the stock cache allocator, all 256 row prefills and a bounded number of ragged decode columns with inert synthetic token IDs instead of sampling. No dataset, scorer, generated program or calculator runs.

Read `cache`, `timing.workload`, `timing.layout` and `timing.phases` together. The receipt distinguishes attempted and completed work, synchronizes CUDA at phase boundaries, and reports process-local allocator peaks and free memory at each phase start. `ragged_cache_allocator_oom` identifies a failure from the fixed allocator for the declared geometry on the observed device. A malformed request, missing GPU, model load failure or OOM in a later phase is a different outcome.

Check occupancy before attributing a failure to the graph. A CPU or another GPU can exercise the path, but only the target A100 layout can answer whether that layout fits. The times apply to this batch and layout alone. Keep the post-freeze public acceptance run for full-suite timing.

## D02 Data and token exposure

Verify the [locked recipe](../README.md?plain=1#L456-L458) and [built payload](../README.md?plain=1#L497-L499) before interpreting a loader trace. Use the actual mixture and layout, including accumulation. For example, trace two loop steps with at most nine emitted microbatches per rank at accumulation four:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/pt-exposure.json" \
  exposure-pt --mixture configs/mixtures/focused.json \
  --seq-len 1024 --microbatch 2 --world-size 1 --accumulation 4 --horizon 2 --max-batches 9
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/sft-exposure.json" \
  exposure-sft --mixture "$SFT_MIXTURE" --num-iterations "$ACTUAL_SFT_CAP" \
  --seq-len 1024 --microbatch 2 --world-size 1 --accumulation 4 --horizon 2 --max-batches 9
```

These commands compare tensors emitted by the stock CPU loader with the packing reconstruction for those same batches. The mixture sets fetch shares; the packed shares can differ. PT reports packing, crops and repeats. SFT counts padded, masked, supervised and positive-byte positions separately. An original can appear on multiple ranks, so summing rank-local distinct counts can overcount.

SFT `--num-iterations` mirrors the trainer (`-1` for no step cap). `--horizon` and `--max-batches` limit observation only. Use D04 to verify what the trainer actually consumed.

Set `NANOCHAT_BASE_DIR` to the locked cache and `DIAGNOSTICS_SOURCE_REVISION` to the plan's exact source revision.

For the primary seed-42 pair, the resolved PT plans are C0/616 and C1/659 updates at accumulation 256. Use `--horizon 616 --max-batches 157696` for C0 and `--horizon 659 --milestone 616 --max-batches 168704` for C1. The V9/127 traces both use the locked `SFT_MIXTURE`, `--num-iterations 127 --accumulation 16 --horizon 127 --max-batches 2033`. Use the actual run ID and revision for each trace; keep each rank's full consumed prefix and exclude the diagnostic-only SFT fetch.

At matched stage FLOPs, compare both realized endpoints and the shared prefix. Retain digests from batch 1 and include the shorter endpoint as `--milestone` in the longer trace. The [exposure decision](experiment-plan.md#data-at-each-horizon) depends on changes in source and repeats beyond the expected extra positions.

```bash
python -m scripts.diagnostics --run-id "$COMPARISON" --output "$EVIDENCE/exposure-match.json" \
  exposure-match --left "$LEFT_EXPOSURE" --right "$RIGHT_EXPOSURE" \
  --left-checkpoint-meta "$LEFT_META" --right-checkpoint-meta "$RIGHT_META" \
  --left-consumed-receipt "$LEFT_RANK0" --right-consumed-receipt "$RIGHT_RANK0"
```

Repeat each consumed-receipt flag for all ranks. For first-rung C0/C1 PT, `--flop-relative-tolerance 0.00025` covers the roughly 0.0225% relative gap from whole-update rounding; check the shared tensor prefix separately. V9 has a roughly 6.50% relative charge gap despite common SFT exposure. Report `matched_flops.within_tolerance: false` at zero tolerance without treating it as a replay failure: exact common exposure has `shared_prefix.scope: "matched_to_consumed_receipts"`, `shared_prefix.complete: true`, `shared_prefix.comparison.result: "match"`, and `endpoint_delta.padded_positions_delta: 0`. Unmatched layouts cannot certify a common tensor prefix; emitted-only endpoints remain partial. These counts do not establish score effects or generation fit.

The tool recommends a position-matched follow-up only when the input descriptors and consumed prefix match, the endpoints consumed different numbers of positions, and their FLOP gap is within the declared tolerance. Investigate a verified prefix mismatch first.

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

Both narrow CodeParrot aliases were unreached. Packed source shares changed despite fixed mixture weights. This is an equal-position comparison of emitted exposure, not equal FLOPs, full-rung behavior, training consumption, or evidence of a speed or accuracy gain.

## D03 Stability and systems telemetry

For existing stdout, use `telemetry --stage base_train --log FILE` or `--stage sft`. Native loss is an EMA of last-microbatch means, the reported LR is rounded, and successful/overflow updates are not known from those logs.

To capture a bounded window, add `--telemetry "$EVIDENCE/metrics.jsonl" --telemetry-start 11 --telemetry-steps 20` to the [planned PT or SFT pilot command](experiment-plan.md#5-final-spend-execution-and-evidence). Set `DIAGNOSTICS_SOURCE_REVISION` to the launch revision and `--run` to the recorded run name (or keep `dummy` if W&B is unwanted and retain the generated launch ID).

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/telemetry.json" \
  telemetry --metrics "$EVIDENCE/metrics.jsonl"
```

Indices are zero-based. The trainer writes a rank-zero stream with rank-aggregated target counts, loss sums and empty microbatches where the loss contract is known. It records attempted loop boundaries, completed optimizer calls, scaler skips, group LRs and decay, host timings, and CUDA event timings and memory on CUDA. After resume, completed calls are counted since launch; earlier successes are unknown. Optional `--telemetry-update-elements N` (1–4096) samples the rank-zero prefix of one tensor per optimizer group for unscaled pre-reduction gradients and parameter deltas. Optimizer calls alone do not establish parameter movement.

Use the slowest rank for distributed elapsed rates. Host and CUDA spans can overlap, and optimizer time can include more than communication. Check whether compilation has ended instead of assuming it stops at the first-eleven-step cutoff. The trace includes terminal validation and save timings only if the window covers that boundary. Keep capture off for baseline timing. If you see a spike, recheck it in a bounded window before changing the [optimizer recipe](experiment-plan.md#common-optimization-recipe-and-its-scope).

### Named warmup gradients

For a preregistered `pt.observe.telemetry` or `sft.observe.telemetry` window, add `gradient_names` as an array of exact physical parameter names from the original model. For direct native invocation, pass `--telemetry-gradient-names` with a literal comma-separated list alongside the telemetry window flags. For example, on C0 use `transformer.h.0.attn.c_proj.weight` and `transformer.h.0.attn.c_v.weight` to compare the attention output map with an upstream projection; for the MLP use `transformer.h.0.mlp.c_proj.weight` and `transformer.h.0.mlp.c_fc.weight`. On tied graphs name the physical owner, not a logical revisit.

Read `rank_zero_named_gradients` in the raw step rows. Each entry identifies the tensor name, shape, `elements`, `physical_owner_layer` and `logical_layers`, plus `grad_absent`, `rank_local_pre_reduce_grad_l2`, `grad_nonfinite_elements` and `grad_zero_elements`. The observation is after accumulation and any unscale, but before the optimizer's distributed reduction or update. It is rank zero's full named tensor, not a global norm, per-visit gradient or weight delta. Distinguish an absent gradient from a present all-zero gradient, and read the norms with the actual group settings, skips and optimizer calls. Use the [snapshot probe](#starter-defaults-probe) separately for projection input and output RMS; leave both observations out of throughput measurements.

When the measured D03 receipt is pinned to the analyzed run and revision, `after-round` carries sampled nonfinite gradients into its instability findings with the physical parameter name. Large finite norms, zero gradients and absent gradients alone do not trigger that finding.

## D04 Replay, resume and validation

The [selection-bound runner manifests](experiment-plan.md#launch-manifests) capture the native PT/SFT input stream through each resolved terminal step and pin the rank receipts in `result.json`. For direct native invocation, use `--consumed-receipts "$EVIDENCE/consumed" --diagnostics-run-id "$RUN" --consumed-max-steps N`. Leave capture off for timing-only jobs. The observer hashes input tensors just before forward, closes an accumulation at the stock loop boundary and seals one receipt per rank after a matching save. Each receipt binds the saved step and `checkpoint_meta_sha256`. A save beyond the capture cap gets no receipt. The emitted trace must carry the matching run ID, revision, input descriptor and layout.

On CUDA, capture queues X/Y copies before buffer reuse and fences once per accumulation before hashing the staged CPU tensors. The copies and CPU work still change runtime; do not use a captured run for baseline timing.

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/replay.json" \
  replay --left "$REFERENCE_TRACE" --right "$RUN_TRACE" \
  --checkpoint-meta "$CHECKPOINT_META" --consumed-receipt "$RANK0_RECEIPT"
```

Repeat `--consumed-receipt` for every rank. With SFT accumulation one, a cap of `N` can complete only `N-1` steps because the last fetch is unused. Compare through the saved step. `replay` compares tensor and mask digests and checks the saved metadata, model file and optimizer-shard roster. It does not read the model or optimizer payload for comparison or check the next update.

For a stock PT resume trace, pass `exposure-pt --resume-meta "$CHECKPOINT_META"` and compare with `replay --expect either` to look for divergence. The stock cursor doesn't restore buffered or prefetched tokens or exact RNG/scaler state. Matching sampled batches can't prove exact continuation. Use `runtime` to check the loaded graph.

For selection, use two fresh emitted traces at the endpoint and the actual checkpoint-bound consumed receipt from every rank. The D04 result must be `ok` with `comparison.result: "match"` and a complete fresh boundary from step 0. A correctly located divergence remains diagnostic evidence even if `--expect difference` or `either` returns `ok`; it cannot establish replay parity.

Validation is a separate check. [`evaluate_bpb`](../nanochat/loss_eval.py) divides loss on valid positive-byte targets by `ln(2)` times the bytes of those same targets. Record comparable validation inputs; changing the SFT mixture can change its native validation roster. `--val-every -1` prevents SFT from scoring released rows during training; it does not suppress terminal BPB. Keep the official audit panel separate from both BPB and training (D05).

The focused runner requests PT BPB at step 0, every 250 and terminal (10,485,760 positions per call), and SFT BPB at step 0, every 200 and terminal (5,242,880 positions per call). At one rank, microbatch 2 and context 1024 these are 5,120 and 2,560 forward batches per call, not counts of distinct originals or throughput measurements. V9/127 has only the initial and terminal SFT calls. Time validation separately for a quote. Neither stock weighted PT `val` nor native roster-dependent SFT `val` establishes independent families.

### Frozen checkpoint curves

Before inspecting losses, pick the saved PT steps to compare and freeze a small common validation geometry. This reads the existing focused cache only: it verifies the active lock, mixture, tokenizer and byte map, recomputes the logical digests of declared validation parquet, and packs `val` through the stock single-rank loader. It never opens training files or `data/val`.

```bash
NANOCHAT_BASE_DIR="$CACHE" python -m scripts.diagnostics \
  --run-id "$PROBE" --output "$EVIDENCE/curve-freeze.json" \
  checkpoint-curve-freeze --batch-size 2 --sequence-length 1024 --batches 4
```

Put `schema_version: 1`, `freeze: {receipt, receipt_sha256}` and two labeled `arms` in `curve-inputs.json`. Resolve the freeze path relative to the registration file. Each arm is `{label, checkpoints}`; each checkpoint entry has `run_id`, `tag`, `step`, `metadata_sha256` and optionally the integer `nominal_cap_flops` for that schedule. Use the saved diagnostic run ID if present (the runner sets it for selection-bound jobs); otherwise use the native saved `run` value. Get the metadata digest from the selected `meta_STEP.json` in `$CACHE/base_checkpoints/TAG` or from its matching runner result. Use the same graph and seed within each arm. A runner that saves only its endpoint can contribute several separately scheduled rungs under one arm label. For a within-run curve, use saved milestones from a single registered schedule.

For a within-run comparison, set optional `pt.save_every` in the native experiment manifest to a positive integer below the resolved PT endpoint. Saves occur at positive multiples of the interval and at the existing terminal step; use an interval above half the endpoint for only one interior save. Budget the extra model/metadata and optimizer-shard writes and keep checkpoint/observer overhead out of steady-state timing. No schedule, position, charge, SFT parent or terminal eligibility changes. If consumed capture is enabled, it still records the whole run and seals only the terminal checkpoint; the interior files are for this frozen diagnostic, not a new terminal runner result or official score.

```bash
CURVE_PIN=$(sha256sum "$EVIDENCE/curve-inputs.json" | cut -d ' ' -f 1)
HF_HUB_OFFLINE=1 NANOCHAT_BASE_DIR="$CACHE" NANOCHAT_DTYPE="$PROBE_DTYPE" \
  python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/checkpoint-curve.json" \
  checkpoint-curve --manifest "$EVIDENCE/curve-inputs.json" --manifest-sha256 "$CURVE_PIN" \
  --device "$PROBE_DEVICE" --dtype "$PROBE_DTYPE"
```

For CPU/float32 on a GPU host, hide CUDA at launch. Use the same device, dtype and backend for all points. The command rebuilds the bounded frozen tensors once, checks their exact packed positions, and loads one checkpoint at a time. Read each domain’s requested versus active aliases, fetched epoch counters and positive-byte denominators: these batches need not cover every alias or independent document. BPB is `loss_sum_nats / (ln(2) × target_bytes)`; the loss count omits the same zero-byte targets. Zero bytes is an error.

Compare at `completed_flops`, the exact integer charge at the saved scratch-PT step. `scheduled_flops` is what the rounded schedule would charge if completed, and `nominal_cap_flops` is the declared ceiling. The receipt gives per-domain BPB deltas when the completed charges match. Otherwise it reports the nearest observed point above and below where available, without interpolation. You can still inspect early-to-late changes by domain. Use the separate checks for budget, launch and submission decisions.

Use a single process and a freeze context of at least two tokens. Exact FLOP alignment does not establish a controlled comparison: each point records its resolved native seed (`null` means the stock default, 42), rank count, per-rank microbatch, global batch, training context, positions per update and accumulation. Exact pairs and early-to-late summaries list seed and packing differences; treat mismatches as descriptive only. Matching those fields does not certify identical consumed tensors or optimization schedules.

Each point records `resumed_from_step`: `null` for a fresh run or the exact saved native restart boundary, including step zero if used. Any comparison involving a resumed point is descriptive even when the run ID, planned horizon, charged FLOPs, seed and packing agree. The resumed input cursor is approximate. Keep the observed BPB, denominators and exact completed ledger charge rather than attributing a difference to uninterrupted progress.

### Cross-shard PT diagnostic

[`pt_holdout.py`](../scripts/data_audit/pt_holdout.py) profiles the stock PT validation roster alongside uniform and shard/origin-stratified samples of the built train splits. With seed 0 and 4,096 sampled originals per alias, the stock and both alias-matched panels each have 6,441 rows. Stock spans only three initial raw shards, one per registry; `stratified_matched` spans all 78 approved raw shards, with 5,678 rows from later shards. This is measured coverage, not evidence of independence, and the stratified candidate is not held out from the current training corpus.

In `stratified_matched`, 3,537 whole originals fit context 1,024. At 2,048 another 1,284 would fit, including 15 exact worked-math originals, 156 with a top-level function and its own logic, and two static code examples. These are unweighted original-length and static-signal counts: not packed exposure, gradients, throughput, scores or a recommendation to double context.

**Verified against the focused corpus.** Full verification of the retained profile took 180.48 s with six readers in the measured environment (receipt SHA-256 `2033d877642f249828a0562ae9b2482f2c9641e6c6bb96740a54e62698bd6d6c`). All 6,441 stock validation rows and all 4,096 sampled fifth-shard Web documents, including the 2,000 matched to stock Web, had no exact or stock-normalized full-document match in focused PT train and no matching original or prefix in the canonical tokenizer feed under the implemented keys. The fifth-shard sample is not a holdout for an arm trained on that append.

Both broader 6,441-row draws are wholly in current PT train. The tokenizer replay also matched 362 stratified and 397 uniform rows. Stratification reached 64 exact FineMath shards and 55 worked originals versus 43 and 35 for uniform. Use it to inspect breadth, not to estimate representative proportions or claim a loss improvement. A genuinely broader holdout from these rows would need exclusions in a separately built arm and fresh verification; the active locked corpus did not change.

The published `pt-holdout-panels/fifth-four-shard-v1/panel.json` under the focused cache (SHA-256 `d144671552703ad6e3c1a09ae74a835963f88b3d8dceaedf089520244958f05a`) contains 4,096 originals for the **four-shard focused arm only**. Do not score the optional training arm that includes the append against that panel. The separate prospective `plan.json` (SHA-256 `0f1012c9c047a8b6b43599728b0752a50ab6925725cb4f86a12963d40ee38724`) selected 6,079 of the 6,441 stratified rows after excluding 362 Web tokenizer hits. That shortfall is a screen result, not a cap on use. The plan names seven replacement aliases; none was rebuilt or qualified. Neither artifact contains model scores.

From the repository root, use the locked cache and a fresh profile output path. Include `--fifth-base "$FIFTH_CACHE"` on `profile` only to inspect the optional five-shard FineWeb build. A fresh build can have a different `built_at`, but its ordered output filenames and logical content digests must match the [accepted build descriptor](../configs/data/fineweb_long_horizon_five.holdout.json). The repository supplies the witness coordinates; the historical receipts need not be in the cache. The standalone profile still checks the sampled append files and the pinned fifth raw shard.

```bash
python -m scripts.data_audit.pt_holdout profile --base-dir "$CACHE" \
  --sample-per-alias 4096 --seed 0 --output "$PT_PROFILE"
python -m scripts.data_audit.pt_holdout verify --profile "$PT_PROFILE" \
  --profile-sha256 "$PT_PROFILE_SHA256" --workers "$PT_SCAN_WORKERS" \
  --output "$PT_VERIFICATION"
```

Set `$PT_SCAN_WORKERS` for the disk and CPU available (the default is one; the measured full scan used six). Reuse a trusted profile rather than rerunning raw provenance just to verify a new named arm.

`verify` scans the focused arm by default. Pass one `--arm FILE` per additional training arm, with its name, cache (`base`), alias-to-weight `mixture` and alias-to-fingerprint `fingerprints`. A panel row qualifies for an exact-document diagnostic only with raw provenance and verified absence under the implemented exact/stock-normalized checks from every declared training corpus and the canonical tokenizer input replay. That does not exclude paraphrases or related families. Report both optimizer-only and joint exclusion counts, opportunities to remove rows and bytes by alias, and resulting panel underfill. Don't replace the canonical tokenizer.

To publish only jointly verified rows, set `$PT_PANEL_DIR` to a new direct child of `$CACHE/pt-holdout-panels` and `$PT_PANEL` to the named panel in the receipts. Keep the requested and realized coverage alongside the output:

```bash
python -m scripts.data_audit.pt_holdout materialize --profile "$PT_PROFILE" \
  --profile-sha256 "$PT_PROFILE_SHA256" --verification "$PT_VERIFICATION" \
  --verification-sha256 "$PT_VERIFICATION_SHA256" --panel "$PT_PANEL" \
  --output-dir "$PT_PANEL_DIR" --verified-subset
```

If the subset is empty, there is no loss panel to evaluate. For a nonempty panel and a compatible, explicitly pinned PT checkpoint, use the verified arm name from `panel.json` and its trusted SHA-256:

```bash
python -m scripts.data_audit.pt_holdout evaluate --panel-dir "$PT_PANEL_DIR" \
  --panel-sha256 "$PT_PANEL_SHA256" --arm "$PT_ARM" \
  --checkpoint-dir "$PT_CHECKPOINT_DIR" --step "$PT_STEP" \
  --metadata-sha256 "$PT_METADATA_SHA256" \
  --device "$LOSS_DEVICE" --sequence-length "$LOSS_CONTEXT" --batch-size "$LOSS_BATCH" \
  --output "$EVIDENCE/pt-panel-bpb.json"
```

Use finite document-prefix BPB, not the native packed PT validation stream, for a materialized `val`-only panel. Name the checkpoint directory and step, and keep the metadata, panel and tokenizer pins. Report per-alias documents, targets and bytes alongside any byte-weighted aggregate. Match length, batch and runtime across arms. A metadata match does not tell you what the checkpoint saw in training; that claim needs trusted step-zero ancestry and consumed-input captures through the measured boundary. A proposed exclusion plan does not change the locked corpus or qualify a new arm for launch.

### Screened SFT loss after RL

This is a separate masked-loss diagnostic, not native SFT validation and not D05. [`sft_holdout.py`](../scripts/data_audit/sft_holdout.py) freezes corrected stock validation membership as an intentionally leaky control and screens a second stream of physical SFT validation rows against every physical train row of all 14 locked SFT aliases and all fixed RL train pools. It screens identities and conditioning, then uses recognized family keys and keeps at most one usable original per connected component. It does not screen earlier PT or prove that undetected families are disjoint. A row's eligibility for native SFT loss validation is separate from whether it was actually consumed there.

At context 1024 and batch 2, the receipt retained 1,311 of 1,892 candidates: 851 from the stock roster and 460 optional Magicoder rows. It dropped 520 training identities, 19 recognized training-family matches, two ambiguous rows and 40 over context. The retained rows supplied 278,355 supervised targets, including 276,912 positive-byte targets. Four identified MBPP rows supply 263 targets and 528 bytes; identified math has no support. The other 1,307 rows are family-unresolved (847 math, 460 code). Separately screened alternatives from fixed RL validation did not fill that gap: two TinyGSM rows shared training templates and two MBPP rows were verified byte-for-byte in active SFT train. Neither source adds rows to this diagnostic.

To reproduce the measured geometry from the repository root, set `$CACHE` to the locked cache and `$SFT_HOLDOUT` to a new direct child of `$CACHE/diagnostics/sft-holdout`:

```bash
python -m scripts.data_audit.sft_holdout --base-dir "$CACHE" \
  --output-dir "$SFT_HOLDOUT" --context 1024 --batch-size 2
```

The measured receipt is `diagnostics/sft-holdout/context1024-batch2-v2/receipt.json` relative to the cache, SHA-256 `d96eaa62bc033b62976e674da468265fe840dc4f75d35bd0d37a1171a78ab6f0`. Preserve its bytes and both frozen stream files. Only after a fixed RL run has completed and [D06](#d06-fixed-rl-probes) has reconciled the sealed full stream, evaluate the exact parent and child on the same geometry:

```bash
python -m scripts.data_audit.sft_holdout --base-dir "$CACHE" \
  --evaluate "$SFT_HOLDOUT" --receipt-sha256 "$SFT_HOLDOUT_SHA256" \
  --rl-seal "$RL_SEAL" --rl-seal-sha256 "$RL_SEAL_SHA256" \
  --rl-accounting "$RL_ACCOUNTING" --rl-accounting-sha256 "$RL_ACCOUNTING_SHA256" \
  --device "$LOSS_DEVICE" --batch-size 2 --loss-output "$EVIDENCE/sft-heldout-loss.json"
```

Use the final D06 seal (`capture/manifest.json` for the runner), the reconciled `rl-accounting.json` and their trusted SHA-256 pins. Record device and observed dtype. Read `rl_minus_parent` separately on each stream by alias, registry, domain and `domain_scope`/`registry_scope`; pair each nats/target or BPB delta with its supervised targets and positive-byte denominators. Report a zero-support group as unsupported, not a tie. The `all` diagnostic group mixes evidence scopes. Do not compare its absolute loss with stock to infer transfer: membership differs. The comparison of interest is the change from parent to RL on identical rows and masks within each group.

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

`official-eval` requires `--execute --isolated-offline`. The evaluator runs generated programs for code items, and the flag attests that you've already isolated the environment. The launcher records the checkpoint ID and metadata digest, checks the same live model file's stats before and after the fixed [evaluator](../scripts/evaluate.py) runs, and records scorer and input pins. The live-file check does not compare weight bytes between archives. The receipt includes the course revision and source hashes, editable GPT hash and project revision.

Use the same runtime and layout across arms. The scorer uses batch size 256, one greedy sample, up to 512 new tokens subject to context and allowance, calculator integration, fixed extraction and the released checks. The saved output is the solver's result after processing; the meter and the completion length are separate.

The experiment runner checks the planned scorer layout and input bytes before scoring. A direct launch can request the same checks by supplying all five flags together: `--expect-metadata-sha256`, `--expect-tokenizer-sha256`, `--expect-token-bytes-sha256`, `--expect-dtype` (for example, `torch.bfloat16`), and `--expect-backend` (`FA3` or `PyTorch SDPA`).

```bash
python -m scripts.diagnostics --run-id "$COMPARISON" --output "$EVIDENCE/paired.json" \
  paired-eval --manifest "$PANELS/manifest.json" --panel development --pairs "$PAIRS_JSON"
python -m scripts.diagnostics --run-id "$ROUND" --output "$EVIDENCE/round-result.json" \
  after-round --round "$ROUND_MANIFEST"
```

The version-1 pairs manifest declares `source_revision`, `panel_sha256`, `paired_seeds` and `pairs` ordered by seed. Each `reference` or `candidate` arm gives `checkpoint_id`, the `checkpoint` path, `metadata_sha256`, `run_id`, the launch `layout` and `suite_dir`. Supply a `metadata` path if the metadata isn't the standard sibling of `checkpoint`. Pin `summary` and `rows` with their `*_sha256` values and set `launch` to `{receipt, receipt_sha256}`. `paired-eval` checks item membership by key, reconciles counts and reports subset wins and losses and stratified item uncertainty under the official macro. Report training-seed spread separately. A small interval or gap does not establish equivalence.

### C7 four-arm interaction

Preregister C0/C3/C4/C7 at the same PT update count and schedule, seed(s), train and scoring layouts, and warm-started V9 endpoint. Require all-rank terminal PT and SFT consumed capture on each train manifest (`selection_bound` or stage `observe.consumed_max_steps` at the endpoint). Use the existing development `official-eval` archives; do not rescore or run generated programs for this analysis.

The v1 factorial manifest sets `panel: "development"`, `panel_sha256`, `source_revision`, `paired_seeds`, and `seeds` ordered by the declared seeds. Each `seeds` entry is `{seed, arms: {C0, C3, C4, C7}}`. Each arm uses the `paired-eval` arm fields above plus `origin: {receipt, receipt_sha256, attempt, attempt_sha256}` for the native `result.json` and `attempt.json`. Paths are relative to the factorial manifest (or absolute). Pin the manifest, then run:

```bash
python -m scripts.diagnostics --run-id "$COMPARISON" --output "$EVIDENCE/factorial.json" \
  factorial-eval --manifest "$FACTORIAL_INPUT" --manifest-sha256 "$FACTORIAL_PIN"
```

The command checks that the arms, schedules and graph/control bindings match, that each fresh consumed trace is complete with the same tensors and masks, and that every score file contains exactly the expected item keys. It reports `C4−C0`, `C7−C3`, `C7−C0` and `(C7−C3)−(C4−C0)` on the official four-subset macro. For each contrast it gives seed-specific deltas and an item interval from shared draws across all arms and seeds within each subset. This preserves the pairing for the interaction; intervals from separate pairs cannot be subtracted to get it.

Interpret the contrasts for the native FFN and KV packages as implemented. Seed-population uncertainty, memory and timing are outside this analysis, and official rank is unchanged.

### Item strata and next-round decisions

Use `item-strata` for differences you register within a development subset before scoring. It renders prompts with the pinned tokenizer, records their lengths and can join annotations by `(family, subset, id)`. Annotate operation count, carry, conditions or explicit constraint spans. Leave unknown labels unknown. Constraint distance counts characters between the end of the annotated span and the end of the released question; it's neither a token position nor an attention measurement. Hide CUDA devices for this renderer-only command to keep the imported inference stack from probing GPU kernels.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/item-strata.json" \
  item-strata --released data/val --tokenizer "$TOKENIZER" --tokenizer-sha256 "$TOKENIZER_SHA256" \
  --annotations "$ANNOTATIONS" --annotations-sha256 "$ANNOTATIONS_SHA256"
```

Pin this receipt in each contrast's prerun manifest along with the split, revision, paired seeds and checkpoint IDs, stratum axis and group boundaries. Attach all registered contrasts that use an arm to its single `official-eval` launch with repeated `--strata-preruns FILE SHA` (runner `evaluate`: top-level `strata_preruns: [{"path":"FILE","sha256":"SHA"}, ...]`). For one contrast, the singular `--strata-prerun FILE --strata-prerun-sha256 SHA` form still works; do not mix forms. Each pairs manifest names its specific `strata_prerun: {manifest, manifest_sha256}`, which both archived launches must pin. Thus C5 and C9 can reuse their official rows for C5–C0, C9–C0 and C9–C5 without rescoring. Compare common-item denominators, gains, losses and extraction or syntax transitions. Pins confirm the declared contrast on both launches; choosing it before scores is an attestation. Strata do not change the official macro or eligibility.

Set `strata_prerun_sha256` on the candidate trial in the round manifest to use this evidence in `after-round`. If the candidate lost and you want to diagnose it, set `diagnose_checkpoint` to that candidate's ID. This changes the diagnostic focus, not the freeze.

The version-1 round manifest pins `source_revision`, development `panel_sha256`, and each trial's `checkpoint_id`, `metadata_sha256`, run and comparison IDs, feasibility and hashed `evidence` slots. Where the trial has a reference, give its `reference_checkpoint_id` and `reference_metadata_sha256`. Every scored trial pins its completed runner result in `origin: {"receipt":"PATH/TO/result.json","receipt_sha256":"SHA"}`. `after-round` checks the checkpoint ID and metadata against the runner result, along with the run, revision, active lock, actual seed 42 and preregistered reference. Leave the reference unset for a selection-bound solo launch. SFT and RL forks use their explicit runner reference. Other pairings may reuse official rows in separate `paired-eval` analyses.

For a paired audit, add `attempt` and `attempt_sha256` to both trials' `origin` objects to pin the original training `attempt.json`. Add `stages` in order through each scored checkpoint. Give each `checkpoint_id`, `checkpoint` path, `metadata` path and `metadata_sha256`. The round compares planned PT bounds and scored-stage endpoints for independent schedules, or the archived parent ID and metadata digest for an intervention. Reuse the existing development score receipts.

The 127 versus 177 update SFT coverage comparison from the same parent is valid on development. Its arms have different paid positions, so the current same-position audit gate cannot authenticate that pair. This leaves development ranking unchanged.

An absent or ineligible reference, unusable optional reference archives, or a mismatch in the matched controls leaves the winner unchanged with no paired audit. Check `audit_reference_status: "invalid"` and `audit_reference_invalid_reason` for invalid reference evidence, such as `audit_archives_unusable` or `different_matched_controls`. Mandatory selection evidence still fails closed if malformed or hash-mismatched. Selection pins the tokenizer and byte map to the focused lock and doesn't use D07 receipts.

Attach `exposure_matches` where relevant; a loop slot also pins `examples` and `examples_sha256`. `after-round` reads receipts and resolves any draft spending manifests without launching them. It ranks eligible checkpoints by exact development macro, ties by charged FLOPs and checkpoint ID, and emits diagnosis in `next_experiment` and adaptive spending in `next_spend`. A diagnostic on an unrelated checkpoint does not decide what the named contrast can buy. For audit, use `official-eval --panel audit --suite "$PANELS/audit" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"` on each member of the authenticated pair with the frozen launch options. Pin the freeze in the audit pairs manifest too. Do not reopen selection after audit.

Use these outputs as inputs to the [coordinator's between-round review](experiment-plan.md#coordinator-led-run-loop), not as launch approval. Analysis agents should cite the pinned receipts and say which alternatives the evidence can and cannot distinguish. Keep protected scorer behavior and the freeze rules unchanged.

For a separate target-scale confirmation, use `spending.ladder` to name the cheap rungs, anchor and graph pair (`cheap_rung_ids`, `anchor_rung_id`, `reference_candidate`, `candidate`). Each `spending.history` entry pins the rung's development `paired-eval` receipt plus the `endpoints` for each scored seed. In each `{seed, reference, candidate}` pair, pin the runner's `result.json` as `receipt`/`receipt_sha256` and its `attempt.json` as `attempt`/`attempt_sha256`. The result identifies what completed; the attempt gives the resolved controls and schedule. The ladder cannot change arena membership or determine whether an arena round is complete.

The ladder checks charged schedules and complete, fresh PT and SFT consumed receipts for every scored seed. It compares exact rank-local tensor and mask hashes over the common prefix. Use `exposure-match` for additional counts, never in place of capture. Matching seed-42 directions are only the first check. To advance the target-scale comparison, the paired item lower bounds at the last cheap rung and its adjacent anchor must both exceed +1 point.

With a weak interval, consider only an unused registered seed at that rung. With a missing adjacent rung, use only its registered seed-42 pair. An index gap between observed rungs, a seed-42 tie or reversal, or missing integrity receipts cannot be repaired by another anchor seed. Stop spending on that confirmation when two calibrated adjacent upper bounds fall below −1 point. The freeze still ranks eligible completed checkpoints independently.

#### Receipt-backed spending quotes

`next_spend` prices the registered PT→V9 target-scale examples. Use the [arena quote](experiment-plan.md#architecture-arena) for the registered roster (C0–C11 in round one), including both fixed RL domains and both endpoint scores for each candidate. A report on a focused comparison does not establish that an arena round is complete.

Before inspecting scores, register `spending.actions`. Each action sets `kind` (`complete_rung`, `replicate`, or `higher_rung`), `rung_id`, `rung_index` and `seeds`. A replicate buys one unused seed at a time. A higher rung includes 42 and buys a strictly larger whole-update PT endpoint for both roles. You can register `additional_candidate` only on a same-rung replicate, matching the reference's nominal controls and paid positions and compute. It stays out of the two-role ladder estimate.

In `branches`, provide one `{manifest, jobs}` entry per arm and seed, with distinct fresh runner tags. A pin such as `manifest` is `{"receipt":"PATH","receipt_sha256":"SHA"}`; paths are relative to the round manifest unless absolute. Keep the locked fresh PT→V9 controls and scoring layout. Without a complete receipt-backed quote, `next_spend` lists the discriminating action and any unapproved quote without authorizing a run. Use `spending.manual_estimate` only for planning notes.

- Pin an operator-confirmed `calendar` on each action. Set `schema_version: 1`, `scope: "operator_attested_serial_resource_calendar"`, `source_revision`, `operator`, `start_utc`, `verified_at_utc`, `availability_valid_until_utc`, `deadline_seconds`, `gpu_seconds_limit`, `slot_seconds` and `resources` keyed by resource name. Use UTC for timestamps (e.g. ISO 8601 with `Z`). Each resource gives the exact observed `layout`, `environment_sha256` (a hash of the hardware, interconnect and runtime context), `allocated_gpus` and sorted disjoint `windows` of `[start_seconds,end_seconds]` offsets. Confirm queue and placement, CPU availability and A100-80GB capacity. Count every reserved GPU, even when idle.

  The serial schedule keeps phase order and rounds up to scheduler granularity. The quote uses real `as_of_utc` to clip elapsed windows, rounding the current offset up to that granularity, and records `current_offset_seconds`. If the calendar includes `incurred_gpu_seconds`, the quote subtracts it from `gpu_seconds_limit`; otherwise the limit is already the remaining capacity. A known unavailable window doesn't fit; missing availability leaves it unpriced.
- Write each measured job as `{resource, timing}`. The timing pin names a `schema_version: 1`, `scope: "measured_occupied_process"` record with `operator`, `source_revision`, `phase`, `workload_sha256`, exact observed `layout`, `environment_sha256`, `log` and `log_sha256`. The immutable wall log needs separate `elapsed_seconds=…` and `exit_status=0` lines. GNU `time` can produce them with `LC_ALL=C` and format `elapsed_seconds=%e\nexit_status=%x`. Save the command, workload and hardware record so the operator can attest that the timing applies. For `train`, an applicable full-process measurement can use the normalized branch workload.

  For `development`, also pin `official_eval`: an authorized native `official-eval` receipt for the matching panel, layout and inputs, with its isolation attestation. The scorer and tokenizer must match exactly, and the hashed checkpoint metadata must match the resolved model geometry. Keep `fresh_prepare` and `package` on measured logs.
- If you lack full-process timing at the proposed horizon, set `pt_updates` and `sft_updates` in `jobs.train` and name its resource. For each stage, pin the completed runner `attempt` and `result`, the corresponding `base.log` or `sft.log` at its resolved evidence path (`log_sha256`), `environment_sha256`, zero-based `start` after compilation and warmup, and `window_steps` (at least 20). Price the whole updates using the slowest mean from three adjacent windows that agree within 10%, on the same graph, packing, optimizer and runtime layout.

  Include timing pins for `{pt,sft}_setup_and_save` (including excess warmup), `{pt,sft}_validation` (one BPB call), `{pt,sft}_capture_update` (extra capture per update when enabled), and `runner_setup` (work outside the two stage processes). In-loop telemetry or interior saves require measured whole-process timing. The estimate applies to the measured configuration; execution and time still depend on what runs.
- Each branch's `jobs` needs `train` and `development`. Use a draft pass to get `workload_sha256`, per-stage `stage_profiles` and missing release or job workload hashes. `development` uses the branch workload plus the frozen development panel digest. Two seeds with the same resolved work can share a timing estimate. Match overheads to their stage profile (`runner_setup` uses PT).

  Under `release`, key each possible lineage by its reported workload digest. Book `full_release_eval` for the original full-panel capture. Allow for the optional paired audit, then `package`, `fresh_prepare` and `train`. After fresh training, book `fresh_full_eval` for the fresh checkpoint on the original full scorer's exact layout. Book `a100_acceptance` separately for the packaged run. Include all currently eligible checkpoints and proposed branches. Quote one possible winner at a time, with a full restart of one at-risk job before its dependents. The quote identifies the most occupied and longest scenarios, which may differ, and lists the timing pins and bookings.

  Use `{resource, booking}` for `full_release_eval`, `fresh_full_eval` and `a100_acceptance`. Pin a booking with `schema_version: 1`, `scope: "operator_booked_phase_envelope"`, `status: "booked"`, the calendar's `operator`, `source_revision`, `phase`, `workload_sha256`, the relevant `panel_sha256`, `scorer_protocol_sha256` (`digest_json` of the D05 `source_and_tokenizer`), `calendar_sha256`, the `resource` key, exact `layout` and `environment_sha256`, and sorted `windows`. Each window must match a whole window in the pinned resource calendar. You can include separate retry windows.

  If planning a paired audit, add `paired_audit` to the lineage's release entry. Set `panel_sha256` to the exact audit digest in the frozen D05 partition. Add two `{resource, booking}` jobs, `audit_winner` and `audit_reference`. Bind each role's `workload_sha256` to `digest_json({release_workload_sha256: work, role: phase})`, where `work` is the lineage's release workload digest and `phase` is the role name. Both jobs use the frozen development scoring layout, which may differ from the layout for original and fresh full scoring. Use the same frozen audit panel, scorer and tokenizer for both jobs. Omit `paired_audit` if you aren't planning an audit. These slots debit the same budget; booking them doesn't authenticate the eventual pair or authorize access to its scores.

  The quote charges each whole slot. `a100_acceptance` needs one full, non-MIG CUDA A100-80GB, batch size 256, default `torch.bfloat16` and `PyTorch SDPA`, with at least 7,200 seconds reserved for an offline attempt. Booking it establishes capacity; D07 still needs a qualifying run within the course limit. Missing required phases stay unpriced. Don't score audit or full inputs early or substitute a bounded `eval-feasibility` time.

  Read a fitting quote as conditional on those bookings: `scope: "matched_bundle_resource_quote_not_launch_approval"` and `affordability_basis: "conditional_on_booked_release_phase_envelopes"`. Booked jobs have `basis: "booked_phase_envelope_not_measured"` and `observed_seconds: null`. Obtain independent approval before launch.

When native rows do not explain a development regression, request bounded diagnosis of selected failed IDs:

```bash
python -m scripts.diagnostics --run-id "$DIAGNOSIS_RUN" --output "$EVIDENCE/diagnosis.json" \
  diagnose --suite "$PANELS/development" --trace-dir "$EVIDENCE/item-traces" \
  --target "$LAUNCH_RECEIPT" "$LAUNCH_SHA256" "$FAILED_ITEM_ID"
```

Repeat `--target` for up to eight items. By default the command reads archived output, uses fixed extraction and math scoring, and can check Python syntax without running the programs. To replay native generation, run `--replay --isolated-offline` in a disposable environment with the network off and no secrets or writable host mounts. The flag records your isolation attestation. Replay covers matching single-rank official batches only.

An exact whole-batch output and meter match supports formatting, cap and syntax findings even without code scoring. If a companion item drifts, the affected batch is inconclusive; evidence from matching batches remains usable. `--execute-code` separately permits the fixed executor for selected code. Attribute runtime or test failures only when the original scorer replay matches. Pass the index to `paired-eval --diagnosis` and keep official correctness unchanged.

### Competing explanations on the same development items

For C9 (full cycle), C5 (middle cycle) and C0 (dense), archive C9 as the candidate against both references on the same development seed. Preregister the same `item-strata` annotations and `contrast: {"subset":"math/arithmetic","axis":"operation_count","low_max":1,"high_min":3,"min_items":2}` in the two contrast manifests (example boundaries; set yours before scores). The two `paired-eval` receipts must share the exact archived C9 launch; no rerun is needed to create paired receipts from existing captures that already bound both manifests. Default to equal training charges. If the design accepts a small difference, preregister an identical top-level `max_relative_flop_gap` in both plans; the denominator is the largest of the three charges. A mismatch is not evidence for looping.

To test the second pass on those same items, first freeze up to 16 preregistered IDs in `refs.json`: `schema_version: 1`, development `panel_sha256`, `subset: "math/arithmetic"`, and `items` with each `id`. Attach an explicit `reference` only when supplying a prospective teacher-forced answer; if absent the helper uses an available nonempty string answer and otherwise reports the item unavailable. Do not derive references from model outputs.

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

Create a version-1 hypothesis manifest with `panel: "development"`, `panel_sha256`, `source_revision`, `seed` and `full_vs_dense` / `full_vs_middle` slots of `{receipt, receipt_sha256}`. Add `training_origins` with `full`, `middle` and `dense` entries. Each is `{receipt, receipt_sha256, attempt, attempt_sha256}`: pin the original fresh `train` runner's `result.json` and `attempt.json`, not the evaluation runner's result. These bind the actual seed, exact C9/C5/C0 model config, checkpoint IDs and metadata digests, integer cumulative charges and comparable paid PT or PT→SFT stages. Check archived stage data, policy, updates and layout, and check the runner's shape-adjusted Muon decay separately. This does not compare consumed tensors or optimizer state. If native training evidence is missing, legacy or mismatched, the report retains the greedy item comparisons without interpreting them as a matched effect.

Optional `loop` pins the loop-probe `receipt`, frozen `examples` and `tokenizer` (each with its `_sha256`). Use `python_pair: {receipt, receipt_sha256}` to analyze another development pair, or supply just that slot for a Python-only analysis. Otherwise Python uses `full_vs_dense`. To include already captured typed diagnosis, attach its index to the selected `paired-eval --diagnosis`.

```bash
python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/hypotheses.json" \
  hypotheses --manifest "$HYPOTHESES" --manifest-sha256 "$HYPOTHESES_SHA256"
```

Read the high/low operation bins, denominators and keyed greedy flips for both controls beside the matched one-/two-pass answer loss. A better second-pass readout does not by itself show that full recurrence beats either trained control; missing or conflicting evidence leaves the explanation open. Python covers **reference correct → candidate wrong** items, separating observed generation cap, malformed output, verified test assertion or program exception, and unknown/other. Resource-labeled cases stay other unless the same trace observed an actual generation cap. Neither a long reported length nor a parseable program proves truncation or a behavior failure. These commands do not open the audit panel, rescore rows or run programs; keep their receipts separate from official ranking and spending decisions.

## D06 Fixed RL probes

Use D05 to compare the SFT parent and terminal RL child on greedy accuracy. Reward comes from parsed math answers or the fixed runnable reference and training-prompt tests. Compute bounds need prompt extrema over every built row of each active source, before checkability filtering; a prefix replay cannot provide them. See [target-scale RL allocation](experiment-plan.md#target-scale-rl-allocation) for the separate same-parent allocation study.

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

The diagnostic runs one process. Match the proposed run's active domain set, even though the sample is much smaller: a combined probe uses seed 1234 for math and 1235 for code; a code-only probe uses 1234. It fails closed if the sampled IDs differ from `expected_roster` or the stock stream cannot supply the requested groups within 32 candidates per domain. That is a diagnostic work bound, not a limit or an eligibility change in fixed RL.

Obtain separate independent approval for this bounded diagnostic before using both activation flags. Run in the disposable, network-disabled environment with no secrets or writable host mounts and pinned cache inputs read-only: stock TinyGSM checks and code rewards may run programs. The flags attest to isolation; they do not provide it.

```bash
NANOCHAT_BASE_DIR="$CACHE" python -m scripts.diagnostics --run-id "$POOL_RUN" \
  --output "$EVIDENCE/rl-frozen-pool.json" rl-freeze-pool \
  --launch "$POOL_LAUNCH" --execute --isolated-offline
python -m scripts.diagnostics --run-id "$POOL_RUN" --output "$EVIDENCE/rl-pool-credit.json" \
  rl-probe --observations "$EVIDENCE/rl-frozen-pool.json"
```

The capture saves sampled IDs, rewards, masks and target fields, and input pins for the bounded stock sample. It doesn't modify the trainer, create an optimizer or update weights. Pin the launch and both receipts in the RL approval's evidence basis.

For each proposed active domain, look in `steps[].groups[]` for at least one group with `reward_class: "mixed"` and `nonzero_credit_targets > 0`. Leave a domain off if its capture is absent, failed or doesn't qualify. The probe can be `partial` because it doesn't observe policy work or timing. The group fields show that qualifying credit exists in this prefix; they can't tell how often it occurs, whether actual updates have positive LR, whether weights move or whether greedy scores improve. Check source-wide prompt bounds, post-debit LR and the occupied-time reserve separately.

### Reading saved probes and actual run accounting

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-probe.json" \
  rl-probe --log "$RL_LOG" --metadata "$RL_META"
```

`rl-probe` analyzes saved inputs without starting generation, executing code or launching RL. Stdout rounds reward, cumulative debit and elapsed time; checkpoint metadata adds exact endpoint totals, not per-step credit. `--observations OBSERVATIONS.json` accepts the `rl-freeze-pool` receipt directly as `frozen_replay`, or a `trajectory` file with a complete prefix from step 1, every fixed group on every rank, budget and initial group LRs. The [probe reader](../scripts/diagnostics/probes.py) defines the version-1 format. The two sources answer different questions; a prelaunch probe cannot verify how credit, minibatch masks or LR actually evolved in a later run.

The probe checks group centering and shifted masks. All-equal rewards carry no centered credit. Forced calculator output can still appear in returned tokens but is masked for policy loss; a synthetic assistant end is not observed EOS. Domain credit matters only on a positive-LR update, and LR decays using the combined debit **after** that update's rollouts. Overshoot can set the LR to zero before the other domain has finished. Even positive LR with nonzero credit does not prove parameter movement or transfer.

For an authorized RL run that may enter the submitted lineage, start with `rl-accounting-preflight`. The version-1 launch JSON records `run_id`, `source_revision`, `parent_checkpoint_id`, `parent_metadata_sha256`, `tokenizer_sha256`, `output_tag`, `world_size`, `budget` (`math`, `code`) and `data_fingerprints` for the active sources. Name the parent explicitly (`base:tag:step`, `sft:tag:step` or `rl:tag:step`). Use the fixed `scripts.prepare_data --rl` inputs, a fresh shared capture directory and a fresh output tag. Preflight reads parent metadata, renders the pinned built prompts and checks the model structure on the meta device. It reports per-source extrema and the conservative lineage FLOP bound without loading weights, generating, running rewards or executing programs.

Run `rl-accounting-capture` in a disposable environment with no network, host secrets or writable host mounts. Keep pinned inputs read-only throughout. This runs the unchanged `scripts.chat_rl`, including code rewards. Pass `--execute`, the pinned preflight receipt and `--isolated-offline`; the last flag attests that you've set up isolation. Leave `stock_run` out of the launch JSON or set it to `"dummy"`; W&B logging is disabled.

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

Set `RL_PREFLIGHT_SHA256` from the saved preflight file and `RL_MANIFEST_SHA256` from the seal receipt. For multiple ranks replace `python -m` on the capture command with `torchrun --standalone --nproc-per-node "$NPROC" --module`. Do not share a top-level `--output` across the ranks. The observer records compact scalars, not corpus or completion text; its I/O is not timing evidence. `rl-accounting` re-reduces exact debits, logical generation FLOPs and padded policy FLOPs against the ledger using a D01 estimator bound to the selected RL checkpoint. A completed, sealed run can also verify a recorded intermediate save; its schedule is still the longer run's schedule. With only `--checkpoint` and `--metadata`, the audit returns partial stock totals. Neither stock totals nor a bounded `rl-probe` can replace the full stream proof.

Read per-domain credit directly from the current full accounting receipt, with no rollouts or source programs:

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-live-credit.json" \
  rl-probe --accounting "$RL_ACCOUNTING" --accounting-sha256 "$RL_ACCOUNTING_SHA256"
```

Use the accounting run ID and exact receipt digest. The selected prefix reports updates, positive-LR updates, valid targets, nonzero-credit targets, and positive-LR updates and targets with nonzero credit. For an intermediate save this stops at that save, not at the end of the stream. Older or stock-only accounting leaves trajectory credit `not_observed`, not zero. Positive LR plus nonzero credit does not establish parameter movement.

## D07 Packaging and reporting

Follow the [sealed build order](../README.md#focused-math-and-python-corpus) and [final execution plan](experiment-plan.md#5-final-spend-execution-and-evidence). After development freeze, commit `runs/experiment.sh` for the frozen lineage. Keep `source_revision` as the archived development commit and pin the runner-bearing `release_revision` separately. D07 verifies that it descends from development and changes only `runs/experiment.sh`, the named release docs (README, experiment plan, toolbox), and `.json`, `.jsonl`, or `.log` evidence under `runs/release-evidence/`. Do not change training or evaluator code, model, configs, data pins or dependencies.

Set aside separate scorer slots for the original full-panel run, the fresh full-panel run on that same layout, and packaged A100 acceptance. If you plan a paired audit, reserve both jobs before opening audit scores. The [spending quote](#receipt-backed-spending-quotes) accounts for those slots; it does not authenticate the audit pair or qualify the package.

Before packaging, capture the frozen checkpoint with D05 `official-eval --panel full --suite data/val --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"`. The launch checks its ID, metadata, scorer and tokenizer against the freeze. If the original full capture ran on the verified release commit rather than the development commit, set `selected_evaluation.source_revision` to that commit. Package the same checkpoint:

```bash
python -m scripts.make_submission --model "$FROZEN_MODEL" --runner "$FROZEN_RUNNER" \
  --data-card "$CARD_INPUT" --out "$PACKAGE"
```

The package must contain one policy checkpoint, the matching metadata and tokenizer, the runner, manifests and a completed data card. Reproduce the frozen lineage from a fresh cache with the recorded training rank layout. Copying the chosen checkpoint doesn't count as reproduction.

Capture the packaged result independently and offline. Use the same full-panel and freeze flags, replacing `--model` with `--submission "$PACKAGE" --checkpoint-id "$FROZEN_MODEL"`. Qualification requires `--device-type cuda --world-size 1` on one full, non-MIG A100-80GB, batch size 256, default BF16 and the fixed SDPA path. Record `torch_version` and measured `device_memory_bytes` (at least 80,000,000,000). A valid off-layout run still gives scores, elapsed time and memory for the observed layout, but leaves grading-path qualification partial.

```bash
python -m scripts.diagnostics --run-id "$RELEASE" --output "$EVIDENCE/release-audit.json" \
  release-audit --package "$PACKAGE" --manifest "$RELEASE_MANIFEST" \
  --seal configs/data/focused.lock.json --released data/val
```

The version-1 release manifest records the selected checkpoint ID and metadata digest, `source_revision`, `release_revision`, full panel and development freeze. The `files` hash map covers the top-level package files, the selected `policy/meta_*.json` and both tokenizer files. The matching step-specific `policy/model_*.pt` must be present in the package roster; it has no hash entry.

Give each entry in `stages` the checkpoint ID and path, metadata path and digest, and the independent estimator for the charged stage. Record the package's terminal checkpoint ID and metadata digest. Pin the selected and packaged official launch receipts and choose `exact_official_rows` or `exact_item_outcomes` for score parity. Bind wall-time and runtime evidence by checkpoint ID and metadata SHA-256. Set `fresh_reproduction.source_revision` to the release commit. If the lineage used RL, pin the D06 stream as `rl_accounting: {manifest, manifest_sha256}`. `release-audit` reconciles the evidence and ledger; run the runner, evaluator, isolation and A100 timing checks separately.

If the fixed full-package process reaches its 7,200-second deadline or exits with `torch.cuda.OutOfMemoryError`, have someone other than the launch operator archive the process and environment logs and attest to the cause. Keep failed or partial scores out of the release report.

In a separate release manifest for the winner, pin `a100_layout` for the exact grading attempt and `a100_failure: {receipt, receipt_sha256}`. Include the complete independent charge proof (`stages`, every required estimator and any RL accounting). The winner must be within the strict cap before D07 can classify a resource failure. Omit `package_evaluation`, `runtime` and `fresh_reproduction` from this manifest.

In the independently observed receipt, use `schema_version: 1`, `scope: "independent_offline_a100_package_observation"`, distinct `operator` and `observer`, `termination` (`deadline_exceeded` or `torch.cuda.OutOfMemoryError`), `deadline_seconds: 7200`, and measured `process_elapsed_seconds`. Use the same exact grading layout required for successful acceptance. Record `cuda_capability: [8, 0]`, `device_memory_bytes` (at least `80e9`), `dtype_override_absent: true` and `attention_override_absent: true` from that environment. An off-layout failure can't authorize substitution.

D07 requires seven independently observed conditions: `network_off`, `external_caches_absent`, `secrets_absent`, `stock_full_package_invocation`, `evaluation_started`, `clean_release_checkout` and `exclusive_gpu`. Set each only if the observer verified it. Pin `process_log` and `environment_log` with their `*_sha256` hashes; their paths are relative to the observation JSON. Record `source_revision`, `release_revision`, `checkpoint_id`, `metadata_sha256`, `freeze_sha256`, `panel_sha256`, `seal_sha256`, `layout` and `package_files_sha256` (SHA-256 of the manifest's `files` map as compact, sorted-key JSON).

Use the `verified_frozen_package_a100_resource_failure` D07 receipt with `--compliance-failure` and `--compliance-failure-sha256` for the next eligible frozen arm's full capture. Put `compliance_failure: {receipt, receipt_sha256}` in that arm's release manifest. Keep the same freeze and document the winner's package, checkpoint ID, metadata digest and observed failure. Run all release checks on the fallback. If the named arm isn't next in the frozen order, `compliance_fallback_status: "not_next_eligible"` leaves the fallback unset. A generic process exit, no reservation, a late completed capture without independent hard-stop evidence or a repairable package defect does not authorize substitution.

Reproducing the training lineage and matching the score are separate checks. For score parity, resolve the frozen checkpoint ID against the fresh cache and keep the original development freeze. Use the preregistered release manifest to pin the tagged runner, fresh stage files, training inputs and original evaluation. Check each native capture separately; observer destinations don't change training-input equality. Leave `fresh_reproduction.evaluation` unset until after capture.

In both original and fresh `stages`, check the saved stage's native `user_config`. For stages with consumed-tensor capture enabled, pin `consumed_receipts: [{path, sha256}, ...]` with one receipt per rank. For stages with telemetry enabled, pin `telemetry: {path, sha256}` for the native JSONL file. D07 checks each save by checkpoint ID and metadata digest and verifies each capture's own revision, run ID and layout.

Set `EVAL_DEVICE` and `ORIGINAL_EVAL_WORLD_SIZE` from the archived original scorer layout. The scorer's rank count is independent of training `NPROC`.

```bash
python -m scripts.diagnostics --run-id "$FRESH_EVAL_RUN" --output "$EVIDENCE/fresh-launch.json" \
  official-eval --panel full --suite data/val --model "$FROZEN_MODEL" \
  --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" \
  --reproduction-manifest "$PREREGISTERED_RELEASE" --reproduction-manifest-sha256 "$REPRODUCTION_SHA256" \
  --reproduction-package "$ORIGINAL_PACKAGE" --device-type "$EVAL_DEVICE" --world-size "$ORIGINAL_EVAL_WORLD_SIZE" \
  --summary "$EVIDENCE/fresh-summary.json" --rows "$EVIDENCE/fresh-rows.jsonl" \
  --stdout "$EVIDENCE/fresh.log" --execute --isolated-offline
```

The reproduction launch checks lineage, training inputs and the original evaluation layout before scoring. It does not authorize an audit or a fallback; `--reproduction-seal PATH` defaults to `configs/data/focused.lock.json`. Preserve the preregistered manifest. In the final audit manifest, identify the fresh checkpoint in `fresh_reproduction.evaluation` by ID and metadata digest, with its layout and suite path and the pinned summary, rows and launch receipt. Without this capture, fresh score parity is unobserved. Matching scores does not establish identical weight bytes. Missing charge verification, reproduction, occupied wall time or public A100 qualification makes the audit partial. Local runs do not establish [grading-path qualification](../README.md#45-what-the-graders-run), and hidden accuracy and runtime remain unobserved.

In the report, separate training lineage FLOPs, declared `C_data` and exploration costs. Count shared prefixes once and show failed runs. Keep development, untouched audit and full-package results labeled separately.

## Implementation checks

In bounded single-thread CPU runs in the existing `.venv`, both implementations gave the same ordinary and ragged cache parity checks and ragged counts. At 16 positions, time fell from 117.048 to 109.166 ms and peak RSS from 341,076 to 334,792 KiB. At 256 positions, time fell from 1,456.810 to 1,330.401 ms and RSS from 598,568 to 517,736 KiB. The integer rollout charge matched on all 1,088 edge and mixed cases, with median time down from 110.703 to 5.264 ms. The paired bootstrap was bit-identical on 480 items × 3 seeds over 10,000 draws (494.537 to 480.100 ms). The timings cover only the CPU diagnostics. Training throughput, CUDA behavior and official scores weren't measured here.

The step-four integration check used a temporary synthetic cache and two real CPU updates per stage. It started SFT from an explicit pretraining checkpoint, checked the inherited AdamW step and exact ledger, reconciled emitted and consumed tensors, and reloaded the SFT weights through the fixed engine. The separate pretraining check distinguished resume from `--init-from`: the head optimizer step advanced from one to two on resume and restarted at one on the fork. A changed batch layout was rejected.

C0–C11 passed `scripts.check_flops` at their configured widths and vocabulary with a 16-token CPU sequence. The short C10 check does not exercise its 256-token window boundary; a separate test checks that edge in ordinary and ragged SDPA decoding. On the small C0 fixture, model tensors, RoPE buffers and logits matched the pinned starter exactly.

The follow-up exercised real tiny CPU PT→warm SFT chains for both loop topologies and an AdamW PT→fresh SFT chain. C9–C11 also completed one synthetic BF16 forward/backward with ordinary and unequal-length ragged cached decode at context 1,024 on an RTX 4070 Ti using PyTorch SDPA; the maximum cache logit difference was 0.000489. Earlier checks covered C3–C7 at the same geometry. These runs check correctness, not throughput, C10's FA3 training admission, A100 release performance or downstream scores.
