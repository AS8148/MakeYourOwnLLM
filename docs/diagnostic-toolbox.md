# Diagnostic toolbox

Use D01–D07 to answer the decisions in the [experiment plan](experiment-plan.md). Run the commands from the repository root with the project's installed Python environment. Start with D01, D02 and D04 on a bounded case, add D03 to the first controlled pilot, and use the frozen development panel for D05. D06 is optional; D07 is for the selected lineage.

The [course handout](../project_description_BuildYourOwnLLM.pdf) (§§2–5, 7–8 and Appendix C) and the released scorer govern: only the submitted weight lineage is charged against `3e18` training FLOPs; report exploration and declare data-selection FLOPs separately. Fixed tokenizer, data builder/catalog and task formatting, optimizer implementations, RL, solver, generation and evaluation are not instrumentation extension points. Run the official tools unmodified; additional observations come from existing outputs, permitted pretraining/SFT loop boundaries, or isolated diagnostic invocations of the original APIs. Do not score a patched solver, train on the released suite, or use a diagnostic trace as a new training source.

| ID | Decision | Inputs → evidence |
|---|---|---|
| [D01](#d01-compute-and-architecture-parity) | Does the architecture fit the budget and actually run through the fixed stack? | Resolved model/phase shapes, steps, ledger and bounded operator counts → `compute.json` |
| [D02](#d02-data-and-token-exposure) | Did each comparison deliver the intended training signal and does it fit greedy output limits? | Sealed inputs, mixture, packing layout, actual update horizon, rendering and masks → `exposure.json` |
| [D03](#d03-stability-and-systems-telemetry) | Is the run stable, and what limits feasible wall time? | Existing training logs plus sampled reductions/timers → `metrics.jsonl`, optional short trace |
| [D04](#d04-replay-resume-and-validation) | Can a result be reproduced, compared, or safely continued? | Checkpoint/shards, tensor-stream IDs, fixed validation inputs → replay and per-domain checkpoint curves |
| [D05](#d05-greedy-evaluation-and-uncertainty) | What changed the official score, and how strong is the evidence? | Official rows plus optional archived traces → paired comparison, recurrence and Python failure diagnostics |
| [D06](#d06-fixed-rl-probes) | Does the parent show usable sampled credit, and can we account for a fixed RL run? | Frozen-pool receipt for admission; whole-run debit and ledger receipts for accounting |
| [D07](#d07-packaging-and-reporting) | Can the submitted model and claims be checked independently? | Pinned manifests, runner, package, ledger and official scores → release audit and report tables |

Run `python -m scripts.diagnostics --help` or `python -m scripts.diagnostics COMMAND --help` for current flags. Put `--run-id "$RUN" --output "$EVIDENCE/<new-file>.json"` before the subcommand; create the evidence directory first. Use a separate ID for each launch or comparison and pin each checkpoint as `stage:tag:step`. Preserve raw outputs and their SHA-256 digests. Read both `scope` and `status`: `ok` is a check within that scope, `partial` is incomplete evidence, and `not_observed` is not a zero or a pass. The examples are commands to run when their prerequisites are met, not records of completed training or evaluation.

## D01 Compute and architecture parity

Use [`scripts.plan_budget`](../scripts/plan_budget.py) for projections. Pass the same architecture flags to the trainer and checker. For example, this checks the C5 graph at its actual width and vocabulary, with a short CPU sequence:

```bash
python -m scripts.check_flops --depth 12 --aspect-ratio 64 --head-dim 128 \
  --window-pattern L --shared-depth --max-seq-len 16
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/runtime.json" \
  runtime --checkpoint "$MODEL_ID" --device cpu --length 16
```

For C9, replace `--shared-depth` with `--full-depth-cycle`; do not supply both. For either cycle, match the exact config and require the expected projection-owner map, one optimizer owner per tensor, and 12 attention calls with distinct logical KV slots. At production shape C0/C5/C9 have identical train, prefill and decode ledger charges despite different stored matrix counts. Verify both ordinary and ragged cached use after strict reload; a short CPU fixture does not qualify the GPU release path.

`runtime` can also provision a graph with `--config CONFIG.json` (all resolved `GPTConfig` fields); use `--tokenizer-dir` if that graph needs rendering and generation checks. The checkpoint form uses the fixed loader and cache tokenizer. It checks bounded train forward/backward, prefill, cached decode, causal/window behavior and, where a tokenizer is available, greedy engine behavior. It does not take an optimizer step or certify the target GPU kernel, production context, ragged batch size or throughput. An unsupported no-cache one-token path or cross-chunk smear path is not an engine failure. The dense math counter can include masked attention pairs; explain the difference rather than changing the ledger estimate.

For C10 use `--window-pattern SSSL` without either cycling flag and resolve the production context 1024; a 16-token checker cannot exercise the intended local boundary. For the checkpoint-bound receipt, run `python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/runtime.json" runtime --checkpoint "$MODEL_ID" --device cpu --length 259`. That bounded length straddles the native 256-left edge. Verify nine local and three full calls, final slot full, unchanged logical KV shape, and ordinary/ragged cached parity beyond the window. CPU math SDPA may count dense masked work; report its delta from the logical ledger, not a measured FLOP or time saving. Qualify native FA3 window execution independently at production shapes and measure real training, prefill and decode on the selected backends. The bounded CPU receipt does not establish GPU speed or feasibility. The protected engine keeps a 36 MiB raw BF16 slab per 1024-token row.

For native C10 launch qualification, put the rendered training plan's exact `.model_config` in a new JSON file and use the same visible hardware, BF16 and rank count as the planned training layout:

```bash
python -m scripts.experiment "$MANIFEST" > "$PLAN_JSON"
jq '.model_config' "$PLAN_JSON" > "$C10_CONFIG"
NANOCHAT_DTYPE=bfloat16 python -m scripts.diagnostics --run-id "$RUN" --output "$FA3_RECEIPT" \
  fa3-window --config "$C10_CONFIG" --world-size "$NPROC"
```

`fa3-window` is a bounded synthetic forward/backward and ordinary/ragged cache/window parity check at production geometry, not a training job, timing claim or A100 release check. Use a clean executable checkout and require `status: "ok"`. In a C10 `train`, `sft` or `rl` approval add `"fa3_window": {"path": "<receipt path>", "sha256": "<receipt digest>"}` with the path absolute or relative to the approval file. The runner checks the receipt's hash, scope, revision, model config and native checks before launch, then compares the observed CUDA BF16 FA3 hardware layout and loaded FA3 kernel digest before stage or data verification. Matching GPU models do not excuse a different loaded artifact. The digest is recorded separately from the layout. Other candidates and development evaluation do not use this approval field. The 259-token CPU receipt remains separate.

For C11 use `--laplacian-heads 3` on the unshared all-L graph. Check attention output and gradient against an explicit `V − PV` reference for those heads, stock behavior for the remaining heads and strict reload with ordinary/ragged KV parity. The matrix counter omits the 4,608 forward subtractions per position and their backward/traffic effects; report them separately. Identical ledger and cache shape do not certify equal runtime.

For PT/SFT charges use actual global sequences, actual stage context and completed loop boundaries, including forward/backward work on scaler skips. Check strict reload and the selected path on the planned runtime before buying a long rung. A candidate needs its own resolved graph and check; a stock graph at the same depth cannot validate it. See the [model cost derivation](architecture-candidates.md#cost-model-and-feasibility-gates) and the [plan's stage reserves](experiment-plan.md#2-price-the-actual-model-and-packed-layout). Leave `--fp8` off unless independently accounted for.

For a trained C6 depth gate, inspect `mid_depth_read` on the `mid_depth_gate` projection in the runtime counts. It reports normalized score RMS, coefficient RMS and the fraction with `|tanh(score)| ≥ 0.95`. A small coefficient or saturation can explain why a trained gate warrants another diagnostic. Neither establishes a score effect or an eligibility rule.

The optional `loop-probe` uses a loaded graph's explicit `diagnostic_loop_logits(tokens, *, passes)` extension:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/loop.json" \
  loop-probe --model "$MODEL_ID" --examples "$FROZEN_TOKEN_EXAMPLES" --device cpu
```

Supply a frozen JSON array of `{id, tokens, mask}` objects with a binary mask aligned to the token sequence. The one- and two-pass settings use the same prefix and shifted targets. The receipt pins the model, metadata and examples, checks two-pass logits against ordinary forward, and reports NLL and both directions of top-1 flips. For C5 and C9 each visit records its logical slot, projection owner, output RMS and RMS change from the incoming residual; the two-pass result also reports RMS change across the second cycle. Check 4 then 8 recurrent visit observations for C5 and 6 then 12 for C9. Omitting a pass also changes the path feeding the output (including the backout when its source is skipped), so this is not an isolated test of the tied weights. The one-pass setting is teacher-forced and diagnostic only, never the prefill or decoding path or evidence of official greedy gains.

## D02 Data and token exposure

Verify the [locked recipe](../README.md?plain=1#L456-L458) and [built payload](../README.md?plain=1#L489-L491) before interpreting a loader trace. Use the actual mixture and layout, including accumulation. For example, trace two loop steps with at most nine emitted microbatches per rank at accumulation four:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/pt-exposure.json" \
  exposure-pt --mixture configs/mixtures/focused.json \
  --seq-len 1024 --microbatch 2 --world-size 1 --accumulation 4 --horizon 2 --max-batches 9
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/sft-exposure.json" \
  exposure-sft --mixture "$SFT_MIXTURE" --num-iterations "$ACTUAL_SFT_CAP" \
  --seq-len 1024 --microbatch 2 --world-size 1 --accumulation 4 --horizon 2 --max-batches 9
```

These commands observe emitted stock CPU-loader tensors and reconcile the covered batches with the packing reconstruction. Mixture shares target **fetches**, not placed positions. PT reports packing, crop and repeat evidence; SFT separates padded, masked, supervised and positive-byte positions. Distinct counts summed across ranks are not globally unique originals. SFT `--num-iterations` mirrors the trainer (`-1` for uncapped by step count); `--horizon` and `--max-batches` bound observation, not the stock stop. Neither command proves that the trainer used the emitted batches. See D04 for capture.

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

## D03 Stability and systems telemetry

For existing stdout, use `telemetry --stage base_train --log FILE` or `--stage sft`. Native loss is an EMA of last-microbatch means, the reported LR is rounded, and successful/overflow updates are not known from those logs.

To capture a bounded window, add `--telemetry "$EVIDENCE/metrics.jsonl" --telemetry-start 11 --telemetry-steps 20` to the [planned PT or SFT pilot command](experiment-plan.md#5-final-spend-execution-and-evidence). Set `DIAGNOSTICS_SOURCE_REVISION` to the launch revision and `--run` to the recorded run name (or keep `dummy` if W&B is unwanted and retain the generated launch ID).

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/telemetry.json" \
  telemetry --metrics "$EVIDENCE/metrics.jsonl"
```

Indices are zero-based. The trainer writes a rank-zero stream with rank-aggregated target counts, loss sums and empty microbatches where the loss contract is known. It records attempted loop boundaries, completed optimizer calls, scaler skips, group LRs and decay, host timings, and CUDA event timings and memory on CUDA. After resume, completed calls are counted since launch; earlier successes are unknown. Optional `--telemetry-update-elements N` (1–4096) samples the rank-zero prefix of one tensor per optimizer group for unscaled pre-reduction gradients and parameter deltas. Optimizer calls alone do not establish parameter movement.

Distributed elapsed rates use the slowest rank. Do not add overlapping host and CUDA spans or treat optimizer time as isolated communication time. The first-eleven-step cutoff is only a timing stratum; check whether compilation has actually ended. Terminal validation and save timings appear only if the boundary is inside the window. Keep the observer off for baseline timing; recheck apparent spikes on a bounded window before changing the [optimizer recipe](experiment-plan.md#common-optimization-recipe-and-its-scope).

## D04 Replay, resume and validation

The [selection-bound runner manifests](experiment-plan.md#launch-manifests) arm the native PT/SFT observer at every resolved terminal step and pin the actual rank receipts in `result.json`. For direct native invocation, use `--consumed-receipts "$EVIDENCE/consumed" --diagnostics-run-id "$RUN" --consumed-max-steps N`. Hashing is off without capture; leave it off for timing-only jobs. Capture hashes tensors just before forward, closes an accumulation at the stock loop boundary and seals one file per rank only after a matching checkpoint save. A final save beyond the capture cap does not get a receipt. The emitted trace must carry the matching run ID, revision, input descriptor and layout.

On CUDA, capture queues X/Y copies before buffer reuse and fences once per accumulation before hashing the staged CPU tensors. The copies and CPU work still change runtime; do not use a captured run for baseline timing.

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/replay.json" \
  replay --left "$REFERENCE_TRACE" --right "$RUN_TRACE" \
  --checkpoint-meta "$CHECKPOINT_META" --consumed-receipt "$RANK0_RECEIPT"
```

Repeat `--consumed-receipt` for every rank. With SFT accumulation one, a nominal cap of `N` can produce `N-1` completed loop steps because the terminal prefetch is not used. Compare against the saved step, not the requested cap. `replay` checks tensor/mask digests, checkpoint files and optimizer-shard roster; it does not compare optimizer state tensors or prove an exact next update. For a stock PT resume trace, pass `exposure-pt --resume-meta "$CHECKPOINT_META"` and compare with `replay --expect either` when checking for divergence. The stock cursor does not restore buffered/prefetched tokens or exact RNG/scaler state, so even matching sampled batches cannot prove exact continuation. Use `runtime` for loaded graph parity.

For selection, use two fresh emitted traces at the endpoint and the actual checkpoint-bound consumed receipt from every rank. The D04 result must be `ok` with `comparison.result: "match"` and a complete fresh boundary from step 0. A correctly located divergence remains diagnostic evidence even if `--expect difference` or `either` returns `ok`; it cannot establish replay parity.

Validation is a separate check. [`evaluate_bpb`](../nanochat/loss_eval.py) divides loss on valid positive-byte targets by `ln(2)` times the bytes of those same targets. Record comparable validation inputs; changing the SFT mixture can change its native validation roster. `--val-every -1` prevents SFT from scoring released rows during training; it does not suppress terminal BPB. Keep the official audit panel separate from both BPB and training (D05).

### Frozen checkpoint curves

Before inspecting losses, pick the saved PT steps to compare and freeze a small common validation geometry. This reads the existing focused cache only: it verifies the active lock, mixture, tokenizer and byte map, recomputes the logical digests of declared validation parquet, and packs `val` through the stock single-rank loader. It never opens training files or `data/val`.

```bash
NANOCHAT_BASE_DIR="$CACHE" python -m scripts.diagnostics \
  --run-id "$PROBE" --output "$EVIDENCE/curve-freeze.json" \
  checkpoint-curve-freeze --batch-size 2 --sequence-length 1024 --batches 4
```

Put `schema_version: 1`, `freeze: {receipt, receipt_sha256}` and two labeled `arms` in `curve-inputs.json`. Resolve the freeze path relative to the registration file. Each arm is `{label, checkpoints}`; each entry in `checkpoints` has `run_id`, `tag`, `step`, `checkpoint_sha256`, `metadata_sha256`, and optionally the integer `nominal_cap_flops` for that schedule. Use the saved diagnostic run ID if present (the runner sets it for selection-bound jobs); otherwise use the native saved `run` value. Pins come from the exact `$CACHE/base_checkpoints/TAG/{model,meta}_STEP` files or the matching runner result. Use the same graph and seed within each arm. A runner that saves only its endpoint can contribute several separately scheduled rungs under the same arm label; their endpoint change is **not** a within-run learning curve. For that, use saved milestones from one registered schedule.

```bash
CURVE_PIN=$(sha256sum "$EVIDENCE/curve-inputs.json" | cut -d ' ' -f 1)
HF_HUB_OFFLINE=1 NANOCHAT_BASE_DIR="$CACHE" NANOCHAT_DTYPE="$PROBE_DTYPE" \
  python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/checkpoint-curve.json" \
  checkpoint-curve --manifest "$EVIDENCE/curve-inputs.json" --manifest-sha256 "$CURVE_PIN" \
  --device "$PROBE_DEVICE" --dtype "$PROBE_DTYPE"
```

For CPU/float32 on a GPU host, hide CUDA at launch. Use the same device, dtype and backend for all points. The command rebuilds the bounded frozen tensors once, checks their exact packed positions, and loads one checkpoint at a time. Read each domain’s requested versus active aliases, fetched epoch counters and positive-byte denominators: these batches need not cover every alias or independent document. BPB is `loss_sum_nats / (ln(2) × target_bytes)`; the loss count omits the same zero-byte targets. Zero bytes is an error.

`completed_flops` is the exact integer charge at the saved scratch-PT step; `scheduled_flops` is the rounded schedule’s charge if fully completed, not a claim that it was; `nominal_cap_flops` is the declared ceiling, not a coordinate. Equal completed charges give an exact pair and per-domain BPB deltas. Otherwise the receipt names the closest lower and upper **observed** points (either can be absent), with no interpolation or claim of matched compute. Inspect early-to-late domain changes even if there is no exact pair. These results do not adjudicate budget, set a launch cutoff, or rank submissions.

Use a single process and a freeze context of at least two tokens. Exact FLOP alignment does not establish a controlled comparison: each point records its resolved native seed (`null` means the stock default, 42), rank count, per-rank microbatch, global batch, training context, positions per update and accumulation. Exact pairs and early-to-late summaries list seed and packing differences; treat mismatches as descriptive only. Matching those fields does not certify identical consumed tensors or optimization schedules.

## D05 Greedy evaluation and uncertainty

Freeze the [planned split](experiment-plan.md#seeds-splits-and-promotion-rules) before scoring. Keep `data/val` intact for decontamination and final acceptance. Use a new partition directory; keep its audit child out of development jobs.

```bash
python -m scripts.diagnostics --run-id "$SPLIT_ID" partition --released data/val --write "$PANELS"
python -m scripts.diagnostics --run-id "$SPLIT_ID" partition --released data/val --verify "$PANELS"
```

Capture the unchanged scorer and its input/output hashes in one launch. `MODEL_SHA256` is the predeclared SHA-256 of the selected checkpoint's `model_STEP.pt`. Use new output files outside the suite.

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/official-launch.json" \
  official-eval --model "$MODEL_ID" --expect-checkpoint-sha256 "$MODEL_SHA256" \
  --panel development --suite "$PANELS/development" --device-type "$EVAL_DEVICE" --world-size "$NPROC" \
  --summary "$EVIDENCE/official-summary.json" --rows "$EVIDENCE/official-rows.jsonl" \
  --stdout "$EVIDENCE/official.log" --execute --isolated-offline
```

`official-eval` requires `--execute --isolated-offline`. The evaluator runs generated programs for code items; the second flag attests to external isolation and does not supply it. The launcher pins checkpoint, metadata and inputs around the fixed [evaluator](../scripts/evaluate.py), and records the course revision and source hashes, editable GPT hash, and project revision. The scorer uses batch size 256, one greedy sample, a cap of 512 new tokens subject to context and allowance, calculator integration, fixed extraction and the released checks. Keep the runtime and layout identical across arms. Solver output is not raw completion text, and the meter is not completion length.

The experiment runner checks the planned scorer layout and input bytes before scoring. A direct launch can request the same checks by supplying all five flags together: `--expect-metadata-sha256`, `--expect-tokenizer-sha256`, `--expect-token-bytes-sha256`, `--expect-dtype` (for example, `torch.bfloat16`), and `--expect-backend` (`FA3` or `PyTorch SDPA`).

```bash
python -m scripts.diagnostics --run-id "$COMPARISON" --output "$EVIDENCE/paired.json" \
  paired-eval --manifest "$PANELS/manifest.json" --panel development --pairs "$PAIRS_JSON"
python -m scripts.diagnostics --run-id "$ROUND" --output "$EVIDENCE/round-result.json" \
  after-round --round "$ROUND_MANIFEST"
```

The version-1 pairs manifest declares `source_revision`, `panel_sha256`, `paired_seeds` and `pairs` ordered by seed. Each `reference`/`candidate` arm specifies `checkpoint_id`, `run_id`, `layout` (copy it from the launch receipt), and `suite_dir`, plus `checkpoint`, `summary` and `rows` paths with corresponding `*_sha256` pins. Set `launch` to `{receipt, receipt_sha256}` for the official launch. `paired-eval` checks exact keyed membership, reconciles counts, and reports subset wins/losses and stratified item uncertainty under the official macro. Training-seed spread is separate. A small interval or a small gap is not evidence of equivalence.

Use `item-strata` for predeclared contrasts within a development subset. It renders prompts with the pinned tokenizer and records their length; it can also join annotations by `(family, subset, id)`. Annotate operation count, carry, conditions or explicit constraint spans before scoring. Constraint distance measures characters from the end of an annotated span to the end of the released question. It is not a token position or an attention measurement. Unknown labels remain unknown. Hide CUDA devices for this renderer-only command so importing the fixed inference stack cannot probe GPU kernels.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/item-strata.json" \
  item-strata --released data/val --tokenizer "$TOKENIZER" --tokenizer-sha256 "$TOKENIZER_SHA256" \
  --annotations "$ANNOTATIONS" --annotations-sha256 "$ANNOTATIONS_SHA256"
```

Pin this receipt in each contrast's prerun manifest along with the split, revision, paired seeds and checkpoint IDs, stratum axis and group boundaries. Attach all registered contrasts that use an arm to its single `official-eval` launch with repeated `--strata-preruns FILE SHA` (runner `evaluate`: top-level `strata_preruns: [{"path":"FILE","sha256":"SHA"}, ...]`). For one contrast, the singular `--strata-prerun FILE --strata-prerun-sha256 SHA` form still works; do not mix forms. Each pairs manifest names its specific `strata_prerun: {manifest, manifest_sha256}`, which both archived launches must pin. Thus C5 and C9 can reuse their official rows for C5–C0, C9–C0 and C9–C5 without rescoring. Compare common-item denominators, gains, losses and extraction or syntax transitions. Pins confirm the declared contrast on both launches; choosing it before scores is an attestation. Strata do not change the official macro or eligibility.

Set `strata_prerun_sha256` on the candidate trial in the round manifest to use this evidence in `after-round`. If the candidate lost and you want to diagnose it, set `diagnose_checkpoint` to that candidate's ID. This changes the diagnostic focus, not the freeze.

The version-1 round manifest pins `source_revision`, development `panel_sha256`, and each trial's checkpoint/reference IDs and hashes, run/comparison IDs, feasibility and hashed `evidence` slots. Every scored trial must set `origin: {"receipt":"PATH/TO/result.json","receipt_sha256":"SHA"}` to its completed runner result. `after-round` checks the scored weights and metadata against that result, along with the run, revision, active lock, actual seed 42 and preregistered reference. A selection-bound solo launch carries no reference; do not attach one later. SFT and RL forks use their explicit runner reference. Other pairings may reuse official rows in independent `paired-eval` analyses, not as substituted selection references.

Attach `exposure_matches` and measured spending evidence where relevant; a loop slot also pins `examples` and `examples_sha256`. `after-round` only reads receipts: it ranks eligible checkpoints by exact development macro, ties by charged FLOPs and checkpoint ID, and reports what supports further spending. For audit, use `official-eval --panel audit --suite "$PANELS/audit" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"` with the same launch options for each member of the selected pair; pin the freeze in the audit pairs manifest too. Do not reopen selection after audit.

To ask `after-round` whether a cheap pilot justifies further spending, name the cheap rungs, anchor and graph pair in `spending.ladder` (`cheap_rung_ids`, `anchor_rung_id`, `reference_candidate`, `candidate`). Each `spending.history` entry pins the rung's development `paired-eval` receipt plus the `endpoints` for each scored seed. In each `{seed, reference, candidate}` pair, pin the runner's `result.json` as `receipt`/`receipt_sha256` and its `attempt.json` as `attempt`/`attempt_sha256`. The result identifies what completed; the attempt gives the resolved controls and schedule.

The ladder checks the charged schedule and the complete, fresh PT **and** SFT consumed receipts in each runner result for every scored seed; it compares exact rank-local tensor/mask digests over the common prefix. `exposure-match` can add diagnostic counts, but is not a substitute for those captures. After these checks, agreement of the seed-42 point estimates gives direction, not promotion. Compare the pinned D05 paired 95% item intervals at the last cheap rung and adjacent anchor: to support promotion, both lower bounds must exceed +1 macro point. A gap in the rung indices or a weak interval is reported as `directional_only`, with the calibration pair and its intervals. An unresolved tie or reversal, or missing exposure, does not support the cheap signal. Weak same-direction results can still warrant a priced, preregistered same-rung replicate where it adds evidence; an adjacent pair with both upper bounds below −1 point retains the stop-spending rule. These intervals are conditional on the scored seeds; calibration changes spending, not checkpoint selection.

When native rows do not explain a development regression, request bounded diagnosis of selected failed IDs:

```bash
python -m scripts.diagnostics --run-id "$DIAGNOSIS_RUN" --output "$EVIDENCE/diagnosis.json" \
  diagnose --suite "$PANELS/development" --trace-dir "$EVIDENCE/item-traces" \
  --target "$LAUNCH_RECEIPT" "$LAUNCH_SHA256" "$FAILED_ITEM_ID"
```

Repeat `--target` for up to eight items. The default inspects archived output and uses fixed extraction and math scoring; it can check code syntax without executing submissions. For native generation replay, use `--replay --isolated-offline` only inside a disposable, network-disabled environment with no secrets or writable host mounts. The flag attests to isolation; it does not provide it. Replay is bounded to matching single-rank official batches.

An exact whole-batch output and meter match supports formatting, cap and syntax findings even without code scoring. If a companion item drifts, the affected batch is inconclusive; evidence from matching batches remains usable. `--execute-code` separately permits the fixed executor for selected code. Attribute runtime or test failures only when the original scorer replay matches. Pass the index to `paired-eval --diagnosis` and keep official correctness unchanged.

### Competing explanations on the same development items

For C9 (full cycle), C5 (middle cycle) and C0 (dense), archive C9 as the candidate against both references on the same development seed. Preregister the same `item-strata` annotations and `contrast: {"subset":"math/arithmetic","axis":"operation_count","low_max":1,"high_min":3,"min_items":2}` in the two contrast manifests (example boundaries; set yours before scores). The two `paired-eval` receipts must share the exact archived C9 launch; no rerun is needed to create paired receipts from existing captures that already bound both manifests. Default to equal training charges. If the design accepts a small difference, preregister an identical top-level `max_relative_flop_gap` in both plans; the denominator is the largest of the three charges. A mismatch is not evidence for looping.

To test the second pass on those same items, first freeze up to 16 preregistered IDs in `refs.json`: `schema_version: 1`, development `panel_sha256`, `subset: "math/arithmetic"`, and `items` with each `id`. Attach an explicit `reference` only when supplying a prospective teacher-forced answer; if absent the helper uses an available nonempty string answer and otherwise reports the item unavailable. Do not derive references from model outputs.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.diagnostics --run-id "$PROBE" \
  --output "$EVIDENCE/hypothesis-examples.json" hypothesis-examples \
  --references "$REFS" --references-sha256 "$REFS_SHA256" \
  --tokenizer "$TOKENIZER" --tokenizer-sha256 "$TOKENIZER_SHA256" --examples "$LOOP_EXAMPLES"
# Pin LOOP_EXAMPLES_SHA256 as top-level loop_examples_sha256 in both prerun manifests.
# Once the matching C9 checkpoint exists:
python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/same-item-loop.json" \
  loop-probe --model "$C9_CHECKPOINT" --examples "$LOOP_EXAMPLES" --device "$PROBE_DEVICE"
```

Create a version-1 hypothesis manifest with `panel: "development"`, `panel_sha256`, `source_revision`, `seed`, and `full_vs_dense` / `full_vs_middle` slots of `{receipt, receipt_sha256}`. Add `training_origins` with keys `full`, `middle`, and `dense`. Each is `{receipt, receipt_sha256, attempt, attempt_sha256}`: pin the original fresh `train` runner's `result.json` and its `attempt.json`, not the evaluation runner's result. These bind the actual seed, exact C9/C5/C0 model config, checkpoint hashes, integer cumulative charges, and comparable paid PT or PT→SFT stages. Matching controls means the archived stage data, policy, updates and layout match, with the runner's shape-adjusted Muon decay checked separately; it does not certify identical consumed tensors or optimizer state. If native training evidence is missing, legacy, or mismatched, the report retains the exact greedy item comparisons but does not interpret them as a matched effect.

Optional `loop` pins the loop-probe `receipt`, frozen `examples` and `tokenizer` (each with its `_sha256`). Use `python_pair: {receipt, receipt_sha256}` to analyze another development pair, or supply just that slot for a Python-only analysis. Otherwise Python uses `full_vs_dense`. To include already captured typed diagnosis, attach its index to the selected `paired-eval --diagnosis`.

```bash
python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/hypotheses.json" \
  hypotheses --manifest "$HYPOTHESES" --manifest-sha256 "$HYPOTHESES_SHA256"
```

Read the high/low operation bins, denominators and keyed greedy flips for both controls beside the matched one-/two-pass answer loss. A better second-pass readout does not by itself show that full recurrence beats either trained control; missing or conflicting evidence leaves the explanation open. Python covers **reference correct → candidate wrong** items, separating observed generation cap, malformed output, verified test assertion or program exception, and unknown/other. Resource-labeled cases stay other unless the same trace observed an actual generation cap. Neither a long reported length nor a parseable program proves truncation or a behavior failure. These commands do not open the audit panel, rescore rows or run programs; keep their receipts separate from official ranking and spending decisions.

## D06 Fixed RL probes

Compare the selected SFT parent with the optional RL child using D05. Sampled reward is not the greedy score: GSM8K uses parsed reward, while TinyGSM and MBPP use the fixed runnable reference or training-prompt tests. See the [RL allocation plan](experiment-plan.md#fixed-optional-rl) for the no-RL control and conservative prompt bounds. Bounds need the minimum and maximum length across **all** built rows in each active source before checkability filtering; a replay sample cannot provide them.

### Before authorizing RL: frozen-pool credit

Use the exact proposed SFT parent and the prepared official pool in the pinned cache. Freeze the group budgets and prefix selection before sampling. Create a version-1 `POOL_LAUNCH` JSON with these fields:

| Fields | Required value |
| --- | --- |
| `schema_version`, `run_id`, `source_revision` | `1`, the command's run ID, exact clean project revision |
| `parent_checkpoint_id`, `parent_checkpoint_sha256`, `parent_metadata_sha256`, `tokenizer_sha256` | Exact `sft:tag:step`, model digest, metadata digest and `tokenizer.pkl` digest |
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

The capture uses the stock sampler and rewards on that bounded prefix and saves sampled IDs, rewards, masks/target fields and input pins without creating an optimizer, updating weights or modifying the trainer. Pin the launch and both receipts in the RL approval's evidence basis. For each proposed active domain, inspect the probe's `steps[].groups[]`: require at least one group with `reward_class: "mixed"` and `nonzero_credit_targets > 0`. The derived probe can be `partial` because policy work and timing were not observed; the group fields do not establish prevalence, positive-LR updates, parameter movement or greedy gain. An absent, failed or nonqualifying capture leaves that domain off. Review source-wide prompt bounds, post-debit LR and the occupied-time reserve separately.

### Reading saved probes and actual run accounting

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-probe.json" \
  rl-probe --log "$RL_LOG" --metadata "$RL_META"
```

`rl-probe` analyzes saved inputs without starting generation, executing code or launching RL. Stdout rounds reward, cumulative debit and elapsed time; checkpoint metadata adds exact endpoint totals, not per-step credit. `--observations OBSERVATIONS.json` accepts the `rl-freeze-pool` receipt directly as `frozen_replay`, or a `trajectory` file with a complete prefix from step 1, every fixed group on every rank, budget and initial group LRs. The [probe reader](../scripts/diagnostics/probes.py) defines the version-1 format. The two sources answer different questions; a prelaunch probe cannot verify how credit, minibatch masks or LR actually evolved in a later run.

The probe checks group centering and shifted masks. All-equal rewards carry no centered credit. Forced calculator output can still appear in returned tokens but is masked for policy loss; a synthetic assistant end is not observed EOS. Domain credit matters only on a positive-LR update, and LR decays using the combined debit **after** that update's rollouts. Overshoot can set the LR to zero before the other domain has finished. Even positive LR with nonzero credit does not prove parameter movement or transfer.

For an authorized RL run that may enter the submitted lineage, start with `rl-accounting-preflight`. A version-1 launch JSON pins `run_id`, `source_revision`, `parent_checkpoint_id`, `parent_checkpoint_sha256`, `parent_metadata_sha256`, `tokenizer_sha256`, `output_tag`, `world_size`, `budget` (`math`, `code`) and `data_fingerprints` for the active sources. The parent is explicit (`base:tag:step`, `sft:tag:step` or `rl:tag:step`). Use the fixed `scripts.prepare_data --rl` inputs, a fresh shared capture directory and a fresh output tag. Preflight reads parent metadata, renders the pinned built prompts and checks the model structure on the meta device. It reports compact per-source extrema and the conservative lineage FLOP bound, without loading weights, generating, running rewards or executing programs.

**`rl-accounting-capture` runs the unchanged `scripts.chat_rl`, including its code rewards.** It requires `--execute`, a pinned preflight receipt and `--isolated-offline`. The last flag is an operator attestation, not a sandbox or measurement. Run in a disposable environment with the network off, no host secrets or writable host mounts, and keep pinned inputs read-only throughout the run. Omit `stock_run` from the launch JSON or set it to `"dummy"`; W&B logging is disabled.

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-preflight.json" \
  rl-accounting-preflight --launch "$RL_LAUNCH"

# One rank. For multiple ranks, launch this module with torchrun as described below.
python -m scripts.diagnostics --run-id "$RL_RUN" \
  rl-accounting-capture --launch "$RL_LAUNCH" --capture-dir "$RL_CAPTURE" \
  --execute --isolated-offline --preflight "$EVIDENCE/rl-preflight.json" --preflight-sha256 "$RL_PREFLIGHT_SHA256"

# Only after every rank exits successfully:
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

Follow the [sealed build order](../README.md#focused-math-and-python-corpus) and [final execution plan](experiment-plan.md#5-final-spend-execution-and-evidence). Before packaging, capture the frozen checkpoint on the full released suite with the D05 `official-eval` command using `--panel full --suite data/val --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"`. The command checks the frozen weights and metadata hashes.

To use the preregistered compliance fallback, pass `--compliance-failure "$COMPLIANCE_FAILURE" --compliance-failure-sha256 "$COMPLIANCE_FAILURE_SHA256"`. The receipt must bind the frozen winner's exact weights and metadata and have scope `verified_pinned_release_compliance_violation`. Missing or malformed evidence and older ambiguous failure receipts do not qualify. Package the accepted frozen checkpoint:

```bash
python -m scripts.make_submission --model "$FROZEN_MODEL" --runner "$FROZEN_RUNNER" \
  --data-card "$CARD_INPUT" --out "$PACKAGE"
```

The package must contain one policy checkpoint, matching metadata and tokenizer, the runner, manifests and completed data card. Reproduce the frozen lineage from a fresh cache with the recorded rank layout; a copied checkpoint is not fresh-run evidence. Independently capture the packaged result offline using the same full-panel and freeze flags, replacing `--model` with `--submission "$PACKAGE" --checkpoint-id "$FROZEN_MODEL"`. For grading-path qualification use `--device-type cuda --world-size 1` on the specified A100.

```bash
python -m scripts.diagnostics --run-id "$RELEASE" --output "$EVIDENCE/release-audit.json" \
  release-audit --package "$PACKAGE" --manifest "$RELEASE_MANIFEST" \
  --seal configs/data/focused.lock.json --released data/val
```

The version-1 release manifest pins file hashes, selected checkpoint, revision, full panel and development freeze. Supply stage metadata, independent charge checks and the selected and packaged official launch receipts; name the parity rule (`exact_official_rows` or `exact_item_outcomes`). For RL, pin the D06 stream in `rl_accounting: {manifest, manifest_sha256}`. `release-audit` checks artifacts and reconciles the ledger. It does not run the runner or evaluator, enforce isolation, or measure A100 runtime.

Fresh semantic replay and fresh score parity are separate. To score fresh weights with new metadata, resolve the frozen checkpoint ID in the fresh cache, but keep the **original** development freeze unchanged. Use the preregistered release manifest that pins the tagged runner, fresh stage files and training inputs, and original evaluation. Omit `fresh_reproduction.evaluation` until after capture.

```bash
python -m scripts.diagnostics --run-id "$FRESH_EVAL_RUN" --output "$EVIDENCE/fresh-launch.json" \
  official-eval --panel full --suite data/val --model "$FROZEN_MODEL" \
  --expect-checkpoint-sha256 "$FRESH_MODEL_SHA256" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" \
  --reproduction-manifest "$PREREGISTERED_RELEASE" --reproduction-manifest-sha256 "$REPRODUCTION_SHA256" \
  --reproduction-package "$ORIGINAL_PACKAGE" --device-type "$EVAL_DEVICE" --world-size "$NPROC" \
  --summary "$EVIDENCE/fresh-summary.json" --rows "$EVIDENCE/fresh-rows.jsonl" \
  --stdout "$EVIDENCE/fresh.log" --execute --isolated-offline
```

The reproduction launch checks lineage, training inputs and the original evaluation layout before scoring. It does not authorize an audit or a fallback; `--reproduction-seal PATH` defaults to `configs/data/focused.lock.json`. Preserve the preregistered manifest. In the final audit manifest, set `fresh_reproduction.evaluation` to the fresh checkpoint hash, layout and suite path, with pinned summary, rows and launch receipt. Without that evidence, fresh score parity is unobserved. Missing charge verification, reproduction, occupied wall time or public A100 qualification makes the audit partial. Local runs do not establish [grading-path qualification](../README.md#45-what-the-graders-run), and hidden accuracy and runtime remain unobserved.

In the report, separate training lineage FLOPs, declared `C_data` and exploration costs. Count shared prefixes once and show failed runs. Keep development, untouched audit and full-package results labeled separately.

## Implementation checks

Bounded single-thread CPU comparisons in the existing `.venv` preserved exact ordinary and ragged cache parity checks and ragged counts. At 16 positions, elapsed time went from 117.048 to 109.166 ms and peak RSS from 341,076 to 334,792 KiB; at 256 positions, from 1,456.810 to 1,330.401 ms and from 598,568 to 517,736 KiB. Integer rollout charge matched exactly on 1,088 edge and mixed cases (median 110.703 to 5.264 ms). The paired bootstrap was bit-identical on 480 items × 3 seeds over 10,000 draws (494.537 to 480.100 ms). These measurements cover the diagnostic implementations only. They do not measure training throughput, CUDA behavior or official scores.

The step-four integration check used a temporary synthetic cache and two real CPU updates per stage. It started SFT from an explicit pretraining checkpoint, checked the inherited AdamW step and exact ledger, reconciled emitted and consumed tensors, and reloaded the SFT weights through the fixed engine. The separate pretraining check distinguished resume from `--init-from`: the head optimizer step advanced from one to two on resume and restarted at one on the fork. A changed batch layout was rejected.

C0–C11 passed `scripts.check_flops` at their configured widths and vocabulary with a 16-token CPU sequence. The short C10 check does not exercise its 256-token window boundary; a separate test checks that edge in ordinary and ragged SDPA decoding. On the small C0 fixture, model tensors, RoPE buffers and logits matched the pinned starter exactly.

The follow-up exercised real tiny CPU PT→warm SFT chains for both loop topologies and an AdamW PT→fresh SFT chain. C9–C11 also completed one synthetic BF16 forward/backward with ordinary and unequal-length ragged cached decode at context 1,024 on an RTX 4070 Ti using PyTorch SDPA; the maximum cache logit difference was 0.000489. Earlier checks covered C3–C7 at the same geometry. These runs check correctness, not throughput, C10's FA3 training admission, A100 release performance or downstream scores.
