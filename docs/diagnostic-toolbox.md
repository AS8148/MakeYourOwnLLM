# Diagnostic toolbox

Use D01–D07 to answer the decisions in the [experiment plan](experiment-plan.md). Run the commands from the repository root with the project's installed Python environment. Start with D01, D02 and D04 on a bounded case, add D03 to the first controlled pilot, and use the frozen development panel for D05. D06 is optional; D07 is for the selected lineage.

The [course handout](../project_description_BuildYourOwnLLM.pdf) (§§2–5, 7–8 and Appendix C) and the released scorer govern: only the submitted weight lineage is charged against `3e18` training FLOPs; report exploration and declare data-selection FLOPs separately. Fixed tokenizer, data builder/catalog and task formatting, optimizer implementations, RL, solver, generation and evaluation are not instrumentation extension points. Run the official tools unmodified; additional observations come from existing outputs, permitted pretraining/SFT loop boundaries, or isolated diagnostic invocations of the original APIs. Do not score a patched solver, train on the released suite, or use a diagnostic trace as a new training source.

| ID | Decision | Inputs → evidence |
|---|---|---|
| [D01](#d01-compute-and-architecture-parity) | Does the architecture fit the budget and actually run through the fixed stack? | Resolved model/phase shapes, steps, ledger and bounded operator counts → `compute.json` |
| [D02](#d02-data-and-token-exposure) | Did each comparison deliver the intended training signal and does it fit greedy output limits? | Sealed inputs, mixture, packing layout, actual update horizon, rendering and masks → `exposure.json` |
| [D03](#d03-stability-and-systems-telemetry) | Is the run stable, and what limits feasible wall time? | Existing training logs plus sampled reductions/timers → `metrics.jsonl`, optional short trace |
| [D04](#d04-replay-resume-and-validation) | Can a result be reproduced, compared, or safely continued? | Checkpoint/shards, tensor-stream IDs, fixed validation inputs → `replay.json` and validation points |
| [D05](#d05-greedy-evaluation-and-uncertainty) | What changed the official score, and how strong is the evidence? | Official output rows plus optional generation/scorer observations → paired comparisons and failure counts |
| [D06](#d06-fixed-rl-probes) | Is fixed RL providing useful training signal for this parent and token budget? | Fixed RL logs, ledger and bounded read-only group observations → `rl_probe.json` |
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

`runtime` can also provision a graph with `--config CONFIG.json` (all resolved `GPTConfig` fields); use `--tokenizer-dir` if that graph needs rendering and generation checks. The checkpoint form uses the fixed loader and cache tokenizer. It checks bounded train forward/backward, prefill, cached decode, causal/window behavior and, where a tokenizer is available, greedy engine behavior. It does not take an optimizer step or certify the target GPU kernel, production context, ragged batch size or throughput. An unsupported no-cache one-token path or cross-chunk smear path is not an engine failure. The dense math counter can include masked attention pairs; explain the difference rather than changing the ledger estimate.

For PT/SFT charges use actual global sequences, actual stage context and completed loop boundaries, including forward/backward work on scaler skips. Check strict reload and the selected path on the planned runtime before buying a long rung. A candidate needs its own resolved graph and check; a stock graph at the same depth cannot validate it. See the [model cost derivation](architecture-candidates.md#cost-model-and-feasibility-gates) and the [plan's stage reserves](experiment-plan.md#2-price-the-actual-model-and-packed-layout). Leave `--fp8` off unless independently accounted for.

For a trained C6 depth gate, inspect `mid_depth_read` on the `mid_depth_gate` projection in the runtime counts. It reports normalized score RMS, coefficient RMS and the fraction with `|tanh(score)| ≥ 0.95`. A small coefficient or saturation can explain why a trained gate warrants another diagnostic. Neither establishes a score effect or an eligibility rule.

The optional `loop-probe` uses a loaded graph's explicit `diagnostic_loop_logits(tokens, *, passes)` extension:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/loop.json" \
  loop-probe --model "$MODEL_ID" --examples "$FROZEN_TOKEN_EXAMPLES" --device cpu
```

Supply a frozen JSON array of `{id, tokens, mask}` objects with a binary mask aligned to the token sequence. Both arms use the same prefix and shifted targets. The receipt pins the model, metadata and examples, checks two-pass logits against ordinary forward, and reports NLL and both directions of top-1 flips. On C5, each visit records its logical slot, projection owner, output RMS and RMS change from the incoming residual; the two-pass result also reports RMS change across the second cycle. Skipping those visits changes the state feeding the mid-stack backout, so this comparison does not isolate the repeated projections. Use it to diagnose teacher-forced behavior, not to predict the official score.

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

At matched stage FLOPs, compare both realized endpoints and the shared prefix. Retain digests from batch 1 and include the shorter endpoint as `--milestone` in the longer trace. The [exposure decision](experiment-plan.md#data-at-each-horizon) depends on changes in source and repeats beyond the expected extra positions.

```bash
python -m scripts.diagnostics --run-id "$COMPARISON" --output "$EVIDENCE/exposure-match.json" \
  exposure-match --left "$LEFT_EXPOSURE" --right "$RIGHT_EXPOSURE" \
  --left-checkpoint-meta "$LEFT_META" --right-checkpoint-meta "$RIGHT_META" \
  --left-consumed-receipt "$LEFT_RANK0" --right-consumed-receipt "$RIGHT_RANK0"
```

Repeat each consumed-receipt flag for all ranks. If stage charges are not identical, use a preregistered `--flop-relative-tolerance`. Unmatched layouts cannot certify a common tensor prefix; emitted-only endpoints remain partial. These counts do not establish score effects or generation fit. Check actual response lengths and cap/terminal evidence separately in D05.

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

Add `--consumed-receipts "$EVIDENCE/consumed" --diagnostics-run-id "$RUN" --consumed-max-steps N` to PT/SFT for a bounded capture. Set `N` to cover a planned save from launch or resume. Hashing is off without the option. Capture hashes tensors just before forward, closes an accumulation at the stock loop boundary and seals one file per rank only after a matching checkpoint save. A final save beyond the capture cap does not get a receipt. The emitted trace used for verification must carry the matching run ID, revision, input descriptor and layout.

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/replay.json" \
  replay --left "$REFERENCE_TRACE" --right "$RUN_TRACE" \
  --checkpoint-meta "$CHECKPOINT_META" --consumed-receipt "$RANK0_RECEIPT"
```

Repeat `--consumed-receipt` for every rank. With SFT accumulation one, a nominal cap of `N` can produce `N-1` completed loop steps because the terminal prefetch is not used. Compare against the saved step, not the requested cap. `replay` checks tensor/mask digests, checkpoint files and optimizer-shard roster; it does not compare optimizer state tensors or prove an exact next update. For a stock PT resume trace, pass `exposure-pt --resume-meta "$CHECKPOINT_META"` and compare with `replay --expect either` when checking for divergence. The stock cursor does not restore buffered/prefetched tokens or exact RNG/scaler state, so even matching sampled batches cannot prove exact continuation. Use `runtime` for loaded graph parity.

Validation is a separate check. [`evaluate_bpb`](../nanochat/loss_eval.py) divides loss on valid positive-byte targets by `ln(2)` times the bytes of those same targets. Record comparable validation inputs; changing the SFT mixture can change its native validation roster. `--val-every -1` prevents SFT from scoring released rows during training; it does not suppress terminal BPB. Keep the official audit panel separate from both BPB and training (D05).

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

Pin this receipt in the contrast's prerun manifest along with the split, revision, paired seeds and checkpoint IDs, stratum axis and group boundaries. Pass it to both `official-eval` launches with `--strata-prerun FILE --strata-prerun-sha256 SHA`, and set `strata_prerun` to `{manifest, manifest_sha256}` in the pairs manifest. The comparison reports common-item denominators, gains, losses and extraction or syntax transitions. Use the resulting item IDs for bounded `diagnose` replays. Hashes show the declared contrast was used for both launches; the declaration that it was chosen before seeing results is an attestation. Strata do not change the official macro or checkpoint eligibility.

Set `strata_prerun_sha256` on the candidate trial in the round manifest to use this evidence in `after-round`. If the candidate lost and you want to diagnose it, set `diagnose_checkpoint` to that candidate's ID. This changes the diagnostic focus, not the freeze.

The version-1 round manifest pins `source_revision`, the development `panel_sha256`, and the preregistered `trials` (checkpoint and reference IDs/hashes, run/comparison IDs, feasibility and hashed `evidence` slots). Attach `exposure_matches` and measured spending evidence where relevant; a loop slot also pins `examples` and `examples_sha256`. See the [manifest reader](../scripts/diagnostics/decision.py) for fields for optional evidence. `after-round` only reads receipts: it ranks eligible seed-42 checkpoints by exact development macro, breaks ties by charged FLOPs and checkpoint ID, and proposes a follow-up or reports what blocks one. It does not run training. For audit, use `official-eval --panel audit --suite "$PANELS/audit" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"` with the same launch options for each member of the selected pair; pin the freeze in the audit pairs manifest too. Do not reopen selection after audit.

To ask `after-round` whether a cheap pilot justifies further spending, name the cheap rungs, anchor and graph pair in `spending.ladder` (`cheap_rung_ids`, `anchor_rung_id`, `reference_candidate`, `candidate`). Each `spending.history` entry pins the rung's development `paired-eval` receipt plus the `endpoints` for each scored seed. In each `{seed, reference, candidate}` pair, pin the runner's `result.json` as `receipt`/`receipt_sha256` and its `attempt.json` as `attempt`/`attempt_sha256`. The result identifies what completed; the attempt gives the resolved controls and schedule.

The tool checks that the same controls and independently scheduled endpoints support the comparison. A missing rung, unresolved tie, or reversed direction cannot justify spending on the cheap signal. Agreement on observed development outcomes is evidence for this contrast, not proof that it will hold at a greater budget. Calibration changes the spending recommendation, not checkpoint selection.

When native rows do not explain a development regression, request bounded diagnosis of selected failed IDs:

```bash
python -m scripts.diagnostics --run-id "$DIAGNOSIS_RUN" --output "$EVIDENCE/diagnosis.json" \
  diagnose --suite "$PANELS/development" --trace-dir "$EVIDENCE/item-traces" \
  --target "$LAUNCH_RECEIPT" "$LAUNCH_SHA256" "$FAILED_ITEM_ID"
```

Repeat `--target` for up to eight items. The default inspects archived output and uses fixed extraction and math scoring; it can check code syntax without executing submissions. For native generation replay, use `--replay --isolated-offline` only inside a disposable, network-disabled environment with no secrets or writable host mounts. The flag attests to isolation; it does not provide it. Replay is bounded to matching single-rank official batches.

An exact whole-batch output and meter match supports formatting, cap and syntax findings even without code scoring. If a companion item drifts, the affected batch is inconclusive; evidence from matching batches remains usable. `--execute-code` separately permits the fixed executor for selected code. Attribute runtime or test failures only when the original scorer replay matches. Pass the index to `paired-eval --diagnosis` and keep official correctness unchanged.

## D06 Fixed RL probes

Compare the selected SFT parent with the optional RL child using D05. Sampled reward is not the greedy score: GSM8K uses parsed reward, while TinyGSM and MBPP use the fixed runnable reference or training-prompt tests. See the [RL allocation plan](experiment-plan.md#fixed-optional-rl) for the no-RL control and conservative prompt bounds. Bounds need the minimum and maximum length across **all** built rows in each active source before checkability filtering; a replay sample cannot provide them.

```bash
python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-probe.json" \
  rl-probe --log "$RL_LOG" --metadata "$RL_META"
```

`rl-probe` analyzes saved inputs without starting generation, executing code or launching RL. Stdout rounds reward, cumulative debit and elapsed time; checkpoint metadata adds exact endpoint totals, not per-step credit. Optional `--observations OBSERVATIONS.json` imports up to 32 sampled steps. A `frozen_replay` describes only the sampled groups; `trajectory` requires a complete prefix from step 1 with every fixed group on every rank, plus budget and initial group LRs. Both modes provide world size, special IDs, rank/source/problem IDs, prompt/completion token IDs, reward bits and engine decode columns. The [probe reader](../scripts/diagnostics/probes.py) defines the version-1 format. Timings or costs not captured or reconstructible from these inputs remain unknown.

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

## D07 Packaging and reporting

Follow the [sealed build order](../README.md#focused-math-and-python-corpus) and [final execution plan](experiment-plan.md#5-final-spend-execution-and-evidence). Before packaging, capture the frozen checkpoint on the full released suite with the D05 `official-eval` command using `--panel full --suite data/val --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"`. The command checks the frozen weights and metadata hashes. If the plan's compliance fallback is needed, also supply `--compliance-failure "$COMPLIANCE_FAILURE" --compliance-failure-sha256 "$COMPLIANCE_FAILURE_SHA256"`. Use the accepted frozen checkpoint for the package:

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

All eight candidate shapes passed `scripts.check_flops` at their real widths and vocabulary with a 16-token CPU sequence. Materialized C0 tensors, RoPE buffers and logits matched the pinned starter exactly on a small fixture. C3–C7 also ran one synthetic BF16 forward/backward and cached decode at context 1,024 on an RTX 4070 Ti with PyTorch SDPA. Ordinary cache logit differences were at most 0.000489; the two grouped-KV arms also passed unequal-length ragged decode. These checks exercised the graphs and ledgers. They did not benchmark training or the A100 grading path, or score any model.
