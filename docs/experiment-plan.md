# Experiment plan

The first Step 5 [arena round](#architecture-arena) compares all 12 candidates, C0–C11, using smaller models and restricted training data. Later rounds compare every candidate still in contention. Each goes through pretraining, warm SFT and both fixed RL domains. Use the arena results to choose what to confirm at the intended scale, then train the selected model. Match paid positions for mechanism tests and use equal FLOPs for compute allocation. Greedy math and code scores decide; language-model loss helps explain them.

The [architecture shortlist](architecture-candidates.md#candidate-shortlist) defines C0–C11 and discusses the [2026 open-weight evidence](architecture-candidates.md#2026-open-weight-architecture-evidence). For the checks used here, see D01–D07 in the [diagnostic toolbox](diagnostic-toolbox.md).

## 1. Freeze what is not being studied

Train from scratch on permitted catalog inputs. Keep the catalog, tokenizer, official inference and evaluation, optimizer implementations and RL pipeline fixed under the [course handout](../project_description_BuildYourOwnLLM.pdf) and [starter README, §8](../README.md#8-rules-on-data-models-and-evaluation). Plan within the `3e18` lineage FLOP cap. The 5% noise tolerance doesn't add to the budget. The one-model package must complete fixed greedy evaluation offline on a single A100 in two hours.

Only explicit course requirements are fixed. Starter defaults, candidate internals, permitted data choices, training and post-training settings, and the experiment sequence can all change. Holding a setting fixed for a matched comparison makes it a control for that comparison; later rounds can revisit it.

Agents should revise this plan when trying it exposes a flaw or shows a better way to run the experiments. They can change the hypotheses, measurements, tooling or order of work rather than follow a procedure that no longer serves the comparison. Course requirements still apply.

Use four FineWeb, 64 FineMath-4+ and 10 CodeParrot-clean shards for the [focused mixture](../configs/mixtures/focused.json). It targets about 59.6/20.5/19.9% by fetched tokens; measure delivered positions separately. Keep the fixed tokenizer and token-byte map. When selectors change, build the changed aliases in a separate cache and verify the outputs before rendering a new plan. Do not use the old lock to validate a changed build.

Our control, C0, uses the unchanged d12 graph with focused pretraining and V9 SFT, under the layout and schedule below. The 8.87% in handout Table 2 came from released validation after FineWeb-only pretraining. A fresh run of [`runs/baseline.sh`](../runs/baseline.sh) would need its own row with the resolved recipe. To isolate the pretraining mixture, hold the C0 graph, delivered positions, schedule, V9 SFT and evaluator fixed. Neither the historical score nor the stock recipe supplies a C0 or hidden-suite result.

Report the checkpoint's lineage FLOPs, all executed exploration FLOPs, declared `C_data` and hardware time separately. Include the ledger and underlying counts, plus time for training, compilation, packing, validation, RL rewards, waiting and rebuild as applicable. A prefix checkpoint is charged only for the work that produced it. Later unused updates belong in exploration.

The four-shard **tokenizer input** is course-fixed; using four FineWeb shards for **PT** is our control. Catalog prefix sizes, focused routing and weights, seeds and loss probes are study choices. PT uses ordered per-shard shuffles rather than a global shuffle; the stock builder's source-local dedup is not global or semantic. V9 weights repeat copies and take fixed physical prefixes, not newly sampled subsets. Fetch weights and nominal rosters are therefore not delivered exposure. See [D02](diagnostic-toolbox.md#d02-data-and-token-exposure) for the checks that tie these settings to positions.

Historical stock d12 used 2,520 PT updates at microbatch 32, then about 85 SFT updates at the inherited global batch. The reported A100 times were about 99 minutes PT, three minutes SFT and one minute released scoring. Time the focused microbatch-2 and V9/127 layouts separately.

### First checks before extra training

1. Freeze suitable D04 loss inputs and their limits before inspecting curves; keep D05 independent. A native validation curve remains useful for diagnosing a fixed recipe even when it is not a clean holdout.
2. Qualify the one-rank layout at the proposed arena batch and context. If memory permits, compare microbatch `2` versus `4` without changing global batch or context. Compare concatenated paid rows by update and recheck SFT masks: SFT averages masked microbatch means, so regrouping can change the objective. Change the common layout only if observer-off timing or memory warrants it.
3. Keep context `1024` as the control. The [bounded D02 replay](diagnostic-toolbox.md#bounded-pt-context-replay) found fewer crops and more complete worked math and broad code at `2048`, but fewer complete Web originals and different source shares. The [optional C0 context pair](#optional-c0-context-pair) tests whether those tradeoffs improve greedy scores at the same planned lineage budget. Qualify and price the pair before committing training time.
4. Qualify fixed RL geometry and price both domains for each arena candidate before its RL launch. Use the [matched SFT state, LR or coverage tests](#supervised-fine-tuning) when results point to one of those interventions.

The focused manifest sets batch and context explicitly. Fresh PT otherwise defaults to microbatch 32 and auto global batch, which picks 512/512/256 sequences for C0/C1/C2 at context 1024. Native SFT normally inherits the parent's batch and context. Changing the global PT batch changes batch-scaled LR and decay, the number of updates at a fixed cap, and the schedule.

## 2. Price the actual model and packed layout

Use [D01 compute and parity](diagnostic-toolbox.md#d01-compute-and-architecture-parity) on the intended backend. Read charges from [`GPT.estimate_flops`, `num_matmul_params`, `estimate_prefill_flops` and `estimate_decode_flops`](../nanochat/gpt.py). With width `d`, executed depth `n`, head width `h` and KV width `k = h × n_kv_heads`, the two matched-matrix FFNs give `N = n(2d² + 2dk + 8d²) + 32768d + ceil(n/2) × 12 × n_kv_heads + 24`; add `d` for C6's depth-read gate. Count reused matrices on every visit. Embedding and value lookups take memory but do not add matmuls. Charge `F = 6N + 12d Σ_l min(T_model, W_l)` FLOPs per training position and check training, prefill and decode separately.

Here `W_l` counts the maximum retained keys including the current token. C10's nine local slots have `W_l=257` for native left radius 256; the other three are full. This is a maximum-width training charge, not the causal average or physical kernel work.

Run [`check_flops.py`](../scripts/check_flops.py) on each selected graph. Use a short context for the CPU reference: at 1,024, math SDPA can count enough masked pairs to put measured prefill outside the 5% tolerance. Report that difference separately; do not inflate the causal ledger to match it. C10 additionally needs proof of the intended local windows on the actual native backend; a short CPU run does not exercise those boundaries. Verify production context, ordinary and ragged decoding, and backend memory separately. BF16 all-L remains the primary study layout.

If evaluation memory could change whether you fund a long rung, use the optional [D01 feasibility probe](diagnostic-toolbox.md#prospective-a100-feasibility-optional-before-freeze) when the target hardware is available. Use the exact graph and declare a mixed-length, 256-row batch. A typed allocator OOM on the intended A100 layout establishes a failure for that geometry and occupancy. Without those conditions, fit remains unknown. Use the phase times for this bounded batch only. The post-freeze public acceptance check still applies.

### Target-scale reference prices

The table prices the original 128-wide-head graphs at context 1,024 and 524,288 positions per update. Use it for target-scale confirmations and final training estimates. For a PT cap `C`, buy `floor(C/(positions_per_update × F))` whole updates and record the remainder. The entries are ledger projections, not throughput measurements or backend admission.

| ID | Depth × width; Q:KV heads; FFN | `F` / target | `2.5e17` | `5.0e17` | `1.10e18` | `1.80e18` | `2.70e18` |
|---|---|---:|---:|---:|---:|---:|---:|
| [C0](architecture-candidates.md#c0) | 12 × 768; 6:6; ReLU² 3072 | 773,851,824 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |
| [C1](architecture-candidates.md#c1) | 16 × 640; 5:5; ReLU² 2560 | 723,520,464 | 659 / 0.346 | 1,318 / 0.691 | 2,899 / 1.520 | 4,745 / 2.488 | 7,117 / 3.731 |
| [C2](architecture-candidates.md#c2) | 8 × 896; 7:7; ReLU² 3584 | 726,665,328 | 656 / 0.344 | 1,312 / 0.688 | 2,887 / 1.514 | 4,724 / 2.477 | 7,086 / 3.715 |
| [C3](architecture-candidates.md#c3) | 12 × 768; 6:2; ReLU² 3072 | 717,226,992 | 664 / 0.348 | 1,329 / 0.697 | 2,925 / 1.534 | 4,786 / 2.509 | 7,180 / 3.764 |
| [C4](architecture-candidates.md#c4) | 12 × 768; 6:6; SwiGLU 2048 | 773,851,824 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |
| [C5](architecture-candidates.md#c5), conditional | 12 visits × 768; 6:6; 2 + (4 tied × 2) + 2, ReLU² 3072 | 773,851,824 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |
| [C6](architecture-candidates.md#c6), conditional | 12 × 768; 6:6; ReLU² 3072; one depth-read gate | 773,856,432 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |
| [C7](architecture-candidates.md#c7), conditional | 12 × 768; 6:2; SwiGLU 2048 | 717,226,992 | 664 / 0.348 | 1,329 / 0.697 | 2,925 / 1.534 | 4,786 / 2.509 | 7,180 / 3.764 |
| [C8](architecture-candidates.md#c8) | 10 × 640; 5:5; ReLU² 2560 | 499,386,264 | — | — | 4,201 / 2.203 | — | — |
| [C9](architecture-candidates.md#c9), conditional | 12 visits × 768; 6:6; 6 projection sets × 2, ReLU² 3072 | 773,851,824 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |
| [C10](architecture-candidates.md#c10), backend-gated | 12 × 768; 6:6; ReLU² 3072; SSSL | 710,233,776 | 671 / 0.352 | 1,342 / 0.704 | 2,954 / 1.549 | 4,833 / 2.534 | 7,250 / 3.801 |
| [C11](architecture-candidates.md#c11) | 12 × 768; 6:6; ReLU² 3072; 3 Laplacian heads/layer | 773,851,824 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |

Compare the deeper, narrower C1 (`--depth 16 --aspect-ratio 40`) with the shallower, wider C2 (`--depth 8 --aspect-ratio 112`): their `F` values differ by about 0.43%, and the entire starter-graph shape changes. C0 and C4 match exposure and matmul FLOPs; C4 replaces the FFN and changes the input matrix geometry that Muon uses for its shape correction. At equal FLOPs, C3 changes K/V projections, value embeddings, gates and the number of training positions. If the scores move materially in either direction or profiling identifies a KV bottleneck, consider the [matched-position C3 comparison](#matched-position-mechanism-studies). Measure latency and peak memory separately from the stored KV width.

The target-scale depth-sharing study compares [C5](architecture-candidates.md#c5) and [C9](architecture-candidates.md#c9) with C0 through SFT. They store 81,789,384 and 67,633,608 distinct matrix weights, respectively, versus C0's 110,100,936 (total stored parameters: 257,950,178 and 243,794,402 versus 286,261,730). All three execute 110,100,936 matrix weight uses per token and allocate twelve logical KV slots.

For C0, `N=110,100,936`, of which 24 smear weights are not included in the script's scaling denominator (block weights + head). The stock 2,520-update schedule gives 1,321,205,760 packed targets and `1.022417487255306240e18` model-estimated FLOPs, the reference horizon for focused length replay. At C0 `1.10e18`, `1.80e18`, `2.70e18`, targets/scaling parameter are respectively 12.91, 21.12, 31.69 (for C1: 15.26, 24.97, 37.46; C2: 14.22, 23.27, 34.91). Report both the scaling denominator and total resident parameters. Nanochat's nominal 12 tokens per scaling parameter sets starter tuning heuristics.

### Anchor-only allocation probe

If the arena results warrant confirming C8 at target scale, compare it with C0 at the same PT cap. Start both from scratch, cool each schedule independently, and match the tokenizer, mixture and V9 SFT exposure. C8 gets more PT positions at that cap. Skip this confirmation if the pair and release reserve do not fit.

| Arm | PT updates | Packed PT targets | Realized PT FLOPs | Cap remainder | PT + 127-update V9 FLOPs if replay agrees |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0 | 2,711 | 1,421,344,768 | 1,099,910,241,249,656,832 | 89,758,750,343,168 | 1,103,130,653,473,898,496 |
| C8 | 4,201 | 2,202,533,888 | 1,099,915,169,661,714,432 | 84,830,338,285,568 | 1,101,993,383,577,255,936 |

Before the CodeParrot conflict correction, a length replay at one rank, two rows per microbatch and context 1024 reached both anchor endpoints. Packed targets stayed near 75.6% Web and 17.0% math; Python went from 7.4% to 7.3%. From C0 to C8, distinct whole documents increased from 69,661 to 108,056 in broad FineMath and from 10,171 to 15,449 in broad CodeParrot. Neither broad alias repeated a fetch.

The counts stayed at 7,077 for worked FineMath, 26,182 for context FineMath, 67 for CodeParrot examples and 14,206 for CodeParrot context/logic. These aliases saw more repeats: worked FineMath rose from 2,432 to 22,400 repeat fetches. C8 asks whether reaching more broad data and repeating more curated examples is worth giving up d12 capacity. Replay both anchors on the corrected input before using the counts there.

Use [D02](diagnostic-toolbox.md#d02-data-and-token-exposure) to check the common tensor prefix on the current inputs and account for the **781,189,120-position** tail by source, including crops and repeats. Verify that V9 packing and masks match before comparing development scores by subset.

### Matched-position mechanism studies

The prices and manifests below are target-scale reference comparisons. Apply the same hypotheses in the [architecture arena](#architecture-arena) at its smaller graph and replay-qualified exposure first; select only the comparisons that need confirmation.

**C0/C5/C9 depth sharing.** Start with the `2.5e17` PT rung on seed 42 if all three arms and the release reserve fit. Use the [C0 manifest](../configs/plans/step4-c0.json) layout for the concrete plan: one BF16 CUDA rank with PyTorch SDPA, two sequences per microbatch, global PT/SFT batches 512/32, context 1024, all-L and fixed vocabulary. Render and admit that layout before launching. If it is infeasible, reprice and freeze a new layout for the entire trio and replay SFT exposure before proceeding; do not change a single arm's microbatch. See the [common optimizer recipe](#common-optimization-recipe-and-its-scope) for PT LR, independent 616-update cooling and normalized decay. Reuse an existing C0 only if its graph, source/input pins, optimizer and schedules, actual tensor exposure, layout and endpoint match and its reference can be registered before scores are opened.

The reference PT and SFT charges below cover 616 fresh PT updates and warm V9/127 from each arm's own PT checkpoint. Verify matched exposure and masks. The [target-scale RL allocation](#target-scale-rl-allocation) prices separate interventions; the arena runs both fixed RL domains for each arm.

| Charge | Each arm (C0, C5 or C9) | All three distinct arms |
| --- | ---: | ---: |
| PT, 616 × 524,288 positions per arm | 249,924,274,662,408,192 | 749,772,823,987,224,576 |
| V9 SFT, 127 × 32,768 padded positions per arm | 3,220,412,224,241,664 | 9,661,236,672,724,992 |
| PT → V9 SFT | 253,144,686,886,649,856 | 759,434,060,659,949,568 |

Render the three seed-42 manifests from the same executable revision:

```bash
REVISION=$(git rev-parse HEAD)
for arm in c0 c5 c9; do
  ref=c0
  if [[ "$arm" == c0 ]]; then ref=c5; fi
  name="rec_${arm}_p025_s42"
  jq --arg candidate "${arm^^}" --arg name "$name" --arg rev "$REVISION" \
    --arg ref "sft:rec_${ref}_p025_s42_v9:127" \
    '.candidate=$candidate | .source_revision=$rev | .run_id=$name
     | .evidence_dir=("runs/"+$name) | .reference_checkpoint_id=$ref
     | .pt.tag=$name | .sft.tag=($name+"_v9")' \
    configs/plans/step4-c0.json > "$name.json"
  python -m scripts.experiment "$name.json"
done
```

If reusing a target-scale C0 with a registered C1 reference, retain it and register the recurrence contrast separately on development.

Use D01 on each graph to check tied ownership, executed and distinct counts, strict reload and ordinary and ragged KV parity. Verify matched consumed tensors and masks with D02/D04. Register C5–C0 and C9–C0 for selection and C9–C5 as a separate D05 development comparison before scoring.

Rank eligible seed-42 checkpoints by official macro under the [freeze rule](#seeds-splits-and-promotion-rules), not BPB or diagnostic pass deltas. A tied arm reaching the one-point macro spending target versus C0 makes a same-rung replication worth pricing, not automatic. Replicate the matched bundle only if seed robustness of the **package** comparison would change the decision and the separately priced bundle fits after the release reserve. Use the same rule for C5 and C9; another seed at this rung cannot settle cheap-to-anchor transfer. A longer run requires separate adjacent-rung evidence and fresh matched schedules (`5e17`: 1,232 PT updates with V9 unchanged; then the `1.10e18` anchor). If ambiguity is in exposure, schedule, response fit, or conflicting controls, resolve the relevant ambiguity first; if the exact next contrast cannot be funded, stop and report uncertainty. Completed eligible checkpoints remain in the freeze set.

For an unexpected result, check reload with D01 and the consumed tensors and masks with D02/D04. Use D03 around the actual schedule transition to check for skipped updates, nonfinite gradients and unusual update norms. Compare [D04 per-domain loss](diagnostic-toolbox.md#d04-replay-resume-and-validation) on the same frozen stream at the same charged PT coordinate, or report the observed brackets separately. If Python BPB improves but paired greedy validity worsens, inspect the D05 lost wins and the D02 mask, crop and answer-ending counts.

For a terminal SFT trial, attach the exact ancestor's PT telemetry in `after-round` under `evidence.telemetry`. Use the receipt and hash, the ancestor `run_id`, and the `checkpoint_id` and `metadata_sha256` from the same `stage_pins` entry. Use observed points rather than interpolating across separate cooldown schedules.

If those receipts implicate response fit or inadequate supervised coverage, price the [same-parent masked V9 versus coverage contrast at 127 updates](#supervised-fine-tuning) before funding graph work. Use the same parent ID and metadata digest, optimizer-state policy, layout, framing and paid padded positions. Replay both rosters and check whether the change in masks or coverage addresses the symptom. A C0 coverage sibling costs `3,220,412,224,241,664` model FLOPs plus measured occupied time. A generation cap alone cannot tell you whether changing coverage will help. If the rosters don't separate the suspected cause, skip the contrast. For archived parseable failures, retain the whole-batch generation and scorer parity finding. Distributed launches are archive-only; a drifted batch or scorer supplies no exact evidence for that replay stage. Leave the cause unresolved rather than requesting the same replay again.

For recurrence, predeclare composition strata (e.g. arithmetic carry/borrow and GSM8K operation count) and distinguish correctness from mere output validity. Before buying a repeat or another graph, use [D05's same-item hypothesis receipt](diagnostic-toolbox.md#competing-explanations-on-the-same-development-items) on its pinned C9/C0/C5 training origins, paired launches and frozen one-/two-pass examples. A second-pass loss benefit plus higher-composition wins against both controls supports further testing of that package when its seed robustness matters. A benefit without those wins, disagreement between controls, or an observed second-pass no-op calls for inspecting the keyed disagreement or residual trace, not another generic greedy comparison already on disk. Missing exact controls or traces leave the mechanism unresolved. To make a storage claim, measure weights/optimizer residency and allocated/reserved peaks on the same layout and show KV geometry separately. A replicated C5–C9 gap still changes both placement and distinct capacity; buy a capacity-matched placement comparison only if separating them would change the decision. None of these probes reopens ranking.

**C3 vs C0.** If the matched-cap comparison moves the macro or a preregistered subset materially in either direction, or KV is a measured bottleneck, preregister matched-position C3 against C0 at the shorter endpoint. At `2.5e17`, the cap-based arms give C0/616 and C3/664; render a separate C3 with `pt.steps=616` (replace `pt.cap_flops`, do not keep both). Both 616-update arms then consume 322,961,408 PT positions, at `249,924,274,662,408,192` FLOPs for C0 and `231,636,639,191,924,736` for C3. C3/664 buys 25,165,824 additional positions, but it also cools on a separate schedule. Compare C3/616 to C0/616 for the KV-width package without extra exposure, and C3/664 to C3/616 for the combined exposure and schedule effect. Match seed 42, the C0 example layout, 127-update V9 including its parent-state rule and masks, and D05 item IDs. If only the same-position pair fits, report just that package estimate; do not claim to have separated the longer run's exposure from its schedule.

Require exact consumed PT common-prefix and matching V9 mask evidence at the C0/C3 endpoints. An absolute paired macro move of at least one point on the frozen development panel can trigger pricing in either direction even if source shares stay the same. For a preregistered subset trigger, compare the named paired D05 estimate with its predeclared threshold. For a KV trigger, record the relevant memory limit or latency and the measured native cache allocation or decode profile. Bind it to the same C0/C3 IDs and metadata digests and record hardware, dtype, backend, batch and context. D01 parity and calculated cache capacity do not establish a bottleneck. With clean exposure and either recorded trigger, price the independently scheduled shorter pair. Otherwise report the cap comparison without ordering another run.

Compare C6 with C0 to test the depth read. Match the completed PT schedule (`pt.steps`), layout, seed and V9 SFT endpoint. At 616 updates both process 322,961,408 positions; C6 adds 1,488,206,168,064 PT FLOPs plus 4,608 per padded SFT position. Check zero-gate equality before training, then use trained C0 as the comparison. The bounded [D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity) trace on loaded C6 records normalized score RMS, coefficient RMS and the fraction at `|tanh(score)| ≥ 0.95` by phase. Compare matched token strata on a frozen common stream and development prompts. Measure timing without the trace.

**C7 interaction.** Preregister C0, C3, C4 and C7 with identical `pt.steps`, seed(s), rank and batch layout, schedule, V9 roster and SFT endpoint; require D01 admission on all four graphs and reserve all four PT→SFT branches before treating the design as an interaction study. Use matched references only if their actual settings and endpoint agree. For example at 616 updates each sees 322,961,408 targets; C0/C4 each cost 249,924,274,662,408,192 PT FLOPs, C3/C7 each cost 231,636,639,191,924,736, and all four cost 963,121,827,708,665,856 before SFT and overhead. The C7 cap-table row is for capacity planning, **not** this four-arm schedule. A single matched pair cannot estimate the interaction. Report `(C7 − C3) − (C4 − C0)`, both FFN-pair deltas and the C7-versus-C0 score, with item-paired uncertainty using identical within-subset bootstrap draws across all arms and seed-specific results. Counted matrix work matches within each FFN pair, not across the two KV settings; report realized optimizer, activation and latency differences. Do not attribute the interaction to GQA or the activation function alone.

Use [the D05 four-arm command](diagnostic-toolbox.md#c7-four-arm-interaction) on the pinned native attempts/results, rank-complete PT/SFT consumed captures and archived development rows. Keep the paired FFN deltas and the interaction distinct; an item interval is conditional on the trained seeds, not proof of replication across seeds or evidence about ranking.

If all four arms are unaffordable, preregister **C7−C3** at identical PT steps, layout and V9; this estimates the FFN-package effect conditional on the native GQA package. At 616 they each pay `231,636,639,191,924,736` PT FLOPs and `2,984,765,947,379,712` V9 FLOPs. Do not call this an interaction or use the absence of a four-arm result to rule one out.

For target-scale C10 and C11 comparisons, pair each with C0 at seed 42, 616 × 524,288 PT positions, warm V9/127, a common optimizer policy and matching tensors and masks. Use the same native backend within each pair. Set the challenger's reference to the matching C0 terminal SFT. If reusing C0, keep its registered reference and register the additional development comparison separately.

- **C10:** Require native-window BF16 CUDA FA3 for both training arms. C10 can render on the example SDPA layout, but the runner blocks ledger-bearing training. Use [D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity) `runtime --length 259` for a bounded mathematical-window receipt and qualify production-window FA3 separately. At 616 steps C10 charges `229,378,100,306,116,608` PT plus `2,955,663,427,239,936` V9 FLOPs (`232,333,763,733,356,544` total); C0 charges `253,144,686,886,649,856` total. C10 charges `372,367,045,951,488` per PT update. Time training and inference separately; the rectangular KV allocation is unchanged. Price a cap-matched extension only after the same-position pair and verified native cost.
- **C11:** The renderer sets `--laplacian-heads 3`; both arms can use the primary training layout. Each costs `253,144,686,886,649,856` ledger FLOPs including V9; record extra pointwise work and actual runtime separately. In D05 distinguish arithmetic and multi-entity math correctness from extraction, and passing code from mere syntax. The published pass@10 result does not set a promotion threshold; use the general development and reserve rules.

For fresh pairs, run the Bash below from the repository root with the project Python and `jq`. It writes and renders plans without launching training. Select `number=10` for the FA3 pair or `number=11` for the default SDPA pair.

```bash
number=10
backend="PyTorch SDPA"
if [[ "$number" == 10 ]]; then backend=FA3; fi
revision=$(git rev-parse HEAD)
for arm in c0 "c$number"; do
  other=c0
  if [[ "$arm" == c0 ]]; then other="c$number"; fi
  name="pair${number}_${arm}_p025_s42"
  jq --arg name "$name" --arg candidate "${arm^^}" --arg revision "$revision" \
    --arg backend "$backend" --arg ref "sft:pair${number}_${other}_p025_s42_v9:127" \
    '.candidate=$candidate | .source_revision=$revision | .layout.backend=$backend
     | .run_id=$name | .evidence_dir=("runs/"+$name) | .reference_checkpoint_id=$ref
     | del(.pt.cap_flops) | .pt.steps=616 | .pt.tag=$name | .sft.tag=($name+"_v9")' \
    configs/plans/step4-c0.json > "$name.json"
  python -m scripts.experiment "$name.json"
done
```

Choose a **single development evaluation layout for the entire freeze set**, not each training layout. For example, score C10 and its FA3-trained C0 together with other arms on a common BF16 CUDA SDPA evaluator layout if that path has passed inference parity. The `evaluate` action takes its own layout; it is not inherited from training. Do not mix FA3 and SDPA scoring receipts in one `after-round`. A common SDPA score is not C10 training admission or A100 release qualification.

Reconcile consumed receipts for both stages in all arms with D02/D04. For C10, check the same-position tensor and mask match independently of the intentionally unequal ledger charges.

Before interpreting score differences, use [D02](diagnostic-toolbox.md#d02-data-and-token-exposure) to pin delivered tensor hashes and source reach. Reconcile the completed updates, boundaries, crop and repeat counts, and realized SFT masks. Use [D05](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty) only on development and predeclare supported strata such as operation count, prompt length, constraint distance or conditional structure. For C11, discuss entity binding only from qualitative inspection because the schema has no annotation axis for it. Separate official correctness, extraction or syntax, and metered output length under the 512-token cap. For C7, a stratum can show whether gating offsets losses from narrow KV, but selection still uses the official macro. For C6, report any association between gate activity and paired outcomes without inferring that token conditioning caused the change.

### Optional C0 context pair

Compare fresh seed-42 C0 all-L runs at model contexts 1,024 and 2,048. This is a comparison of two training packages at one budget: changing context changes PT packing, source exposure and the independently cooled PT schedule. It does not isolate context at equal exposure, and it is outside the primary architecture ladder. Neither arm uses RL.

The common lineage cap is exactly `253144686886649856` FLOPs, the cost of the short C0 control with V9. The runner reserves the V9 charge at each model's own FLOPs per position, then buys as many whole PT updates as the remainder allows. These are **rendered charges**, not training observations.

| Model context | FLOPs/position | PT rows/update × row length | PT updates / positions | PT FLOPs | V9 FLOPs | Planned lineage FLOPs | Unspent FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 773,851,824 | 512 × 1,024 | 616 / 322,961,408 | 249,924,274,662,408,192 | 3,220,412,224,241,664 | 253,144,686,886,649,856 | 0 |
| 2,048 | 887,098,032 | 256 × 2,048 | 536 / 281,018,368 | 249,290,841,208,651,776 | 3,691,690,395,697,152 | 252,982,531,604,348,928 | 162,155,282,300,928 |

Both pay for 524,288 PT positions per update. On one rank at microbatch 2, PT accumulation is 256 and 128, respectively. Both use the locked focused inputs, tokenizer and token-byte map, and the [common optimizer policy](#common-optimization-recipe-and-its-scope). Each V9 branch uses 127 updates, 32 rows of length **1,024** per update, microbatch 2 and accumulation 16 (4,161,536 padded positions). The 2,048 model keeps its model context for inference and for the FLOP ledger; its SFT rows do not grow. Each SFT stage loads its own terminal PT weights, metadata and rank-0 optimizer state, from step 616 or 536 as appropriate. Missing optimizer state invalidates the warm-start plan.

From the repository root on the executable revision, set `CACHE` to the prepared cache outside the repository and `PAIR_DIR` to a fresh directory separate from the cache and pinned inputs. Use absolute paths without symlink traversal. The script renders both plans and preserves the exact integer FLOP cap:

```bash
rev=$(git rev-parse HEAD)
for ctx in 1024 2048; do
  python - "$ctx" "$rev" "$CACHE" "$PAIR_DIR" <<'PY' || exit 1
import json
import sys
from pathlib import Path

ctx, revision, cache, out = sys.argv[1:]
root = Path(out).resolve()
root.mkdir(parents=True, exist_ok=True)
plan = json.loads(Path(f"configs/plans/step4-c0-ctx{ctx}.json").read_text())
plan.update(source_revision=revision, cache_dir=str(Path(cache).resolve()),
            evidence_dir=str(root / f"train-{ctx}"))
with (root / f"context-{ctx}.json").open("x") as f:
    json.dump(plan, f, indent=2)
    f.write("\n")
PY
  python -m scripts.experiment "$PAIR_DIR/context-$ctx.json" \
    > "$PAIR_DIR/resolved-$ctx.json" || exit 1
done
```

Both plans use one BF16 CUDA rank with PyTorch SDPA. Record the actual GPU and use the [D02 endpoint replays](#data-at-each-horizon) for each layout. Compare PT exposure by source, crops, completions and repeats; the packings do not share a PT tensor prefix. Reconcile each run's terminal exposure with D04 and verify that V9 inputs and masks match.

The frozen 480-item development panel (`panel_sha256` `ceb8f2648d369e0a42609f1db6a56dda2a738e9920e810879e7d9eae7abbb867`) gives every item the full 512-token generation allowance at either context. The two batches have maximum prompt lengths of 136 and 290. The [`eval-feasibility` probes](diagnostic-toolbox.md#prospective-a100-feasibility-optional-before-freeze) completed allocation, prefill and two inert decode iterations at both contexts on the BF16 SDPA RTX 4070 Ti. They padded the 224-row tail to 256 for the probe. The dense KV lengths were 649 and 803 slots (6,124,732,416 and 7,578,058,752 bytes for K plus V); the highest PyTorch reserved peak was 9,214,885,888 bytes. Neither probe ran the scorer or used an A100.

The first short D01 checks failed the raw cross-shape K/V comparison. In the revised tokenizer-backed BF16 checks on the RTX, both contexts passed ordinary and ragged cache integrity under math SDPA and bounded greedy token parity under stock automatic SDPA. Raw cross-shape K/V drift is still reported separately: numerical qualification for those values is unverified. This [D01 result](diagnostic-toolbox.md#d01-compute-and-architecture-parity) supported the bounded native capacity probe, not a production launch.

In the [D03 probe](diagnostic-toolbox.md#d03-stability-and-systems-telemetry), each arm completed two native PT updates and two warm V9 updates at the planned rank and batch layout, with no optimizer skips. Peak reserved memory for PT was 6,524 MiB at 1,024 and 8,226 MiB at 2,048; both SFT runs peaked at 6,584 MiB. The first SFT step moved weights after the warm load; the second exercised resident state at zero LR. PT and SFT wall times were 91.30 s and 61.24 s at 1,024, and 76.92 s and 63.81 s at 2,048, including compilation, checkpoint saves and reduced BPB work. Use fresh starts for the full comparison and measure throughput separately.

Neither full arm has been trained or scored. Before launch, qualify the selected D01 path and get observer-off timing. Include a restart allowance in the quote and a [release reserve](#5-final-spend-execution-and-evidence) if the trial is selection-bound.

For a development-only RTX pair, set `selection_bound: false`, `pt.observe.consumed_max_steps` to 616 or 536, and `sft.observe.consumed_max_steps` to 127. Use `operator_attested_independent_development_exploration` with `checks.occupied_local_time: true`, the measured local quote in `occupied_gpu_seconds`, and `release_reserve_gpu_seconds: null`. Keep these checkpoints out of the release freeze.

Score both completed checkpoints with separate `evaluate` manifests using the same 480 development rows and evaluator layout (one BF16 CUDA rank, PyTorch SDPA, default batch 256). Keep each arm's preregistered reference.

The optional `development_launcher: {path, sha256}` names a policy with `argv_prefix` (starting with the absolute wrapper path) and `executable_sha256`. The wrapper takes the native evaluator argv after `--` and reports observed layout in the first merged log line, `CS433_SCORER_LAYOUT`. Verify the actual isolation boundary before scoring.

Run [D05 `paired-eval`](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty) with 2,048 as candidate and 1,024 as reference. Report the paired development results for this one seed. The different PT allowances mean this pair is not eligible for a paired audit.

### Data at each horizon

Use [D02 exposure](diagnostic-toolbox.md#d02-data-and-token-exposure) to replay the actual `T × batch × updates`, source order, tokenizer and rank layout. Record fetched, packed-input and target shares; complete and cropped documents; unique documents, repeats and when they start; and strata reached. Check that train and validation fingerprints stay separate and save tensor digests at milestones. If packing changes, account for exposure as well as compute.

Keep the four-shard mixture for the architecture and SFT/RL comparisons. FineWeb5 is a separate long-horizon data comparison. Before the CodeParrot conflict correction, the length replay through 2,642,411,520 targets found 111,934 more distinct complete Web documents and no repeated Web fetches in the five-shard arm. The late tensor boundary in the README was measured with the prior FineMath context alias. If a later run can afford the extra raw shard, compare the [four-shard](../configs/mixtures/fineweb_long_horizon_four.json) and [five-shard](../configs/mixtures/fineweb_long_horizon_five.json) mixtures at equal compute and verify the exposure difference on the current inputs.

Use the [README data audit commands](../README.md#focused-math-and-python-corpus) to check built inputs, SFT rosters and overlap with the released suite. Use D02 to measure overlap or repetition in delivered training positions.

The corrected mix matched stock tensors in a one-update C0 check (**524,288** targets) and in the [bounded context comparison](diagnostic-toolbox.md#bounded-pt-context-replay) (**2,097,152** targets per context). The **1,321,205,760**-target length replay and **4,194,304**-target stock tensor check predate the CodeParrot conflict correction. The corrected V9 SFT replay reached 127 updates.

For the [C0 context pair](#optional-c0-context-pair), the D02 PT replay arguments are `--seq-len 1024 --accumulation 256 --horizon 616 --max-batches 157696` and `--seq-len 2048 --accumulation 128 --horizon 536 --max-batches 68608`, both at microbatch 2 and one rank. For both V9 SFT replays use `--seq-len 1024 --num-iterations 127 --accumulation 16 --horizon 127 --max-batches 2033`.

The full CPU replays on revision `07f936eda41b8b2fcf559ff672a851340514677e` emitted 322,961,408 PT positions at 1,024 and 281,018,368 at 2,048. Discarded crop tokens fell from 247,459,304 to 106,110,037 at those different horizons; neither replay repeated a placed rank-local locator. The 2,032 paid microbatches in the common V9 replay contained 4,161,536 padded positions: 2,625,350 supervised and 1,536,186 ignored. The replay emitted one more microbatch as lookahead.

## 3. Calibrate and compare the arena slate

1. Run the [D01 checker and reload/cache checks](diagnostic-toolbox.md#d01-compute-and-architecture-parity) on the available pilot backend. A bounded check can exercise training, prefill, decode and save/reload. After compilation and warmup, use [D03](diagnostic-toolbox.md#d03-stability-and-systems-telemetry) and [D04](diagnostic-toolbox.md#d04-replay-resume-and-validation) to measure 20 consecutive unprofiled updates per window. Continue until three adjacent windows agree within 10%. Log allocated and reserved memory peaks, data wait, kernel choice, skipped updates, step dispersion and checkpoint time. Record microbatch and accumulation, and replay any changed layout. These checks can rule out a setup on that backend. Use other runs for scores and A100 release, and do not attribute FP8/Hopper versus BF16/SDPA differences to the graph.
2. Use D02/D04 to check whether packing, repeated rows or SFT masks explain differences in the [architecture arena](#architecture-arena). A prefix of a long run shows progress along its own schedule; it isn't a separately cooled short run.
3. Use completed arena rounds to choose separate target-scale confirmations that could change the final configuration. Preregister a lower-ranked arm to check whether its result transfers. If a difference vanishes, reverses or is too close to call, report that result and price a direct matched comparison at the intended scale. The [reference prices](#target-scale-reference-prices) include C0/C1, but the arena evidence determines which graphs to confirm. Confirming a subset at target scale does not by itself remove candidates from the arena.
4. For an unexpected result, rule out graph, ledger, tokenizer and input mismatch first (D01/D02/D04), then investigate with D03 and paired D05 results. Give each repair its own recipe ID and matched control. Keep the old result and its analysis, including a completed run whose RL earned zero credit.

The stock loss log uses the last microbatch of accumulation, and its epoch tracks fetching. Keep that log separate from aggregate loss sums and denominators or synchronized phase times. Join official per-item rows by `(family, subset, id)` and reject missing, extra or duplicate records. `--save-outputs` can contain a math answer already reduced to `#### number` or an extracted program. Count missing versus wrong numbers, empty or invalid programs, remaining failures and metered length from those fields. To investigate tool mistakes, EOS versus truncation, original fences or code timeouts, use D05's separately labeled diagnostic capture on development with the fixed scorer unchanged.

### Common optimization recipe and its scope

On [`base_train.py`](../scripts/base_train.py) set `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05`. Keep the stock Muon matrix + AdamW other-groups policy from [`GPT.setup_optimizer`](../nanochat/gpt.py), including AdamW width scaling, fixed scalar/group rules and Muon's shape multiplier. This holds a common optimizer policy, not identical effective LR for every shape. Hold effective **initial Muon weight decay** at C0's 0.28: pass `0.28 × (S_model/S_ref) / sqrt(B_tokens/524288)`, with `S=transformer_matrices + lm_head`. `build_model_meta(12)` uses the arm's aspect ratio/head flags: its reference width is 512 for C1 and 1,408 for C2, so at 524,288 tokens/update pass `--weight-decay 0.5115382245318951` for C1 and `0.08986568172403592` for C2 (C0 `0.28`). With this explicit batch the global batch LR scale is one. Log resolved width/head rounding and optimizer parameter group membership, base/effective LRs, momentum and decay including any variant's changed matrix geometry. LR warms up, plateaus and falls linearly; Muon decay is cosine to zero, and momentum is 0.85→0.97 over 400 updates, then 0.97→0.90 in warmdown after the first condition no longer applies. Match these rules, not a retuned scheduler per arm.

At the C0 PT plateau the group LRs before the Muon shape factor are `.008` head, `.3` token embeddings, `.15` value embeddings, `.005` residual scalars, `.5` input-mix scalars, `.2` small AdamW group and `.02` trunk. The first applied update is `1/40` of plateau. For example, the C0 up-projection multiplier doubles its plateau `.02` to `.04`; group logs are not that applied per-matrix LR. Keep the supplied AdamW betas/epsilon and Muon Nesterov, factored second moment `.9`, and five Polar Express iterations. PT applies cosine cautious Muon decay; its shrinkage depends on actual LR and update sign, not just the logged decay field. These are inherited/local defaults, not reasons to tune every group or add clipping absent measured instability.

C5 and C9 use C0's stock d12 reference, `S_ref=110,100,912`. At the pinned 524,288 positions/update the runner renders raw `--weight-decay` as `0.28` (C0), `0.28 × 81,789,360 / 110,100,912` (C5), or `0.28 × 67,633,584 / 110,100,912` (C9), targeting **initial effective Muon decay 0.28** in all three. The numerator counts distinct matrices excluding the 24 smear weights; the executed charge is not divided by the number of visits. Verify the resolved group fields and their inheritance into SFT for each arm.

For C8, the same stock d12 reference is 768 wide; `S_model=70,123,820` and `S_ref=110,100,912` give `--weight-decay 0.17833339654806857` at the pinned batch to match initial effective Muon decay. The width-based AdamW LR and matrix-shape correction still differ.

At C0's 616-step endpoint, the last full-LR plateau index is 216 and the first reduced LR is 217, inside the 400-step Muon momentum ramp. At the 2,711-step anchor those indices are 949 and 950, after the ramp. Inspect the actual traces; the same CLI flags do not make the two optimization histories interchangeable.

**One short-rung warmdown control.** [Hägele et al., §3.2 and Fig. 5](https://arxiv.org/html/2405.18392v3#S3.F5) found diminishing validation-loss returns beyond a roughly 20% cooldown in a 124M AdamW length ablation; §3.2 also tests a 20% linear cooldown against cosine at 210M. This motivates one comparison, not a Muon optimum or a greedy-score prediction. Pair C0 `pt.warmdown_ratio=0.20` against `0.65` at the seed-42 `2.5e17` rung. Keep the [C0 manifest](../configs/plans/step4-c0.json) graph, data, batch, 40-step warmup, group LRs, decay, final LR fraction 0.05 and independently completed V9/127 readout fixed. Both start from scratch and train 616 × 524,288 PT positions, then 127 × 32,768 padded SFT positions: `253,144,686,886,649,856` lineage FLOPs each, `506,289,373,773,299,712` for both before overhead. Reuse the planned 65% C0 only if its actual fresh schedule, input hashes, seed, layout, realized PT/V9 and reference protocol match. Native resume is not a paired shortcut.

The 20% arm first reduces LR at index 494; the 65% arm first reduces it at 217. With the inherited 400-update ramp, this changes momentum as well as LR and effective decay. Capture D03 around the transitions that distinguish those explanations. Reconcile D02/D04 and compare paired development results before pricing a longer confirmation.

From the repository root, render the two plans without launching:

```bash
rev=$(git rev-parse HEAD)
for wd in 65 20; do
  other=65; if [[ "$wd" == 65 ]]; then other=20; fi
  name="c0_p025_s42_wd$wd"
  jq --arg rev "$rev" --arg name "$name" --arg ref "sft:c0_p025_s42_wd${other}_v9:127" \
    --argjson ratio "0.$wd" \
    '.source_revision=$rev | .run_id=$name | .evidence_dir=("runs/"+$name)
     | .pt.tag=$name | .sft.tag=($name+"_v9") | .reference_checkpoint_id=$ref | .pt.warmdown_ratio=$ratio' \
    configs/plans/step4-c0.json > "$name.json"
  python -m scripts.experiment "$name.json"
done
```

If D03 points to instability, try one prespecified half matrix LR (`pt.matrix_lr=0.01`) against `0.02` at the same graph and budgets. Do not combine that diagnosis with the warmdown or optimizer contrast.

**Optional PT trunk AdamW comparison.** Close-scale sources disagree: [Hybrid Momentum Table 1](https://arxiv.org/html/2610.27674v1#A7.T1) gives Muon/AdamW validation loss 3.50/3.53 near 1B tokens and 3.39/3.39 near 2.1B at 124M, while [LionMuon Table 4](https://arxiv.org/html/2609.35297v1#A4.T4) reports 3.418/3.407 at 2.46B with a different Muon variant and batch. Neither resolves performance on the locked recipe. Keep Muon+AdamW primary; a reserved comparison does not require a Muon fault. Use the [supplied AdamW](../README.md#53-pretraining-scriptsbase_trainpy) for C0's PT trunk only; existing AdamW groups and the native LR schedule stay fixed. Preregister trunk betas `(0.9, 0.95)`, epsilon `1e-10` and static decay `0.1` as a study choice, not a suggested optimum or an equivalent of Muon's cosine decay.

If funded, calibrate three fresh 256-update PT-only AdamW runs at seed 42 with `matrix_lr` `0.0003`, `0.0006` and `0.0012` (center from the course example), identical batch, `.65` warmdown and data. Compare terminal BPB on the same frozen stream and reject nonfinite/unstable runs; among stable runs choose lowest BPB, with exact ties broken by the lower LR. Price `103,864,633,625,935,872` model FLOPs per pilot plus overhead. For each render use `selection_bound=false`, remove the reference, set `pt.matrix_optimizer="adamw"`, `pt.matrix_weight_decay=0.1`, `pt.matrix_lr` to that pilot's value, `pt.steps=256` (delete `pt.cap_flops`), and `sft.load_optimizer=0`. The SFT field is required for rendering even when only the PT argv is used. Set unique run/PT/SFT tags and the exact revision. Use only the rendered native PT command after separate review; no SFT or audit-panel scores for calibration. Do not reuse those weights as anchor prefixes or call the short LR sweep a transfer result.

This calibration is a separately approved **native PT-only** job. Do not pass `--execute` to the `train` manifest: `selection_bound=false` disables selection capture, not its SFT stage. Independently pin the PT argv, executable revision, cache, actual runtime and charge, and archive native logs and checkpoint/ledger evidence. Do not report a native pilot as a completed experiment-runner attempt, or start SFT from it.

At the `1.10e18` anchor, render two **fresh** C0 controls with `pt.cap_flops=1100000000000000000` and `sft.load_optimizer=0` on both. Set `ADAMW_LR` to the prespecified calibration winner:

```bash
rev=$(git rev-parse HEAD)
for policy in muon adamw; do
  other=muon; if [[ "$policy" == muon ]]; then other=adamw; fi
  name="c0_p110_s42_$policy"
  jq --arg rev "$rev" --arg name "$name" --arg ref "sft:c0_p110_s42_${other}_v9:127" \
    --arg policy "$policy" --argjson lr "$ADAMW_LR" \
    '.source_revision=$rev | .run_id=$name | .evidence_dir=("runs/"+$name)
     | .pt.tag=$name | .pt.cap_flops=1100000000000000000
     | .sft.tag=($name+"_v9") | .sft.load_optimizer=0 | .reference_checkpoint_id=$ref
     | if $policy=="adamw" then .pt += {matrix_optimizer:"adamw",matrix_weight_decay:0.1,matrix_lr:$lr} else . end' \
    configs/plans/step4-c0.json > "$name.json"
  python -m scripts.experiment "$name.json"
done
```

Both branches use fresh 2,711-update PT schedules, V9/127 and the same fresh stock SFT optimizer. A warm-SFT checkpoint is not the control. The ledger charge is `1,103,130,653,473,898,496` per arm before analysis; optimizer memory and timing may differ. Compare the same official D05 outcomes. This compares calibrated PT optimizer policies, not optimizer algebra alone. Do not change RL or the primary warm-start recipe.

### Architecture arena

Round one starts with C0–C11. Register each round's roster. To complete the round, every registered candidate and required control must finish PT, warm SFT and both fixed RL domains, with comparable development scores after SFT and at the terminal RL checkpoint. Mark any blocked, failed or unscored arm as missing from the round.

Between rounds, the coordinator may drop a candidate that has repeatedly underperformed in matched development comparisons. Base the decision on completed arena rounds; use replications when seed or size could explain the result. Check both endpoints and the math and code breakdown against the registered comparison criteria. A single weak result, a tie at floor, an unresolved ranking reversal or a missing score isn't enough. Have the independent reviewer check the evidence and record the reason in the next round's roster. Keep any control a remaining candidate still needs, even if the control is out of contention itself.

A `train` manifest with a `mini` object keeps the candidate's depth, query heads and projection-sharing pattern. `head_dim: 32` gives about 30–57M total trainable weights at context 1,024; `head_dim: 64` gives about 69–125M for a test of whether a result transfers. Keep the fixed tokenizer. Its embeddings, value tables and readout dominate some of the smallest graphs, so a small-model score does not settle the large-model ranking.

1. Prepare a train-only view with `NANOCHAT_BASE_DIR="$CACHE" python -m scripts.mini_views --output "$VIEW" --pt-exponent 6` and set `mini.train_view` to `{"path": ..., "sha256": ...}` for the resulting `view.json`. This takes roughly 1/64 of training rows per PT source. The tool selects V9 rows within each source and repeat-count group, retaining the original shuffled order and repeats. Validation, tokenizer inputs and fixed RL pools are unchanged. Use the same final view for each matched contrast.
2. Set `mini.pt_batch_size`, `mini.pt_eval_tokens` and `mini.sft_eval_tokens`. Start with 32 sequences at context 1,024. The runner adjusts raw Muon decay for the smaller batch to preserve initial effective decay. PT validates at the start and end; SFT validates at the end. Set `sft.recipe` to `v9-quarter` and `sft.load_optimizer` to `1`. Use the rendered `commands.replay_pt` and `commands.replay_sft` with the same `NANOCHAT_BASE_DIR` and attach their JSON outputs under `mini.replay`, covering the paid batches and one lookahead. Start with a ceiling of 24 SFT updates; if packing stops earlier, replay at a common shorter cap.

   To share a PT trace, take `commands.replay_pt` from the longest matching plan and append `--milestone SHORTER_STEPS` for each shorter endpoint. Pin that one receipt in all matching `mini.replay.pt` entries. The runner checks the shorter paid prefix and its next batch separately. SFT still needs a trace at its exact cap.
3. Match PT positions for the architecture pairs. Separately compare C8 at C0's PT FLOP cap with the same data view, checking which additional positions reach new rows and which repeat old ones. Match C10 with an all-global C0 on exactly the same native BF16 FA3 training layout. If the rest of the slate uses SDPA, price that extra C0 as a separate full arm. Without a native qualification for the exact C10 config and kernel, leave its result marked untested. The ledger's window savings are not a timing result.
4. Run both fixed RL domains from each candidate's exact warm SFT checkpoint. Start with the same request across arms (1M tokens per domain) and check positive-LR opportunities against the prompt extrema and debit bound. Render a separate `rl` action with that SFT checkpoint as parent and reference. Save its rendered `rl_launch` object outside launch evidence. Run `rl-accounting-preflight` on it using the prepared cache, then `rl-accounting-qualify` on the intended single-rank BF16 CUDA path. The PT context does not clamp stock RL geometry. Attach the reports as `rl.preflight` and `rl.runtime_qualification` and keep code execution isolated and offline. Count completed zero-credit runs, not stalled or failed runs, as zero credit.
5. Use `evaluate` on each SFT parent and terminal RL child with the same frozen 480 development items and scorer layout. Use D05 for matched architecture comparisons at both endpoints and for each child's gain over its SFT parent. Register which endpoint informs the next round and how ties and reversals will be handled before scoring. Arena checkpoints cannot enter release freeze; keep the 158 audit items sealed.

For an arena `paired-eval`, set `arena: true` in the pairs JSON and pin each scored arm's native attempt and result. For an RL gain, use the actual SFT parent as the reference and include that same parent's origin in the RL child's ancestry. Replications must bind distinct PT initializations.

Scan the fixed RL pools once with `rl-accounting-extrema --launch "$RL_LAUNCH"`. Save its output outside launch evidence and pass `--extrema` and `--extrema-sha256` to each arm's `rl-accounting-preflight`.

Run `python -m scripts.mini_arena_cost` on the resolved plans. Include view preparation, both training stages and validation, runtime qualification, fixed RL with reward execution and accounting, and two full development scores per arm. Count the extra FA3 C0 if needed. Leave unmeasured phases unpriced and keep reproduction and release allocation separate.

### Calibrate model size and data exposure

Treat the 32-wide heads, `/64` PT view and quarter-V9 roster as starting choices. Before scheduling the slate, replay the proposed PT view and a nested wider view at the same paid positions. Compare distinct complete rows, crops and repeats by source, including the tail C8 buys at equal PT FLOPs. If a source repeats almost immediately or mostly delivers crops, widen the common view and replay; adding updates to the same narrow view answers a different question.

Use a matched pair such as C0 and C9 to check whether the cheaper size gives useful math and code signal. Compare 32- and 64-wide heads at the same data view, paid positions, seed, batch and context; report resolved optimizer settings and compute because head width changes more than parameter count. If exposure may be the problem, vary the PT subset at equal positions, or vary paid positions with the same subset and independently cooled schedules. Check SFT breadth separately when replay shows poor coverage or too few supervised targets. A wider SFT roster must preserve V9's ordering and repeats; replay it at the same paid cap if both rosters can deliver it and report the realized masks.

Run each calibration arm through warm SFT and both fixed RL domains. Compare paired greedy math and code results after SFT and RL. Use the cheapest setting that gives enough signal to guide the arena comparison. If the scores are at floor or the ordering reverses across sizes, record that the cheaper setting could not settle the comparison.

### Check compiled CUDA readout memory

Before changing the readout or cross-entropy path, profile the unchanged compiled model on the intended CUDA backend and dtype. Use the resolved arena microbatch, context and vocabulary with synthetic token IDs, including a representative `-1` target mask for the SFT specialization. Warm `torch.compile(..., dynamic=False)` with one forward and backward pass, then trace a warmed pass. No real data, optimizer step or scoring is needed. Check the generated forward and backward code against allocator events for the BF16 projection, FP32 soft cap and loss intermediates. Record peak allocation and warmed time separately from compilation.

Only propose a readout change if the trace identifies a removable allocation or kernel. Compare it with stock on the same tensors and weights. Check logits, loss and gradients, including ignored targets and the per-microbatch reduction, before using it in the arena. Leave the official scorer and fixed RL path unchanged.

### Muon momentum in the mini arena

Choose the mini pretraining budget from data coverage, repetition, and GPU cost before setting the momentum ramp. At 32,768 positions per update, the inherited 400-update ramp spans 13,107,200 positions. With a 512-update run and 65% LR warmdown, the LR first falls at index 180, but momentum rises through index 399 and drops from 0.9697 to about 0.9235 at index 400. Extending the run to 1,152 updates avoids the jump but gives only four updates at both peak LR and peak momentum. Neither calculation tells us which schedule learns better.

For the first mini runs, end the momentum ramp with LR warmup (40 updates with the current warmup), or at the start of cooldown if that comes earlier. Keep the inherited 400-update ramp as a control on mini C0, not as the arena default or a reason to extend training. Within each pair, hold the graph, initialization, consumed tensors, batch, group LRs, weight decay, optimizer implementation, and endpoint fixed. Keep the momentum endpoints at 0.85 and 0.97 and the cooldown target at 0.90. If the common cooldown starts before index 400, the stock comparison changes when momentum starts falling. To isolate ramp length at that budget, compare two ramps that both finish before the same cooldown. To test whether a ramp is needed at all, start at 0.97 and keep the same cooldown.

Register the held-out math and code loss comparisons and the smallest difference that would change the choice before reviewing results. Use bounded D03 windows at initialization and the schedule transitions to check effective group settings, skipped updates, and sampled gradients and weight changes. Repeat the comparison that would change the decision with an independent paired seed and check it on the same terms in a shared-projection mini (C9) and a narrow-KV mini (C3). If shapes disagree, report the interaction before calling either schedule a common baseline.

Before adopting a shared schedule for architecture selection, carry the deciding comparison through the same warm SFT recipe and both fixed RL domains. Load each arm's own PT optimizer state into SFT and match the data and masks. Score the SFT parents and RL children on the same 480 development items and keep the audit split closed. Lower PT loss alone does not settle the choice. Freeze the common schedule for the round; if the results cannot separate the schedules, record that uncertainty rather than declaring a winner.

### Which starter defaults to keep

Keep C0 as specified. The [starter defaults](architecture-candidates.md#starter-defaults-we-carry-forward) are choices in [`gpt.py`](../nanochat/gpt.py), not course rules. When a default could explain a measured problem or change a resource decision, write down what else could explain it and choose a pair that separates the two. First decide whether the mechanism belongs in the graph; tune a value only if its mechanism remains. A question about the value alone can start with both arms retaining it. These comparisons are optional and still subject to the [handout](../project_description_BuildYourOwnLLM.pdf): scratch initialization, catalog-only training, a fixed tokenizer and evaluation path, and no more than `3e18` lineage FLOPs.

**RoPE.** Start with a concrete order or retrieval failure within context 1,024. Compare nearby and distant relevant constraints at similar prompt lengths; check packing, the local-window boundary where applicable, output fit and attention sharpness before blaming rotary phase. To ask whether rotation helps, compare C0 against fresh training without rotary position encoding. Keep the causal mask, Q/K normalization and gain, head geometry, and cache indexing unchanged. This removes explicit rotation, not every cue to order. If the question is about frequency instead, keep RoPE and compare base 100,000 against 10,000 for a predicted short-lag effect. [RoFormer §3.2.2](https://arxiv.org/html/2104.09864v5#S3.SS2.SSS2) gives the lower base, not an optimum for this model. Choose a higher base only if a lag-specific diagnostic supports that direction. Check for the predicted selective change in retrieval and paired correctness before spending on another value. If RoPE goes, so does its base; the precomputed rotary table is not a larger context allowance.

**Q/K gain and normalization.** The stock model rotates Q and K, RMS-normalizes each head, then multiplies both by 1.2. That is one gain of 1.44 on the attention dot product, on top of the kernel's usual inverse-square-root head scaling. To test sharpness, compare gain 1.44 with 1.0 while holding normalization and RoPE fixed. Compare head concentration and relevant-key mass at the same valid-key counts. Gain changes sharpness, not the ranking of keys in a fixed row. If gain is useful but routing stays too diffuse, a higher gain is worth pricing only if the relevant keys already rank well. If token-dependent Q/K magnitudes are the suspected missing signal instead, compare normalization on and off at fixed gain. Large score tails that coincide with LR transitions call for the [optimizer controls](#common-optimization-recipe-and-its-scope) first. If disabling normalization shifts initial logit spread, a separate no-norm arm can match that spread on frozen initialization inputs; it is not a pure norm toggle. [QKNorm](https://aclanthology.org/2020.findings-emnlp.379/) used L2 normalization and learned scaling for translation, not the fixed value here. A different scale after removing normalization is a separate treatment.

**Attention and FFN output initialization.** Both residual branches execute at step zero. Their zero output maps can receive gradients, but those maps initially block task-loss gradients to the inputs of each branch. That first backward is expected. If the delay persists, rule out skipped updates, warmup and small input features (including the [ReLU²/SwiGLU difference](architecture-candidates.md#c4)). Compare zero against a small depth-scaled normal draw on only the implicated output family, keeping both branches and all other initial draws. [nanoGPT's residual initialization](https://github.com/karpathy/nanoGPT/blob/master/model.py) gives one concrete comparator: standard deviation `0.02/sqrt(2L)` at executed depth `L`. It is not calibrated for these norms and Muon. Check feature RMS, branch output and named gradients through warmup; don't advance an alternative that only fixes the first backward. Tune amplitude only for a retained nonzero scheme with evidence that scale matters. Bypassing a branch or replacing its output map is a separate structural comparison with its own ledger, not an initialization setting.

**Final-logit soft cap.** Compare 15 against no cap if raw logits show consequential compression, or profiling puts the full-vocabulary transform on the critical path. Check final-normalization and readout scale, LR transitions and SFT masks as rival explanations. Keep the cropped logits in FP32 in both arms. The cap is part of the model's forward for training and inference, not a scorer option. For fixed weights `c*tanh(z/c)` preserves greedy order in exact arithmetic; finite precision can create ties, and switching it only at inference says nothing about how it trained the model. Check raw-logit tails, target saturation and top-two ties on common tokens. If the cap earns its place but 15 compresses useful margins, compare 15 with 20. The [upstream d24 sweep](https://github.com/karpathy/nanochat/blob/dc54a1a3077cab11d68fac4c5d1cd5c51f5d8c7a/dev/LOG.md#2026-03-02-softcap-tuning) favored 20 on validation loss; it did not test removal or our greedy tasks. [Gemma 2](https://arxiv.org/html/2408.00118v3#S2) capped both attention and output logits with different normalization, so its final cap is not an isolated result either.

Leave the other defaults in place unless they are the question. For stream RMSNorm, test the affected site rather than changing embedding, block and final norms together; affine-free LayerNorm tests centering without adding learned parameters. For weight or AdamW residency, see the [tied readout and shared value-table options](architecture-candidates.md#conditional-or-incompatible-directions). A tied readout keeps the dense logits matmul and needs one optimizer owner after reload; stock input and readout have different scales and groups. Test value lookup versus no lookup separately from a learned versus constant gate. For adjacent-token failures, clear packing and active smear cache parity first, then compare with no smear. To isolate residual scaling, input mix or backout, neutralize only the implicated path (one, zero or no subtraction, respectively). A C6 arm without backout still needs its midpoint state for the [depth read](architecture-candidates.md#c6). Keep bias-free projections fixed in these first pairs. The [window](architecture-candidates.md#c10), [context](#optional-c0-context-pair) and [head-geometry](architecture-candidates.md#starter-defaults-we-carry-forward) studies change more than a default's value; use their own controls rather than reading them as RoPE or gain tests.

Use the [matched-position design](#matched-position-mechanism-studies). At the short endpoint, each fresh seed-42 arm gets 616 × 524,288 PT positions, then V9/127 (4,161,536 padded positions) from its own terminal PT checkpoint and optimizer state. No RL. Match the executable revision, training data, tokenizer, layout, group settings, schedule and consumed tensors and masks. Reuse a control only if those conditions agree. Keep its original registered reference and register any extra development comparison separately.

Test a default within the same graph: a changed C5 against stock-default C5, and a changed C9 against stock-default C9. Keep the projection-owner map, one draw and optimizer state per owner, and independent slot-local gates, tables, residual scalars and KV. Preserve untouched scratch draws in all pairs; a common seed alone will not do that if the treatment shifts the draw order.

If the treatment changes the ledger, the first comparison estimates quality at equal positions, not at equal lineage cost. Don't spend the difference on extra tokens in that pair. If quality for the same budget would change the decision, register a separate common-total-lineage-cap pair. Reserve each arm's own V9 charge before buying whole PT updates; report realized charges, unused cap, exposure and the separately cooled schedules. Measure time and memory separately when they matter: the matrix ledger does not count pointwise normalization, rotation or capping.

For these four comparisons, set the preregistered override in the optional top-level `model_treatment` object of the `train` manifest. Omit it for stock C0. Unspecified fields keep their stock values. Settings must be representable in model arithmetic, including the rotary frequency and phase over the model's cache.

| Mechanism | Fields and stock values | Accepted settings |
|---|---|---|
| RoPE | `rope_base: 100000` | Positive finite base, or `null` to disable rotation |
| Q/K normalization and gain | `qk_norm: true`, `qk_scale: 1.2` | Boolean norm toggle and positive finite per-side scale; `1.0` gives unit gain |
| Output initialization | `attn_output_init_std: 0`, `mlp_output_init_std: 0` | Nonnegative finite standard deviation; zero fills the map with zeros, positive values draw from a family-specific normal stream at scratch PT initialization |
| Final-logit soft cap | `logit_softcap: 15` | Positive finite cap, or `null` for uncapped FP32 logits |

Pin the rendered `model_config` and native PT argv. Warm SFT must use the exact PT checkpoint and optimizer state without reinitializing either projection family. Standalone `sft` and `rl` manifests inherit the pinned parent's settings; any supplied `model_treatment` entries must match the parent. To change a treatment, register a new scratch comparison rather than retuning a saved checkpoint. These overrides leave the native parameter and matrix ledger unchanged; time and memory can still differ.

Use D01 to qualify graph, ledger, ordinary and ragged cache parity across PT, warm SFT and reload. Check regenerated rotary buffers or raw-to-effective logits, not just weight keys. For initialization changes, check both treated and untouched draws. The C10 FA3 qualifier covers registered 32-, 64- and 128-wide heads without model treatments. Qualify the exact selected path.

Use the [D01 defaults probe](diagnostic-toolbox.md#starter-defaults-probe) on pinned snapshots and the same frozen development tokens to compare relevant-token mass and lag, projection input and output RMS, and raw/effective logit compression and ties. Pair that with [D03 named gradients](diagnostic-toolbox.md#named-warmup-gradients) during the registered warmup window, including group settings and skips. Compare feature RMS at preregistered checkpoint boundaries; the snapshot probe does not observe the live training microbatch. Use D02/D04 for exact consumed tensors, masks and comparable loss. None of these checks substitutes for the unchanged greedy readout.

Before scoring, register the objective, rival explanation, expected mechanism signal and acceptable quality or resource trade-off. Register strata in advance; annotated constraint distance is a question-text proxy, not attended token lag. Repair invalid controls, reject contrasts that miss their objective, and repeat an inconclusive pair only if the answer would change the decision and the reserve allows it. The coordinator records what to keep, replace, remove or defer. The ladder's one-point spending rule is not a blanket cutoff for these trials.

### Seeds, splits and promotion rules

- Use `base_train --seed 42` for the primary comparison and 137 and 271 for paired initialization replicates. The seed applies on every rank; it does not reshuffle catalog splits or change packing. Keep rank layout fixed within a pair and record seed, precision/backend, optimizer state rules and update endpoint. A stock `--resume-from-step` restores optimizer and step but resumes data from an approximate row-group cursor. Do not substitute a resumed job for a fresh run in a comparison that needs the exact initial stream.
- Fingerprint the released `data/val` files (638 items: arithmetic 200, GSM8K-easy 147, Python-math 200, MBPP-easy 91). Before scoring, sort each subset by `SHA256('cs433-exp-v1-audit|' + family + '|' + subset + '|' + id)` on UTF-8 bytes, breaking hash ties by ID. Reserve the first `floor(n/4)` items for the untouched audit: 50/36/50/22, or 158 total. The other 480 are for development. Keep evaluation-only JSONL copies outside `data/val` with the original family filenames, unmodified rows in original file order, and pinned membership and file hashes. Have the audit owner keep audit scores closed and set a development-ID allowlist before launch.

  During adaptation, point the fixed evaluator's `--suite` only at the complete development panel. Keep default evaluation settings, including batching and the original prompts and solver. Leave `--max-problems` off and disable `chat_sft` inline release scoring (`--val-every -1`). Use native and [separately screened D04 loss diagnostics](diagnostic-toolbox.md#screened-sft-loss-after-rl) to investigate behavior, not to rank checkpoints. Wait until candidates, checkpoints, thresholds and claims are frozen before scoring the full released suite.

  For PT, keep the native loss curve separate from the [cross-shard D04 diagnostic](diagnostic-toolbox.md#cross-shard-pt-diagnostic). The exact scan supports the stock roster and sampled fifth-shard rows as document-disjoint from focused PT and the canonical tokenizer feed under the implemented keys. Stock only covers first shards; the broader stratified candidate samples active train and is not a holdout. Neither result establishes family separation, checkpoint ancestry or a model benefit.

  The internal SFT validation mix is not independent after RL. The [README audit](../README.md#focused-math-and-python-corpus) found that 435 of its 1,392 records match the fixed RL training pool exactly or after whitespace normalization and 439 share exact assistant conditioning (receipt `da75b492d09359bb`). These are training-pool matches; the check did not measure observed rollouts or overlap with the released evaluation suite.

  For a completed, accounted RL run, use the frozen D04 masked-loss comparison against its exact SFT parent. Report the stock control as intentionally leaky and the screened results by evidence scope. The current screened stream has only four recognized MBPP-family rows and no recognized math-family rows. Most rows are family-unresolved, so neither an aggregate loss gain nor a math loss gain establishes family-held-out transfer. D05 development, audit and final scoring are unchanged.
- Use the official [`aggregate_scores`](../tasks/eval_suite.py) macro: each subset has one quarter of the weight. Report every subset and family, wins and regressions on common IDs, and 95% paired stratified item bootstrap intervals (10,000 draws, analysis seed 8128). Give seed-specific estimates and, for replicated evidence, an equal-weight mean over the preregistered paired seeds. For each bootstrap draw resample within subsets and reuse the same IDs across arms and seeds; report spread over seeds separately. The item interval does not quantify training-seed uncertainty or undo checkpoint selection.
- Before scoring, preregister the matched actions, seeds, intended transfer comparison and criteria for more spending. Use an independent paired seed if a close result could change the decision. A floor, tie or reversal limits what the small models tell us; it does not settle the direct target-scale comparison. Bind replications to native training ancestry. A `standalone_metadata_diagnostic` from `paired-eval` does not establish separate initializations.
- Register checkpoints and reference IDs before seeing development scores. Freeze the eligible set before opening audit scores. Choose the feasible seed-42 checkpoint with the highest official development macro calculated from exact subset counts. Break exact ties first by lower realized lineage FLOPs, then by stable checkpoint ID. The hardware requirements determine feasibility; they don't break ties. A small or unreplicated gain, or one concentrated in a single family, still counts.
- Freeze the winner and check its preregistered distinct reference. A challenger uses same-rung C0, a winning C0 uses same-rung C1 if present, and an SFT or RL intervention uses the same-parent baseline. If a rung has C0 but no C1, choose the alternative before development scores, for example C8 at the allocation anchor or C5 or C9 in a recurrence bundle. Bind both endpoints to archived attempts, completed results, checkpoint IDs and metadata digests. A same-rung pair matches the planned PT cap (or explicit position endpoint) and scoring-stage endpoint; realized FLOPs can differ. A same-parent pair names the same parent ID and metadata digest. Use the tokenizer and byte map pinned in the focused lock throughout selection.

  Keep the same winner and report no paired audit if the optional reference is absent, ineligible or can't be authenticated from its archives. Do not substitute a reference or rescore the winner to authenticate one. For a verified pair, run that one comparison on the 158 untouched items using the frozen scorer, tokenizer and layout. Report the audit separately from the full released suite. Neither changes selection.

One MBPP flip moves the 22-item audit MBPP score by about 4.55 points and the macro by 1.14 points. Report the audit as a single confirmation check. Pin one evaluation device, precision, backend, rank count and default batch size 256 for the freeze set and the audit pair. BF16 batched logits can differ from individually evaluated logits. Pin training layout separately. Before freeze, use only panel membership and digests; an item whose candidate outcome has been inspected is no longer blind.

## 4. Post-training: same parent, then decide what to buy

### Supervised fine-tuning

For the initial SFT comparison, start each branch from the same explicit PT checkpoint using `--source base --model-tag ... --model-step ...`. Give each its own `--output-tag`. For extra SFT versus RL, both branches instead start from one SFT checkpoint. Keep the chat framing and original catalog text. Apply the assistant loss mask, excluding user tokens, tool outputs and padding.

The V9 exposure layout uses `--max-seq-len 1024 --batch-size 32 --device-batch-size 2` on one rank (16 microbatches/update) and `--val-every -1`. Charge `F_model × 32,768 × completed_updates`, including padded and masked positions. Log assistant positions, complete checked examples, truncation, padding, uniqueness and repeats separately. With shorter SFT rows, use the model-config context for `F_model` and the actual SFT `batch_size × max_seq_len` for positions.

[`chat_sft`](../scripts/chat_sft.py) can stop when the first rank exhausts its roster. At one microbatch per update, prefetch can leave the saved step one short. Keep accumulation >1, replay the rank layout, and check realized steps before using a run as a matched endpoint.

For the arena use identical replay-qualified V9-quarter inputs, layout and completed updates. V9/127 below is the full-roster reference for target-scale SFT. For a strict total-cap comparison, reserve the SFT charge before buying whole PT updates. An iso-SFT-FLOP comparison across different architectures must account for differing exposure and confirm both packing endpoints.

| SFT treatment on C0 | Updates | Padded positions | FLOPs | Interpretation |
|---|---:|---:|---:|---|
| V9 reference | 127 | 4,161,536 | 3.220e15 | Corrected stock exposure: 19,000 distinct complete source-row locators and 2,625,350 supervised positions. |
| Coverage mix, short | 127 | 4,161,536 | 3.220e15 | Cap the 177-update coverage mix at the same cost as V9; replay first. Tests reweighting, not the claim of complete coverage. |
| Coverage mix, earlier measured horizon | 177 | 5,799,936 | 4.488e15 | Delivered 20,729 checked TinyGSM originals before the complement correction. Replay against the current data; compare with the same coverage mix at 127 on development to measure the value of more updates. The different paid positions rule out an optional paired audit under the current gate. |
| Complement expansion versus repetition | 353 each | 11,567,104 each | 8.951e15 each | Compare fresh complementary coverage against repetition at equal paid compute. Carry these branches only if 177 is informative and both planned rosters actually replay to the same endpoint. |

For coverage, set all existing V9 weights to `1` except `focused_tinygsm_complement_v9:0.0047651042242467939` (retain order); obtain V9 verbatim from the lock. For the proposed 353-update pair, the **repeat** roster duplicates each component of the coverage specification, including `complement:f,complement:f`: the stock [mixture builder](../tasks/registry.py) creates the same fractional prefix twice, whereas `complement:2f` would select a longer distinct prefix. The **expansion** duplicates the same non-complement components but replaces the two complement entries by one prefix of `2m` originals, where `m=floor(f × complement_train_count)` (encode as weight `(2m+0.25)/complement_train_count` and verify the resulting count). This matches nominal counts before stock reshuffling and packing; it need not replicate the previously reported 353-update exposure exactly. Measure distinct/repeated originals and source-specific supervised positions for both arms, and back off to a common attainable cap if either runs out before 353. This composition comparison includes ordering induced by the stock shuffle; it is not an intervention fixing every tensor except the new rows. Contrast 177 vs 353 on an identical 353-capable roster only when estimating the value of a longer schedule alone. Keep architecture-selection SFT fixed and these portfolios on one parent; do not change response format, context or the optional Magicoder lane at the same time.

The builder adds the validation task once per mixture entry: the repeat arm lists the complement twice, the expansion once. Compare BPB only on a separate frozen stream with identical packing and positive-byte target masks, or label native BPB values incomparable and use the paired official greedy outcomes. Terminal native BPB runs even with periodic BPB disabled. Budget its time separately from training.

Use `--load-optimizer 1` with a valid parent optimizer shard per rank where the primary comparison can support it; missing shards are an admission failure, not an uncontrolled fresh-start fallback. The script restores the group state and resets group LRs to SFT setup values before applying `--init-lr-frac 0.8 --warmup-ratio 0 --warmdown-ratio 0.5 --final-lr-frac 0`. It does not reuse the final pretraining LR or apply the pretraining batch LR correction; inspect effective inherited hyperparameters and decay fields rather than assume every optimizer field is reset. Muon momentum ramps 0.85→0.95 over 300 updates. Use capped endpoint schedules so LR progress is computed from the intended endpoint, and record when prefetch approximates progress or the roster truncates a schedule. Do not compare prefixes of differently cooled schedules as if only cost differed. If SFT destabilizes, run one same-budget `--load-optimizer 0` comparison (optimizer-state mechanism; record non-LR metadata differences), or compare `--init-lr-frac 0.4` with `0.8` for logged LR-related failures, not both changes at once. A final checkpoint may be an earlier saved point only if the exact schedule, step and parent can be reproduced. `--save-every` is a checkpoint interval, not a schedule.

The manifest runner pins `embedding_lr=0.3`, `unembedding_lr=0.008` and `matrix_lr=0.02` for initial and extra SFT. For the half-initial-LR diagnostic, render `action="sft"` twice from the same `base:tag:step` PT result with `selection_bound=true`, V9/127, `sft.device_batch_size=2` and `sft.init_lr_frac=0.4` versus `0.8`. Copy the source revision, cache, lock, candidate, seed and layout. Set `parent` to `{result:{path,sha256}, checkpoint_id, metadata_sha256}` from the completed PT runner receipt. Give each fresh fork a distinct `run_id`, `evidence_dir` and `sft.tag`; register each as the other's terminal SFT reference before scores. If reusing a matched V9 control, retain its original reference. Use the same optimizer-state rule in both arms (`load_optimizer=1` with the stock shards; `0` for both from AdamW PT). This forks PT without rerunning it and produces a completed SFT result usable as an explicit fixed-RL parent. On C0 the added charge is `3,220,412,224,241,664` FLOPs per arm. Record per-source masks and valid-target counts per microbatch; the loss averages masked means within each microbatch.

If evidence implicates optimizer carryover, reuse the same-parent recipe above and compare only `sft.load_optimizer=0` versus `1`, with identical V9/127, LR schedule and masks. Warm load restores moments, AdamW bias-correction age and non-LR group fields (including the tiny final PT Muon decay); SFT resets LRs and schedules momentum. This is a state-policy comparison, not just a momentum-buffer ablation. One C0 sibling costs `3,220,412,224,241,664` additional model FLOPs if the other already qualifies. Use half LR instead if the symptom is rate-specific; use coverage/127 if it concerns supervised composition. Don't combine those changes. Same-roster 127 versus 177 remains a development dose/schedule comparison even though it cannot authenticate an optional paired audit.

Use identical rank count/order across each warm-starting base/SFT pair; the stock warm-start state is rank-sharded and shape-indexed. If hardware forces a different `NPROC`, do not assume the old shard layout loads correctly. Rebuild the paired parent with the new layout or define a new comparison with `--load-optimizer 0` on **both** SFT arms; redo exposure and report the change. The 127/177/353 exposure findings are one-rank results, not defaults for all `NPROC`.

### Target-scale RL allocation

Every candidate in an arena round goes through both fixed RL domains. This section covers later target-scale allocation branches against a no-RL SFT parent. Review [D06 frozen-pool evidence](diagnostic-toolbox.md#before-authorizing-rl-frozen-pool-credit) for the exact parent and reserve enough lineage FLOPs and time. The frozen-pool result does not establish credit at positive LR during training.

Preregister `(math,code)=(2e6,0)`, `(0,2e6)` or `(1e6,1e6)` from the **same** parent. At d12 the course `1.35F` prior prices 2e6 tokens at `2.089e15` FLOPs and a larger `(1e7,1e7)` at `2.089e16`. Authorize the larger arm only after a development gain and verified bound. Compare **actual RL ledger costs**; equal requested tokens are not necessarily equal FLOPs. Code-only versus mixed changes the code seed (`1234 + index among active domains`), so it is a policy/stream comparison. Compare against the same-parent no-RL checkpoint and, for allocation, against the extra-SFT sibling priced from actual RL FLOPs. Do not promote on sampled reward alone.

For the allocation comparison, fork extra SFT from the same `sft:tag:step` parent and metadata digest used by RL. Keep its layout, use a unique output tag and leave scoring off during training. Give `sft.rl_cost` the reconciled RL sibling so the runner can buy whole updates and report the unspent shortfall. Primary SFT explicitly supplies `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --init-lr-frac 0.8 --warmup-ratio 0 --warmdown-ratio 0.5 --final-lr-frac 0`. `chat_sft` saves arguments before inheritance, so a manually omitted unembedding flag can fall back to `0.004` from a parent that recorded `null` despite using `0.008`. With `load_optimizer=1`, extra SFT continues the parent's optimizer state but resets group LRs. Fixed RL uses fresh state, its own groups and its token schedule. This compares complete continuation policies.

To render the fixed-RL allocation pair, set `PARENT_RESULT` to the completed `train` or `sft` result that contains the selected SFT parent, `PARENT_ID` to its exact `sft:tag:step`, and `GSM8K_FINGERPRINT` to the built official GSM8K RL stream's fingerprint. Choose a fresh absolute `FOLLOWUP_DIR` outside the cache and pinned inputs. Set `V9_MAX_COPIES` to a positive bound based on measured V9 packing and CPU time. Run from the repository root:

```bash
python - "$PARENT_RESULT" "$PARENT_ID" "$FOLLOWUP_DIR" "$GSM8K_FINGERPRINT" "$V9_MAX_COPIES" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

result_path = Path(sys.argv[1]).resolve()
parent_id, root, fingerprint = sys.argv[2], Path(sys.argv[3]), sys.argv[4]
result_bytes = result_path.read_bytes()
result = json.loads(result_bytes)
plan = json.loads(result_path.with_name("attempt.json").read_text())["plan"]
checkpoint, = (ck for ck in result["checkpoints"] if ck["checkpoint_id"] == parent_id)
parent = {
    "result": {"path": str(result_path), "sha256": hashlib.sha256(result_bytes).hexdigest()},
    **{key: checkpoint[key] for key in ("checkpoint_id", "metadata_sha256")},
}
spec = {key: plan[key] for key in (
    "schema_version", "source_revision", "cache_dir", "lock_sha256",
    "candidate", "seed", "layout", "lineage_cap_flops",
)}
tag = parent_id.split(":")[1]
spec.update(action="rl", parent=parent, reference_checkpoint_id=parent_id,
            run_id=f"{tag}_rl_math", evidence_dir=str(root / "rl-evidence"),
            rl=dict(tag=f"{tag}_rl_math", math_tokens=2_000_000, code_tokens=0,
                    sft_v9_max_copies=int(sys.argv[5]),
                    data_fingerprints={"gsm8k": fingerprint}))
root.mkdir(parents=True, exist_ok=True)
with (root / "rl.json").open("x") as f:
    json.dump(spec, f)
PY
python -m scripts.experiment "$FOLLOWUP_DIR/rl.json"
```

For a code or balanced probe, pin `tinygsm` and `mbpp` whenever `code_tokens` is positive, plus `gsm8k` whenever `math_tokens` is positive. Do not infer the extra-SFT budget from requested tokens or copy a bare number from a different sibling.

Set `RL_RESULT` to the absolute path of the completed RL sibling's `result.json`. Use its actual charge to price the extra-SFT control. The planner replays intact, ordered copies of V9; use the `repeat` recipe only for the coverage mix.

```bash
RL_RESULT_SHA256=$(sha256sum "$RL_RESULT" | cut -d' ' -f1)
jq --arg root "$FOLLOWUP_DIR" --arg result "$RL_RESULT" --arg pin "$RL_RESULT_SHA256" \
  '(.parent.checkpoint_id | split(":")[1] + "_extra_v9") as $tag
   | del(.rl) | .action="sft" | .selection_bound=true | .run_id=$tag
   | .evidence_dir=($root+"/sft-evidence")
   | .sft={tag:$tag,recipe:"v9",device_batch_size:2,load_optimizer:1,
           rl_cost:{path:$result,sha256:$pin}}' \
  "$FOLLOWUP_DIR/rl.json" > "$FOLLOWUP_DIR/sft-draft.json"
python -m scripts.experiment "$FOLLOWUP_DIR/sft-draft.json" \
  --plan-rl-sft-replay "$FOLLOWUP_DIR/sft-replays" > "$FOLLOWUP_DIR/sft.json" &&
python -m scripts.experiment "$FOLLOWUP_DIR/sft.json"
```

The CPU planner tries intact copies of V9 until one reaches the endpoint. Each attempt is capped at `paid_steps × accumulation + 1` microbatches per rank; the final prefetch is not an update. Budget the CPU time in `replay-plan.json`. Report the pair infeasible if the copy bound is reached or the sibling's RL charge cannot buy one whole update. Report any unspent charge and repeated placements separately from distinct originals.

Use the fixed course RL pipeline. Run `python -m scripts.prepare_data --rl`, then `python -m scripts.chat_rl --source sft --model-tag "$SFT_TAG" --model-step "$SFT_STEP" --output-tag "$RL_TAG" --math-tokens 2e6 --code-tokens 0` for the math probe. Substitute only the declared token amounts and run IDs/steps. Fixed [`chat_rl.py`](../scripts/chat_rl.py) / [`rl.py`](../nanochat/rl.py) use 16 problems globally/update and 16 samples/problem, temperature 1.0/top-k 50, a cap of 256 generated positions, fixed rewards and group-mean REINFORCE, fixed Muon/AdamW and linear decay from 0.01 times the baseline group LRs. `NPROC` must divide 16. `--source rl` adds a ledger stage and starts new streams, counters and optimizer state. Keep the RL data, rewards, optimizer and algorithm unchanged.

Before each 16-problem update, the scheduler picks the eligible domain with the least completed fraction (math wins a tie). It debits the rank-summed length of the prompt, completion and any appended `assistant_end`, including forced tokens. Each cap can overshoot by strictly less than the final update's debit. Charge one prefill per problem plus 16 decodes per active step (at context `p+t+1`) and `F × Σ inputs.numel()` over the sorted, shifted, padded policy batches. Measure runtime separately: ragged generation physically advances idle rows as well. Use the deterministic bound below for budgeting, rather than the `1.35F` prior.

The LR multiplier is `1 − min(1, (done_math + done_code) / (request_math + request_code))` **after** debit, before `optimizer.step()`. One domain can overshoot enough to exhaust the combined LR budget while the other remains open; later updates in that domain then cost FLOPs at zero LR. A one-step run that meets the total budget also updates at zero LR. For each actual update record domain, exact rank-summed debit, padded policy positions, generation charge and reconstructed LR. Per domain report positive-LR updates, nonzero-advantage unmasked targets, and how many positive-LR updates had any such targets. Use passive observation of the actual fixed run as described in [D06](diagnostic-toolbox.md#d06-fixed-rl-probes) for fields not in stock logs; a frozen-pool diagnostic is not evidence about the actual trajectory. If one domain has no positive-LR updates with reward credit, treat that domain as a rollout/accounting observation, not evidence about training value. If the actual credit trace is unavailable, mark it unknown rather than infer it from mean reward. This diagnostic does not override score-first selection of an otherwise feasible checkpoint.

Before launching final RL, render prompts with the fixed tokenizer over **every built row of each active official stream**, before runtime-dependent checkability or reference execution. Record per-domain `p_min`, `p_max` and source fingerprints; exclude a row only if it is provably impossible for the fixed stream to admit it. In particular, TinyGSM's reference execution can time out on one host and succeed on another, so observed checkable-only extrema are diagnostics, not hard bounds.

For each domain the deterministic step bound is `ceil(requested / (256 × (p_min+1)))`: there are 256 rows each with at least one answer or appended terminal token. A step debits at most `256 × (p_max+256)` tokens and charges at most `16 × generation_flops(model,p_max,16,256) + F × 256 × (p_max+255)` FLOPs. Multiply each domain's step and FLOP bounds and sum across domains. If it is too loose, reduce the requested tokens or reserve more headroom; use only proved tighter bounds, or omit RL. Recompute the realized ledger from actual step lengths and verify the terminal child's ancestry.

Predeclare the exact in-cap `sft:tag:step` parent as the no-RL fallback. The current selection runner publishes only the terminal RL checkpoint. An intermediate save can support an accounting check, but it isn't a selectable endpoint through this route. Never submit over the cap. Discarded descendants count as exploration; a checkpoint that inherits them also inherits their cost.

## 5. Final spend, execution and evidence

**Budget portfolio.** On C0, the `1.80e18` pretraining endpoint is `1.799779354549420032e18`; 177 SFT updates add `4.488291052683264e15`, leaving `1.195732354397896704e18` of unused lineage allowance. The longer plan uses 6,654 C0 pretraining steps (`2.699669031824130048e18`), with about `3.00e17` uncommitted before post-training. Its 177-update SFT child uses `2.704157322876813312e18`, leaving `2.95842677123186688e17`. A concrete exact-total allocation comparison is `6,654 PT + 353 SFT` versus `6,665 PT + 177 SFT`, both `2.708620256352927744e18` on C0: eleven PT updates buy the same positions/cost as 176 SFT updates. Use the same SFT composition with replay-confirmed room for both lengths to claim an allocation effect, while independently cooling each endpoint; otherwise it is a comparison of bundled recipes. The extra 50 updates from 127 to 177 cost `1.268e15` (about three C0 PT updates), while `+2.0894e16` for 10M+10M RL is only a prior. Compare different pretraining parents only for a deliberate allocation comparison; do not count exploratory siblings toward the selected lineage. Consider moving the pretraining ceiling toward `2.95e18` (at C0, at most 7,271 steps or 3,812,098,048 targets before post-training) only with sustained paired gains, defensible exposure, a strict SFT/RL maximum and rounding/reconciliation margin, and enough physical reserve for a full rebuild. Leave budget unused if those conditions fail.

We observed an RTX 4070 Ti with 12,282 MiB locally. Confirm the allocated GPU types, wall limits, speed and storage before launching; course references to Gnoto/SCITAS don't establish any of them. Check disk space for raw data, built outputs and spill. Pin the operator's calendar, including CPU availability and queue or placement time. Charge all allocated GPUs for occupied time, including idle waits, and round up to scheduler granularity.

Use the [arena quote](#architecture-arena) for the small-model slate and [receipt-backed quotes](diagnostic-toolbox.md#receipt-backed-spending-quotes) for target-scale confirmation. Price startup, compile, data waits, checkpointing, validation, fixed RL and scoring on the actual layout.

For each possible winner, reserve three separate scorer jobs: full-panel scoring of the original checkpoint, full-panel scoring of the fresh checkpoint on the original evaluation layout, and offline acceptance of the package on the exact A100 grader layout. Price packaging and fresh preparation and training separately. If you plan to run a paired audit, book both the winner's and reference's audit jobs and debit them against the same remaining budget. Plan for a full restart of one at-risk job. Compare the scenarios for different winners and restart points separately rather than booking them as simultaneous work.

Leave missing measurements or bookings unpriced. Quotes and bookings cannot qualify a package: the A100 run still has to meet D07. When a quote only covers PT and V9, price fixed RL and scoring separately before launch review.

Set `cache_dir` to the prepared cache before rendering or approving a manifest. The template path `/tmp/cs433-focused-cache` is only an example; point the run at the cache that contains the intended built data and tokenizer.

<a id="launch-manifests"></a>

Render these [C0](../configs/plans/step4-c0.json) and [C1](../configs/plans/step4-c1.json) target-scale templates from the repository root:

```bash
rev=$(git rev-parse HEAD)
for arm in c0 c1; do
  jq --arg rev "$rev" '.source_revision=$rev' "configs/plans/step4-$arm.json" > "$arm-p025.json"
  python -m scripts.experiment "$arm-p025.json"
done
```

For a one-arm confirmation, render `configs/plans/step4-c0-solo.json` with the same `jq` filter instead. It shares the C0 run ID, checkpoint IDs, schedule and stage capture with the paired template.

For a higher common rung, use `PT_CAP` and `RUNG` from §2 (`500000000000000000`/`p050`, `1100000000000000000`/`p110`, `1800000000000000000`/`p180`, or `2700000000000000000`/`p270`). Set `ARMS=(c0 c1)` for a pair or `ARMS=(c0-solo)` for the single-arm fallback:

```bash
rev=$(git rev-parse HEAD)
for arm in "${ARMS[@]}"; do
  graph=${arm%-solo}
  other=c0; if [[ "$graph" == c0 ]]; then other=c1; fi
  name="${graph}_${RUNG}_s42"
  jq --arg rev "$rev" --arg name "$name" --arg ref "sft:${other}_${RUNG}_s42_v9:127" \
    --argjson cap "$PT_CAP" \
    '.source_revision=$rev | .run_id=$name | .evidence_dir=("runs/"+$name)
     | .pt.tag=$name | .pt.cap_flops=$cap | .sft.tag=($name+"_v9")
     | if has("reference_checkpoint_id") then .reference_checkpoint_id=$ref else . end' \
    "configs/plans/step4-$arm.json" > "$name.json"
  python -m scripts.experiment "$name.json"
done
```

Use `prepare` for a fresh cache and `train` for fresh PT followed by the registered SFT branch. Use `sft` to fork a completed base or SFT checkpoint. Set `sft.steps` for an explicit endpoint, `sft.cap_flops` for an independent budget or `sft.rl_cost` for the matched RL allocation.

Use `selection_bound=true` for any candidate you may select; a manifest with a preregistered `reference_checkpoint_id` defaults to it. It arms the existing consumed-tensor observer through the resolved terminal step of every PT/SFT stage and the runner pins each rank's receipt in the completed result. For timing-only native argv, set `selection_bound=false` and omit `observe.consumed_max_steps`; the tensor observer is off. `pt.observe` and `sft.observe` may still add bounded `telemetry: {"start": ..., "steps": ...}` or opt into a terminal `consumed_max_steps` equal to the resolved endpoint. SFT supports `v9`, `coverage`, `repeat`, `expansion` (with `complement_train_count`), and `locked-aliases` (with an inline ordered `mixture` of active locked aliases).

The runner passes nondefault schedule overrides to the trainer and checks them in the checkpoint's `user_config`. For Muon pretraining, set `pt.muon_momentum_warmup_steps` to a nonnegative integer (`--muon-momentum-warmup-steps` in the trainer). Use 40 if LR warmup is 40 updates, or 0 to skip only the momentum ramp. Omit the field or set it to 400 for the inherited schedule. The trainer records the effective ramp length and reuses it on resume. The other schedule fields are `pt.warmdown_ratio` (finite `[0,1]`, default `0.65`) and `sft.init_lr_frac` (finite `(0,1]`, default `0.8`). These settings do not change the graph or the charged positions.

Use the runner's completed `result.json` as the checkpoint source for later actions. In `parent` for a continuation or `checkpoint` for `evaluate`, use `result: {path, sha256}`, `checkpoint_id` (`stage:tag:step`) and `metadata_sha256`. Score the registered endpoint.

Use `evaluate` only for development. Score the complete 480-item panel with the unchanged scorer in a network-disabled environment. The audit and full panels stay outside this runner.

Check protected files against the course revision with the [upstream streaming builder update](https://github.com/epfml/CS433-project-build-your-own-llm/commit/a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0).


### Coordinator-led run loop

The coordinator decides what to buy, watches each job, and records why it continued or stopped. Before launch, register the question, matched control, exact endpoint and what result would change the next decision. Use the phase quote to set wall-time, disk and progress limits, allowing for startup, compile, BPB and saves. Have someone other than the launch operator review the manifest, course compliance, compute charges and reserve. Don't launch without that review and someone to watch the job.

For each hyperparameter trial, register the contrast with the exact resolved group settings, not just the CLI flag being changed. A round can register several contrasts at once: share a control where its settings genuinely agree across the comparisons, and cross two treatments in a factorial design when the question is whether they interact. Price every added arm, confirm the shared control matches each comparison, and keep each result interpretable. Extra arms are supporting work; they don't replace a candidate on the arena roster.

Mark the warmup, momentum and warmdown boundaries relevant to the hypothesis and choose the D03 window before seeing loss. Record what each contrast changes together (for example, PT warmdown also changes Muon momentum and the LR-dependent decay applied per update). Live evidence can justify stopping or inspecting a transition. It cannot authorize a retune or replace the matched development readout.

From the repository root, after the required reviews and the user's explicit approval for Step 5 execution and its exact scope, the launch agent starts only the action authorized by the coordinator:

```bash
PYTHONUNBUFFERED=1 python -m scripts.experiment "$MANIFEST" \
  --execute --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256"
```

Add `--allow-downloads` only for `prepare`, or `--isolated-offline` for `evaluate` and `rl` once isolation is in place. Keep a terminal or job handle that can interrupt the runner.

Check startup and first progress, then at least every five minutes and at schedule transitions, stage changes, validation, saves and exit. Check disk, placement and time left every 30 minutes. Use `tail -F "$EVIDENCE/base.log"`, then `sft.log`; verify the reported layout and the SFT optimizer load. For other phases read the applicable `runtime-layout.log`, `official.log`, `capture.log`, `rl-preflight.log`, `rl-capture.log` or `rl-seal.log`.

If the manifest includes a [D03 window](diagnostic-toolbox.md#d03-stability-and-systems-telemetry), read complete lines in `base-metrics.jsonl` or `sft-metrics.jsonl` as they appear. Check loss sums, target counts, optimizer calls, actual group settings, scaler skips where applicable, slowest-rank times and CUDA memory. The window starts at the registered zero-based index and samples at most 200 attempts. By default it does not sample gradients or parameter movement. Set `observe.telemetry.update_elements` only when the decision needs that evidence; the native probe samples the first tensor in each optimizer group on rank zero. Keep its timing separate from observer-off measurements. A clean sample doesn't establish stable updates across the whole run. After the file closes, summarize it with D03 `telemetry --metrics`; with only stdout, use `telemetry --stage base_train --log` (or `--stage sft`).

Only the coordinator clears a hold; the launch operator can stop a job immediately for a verified input, layout, parent, mask or ledger mismatch, resource limit, OOM, persistent nonfinite loss or stalled progress. Allow for known compile, validation and save phases. Interrupt the runner with Ctrl-C or SIGINT/SIGTERM; this ends the attempt, not a resumable pause. Don't retune an active job.

Save the manifest, approval, logs, receipts and checkpoint files, including for failed attempts. Charge executed work to exploration even if it produced no eligible checkpoint; mark the charge uncertain if the ledger cannot establish it. Redo an invalid attempt with fresh tags and evidence paths, keeping the same settings and parent or fresh start. Register changes to schedule, layout, exposure, seed or endpoint as a new comparison.

Close the round by reconciling its endpoints and matched controls with [D05 `paired-eval` and `after-round`](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty). Before the next round:

1. **Analyze.** Identify what the matched results support, which rival explanations remain and what evidence would separate them.
2. **Review the analysis.** An independent reviewer challenges the findings and recommendation.
3. **Implement the findings.** Record any changes to the plan or code and which earlier results still apply. Keep the original manifests and results.
4. **Audit the implementation.** A separate reviewer checks the changes against the analysis, controls and course rules.
5. **Optimize.** Benchmark relevant hot paths on small representative cases and check that behavior is unchanged. Review optimization changes before handing off to bug hunters.
6. **Hunt bugs independently.** Have fresh agents check the reviewed implementation. Check each confirmed fix on the affected paths and have someone independent of the fix review it.
7. **Decide what to run.** The coordinator reviews the next roster, including any cuts, and decides whether to stop, run another comparison or freeze. Get independent review before spending more or opening the audit.

Observers report evidence. Only the coordinator authorizes the next action, and the launch operator stays within the user's approved scope.

### Freeze and release

Follow [D07](diagnostic-toolbox.md#d07-packaging-and-reporting) and course §§4/5.3.7. Keep the development commit and freeze receipt unchanged. After freeze, write the winner's `runs/experiment.sh`; it takes training `NPROC`, rebuilds the locked data and fixed tokenizer in README order, prepares the fixed RL pool only if used, and trains from scratch. Pin a descendant release revision that adds the runner without changing executable training or scoring inputs. Use D07's `official-eval --panel full` with the freeze to capture the frozen `stage:tag:step`, then package that same checkpoint with `scripts.make_submission`, the committed runner and the completed data card.

Reproduce from a fresh `NANOCHAT_BASE_DIR` with the evidenced training rank/batch layout. Verify the locked sources and tokenizer, exact stage and parent inputs, charged positions and FLOPs. Compare native captures separately; observer destinations, ledger UUIDs and timestamps are not part of input equality. Score the reproduced weights in a separate full-panel run on the archived original evaluator layout and rank count, regardless of the fresh training `NPROC`. Qualify the package in another run: offline on one full, non-MIG CUDA A100-80GB at batch size 256, with default BF16 and the fixed SDPA path. Report off-layout results with their observed settings; they don't qualify the package.

Repair package or setup defects on the same winner. D07 can authorize only the next eligible arm in the frozen order, and only after independent stage-charge checks prove the winner is within the strict cap and the pinned package has an independently verified two-hour deadline failure or CUDA OOM on the exact grader layout. Keep development ranking and the untouched audit unchanged.

This fallback is optional. It exists only if declared and bound to the actual next eligible frozen arm, and usable only with a separate contingent reserve for the failed winner's attempt and the fallback's release jobs. The standard quote reserves a restart, not that substitution. Without both the frozen binding and the booked path, do not assume a fallback is available.

If an A100 is unavailable, report the backend used and mark A100 latency, memory fit and offline qualification unknown.

The [rubric](../project_description_BuildYourOwnLLM.pdf) assigns 30 points to performance, 30 to methodology, 15 each to analysis and the report, and 10 to reproducibility. Use the four core pages for the question and legal constraints, hypotheses and control, equal-FLOP rungs with model sizes and token and SFT/RL budgets, evidence for or against pilot transfer, and the final choice. Include paired official scores by subset, uncertainty, useful error and decontamination findings, and negative results. Show absolute and percentage compute, `C_data`, requested and realized RL domain tokens, and exploration outside lineage. Give runtime, limitations and fresh rebuild evidence. Put exact flags, seeds and the panel manifest, all exploration (including incomplete runs and discontinued target-scale comparisons), exposure traces and checker data, score ledger, data card and reproduction audit in the appendix. Keep released-suite observations separate from hidden performance.
