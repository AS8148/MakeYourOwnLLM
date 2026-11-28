# Experiment plan: spend compute where it improves greedy math and code

Which model and training schedule give the best greedy math and code score for the compute spent? First, compare architectures at matched realized pretraining FLOPs and record how many training positions each can afford. When the question is about a specific mechanism, compare at the same delivered positions to separate it from the extra exposure. Then compare spending additional lineage FLOPs on pretraining, SFT or optional, unmodified RL. Use language-model loss as a diagnostic and greedy scores to judge the result.

The [architecture shortlist](architecture-candidates.md#candidate-shortlist) defines C0–C11 and discusses the [2026 open-weight evidence](architecture-candidates.md#2026-open-weight-architecture-evidence). For the checks used here, see D01–D07 in the [diagnostic toolbox](diagnostic-toolbox.md).

## 1. Freeze what is not being studied

Train from scratch on permitted catalog inputs. Keep the catalog, tokenizer, official inference and evaluation, optimizer implementations and RL pipeline fixed under the [course handout](../project_description_BuildYourOwnLLM.pdf) and [starter README, §8](../README.md#8-rules-on-data-models-and-evaluation). Plan within the `3e18` lineage FLOP cap. The 5% noise tolerance doesn't add to the budget. The one-model package must complete fixed greedy evaluation offline on a single A100 in two hours.

Verify [`focused.lock.json`](../configs/data/focused.lock.json) SHA-256 `ad36aaa6bb6838c116a86b54971cf92c6a1de354fc0dce4e17212213521e9dba`. This lock includes the rebuilt CodeParrot broad and TinyGSM complement aliases. Keep earlier receipts with the lock each one names. The approved input pools are four FineWeb, 64 FineMath-4+ and 10 CodeParrot-clean shards. The [focused mixture](../configs/mixtures/focused.json) targets about 59.6/20.5/19.9% by fetched tokens; check delivered positions separately. Use `sft_mixture.spec` (V9) for comparisons that hold SFT fixed, and keep the fixed tokenizer and token-byte map. If a pin fails, verify or rebuild the affected alias without changing the pin.

Our control, C0, uses the unchanged d12 graph with focused pretraining and V9 SFT, under the layout and schedule below. The 8.87% in handout Table 2 came from released validation after FineWeb-only pretraining. A fresh run of [`runs/baseline.sh`](../runs/baseline.sh) would need its own row with the resolved recipe. To isolate the pretraining mixture, hold the C0 graph, delivered positions, schedule, V9 SFT and evaluator fixed. Neither the historical score nor the stock recipe supplies a C0 or hidden-suite result.

Report the checkpoint's lineage FLOPs, all executed exploration FLOPs, declared `C_data` and hardware time separately. Include the ledger and underlying counts, plus time for training, compilation, packing, validation, RL rewards, waiting and rebuild as applicable. A prefix checkpoint is charged only for the work that produced it. Later unused updates belong in exploration.

The four-shard **tokenizer input** is course-fixed; using four FineWeb shards for **PT** is our control. Catalog prefix sizes, focused routing and weights, seeds and loss probes are study choices. PT uses ordered per-shard shuffles rather than a global shuffle; the stock builder's source-local dedup is not global or semantic. V9 weights repeat copies and take fixed physical prefixes, not newly sampled subsets. Fetch weights and nominal rosters are therefore not delivered exposure. See [D02](diagnostic-toolbox.md#d02-data-and-token-exposure) for the checks that tie these settings to positions.

Baseline measurements are historical: stock d12 used 2,520 PT updates and microbatch 32, then roughly 85 SFT updates at the inherited global batch. The reported A100 times (about 99 minutes PT, three minutes SFT and one minute released scoring) do not price focused microbatch 2, V9/127, or release qualification. The current corrected PT and V9 receipts establish emitted exposure only, not throughput, losses, training consumption or scores.

### First checks before extra training

1. Freeze suitable D04 loss inputs and their limits before inspecting curves; keep D05 independent. A native validation curve remains useful for diagnosing a fixed recipe even when it is not a clean holdout.
2. Qualify the one-rank layout first. If memory permits, compare microbatch `2` versus `4` at fixed global PT/SFT batches and context (accumulation `256→128` / `16→8`). The charged positions are unchanged. Compare concatenated paid rows by update rather than raw digests of different batch shapes, and recheck SFT masks and endpoint: SFT averages masked microbatch means, so regrouping is not necessarily the same objective. Switch the full comparison only if observer-off timing or memory warrants it. Changing rank count also changes source/roster streams and shard compatibility.
3. Keep context `1024` as the control. The [bounded D02 replay](diagnostic-toolbox.md#bounded-pt-context-replay) found fewer crops and more complete worked math and broad code at `2048`, but fewer complete Web originals and different source shares. The [optional C0 context pair](#optional-c0-context-pair) tests whether those tradeoffs improve greedy scores at the same planned lineage budget. Qualify and price the pair before committing training time.
4. If the evidence calls for a post-training intervention, buy the [matched SFT state, LR or coverage control](#supervised-fine-tuning) that answers it. Leave extra PT optimizer or architecture arms behind the release reserve; the [64-wide head contrast](architecture-candidates.md#starter-defaults-we-carry-forward) is optional. Fund fixed RL only after its [own admission checks](#fixed-optional-rl).

Native defaults are not quotes for these tests: fresh PT defaults to microbatch 32 and auto global batch (which would choose 512/512/256 sequences for C0/C1/C2 at context 1024); native SFT normally inherits the parent's batch and context. The focus manifest pins them explicitly. Changing global PT positions changes batch-scaled LR and decay, paid updates at a cap, and the schedule history, unlike a pure microbatch change.

## 2. Price the actual model and packed layout

Use [D01 compute and parity](diagnostic-toolbox.md#d01-compute-and-architecture-parity) on the available pilot backend. Take ledger estimates from [`GPT.estimate_flops`, `num_matmul_params`, `estimate_prefill_flops` and `estimate_decode_flops`](../nanochat/gpt.py). With width `d`, executed depth `n`, KV width `k = 128 × n_kv_heads` and either proposed FFN, count `N = n(2d² + 2dk + 8d²) + 32768d + ceil(n/2) × 12 × n_kv_heads + 24` and add `d` for C6's depth-read gate. Count reused matrices on every visit. Embedding and value lookups take memory without adding matmuls, so `6 × total params` doesn't give the charge. Use `F = 6N + 12d Σ_l min(T_model, W_l)` FLOPs per training position. Reconcile train, prefill and decode with the official checker and pilot paths for each selected graph. Qualify the target A100 separately under [D07](diagnostic-toolbox.md#d07-packaging-and-reporting).

Here `W_l` counts the maximum retained keys including the current token. C10's nine local slots have `W_l=257` for native left radius 256; the other three are full. This is a maximum-width training charge, not the causal average or physical kernel work.

Run [`check_flops.py`](../scripts/check_flops.py) on each selected graph. Use a short context for the CPU reference: at 1,024, math SDPA can count enough masked pairs to put measured prefill outside the 5% tolerance. Report that difference separately; do not inflate the causal ledger to match it. C10 additionally needs proof of the intended local windows on the actual native backend; a short CPU run does not exercise those boundaries. Verify production context, ordinary and ragged decoding, and backend memory separately. BF16 all-L remains the primary study layout.

If evaluation memory could change whether you fund a long rung, use the optional [D01 feasibility probe](diagnostic-toolbox.md#prospective-a100-feasibility-optional-before-freeze) when the target hardware is available. Use the exact graph and declare a mixed-length, 256-row batch. A typed allocator OOM on the intended A100 layout establishes a failure for that geometry and occupancy. Without those conditions, fit remains unknown. Use the phase times for this bounded batch only. The post-freeze public acceptance check still applies.

### Pretraining caps and candidate schedules

Fix `T=1024`, head width 128 and `--batch-size 512` globally, for 524,288 positions per update. Use `--window-pattern L` except in C10. Choose `--device-batch-size` from memory measurements and require divisibility by `device_batch_size × NPROC`. For a pretraining cap `C`, use `u=floor(C/(524288 F))` complete updates and record the unspent remainder (less than one update). The table gives **updates / billions of packed positions**, rounded for display. These are ledger projections; they do not establish throughput or backend admission. C10's table row is arithmetic only until native-window admission; the first proposed contrast uses 616 steps, not its cap-rounded 671.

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
| [C8](architecture-candidates.md#c8), optional anchor only | 10 × 640; 5:5; ReLU² 2560 | 499,386,264 | — | — | 4,201 / 2.203 | — | — |
| [C9](architecture-candidates.md#c9), conditional | 12 visits × 768; 6:6; 6 projection sets × 2, ReLU² 3072 | 773,851,824 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |
| [C10](architecture-candidates.md#c10), backend-gated | 12 × 768; 6:6; ReLU² 3072; SSSL | 710,233,776 | 671 / 0.352 | 1,342 / 0.704 | 2,954 / 1.549 | 4,833 / 2.534 | 7,250 / 3.801 |
| [C11](architecture-candidates.md#c11), reserve only | 12 × 768; 6:6; ReLU² 3072; 3 Laplacian heads/layer | 773,851,824 | 616 / 0.323 | 1,232 / 0.646 | 2,711 / 1.421 | 4,436 / 2.326 | 6,654 / 3.489 |

Compare the deeper, narrower C1 (`--depth 16 --aspect-ratio 40`) with the shallower, wider C2 (`--depth 8 --aspect-ratio 112`): their `F` values differ by about 0.43%, and the entire starter-graph shape changes. C0 and C4 match exposure and matmul FLOPs; C4 replaces the FFN and changes the input matrix geometry that Muon uses for its shape correction. At equal FLOPs, C3 changes K/V projections, value embeddings, gates and the number of training positions. If the scores move materially in either direction or profiling identifies a KV bottleneck, consider the [matched-position C3 comparison](#matched-position-mechanism-studies). Measure latency and peak memory separately from the stored KV width.

[C5](architecture-candidates.md#c5) and [C9](architecture-candidates.md#c9) are conditional fixed-depth reuse arms, not RL arms. They store 81,789,384 and 67,633,608 distinct matrix weights, respectively, versus C0's 110,100,936 (total stored parameters: 257,950,178 and 243,794,402 versus 286,261,730). All three execute 110,100,936 matrix weight uses per token and allocate twelve logical KV slots.

For C0, `N=110,100,936`, of which 24 smear weights are not included in the script's scaling denominator (block weights + head). The stock 2,520-update schedule gives 1,321,205,760 packed targets and `1.022417487255306240e18` model-estimated FLOPs. This is the focused length-replay reference horizon, not a cap, a full-horizon tensor check for the current alias or a focused-model score. At C0 `1.10e18`, `1.80e18`, `2.70e18`, targets/scaling parameter are respectively 12.91, 21.12, 31.69 (for C1: 15.26, 24.97, 37.46; C2: 14.22, 23.27, 34.91). Report both the scaling denominator and total resident parameters. Nanochat's nominal 12 tokens per scaling parameter sets starter tuning heuristics, not a course constraint or a measured optimum for this corpus.

### Anchor-only allocation probe

If the primary schedule and reproduction reserve leave room for one extra branch, run stock d10 (C8) against the planned seed-42 C0 at the `1.10e18` anchor before optional mechanism comparisons. Start both from scratch and let each finish its own schedule, including warmdown. Keep the locked four-shard mixture, tokenizer, rank/batch layout and V9 SFT exposure. C8's extra positions come from the same mixture. Use the common optimizer policy below, including C8's stock-d12-reference decay adjustment. Run this pair only at the anchor. If it doesn't fit, keep the existing fallback and report the allocation tradeoff as untested.

| Arm | PT updates | Packed PT targets | Realized PT FLOPs | Cap remainder | PT + 127-update V9 FLOPs if replay agrees |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0 | 2,711 | 1,421,344,768 | 1,099,910,241,249,656,832 | 89,758,750,343,168 | 1,103,130,653,473,898,496 |
| C8 | 4,201 | 2,202,533,888 | 1,099,915,169,661,714,432 | 84,830,338,285,568 | 1,101,993,383,577,255,936 |

Before the CodeParrot conflict correction, a length replay at one rank, two rows per microbatch and context 1024 reproduced the 1,321,205,760-target snapshot and reached both anchor endpoints (receipt SHA-256 `b463c89520ec3e2f7b708060bd908210fdc32f2770961f0a228b71b95b64e355`). Packed targets stayed near 75.6% Web and 17.0% math; Python went from 7.4% to 7.3%. From C0 to C8, distinct whole documents increased from 69,661 to 108,056 in broad FineMath and from 10,171 to 15,449 in broad CodeParrot. Neither broad alias repeated a fetch.

The counts stayed at 7,077 for worked FineMath, 26,182 for context FineMath, 67 for CodeParrot examples and 14,206 for CodeParrot context/logic. These aliases saw more repeats: worked FineMath rose from 2,432 to 22,400 repeat fetches. C8 asks whether reaching more broad data and repeating more curated examples is worth giving up d12 capacity. Replay both anchors on the corrected input before using the counts there.

This replay estimates exposure by source from document lengths. Use [D02](diagnostic-toolbox.md#d02-data-and-token-exposure) to pin source fingerprints, verify the common prefix and tensor milestones at the actual layout, and account for the **781,189,120-position** tail by source, including crops and repeats. The length estimates give no cross-source deduplication, payload check or consumed-tensor evidence. Reconcile the V9 packing and masks before comparing paired development scores by subset. The replay gives no training result, and matched nominal PT caps can leave different lineage charges.

The longer C8 schedule is the allocation we want to test. Report any shift in source shares, repeats or crops alongside correctness and validity by subset. Those shifts are part of the test rather than a reason to buy a matched-position C8. If the arms differ inside the shared prefix, find the first mismatch before interpreting the scores.

### Matched-position mechanism studies

**C0/C5/C9 depth sharing.** Start with the `2.5e17` PT rung on seed 42 if all three arms and the release reserve fit. Use the [C0 manifest](../configs/plans/step4-c0.json) layout for the concrete plan: one BF16 CUDA rank with PyTorch SDPA, two sequences per microbatch, global PT/SFT batches 512/32, context 1024, all-L and fixed vocabulary. Render and admit that layout before launching. If it is infeasible, reprice and freeze a new layout for the entire trio and replay SFT exposure before proceeding; do not change a single arm's microbatch. See the [common optimizer recipe](#common-optimization-recipe-and-its-scope) for PT LR, independent 616-update cooling and normalized decay. Reuse an existing C0 only if its graph, source/input pins, optimizer and schedules, actual tensor exposure, layout and endpoint match and its reference can be registered before scores are opened.

Each arm starts fresh, finishes all 616 PT updates and independently starts V9 SFT from its own exact PT parent. `sft.recipe="v9"`, `sft.steps=127`, `sft.load_optimizer=1` and `sft.device_batch_size=2` pin the shared roster, schedule length and warm-start rule. Keep the [SFT schedule and validation policy](#supervised-fine-tuning) unchanged; verify all 127 updates and matching masks before comparing. No RL enters this bundle; any later [fixed RL allocation test](#fixed-optional-rl) is a separate same-parent study.

| Charge | Each arm (C0, C5 or C9) | All three distinct arms |
| --- | ---: | ---: |
| PT, 616 × 524,288 positions per arm | 249,924,274,662,408,192 | 749,772,823,987,224,576 |
| V9 SFT, 127 × 32,768 padded positions per arm | 3,220,412,224,241,664 | 9,661,236,672,724,992 |
| PT → V9 SFT | 253,144,686,886,649,856 | 759,434,060,659,949,568 |

This Bash example renders the three seed-42 manifests without starting any jobs. It inherits the focused lock, cache, layout, PT/lineage caps, V9 settings and `selection_bound: true` from the primary C0 manifest. Use the same pinned executable revision for all three:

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

This standalone example pins C5 as C0's audit reference. If reusing the primary-ladder C0 with a preregistered C1 reference, retain that reference and register the recurrence contrasts separately on development. This reference choice does not prioritize C5 for execution or selection. If the reserve only fits one tied arm, preregister the pair using a measured feasibility or explicit storage objective, not a presumed ranking. Report the unrun pair as untested. Both tied arms face the same admission, replication and promotion criteria.

Before launch, use D01 on each exact graph. Check tied ownership, executed and distinct counts, strict reload and ordinary and ragged KV parity. After training, reconcile the D02/D04 tensors, positions, masks and ledgers. Register C5–C0 and C9–C0 for selection before opening scores, and preregister C9–C5 as a separate D05 development comparison. Reuse the archived C5 and C9 official rows and their individual D02/D04 receipts. Keep the freeze references unchanged: `exposure_matches` accepts only declared reference edges, so it cannot take the extra C9–C5 pair.

Rank eligible seed-42 checkpoints by official macro under the [freeze rule](#seeds-splits-and-promotion-rules), not BPB or diagnostic pass deltas. A tied arm reaching the one-point macro spending target versus C0 makes a same-rung replication worth pricing, not automatic. Replicate the matched bundle only if seed robustness of the **package** comparison would change the decision and the separately priced bundle fits after the release reserve. Use the same rule for C5 and C9; another seed at this rung cannot settle cheap-to-anchor transfer. A longer run requires separate adjacent-rung evidence and fresh matched schedules (`5e17`: 1,232 PT updates with V9 unchanged; then the `1.10e18` anchor). If ambiguity is in exposure, schedule, response fit, or conflicting controls, resolve the relevant ambiguity first; if the exact next contrast cannot be funded, stop and report uncertainty. Completed eligible checkpoints remain in the freeze set.

**Symptom ordering.** First reconcile D01 reload and D02/D04 consumed tensors and masks at the pinned boundaries. Compare D03 on the affected stage, including bounded PT telemetry pinned to the exact ancestor for a terminal SFT trial. Inspect reported optimizer skips and sampled nonfinite gradients or update norms around the actual schedule transition; a large finite norm alone is not an instability threshold, and a sample does not establish cause. Check [D04 per-domain progress](diagnostic-toolbox.md#d04-replay-resume-and-validation) on the same frozen tensor stream and at the same exact charged PT coordinate (or show observed brackets separately). If Python BPB improves but paired greedy validity worsens, investigate the exact D05 lost wins together with D02's mask, crop and answer-ending counts, not architecture or ranking by BPB.

In `after-round`, bind an ancestor window in `evidence.telemetry` using its receipt and hash, the ancestor training `run_id`, and `checkpoint_id`, `checkpoint_sha256` and `metadata_sha256` from the same entry in `stage_pins`. The stage pin also names the saved checkpoint and metadata files. For a terminal-stage window, use the ordinary receipt slot instead. Use the saved diagnostic run ID (or saved native `run`) and the same source revision. A stdout-only summary cannot establish skips or nonfinite updates. Preserve the D04 curve receipt hash and its freeze/checkpoint hash pairs when comparing domains; do not infer a missing same-FLOP observation by interpolating across separately cooled runs.

If those receipts implicate response fit or inadequate supervised coverage, price the [same-parent masked V9 versus coverage contrast at 127 updates](#supervised-fine-tuning) before funding graph work. Keep the exact parent weights/metadata and optimizer-state policy, layout, framing and paid padded positions fixed; replay both rosters and verify that the changed mask/coverage measurement addresses the symptom. A C0 coverage sibling costs `3,220,412,224,241,664` model FLOPs plus measured occupied time. A generation cap alone does not establish that changing coverage will help; if the rosters do not separate the suspected cause, do not buy that contrast. For archived parseable failures, retain the whole-batch generation/scorer parity disposition. A distributed launch is archive-only, and a drifted batch or scorer supplies no exact evidence for that replay stage; leave the cause unresolved rather than asking for the same impossible replay.

For recurrence, predeclare composition strata (e.g. arithmetic carry/borrow and GSM8K operation count) and distinguish correctness from mere output validity. Before buying a repeat or another graph, use [D05's same-item hypothesis receipt](diagnostic-toolbox.md#competing-explanations-on-the-same-development-items) on its pinned C9/C0/C5 training origins, paired launches and frozen one-/two-pass examples. A second-pass loss benefit plus higher-composition wins against both controls supports further testing of that package when its seed robustness matters. A benefit without those wins, disagreement between controls, or an observed second-pass no-op calls for inspecting the keyed disagreement or residual trace, not another generic greedy comparison already on disk. Missing exact controls or traces leave the mechanism unresolved. To make a storage claim, measure weights/optimizer residency and allocated/reserved peaks on the same layout and show KV geometry separately. A replicated C5–C9 gap still changes both placement and distinct capacity; buy a capacity-matched placement comparison only if separating them would change the decision. None of these probes reopens ranking.

**C3 vs C0.** If the matched-cap comparison moves the macro or a preregistered subset materially in either direction, or KV is a measured bottleneck, preregister matched-position C3 against C0 at the shorter endpoint. At `2.5e17`, the cap-based arms give C0/616 and C3/664; render a separate C3 with `pt.steps=616` (replace `pt.cap_flops`, do not keep both). Both 616-update arms then consume 322,961,408 PT positions, at `249,924,274,662,408,192` FLOPs for C0 and `231,636,639,191,924,736` for C3. C3/664 buys 25,165,824 additional positions, but it also cools on a separate schedule. Compare C3/616 to C0/616 for the KV-width package without extra exposure, and C3/664 to C3/616 for the combined exposure and schedule effect. Match seed 42, the C0 example layout, 127-update V9 including its parent-state rule and masks, and D05 item IDs. If only the same-position pair fits, report just that package estimate; do not claim to have separated the longer run's exposure from its schedule.

Require exact consumed PT common-prefix and matching V9 mask evidence at the pinned C0/C3 endpoints. An absolute paired macro move of at least one point on the frozen development panel can trigger pricing in either direction even when the source shares do not move. For a preregistered subset trigger, check its named paired D05 subset estimate against the predeclared materiality criterion. For a KV trigger, record the decision-relevant memory limit or latency and the measured native cache allocation or decode/profile result at the intended hardware, dtype, backend, batch and context, pinned to the same C0/C3 checkpoint hashes and layout. D01 parity and calculated cache capacity alone do not measure a bottleneck. With clean exposure and either recorded trigger, price the independently scheduled shorter contrast, rather than requiring a share shift or assuming a speedup. If neither trigger is observed, report the cap comparison without automatically ordering another run.

**C6 vs C0.** This is a separate depth-read hypothesis, not a fallback comparison between recurrence patterns. Use a common completed PT schedule (`pt.steps`), layout, seed and V9 SFT endpoint. All cap rows happen to round to the same steps; report exact costs instead of calling them equal. At 616 updates both process 322,961,408 positions; C6 adds 1,488,206,168,064 PT FLOPs plus 4,608 per padded SFT position. Zero-gate equality is an admission check, not the trained control. The bounded [D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity) runtime trace on a loaded C6 records normalized score RMS, coefficient RMS and fraction at `|tanh(score)| ≥ 0.95` by traced phase. Use a frozen common stream and development prompts; examine variation across matched token strata in separate diagnostic captures where observable, not by inferring gate activity from solver output. Keep uninstrumented timing separate.

**C7 interaction.** Preregister C0, C3, C4 and C7 with identical `pt.steps`, seed(s), rank and batch layout, schedule, V9 roster and SFT endpoint; require D01 admission on all four graphs and reserve all four PT→SFT branches before treating the design as an interaction study. Use matched references only if their actual settings and endpoint agree. For example at 616 updates each sees 322,961,408 targets; C0/C4 each cost 249,924,274,662,408,192 PT FLOPs, C3/C7 each cost 231,636,639,191,924,736, and all four cost 963,121,827,708,665,856 before SFT and overhead. The C7 cap-table row is for capacity planning, **not** this four-arm schedule. A single matched pair cannot estimate the interaction. Report `(C7 − C3) − (C4 − C0)`, both FFN-pair deltas and the C7-versus-C0 score, with item-paired uncertainty using identical within-subset bootstrap draws across all arms and seed-specific results. Counted matrix work matches within each FFN pair, not across the two KV settings; report realized optimizer, activation and latency differences. Do not attribute the interaction to GQA or the activation function alone.

Use [the D05 four-arm command](diagnostic-toolbox.md#c7-four-arm-interaction) on the pinned native attempts/results, rank-complete PT/SFT consumed captures and archived development rows. Keep the paired FFN deltas and the interaction distinct; an item interval is conditional on the trained seeds, not proof of replication across seeds or evidence about ranking.

If all four arms are unaffordable, preregister **C7−C3** at identical PT steps, layout and V9; this estimates the FFN-package effect conditional on the native GQA package. At 616 they each pay `231,636,639,191,924,736` PT FLOPs and `2,984,765,947,379,712` V9 FLOPs. Do not call this an interaction or use the absence of a four-arm result to rule one out.

**C10 and C11, separate reserve pairs.** Pair each with C0 at seed 42, 616 × 524,288 PT positions, V9/127 with warm optimizer, common LR/decay schedule and identical realized PT/SFT layouts and masks. A challenger pins its matching C0 terminal SFT as reference; a fresh C0 pins that challenger as its distinct reciprocal reference. If reusing an otherwise matching C0 with a preregistered reference, retain it and register the extra comparison separately on development. These pairs are not additions to the primary ladder or treatments to stack with C7.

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

**Render only.** From the repository root on the archived executable revision, set `CACHE` to the prepared cache outside the repository and `PAIR_DIR` to a fresh directory separate from the cache and pinned inputs. Use absolute paths without symlink traversal. Python reads and writes the FLOP cap as an exact integer:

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

The templates pin one BF16 CUDA rank with PyTorch SDPA and name the other arm's terminal V9 checkpoint as the preregistered reference. Record the actual board and GPU assignment (for example, the UUID selected by `CUDA_VISIBLE_DEVICES`), not just `device: "cuda"`. Verify dispatch, the prepared cache's lock and payload digests, the archived source revision, and the [D02 endpoint replays](diagnostic-toolbox.md#d02-data-and-token-exposure) at each exact layout. Compare PT exposure by source, crops, completions and repeats; the different packings do not have a common PT tensor prefix. Use [D04](diagnostic-toolbox.md#d04-replay-resume-and-validation) to reconcile each completed run with its own terminal consumed receipts. The V9 inputs and masks should agree across arms; check the receipts rather than assuming they match.

**What the preflight established.** The frozen development panel (`panel_sha256` `ceb8f2648d369e0a42609f1db6a56dda2a738e9920e810879e7d9eae7abbb867`) has 480 items. Every item gets the full 512-token generation allowance at either context; the two batches have maximum prompt lengths of 136 and 290. The [`eval-feasibility` probes](diagnostic-toolbox.md#prospective-a100-feasibility-optional-before-freeze) completed allocation, prefill and two inert decode iterations on the BF16 SDPA RTX 4070 Ti at both contexts. They used 256 rows, padding the 224-row tail to 256 for the probe only. The dense KV lengths were 649 and 803 slots (6,124,732,416 and 7,578,058,752 bytes for K plus V); the highest PyTorch reserved peak was 9,214,885,888 bytes. The probe receipts are `partial`: no scorer or A100 ran. This panel cannot show a gain from extra generation headroom.

The first short D01 checks failed the raw cross-shape K/V comparison. In the revised tokenizer-backed BF16 checks on the RTX, both contexts passed ordinary and ragged cache integrity under math SDPA and bounded greedy token parity under stock automatic SDPA. Raw cross-shape K/V drift is still reported separately: numerical qualification for those values is unverified. This [D01 result](diagnostic-toolbox.md#d01-compute-and-architecture-parity) supported the bounded native capacity probe, not a production launch.

In that independently reviewed [D03 probe](diagnostic-toolbox.md#d03-stability-and-systems-telemetry), each arm completed two native PT updates and two warm V9 updates at the planned rank and batch layout, with no optimizer skips. Peak reserved memory for PT was 6,524 MiB at 1,024 and 8,226 MiB at 2,048; both SFT runs peaked at 6,584 MiB. The first SFT step moved weights after the exact warm load; the second exercised resident state but had zero LR on the two-step schedule. PT and SFT process wall times were 91.30 s and 61.24 s at 1,024, and 76.92 s and 63.81 s at 2,048. Those runs include compilation, checkpoint saves and reduced BPB work. They establish capacity for the sampled layouts; do not reuse the weights, extrapolate these times to the full schedules or read the losses as a quality comparison.

**Trial still gated.** The [D02 endpoint replays](#data-at-each-horizon) passed. Neither full arm has been trained or scored. Launch still needs D01 qualification on the selected path, verified inputs, observer-off timing and an independently reviewed occupied-time quote with restart allowance. A selection-bound trial also needs the [release reserve](#5-final-spend-execution-and-evidence), including a booked A100 slot. Neither the quote nor that slot is in place.

For a separately registered, development-only RTX pair, set `selection_bound: false`. Turn on terminal capture explicitly with `pt.observe.consumed_max_steps` set to 616 or 536, and `sft.observe.consumed_max_steps` set to 127 on both. Use approval scope `operator_attested_independent_development_exploration`, with `checks.occupied_local_time: true`, an `occupied_gpu_seconds` value backed by the measured local quote and confirmed slot, and `release_reserve_gpu_seconds: null`. These runs spend no A100 hours and cannot enter the release freeze or authorize a submission or fallback. For either lane, keep `--execute` off until independent review approves the exact manifest and evidence. Pin the approval file and its digest.

For an approved development exploration run, `--wait-for-pretraining` pauses after the full recipe and built-payload checks pass, before PT starts. The runner emits `PRETRAIN_ADMISSION_READY` with the path and SHA-256 of the report listing each verified payload's staged and canonical paths. The supervisor sends the single stdin byte `b'1'` only after measuring sustained host headroom. EOF or any other byte stops the run before PT. Any file-local cache advice is external to the runner; a configured WSL memory maximum is a ceiling, not measured host headroom. The pause neither replaces input verification nor authorizes release.

**Score only completed checkpoints.** After both training receipts reconcile, make a separate `action: "evaluate"` manifest for each arm. Keep its originating `run_id`, source revision, cache and lock, and the same preregistered reference. Use a different `evidence_dir`, a `checkpoint` object with `result: {path, sha256}`, `checkpoint_id`, `checkpoint_sha256` and `metadata_sha256` from its completed training result, and `development: {path, panel_sha256}` for the same frozen 480 rows. Pin one actual evaluation device and layout (BF16 CUDA, PyTorch SDPA, one rank, default batch 256) for both arms. Obtain separate digest-pinned evaluation approval and use `--isolated-offline` only inside real network isolation. The unchanged scorer uses neither an item limit nor inline SFT scoring.

An `evaluate` manifest can pin an optional `development_launcher: {path, sha256}`. It names an operator-reviewed JSON policy with `argv_prefix` (beginning with the absolute wrapper path) and `executable_sha256`. The runner passes the exact native evaluator argv after `--`. The wrapper reports the observed child layout in the first merged log line, `CS433_SCORER_LAYOUT`, before executing the scorer. The operator must still verify every mounted asset and the actual isolation boundary; the pins and layout record do not prove isolation. The raw namespace setup is unqualified, the Docker candidate is still being checked, and a separate scorer timing is pending.

Run [D05 `paired-eval`](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty) on the archived launches and rows, with 2,048 as candidate and 1,024 as reference. Join the same `(family, subset, id)` keys, report exact subset counts, wins, regressions and the official macro difference, and use the fixed 10,000-draw stratified item bootstrap (analysis seed 8128). This is one trained seed. For selection-bound ranking, `after-round` uses exact development macro; an exact tie goes to lower reconciled lineage FLOPs, then stable checkpoint ID. The different resolved PT allowances preclude an authenticated paired audit under D07 despite reciprocal references.

### Data at each horizon

Before selection, use [D02 exposure](diagnostic-toolbox.md#d02-data-and-token-exposure) to replay the actual `T × batch × updates`, source order, tokenizer and rank layout. Catalog row counts and fetch weights alone can't tell how many positions a run will see. For each source, record fetched, packed-input and target shares; complete and cropped documents; unique documents and repeats, including when repeats start; and verified strata reached. Log transitions between sources and boundaries in sources, rows and buffers. Verify the train/validation fingerprints stay separate. Save tensor digests at milestones and suspected points of divergence. If packing changes, say which differences in the comparison are due to data and which to compute.

Keep the four-shard mixture for the architecture and SFT/RL comparisons. FineWeb5 is a separate long-horizon data comparison. Before the CodeParrot conflict correction, the length replay through 2,642,411,520 targets found 111,934 more distinct complete Web documents and no repeated Web fetches in the five-shard arm. The late tensor boundary in the README was measured with the prior FineMath context alias. If a later run can afford the extra raw shard, compare the [four-shard](../configs/mixtures/fineweb_long_horizon_four.json) and [five-shard](../configs/mixtures/fineweb_long_horizon_five.json) mixtures at equal compute and verify the exposure difference on the current inputs.

The [README receipts](../README.md#focused-math-and-python-corpus) cover three checks. Use `recipe --verify-exposure` for pinned inputs and tokenizer files, built declarations and sizes, and the SFT roster. For payload hashes, run `built --release-lock`. It scans the selected train/validation artifacts and compares their fingerprints to the lock. Its overlap findings apply to built splits and released-suite checks, and its fingerprint check is separate from sampled quality observations.

To measure delivered overlap or repetition, replay the exact horizon and layout of the active mixture. The corrected mix matched stock tensors in a one-update C0 check (**524,288** targets) and in the later [bounded context comparison](diagnostic-toolbox.md#bounded-pt-context-replay) (**2,097,152** targets per context). The **1,321,205,760**-target length replay and **4,194,304**-target stock tensor check predate the CodeParrot conflict correction. The corrected V9 SFT replay reached 127 updates. None of these checks establishes consumed exposure in training, full-rung context gains or downstream accuracy.

For the [C0 context pair](#optional-c0-context-pair), the D02 PT replay arguments are `--seq-len 1024 --accumulation 256 --horizon 616 --max-batches 157696` and `--seq-len 2048 --accumulation 128 --horizon 536 --max-batches 68608`, both at microbatch 2 and one rank. Use the locked V9 mixture with `--seq-len 1024 --num-iterations 127 --accumulation 16 --horizon 127 --max-batches 2033` for both SFT replays. The earlier four-update receipt is a packing check, not either full-rung replay.

The full CPU replays passed at both contexts on revision `07f936eda41b8b2fcf559ff672a851340514677e`. PT emitted exactly 322,961,408 positions at 1,024 and 281,018,368 at 2,048. Discarded crop tokens fell from 247,459,304 to 106,110,037; neither replay repeated a placed rank-local locator. The endpoints deliver different numbers of positions, so those totals are not a same-exposure crop comparison. The common V9 replay emitted 2,033 microbatches, of which 2,032 count through update 127: 4,161,536 padded positions, 2,625,350 supervised and 1,536,186 ignored. These are emitted CPU tensors, not optimizer consumption or development scores.

## 3. Calibrate the trials, then shrink the field

1. Run the [D01 checker and reload/cache checks](diagnostic-toolbox.md#d01-compute-and-architecture-parity) on the available pilot backend. A bounded check can exercise training, prefill, decode and save/reload. After compilation and warmup, use [D03](diagnostic-toolbox.md#d03-stability-and-systems-telemetry) and [D04](diagnostic-toolbox.md#d04-replay-resume-and-validation) to measure 20 consecutive unprofiled updates per window. Continue until three adjacent windows agree within 10%. Log allocated and reserved memory peaks, data wait, kernel choice, skipped updates, step dispersion and checkpoint time. Record microbatch and accumulation, and replay any changed layout. These checks can rule out a setup on that backend. Use other runs for scores and A100 release, and do not attribute FP8/Hopper versus BF16/SDPA differences to the graph.
2. For the predeclared transfer study, run C0 and C1 from seed 42 at `2.5e17` (0.32–0.35B targets), `5.0e17` (0.65–0.70B) and `1.10e18`, with the same SFT readout and [greedy development outcomes](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty). If reserve allows, C2 is a separate cap-based arm at the cheap rungs, not an identical-FLOP or identical-exposure trio. A matched-position C1/C2 comparison asks a different question. C4 and C3 need their own D01 admission and contrasts against C0.

   Before using the cheaper rungs to guide spending, compare score direction, disagreements by subset, floor effects, packed exposure and realized SFT masks against the anchor. Seed-42 directions must agree throughout the ladder. A tie, reversal or exposure mismatch breaks calibration. Both paired 95% item intervals at the last cheap rung and the adjacent anchor need lower bounds above +1 macro point to support promotion. Earlier wide intervals don't block this comparison if the directions agree. If an adjacent interval is weak, report direction only and consider an affordable registered repeat at that rung. Keep conclusions specific to that pair. A prefix of a long run can show learning progress; transfer from a separately cooled short run needs its own comparison.

   [Freeze the D04 checkpoint probe](diagnostic-toolbox.md#frozen-checkpoint-curves) before reading losses. Compare Web, math and Python BPB at exact completed PT FLOPs using common frozen tensors, tokenizer and evaluation precision. If the same nominal cap rounds to different charges, label the observed bounds without calling it a matched gap. Equal charges with different training seeds or packing layouts give descriptive results only. Report early and late changes, but treat separately cooled endpoints as separate schedules and keep BPB out of greedy ranking.

   To distinguish schedule progress from independently cooled rungs, preregister an interior `pt.save_every` interval for the chosen pilot (for example `400` on the 616-update schedule) and pin the interior and terminal files for D04. Charge checkpoint I/O as overhead and use an observer-off window for throughput. Native resumes record the exact saved restart step; report resumed BPB and charge, but never treat a restart at the approximate data cursor as a continuous trajectory.

3. At the anchor, use extra seeds for C0 and at most two contenders. Carry C0 and at most one alternative to `1.80e18` and then `2.70e18` if the development scores, exposure and reserve justify it. Keep the same SFT readout. Start each new schedule from scratch and cool it independently. Keep every completed eligible checkpoint in the freeze, whether or not its arm advances.

   The discretionary anchor allocation probe is C8 against the existing seed-42 C0. Reserve it before optional mechanism bundles when the primary schedule and release reserve still fit; adding it costs one more `1.099915169661714432e18` PT branch plus V9, timing and scoring. Its anchor does not validate a cheap-rung proxy or authorize a d10 sweep.

   Before scoring, price the complete bundles against the occupied-time reserve in §5 and record their order. The six-run C0/C1 ladder costs `3.70e18` PT FLOPs before SFT or other overhead. C2 at both cheap rungs adds `0.75e18`; another paired anchor seed adds `2.20e18`. If the ladder doesn't fit, run C0 and C1 on independent schedules at the highest common endpoint you can afford. That pair tests the architectures at one cost, with no pilot-transfer claim. If no pair fits, run the highest affordable reproducible C0 PT→V9 SFT bundle and report only that result. If even C0 doesn't fit with its release reserve, don't launch. Include the reason, priority and reserve in the pinned approval (`basis`, `occupied_gpu_seconds`, `release_reserve_gpu_seconds`).

   A direct C0/C1 anchor pair is an alternative design, not just a rescue for a failed pilot. Prefer it when a reviewed quote shows it answers the decision better than buying the cheap schedules, for example when only one pair fits and the anchor is the meaningful deployment horizon. Preregister it before its scores and use independent scratch runs; report the direct effect at that cap without claiming calibrated transfer.

   The [primary manifests and fallback render commands](#launch-manifests) keep terminal capture on. For a solo C0 run, omit the absent reference before any scores and do not claim a paired audit. This is the same training schedule, not a new recipe.
4. For an unexpected result, start with shape, ledger, tokenizer and data parity (D01/D02/D04). Then check for optimization faults or bottlenecks (D03) and look at paired category changes (D05). If BPB improves while greedy scores don't and more code is malformed, check prompt masks, response length and truncation before changing the graph. If a longer run repeats more data without improving scores, replay what it consumed before testing horizon or breadth. If data agrees but updates become nonfinite or unusually large as training collapses, use the controlled LR ablation below. Give each repair a new recipe ID. State the proposed cause and an alternative, compare against a matched control, and report both runs. Tune on development only. A failed run or OOM has no model accuracy to report.

The stock loss log uses the last microbatch of accumulation, and its epoch tracks fetching. Keep that log separate from aggregate loss sums and denominators or synchronized phase times. Join official per-item rows by `(family, subset, id)` and reject missing, extra or duplicate records. `--save-outputs` can contain a math answer already reduced to `#### number` or an extracted program. Count missing versus wrong numbers, empty or invalid programs, remaining failures and metered length from those fields. To investigate tool mistakes, EOS versus truncation, original fences or code timeouts, use D05's separately labeled diagnostic capture on development with the fixed scorer unchanged.

### Common optimization recipe and its scope

On [`base_train.py`](../scripts/base_train.py) set `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05`. Keep the stock Muon matrix + AdamW other-groups policy from [`GPT.setup_optimizer`](../nanochat/gpt.py), including AdamW width scaling, fixed scalar/group rules and Muon's shape multiplier. This holds a common optimizer policy, not identical effective LR for every shape. Hold effective **initial Muon weight decay** at C0's 0.28: pass `0.28 × (S_model/S_ref) / sqrt(B_tokens/524288)`, with `S=transformer_matrices + lm_head`. `build_model_meta(12)` uses the arm's aspect ratio/head flags: its reference width is 512 for C1 and 1,408 for C2, so at 524,288 tokens/update pass `--weight-decay 0.5115382245318951` for C1 and `0.08986568172403592` for C2 (C0 `0.28`). With this explicit batch the global batch LR scale is one. Log resolved width/head rounding and optimizer parameter group membership, base/effective LRs, momentum and decay including any variant's changed matrix geometry. LR warms up, plateaus and falls linearly; Muon decay is cosine to zero, and momentum is 0.85→0.97 over 400 updates, then 0.97→0.90 in warmdown after the first condition no longer applies. Match these rules, not a retuned scheduler per arm.

At the C0 PT plateau the group LRs before the Muon shape factor are `.008` head, `.3` token embeddings, `.15` value embeddings, `.005` residual scalars, `.5` input-mix scalars, `.2` small AdamW group and `.02` trunk. The first applied update is `1/40` of plateau. For example, the C0 up-projection multiplier doubles its plateau `.02` to `.04`; group logs are not that applied per-matrix LR. Keep the supplied AdamW betas/epsilon and Muon Nesterov, factored second moment `.9`, and five Polar Express iterations. PT applies cosine cautious Muon decay; its shrinkage depends on actual LR and update sign, not just the logged decay field. These are inherited/local defaults, not reasons to tune every group or add clipping absent measured instability.

C5 and C9 use C0's stock d12 reference, `S_ref=110,100,912`. At the pinned 524,288 positions/update the runner renders raw `--weight-decay` as `0.28` (C0), `0.28 × 81,789,360 / 110,100,912` (C5), or `0.28 × 67,633,584 / 110,100,912` (C9), targeting **initial effective Muon decay 0.28** in all three. The numerator counts distinct matrices excluding the 24 smear weights; the executed charge is not divided by the number of visits. Verify the resolved group fields and their inheritance into SFT for each arm.

For C8, the same stock d12 reference is 768 wide; `S_model=70,123,820` and `S_ref=110,100,912` give `--weight-decay 0.17833339654806857` at the pinned batch to match initial effective Muon decay. The width-based AdamW LR and matrix-shape correction still differ.

At C0's 616-step endpoint, the last full-LR plateau index is 216 and the first reduced LR is 217, inside the 400-step Muon momentum ramp. At the 2,711-step anchor those indices are 949 and 950, after the ramp. Inspect the actual traces; the same CLI flags do not make the two optimization histories interchangeable.

**One short-rung warmdown control.** [Hägele et al., §3.2 and Fig. 5](https://arxiv.org/html/2405.18392v3#S3.F5) found diminishing validation-loss returns beyond a roughly 20% cooldown in a 124M AdamW length ablation; §3.2 also tests a 20% linear cooldown against cosine at 210M. This motivates one comparison, not a Muon optimum or a greedy-score prediction. Pair C0 `pt.warmdown_ratio=0.20` against `0.65` at the seed-42 `2.5e17` rung. Keep the [C0 manifest](../configs/plans/step4-c0.json) graph, data, batch, 40-step warmup, group LRs, decay, final LR fraction 0.05 and independently completed V9/127 readout fixed. Both start from scratch and train 616 × 524,288 PT positions, then 127 × 32,768 padded SFT positions: `253,144,686,886,649,856` lineage FLOPs each, `506,289,373,773,299,712` for both before overhead. Reuse the planned 65% C0 only if its actual fresh schedule, input hashes, seed, layout, realized PT/V9 and reference protocol match. Native resume is not a paired shortcut.

The 20% arm has 123 nominal warmdown iterations, last full-LR index 493 and first reduced-LR index 494 (zero-based); the 65% arm has 400, 216 and 217, respectively. Muon also uses the warmdown start after its 400-update momentum ramp. This changes LR and momentum together, and the decay applied per update changes with effective LR. Capture D03 around the transition that matters for the hypothesis: use a common window across steps 399 and 400 if testing the momentum explanation, or each arm's own LR boundary if checking its cooldown. Sample updates only if they help distinguish those explanations. Reconcile D02/D04 and compare paired official development results after V9. If the gain reaches the [spending threshold](#seeds-splits-and-promotion-rules) and reserve permits, buy a separately preregistered same-setting pair at `1.10e18` (2,711 updates per arm) to check transfer. Otherwise keep 65% for the primary ladder.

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

### Seeds, splits and promotion rules

- Use `base_train --seed 42` for the primary comparison and 137 and 271 for paired initialization replicates. The seed applies on every rank; it does not reshuffle catalog splits or change packing. Keep rank layout fixed within a pair and record seed, precision/backend, optimizer state rules and update endpoint. A stock `--resume-from-step` restores optimizer and step but resumes data from an approximate row-group cursor. Do not substitute a resumed job for a fresh run in a comparison that needs the exact initial stream.
- Fingerprint the released `data/val` files (638 items: arithmetic 200, GSM8K-easy 147, Python-math 200, MBPP-easy 91). Before scoring, sort each subset by `SHA256('cs433-exp-v1-audit|' + family + '|' + subset + '|' + id)` on UTF-8 bytes, breaking hash ties by ID. Reserve the first `floor(n/4)` items for the untouched audit: 50/36/50/22, or 158 total. The other 480 are for development. Keep evaluation-only JSONL copies outside `data/val` with the original family filenames, unmodified rows in original file order, and pinned membership and file hashes. Have the audit owner keep audit scores closed and set a development-ID allowlist before launch.

  During adaptation, point the fixed evaluator's `--suite` only at the complete development panel. Keep default evaluation settings, including batching and the original prompts and solver. Leave `--max-problems` off and disable `chat_sft` inline release scoring (`--val-every -1`). Use native and [separately screened D04 loss diagnostics](diagnostic-toolbox.md#screened-sft-loss-after-rl) to investigate behavior, not to rank checkpoints. Wait until candidates, checkpoints, thresholds and claims are frozen before scoring the full released suite.

  For PT, keep the native loss curve separate from the [cross-shard D04 diagnostic](diagnostic-toolbox.md#cross-shard-pt-diagnostic). The exact scan supports the stock roster and sampled fifth-shard rows as document-disjoint from focused PT and the canonical tokenizer feed under the implemented keys. Stock only covers first shards; the broader stratified candidate samples active train and is not a holdout. Neither result establishes family separation, checkpoint ancestry or a model benefit.

  The internal SFT validation mix is not independent after RL. The [README audit](../README.md#focused-math-and-python-corpus) found that 435 of its 1,392 records match the fixed RL training pool exactly or after whitespace normalization and 439 share exact assistant conditioning (receipt `da75b492d09359bb`). These are training-pool matches; the check did not measure observed rollouts or overlap with the released evaluation suite.

  For a completed, accounted RL run, use the frozen D04 masked-loss comparison against its exact SFT parent. Report the stock control as intentionally leaky and the screened results by evidence scope. The current screened stream has only four recognized MBPP-family rows and no recognized math-family rows. Most rows are family-unresolved, so neither an aggregate loss gain nor a math loss gain establishes family-held-out transfer. D05 development, audit and final scoring are unchanged.
- Use the official [`aggregate_scores`](../tasks/eval_suite.py) macro: each subset has one quarter of the weight. Report every subset and family, wins and regressions on common IDs, and 95% paired stratified item bootstrap intervals (10,000 draws, analysis seed 8128). Give seed-specific estimates and, for replicated evidence, an equal-weight mean over the preregistered paired seeds. For each bootstrap draw resample within subsets and reuse the same IDs across arms and seeds; report spread over seeds separately. The item interval does not quantify training-seed uncertainty or undo checkpoint selection.
- Before scoring, register the exact matched actions and eligible seeds. Use a prospective one-point macro gain for extra rungs. Fill a missing calibration rung with its registered seed-42 pair. If the interval at the last cheap rung or anchor is weak, the eligible repeat is one unused paired seed at that same rung. Earlier wide intervals can be reported without blocking a resolved adjacent pair when their directions agree. An anchor seed cannot repair weak cheap evidence; an index gap, direction reversal or missing integrity receipt cannot be fixed by adding an unrelated run.

  Once the adjacent pair resolves a material gain, a latest-rung gain of at least one point, a positive direction on at least two paired seeds and a paired lower bound above zero support pricing a fresh higher rung. Include seed 42 and buy strictly more paid PT updates and FLOPs for both arms. Stop funding the contrast if both adjacent calibrated upper bounds are below −1 point. Report family losses and diagnostic routes separately. Leave completed feasible checkpoints in the freeze even if they don't meet a spending threshold.

  The one-point rules govern this registered two-role ladder's spending, not course eligibility, checkpoint ranking, or separately reviewed experiments. A floor, tie or reversal can make the cheap proxy uninformative without settling the direct-anchor comparison. Before calling a generic multi-seed result a replication, bind each initialization to its original training attempt and result. `paired-eval` labels standalone PT checkpoint-metadata comparisons `standalone_metadata_diagnostic`; those reports can describe the checked checkpoints, but do not verify separate native ancestry.
- Register checkpoints and reference IDs before seeing development scores. Freeze the eligible set before opening audit scores. Choose the feasible seed-42 checkpoint with the highest official development macro calculated from exact subset counts. Break exact ties first by lower realized lineage FLOPs, then by stable checkpoint ID. The hardware requirements determine feasibility; they don't break ties. A small or unreplicated gain, or one concentrated in a single family, still counts.
- Freeze the winner and check its preregistered distinct reference. A challenger uses same-rung C0, a winning C0 uses same-rung C1 if present, and an SFT or RL intervention uses the same-parent baseline. If a rung has C0 but no C1, choose the alternative before development scores, for example C8 at the allocation anchor or C5 or C9 in a recurrence bundle. Bind both endpoints to archived runner attempts and completed results, checkpoint weights and metadata. A same-rung pair matches the planned PT cap (or explicit position endpoint) and scoring-stage endpoint; realized FLOPs can differ. A same-parent pair requires exact parent weights and metadata. Use the tokenizer and byte map pinned in the focused lock throughout selection.

  Keep the same winner and report no paired audit if the optional reference is absent, ineligible or can't be authenticated from its archives. Do not substitute a reference or rescore the winner to authenticate one. For a verified pair, run that one comparison on the 158 untouched items using the frozen scorer, tokenizer and layout. Report the audit separately from the full released suite. Neither changes selection.

One MBPP flip moves the 22-item audit MBPP score by about 4.55 points and the macro by 1.14 points. Report the audit as a single confirmation check. Pin one evaluation device, precision, backend, rank count and default batch size 256 for the freeze set and the audit pair. BF16 batched logits can differ from individually evaluated logits. Pin training layout separately. Before freeze, use only panel membership and digests; an item whose candidate outcome has been inspected is no longer blind.

## 4. Post-training: same parent, then decide what to buy

### Supervised fine-tuning

For the initial SFT comparison, start each branch from the same explicit PT checkpoint using `--source base --model-tag ... --model-step ...`. Give each its own `--output-tag`. For extra SFT versus RL, both branches instead start from one SFT checkpoint. Keep the chat framing and original catalog text. Apply the assistant loss mask, excluding user tokens, tool outputs and padding.

The V9 exposure layout uses `--max-seq-len 1024 --batch-size 32 --device-batch-size 2` on one rank (16 microbatches/update) and `--val-every -1`. Charge `F_model × 32,768 × completed_updates`, including padded and masked positions. Log assistant positions, complete checked examples, truncation, padding, uniqueness and repeats separately. With shorter SFT rows, use the model-config context for `F_model` and the actual SFT `batch_size × max_seq_len` for positions.

[`chat_sft`](../scripts/chat_sft.py) can stop when the first rank exhausts its roster. At one microbatch per update, prefetch can leave the saved step one short. Keep accumulation >1, replay the rank layout, and check realized steps before using a run as a matched endpoint.

The expected first comparison is a common **exposure** across architectures (same V9 weights, layout and 127 completed updates where replay agrees), alongside matched pretraining FLOPs. At C0, C5 and C9 SFT costs 3.220e15; other `F` values change that charge. Show full lineage cost and, for a strict end-to-end comparison, set `u=floor((C_total_target−C_SFT)/(524288 F))` before starting the pretraining run. For a separate iso-SFT-FLOP claim across different architectures, pair steps using `floor(C_SFT/(32768 F))` only where both rosters can deliver, and report their different exposure; do not duplicate the architecture grid for this purpose. Main SFT comparisons have identical architecture and parent, so identical updates and layout give exact padded-position and FLOP matching.

| SFT treatment on C0 | Updates | Padded positions | FLOPs | Interpretation |
|---|---:|---:|---:|---|
| V9 reference | 127 | 4,161,536 | 3.220e15 | Corrected stock exposure: 19,000 distinct complete source-row locators and 2,625,350 supervised positions. |
| Coverage mix, short | 127 | 4,161,536 | 3.220e15 | Cap the 177-update coverage mix at the same cost as V9; replay first. Tests reweighting, not the claim of complete coverage. |
| Coverage mix, earlier measured horizon | 177 | 5,799,936 | 4.488e15 | Delivered 20,729 checked TinyGSM originals before the complement correction. Replay against the current data; compare with the same coverage mix at 127 on development to measure the value of more updates. The different paid positions rule out an optional paired audit under the current gate. |
| Complement expansion versus repetition | 353 each | 11,567,104 each | 8.951e15 each | Compare fresh complementary coverage against repetition at equal paid compute. Carry these branches only if 177 is informative and both planned rosters actually replay to the same endpoint. |

For coverage, set all existing V9 weights to `1` except `focused_tinygsm_complement_v9:0.0047651042242467939` (retain order); obtain V9 verbatim from the lock. For the proposed 353-update pair, the **repeat** roster duplicates each component of the coverage specification, including `complement:f,complement:f`: the stock [mixture builder](../tasks/registry.py) creates the same fractional prefix twice, whereas `complement:2f` would select a longer distinct prefix. The **expansion** duplicates the same non-complement components but replaces the two complement entries by one prefix of `2m` originals, where `m=floor(f × complement_train_count)` (encode as weight `(2m+0.25)/complement_train_count` and verify the resulting count). This matches nominal counts before stock reshuffling and packing; it need not replicate the previously reported 353-update exposure exactly. Measure distinct/repeated originals and source-specific supervised positions for both arms, and back off to a common attainable cap if either runs out before 353. This composition comparison includes ordering induced by the stock shuffle; it is not an intervention fixing every tensor except the new rows. Contrast 177 vs 353 on an identical 353-capable roster only when estimating the value of a longer schedule alone. Keep architecture-selection SFT fixed and these portfolios on one parent; do not change response format, context or the optional Magicoder lane at the same time.

The builder adds the validation task once per mixture entry: the repeat arm lists the complement twice, the expansion once. Compare BPB only on a separate frozen stream with identical packing and positive-byte target masks, or label native BPB values incomparable and use the paired official greedy outcomes. `--val-every -1` prevents released-suite peeking, but the stock SFT terminal BPB pass still runs even with periodic BPB disabled. Include that pass in occupied-time planning, not in training FLOPs.

Use `--load-optimizer 1` with a valid parent optimizer shard per rank where the primary comparison can support it; missing shards are an admission failure, not an uncontrolled fresh-start fallback. The script restores the group state and resets group LRs to SFT setup values before applying `--init-lr-frac 0.8 --warmup-ratio 0 --warmdown-ratio 0.5 --final-lr-frac 0`. It does not reuse the final pretraining LR or apply the pretraining batch LR correction; inspect effective inherited hyperparameters and decay fields rather than assume every optimizer field is reset. Muon momentum ramps 0.85→0.95 over 300 updates. Use capped endpoint schedules so LR progress is computed from the intended endpoint, and record when prefetch approximates progress or the roster truncates a schedule. Do not compare prefixes of differently cooled schedules as if only cost differed. If SFT destabilizes, run one same-budget `--load-optimizer 0` comparison (optimizer-state mechanism; record non-LR metadata differences), or compare `--init-lr-frac 0.4` with `0.8` for logged LR-related failures, not both changes at once. A final checkpoint may be an earlier saved point only if the exact schedule, step and parent can be reproduced. `--save-every` is a checkpoint interval, not a schedule.

The manifest runner pins `embedding_lr=0.3`, `unembedding_lr=0.008`, `matrix_lr=0.02` for initial and extra SFT. For the half-initial-LR diagnostic, render `action="sft"` twice from the same pinned `base:tag:step` PT result with `selection_bound=true`, V9/127, `sft.device_batch_size=2` and `sft.init_lr_frac=0.4` versus `0.8`. Copy the source revision, cache, lock, candidate, seed and layout. Set `parent` to `{result:{path,sha256}, checkpoint_id, checkpoint_sha256, metadata_sha256}` from the completed PT runner receipt. Give each fresh fork a distinct `run_id`, `evidence_dir` and `sft.tag`; point each fresh arm at the other's terminal SFT endpoint before scores. If reusing an existing matched V9 control, retain its original reference. Use the same optimizer-state rule in both arms (`load_optimizer=1` with pinned stock shards; `0` for both from AdamW PT). This forks PT without rerunning it and produces a completed SFT runner receipt usable as an exact fixed-RL parent. On C0 the added charge is `3,220,412,224,241,664` FLOPs per arm. Record per-source masks and valid-target counts per microbatch; the loss averages masked means within each microbatch.

If evidence implicates optimizer carryover, reuse the same-parent recipe above and compare only `sft.load_optimizer=0` versus `1`, with identical V9/127, LR schedule and masks. Warm load restores moments, AdamW bias-correction age and non-LR group fields (including the tiny final PT Muon decay); SFT resets LRs and schedules momentum. This is a state-policy comparison, not just a momentum-buffer ablation. One C0 sibling costs `3,220,412,224,241,664` additional model FLOPs if the other already qualifies. Use half LR instead if the symptom is rate-specific; use coverage/127 if it concerns supervised composition. Don't combine those changes. Same-roster 127 versus 177 remains a development dose/schedule comparison even though it cannot authenticate an optional paired audit.

Use identical rank count/order across each warm-starting base/SFT pair; the stock warm-start state is rank-sharded and shape-indexed. If hardware forces a different `NPROC`, do not assume the old shard layout loads correctly. Rebuild the paired parent with the new layout or define a new comparison with `--load-optimizer 0` on **both** SFT arms; redo exposure and report the change. The 127/177/353 exposure findings are one-rank results, not defaults for all `NPROC`.

### Fixed optional RL

Treat no-RL as the default and paired control. Before authorizing a run, independently approve and capture the bounded [D06 frozen pool](diagnostic-toolbox.md#before-authorizing-rl-frozen-pool-credit) using the exact SFT parent and official source fingerprints. Require measured mixed rewards with at least one usable nonzero-advantage unmasked target group in each proposed active domain. The diagnostic changes no weights and does not establish credit at positive LR in the actual run. Omit RL if no qualifying receipt, conservative lineage headroom or occupied-time reserve exists; a requested token budget or mean reward is not proof of usable updates.

Preregister `(math,code)=(2e6,0)`, `(0,2e6)` or `(1e6,1e6)` from the **same** parent. At d12 the course `1.35F` prior prices 2e6 tokens at `2.089e15` FLOPs and a larger `(1e7,1e7)` at `2.089e16`. Authorize the larger arm only after a development gain and verified bound. Compare **actual RL ledger costs**; equal requested tokens are not necessarily equal FLOPs. Code-only versus mixed changes the code seed (`1234 + index among active domains`), so it is a policy/stream comparison. Compare against the same-parent no-RL checkpoint and, for allocation, against the extra-SFT sibling priced from actual RL FLOPs. Do not promote on sampled reward alone.

For that allocation comparison, fork extra SFT from the exact SFT weights and metadata used by RL. Keep its layout, assign a unique output tag and do not score inside training. Use `sft.rl_cost`, not a copied FLOP integer, to buy whole updates from the reconciled RL sibling. The runner reports the unspent shortfall. Primary SFT explicitly supplies `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --init-lr-frac 0.8 --warmup-ratio 0 --warmdown-ratio 0.5 --final-lr-frac 0`. `chat_sft` saves arguments before inheritance, so a manually omitted unembedding flag can fall back to `0.004` from a parent that recorded `null` despite using `0.008`. With `load_optimizer=1`, extra SFT continues the parent's optimizer state but resets group LRs; fixed RL uses fresh state and its own groups and token schedule. This compares complete continuation policies, not just their losses.

**Render the optional fixed-RL allocation pair.** Set `PARENT_RESULT` to the completed runner result (`train` or `sft`) containing the selected SFT checkpoint, `PARENT_ID` to its exact `sft:tag:step` and `GSM8K_FINGERPRINT` to the built official GSM8K RL stream's declared fingerprint. Choose a fresh absolute `FOLLOWUP_DIR` disjoint from the cache and pinned inputs. Before RL approval, set `V9_MAX_COPIES` to a positive copy bound justified by the CPU replay reserve and measured V9 packing. Run from the repository root:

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
    **{key: checkpoint[key] for key in ("checkpoint_id", "checkpoint_sha256", "metadata_sha256")},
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

**Price the longer control from the completed sibling.** Set `RL_RESULT` to the absolute path of the independently approved RL runner's completed `result.json`, which pins the reconciled `rl-accounting.json` and the preregistered copy bound. The allocation reader verifies terminal accounting, the exact shared parent digest pair, and the paid charge. The planner tries intact, ordered copies of V9; the separate `repeat` recipe is for the coverage mix. The simple 127-updates-per-copy extrapolation is not a stopping rule.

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

The planning mode runs only CPU exposure for the active locked V9 sources, stopping at the first feasible copy count. Each attempt is capped at `paid_steps × accumulation + 1` microbatches per rank. `replay-plan.json` records elapsed CPU-side wall time and emitted counts separately from the training-comparable boundary (the final prefetch is not an update). Keep this cost in the phase reserve. If no copy count reaches the endpoint within the pinned bound, or the RL charge cannot buy one whole update, report the pair infeasible rather than shortening or rounding up. This is an experiment constraint, not a separate course rule. Launch review pins the final manifest including the selected replay and RL result. Check the shortfall and report repeated placements separately from distinct originals; V9 copies add no new source records.

Launch exactly the course RL pipeline: `python -m scripts.prepare_data --rl`, then `python -m scripts.chat_rl --source sft --model-tag "$SFT_TAG" --model-step "$SFT_STEP" --output-tag "$RL_TAG" --math-tokens 2e6 --code-tokens 0` for the math probe; substitute only declared token amounts and run IDs/steps. The frozen SFT parent is a study control, not a course or CLI restriction: the [loader](../nanochat/checkpoint_manager.py) accepts `base`, `sft` and `rl` despite the narrower CLI help. Verify only the parent path actually used. Fixed [`chat_rl.py`](../scripts/chat_rl.py) / [`rl.py`](../nanochat/rl.py) use 16 problems globally/update and 16 samples/problem, temperature 1.0/top-k 50, cap 256 generated positions, frozen rewards and group-mean REINFORCE, fixed Muon/AdamW and linear decay from 0.01 times the baseline group LRs. `NPROC` must divide 16. `--source rl` adds a new inherited ledger stage and starts new streams, counters and optimizer; it is not a bit-exact continuation of a stopped run. No RL optimizer/data/algorithm edits, reward shaping, distillation or turn changes.

**Budget and overshoot.** The scheduler checks each domain's cap before taking a 16-problem update and chooses the eligible domain with the least completed fraction (math wins a tie). Debit is the rank-summed length of prompt, completion and any appended `assistant_end`, including forced tokens. Each active cap can overshoot by strictly less than the final update's debit. The official charge is one prefill per problem plus 16 decodes per **active** step (at context `p+t+1`), and `F × Σ inputs.numel()` over all sorted, shifted, padded policy batches. Ragged generation still physically advances idle rows, so this ledger is not a runtime trace. Do not turn `1.35` into a bound or use unpadded debit as policy-gradient cost.

The LR multiplier is `1 − min(1, (done_math + done_code) / (request_math + request_code))` **after** debit, before `optimizer.step()`. One domain can overshoot enough to exhaust the combined LR budget while the other remains open; later updates in that domain then cost FLOPs at zero LR. A one-step run that meets the total budget also updates at zero LR. For each actual update record domain, exact rank-summed debit, padded policy positions, generation charge and reconstructed LR. Per domain report positive-LR updates, nonzero-advantage unmasked targets, and how many positive-LR updates had any such targets. Use passive observation of the actual fixed run as described in [D06](diagnostic-toolbox.md#d06-fixed-rl-probes) for fields not in stock logs; a frozen-pool diagnostic is not evidence about the actual trajectory. If one domain has no positive-LR updates with reward credit, treat that domain as a rollout/accounting observation, not evidence about training value. If the actual credit trace is unavailable, mark it unknown rather than infer it from mean reward. This diagnostic does not override score-first selection of an otherwise feasible checkpoint.

Before launching final RL, render prompts with the fixed tokenizer over **every built row of each active official stream**, before runtime-dependent checkability or reference execution. Record per-domain `p_min`, `p_max` and source fingerprints; exclude a row only if it is provably impossible for the fixed stream to admit it. In particular, TinyGSM's reference execution can time out on one host and succeed on another, so observed checkable-only extrema are diagnostics, not hard bounds.

For each domain the deterministic step bound is `ceil(requested / (256 × (p_min+1)))`: there are 256 rows each with at least one answer or appended terminal token. A step debits at most `256 × (p_max+256)` tokens and charges at most `16 × generation_flops(model,p_max,16,256) + F × 256 × (p_max+255)` FLOPs. Multiply each domain's step and FLOP bounds and sum across domains. If it is too loose, reduce the requested tokens or reserve more headroom; use only proved tighter bounds, or omit RL. Recompute the realized ledger from actual step lengths and verify the terminal child's ancestry.

Predeclare the exact in-cap `sft:tag:step` parent as the no-RL fallback. The current selection runner publishes only the terminal RL checkpoint. An intermediate save can support an accounting check, but it isn't a selectable endpoint through this route. Never submit over the cap. Discarded descendants count as exploration; a checkpoint that inherits them also inherits their cost.

## 5. Final spend, execution and evidence

**Budget portfolio.** On C0, the `1.80e18` pretraining endpoint is `1.799779354549420032e18`; 177 SFT updates add `4.488291052683264e15`, leaving `1.195732354397896704e18` of unused lineage allowance. The longer plan uses 6,654 C0 pretraining steps (`2.699669031824130048e18`), with about `3.00e17` uncommitted before post-training. Its 177-update SFT child uses `2.704157322876813312e18`, leaving `2.95842677123186688e17`. A concrete exact-total allocation comparison is `6,654 PT + 353 SFT` versus `6,665 PT + 177 SFT`, both `2.708620256352927744e18` on C0: eleven PT updates buy the same positions/cost as 176 SFT updates. Use the same SFT composition with replay-confirmed room for both lengths to claim an allocation effect, while independently cooling each endpoint; otherwise it is a comparison of bundled recipes. The extra 50 updates from 127 to 177 cost `1.268e15` (about three C0 PT updates), while `+2.0894e16` for 10M+10M RL is only a prior. Compare different pretraining parents only for a deliberate allocation comparison; do not count exploratory siblings toward the selected lineage. Consider moving the pretraining ceiling toward `2.95e18` (at C0, at most 7,271 steps or 3,812,098,048 targets before post-training) only with sustained paired gains, defensible exposure, a strict SFT/RL maximum and rounding/reconciliation margin, and enough physical reserve for a full rebuild. Leave budget unused if those conditions fail.

We observed an RTX 4070 Ti with 12,282 MiB locally. Confirm the allocated GPU types, wall limits, speed and storage before launching; course references to Gnoto/SCITAS don't establish any of them. Check disk space for raw data, built outputs and spill. Pin the operator's calendar, including CPU availability and queue or placement time. Charge all allocated GPUs for occupied time, including idle waits, and round up to scheduler granularity.

For the primary capped PT→V9 ladder, use [receipt-backed quotes](diagnostic-toolbox.md#receipt-backed-spending-quotes). Price the resolved plans using applicable observer-off D03 seconds per update, measured startup and warmup, data waits, capture, checkpointing, stock BPB and end-to-end development evaluation. Use timings from the same GPU model, rank and packing layout, and phase.

For each possible winner, reserve three separate scorer jobs: full-panel scoring of the original checkpoint, full-panel scoring of the fresh checkpoint on the original evaluation layout, and offline acceptance of the package on the exact A100 grader layout. Price packaging and fresh preparation and training separately. If you plan to run a paired audit, book both the winner's and reference's audit jobs and debit them against the same remaining budget. Plan for a full restart of one at-risk job. Compare the scenarios for different winners and restart points separately rather than booking them as simultaneous work.

If a required measurement or booking is missing, leave the quote unpriced. Manual estimates can guide measurement or an explicitly reviewed pre-score fallback. Adaptive spending needs measured receipts and the booked release slots. Neither a booking nor a fitting quote qualifies a package: the A100 run still has to meet D07. The primary-ladder quote doesn't cover anchor-only or explicit-step mechanism comparisons or fixed RL. Price those separately by phase and get independent launch review.

The [C0 context pair](#optional-c0-context-pair) also needs a separate phase quote. Do not treat its synthetic allocation or short native capacity probe as training throughput, evaluation time or a booked acceptance slot.

The template cache `/tmp/cs433-focused-cache` was absent when the defaults were reviewed. Set `cache_dir` to the actual compatible, prepared cache before hashing or approving a manifest. A verified raw input link is not permission for symlinked built paths: the runner rejects those. Require real built paths (compatible hardlinks can preserve storage) and verified logical fingerprints; the diagnostic cache having some receipts does not establish it passes admission.

<a id="launch-manifests"></a>

**Launch manifests.** The [C0](../configs/plans/step4-c0.json) and [C1](../configs/plans/step4-c1.json) primary templates render fresh PT at 616/659 updates, V9/127 SFT, reciprocal terminal SFT references, and terminal capture for both stages. From the repository root, pin and render:

```bash
rev=$(git rev-parse HEAD)
for arm in c0 c1; do
  jq --arg rev "$rev" '.source_revision=$rev' "configs/plans/step4-$arm.json" > "$arm-p025.json"
  python -m scripts.experiment "$arm-p025.json"
done
```

For the deliberate one-arm fallback at this rung, pin and render `configs/plans/step4-c0-solo.json` instead of the pair using the same `jq` filter. It intentionally shares the paired C0 run ID, checkpoint IDs, schedule and stage capture. It is an alternative admission decision, not another launch or a substitute reference.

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

Rendering does not launch a job. Review the graph, schedule, layout, charge and exact argument vectors before admission. `prepare` is separate. `train` starts fresh PT and runs its preregistered SFT branch. `sft` can fork a completed base or SFT checkpoint with exact result, checkpoint and metadata pins; use `sft.steps` for initial SFT and `sft.rl_cost` only for the matched optional RL allocation. `sft.cap_flops` can set an independent extra-SFT budget but is not RL cost provenance.

Use `selection_bound=true` for any candidate you may select; a manifest with a preregistered `reference_checkpoint_id` defaults to it. It arms the existing consumed-tensor observer through the resolved terminal step of every PT/SFT stage and the runner pins each rank's receipt in the completed result. For timing-only native argv, set `selection_bound=false` and omit `observe.consumed_max_steps`; the tensor observer is off. `pt.observe` and `sft.observe` may still add bounded `telemetry: {"start": ..., "steps": ...}` or opt into a terminal `consumed_max_steps` equal to the resolved endpoint. SFT supports `v9`, `coverage`, `repeat`, `expansion` (with `complement_train_count`), and `locked-aliases` (with an inline ordered `mixture` of active locked aliases).

Two optional schedule fields resolve into the native argv and expected saved `user_config`: `pt.warmdown_ratio` (finite `[0,1]`, default `0.65`) and `sft.init_lr_frac` (finite `(0,1]`, default `0.8`). Use only the field for the preregistered diagnostic; neither changes the graph, endpoint ledger or the other stage's schedule.

Choose `candidate: "C5"` for middle cycling or `"C9"` for full cycling. They resolve mutually exclusive trainer flags; SFT rebuilds the exact parent graph. For C0/C5/C9 a common `pt.cap_flops` gives identical steps. Choose C10 or C11 for the separate reserve comparisons above, and use explicit `pt.steps` when matching position endpoints across different `F` values. For C7's four arms, common nominal cap would give the two FFN pairs different exposure. For optional AdamW PT only, the manifest requires explicit positive `pt.matrix_lr`, finite nonnegative `pt.matrix_weight_decay`, and fresh SFT (`sft.load_optimizer=0`); it does not pass the Muon-only `--weight-decay`. The manifest selects one graph/policy per run; it does not enforce scientific matching across arms.

Only add `--execute --approval FILE --approval-sha256 SHA` after independent launch review. The rendered manifest lists the required approval checks; the pinned approval attests who reviewed them and which evidence they used. It is not a machine proof of those claims. The runner writes `attempt.json`, command logs and a `result.json` after checking the actual checkpoints and ledger. Downstream manifests refer to an explicit `stage:tag:step` and pin the completed result, weights and metadata. An unexpected SFT stop is a mismatch, not permission to score whichever checkpoint happens to be latest.

Use the `evaluate` action for development only, or the equivalent [D05 official capture](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty). Provide the pinned development directory and score in an isolated, network-disabled environment. Before any optional `rl` launch, obtain separately approved [D06 frozen-pool credit](diagnostic-toolbox.md#before-authorizing-rl-frozen-pool-credit) and conservative bounds; later use its separate accounting capture to reconcile actual debits and charges. The held-back and full panels stay outside this experimental launcher.

For `evaluate`, the official capture checks the requested runtime layout and pinned checkpoint and tokenizer before starting the scorer. Its observed layout is recorded in `result.json`; evaluation does not start a separate runtime-layout probe.

Time native BPB separately from optimizer work. Training runs disable released-suite scoring inside SFT; terminal BPB still runs on its native validation data. Review selected-path admission on the actual candidate and compare protected files to the course revision with the [upstream streaming builder update](https://github.com/epfml/CS433-project-build-your-own-llm/commit/a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0).

Have someone other than the launch operator review the lock, ledger, source and panel pins. Ask them to check that the fixed files match upstream and that the model, data and scoring follow the course rules. Reconcile train, prefill and decode arithmetic with cached and uncached behavior. Check exposure and controls across ranks, warmup and warmdown, branch tags and seeds, checkpoint ancestry and RL overshoot. Confirm that the audit stayed closed and that the report accounts for subset errors and uncertainty. The package must identify one consistent final checkpoint and meet the offline A100 requirement. Stop on lock, ledger, source or panel violations. Record who verified what and which measurements are still missing. Rerun only the invalidated portion; keep the audit closed to tuning.

### Coordinator-led run loop

The coordinator decides what to buy, watches each approved job, and records why it continued or stopped. Name an independent reviewer before spending anything. Before launch, write down the question, the matched control, what stays fixed, the exact endpoint and what result would change the next decision. Pin the rendered argv and manifest bytes, source revision, lock, tokenizer and byte map, seed, layout, parent and reference where applicable, and the development panel for scoring. Set a wall-time and disk limit and a maximum unexplained gap in progress using the phase quote; allow separately for startup, compile, BPB and saves. The reviewer checks those limits, the reserved release slots and the expected lineage and occupied time. If the coordinator cannot cover the watch or no one can independently review the purchase, leave it unlaunched.

For a hyperparameter trial, register one contrast with the exact resolved group settings, not just the CLI flag being changed. Mark the warmup, momentum and warmdown boundaries relevant to the hypothesis and choose the D03 window before seeing loss. Record what the contrast changes together (for example, PT warmdown also changes Muon momentum and the LR-dependent decay applied per update). Live evidence can justify stopping or inspecting a transition. It cannot authorize a retune or replace the matched development readout.

From the repository root, after that review, the coordinator starts the approved action:

```bash
PYTHONUNBUFFERED=1 python -m scripts.experiment "$MANIFEST" \
  --execute --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256"
```

Add `--allow-downloads` only for `prepare`, or `--isolated-offline` for `evaluate` and `rl` once the required isolation is in place. Keep a terminal or job handle that can interrupt the runner itself. In notes beside the evidence directory, record the start and handle, the last completed boundary seen, and each decision with its reason and the log or receipt that supports it. `attempt.json` means the runner admitted the attempt, not that training started or finished. A `train` launch includes its fixed PT→SFT handoff; the runner checks the PT endpoint before starting the already approved SFT. Use a separate approved action when a decision must precede the next launch.

Check startup and the first useful progress line, then at least every five minutes while work is active. Check again at any registered schedule transition or probe window, at stage changes, and when validation, a save or exit is reported. The separate 30-minute WSL check is for the resource envelope (disk, placement and time left); use it to inspect live state too, not as a substitute for watching the job. In a second terminal, use `tail -F "$EVIDENCE/base.log"` once the file exists, then `sft.log` for SFT in that directory. Read the reported device/backend and batch setup, step, loss EMA, rounded LR multiplier, step time and positions/sec; check the SFT optimizer-load line when warm-start is required. For other phases read the active logs as applicable: `runtime-layout.log`, `recipe.log`, `official.log` for scorer output (`capture.log` for its wrapper), or `rl-preflight.log`, `rl-capture.log` and `rl-seal.log`. RL's progress lines show domain, mean reward and token debit, not verified policy credit or exact ledger charges.

If the manifest includes a [D03 window](diagnostic-toolbox.md#d03-stability-and-systems-telemetry), read complete lines in `base-metrics.jsonl` or `sft-metrics.jsonl` as they appear. Check loss sums, target counts, optimizer calls, actual group settings, scaler skips where applicable, slowest-rank times and CUDA memory. The window starts at the registered zero-based index and samples at most 200 attempts. By default it does not sample gradients or parameter movement. Set `observe.telemetry.update_elements` only when the decision needs that evidence; the native probe samples the first tensor in each optimizer group on rank zero. Keep its timing separate from observer-off measurements. A clean sample doesn't establish stable updates across the whole run. After the file closes, summarize it with D03 `telemetry --metrics`; with only stdout, use `telemetry --stage base_train --log` (or `--stage sft`).

Only the coordinator clears a hold or authorizes further work; the launch operator can interrupt immediately on a hard stop. Stop for a verified pin, layout, parent, mask or ledger violation, exhausted resource limits, OOM, or persistent nonfinite loss or lack of progress beyond the registered limit. Check known compile, validation and save phases before calling a quiet log stalled. Interrupt the runner with Ctrl-C in its foreground terminal (or send SIGINT/SIGTERM to the runner); this ends the attempt, not a resumable pause. A pause means hold the next launch, or stop the active attempt if it cannot continue within its approved bounds. Continue an active job only unchanged and within those bounds. A noisy loss point, a large finite norm, or weak development evidence isn't a hard stop. Check D01/D02/D04 for mismatched controls first, then use D03 around a suspected optimizer transition or D05 on paired failures. Buy an intervention only if it can distinguish a named cause from an alternative.

Record the exit and keep the exact manifest and approval bytes, `attempt.json`, logs, receipts and saved checkpoint, metadata and optimizer files, including those from failures. Only the runner's checked `result.json` establishes completion; don't score a partial save as the planned endpoint. Charge executed work to exploration even if it produced no eligible checkpoint; mark unfinished charges as uncertain if the ledger cannot establish them. Redo an invalid attempt only after review, with fresh run/output tags and evidence paths but the same scientific settings and exact parent (or fresh start as originally planned). A change to schedule, layout, data exposure, seed or endpoint is a separate registered comparison with its own manifest and approval. Stock resume is a separately labeled diagnostic, not an exact redo.

After reconciling the endpoint, compare only the registered development evidence against its control. Use [D05 `paired-eval` and `after-round`](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty) to check receipts, uncertainty, the spending gates and remaining reserve. The coordinator records which result mattered, which explanation is still open, and whether to stop, repeat, fund a targeted comparison or freeze. Get independent review before each additional spend or before accepting an `after-round` receipt as the freeze and opening the audit. Observers and reports may collect, check and summarize evidence; they do not launch another job, promote a checkpoint or select the next branch.

### Freeze and release

Follow [D07](diagnostic-toolbox.md#d07-packaging-and-reporting) and course §§4/5.3.7. Keep the development commit and freeze receipt unchanged. After freeze, write the winner's `runs/experiment.sh`; it takes training `NPROC`, rebuilds the locked data and fixed tokenizer in README order, prepares the fixed RL pool only if used, and trains from scratch. Pin a descendant release revision that adds the runner without changing executable training or scoring inputs. Use D07's `official-eval --panel full` with the freeze to capture the frozen `stage:tag:step`, then package that same checkpoint with `scripts.make_submission`, the committed runner and the completed data card.

Reproduce from a fresh `NANOCHAT_BASE_DIR` with the evidenced training rank/batch layout. Verify the locked sources and tokenizer, exact stage and parent inputs, charged positions and FLOPs. Compare native captures separately; observer destinations, ledger UUIDs and timestamps are not part of input equality. Score the reproduced weights in a separate full-panel run on the archived original evaluator layout and rank count, regardless of the fresh training `NPROC`. Qualify the package in another run: offline on one full, non-MIG CUDA A100-80GB at batch size 256, with default BF16 and the fixed SDPA path. Report off-layout results with their observed settings; they don't qualify the package.

Repair package or setup defects on the same winner. D07 can authorize only the next eligible arm in the frozen order, and only after independent stage-charge checks prove the winner is within the strict cap and the pinned package has an independently verified two-hour deadline failure or CUDA OOM on the exact grader layout. Keep development ranking and the untouched audit unchanged.

This fallback is optional. It exists only if declared and bound to the actual next eligible frozen arm, and usable only with a separate contingent reserve for the failed winner's attempt and the fallback's release jobs. The standard quote reserves a restart, not that substitution. Without both the frozen binding and the booked path, do not assume a fallback is available.

If an A100 is not available, report the actual backend and record A100 latency, memory fit and offline qualification as **unknown**. Local results neither establish nor waive the [D07 release gate](diagnostic-toolbox.md#d07-packaging-and-reporting).

The [rubric](../project_description_BuildYourOwnLLM.pdf) assigns 30 points to performance, 30 to methodology, 15 each to analysis and the report, and 10 to reproducibility. Use the four core pages for the question and legal constraints, hypotheses and control, equal-FLOP rungs with model sizes and token and SFT/RL budgets, evidence for or against pilot transfer, and the final choice. Include paired official scores by subset, uncertainty, useful error and decontamination findings, and negative results. Show absolute and percentage compute, `C_data`, requested and realized RL domain tokens, and exploration outside lineage. Give runtime, limitations and fresh rebuild evidence. Put exact flags, seeds and the panel manifest, all exploration and pruned arms, exposure traces and checker data, score ledger, data card and reproduction audit in the appendix. Keep released-suite observations separate from hidden performance.
