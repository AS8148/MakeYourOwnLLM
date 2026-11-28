"""Compare the C0/C3/C4/C7 interaction using archived development scores."""

from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
import random

from . import decision as official
from . import strata
from .decision import require
from .exposure import _compare_fresh_captures, _consumed_capture
from .release import SEAL_SHA256


_TOOL = "factorial-eval"
_ARMS = ("C0", "C3", "C4", "C7")
_CONTRASTS = ("C4-C0", "C7-C3", "C7-C0", "(C7-C3)-(C4-C0)")
_FAMILIES = ("math", "code")


def _contrasts(a, b, c, d):
    dense_ffn, gqa_ffn = c - a, d - b
    return dense_ffn, gqa_ffn, d - a, gqa_ffn - dense_ffn


def _means(subsets):
    families = {f: sum(value for s, value in subsets.items() if s.startswith(f + "/")) / 2 for f in _FAMILIES}
    return {"macro": sum(subsets.values()) / len(official.SUBSETS), "families": families, "subsets": subsets}


def _delta(value):
    return {"delta": float(value), "exact_delta": [value.numerator, value.denominator]}


def _statistics(membership, grouped):
    # Sum each item's contrasts across matched seeds. Resample whole item
    # vectors to preserve the covariance between the two FFN effects.
    by_seed = {seed: {} for seed in grouped}
    rng = random.Random(official.BOOTSTRAP_SEED)
    estimates, draws = {}, {}
    for subset, ids in membership.items():
        vectors = [[_contrasts(*(arms[role][subset, item]["correct"] for role in _ARMS)) for item in ids]
                   for arms in grouped.values()]
        for seed, scores in zip(grouped, vectors, strict=True):
            by_seed[seed][subset] = [Fraction(sum(column), len(ids)) for column in zip(*scores)]
        histogram = Counter(tuple(map(sum, zip(*same_item))) for same_item in zip(*vectors))
        values = sorted(histogram)
        cumulative = list(accumulate(histogram[value] for value in values))
        n = len(ids) * len(grouped)
        estimates[subset] = [sum(rows) / len(grouped) for rows in zip(*(seed[subset] for seed in by_seed.values()))]
        draws[subset] = [tuple(sum(column) / n for column in zip(*rng.choices(values, cum_weights=cumulative, k=len(ids))))
                         for _ in range(official.DRAW_COUNT)]

    def exact_report(index, subsets):
        levels = _means({s: values[index] for s, values in subsets.items()})
        return {"macro": _delta(levels["macro"]), **{k: {s: _delta(v) for s, v in levels[k].items()}
                                                     for k in ("families", "subsets")}}

    def interval(samples):
        samples = sorted(samples)
        return [official._quantile(samples, p) for p in (.025, .975)]

    pooled = {}
    for index, label in enumerate(_CONTRASTS):
        levels = exact_report(index, estimates)
        columns = {s: [row[index] for row in values] for s, values in draws.items()}
        levels["macro"]["item_interval_95"] = interval(sum(row) / len(official.SUBSETS) for row in zip(*columns.values()))
        for family in _FAMILIES:
            family_columns = [v for s, v in columns.items() if s.startswith(family + "/")]
            levels["families"][family]["item_interval_95"] = interval(sum(row) / 2 for row in zip(*family_columns))
        for s, samples in columns.items():
            levels["subsets"][s]["item_interval_95"] = interval(samples)
        pooled[label] = levels
    return pooled, {seed: {label: exact_report(i, subsets) for i, label in enumerate(_CONTRASTS)}
                    for seed, subsets in by_seed.items()}


def _endpoint(base, slot, arm, seed, role, revision, cache, lock, expected):
    from scripts.experiment import MIXTURE, PT_BATCH, SFT_BATCH

    origin = slot["origin"]
    endpoint = official._spending_endpoint(base, origin, arm, seed, role, revision, cache)
    attempt = official._cached_receipt(base, {"receipt": origin["attempt"], "receipt_sha256": origin["attempt_sha256"]}, cache)
    result = official._cached_receipt(base, origin, cache)
    plan = attempt["plan"]
    pt, sft = plan["stages"]
    pt_flags, sft_flags = pt["user_config"], sft["user_config"]
    config, rate, _, decay = expected
    saved_config, saved_decay = endpoint["shape_and_decay"]
    require(official.digest_json(saved_config) == official.digest_json(config)
            and saved_decay == decay and plan["flops_per_position"] == rate,
            f"{role}: runner graph, counted work or native Muon decay does not match the registered arm")
    require(result["run_id"] == arm["run_id"] and all(plan[key] == lock[key] for key in ("tokenizer_sha256", "token_bytes_sha256")),
            f"{role}: official evaluation is not bound to the runner's run ID and locked tokenizer")
    require(pt_flags.get("matrix_optimizer", "muon") == "muon", f"{role}: the study requires the native Muon policy")
    require(pt_flags["batch_size"] == PT_BATCH and sft_flags["batch_size"] == SFT_BATCH
            and pt_flags["mixture"] == str(MIXTURE) and pt["data"] == {"pretrain": lock["sources"]["pretrain"]},
            f"{role}: PT must use the locked focused recipe and registered batch geometry")
    v9 = lock["sft_mixture"]["spec"]
    v9_sources = {entry.split(":", 1)[0] for entry in v9.split(",")}
    _, parent_tag, parent_step = pt["checkpoint_id"].split(":")
    require(sft_flags["mixture"] == v9 and sft["data"] == {"sft": {source: lock["sources"]["sft"][source] for source in v9_sources}}
            and sft_flags.get("source") == "base" and sft_flags.get("model_tag") == parent_tag
            and sft_flags.get("model_step") == int(parent_step) and sft_flags.get("load_optimizer") == 1
            and result["checkpoints"][1].get("warm_start") == {"requested": True, "rank_zero_reported_load": True},
            f"{role}: expected the locked V9 readout warm-started from the exact terminal PT parent")
    return endpoint


def _matched_consumed(base, endpoints, revision):
    observed = {}
    for kind in ("base", "sft"):
        reference = None
        for role, endpoint in endpoints.items():
            stage = endpoint["stage_bindings"][kind]
            layout, pins = stage["layout"], stage["pins"]
            require(isinstance(pins, list) and len(pins) == layout.world_size,
                    f"{role}/{kind}: expected one pinned consumed receipt for every rank")
            capture = _consumed_capture((official._pinned_receipt(base / pin["path"], pin["sha256"]) for pin in pins),
                                       layout=layout, stage=kind, run_id=stage["run_id"], revision=revision, checkpoint=stage)
            summary, _ = capture
            require(summary["start_step"] == 0 and summary["padded_positions"] == stage["positions"],
                    f"{role}/{kind}: consumed capture is not the complete fresh endpoint")
            if reference is None:
                reference, reference_layout = capture, layout
                observed[kind] = summary
            else:
                match = _compare_fresh_captures(reference, capture, reference_layout, layout)
                require(match["result"] == "match" and match["padded_positions"] == stage["positions"],
                        f"{role}/{kind}: consumed positions, tensors or masks differ from C0: {match}")
    return observed


def _run(args):
    from scripts.experiment import LOCK, ROOT, _model

    registration = official._pinned_receipt(args.manifest, args.manifest_sha256, kind="factorial registration")
    revision = registration["source_revision"]
    panels, _ = official.build_partitions(args.released)
    panel = panels["panels"]["development"]
    require(type(registration.get("schema_version")) is int and registration["schema_version"] == 1
            and registration.get("panel") == "development" and registration.get("panel_sha256") == panel["panel_sha256"]
            and official.text(revision), "expected a v1 factorial registration for the exact development panel")
    seeds = registration["paired_seeds"]
    require(isinstance(seeds, list) and seeds and all(type(seed) is int and seed in (42, 137, 271) for seed in seeds)
            and len(set(seeds)) == len(seeds), "declare unique planned paired seeds")
    groups = registration["seeds"]
    require(isinstance(groups, list) and [group["seed"] for group in groups] == seeds
            and all(type(group["seed"]) is int and set(group["arms"]) == set(_ARMS) for group in groups),
            "register exactly C0/C3/C4/C7 for each seed in declared order")
    lock = official._pinned_receipt(ROOT / LOCK, SEAL_SHA256, kind="focused recipe lock")
    with strata._cpu_offline_imports():
        expected = {role: _model(role) for role in _ARMS}
    base, cache = args.manifest.parent, {}
    seen_ids, seen_weights = set(), set()
    common_controls = None
    scores, evidence = {}, {}
    for group in groups:
        seed = group["seed"]
        rows, endpoints, arms = {}, {}, {}
        for role in _ARMS:
            slot = group["arms"][role]
            arm, rows[role] = official._arm(base, slot, panel, revision)
            require(arm["audit_freeze_sha256"] is None, f"{role}: an audit-frozen score is not development-only evidence")
            launch = official._artifact_object(base, slot["launch"], "receipt")
            require(launch.get("panel") == "development", f"{role}: official launch is not development-only")
            endpoint = _endpoint(base, slot, arm, seed, role, revision, cache, lock, expected[role])
            train_ids = {stage["checkpoint_id"] for stage in endpoint["stage_bindings"].values()}
            train_weights = {stage["model_sha256"] for stage in endpoint["stage_bindings"].values()}
            require(len(train_weights) == 2 and not (train_ids & seen_ids or train_weights & seen_weights),
                    "checkpoint IDs or bytes reused across arms or declared independent seeds")
            seen_ids.update(train_ids)
            seen_weights.update(train_weights)
            controls = {key: endpoint[key] for key in ("training_layout", "protocol", "pt_controls", "sft_controls", "pt_positions")}
            if common_controls is None:
                common_controls = controls
            require(controls == common_controls, f"{role} seed {seed}: training schedule, positions, layout or scoring protocol differs")
            endpoints[role] = endpoint
            stages = {kind: {k: stage[k] for k in ("checkpoint_id", "model_sha256", "meta_sha256", "positions", "realized_charge")}
                      | {"layout": asdict(stage["layout"]), "consumed_receipt_sha256": [pin["sha256"] for pin in stage["pins"]]}
                      for kind, stage in endpoint["stage_bindings"].items()}
            arms[role] = {"official": {k: arm[k] for k in ("checkpoint_id", "run_id", "launch_sha256", "rows_sha256",
                                                            "summary_sha256", "macro", "counts")},
                          "model_config": expected[role][0], "raw_pt_weight_decay": expected[role][3], "stages": stages,
                          "result_sha256": endpoint["receipt_sha256"], "attempt_sha256": endpoint["attempt_sha256"]}
        evidence[seed] = {"seed": seed, "arms": arms, "matched_consumed": _matched_consumed(base, endpoints, revision)}
        scores[seed] = rows
    contrasts, per_seed = _statistics({s: panel["membership"][s] for s in official.SUBSETS}, scores)
    return official._receipt(
        args, _TOOL, "development_factorial_diagnostic_not_official_ranking", panel="development",
        panel_sha256=panel["panel_sha256"], source_revision=revision, manifest_sha256=args.manifest_sha256,
        seeds=[evidence[seed] | {"contrasts": per_seed[seed]} for seed in seeds], contrasts=contrasts,
        training_layout=common_controls["training_layout"], evaluation_layout=common_controls["protocol"][0],
        source_and_tokenizer=common_controls["protocol"][1],
        bootstrap={"draws": official.DRAW_COUNT, "analysis_seed": official.BOOTSTRAP_SEED,
                   "method": "joint stratified percentile item bootstrap, shared item draws across arms and seeds",
                   "estimand": "equal training-seed mean of the four equally weighted official subset deltas",
                   "scope": "item uncertainty conditional on these checkpoints and panel; not training-seed uncertainty"},
        interpretation={"scope": "interaction of native KV-width and FFN packages, not isolated mechanisms or official rank",
                        "unknowns": ["realized optimizer updates and effective geometry", "activation memory", "latency"]},
    )


def register(subparsers):
    command = subparsers.add_parser(_TOOL, help="estimate the C0/C3/C4/C7 interaction from pinned development rows")
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--manifest-sha256", required=True)
    command.add_argument("--released", type=Path, default=Path("data/val"))
    command.set_defaults(handler=_run)
