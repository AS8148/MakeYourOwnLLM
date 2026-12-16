"""
Plan the compute of an experiment design BEFORE running it:

    C_total = C_pretrain + C_SFT + C_RL    <=    B = 3e18 FLOPs

Inference is fixed (the official configuration) and not charged, and C_data (model-based data
selection) is declared but not part of B: the report shows it separately.

The script uses the same FLOP formulas as the training scripts (the estimate_* methods of the model
in nanochat/gpt.py, and nanochat/compute.py), on a model built on the "meta" device: no GPU, no
memory, no checkpoint needed. You supply the design: model size, token counts, steps.

Examples (run from the repository root):
    python -m scripts.plan_budget                       # the baseline: d12, 12 tokens/param, SFT
    python -m scripts.plan_budget --depth 16 --tokens-per-param 8
    python -m scripts.plan_budget --depth 14 --fill     # pretrain on everything that is left
    python -m scripts.plan_budget --sweep               # model size vs. affordable pretraining
    python -m scripts.plan_budget --plan configs/plans/example.json  # several stages or sources
    python -m scripts.plan_budget --depth 16 --print-plan > my_plan.json  # a plan file from flags

Every report ends with training flags and data_flops values. It preserves explicit step counts
and rounds down to whole optimizer steps when given a token target or the remaining FLOPs.

Training FLOPs are estimate_flops() * tokens (~ 6*N per token plus attention, N = matmul params).
SFT counts every row of every batch (padding included): steps * batch_size * sequence length. RL
(a fixed pipeline, nanochat/rl.py) is planned by its math and code token budgets: its rollouts and
policy-gradient passes cost about rl.COST_PER_TOKEN x estimate_flops() per RL token (measured; the
ledger records the exact value). C_data: 2 * params * tokens scored by the model that selects your
data (e.g. a quality classifier; creating data is not allowed).
"""

import argparse
import copy
import json
import math

import torch

from nanochat import rl
from nanochat.compute import BUDGET_TOLERANCE, TOTAL_BUDGET_FLOPS, train_flops
from nanochat.gpt import (
    GPT,
    MODEL_ARCHITECTURE_DEFAULTS,
    add_model_architecture_arguments,
    build_model_config,
    build_scaling_reference_config,
    model_architecture_argv,
)

# Training throughput of the baseline (d12, bf16, SDPA) on one A100-80GB; ~55% MFU
A100_FLOPS_PER_SEC = 1.72e14
# Tokens per step of the d12 reference (base_train's default batch: 512 sequences of 1,024 tokens)
B_REF = 2**19
SFT_BATCH_SIZE = 512 # sequences per SFT step (the baseline's)
MODEL_DEFAULTS = {**MODEL_ARCHITECTURE_DEFAULTS, "vocab_size": 32768}

# -----------------------------------------------------------------------------
# Models and token counts

def build_model(spec):
    """A GPT on the meta device, from base_train-style arguments (depth, aspect_ratio, ...)."""
    vocab_size = MODEL_DEFAULTS["vocab_size"]
    assert spec.get("vocab_size", vocab_size) == vocab_size, (
        "The tokenizer is fixed: 32,768 tokens (README §5.2)")
    config = build_model_config(**spec)
    with torch.device("meta"):
        return GPT(config)


def scaling_params(model):
    """Transformer matrices + lm_head: the parameter count of tokens/param (as in base_train)."""
    counts = model.num_scaling_params()
    return counts["transformer_matrices"] + counts["lm_head"]


def default_batch_size(model, spec):
    """base_train's default --batch-size (sequences per step): ~B_REF x (N / N_d12)^0.383 tokens."""
    aspect_ratio = spec.get("aspect_ratio", MODEL_DEFAULTS["aspect_ratio"])
    ref_config = build_scaling_reference_config(model.config, aspect_ratio=aspect_ratio)
    with torch.device("meta"):
        ref = GPT(ref_config)
    ratio = scaling_params(model) / scaling_params(ref)
    return max(1, 2 ** round(math.log2(B_REF * ratio ** 0.383)) // model.config.sequence_len)


def describe(model):
    """Format a one-line architecture, parameter count, and FLOP/token summary for `model`."""
    c = model.config
    return (f"d{c.n_layer}: {c.n_layer} slots, width {c.n_embd}, "
            f"{c.n_head}Q/{c.n_kv_head}KV heads, {c.mlp_type}, context {c.sequence_len} | "
            f"{model.num_scaling_params()['total'] / 1e6:.1f}M total params, "
            f"{model.num_stored_matmul_params() / 1e6:.1f}M stored matrix weights, "
            f"{model.num_matmul_params() / 1e6:.1f}M executed uses/position | "
            f"{model.estimate_flops():.3g} FLOPs per training token")


# -----------------------------------------------------------------------------
# Costing a plan

def _resolve_counts(stage):
    """Normalize the plan's whole counts once for both costing and trainer flags."""
    if stage.get("stage") == "rl":  # The fixed RL CLI accepts float token budgets.
        return stage
    resolved = {}
    for field in ("steps", "batch_size"):
        if field not in stage:
            continue
        value = stage[field]
        if field == "batch_size" and value is None:
            continue  # An unspecified batch takes the stage's default.
        if type(value) is int:
            continue
        if type(value) is not float or not value.is_integer():
            label = f"{stage['model']} {stage.get('stage', 'pretraining')}"
            raise ValueError(f"{label} {field} must be an integer count; got {value!r}")
        resolved[field] = int(value)
    return stage | resolved if resolved else stage


def stage_cost(stage, model):
    """(description, FLOPs) of one training stage."""
    kind = stage.get("stage", "pretraining")
    if kind == "rl":
        math_tokens, code_tokens = stage.get("math_tokens", 0), stage.get("code_tokens", 0)
        what = f"{math_tokens:.3g} math + {code_tokens:.3g} code RL tokens"
        return what, (math_tokens + code_tokens) * rl.COST_PER_TOKEN * model.estimate_flops()
    if "steps" in stage:
        batch = stage.get("batch_size")
        if batch is None:
            batch = SFT_BATCH_SIZE
        seq_len = model.config.sequence_len
        tokens = stage["steps"] * batch * seq_len
        what = f"{stage['steps']} steps x {batch} x {seq_len} tokens"
    elif "tokens_per_param" in stage:
        tokens = stage["tokens_per_param"] * scaling_params(model)
        what = f"{tokens:.3g} tokens ({stage['tokens_per_param']:g} tokens/param)"
    else:
        tokens = stage.get("tokens", 0)
        what = f"{tokens:.3g} tokens ({tokens / scaling_params(model):.1f} tokens/param)"
    return what, train_flops(model, tokens)


def stage_term(stage):
    """The budget term of a stage: C_pretrain (base_train), C_SFT (chat_sft) or C_RL (chat_rl)."""
    return {"sft": "C_SFT", "rl": "C_RL"}.get(stage.get("stage", "pretraining"), "C_pretrain")


def stage_label(stage):
    """'<model> <stage>', the label of a stage in the report."""
    return f"{stage['model']} {stage.get('stage', 'pretraining')}"


def cost(plan, budget=TOTAL_BUDGET_FLOPS):
    """Compute per-stage training FLOPs, declared `C_data`, and budget compliance for `plan`."""
    stages = [_resolve_counts(stage) for stage in plan.get("train", [])]
    models = {name: build_model(spec) for name, spec in plan["models"].items()}
    rows = [] # (part, label, description, flops)
    stage_flops = {} # index in plan["train"] -> FLOPs
    fill = None
    for i, stage in enumerate(stages):
        if stage.get("fill"):
            fill = i
            continue
        what, flops = stage_cost(stage, models[stage["model"]])
        stage_flops[i] = flops
        rows.append((stage_term(stage), stage_label(stage), what, flops))
    data_rows = [] # C_data: declared, not part of B
    for source in plan.get("data", []):
        if "flops" in source:
            flops, what = source["flops"], ""
        else:
            flops = 2 * source["params"] * source["tokens"]
            what = f"2 x {source['params']:.3g} params x {source['tokens']:.3g} tokens"
        data_rows.append(("C_data", source.get("source", "data"), what, flops))
    if fill is not None: # pretraining that uses whatever is left
        stage = stages[fill]
        model = models[stage["model"]]
        left = max(0.0, budget - sum(r[3] for r in rows))
        stage_flops[fill] = left
        tokens = left / model.estimate_flops()
        what = f"{tokens:.3g} tokens ({tokens / scaling_params(model):.1f} tokens/param)"
        rows.insert(0, (stage_term(stage), f"{stage_label(stage)} (fill)", what, left))
    total = sum(r[3] for r in rows)
    return {"models": models, "rows": rows, "data_rows": data_rows, "total": total,
            "budget": budget,
            "stage_flops": [(stage, stage_flops[i]) for i, stage in enumerate(stages)],
            "within": total <= budget * (1 + BUDGET_TOLERANCE)}


def training_flags(plan, report):
    """Return (label, command, note) for each projected training stage."""
    lines, started = [], set()
    for stage, flops in report["stage_flops"]:
        name, kind = stage["model"], stage.get("stage", "pretraining")
        model = report["models"][name]
        if kind == "rl":
            command = (f"python -m scripts.chat_rl --model-tag <tag of the SFT model> "
                       f"--math-tokens {stage.get('math_tokens', 0)} "
                       f"--code-tokens {stage.get('code_tokens', 0)}")
            note = (f"the fixed RL pipeline; its exact cost is in the ledger "
                    f"(~{rl.COST_PER_TOKEN:g} x training FLOPs per token)")
            lines.append((f"{name} rl", command, note))
            continue
        spec = plan["models"][name]
        batch = stage.get("batch_size")
        if batch is None:
            fixed_batch = kind == "sft" or "steps" in stage
            batch = SFT_BATCH_SIZE if fixed_batch else default_batch_size(model, spec)
        seq_len = model.config.sequence_len
        positions_per_step = batch * seq_len
        if "steps" in stage and not stage.get("fill"):
            steps = stage["steps"]
        else:
            steps = int(flops // train_flops(model, positions_per_step))
        label = f"{name} {kind}"
        if steps <= 0:
            lines.append((label, "# no training command", "the stage has no whole optimizer step"))
            continue
        if kind == "sft":
            command = f"python -m scripts.chat_sft --num-iterations {steps} --batch-size {batch}"
            note = (f"{batch} sequences of {seq_len} tokens per step, padding included; "
                    "SFT stops earlier if the mixture runs out")
            lines.append((label, command, note))
        else:
            seed = f" --seed {stage['seed']}" if stage.get("seed") is not None else ""
            positions = steps * positions_per_step
            note = (f"{steps} steps x {batch} x {seq_len} tokens = {positions:.3g} "
                    f"tokens ({positions / scaling_params(model):.1f} tokens/param)")
            if name in started:
                init = "--init-from <tag of the previous stage>"
            else:
                architecture = {k: spec[k] for k in MODEL_ARCHITECTURE_DEFAULTS if k in spec}
                init = " ".join(model_architecture_argv(**architecture))
                started.add(name)
            command = (f"python -m scripts.base_train {init} --num-iterations {steps} "
                       f"--batch-size {batch}{seed}")
            lines.append((label, command, note))
    for _, source, _, flops in report["data_rows"]:
        note = f"declared in the data config entry of: {source} (not in B)"
        lines.append(("data", f'"data_flops": {flops}', note))
    return lines


def print_report(plan, report):
    """Print the formatted budget breakdown and projected trainer flags for `plan`."""
    b = report["budget"]
    print("Models")
    for name, model in report["models"].items():
        print(f"  {name:10s} {describe(model)}")
    print(f"\nBudget B = {b:.2e} FLOPs")
    for part, label, what, flops in report["rows"]:
        label = label if len(label) <= 32 else label[:29] + "..."
        print(f"  {part:10s} {label:32s} {what:52s} {flops:10.3e} {100 * flops / b:7.2f}%")
    if report["within"]:
        status = "OK, within budget"
    else:
        status = (f"OVER BUDGET (limit {b * (1 + BUDGET_TOLERANCE):.3e} incl. "
                  f"{100 * BUDGET_TOLERANCE:.0f}% tolerance)")
    total = report["total"]
    print(f"  {'C_total':10s} {'':32s} {'':52s} {total:10.3e} {100 * total / b:7.2f}%   {status}")
    for part, label, what, flops in report["data_rows"]:
        label = label if len(label) <= 32 else label[:29] + "..."
        print(f"  {part:10s} {label:32s} {what:52s} {flops:10.3e}   declared, not in B")
    pre = [s for s in plan.get("train", [])
           if s.get("stage", "pretraining") == "pretraining" and not s.get("fill")]
    if total < b and pre:
        model = report["models"][pre[0]["model"]]
        print(f"  Left: {b - total:.3e} FLOPs = {(b - total) / model.estimate_flops():.3g} more "
              f"pretraining tokens for {pre[0]['model']} (or use --fill)")
    print(f"  Training time: ~{total / A100_FLOPS_PER_SEC / 3600:.1f} h on one A100-80GB "
          f"(at the baseline's {A100_FLOPS_PER_SEC:.2e} FLOP/s; smaller models reach a lower "
          f"utilization)")

    print("\nFlags for your experiment runner (they fix the compute of each stage; "
          "add --model-tag, --mixture, ... yourself):")
    for label, command, note in training_flags(plan, report):
        print(f"  {label:20s} {command}\n  {'':20s}   # {note}")


def print_sweep(plan, depths):
    """For each depth, print the pretraining tokens that the budget left by the plan pays for."""
    print(f"{'depth':>5s} {'width':>5s} {'params':>8s} {'FLOPs/tok':>9s} "
          f"{'pretrain tokens':>15s} {'tokens/param':>12s}")
    for depth in depths:
        p = copy.deepcopy(plan)
        p["models"]["policy"]["depth"] = depth
        for stage in p["train"]:
            if stage["model"] == "policy" and stage.get("stage", "pretraining") == "pretraining":
                stage.pop("tokens", None)
                stage.pop("tokens_per_param", None)
                stage.pop("steps", None)
                stage["fill"] = True
        r = cost(p)
        model = r["models"]["policy"]
        tokens = r["rows"][0][3] / model.estimate_flops()
        params = scaling_params(model)
        print(f"{depth:5d} {model.config.n_embd:5d} {params / 1e6:7.1f}M "
              f"{model.estimate_flops():9.2e} {tokens:15.3g} {tokens / params:12.1f}")
    print(f"Each row spends the whole budget: ~{r['total'] / A100_FLOPS_PER_SEC / 3600:.1f} h of "
          f"training on one A100 at the baseline's utilization (small models run at a lower one). "
          f"nanochat's tuned ratio is ~12 tokens/param.")
    print("Pick a depth, then run with --depth <D> --fill to get the training flags of that "
          "design.")

# -----------------------------------------------------------------------------

def plan_from_args(args):
    """Build a plan dictionary from CLI architecture, training, and data-cost arguments."""
    model = {k: getattr(args, k, MODEL_DEFAULTS[k]) for k in MODEL_DEFAULTS} # vocab_size: no flag
    pretraining = {"model": "policy", "stage": "pretraining"}
    if args.seed is not None:
        pretraining["seed"] = args.seed
    if args.fill:
        pretraining["fill"] = True
    elif args.pretrain_tokens is not None:
        pretraining["tokens"] = args.pretrain_tokens
    else:
        pretraining["tokens_per_param"] = args.tokens_per_param
    train = [pretraining]
    if args.sft_steps > 0:
        train.append({"model": "policy", "stage": "sft", "steps": args.sft_steps,
                      "batch_size": args.sft_batch_size})
    if args.rl_math_tokens > 0 or args.rl_code_tokens > 0:
        train.append({"model": "policy", "stage": "rl", "math_tokens": args.rl_math_tokens,
                      "code_tokens": args.rl_code_tokens})
    data = []
    if args.data_flops > 0:
        data.append({"source": "declared", "flops": args.data_flops})
    if args.data_params > 0:
        data.append({"source": "model-based selection", "params": args.data_params,
                     "tokens": args.data_tokens})
    return {"models": {"policy": model}, "train": train, "data": data}


def main():
    """Parse CLI flags and print a single plan report or depth sweep table."""
    parser = argparse.ArgumentParser(
        description="Plan C_total = C_pretrain + C_SFT + C_RL of an experiment design")
    parser.add_argument("--plan", type=str, default=None,
                        help="a plan file (json): several models, stages, data sources "
                             "(see configs/plans/)")
    parser.add_argument("--print-plan", action="store_true",
                        help="print the plan built from the flags (json) and exit")
    parser.add_argument("--sweep", type=str, nargs="?", const="4,6,8,10,12,14,16,18,20",
                        default=None,
                        help="depths to compare: each one pretrains on everything left after "
                             "SFT/RL/data")
    add_model_architecture_arguments(parser)
    # training
    parser.add_argument("--seed", type=int, default=None,
                        help="explicit seed to include in pretraining flags")
    parser.add_argument("--tokens-per-param", type=float, default=12,
                        help="pretraining tokens per scaling param "
                             "(turned into base_train's --num-iterations)")
    parser.add_argument("--pretrain-tokens", type=float, default=None,
                        help="pretraining tokens (overrides --tokens-per-param)")
    parser.add_argument("--fill", action="store_true",
                        help="pretrain on all the budget that is left")
    parser.add_argument("--sft-steps", type=int, default=85,
                        help="SFT optimizer steps (the baseline does 85)")
    parser.add_argument("--sft-batch-size", type=int, default=SFT_BATCH_SIZE,
                        help="SFT sequences per step (chat_sft's --batch-size)")
    parser.add_argument("--rl-math-tokens", type=float, default=0,
                        help="RL tokens on math problems (chat_rl --math-tokens)")
    parser.add_argument("--rl-code-tokens", type=float, default=0,
                        help="RL tokens on code problems (chat_rl --code-tokens)")
    # data
    parser.add_argument("--data-flops", type=float, default=0.0,
                        help="C_data you already know (declared, not in B)")
    parser.add_argument("--data-params", type=float, default=0.0,
                        help="active params of the model that scores/selects your data")
    parser.add_argument("--data-tokens", type=float, default=0.0, help="tokens that model scores")
    args = parser.parse_args()

    if args.plan:
        with open(args.plan, "r", encoding="utf-8") as f:
            plan = json.load(f)
    else:
        plan = plan_from_args(args)
    if args.print_plan:
        print(json.dumps(plan, indent=2))
        return
    if args.sweep is None:
        print_report(plan, cost(plan))
        return
    # sweep: the policy's pretraining takes whatever is left; everything else stays as planned
    print_sweep(plan, [int(d) for d in args.sweep.split(",")])


if __name__ == "__main__":
    main()
