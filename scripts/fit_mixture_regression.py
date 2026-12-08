"""
Fit the quadratic mixture model of the pretraining-mixture study: read the finished runs, average
the runs of each mixture, fit the metric as a quadratic function of the mixture weights, check the
fit by leaving one mixture out, and search the best predicted mixture on a grid.

python -m scripts.fit_mixture_regression results/regmix/                    # the dev loss
python -m scripts.fit_mixture_regression results/regmix/ --metric final_score   # selection half
python -m scripts.fit_mixture_regression results/regmix/ --metric subset/math/arithmetic --half all
python -m scripts.fit_mixture_regression results/regmix/ --output results/regmix/fit.csv \
    --figure results/regmix/fit.png

Input: the run records (*run_record.json, scripts/record_run.py) below the given paths. The
mixture of a run is the `mixture` of the last pretraining stage of its record, as weights of
--sources (a source missing from the mixture has weight 0). The metric (--metric):
    dev_loss          from the *dev_loss.json in the directory of the run record
                      (scripts/evaluate_dev_loss.py); runs without one are skipped and listed
    any other         a score, named and in percent as scripts/summarize_runs.py prints them:
                      final_score, family/math, subset/math/arithmetic, ...
Scores are read on one half of the validation suite (--half, scripts/score_validation_halves.py):
    selection         the default: every choice of the project reads only this half
    held_out          read once, at the end, for the reported number
    all               the whole suite, from the run record's summary
With selection or held_out, a score is computed from the run's *outputs.jsonl (in the directory of
its run record) on that half of --suite, with the functions of score_validation_halves; runs
without one are skipped and listed. --half never applies to dev_loss, which does not read the
validation suite.
Direction, one rule: dev_loss is a loss and is minimised; every other metric is a score of the
evaluation and is maximised (LOSS_METRICS).
The runs should differ only in their pretraining mixture and seed: when the SFT mixtures of their
last SFT stages differ, a warning says that the mean of a mixture pools them.

The model is Scheffé's quadratic mixture model, without intercept because the weights sum to 1:
    y = sum_i b_i w_i + sum_{i<j} b_ij w_i w_j
(6 coefficients for 3 sources), fitted by least squares on the mean of each mixture. It needs at
least as many mixtures as coefficients, and one more for the leave-one-out error. Reported:
    residual std    sqrt(sum of squared residuals / (mixtures - coefficients))
    leave-one-out   root mean square error of each mixture's mean predicted by a fit on the others
    seed std        mean over the mixtures with 2 runs or more of the sample std of their runs
The model predicts a held-out mixture within the seed noise when leave-one-out <= seed std.
The search scores every mixture of a grid of step --grid-step over the simplex with the first
source >= --min-first, and prints the best predicted mixture and the best measured one in the
`source:weight,...` form of `base_train --mixture` (weights rounded to 3 digits, zeros left out).

Output: the table of mixtures (best first), the fit and the search. --output saves one row per
mixture, per coefficient, the fit and the two best mixtures, each with the metric and the half
it was read on (empty for dev_loss), as csv or json like summarize_runs;
--figure draws the predicted surface and the measured means (3 sources; needs matplotlib, which
the dev group installs). Only aggregate numbers are read: scores, losses, mixture weights.
"""

import argparse
import itertools
import json
import math

import numpy as np

from nanochat.compute import STAGE_TERMS
from scripts.count_error_types import OUTPUTS_SUFFIX, file_next_to, read_json_lines
from scripts.evaluate_dev_loss import DEV_LOSS_SUFFIX
from scripts.score_validation_halves import (
    EVERY_PROBLEM,
    HALVES,
    half_metrics,
    validation_halves,
)
from scripts.summarize_runs import (
    RECORD_SUFFIX,
    find_files,
    load_records,
    mean_and_std,
    save_table,
    seed_label,
    summary_metrics,
)
from tasks.eval_suite import load_suite

DEFAULT_SOURCES = "fineweb,finemath,codeparrot_parsable"  # the sources of configs/data/math_code
LOSS_METRICS = ("dev_loss",)  # minimised; every other metric is a score and is maximised
WEIGHT_DIGITS = 6  # mixtures whose weights agree to 6 digits are the same mixture
SPEC_DIGITS = 3  # digits of the printed weights (the rounding of configs/mixtures)

# -----------------------------------------------------------------------------
# The mixture model


def design_matrix(weights):
    """(mixtures, terms) matrix of the model: the weights, then their products two by two."""
    weights = np.asarray(weights, dtype=float)  # (n, k)
    pairs = itertools.combinations(range(weights.shape[1]), 2)
    products = [weights[:, i] * weights[:, j] for i, j in pairs]
    return np.column_stack([weights] + products)  # (n, k + k(k-1)/2)


def term_names(sources):
    """The names of the model's terms: the sources, then their products two by two."""
    return list(sources) + [f"{a}*{b}" for a, b in itertools.combinations(sources, 2)]


def identifiable(weights):
    """True when the mixtures determine every coefficient (as many as terms, full rank)."""
    matrix = design_matrix(weights)
    return matrix.shape[0] >= matrix.shape[1] and np.linalg.matrix_rank(matrix) == matrix.shape[1]


def fit_coefficients(weights, values):
    """The least-squares coefficients of the model on these mixtures and values."""
    assert identifiable(weights), "The mixtures do not determine the coefficients"
    coefficients, *_ = np.linalg.lstsq(design_matrix(weights), np.asarray(values), rcond=None)
    return coefficients


def predict(coefficients, weights):
    """The model's values at these mixtures."""
    return design_matrix(weights) @ coefficients


def residual_std(weights, values, coefficients):
    """sqrt(sum of squared residuals / degrees of freedom), or None with no degree of freedom."""
    freedom = len(values) - len(coefficients)
    if freedom <= 0:
        return None
    residuals = np.asarray(values) - predict(coefficients, weights)
    return float(np.sqrt(np.sum(residuals**2) / freedom))


def leave_one_out_predictions(weights, values):
    """Each mixture's value predicted by a fit on the other mixtures, or None if one is unfit."""
    weights, values = np.asarray(weights, dtype=float), np.asarray(values, dtype=float)
    predictions = []
    for i in range(len(values)):
        others = np.arange(len(values)) != i
        if not identifiable(weights[others]):
            return None
        coefficients = fit_coefficients(weights[others], values[others])
        predictions.append(float(predict(coefficients, weights[i : i + 1])[0]))
    return np.array(predictions)


def root_mean_square_error(predictions, values):
    """sqrt(mean((prediction - value)^2))."""
    return float(np.sqrt(np.mean((np.asarray(predictions) - np.asarray(values)) ** 2)))


def simplex_grid(num_sources, step, min_first):
    """(points, num_sources): the mixtures with weights in multiples of step, first >= min_first."""
    parts = round(1 / step)
    assert math.isclose(parts * step, 1.0), f"--grid-step must divide 1, got {step}"
    points = []
    for counts in itertools.product(range(parts + 1), repeat=num_sources - 1):
        first = parts - sum(counts)
        # Compared in grid units, so that 0.2 is not lost to rounding (0.2 / 0.05 = 3.9999...)
        if first >= 0 and first >= min_first * parts - 1e-9:
            points.append((first,) + counts)
    return np.array(points, dtype=float) / parts


def best_index(values, lower_is_better):
    """Index of the best value: the lowest for a loss, the highest for a score."""
    return int(np.argmin(values) if lower_is_better else np.argmax(values))


# -----------------------------------------------------------------------------
# Runs and mixtures


def last_stage(record, term):
    """The last ledger stage of a budget term ("pretrain", "sft", "rl") of a run record, or None."""
    stages = [s for s in record["stages"] if STAGE_TERMS.get(s["stage"], "pretrain") == term]
    return stages[-1] if stages else None


def pretraining_mixture(record):
    """{source: weight} of the last pretraining stage of a run record."""
    stage = last_stage(record, "pretrain")
    assert stage is not None, f"{record['path']} has no pretraining stage"
    return stage["mixture"]


def mixture_weights(mixture, sources):
    """The weights of the sources in a mixture (0 for a missing one), rounded to WEIGHT_DIGITS."""
    unknown = set(mixture) - set(sources)
    assert not unknown, f"Mixture {mixture} has sources outside --sources: {sorted(unknown)}"
    return tuple(round(float(mixture.get(source, 0.0)), WEIGHT_DIGITS) for source in sources)


def metric_half(metric, half):
    """The half of the validation suite a metric is read on: None for dev_loss."""
    return None if metric in LOSS_METRICS else half


def needed_file(metric, half):
    """The suffix of the file next to the run record that the metric needs, or None."""
    if metric in LOSS_METRICS:
        return DEV_LOSS_SUFFIX
    return None if half == EVERY_PROBLEM else OUTPUTS_SUFFIX


def run_value(record, metric, half, halves):
    """The metric of a run (see the module docstring), or None when its file is missing."""
    suffix = needed_file(metric, half)
    path = None if suffix is None else file_next_to(record["path"], suffix)
    if suffix is not None and path is None:
        return None
    if metric in LOSS_METRICS:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["dev_loss"]
    if half == EVERY_PROBLEM:
        metrics = summary_metrics(record["summary"])
    else:
        metrics = half_metrics(read_json_lines(path), halves, half)
    assert metric in metrics, f"Unknown --metric {metric}: dev_loss or one of {sorted(metrics)}"
    return metrics[metric]


def load_runs(paths, sources, metric, half=EVERY_PROBLEM, halves=None):
    """(runs, skipped): one {path, seed, weights, sft, value} per record; skipped lack a file."""
    runs, skipped = [], []
    for record in load_records(find_files(paths, RECORD_SUFFIX)):
        value = run_value(record, metric, half, halves)
        if value is None:
            skipped.append(record["path"])
            continue
        weights = mixture_weights(pretraining_mixture(record), sources)
        runs.append({"path": record["path"], "seed": seed_label(record), "weights": weights})
        runs[-1]["sft"] = (last_stage(record, "sft") or {}).get("mixture")
        runs[-1]["value"] = value
    return runs, skipped


def mixture_table(runs, lower_is_better):
    """One {weights, mean, std, n, seeds} per mixture, the best mean first."""
    groups = {}
    for run in runs:
        groups.setdefault(run["weights"], []).append(run)
    table = []
    for weights, group in groups.items():
        mean, std, n = mean_and_std({"value": run["value"]} for run in group)["value"]
        seeds = " ".join(sorted(run["seed"] for run in group))
        table.append({"weights": weights, "mean": mean, "std": std, "n": n, "seeds": seeds})
    return sorted(table, key=lambda row: row["mean"], reverse=not lower_is_better)


def mean_seed_std(table):
    """The mean of the per-mixture seed std over the mixtures with 2 runs or more, or None."""
    stds = [row["std"] for row in table if row["std"] is not None]
    return sum(stds) / len(stds) if stds else None


# -----------------------------------------------------------------------------
# The fit of a table


def missing_mixtures_message(table, sources):
    """Why the table cannot be fitted, or None when it can."""
    terms = len(term_names(sources))
    weights = [row["weights"] for row in table]
    if len(table) < terms:
        return (
            f"Found {len(table)} mixture(s); the quadratic model of {len(sources)} sources has "
            f"{terms} coefficients and needs at least {terms} mixtures ({terms + 1} for the "
            "leave-one-out error): no fit."
        )
    if not identifiable(weights):
        rank = np.linalg.matrix_rank(design_matrix(weights))
        return (
            f"The {len(table)} mixtures do not determine the {terms} coefficients (the model's "
            f"matrix has rank {rank}): no fit."
        )
    return None


def fit_table(table, sources, grid_step, min_first, lower_is_better):
    """The fit of the per-mixture means: coefficients, errors and the best grid mixture."""
    weights = np.array([row["weights"] for row in table])
    means = np.array([row["mean"] for row in table])
    coefficients = fit_coefficients(weights, means)
    loo = leave_one_out_predictions(weights, means)
    grid = simplex_grid(len(sources), grid_step, min_first)
    grid_values = predict(coefficients, grid)
    best = best_index(grid_values, lower_is_better)
    return {
        "coefficients": dict(zip(term_names(sources), coefficients.tolist())),
        "predicted": predict(coefficients, weights).tolist(),
        "residual_std": residual_std(weights, means, coefficients),
        "loo_predicted": None if loo is None else loo.tolist(),
        "loo_rmse": None if loo is None else root_mean_square_error(loo, means),
        "best_predicted": {
            "weights": tuple(grid[best].tolist()),
            "value": float(grid_values[best]),
        },
        "grid": grid,
        "grid_values": grid_values,
    }


# -----------------------------------------------------------------------------
# Printing and saving


def mixture_spec(sources, weights):
    """The `source:weight,...` form of base_train --mixture, weights rounded, zeros left out."""
    parts = [
        f"{source}:{round(weight, SPEC_DIGITS):g}"
        for source, weight in zip(sources, weights)
        if round(weight, SPEC_DIGITS) > 0
    ]
    return ",".join(parts)


def format_number(value):
    """A value with 4 decimals, or '-' when there is none."""
    return "-" if value is None else f"{value:.4f}"


def format_header(runs, lower_is_better, half, suite):
    """The first line: number of runs, direction and, for a score, the half it is read on."""
    line = f"{len(runs)} run(s); {'lower' if lower_is_better else 'higher'} is better"
    if half == EVERY_PROBLEM:
        return line + "; scores on the whole suite (run records)"
    if half is not None:
        return line + f"; scores on the {half} half of {suite}"
    return line


def format_table(table, sources, metric, fit):
    """The table of mixtures: weights, mean ± std (n), seeds, and the fitted values if any."""
    lines = [f"{len(table)} mixture(s), metric {metric}, best first ({' / '.join(sources)}):"]
    for i, row in enumerate(table):
        weights = " / ".join(f"{w:.3f}" for w in row["weights"])
        spread = f" ± {row['std']:.4f}" if row["std"] is not None else ""
        line = f"  {weights}  {row['mean']:.4f}{spread} (n={row['n']}, seeds {row['seeds']})"
        if fit is not None:
            loo = fit["loo_predicted"][i] if fit["loo_predicted"] is not None else None
            line += f"  fit {format_number(fit['predicted'][i])}  left out {format_number(loo)}"
        lines.append(line)
    return "\n".join(lines)


def format_fit(fit, seed_std):
    """The coefficients and the three errors of the fit."""
    lines = ["Quadratic mixture model (least squares on the means):"]
    for term, value in fit["coefficients"].items():
        lines.append(f"  {term:<44s} {value:10.4f}")
    lines.append(f"  residual std                 {format_number(fit['residual_std'])}")
    lines.append(f"  leave-one-mixture-out RMSE   {format_number(fit['loo_rmse'])}")
    lines.append(f"  mean seed std                {format_number(seed_std)}")
    return "\n".join(lines)


def format_search(table, sources, fit, grid_step, min_first):
    """The best predicted mixture of the grid and the best measured mixture."""
    lines = []
    if fit is not None:
        best = fit["best_predicted"]
        lines.append(
            f"Best predicted on the {grid_step:g} grid ({sources[0]} >= {min_first:g}): "
            f"{mixture_spec(sources, best['weights'])}  predicted {best['value']:.4f}"
        )
    lines.append(
        f"Best measured: {mixture_spec(sources, table[0]['weights'])}  mean {table[0]['mean']:.4f}"
    )
    return "\n".join(lines)


def mixture_row(kind, reading, sources, weights):
    """The start of a saved row about one mixture: kind, metric and half, weights and spec."""
    row = {"row": kind, **reading, **dict(zip(sources, weights))}
    row["mixture"] = mixture_spec(sources, weights)
    return row


def table_rows(table, sources, reading, fit, seed_std):
    """Rows of the saved table: mixtures, coefficients, the fit and the two best mixtures."""
    rows = []
    for i, row in enumerate(table):
        saved = mixture_row("mixture", reading, sources, row["weights"])
        saved.update({key: row[key] for key in ("mean", "std", "n", "seeds")})
        if fit is not None:
            saved["predicted"] = fit["predicted"][i]
            loo = fit["loo_predicted"]
            saved["loo_predicted"] = loo[i] if loo is not None else None
        rows.append(saved)
    rows.append(mixture_row("best_measured", reading, sources, table[0]["weights"]))
    rows[-1]["mean"] = table[0]["mean"]
    if fit is None:
        return rows
    for term, value in fit["coefficients"].items():
        rows.append({"row": "coefficient", **reading, "term": term, "value": value})
    rows.append({"row": "fit", **reading, "n": len(table), "seed_std": seed_std})
    rows[-1].update({key: fit[key] for key in ("residual_std", "loo_rmse")})
    best_weights = fit["best_predicted"]["weights"]
    rows.append(mixture_row("best_predicted", reading, sources, best_weights))
    rows[-1]["predicted"] = fit["best_predicted"]["value"]
    return rows


def draw_figure(table, sources, metric, fit, path):
    """The predicted surface over the grid and the measured means, in the plane of sources 2, 3."""
    assert len(sources) == 3, "--figure draws 3 sources (two free weights)"
    try:
        import matplotlib
    except ImportError as error:
        raise RuntimeError("--figure needs matplotlib: uv sync --extra gpu --group dev") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6, 5))
    grid, values = fit["grid"], fit["grid_values"]
    surface = axes.tricontourf(grid[:, 1], grid[:, 2], values, levels=12, cmap="Blues")
    figure.colorbar(surface, ax=axes, label=f"predicted {metric}")
    # The measured means, labelled with their value
    measured = np.array([row["weights"] for row in table])
    axes.scatter(measured[:, 1], measured[:, 2], s=40, color="black", zorder=3, label="measured")
    for row in table:
        axes.annotate(
            f"{row['mean']:.3f}",
            (row["weights"][1], row["weights"][2]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=9,
        )
    best = fit["best_predicted"]["weights"]
    axes.scatter(
        [best[1]],
        [best[2]],
        s=160,
        marker="*",
        color="darkorange",
        zorder=4,
        label="best predicted",
    )
    # A margin, so that the points and labels on the edges of the simplex are not cut
    top = float(grid[:, 1:].max())
    axes.set_xlim(-0.04, top + 0.12)
    axes.set_ylim(-0.04, top + 0.06)
    axes.set_xlabel(f"{sources[1]} weight ({sources[0]} = 1 - the other two)")
    axes.set_ylabel(f"{sources[2]} weight")
    axes.legend(loc="upper right", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv=None):
    """Read the runs, print the table, the fit and the search, and save them if asked."""
    parser = argparse.ArgumentParser(description="Quadratic mixture model of the mixture runs")
    parser.add_argument("paths", nargs="+", help="run records, or directories to search for them")
    parser.add_argument("--sources", default=DEFAULT_SOURCES, help="comma-separated sources")
    parser.add_argument("--metric", default="dev_loss", help="dev_loss, final_score, family/...")
    parser.add_argument(
        "--half",
        default="selection",
        choices=HALVES + (EVERY_PROBLEM,),
        help="half of the suite the scores are read on (never applies to dev_loss)",
    )
    parser.add_argument("--suite", default="data/val", help="the suite the outputs were scored on")
    parser.add_argument("--grid-step", type=float, default=0.05, help="step of the search grid")
    parser.add_argument("--min-first", type=float, default=0.2, help="lowest weight of source 1")
    parser.add_argument("--output", default=None, help="save the tables here (.csv or .json)")
    parser.add_argument("--figure", default=None, help="draw the fitted surface here (.png)")
    args = parser.parse_args(argv)
    sources = args.sources.split(",")
    assert len(sources) >= 2, f"--sources needs 2 sources or more, got {sources}"
    lower_is_better = args.metric in LOSS_METRICS
    half = metric_half(args.metric, args.half)
    reading = {"metric": args.metric, "half": half}

    # Runs and mixtures
    halves = None
    if needed_file(args.metric, half) == OUTPUTS_SUFFIX:
        halves = validation_halves(load_suite(args.suite))
    runs, skipped = load_runs(args.paths, sources, args.metric, half, halves)
    if skipped:
        missing = needed_file(args.metric, half)
        print(f"{len(skipped)} run(s) without *{missing}, skipped: {', '.join(skipped)}")
    assert runs, (
        f"No run with the metric {args.metric} in {args.paths} "
        "(dev_loss is written by scripts.evaluate_dev_loss, outputs by scripts.evaluate)"
    )
    # The mean of a mixture compares pretraining mixtures only if every run had the same SFT
    sft_mixtures = sorted({str(run["sft"]) for run in runs})
    if len(sft_mixtures) > 1:
        print(
            f"Warning: the runs have {len(sft_mixtures)} different SFT mixtures "
            f"({'; '.join(sft_mixtures)}): the mean of a pretraining mixture pools them"
        )
    table = mixture_table(runs, lower_is_better)
    seed_std = mean_seed_std(table)

    # Fit, when the mixtures allow one
    problem = missing_mixtures_message(table, sources)
    fit = None
    if problem is None:
        fit = fit_table(table, sources, args.grid_step, args.min_first, lower_is_better)
    print(format_header(runs, lower_is_better, half, args.suite))
    print(format_table(table, sources, args.metric, fit))
    print(problem if fit is None else format_fit(fit, seed_std))
    print(format_search(table, sources, fit, args.grid_step, args.min_first))

    # Saved tables and figure
    if args.output:
        save_table(table_rows(table, sources, reading, fit, seed_std), args.output)
        print(f"Wrote {args.output}")
    if args.figure:
        assert fit is not None, "--figure needs a fit"
        draw_figure(table, sources, args.metric, fit, args.figure)
        print(f"Wrote {args.figure}")


if __name__ == "__main__":
    main()
