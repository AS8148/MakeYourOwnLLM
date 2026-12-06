"""
Behaviour of scripts/fit_mixture_regression.py: the quadratic mixture model on hand-made numbers,
and the reading of hand-written run records, dev-loss files, outputs files and a made-up suite in a
temporary directory.
"""

import csv
import json

import numpy as np
import pytest

from scripts import fit_mixture_regression as fmr

SOURCES = ["fineweb", "finemath", "codeparrot_parsable"]
# A quadratic surface: b_web, b_math, b_code, then b_web*math, b_web*code, b_math*code
TRUE_COEFFICIENTS = np.array([1.0, 2.0, 3.0, -4.0, 5.0, -6.0])
SEVEN_MIXTURES = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.2, 0.8, 0.0],
        [0.2, 0.0, 0.8],
        [0.6, 0.4, 0.0],
        [0.6, 0.0, 0.4],
        [0.2, 0.4, 0.4],
        [0.5, 0.3, 0.2],
    ]
)


# -----------------------------------------------------------------------------
# The model


def test_known_quadratic_surface_is_recovered_exactly():
    values = fmr.predict(TRUE_COEFFICIENTS, SEVEN_MIXTURES)
    assert fmr.fit_coefficients(SEVEN_MIXTURES, values) == pytest.approx(TRUE_COEFFICIENTS)
    # Six mixtures are enough, with no degree of freedom left for a residual std
    six = SEVEN_MIXTURES[:6]
    assert fmr.fit_coefficients(six, values[:6]) == pytest.approx(TRUE_COEFFICIENTS)
    assert fmr.residual_std(six, values[:6], TRUE_COEFFICIENTS) is None


def test_leave_one_out_error_is_zero_without_noise_and_positive_with_an_outlier():
    values = fmr.predict(TRUE_COEFFICIENTS, SEVEN_MIXTURES)
    loo = fmr.leave_one_out_predictions(SEVEN_MIXTURES, values)
    assert fmr.root_mean_square_error(loo, values) == pytest.approx(0.0, abs=1e-9)
    values[-1] += 1.0
    loo = fmr.leave_one_out_predictions(SEVEN_MIXTURES, values)
    assert fmr.root_mean_square_error(loo, values) > 0.1


def test_leave_one_out_needs_one_mixture_more_than_the_coefficients():
    values = fmr.predict(TRUE_COEFFICIENTS, SEVEN_MIXTURES)
    assert fmr.leave_one_out_predictions(SEVEN_MIXTURES[:6], values[:6]) is None


def test_mixtures_on_one_edge_do_not_determine_the_model():
    edge = np.array([[1 - x, x, 0.0] for x in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)])
    assert not fmr.identifiable(edge)


def test_grid_sums_to_one_and_respects_the_first_source_minimum():
    grid = fmr.simplex_grid(3, 0.05, 0.2)
    assert np.allclose(grid.sum(axis=1), 1.0)
    assert (grid[:, 0] >= 0.2 - 1e-9).all() and (grid >= 0).all()
    # first = 4..20 twentieths, and 21 - first ways to share the rest: 17 + 16 + ... + 1
    assert len(grid) == 153
    # In steps of 0.2: the 15 mixtures of the study's design
    assert len(fmr.simplex_grid(3, 0.2, 0.2)) == 15


@pytest.mark.parametrize("lower_is_better", [False, True])
def test_optimum_of_a_hand_made_surface_is_the_expected_grid_point(lower_is_better):
    sign = -1.0 if lower_is_better else 1.0
    grid = fmr.simplex_grid(3, 0.05, 0.2)
    # 4 w_web w_math is largest at 0.5 / 0.5 / 0
    web_math = sign * np.array([0, 0, 0, 4.0, 0, 0])
    best = fmr.best_index(fmr.predict(web_math, grid), lower_is_better)
    assert grid[best] == pytest.approx([0.5, 0.5, 0.0])
    # 4 w_math w_code is largest at 0 / 0.5 / 0.5, outside web >= 0.2: the best is 0.2 / 0.4 / 0.4
    math_code = sign * np.array([0, 0, 0, 0, 0, 4.0])
    best = fmr.best_index(fmr.predict(math_code, grid), lower_is_better)
    assert grid[best] == pytest.approx([0.2, 0.4, 0.4])


def test_mixture_spec_rounds_and_leaves_out_zero_weights():
    spec = fmr.mixture_spec(SOURCES, (0.6000001, 0.4, 0.0))
    assert spec == "fineweb:0.6,finemath:0.4"


# -----------------------------------------------------------------------------
# Runs


def run_record(mixture, seed, final_score):
    """A minimal run record: a pretraining and an SFT stage, and a score summary."""
    return {
        "recipe": "regmix",
        "seeds": {"pretrain": seed, "sft": seed},
        "stages": [
            {"stage": "base_train", "mixture": mixture, "seed": seed},
            {"stage": "sft", "mixture": "gsm8k_train:16", "seed": seed},
        ],
        "summary": {"final_score": final_score, "families": {}, "subsets": {}},
        "budget": {"fraction_of_budget": 0.35},
    }


def write_run(directory, record, dev_loss=None):
    """Write a run record, and a dev-loss file next to it when given."""
    directory.mkdir(parents=True)
    (directory / "run_run_record.json").write_text(json.dumps(record))
    if dev_loss is not None:
        (directory / "run_dev_loss.json").write_text(json.dumps({"dev_loss": dev_loss}))


WEB = {"fineweb": 1.0}
MIX = {"fineweb": 0.5, "finemath": 0.3, "codeparrot_parsable": 0.2}


@pytest.fixture
def two_mixtures(tmp_path):
    """Three runs of the web-only mixture and two of 0.5/0.3/0.2, with dev losses."""
    for seed, score, loss in [(1, 0.05, 1.10), (2, 0.07, 1.20), (3, 0.06, 1.30)]:
        write_run(tmp_path / f"web-s{seed}", run_record(WEB, seed, score), loss)
    for seed, score, loss in [(1, 0.20, 0.90), (2, 0.22, 0.80)]:
        write_run(tmp_path / f"mix-s{seed}", run_record(MIX, seed, score), loss)
    return tmp_path


def test_runs_of_the_same_mixture_are_averaged(two_mixtures):
    runs, skipped = fmr.load_runs([str(two_mixtures)], SOURCES, "final_score")
    assert skipped == []
    table = fmr.mixture_table(runs, lower_is_better=False)
    assert [row["weights"] for row in table] == [(0.5, 0.3, 0.2), (1.0, 0.0, 0.0)]
    assert [row["n"] for row in table] == [2, 3]
    assert table[1]["mean"] == pytest.approx(6.0)  # percent
    assert table[1]["std"] == pytest.approx(1.0)
    assert table[1]["seeds"] == "1 2 3"


def test_a_mixture_without_a_source_reads_as_weight_zero():
    record = run_record({"fineweb": 0.8, "codeparrot_parsable": 0.2}, 1, 0.1)
    assert fmr.mixture_weights(fmr.pretraining_mixture(record), SOURCES) == (0.8, 0.0, 0.2)


def test_dev_loss_is_minimised_and_read_next_to_the_record(two_mixtures, tmp_path):
    write_run(tmp_path / "web-s4", run_record(WEB, 4, 0.06))  # no dev loss yet
    runs, skipped = fmr.load_runs([str(two_mixtures)], SOURCES, "dev_loss")
    assert len(runs) == 5 and len(skipped) == 1
    table = fmr.mixture_table(runs, lower_is_better="dev_loss" in fmr.LOSS_METRICS)
    assert table[0]["weights"] == (0.5, 0.3, 0.2)
    assert table[0]["mean"] == pytest.approx(0.85)


def test_two_mixtures_are_reported_without_a_fit(two_mixtures, capsys):
    fmr.main([str(two_mixtures), "--metric", "final_score", "--half", "all"])
    out = capsys.readouterr().out
    assert "Found 2 mixture(s)" in out and "needs at least 6 mixtures" in out
    assert "Best measured: fineweb:0.5,finemath:0.3,codeparrot_parsable:0.2" in out


def test_runs_with_different_sft_mixtures_are_flagged(two_mixtures, capsys):
    record = run_record(WEB, 4, 0.06)
    record["stages"][1]["mixture"] = "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
    write_run(two_mixtures / "web-s4", record)
    fmr.main([str(two_mixtures), "--metric", "final_score", "--half", "all"])
    assert "Warning: the runs have 2 different SFT mixtures" in capsys.readouterr().out


def test_seven_mixtures_are_fitted_saved_and_drawn(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    values = fmr.predict(TRUE_COEFFICIENTS, SEVEN_MIXTURES)
    for i, (weights, value) in enumerate(zip(SEVEN_MIXTURES, values)):
        mixture = {s: float(w) for s, w in zip(SOURCES, weights) if w > 0}
        write_run(tmp_path / "runs" / f"m{i}", run_record(mixture, 1, 0.1), dev_loss=value)
    output, figure = tmp_path / "fit.csv", tmp_path / "fit.png"
    fmr.main([str(tmp_path / "runs"), "--output", str(output), "--figure", str(figure)])
    out = capsys.readouterr().out
    assert "leave-one-mixture-out RMSE   0.0000" in out
    with open(output, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["row"] for row in rows].count("mixture") == 7
    assert [row["row"] for row in rows].count("coefficient") == 6
    best = next(row for row in rows if row["row"] == "best_predicted")
    grid = fmr.simplex_grid(3, 0.05, 0.2)
    expected = grid[np.argmin(fmr.predict(TRUE_COEFFICIENTS, grid))]
    assert [float(best[s]) for s in SOURCES] == pytest.approx(expected)
    assert figure.stat().st_size > 0


# -----------------------------------------------------------------------------
# Halves of the validation suite

SUITE_ITEMS = [
    {"id": f"{subset}/{i}", "family": family, "subset": subset, "question": "made up"}
    for family, subset in (("math", "arithmetic"), ("code", "python_math"))
    for i in range(4)
]


def write_suite(directory):
    """The made-up suite in the on-disk format of tasks/eval_suite.load_suite."""
    directory.mkdir(parents=True)
    for family in ("math", "code"):
        lines = [json.dumps(item) for item in SUITE_ITEMS if item["family"] == family]
        (directory / f"{family}_val.jsonl").write_text("\n".join(lines) + "\n")
    return directory


def write_outputs(directory, correct_ids):
    """An outputs file of scripts.evaluate --save-outputs: one answer per problem of the suite."""
    lines = [
        json.dumps({**item, "correct": item["id"] in correct_ids, "over_allowance": False})
        for item in SUITE_ITEMS
    ]
    (directory / "outputs.jsonl").write_text("\n".join(lines) + "\n")


@pytest.fixture
def scored_on_selection(tmp_path):
    """(runs dir, suite dir): one run correct on exactly the selection half, record score 37%."""
    suite = write_suite(tmp_path / "suite")
    halves = fmr.validation_halves(SUITE_ITEMS)
    run = tmp_path / "runs" / "web-s1"
    write_run(run, run_record(WEB, 1, 0.37), dev_loss=1.25)
    write_outputs(run, {problem for problem, half in halves.items() if half == "selection"})
    return tmp_path / "runs", suite


def fit_output(runs, suite, tmp_path, *options):
    """The saved json rows of a run of main on these runs."""
    output = tmp_path / "fit.json"
    fmr.main([str(runs), "--suite", str(suite), "--output", str(output), *options])
    return json.loads(output.read_text())


def test_a_score_on_the_selection_half_reads_only_its_problems(scored_on_selection, tmp_path):
    runs, suite = scored_on_selection
    rows = fit_output(runs, suite, tmp_path, "--metric", "final_score")
    assert rows[0]["half"] == "selection" and rows[0]["mean"] == pytest.approx(100.0)
    rows = fit_output(runs, suite, tmp_path, "--metric", "final_score", "--half", "held_out")
    assert rows[0]["half"] == "held_out" and rows[0]["mean"] == pytest.approx(0.0)


def test_the_whole_suite_is_the_run_record_score(scored_on_selection, tmp_path, capsys):
    runs, suite = scored_on_selection
    rows = fit_output(runs, suite, tmp_path, "--metric", "final_score", "--half", "all")
    assert rows[0]["half"] == "all" and rows[0]["mean"] == pytest.approx(37.0)
    assert "scores on the whole suite" in capsys.readouterr().out


def test_dev_loss_does_not_depend_on_the_half(scored_on_selection, tmp_path, capsys):
    runs, suite = scored_on_selection
    for half in ("selection", "held_out", "all"):
        rows = fit_output(runs, suite, tmp_path, "--half", half)
        assert rows[0]["half"] is None and rows[0]["mean"] == pytest.approx(1.25)
    assert "half" not in capsys.readouterr().out.splitlines()[0]


def test_a_run_without_outputs_is_skipped_for_a_half(scored_on_selection, tmp_path, capsys):
    runs, suite = scored_on_selection
    write_run(runs / "web-s2", run_record(WEB, 2, 0.5))
    rows = fit_output(runs, suite, tmp_path, "--metric", "final_score")
    assert rows[0]["n"] == 1
    assert "1 run(s) without *outputs.jsonl, skipped" in capsys.readouterr().out
