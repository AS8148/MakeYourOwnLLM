"""Behaviour of scripts/record_run.py and scripts/summarize_runs.py on tiny hand-written records."""

import csv
import json
import math

import pytest

from scripts import record_run, summarize_runs


def evaluation_summary(final, families, subsets):
    """A score summary in the format of tasks/eval_suite.aggregate_scores (accuracies in [0, 1])."""
    return {
        "subsets": {name: {"n": 10, "accuracy": acc} for name, acc in subsets.items()},
        "families": families,
        "final_score": final,
    }


def run_record(recipe, seed, final, math_acc=0.1, budget_share=0.35):
    """A minimal run record: what summarize_runs reads."""
    summary = evaluation_summary(
        final,
        {"math": math_acc, "code": 2 * final - math_acc},
        {"math/arithmetic": math_acc, "code/mbpp_easy": 2 * final - math_acc},
    )
    return {
        "recipe": recipe,
        "seeds": {"pretrain": seed, "sft": seed},
        "summary": summary,
        "budget": {"fraction_of_budget": budget_share},
    }


def write_records(directory, records):
    """Write each record as <directory>/run<i>_run_record.json."""
    directory.mkdir(parents=True, exist_ok=True)
    for i, record in enumerate(records):
        (directory / f"run{i}_run_record.json").write_text(json.dumps(record))


def test_mean_and_sample_std_over_three_runs(tmp_path):
    write_records(
        tmp_path,
        [run_record("mix", seed, final) for seed, final in [(1, 0.10), (2, 0.12), (3, 0.17)]],
    )
    records = summarize_runs.load_records(
        summarize_runs.find_files([str(tmp_path)], summarize_runs.RECORD_SUFFIX)
    )
    stats = summarize_runs.summarize_recipe(records)
    mean, std, n = stats["final_score"]
    assert n == 3
    assert mean == pytest.approx(13.0)
    # sample std (n - 1) of 10, 12, 17: deviations -3, -1, 4 -> sqrt(26 / 2)
    assert std == pytest.approx(math.sqrt(13.0))
    assert stats["c_total_share"][0] == pytest.approx(35.0)


def test_recipes_are_kept_apart(tmp_path):
    write_records(
        tmp_path / "a", [run_record("baseline", 1, 0.08), run_record("baseline", 2, 0.10)]
    )
    write_records(tmp_path / "b", [run_record("math_code", 1, 0.20)])
    records = summarize_runs.load_records(
        summarize_runs.find_files([str(tmp_path)], summarize_runs.RECORD_SUFFIX)
    )
    groups = summarize_runs.group_by_recipe(records)
    assert list(groups) == ["baseline", "math_code"]
    assert summarize_runs.summarize_recipe(groups["baseline"])["final_score"][0] == pytest.approx(
        9.0
    )
    assert summarize_runs.summarize_recipe(groups["math_code"])["final_score"][0] == pytest.approx(
        20.0
    )


def test_one_run_prints_no_std(tmp_path, capsys):
    write_records(tmp_path, [run_record("single", 42, 0.15)])
    summarize_runs.main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "recipe single: 1 run(s), seeds 42" in out
    assert "15.00" in out
    assert "±" not in out


def test_subsets_come_from_the_records(tmp_path):
    record = run_record("mix", 1, 0.2)
    record["summary"]["subsets"]["code/new_subset"] = {"n": 5, "accuracy": 0.4}
    write_records(tmp_path, [record])
    stats = summarize_runs.summarize_recipe(
        summarize_runs.load_records(
            summarize_runs.find_files([str(tmp_path)], summarize_runs.RECORD_SUFFIX)
        )
    )
    assert stats["subset/code/new_subset"][0] == pytest.approx(40.0)


def test_saved_table_has_recipe_and_run_rows(tmp_path):
    write_records(tmp_path / "runs", [run_record("mix", 1, 0.10), run_record("mix", 2, 0.20)])
    output = tmp_path / "table.csv"
    summarize_runs.main([str(tmp_path / "runs"), "--output", str(output)])
    with open(output, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["row"] for row in rows] == ["recipe", "run", "run"]
    assert float(rows[0]["final_score"]) == pytest.approx(15.0)
    assert float(rows[0]["final_score_std"]) == pytest.approx(math.sqrt(50.0))
    assert sorted(row["seeds"] for row in rows[1:]) == ["1", "2"]


# -----------------------------------------------------------------------------
# record_run: a made-up evaluation JSON and checkpoint metadata, read back by summarize_runs


def ledger_stage(stage, model_tag, step, seed, flops, **info):
    """A compute-ledger stage as the training scripts write it (compute.ledger_add_stage)."""
    return {
        "uid": f"{stage}-{step}",
        "stage": stage,
        "flops": flops,
        "model_tag": model_tag,
        "step": step,
        "seed": seed,
        **info,
    }


def write_sft_checkpoint_metadata(base_dir, tag, step):
    """Metadata of an SFT checkpoint: a pretraining stage (seed 3), then an SFT stage (seed 5)."""
    stages = [
        ledger_stage("base_train", tag, 100, 3, 6e17, tokens=1000, mixture={"fineweb": 1.0}),
        ledger_stage("sft", tag, step, 5, 2e16, tokens=50, mixture="gsm8k_train:1"),
    ]
    directory = base_dir / "chatsft_checkpoints" / tag
    directory.mkdir(parents=True)
    meta = {"step": step, "compute_ledger": {"stages": stages, "train_flops": 6.2e17}}
    (directory / f"meta_{step:06d}.json").write_text(json.dumps(meta))
    (directory / f"model_{step:06d}.pt").write_bytes(b"")  # found by step, never loaded


def test_record_run_writes_a_record_that_summarize_runs_reads(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "base"))
    write_sft_checkpoint_metadata(tmp_path / "base", "tiny", 80)
    evaluation = {
        "model": "sft:tiny",
        "suite": "data/val",
        "summary": evaluation_summary(0.25, {"math": 0.2, "code": 0.3}, {"math/arithmetic": 0.2}),
        "budget": {"fraction_of_budget": 0.2067, "total_flops": 6.2e17},
    }
    evaluation_path = tmp_path / "tiny_evaluation.json"
    evaluation_path.write_text(json.dumps(evaluation))
    output = tmp_path / "results" / "tiny_run_record.json"
    record_run.main(
        [
            "--evaluation",
            str(evaluation_path),
            "--recipe",
            "tiny_recipe",
            "--output",
            str(output),
            "--commit",
            "0123456789abcdef",
        ]
    )
    record = json.loads(output.read_text())
    assert record["commit"] == "0123456789abcdef"
    assert record["checkpoint"] == {"model": "sft:tiny", "step": 80}
    assert record["seeds"] == {"pretrain": 3, "sft": 5}
    assert [s["stage"] for s in record["stages"]] == ["base_train", "sft"]
    assert record["stages"][0]["mixture"] == {"fineweb": 1.0}

    capsys.readouterr()
    summarize_runs.main([str(tmp_path / "results")])
    out = capsys.readouterr().out
    assert "recipe tiny_recipe: 1 run(s), seeds 3/5" in out
    assert "c_total_share" in out and "20.67" in out


def test_record_run_reads_the_commit_from_git(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "base"))
    write_sft_checkpoint_metadata(tmp_path / "base", "tiny", 10)
    monkeypatch.setattr(record_run, "git_state", lambda repository: ("feedc0de" * 5, True))
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_text(
        json.dumps({"model": "sft:tiny", "suite": "data/val", "summary": {}, "budget": {}})
    )
    output = tmp_path / "record_run_record.json"
    record_run.main(
        ["--evaluation", str(evaluation_path), "--recipe", "r", "--output", str(output)]
    )
    record = json.loads(output.read_text())
    assert record["commit"] == "feedc0de" * 5
    assert record["uncommitted_changes"] is True
