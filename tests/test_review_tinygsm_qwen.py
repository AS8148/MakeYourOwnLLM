"""
Behaviour of scripts/review_tinygsm_qwen.py on the labels of tiny hand-written sources, made by
scripts/label_tinygsm_qwen.py with a judge written by hand (fixtures in tests/conftest.py).
"""

import gzip
import json

import pytest

from filters import tinygsm
from nanochat.datapipe import doc_key, load_filter
from scripts import label_tinygsm_qwen, review_tinygsm_qwen
from scripts.prepare_data import check_catalog
from scripts.review_tinygsm_qwen import count_hand_check


@pytest.fixture
def reviewed(qwen_sources, fake_judge, tmp_path):
    """Every step run once on the sources: (output folder, repository of write-list)."""
    repo = tmp_path / "repo"
    label_tinygsm_qwen.main(["execute", "--num-workers", "2"])
    label_tinygsm_qwen.main(["label", "--model", "fake"], judge=fake_judge())
    label_tinygsm_qwen.main(["calibrate", "--model", "fake"], judge=fake_judge())
    command = ["repeat", "--model", "fake", "--sample-size", "2"]
    label_tinygsm_qwen.main(command, judge=fake_judge())
    review_tinygsm_qwen.main(["write-list", "--image-digest", "sha256:abc", "--repo", str(repo)])
    return qwen_sources, repo


def test_summary_counts_verdicts_by_run_and_by_operations(reviewed):
    out, _ = reviewed
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdicts"]["Yes"] == 2 and summary["verdicts"]["No"] == 2
    assert summary["verdicts_by_outcome"]["error"]["No"] == 1
    assert summary["verdicts_by_outcome"]["not a number"]["No"] == 1
    assert summary["verdicts_by_outcome"]["number"]["Yes"] == 2
    by_operations = summary["verdicts_by_operations"]
    assert {group: counts["total"] for group, counts in by_operations.items()} == {
        "01 operations": 1,
        "02 operations": 1,
        "not linear": 2,
    }
    assert summary["calibration"]["No"] == 0 and summary["calibration"]["total"] == 1
    assert summary["repeat"] == {"compared": 2, "equal": 2, "equal_share": 1.0}


def test_data_flops_count_every_token_of_every_step(reviewed):
    out, _ = reviewed
    summary = json.loads((out / "summary.json").read_text())
    tokens = summary["tokens"]
    assert tokens["labels"] == {"read": 4 * 100 + 120, "written": 4 * 20 + 1}
    assert tokens["calibration"] == {"read": 100, "written": 20}
    steps = ("labels", "calibration", "repeat")
    assert tokens["total"] == sum(tokens[step]["read"] + tokens[step]["written"] for step in steps)
    assert summary["data_flops"] == 2 * 5e9 * tokens["total"]


def test_list_holds_the_keys_of_the_problems_judged_wrong(reviewed, qwen_problems):
    _, repo = reviewed
    lists = repo / "filters" / "lists"
    with gzip.open(lists / "tinygsm_qwen_no.txt.gz", "rt") as f:
        keys = f.read().splitlines()
    documents = [qwen_problems.pipeline_document(c) for c in qwen_problems.wrong]
    assert keys == sorted(doc_key(document) for document in documents)
    record = json.loads((lists / "tinygsm_qwen_no.json").read_text())
    assert record["image_digest"] == "sha256:abc"
    assert record["settings"]["max_tokens"] == 512
    assert record["counts"]["verdicts"]["No"] == 2


def test_keep_agree_drops_exactly_the_keys_that_write_list_writes(
    reviewed, qwen_problems, monkeypatch
):
    _, repo = reviewed
    monkeypatch.setattr(tinygsm, "FILTERS_DIR", str(repo / "filters"))
    for conversation in qwen_problems.wrong:
        assert not tinygsm.keep_agree(qwen_problems.pipeline_document(conversation), None)
    for conversation in [qwen_problems.right] + qwen_problems.tinygsm_val:
        document = qwen_problems.pipeline_document(conversation)
        assert tinygsm.keep_agree(document, None) == tinygsm.keep_train(document, None)


def test_data_config_has_the_data_flops_of_the_summary(reviewed):
    out, repo = reviewed
    summary = json.loads((out / "summary.json").read_text())
    config = json.loads((repo / "configs" / "data" / "qwen_pilot.json").read_text())
    assert list(config["sft"]) == ["tinygsm_agree"] and "pretrain" not in config
    spec = config["sft"]["tinygsm_agree"]
    assert spec["data_flops"] == summary["data_flops"]
    check_catalog("sft", "tinygsm_agree", spec)
    assert load_filter(spec["filter"]) is tinygsm.keep_agree


def test_hand_check_counts_the_judgments_by_verdict(reviewed, tmp_path):
    out, _ = reviewed
    review_tinygsm_qwen.main(["hand-check", "--items-per-verdict", "1"])
    items = (out / "hand-check-items.txt").read_text()
    assert "Item 1" in items and "Item 2" in items and "Verdict:" not in items
    judgments = tmp_path / "judgments.txt"
    judgments.write_text("1 wrong\n2 right\n")
    answers = json.loads((out / "hand-check-answers.json").read_text())
    counts = count_hand_check(judgments, out / "hand-check-answers.json")
    assert counts[answers["1"]["verdict"]]["wrong"] == 1
    assert counts[answers["2"]["verdict"]]["right"] == 1
    assert counts["not judged"] == []
