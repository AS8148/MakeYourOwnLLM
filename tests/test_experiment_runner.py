"""The experiment runner runs/experiment.sh: valid bash, accepted by make_submission, and every
config and script it names exists in the repository."""

import os
import re
import subprocess

from scripts.make_submission import check_runner

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPOSITORY_ROOT, "runs", "experiment.sh")


def runner_text():
    """The text of runs/experiment.sh."""
    with open(RUNNER, "r", encoding="utf-8") as f:
        return f.read()


def test_runner_is_valid_bash():
    subprocess.run(["bash", "-n", RUNNER], check=True)


def test_runner_passes_make_submission_check_without_warnings(capsys):
    check_runner(RUNNER)
    assert "WARNING" not in capsys.readouterr().out


def test_runner_names_only_files_of_the_repository():
    text = runner_text()
    configs = re.findall(r"configs/[\w/.-]+\.json", text)
    modules = re.findall(r"scripts\.(\w+)", text)
    assert "configs/data/math_code.json" in configs and "configs/mixtures/math_code.json" in configs
    assert {"prepare_data", "tok_train", "base_train", "chat_sft", "evaluate"} <= set(modules)
    assert {"record_run", "make_submission"} <= set(modules)
    for path in configs + [os.path.join("scripts", f"{m}.py") for m in modules]:
        assert os.path.isfile(os.path.join(REPOSITORY_ROOT, path)), (
            f"runner names a missing file: {path}"
        )
