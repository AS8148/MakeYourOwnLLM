"""
The experiment runner runs/experiment.sh, run with DRY_RUN=1 (it prints its commands without
running them): the stages come in order, pretraining runs on NPROC ranks (default 4) and SFT and RL
on 1 (the data order depends on the number of ranks), the commands carry the recipe, and SEED
reaches every stage.
"""

import os
import subprocess
import sys

import pytest

from scripts.make_submission import check_runner

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPOSITORY_ROOT, "runs", "experiment.sh")


def run_dry(base_dir, **variables):
    """Run the runner with DRY_RUN=1 and the given environment variables; return the process."""
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(base_dir), DRY_RUN="1", OMP_NUM_THREADS="1")
    env.pop("NPROC", None)
    # The interpreter running the tests stands for the runner's Python environment (no uv sync)
    env["VIRTUAL_ENV"] = sys.prefix
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    env.update({name: str(value) for name, value in variables.items()})
    return subprocess.run(["bash", RUNNER], env=env, capture_output=True, text=True)


def dry_run(base_dir, seed=None):
    """Run the runner with DRY_RUN=1 and return its commands as {module: [command lines]}."""
    result = run_dry(base_dir) if seed is None else run_dry(base_dir, SEED=seed)
    assert result.returncode == 0, result.stderr
    commands = {}
    for line in result.stdout.splitlines():
        if line.startswith("+ "):
            words = line[2:].split()
            module = words[words.index("-m") + 1]
            commands.setdefault(module, []).append(line[2:])
    return commands


@pytest.fixture(scope="module")
def commands(tmp_path_factory):
    """The commands of the default dry run (seed 42), in an empty base directory."""
    return dry_run(tmp_path_factory.mktemp("base"))


def test_runner_passes_make_submission_check_without_warnings(capsys):
    check_runner(RUNNER)
    assert "WARNING" not in capsys.readouterr().out


def test_dry_run_runs_every_stage_in_order(commands):
    assert list(commands) == [
        "scripts.prepare_data",
        "scripts.tok_train",
        "scripts.base_train",
        "scripts.chat_sft",
        "scripts.chat_rl",
        "scripts.evaluate",
        "scripts.make_submission",
    ]
    data = commands["scripts.prepare_data"]
    assert any("--config configs/data/pretrain.json" in line for line in data)
    assert any("--config configs/data/sft.json --rl" in line for line in data)


def test_pretraining_runs_on_four_ranks_and_post_training_on_one(commands):
    (pretraining,) = commands["scripts.base_train"]
    assert pretraining.startswith("torchrun --standalone --nproc_per_node=4 -m scripts.base_train")
    for module in ("scripts.chat_sft", "scripts.chat_rl", "scripts.evaluate"):
        (line,) = commands[module]
        assert line.startswith(f"python -m {module} "), line


def test_commands_carry_the_recipe(commands):
    pretraining = commands["scripts.base_train"][0].split()
    for flag in (
        "--depth=16",
        "--aspect-ratio=48",
        "--mlp-type=swiglu",
        "--attn-res-blocks=8",
        "--lossless-packing",
        "--num-iterations=5100",
        "--batch-size=512",
        "--weight-decay=0.484807",
        "--final-mixture-start=0.8",
        "--anneal-final-lr-frac=0.0",
    ):
        assert flag in pretraining, flag
    sft = commands["scripts.chat_sft"][0].split()
    for flag in (
        "--model-step=5100",
        "--num-iterations=1280",
        "--batch-size=128",
        "--require-exact-steps",
        "--load-optimizer=0",
        "--init-lr-frac=0.1",
        "--doc-mask",
    ):
        assert flag in sft, flag
    rl = commands["scripts.chat_rl"][0].split()
    for flag in ("--model-step=1280", "--math-tokens=3000000", "--code-tokens=3000000"):
        assert flag in rl, flag
    assert "--data-card configs/data/data_card.json" in commands["scripts.make_submission"][0]


def test_seed_sets_weights_data_order_and_checkpoint_tag(tmp_path):
    commands = dry_run(tmp_path, seed=7)
    pretraining = commands["scripts.base_train"][0].split()
    assert "--seed=7" in pretraining and "--data-seed=7" in pretraining
    assert "--model-tag=final_s7" in pretraining
    assert "--data-seed=7" in commands["scripts.chat_sft"][0].split()
    assert "--model rl:final_s7" in commands["scripts.evaluate"][0]


def test_nproc_sets_the_pretraining_ranks_and_warns_when_not_four(tmp_path):
    result = run_dry(tmp_path, NPROC=2)
    assert result.returncode == 0, result.stderr
    lines = [line[2:] for line in result.stdout.splitlines() if line.startswith("+ ")]
    pretraining = next(line for line in lines if "scripts.base_train" in line)
    assert pretraining.startswith("torchrun --standalone --nproc_per_node=2 -m scripts.base_train")
    assert next(line for line in lines if "scripts.chat_sft" in line).startswith("python -m")
    assert "another draw of the recipe" in result.stderr


def test_nproc_must_divide_the_batch(tmp_path):
    result = run_dry(tmp_path, NPROC=3)
    assert result.returncode != 0
    assert "must divide 16" in result.stderr
