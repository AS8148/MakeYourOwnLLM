"""Private recipe and built-payload verifier for the experiment runner's capped child."""

import argparse
import os
from pathlib import Path

from scripts import experiment as runner
from scripts.diagnostics import decision


def _verify(attempt_path, attempt_pin):
    attempt, _ = runner._json_artifact(attempt_path, attempt_pin)
    plan = attempt["plan"]
    evidence, base = (Path(plan[key]) for key in ("evidence_dir", "cache_dir"))
    runner.require(attempt["scope"] == "attempt_not_completion_evidence" and attempt["wait_for_pretraining"] is True
                   and plan["action"] == "train" and plan["selection_bound"] is False
                   and plan["source_revision_pinned"] is True and plan["verification_launcher"]
                   and attempt["approval"]["scope"] == runner.DEVELOPMENT_EXPLORATION_SCOPE
                   and attempt["approval"]["manifest_sha256"] == attempt["manifest_sha256"]
                   and attempt_path == evidence / "attempt.json" and Path.cwd() == runner.ROOT,
                   "invalid host attempt for private input verification")
    recipe_path, built_path = evidence / "recipe.json", evidence / "built-verification.json"
    runner.require(all(not p.exists() and not p.is_symlink() for p in (recipe_path, built_path)),
                   "verification outputs must not already exist")
    expected_command = runner._recipe_command(evidence)
    runner.require(plan["commands"] == {"recipe": expected_command}, "verification recipe differs from the resolved plan")
    lock = runner._recipe(runner.ROOT, plan["lock_sha256"])
    groups = runner._verification_groups(plan)
    runner.require(all(lock["sources"][kind][alias] == pin for kind, sources in groups.items()
                       for alias, pin in sources.items()), "verification groups differ from the sealed sources")
    os.environ.update(runner.OFFLINE, CUDA_VISIBLE_DEVICES="", NANOCHAT_BASE_DIR=str(base), NANOCHAT_DTYPE=plan["layout"]["dtype"])

    from scripts.data_audit import recipe
    from scripts.data_audit.__main__ import main as recipe_main

    selected = recipe._specs(decision.read_object(runner.ROOT / runner.DATA))
    inventory = recipe._input_files(base, selected, lock["raw_inputs"])
    before = {path: runner._verification_identity(path) for path in inventory}
    runner.require(recipe_main(expected_command[4:]) == 0, "locked recipe verification failed")
    report, recipe_pin = runner._json_artifact(recipe_path)
    raw = report["raw_inputs"]["files"]
    expected_raw = {str(path.relative_to(base)): data["sha256"] for path, data in inventory.items()}
    runner.require(raw.keys() == expected_raw.keys()
                   and all(row["status"] == "passed" and row["sha256"] == row["observed_sha256"] == expected_raw[name]
                           for name, row in raw.items()), "recipe did not verify the exact locked raw roster")
    payloads = []
    runner._verify_built(groups, base, records=payloads)
    runner.require(all(runner._verification_identity(path) == identity for path, identity in before.items()),
                   "raw inputs changed during verification")
    runner._recipe(runner.ROOT, plan["lock_sha256"])
    runner._digest(attempt_path, attempt_pin)
    binding = runner._verification_binding(attempt, attempt_path, attempt_pin, groups)
    runner._write(built_path, binding | {"recipe": {"path": str(recipe_path), "sha256": recipe_pin}, "payloads": payloads})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--attempt-sha256", required=True)
    args = parser.parse_args()
    try:
        _verify(args.attempt, args.attempt_sha256)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
