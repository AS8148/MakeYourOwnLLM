"""
Review the labels of scripts/label_tinygsm_qwen.py: count them, write the list of the TinyGSM
problems judged "No" that the filter keep_agree of filters/tinygsm.py drops and the list of its
control at equal length (keep_matched), and prepare the blind hand check of a sample by a person.

    python -m scripts.review_tinygsm_qwen summarize
    python -m scripts.review_tinygsm_qwen write-list --image-digest sha256:<image digest>
    python -m scripts.review_tinygsm_qwen hand-check
    python -m scripts.review_tinygsm_qwen hand-check-count --judgments <file written by a person>

The steps read the files that scripts/label_tinygsm_qwen.py wrote to --out (default
$NANOCHAT_BASE_DIR/tinygsm_qwen) and the built source (--source, default tinygsm_train):
- summarize: counts only, in summary.json and printed: verdicts in all, by category of the run of
  the program and by number of operations of a linear program; second calls; false alarms of the
  calibration; equal verdicts of the repeat; tokens and data_flops = 2 x active parameters x every
  token read and written by the model (labels, second calls, calibration, repeat);
- write-list: in the repository (--repo, default this checkout),
  filters/lists/tinygsm_qwen_no.txt.gz (the keys of the "No", sorted), its record
  filters/lists/tinygsm_qwen_no.json (model, revision, image digest, question, settings, counts,
  tokens, data_flops), the control filters/lists/tinygsm_matched_drop.txt.gz with its record
  (seed, counts per group), and configs/data/qwen_pilot.json, the data config of tinygsm_agree and
  tinygsm_matched with those data_flops. The control drops, in each group of problems with the
  same operations of the program (linear_operations, or "not linear") and the same category of its
  run, as many problems as the model judged "No" there, drawn at random with --matched-seed among
  all the problems of the group: the two sources keep as many problems, of the same length and
  run, and differ only in who chose them;
- hand-check: a blind sample of "No" and "Yes" with a fixed seed, as hand-check-items.txt for the
  person (problem, program and run, numbered, without the verdict) and hand-check-answers.json
  apart; hand-check-count counts the person's judgments by verdict of the model.
"""

import argparse
import gzip
import json
import os
import random
from collections import Counter

from filters.tinygsm import (
    JUDGED_WRONG_LIST,
    MATCHED_DROP_LIST,
    assistant_program,
    linear_operations,
)
from scripts.label_tinygsm_qwen import (
    QUESTION,
    REFERENCE_LINE,
    common_options,
    jsonl_path,
    output_folder,
    part_problems,
    read_outcomes,
    read_part_records,
    read_records,
    tinygsm_problem,
)

# A forward pass costs two FLOPs (a multiply and an add) per active parameter and token.
FLOPS_PER_PARAMETER_TOKEN = 2
# The repository, where write-list writes: this file is scripts/review_tinygsm_qwen.py.
REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The data config of the source tinygsm_agree, relative to the repository.
DATA_CONFIG = os.path.join("configs", "data", "qwen_pilot.json")
DATA_CONFIG_COMMENT = (
    "TinyGSM problems that an open-weight model did not judge wrong (filters/tinygsm.py, "
    "keep_agree) and their control at equal length (keep_matched); lists and data_flops written "
    "by scripts/review_tinygsm_qwen.py write-list. "
    "Build with: python -m scripts.prepare_data --config configs/data/qwen_pilot.json"
)
# What a person may answer about an item of the hand check.
JUDGMENTS = ("right", "wrong", "unsure")
HAND_CHECK_INSTRUCTIONS = (
    "For each item below: does the program compute the correct answer to the problem?\n"
    "Write your answers in a separate text file, one line per item: the item number, a space,\n"
    "and one of: right, wrong, unsure.\n"
)


# -----------------------------------------------------------------------------
# Summary and list


def verdict_counts(labels):
    """How many labels say Yes, No and nothing ("none"), and the share of No."""
    counts = Counter(label["verdict"] or "none" for label in labels)
    total = len(labels)
    return {
        "total": total,
        "Yes": counts["Yes"],
        "No": counts["No"],
        "none": counts["none"],
        "no_share": counts["No"] / total if total else None,
    }


def grouped_verdict_counts(labels, group_of):
    """verdict_counts of the labels in each group, by group name."""
    groups = {}
    for label in labels:
        groups.setdefault(group_of(label), []).append(label)
    return {group: verdict_counts(groups[group]) for group in sorted(groups)}


def operations_groups(source):
    """The group of each problem by the binary operations of its program, or "not linear"."""
    groups = {}
    for key, conversation in part_problems(source, 0, 1):
        operations = linear_operations(conversation)
        groups[key] = "not linear" if operations is None else f"{operations:02d} operations"
    return groups


def repeat_agreement(labels, repeat):
    """How many problems of the repeat got the same verdict as in the first labels."""
    first = {label["key"]: label["verdict"] for label in labels}
    compared = [label for label in repeat if label["key"] in first]
    equal = sum(label["verdict"] == first[label["key"]] for label in compared)
    return {
        "compared": len(compared),
        "equal": equal,
        "equal_share": equal / len(compared) if compared else None,
    }


def token_counts(labels_by_step):
    """The tokens read and written by the model in each step, and their total."""
    tokens = {}
    for step, labels in labels_by_step.items():
        tokens[step] = {
            "read": sum(label["tokens_read"] for label in labels),
            "written": sum(label["tokens_written"] for label in labels),
        }
    tokens["total"] = sum(step["read"] + step["written"] for step in tokens.values())
    return tokens


def summarize(out, operations, active_parameters):
    """The counts of all the labels in `out` (operations: of operations_groups), in summary.json."""
    labels = read_part_records(out, "labels")
    calibration = read_records(jsonl_path(out, "labels", "calibration"))
    repeat = read_records(jsonl_path(out, "labels", "repeat"))
    tokens = token_counts({"labels": labels, "calibration": calibration, "repeat": repeat})
    summary = {
        "verdicts": verdict_counts(labels),
        "verdicts_by_outcome": grouped_verdict_counts(labels, lambda label: label["outcome"]),
        "verdicts_by_operations": grouped_verdict_counts(
            labels, lambda label: operations[label["key"]]
        ),
        "second_calls": verdict_counts([label for label in labels if label["second_call"]]),
        "calibration": verdict_counts(calibration),
        "calibration_second_calls": sum(label["second_call"] for label in calibration),
        "repeat": repeat_agreement(labels, repeat),
        "tokens": tokens,
        "active_parameters": active_parameters,
        "data_flops": FLOPS_PER_PARAMETER_TOKEN * active_parameters * tokens["total"],
    }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def summarize_command(args):
    """Print the counts of the labels."""
    summary = summarize(args.out, operations_groups(args.source), args.active_parameters)
    print(json.dumps(summary, indent=2))


def write_key_list(path, keys):
    """
    Write keys gzip-compressed, one per line. mtime=0 and no file name in the gzip header, so the
    same keys always give the same bytes.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as f:
        f.write("".join(f"{key}\n" for key in keys).encode("utf-8"))


def write_data_config(path, sources):
    """Write the data config of the SFT sources {alias: spec}, one line per source."""
    lines = ["{", f'  "comment": {json.dumps(DATA_CONFIG_COMMENT)},', '  "sft": {']
    specs = [f"    {json.dumps(alias)}: {json.dumps(spec)}" for alias, spec in sources.items()]
    lines += [",\n".join(specs), "  }", "}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_json(path, record):
    """Write a record as indented JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


def matched_drop_keys(labels, operations, seed):
    """
    (keys, counts) of the control at equal length: in each group of operations and run category,
    as many keys drawn at random as the model judged "No" there, among all the keys of the group,
    whatever their verdict. Groups and keys are sorted before the draws, so a seed always gives
    the same keys; counts is {group: {"problems", "dropped"}}.
    """
    groups = {}
    for label in labels:
        groups.setdefault(f"{operations[label['key']]}, {label['outcome']}", []).append(label)
    rng = random.Random(seed)
    keys, counts = [], {}
    for group in sorted(groups):
        members = groups[group]
        dropped = sum(label["verdict"] == "No" for label in members)
        keys += rng.sample(sorted(label["key"] for label in members), dropped)
        counts[group] = {"problems": len(members), "dropped": dropped}
    return sorted(keys), counts


def write_model_list(args, labels, summary, settings):
    """Write the sorted keys of the "No" and the record of the selection."""
    keys = sorted(label["key"] for label in labels if label["verdict"] == "No")
    list_path = os.path.join(args.repo, "filters", JUDGED_WRONG_LIST)
    write_key_list(list_path, keys)
    record = {
        "model": args.model_id,
        "revision": settings["revision"],
        "image_digest": args.image_digest,
        "question": QUESTION,
        "calibration_line": REFERENCE_LINE,
        "settings": settings,
        "counts": {name: value for name, value in summary.items() if name != "tokens"},
        "tokens": summary["tokens"],
        "data_flops": summary["data_flops"],
    }
    write_json(list_path.removesuffix(".txt.gz") + ".json", record)
    print(f"{len(keys):,} keys written to {list_path}")


def write_matched_list(args, labels, operations):
    """Write the keys that the control at equal length drops and its record."""
    keys, counts = matched_drop_keys(labels, operations, args.matched_seed)
    list_path = os.path.join(args.repo, "filters", MATCHED_DROP_LIST)
    write_key_list(list_path, keys)
    record = {
        "seed": args.matched_seed,
        "groups": "operations of the program (or not linear), category of its run",
        "counts_from": f"the verdicts No of the model per group ({JUDGED_WRONG_LIST})",
        "dropped": len(keys),
        "counts": counts,
    }
    write_json(list_path.removesuffix(".txt.gz") + ".json", record)
    print(f"{len(keys):,} keys written to {list_path}")


def data_sources(args, settings, summary):
    """
    The specs of tinygsm_agree and tinygsm_matched. Both declare the data_flops of the selection:
    the control draws its counts per group from the same labels.
    """
    model = (
        f"{args.model_id}@{settings['revision']}: {FLOPS_PER_PARAMETER_TOKEN} x "
        f"{args.active_parameters:g} active parameters x {summary['tokens']['total']:,} tokens"
    )
    matched = (
        "control of tinygsm_agree at equal length: in each group of operations and run, as many "
        f"problems drawn at random (seed {args.matched_seed}) as the model judged No there; "
        f"counts per group from the labels of {model}"
    )
    filters = {
        "tinygsm_agree": ("filters.tinygsm:keep_agree", model),
        "tinygsm_matched": ("filters.tinygsm:keep_matched", matched),
    }
    specs = {}
    for alias, (name, notes) in filters.items():
        specs[alias] = {
            "registry": "tinygsm",
            "filter": name,
            "data_flops": summary["data_flops"],
            "notes": notes,
        }
    return specs


def write_list_command(args):
    """
    Write into the repository the list of the model and the list of its control, with their
    records, and the data config of tinygsm_agree and tinygsm_matched.
    """
    operations = operations_groups(args.source)
    summary = summarize(args.out, operations, args.active_parameters)
    with open(os.path.join(args.out, "settings.json"), encoding="utf-8") as f:
        settings = json.load(f)
    labels = read_part_records(args.out, "labels")
    write_model_list(args, labels, summary, settings)
    write_matched_list(args, labels, operations)
    write_data_config(os.path.join(args.repo, DATA_CONFIG), data_sources(args, settings, summary))


# -----------------------------------------------------------------------------
# Hand check


def hand_check_item(number, conversation, outcome):
    """The text of one item for the person: problem, program and run, without the verdict."""
    program = assistant_program(conversation)
    problem = tinygsm_problem(conversation)
    return f"Item {number}\n\nProblem:\n{problem}\n\nProgram:\n{program}\n\n{outcome.line}\n"


def hand_check_command(args):
    """Write a blind sample of "No" and "Yes" for a person, and the key of the answers apart."""
    labels = read_part_records(args.out, "labels")
    rng = random.Random(args.seed)
    chosen = []
    for verdict in ("No", "Yes"):
        keys = sorted(label["key"] for label in labels if label["verdict"] == verdict)
        chosen += [(key, verdict) for key in rng.sample(keys, args.items_per_verdict)]
    rng.shuffle(chosen)
    conversations = dict(part_problems(args.source, 0, 1))
    outcomes = read_outcomes(args.out)
    items, answers = [], {}
    for number, (key, verdict) in enumerate(chosen, start=1):
        items.append(hand_check_item(number, conversations[key], outcomes[key]))
        answers[number] = {"key": key, "verdict": verdict}
    with open(os.path.join(args.out, "hand-check-items.txt"), "w", encoding="utf-8") as f:
        f.write(HAND_CHECK_INSTRUCTIONS + "\n" + "\n\n".join(items))
    with open(os.path.join(args.out, "hand-check-answers.json"), "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2)


def count_hand_check(judgments_path, answers_path):
    """The person's judgments by verdict of the model, e.g. how many "No" are really wrong."""
    with open(answers_path, encoding="utf-8") as f:
        answers = json.load(f)
    with open(judgments_path, encoding="utf-8") as f:
        lines = [line.split() for line in f if line.strip()]
    counts = {"No": Counter(), "Yes": Counter()}
    for number, judgment in lines:
        assert judgment in JUDGMENTS, f"Item {number}: judge with one of {JUDGMENTS}"
        counts[answers[number]["verdict"]][judgment] += 1
    result = {verdict: {name: counts[verdict][name] for name in JUDGMENTS} for verdict in counts}
    result["not judged"] = sorted(set(answers) - {number for number, _ in lines}, key=int)
    return result


def hand_check_count_command(args):
    """Print the counts of the person's judgments."""
    answers_path = os.path.join(args.out, "hand-check-answers.json")
    print(json.dumps(count_hand_check(args.judgments, answers_path), indent=2))


# -----------------------------------------------------------------------------
# Command line


def build_parser():
    """The parser of the command line, one subcommand per step."""
    common = common_options()
    flops = argparse.ArgumentParser(add_help=False)
    flops.add_argument("--active-parameters", type=float, default=5e9, help="for data_flops")

    parser = argparse.ArgumentParser(description="Review the labels of TinyGSM problems")
    steps = parser.add_subparsers(dest="command", required=True)
    steps.add_parser("summarize", parents=[common, flops], help="count the labels")
    write_list = steps.add_parser("write-list", parents=[common, flops], help="write the list")
    write_list.add_argument("--image-digest", type=str, required=True, help="of the vLLM image")
    write_list.add_argument("--model-id", type=str, default="Qwen/Qwen4-35B-A3B", help="hub id")
    write_list.add_argument("--repo", type=str, default=REPOSITORY_ROOT, help="repository root")
    write_list.add_argument("--matched-seed", type=int, default=42, help="of the control draws")
    hand_check = steps.add_parser("hand-check", parents=[common], help="sample for a person")
    hand_check.add_argument("--items-per-verdict", type=int, default=25, help="No and Yes items")
    hand_check.add_argument("--seed", type=int, default=42, help="of the sample and its order")
    count = steps.add_parser("hand-check-count", parents=[common], help="count the judgments")
    count.add_argument("--judgments", type=str, required=True, help="file written by the person")
    return parser


STEPS = {
    "summarize": summarize_command,
    "write-list": write_list_command,
    "hand-check": hand_check_command,
    "hand-check-count": hand_check_count_command,
}


def main(argv=None):
    """Run one step of the review."""
    args = build_parser().parse_args(argv)
    args.out = output_folder(args.out)
    STEPS[args.command](args)


if __name__ == "__main__":
    main()
