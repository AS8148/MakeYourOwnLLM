"""
Filters of the GSM8K SFT sources `gsm8k_train`, `gsm8k_short`, `gsm8k_one_call` and `gsm8k_dev`
(configs/data/math_code.json).

A conversation (tasks/gsm8k.py) is a user question and an assistant message made of parts: text,
calculator calls (type "python", the expression inside GSM8K's <<...>>) and their outputs (type
"python_output").
- gsm8k_dev: a fixed share of the problems, held out to measure dev accuracy and dev loss;
- gsm8k_train: every other problem;
- gsm8k_short: the problems of gsm8k_train solved with at most MAX_SHORT_CALLS calculator calls;
- gsm8k_one_call: the problems of gsm8k_train solved with at most MAX_SINGLE_STEP_CALLS calls.
All four drop the problems of the course exclusion list (filters/common.py).
"""

from filters.common import in_course_exclusion_list, in_dev_split

# Exclusion list of nanochat/rl_exclude.json that holds GSM8K documents.
COURSE_SOURCE = "gsm8k"
# 5% of the 7.5K problems is about 370 dev problems: a dev accuracy with a standard error of at most
# 2.6 points, while training keeps 95% of the only human-written math source.
DEV_PER_THOUSAND = 50
# The `gsm8k_easy` subset of the evaluation holds GSM8K problems with at most 2 calculation steps
# (tasks/eval_suite.py), so this selects training problems of the same length.
MAX_SHORT_CALLS = 2
# The `arithmetic` subset of the evaluation asks for one operation (tasks/eval_suite.py): problems
# that end after one calculator call show the model a solution that stops at the first result.
MAX_SINGLE_STEP_CALLS = 1


def calculator_calls(conversation):
    """The number of calculator calls (parts of type "python") in the assistant messages."""
    calls = 0
    for message in conversation["messages"]:
        if message["role"] != "assistant" or isinstance(message["content"], str):
            continue
        calls += sum(part["type"] == "python" for part in message["content"])
    return calls


def keep_train(document, record):
    """True for a problem outside the dev split and outside the course exclusion list."""
    if in_dev_split(document, DEV_PER_THOUSAND):
        return False
    return not in_course_exclusion_list(document, COURSE_SOURCE)


def _keep_train_within_calls(document, record, max_calls):
    """True for a training problem solved with at most `max_calls` calculator calls."""
    return keep_train(document, record) and calculator_calls(document) <= max_calls


def keep_short(document, record):
    """True for a training problem solved with at most MAX_SHORT_CALLS calculator calls."""
    return _keep_train_within_calls(document, record, MAX_SHORT_CALLS)


def keep_one_call(document, record):
    """True for a training problem solved with at most MAX_SINGLE_STEP_CALLS calculator calls."""
    return _keep_train_within_calls(document, record, MAX_SINGLE_STEP_CALLS)


def keep_dev(document, record):
    """True for a problem in the dev split and outside the course exclusion list."""
    if not in_dev_split(document, DEV_PER_THOUSAND):
        return False
    return not in_course_exclusion_list(document, COURSE_SOURCE)
