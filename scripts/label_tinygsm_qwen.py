"""
Label the problems of `tinygsm_train` with an open-weight model, which judges whether the program of
each problem answers it. scripts/review_tinygsm_qwen.py counts the labels and writes the list of the
problems judged "No", which the filter keep_agree of filters/tinygsm.py drops.

    python -m scripts.label_tinygsm_qwen execute --part 0 --parts 4 --num-workers 16
    python -m scripts.label_tinygsm_qwen label --part 0 --parts 4 --model <model folder>
    python -m scripts.label_tinygsm_qwen calibrate --model <model folder>
    python -m scripts.label_tinygsm_qwen repeat --model <model folder>

The steps read the built SFT sources (python -m scripts.prepare_data; train.jsonl and val.jsonl)
and write to --out (default $NANOCHAT_BASE_DIR/tinygsm_qwen, never the repository):
- execute (CPU only): runs the program of every problem: outcomes-part-<i>-of-<n>.jsonl;
- label (one GPU): asks the model about every problem: labels-part-<i>-of-<n>.jsonl, and the texts
  of the model in texts-part-<i>-of-<n>.jsonl;
- calibrate: the same question about the worked solutions of `gsm8k_train`, which are all correct,
  so every "No" is a false alarm: labels-calibration.jsonl, texts-calibration.jsonl;
- repeat: a fixed sample of the problems judged again, in another order and so in other batches
  of the model: labels-repeat.jsonl, texts-repeat.jsonl.
A problem is in part i of n when int(key, 16) % n == i, with key its doc_key. The steps resume
after an interruption: they skip the problems already written.

The question. The model gets one user message (QUESTION) with a problem of tasks/tinygsm.py without
the format sentence of render_python_math_question, its program (assistant_program of
filters/tinygsm.py, the program the TinyGSM filters read), and one line saying what the program
does when `solution()` is run with the limits of the official evaluation (CODE_TIMEOUT_SECONDS and
CODE_MEMORY_BYTES of tasks/eval_suite.py, 20 s and 2 GB):
    When run, the program returns: 31
    When run, the program fails with: ZeroDivisionError
    When run, the program does not finish within 20 seconds
    When run, the program returns: None
A run has one category of OUTCOME_CATEGORIES. A number is an int or a finite float, never a bool;
anything else that `solution()` returns is shown as its repr, e.g. 'None' or "'31'". A GSM8K
question shows the worked solution and its reference answer instead.

The verdict. The reply of the model is its reasoning, closed by REASONING_END, then its answer,
whose last non-empty line is "Verdict: Yes" or "Verdict: No". A reply without that line gets a
second call: the question and the reply, continued with "Verdict:", and the verdict is the more
likely of the next tokens "Yes" and "No". A problem with neither verdict is kept by the filter.
"""

import argparse
import glob
import json
import math
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from filters.tinygsm import assistant_program
from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from nanochat.execution import execute_code
from nanochat.rl import message_text
from scripts.build_dev_suite import read_conversations
from tasks.eval_suite import CODE_MEMORY_BYTES, CODE_TIMEOUT_SECONDS, render_python_math_question
from tasks.gsm8k import extract_answer

# The sentence that render_python_math_question writes before every TinyGSM problem.
FORMAT_SENTENCE = render_python_math_question("")
# Heads the line on which the harness writes what solution() did. A program may print lines of its
# own (`print(total)`), also without a final newline, so the outcome is read after the last marker.
OUTCOME_MARKER = "@@solution outcome@@ "
# A program may return a long list or string: the model is shown only its first characters, which
# keeps the question short (every token the model reads counts in the data_flops of the selection).
MAX_SHOWN_CHARACTERS = 200
# What a run of solution() can end in; each category has its own line in the question.
OUTCOME_CATEGORIES = ("number", "not a number", "error", "timeout")

# The question, with {work} "a Python program" or "a worked solution". The model reads it as one
# user message without a system message of ours.
QUESTION = (
    "Here is a grade-school math problem and {work} written to solve it.\n"
    "\n"
    "Problem:\n"
    "{problem}\n"
    "\n"
    "{label}:\n"
    "{text}\n"
    "\n"
    "{result_line}\n"
    "\n"
    "Is this the correct answer to the problem? Check the {noun} against the problem briefly.\n"
    'End your reply with exactly one line: "Verdict: Yes" or "Verdict: No".'
)
# The line of a GSM8K solution that takes the place of the run of a program.
REFERENCE_LINE = "The solution's final answer is: {answer}"
# The control tokens around the reasoning of Qwen4 (THINK_O and THINK_C of encoding_qwen4.py in the
# model repository). The chat template already writes REASONING_START at the end of the prompt, so a
# reply usually holds only REASONING_END.
REASONING_START = "<think>"
REASONING_END = "</think>"
# The verdict line asked for in the question. Tolerated, after removing markdown asterisks
# ("**Verdict:** yes."): any case, spaces around the colon, one final period. Else no verdict.
VERDICT_LINE = re.compile(r"verdict\s*:\s*(yes|no)\.?", re.IGNORECASE)
# How the second call continues the reply: the next token says Yes or No.
VERDICT_PREFIX = "Verdict:"
# The token that closes every message in the chat template of Qwen4 (IM_END of encoding_qwen4.py),
# also the last one: the second call cuts it to leave the reply open.
END_OF_TURN = "<|im_end|>"

# Runs in the sandbox of nanochat/execution.py, after the guard. The program gets a namespace of its
# own, so its names cannot clash with the harness, and every exception (at definition time, in
# solution(), or a missing solution) is reported by its class name. An int whose str() exceeds the
# digit limit of Python, or a value whose repr() raises, is shown by its type and is not a number.
HARNESS = """
import json


def show(value):
    if isinstance(value, bool):
        return "other", repr(value)
    if isinstance(value, int):
        return "int", str(int(value))
    if isinstance(value, float):
        return "float", repr(float(value))
    return "other", repr(value)


def describe_outcome(program, max_characters):
    namespace = {"__name__": "__main__"}
    try:
        exec(compile(program, "<program>", "exec"), namespace)
        value = eval("solution()", namespace)
    except BaseException as error:
        return {"error": type(error).__name__}
    try:
        kind, shown = show(value)
    except BaseException:
        kind, shown = "other", "<" + type(value).__name__ + " object>"
    if len(shown) > max_characters:
        shown = shown[:max_characters] + "..."
    return {"kind": kind, "shown": shown}
"""


@dataclass(frozen=True)
class RunOutcome:
    """What solution() did: a category of OUTCOME_CATEGORIES and the line shown to the model."""

    category: str
    detail: str  # the number or value as shown, the exception name, or "" for a timeout
    line: str


@dataclass(frozen=True)
class Problem:
    """A problem to judge: its key, the category of its run (None for GSM8K) and its question."""

    key: str
    outcome: str | None
    question: str


@dataclass(frozen=True)
class Generation:
    """One call of the model: its text, the likeliest next tokens, the tokens read and written."""

    text: str
    next_tokens: list  # (token text, logprob) at the first generated position; empty if not asked
    tokens_read: int
    tokens_written: int


@dataclass(frozen=True)
class Label:
    """One line of a labels file: what the model decided about one problem."""

    key: str  # doc_key of the conversation, as the filter computes it
    outcome: str | None  # category of the run of the program; None for a GSM8K solution
    verdict: str | None  # "Yes" or "No"; None when not even the second call decides
    second_call: bool  # True when the reply had no verdict line
    yes_probability: float | None  # of the second call, when it was made
    tokens_read: int  # prompt tokens of every call
    tokens_written: int  # generated tokens of every call


@dataclass(frozen=True)
class ModelText:
    """One line of a texts file, kept on the volume next to the labels and never committed."""

    key: str
    reasoning: str
    answer: str


# -----------------------------------------------------------------------------
# Problem and program


def part_problems(source, part, parts):
    """
    (key, conversation) of the problems of a built SFT source in part `part` of `parts`, in file
    order. A line of the source is the JSON of the document that scripts/prepare_data.py passed to
    the filters, so `doc_key` of the line read back is the key a filter computes on the problem.
    """
    assert 0 <= part < parts, f"--part must be in 0..{parts - 1}, got {part}"
    problems = []
    for conversation in read_conversations(source):
        key = doc_key(conversation)
        if int(key, 16) % parts == part:
            problems.append((key, conversation))
    return problems


def tinygsm_problem(conversation):
    """The problem of a TinyGSM conversation: its user message without the format sentence."""
    question = message_text(conversation["messages"][0]["content"])
    assert question.startswith(FORMAT_SENTENCE), "Not a python_math question: tasks/tinygsm.py?"
    return question[len(FORMAT_SENTENCE) :]


def gsm8k_solution(conversation):
    """
    The worked solution of a GSM8K conversation in the notation of the dataset, calculator calls
    included: tasks/gsm8k.py splits `<<48/2=24>>` into a call part "48/2" and an output part "24",
    and this joins them back. The model so reads the solution as it was published, with the result
    of every calculation, rather than in the special tokens of our tokenizer.
    """
    pieces = []
    for part in conversation["messages"][-1]["content"]:
        if part["type"] == "python":
            pieces.append(f"<<{part['text']}")
        elif part["type"] == "python_output":
            pieces.append(f"={part['text']}>>" if part["text"] else ">>")
        else:
            pieces.append(part["text"])
    return "".join(pieces)


def gsm8k_reference_answer(conversation):
    """The number after #### of a GSM8K solution, read as GSM8K.evaluate of tasks/gsm8k.py does."""
    answer = extract_answer(conversation["messages"][-1]["content"][-1]["text"])
    assert answer is not None, "A GSM8K solution ends with '#### <number>': tasks/gsm8k.py?"
    return answer


# -----------------------------------------------------------------------------
# Running the program


def _error_name(result):
    """
    The exception name of a sandbox run that ended before the harness wrote its line, from the last
    line of the traceback ("MemoryError: ..."). A run that ended without an error, e.g. through
    os._exit(0), left solution() through an exit: it is reported as SystemExit.
    """
    if result.error is None:
        return "SystemExit"
    return result.error.split(":")[0].strip()


def _outcome_line(category, detail, timeout_seconds):
    """The sentence of the question that says what the program does when run."""
    if category == "error":
        return f"When run, the program fails with: {detail}"
    if category == "timeout":
        return f"When run, the program does not finish within {timeout_seconds:g} seconds"
    return f"When run, the program returns: {detail}"


def _category(description):
    """(category, detail) of the dictionary written by the harness."""
    if "error" in description:
        return "error", description["error"]
    kind = description["kind"]
    shown = description["shown"]
    if kind == "int" or (kind == "float" and math.isfinite(float(shown))):
        return "number", shown
    return "not a number", shown


def run_program(program, timeout_seconds=CODE_TIMEOUT_SECONDS):
    """Run solution() of `program` in the sandbox with the limits of the official evaluation."""
    code = HARNESS + (
        f"\nprint('\\n' + {OUTCOME_MARKER!r} + json.dumps("
        f"describe_outcome({program!r}, {MAX_SHOWN_CHARACTERS})))\n"
    )
    result = execute_code(code, timeout=timeout_seconds, maximum_memory_bytes=CODE_MEMORY_BYTES)
    if result.timeout:
        category, detail = "timeout", ""
    elif OUTCOME_MARKER in result.stdout:
        written = result.stdout.rsplit(OUTCOME_MARKER, 1)[1].splitlines()[0]
        category, detail = _category(json.loads(written))
    else:
        category, detail = "error", _error_name(result)
    return RunOutcome(category, detail, _outcome_line(category, detail, timeout_seconds))


# -----------------------------------------------------------------------------
# Questions


def tinygsm_question(conversation, outcome):
    """The question about a TinyGSM problem, its program and the RunOutcome of the program."""
    return QUESTION.format(
        work="a Python program",
        problem=tinygsm_problem(conversation),
        label="Program",
        text=assistant_program(conversation),
        result_line=outcome.line,
        noun="program",
    )


def gsm8k_question(conversation):
    """The calibration question about a GSM8K problem, its worked solution and its answer."""
    return QUESTION.format(
        work="a worked solution",
        problem=message_text(conversation["messages"][0]["content"]),
        label="Solution",
        text=gsm8k_solution(conversation),
        result_line=REFERENCE_LINE.format(answer=gsm8k_reference_answer(conversation)),
        noun="solution",
    )


def first_call_messages(question):
    """The conversation of the first call: the question as the only message."""
    return [{"role": "user", "content": question}]


def second_call_messages(question, reasoning, answer):
    """
    The conversation of the second call: the question, then the reply of the first call continued
    with VERDICT_PREFIX on a new line, so that the next token is the verdict. It is rendered as the
    continuation of the last assistant message, without closing it.
    """
    reply = {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": f"{answer}\n{VERDICT_PREFIX}",
    }
    return first_call_messages(question) + [reply]


# -----------------------------------------------------------------------------
# Replies and verdicts


def split_reply(text):
    """
    (reasoning, answer) of a reply of the model: the text before and after REASONING_END. A reply
    without it, e.g. cut by the token limit inside the reasoning, is all answer.
    """
    if REASONING_END not in text:
        return "", text.strip()
    reasoning, answer = text.split(REASONING_END, 1)
    return reasoning.removeprefix(REASONING_START).strip(), answer.strip()


def read_verdict(answer):
    """The verdict, Yes or No, of the last non-empty line of the answer; None without one."""
    lines = [line for line in answer.splitlines() if line.strip()]
    if not lines:
        return None
    match = VERDICT_LINE.fullmatch(lines[-1].replace("*", "").strip())
    return match.group(1).capitalize() if match else None


def verdict_from_next_tokens(next_tokens):
    """
    (verdict, yes_probability) of the second call, from the (token text, logprob) pairs of the most
    likely tokens after VERDICT_PREFIX. A token counts for Yes or No whatever its case and spaces
    (" Yes", "yes"). yes_probability is the share of Yes in the probability of the two, so the
    verdict is Yes exactly when it is above one half; (None, None) when neither is among the tokens.
    """
    totals = {"Yes": 0.0, "No": 0.0}
    for token, logprob in next_tokens:
        word = token.strip().capitalize()
        if word in totals:
            totals[word] += math.exp(logprob)
    total = totals["Yes"] + totals["No"]
    if total == 0:
        return None, None
    yes_probability = totals["Yes"] / total
    return ("Yes" if yes_probability > 0.5 else "No"), yes_probability


# -----------------------------------------------------------------------------
# Files of JSON lines


def jsonl_path(out, kind, name):
    """The file of records of one kind ("outcomes", "labels", "texts") of a part or a step."""
    return os.path.join(out, f"{kind}-{name}.jsonl")


def part_name(part, parts):
    """The name of part `part` of `parts` in the file names."""
    return f"part-{part}-of-{parts}"


def cut_incomplete_line(path):
    """Remove the last line of a file when it has no newline: a write cut by an interruption."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        data = f.read()
        f.truncate(data.rfind(b"\n") + 1)


def read_records(path):
    """The records of a file of JSON lines (none if there is no file), after cut_incomplete_line."""
    cut_incomplete_line(path)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_part_records(out, kind):
    """The records of a kind in the files of every part."""
    records = []
    for path in sorted(glob.glob(jsonl_path(out, kind, "part-*"))):
        records.extend(read_records(path))
    return records


def append_records(path, records):
    """Append records (dictionaries) as JSON lines."""
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def read_outcomes(out):
    """The RunOutcome of every problem run by the execute step, by key."""
    outcomes = {}
    for record in read_part_records(out, "outcomes"):
        key = record.pop("key")
        outcomes[key] = RunOutcome(**record)
    return outcomes


# -----------------------------------------------------------------------------
# The model


def open_last_message(token_ids, end_of_turn_id):
    """
    The tokens of a rendered conversation before its last end-of-turn token: the last message
    stays open, so the model continues it. The chat template of Qwen4 always closes the last
    message (with END_OF_TURN and a newline) and has no option to leave it open.
    """
    assert end_of_turn_id in token_ids, "The rendered conversation has no end-of-turn token"
    last = len(token_ids) - 1 - token_ids[::-1].index(end_of_turn_id)
    return token_ids[:last]


class VllmJudge:
    """
    The only code that talks to the model: a model served by vLLM in this process. The rest of the
    script receives a judge, so the tests use a judge written by hand with the same two methods.
    Text only and no speculative decoding: no image or video input is allowed, and without a
    speculative_config vLLM does not use the multi-token prediction layers of the model.
    """

    def __init__(self, model, settings, trust_remote_code):
        # vLLM is installed only in the image of the labeling job, not in the venv of the repo.
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model,
            revision=settings["revision"],
            max_model_len=settings["max_model_len"],
            limit_mm_per_prompt={"image": 0, "video": 0},
            trust_remote_code=trust_remote_code,
        )
        self.template_options = {"reasoning_effort": settings["reasoning_effort"]}
        self.chat_options = {"chat_template_kwargs": self.template_options, "use_tqdm": False}
        self.tokenizer = self.llm.get_tokenizer()
        self.end_of_turn_id = self.tokenizer.convert_tokens_to_ids(END_OF_TURN)
        # Special tokens are kept in the text, so that split_reply sees REASONING_END.
        self.first_sampling = SamplingParams(
            temperature=0.0, max_tokens=settings["max_tokens"], skip_special_tokens=False
        )
        self.second_sampling = SamplingParams(
            temperature=0.0, max_tokens=1, logprobs=settings["next_tokens"]
        )

    def first_calls(self, conversations):
        """A greedy reply to each conversation."""
        outputs = self.llm.chat(conversations, self.first_sampling, **self.chat_options)
        return [_generation(output) for output in outputs]

    def second_calls(self, conversations):
        """
        The likeliest next tokens after each conversation, whose last message (the reply of the
        first call ending in VERDICT_PREFIX) is continued rather than closed. The chat template of
        Qwen4 ignores vLLM's continue_final_message, so each conversation is rendered to tokens
        by the tokenizer, without a new assistant turn, and cut by open_last_message.
        """
        prompts = []
        for conversation in conversations:
            rendered = self.tokenizer.apply_chat_template(
                conversation, tokenize=True, add_generation_prompt=False, **self.template_options
            )
            token_ids = open_last_message(list(rendered), self.end_of_turn_id)
            prompts.append({"prompt_token_ids": token_ids})  # a TokensPrompt of vLLM
        outputs = self.llm.generate(prompts, self.second_sampling, use_tqdm=False)
        return [_generation(output) for output in outputs]


def _generation(output):
    """The Generation of one RequestOutput of vLLM."""
    completion = output.outputs[0]
    next_tokens = []
    if completion.logprobs:
        next_tokens = [
            (item.decoded_token, item.logprob) for item in completion.logprobs[0].values()
        ]
    return Generation(
        completion.text, next_tokens, len(output.prompt_token_ids), len(completion.token_ids)
    )


def judge_settings(args):
    """The settings of the model calls, recorded in settings.json and in the record of the list."""
    return {
        "revision": args.revision,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "next_tokens": args.next_tokens,
        "temperature": 0.0,
    }


def record_settings(out, settings):
    """Write settings.json, or check that the labels already in `out` used the same settings."""
    path = os.path.join(out, "settings.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            recorded = json.load(f)
        assert recorded == settings, f"{out} holds labels made with {recorded}, not {settings}"
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)


# -----------------------------------------------------------------------------
# Judging


def _label(problem, reply, verdict, second):
    """The Label of a problem from its first call and, when it was made, its second call."""
    calls = [reply]
    yes_probability = None
    if second is not None:
        verdict, yes_probability = verdict_from_next_tokens(second.next_tokens)
        calls.append(second)
    return Label(
        key=problem.key,
        outcome=problem.outcome,
        verdict=verdict,
        second_call=second is not None,
        yes_probability=yes_probability,
        tokens_read=sum(call.tokens_read for call in calls),
        tokens_written=sum(call.tokens_written for call in calls),
    )


def judge_block(judge, problems):
    """(labels, texts) of a block of problems: a first call each, a second one if needed."""
    replies = judge.first_calls([first_call_messages(problem.question) for problem in problems])
    splits = [split_reply(reply.text) for reply in replies]
    verdicts = [read_verdict(answer) for _, answer in splits]
    missing = [index for index, verdict in enumerate(verdicts) if verdict is None]
    seconds = {}
    if missing:
        conversations = [second_call_messages(problems[i].question, *splits[i]) for i in missing]
        seconds = dict(zip(missing, judge.second_calls(conversations)))
    labels, texts = [], []
    for index, problem in enumerate(problems):
        labels.append(_label(problem, replies[index], verdicts[index], seconds.get(index)))
        texts.append(ModelText(problem.key, *splits[index]))
    return labels, texts


def judge_problems(judge, problems, out, name, block_size):
    """Judge, a block at a time, the problems not yet in labels-<name>.jsonl."""
    labels_path = jsonl_path(out, "labels", name)
    texts_path = jsonl_path(out, "texts", name)
    done = {record["key"] for record in read_records(labels_path)}
    cut_incomplete_line(texts_path)
    pending = [problem for problem in problems if problem.key not in done]
    print(f"[{name}] {len(done):,} problems already judged, {len(pending):,} to judge")
    for start in range(0, len(pending), block_size):
        labels, texts = judge_block(judge, pending[start : start + block_size])
        # Texts first: a problem whose label is written always has its text, though an interruption
        # between the two writes leaves its text twice once the block is judged again.
        append_records(texts_path, [asdict(text) for text in texts])
        append_records(labels_path, [asdict(label) for label in labels])
        print(f"[{name}] {start + len(labels):,}/{len(pending):,} judged")


def tinygsm_problems(pairs, outcomes):
    """The Problems of (key, conversation) pairs of TinyGSM, with the outcomes of their runs."""
    problems = []
    for key, conversation in pairs:
        assert key in outcomes, f"Problem {key} has no run: run the execute step first"
        outcome = outcomes[key]
        problems.append(Problem(key, outcome.category, tinygsm_question(conversation, outcome)))
    return problems


# -----------------------------------------------------------------------------
# Steps that run the programs or call the model


def execute_command(args):
    """Run the program of every problem of a part that has no outcome yet, a block at a time."""
    path = jsonl_path(args.out, "outcomes", part_name(args.part, args.parts))
    done = {record["key"] for record in read_records(path)}
    pairs = part_problems(args.source, args.part, args.parts)
    pending = [(key, conversation) for key, conversation in pairs if key not in done]
    print(f"[execute] {len(done):,} programs already run, {len(pending):,} to run")
    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        for start in range(0, len(pending), args.block_size):
            block = pending[start : start + args.block_size]
            outcomes = pool.map(run_program, [assistant_program(pair[1]) for pair in block])
            records = [
                {"key": key, **asdict(outcome)} for (key, _), outcome in zip(block, outcomes)
            ]
            append_records(path, records)
            print(f"[execute] {start + len(block):,}/{len(pending):,} run")


def label_command(args, judge):
    """Judge every problem of a part of TinyGSM."""
    pairs = part_problems(args.source, args.part, args.parts)
    problems = tinygsm_problems(pairs, read_outcomes(args.out))
    judge_problems(judge, problems, args.out, part_name(args.part, args.parts), args.block_size)


def calibrate_command(args, judge):
    """Judge the worked solutions of the GSM8K source, which are all correct."""
    pairs = part_problems(args.calibration_source, 0, 1)
    problems = [Problem(key, None, gsm8k_question(conversation)) for key, conversation in pairs]
    judge_problems(judge, problems, args.out, "calibration", args.block_size)


def repeat_command(args, judge):
    """
    Judge again a sample of the problems, drawn with a fixed seed from the sorted keys. The sample
    is in random order, so its batches differ from those of the first labels, in file order.
    """
    conversations = dict(part_problems(args.source, 0, 1))
    sample = random.Random(args.seed).sample(sorted(conversations), args.sample_size)
    pairs = [(key, conversations[key]) for key in sample]
    problems = tinygsm_problems(pairs, read_outcomes(args.out))
    judge_problems(judge, problems, args.out, "repeat", args.block_size)


# -----------------------------------------------------------------------------
# Command line


def _add_model_options(parser):
    """The options of the steps that call the model."""
    parser.add_argument("--model", type=str, required=True, help="model folder or hub id")
    parser.add_argument(
        "--revision",
        type=str,
        default="849378c8db0d4537b7c6731738147378729d8920",
        help="commit of the model repository",
    )
    parser.add_argument("--max-model-len", type=int, default=4096, help="prompt + reply tokens")
    parser.add_argument("--max-tokens", type=int, default=512, help="tokens of a first reply")
    parser.add_argument("--reasoning-effort", type=str, default="low", help="of the chat template")
    parser.add_argument("--next-tokens", type=int, default=20, help="logprobs of the second call")
    parser.add_argument("--trust-remote-code", action="store_true", help="run the model's code")


def common_options():
    """The options of every step of the labels and of their review: output folder and source."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--out", type=str, default=None, help="default: $NANOCHAT_BASE_DIR/tinygsm_qwen"
    )
    common.add_argument("--source", type=str, default="tinygsm_train", help="built SFT source")
    return common


def output_folder(out):
    """The folder of the files of the selection, created: `out`, else under NANOCHAT_BASE_DIR."""
    out = out or os.path.join(get_base_dir(), "tinygsm_qwen")
    os.makedirs(out, exist_ok=True)
    return out


def build_parser():
    """The parser of the command line, one subcommand per step."""
    common = common_options()
    common.add_argument("--block-size", type=int, default=1024, help="problems written at a time")
    parts = argparse.ArgumentParser(add_help=False)
    parts.add_argument("--part", type=int, default=0, help="this part, from 0")
    parts.add_argument("--parts", type=int, default=1, help="number of parts")

    parser = argparse.ArgumentParser(description="Label TinyGSM problems with an open-weight model")
    steps = parser.add_subparsers(dest="command", required=True)
    execute = steps.add_parser("execute", parents=[common, parts], help="run the programs")
    execute.add_argument("--num-workers", type=int, default=16, help="programs run at once")
    _add_model_options(steps.add_parser("label", parents=[common, parts], help="judge a part"))
    calibrate = steps.add_parser("calibrate", parents=[common], help="judge GSM8K solutions")
    calibrate.add_argument("--calibration-source", type=str, default="gsm8k_train")
    _add_model_options(calibrate)
    repeat = steps.add_parser("repeat", parents=[common], help="judge a sample again")
    repeat.add_argument("--sample-size", type=int, default=5000, help="problems judged twice")
    repeat.add_argument("--seed", type=int, default=42, help="of the sample and its order")
    _add_model_options(repeat)
    return parser


MODEL_STEPS = {"label": label_command, "calibrate": calibrate_command, "repeat": repeat_command}


def main(argv=None, judge=None):
    """Run one step; `judge` replaces the model (tests), else a VllmJudge is loaded when needed."""
    args = build_parser().parse_args(argv)
    args.out = output_folder(args.out)
    if args.command == "execute":
        execute_command(args)
        return
    settings = judge_settings(args)
    record_settings(args.out, settings)
    judge = judge or VllmJudge(args.model, settings, args.trust_remote_code)
    MODEL_STEPS[args.command](args, judge)


if __name__ == "__main__":
    main()
