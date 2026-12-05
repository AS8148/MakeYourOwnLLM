"""Behaviour of scripts/save_answer_texts.py: the official solver, a fake language model, no GPU."""

import json
import os

from nanochat.inference import load_solver_class
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER
from scripts.save_answer_texts import generate_texts, recording_solver_class, write_texts

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ITEMS = [
    {"id": "arithmetic/0", "family": "math", "subset": "arithmetic", "question": "math one"},
    {"id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy", "question": "code one"},
    {"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "question": "math two"},
]
TEXTS = {
    "math one": "<|python_start|>3*4<|python_end|><|output_start|>12<|output_end|>\n#### 12",
    "code one": "Here it is:\n```python\ndef add(a, b):\n    return a + b\n```\nDone.",
    "math two": "I do not know.",
}


class FakeLanguageModel:
    """What the official solver uses of a MeteredLM: render_chat, generate_many, decode, reset."""

    def __init__(self):
        self.questions = []
        self.resets = 0

    def render_chat(self, question):
        """One token: the index of the question."""
        self.questions.append(question)
        return [len(self.questions) - 1]

    def generate_many(self, prompts, keys, num_samples, **sampling):
        """One completion per prompt, holding the prompt's token, so that decode finds its text."""
        return [[list(prompt) for _ in range(num_samples)] for prompt in prompts]

    def decode(self, ids):
        """The text written for the question of this token."""
        return TEXTS[self.questions[ids[0]]]

    def reset(self):
        self.resets += 1


def official_solver_class():
    """The class Solver of solvers/default.py."""
    return load_solver_class(os.path.join(REPOSITORY_ROOT, SOLVER))


def test_recorded_texts_are_the_decoded_samples_in_problem_order(tmp_path):
    lm = FakeLanguageModel()
    lms = {"policy": lm}
    solver = recording_solver_class(official_solver_class())(lms, OFFICIAL_CONFIG)
    texts = generate_texts(solver, lms, ITEMS, batch_size=2)
    assert texts == [TEXTS[item["question"]] for item in ITEMS]
    assert lm.resets == 2  # one reset per batch, as scripts/evaluate.run_suite does

    path = tmp_path / "run_texts.jsonl"
    write_texts(ITEMS, texts, path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["id"] for line in lines] == ["arithmetic/0", "mbpp_easy/0", "gsm8k_easy/0"]
    assert [line["text"] for line in lines] == texts
    assert set(lines[1]) == {"id", "family", "subset", "text"}


def test_recording_does_not_change_the_answers():
    lms = {"policy": FakeLanguageModel()}
    official = official_solver_class()(lms, OFFICIAL_CONFIG).solve_batch(ITEMS)
    lms = {"policy": FakeLanguageModel()}
    recording = recording_solver_class(official_solver_class())(lms, OFFICIAL_CONFIG)
    assert recording.solve_batch(ITEMS) == official
    assert official == ["#### 12", "def add(a, b):\n    return a + b", "I do not know."]
