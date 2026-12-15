"""Unit tests for `scripts.count_error_types` error categorization and table export."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.count_error_types import (
    calculator_calls,
    count_error_types,
    error_type,
    file_next_to,
)
from scripts.count_error_types import (
    main as count_main,
)
from scripts.save_answer_texts import (
    generate_texts,
    recording_solver_class,
    write_texts,
)


class _DummySolver:
    def __init__(self, models, config):
        self.num_samples = config["num_samples"]

    def aggregate_math(self, texts):
        return f"#### {texts[0]}"

    def select_code(self, item, texts):
        return texts[0]

    def solve_batch(self, items):
        out = []
        for it in items:
            if it["family"] == "math":
                out.append(self.aggregate_math([f"answer for {it['id']} is 42"]))
            else:
                out.append(self.select_code(it, [f"def {it['entry_point']}():\n    return 1"]))
        return out

    def solve(self, item):
        return self.solve_batch([item])[0]


class _DummyLM:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class ErrorTypesTests(unittest.TestCase):
    def test_all_math_and_code_error_categories(self):
        math_item = {"id": "m/1", "family": "math", "subset": "gsm8k_easy", "question": "q", "answer": "42"}
        code_item = {
            "id": "c/1", "family": "code", "subset": "mbpp_easy",
            "question": "q", "prompt": "q", "entry_point": "solve_it",
            "visible_tests": [], "test": "assert solve_it() == 1", "imports": "",
        }

        # Over-allowance takes precedence even if correct=True
        self.assertEqual(
            error_type({"over_allowance": True, "correct": True, "extracted": "42"}, math_item),
            "over_allowance",
        )
        self.assertEqual(
            error_type({"over_allowance": False, "correct": True, "extracted": "42"}, math_item),
            "correct",
        )

        # Math without texts
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": None}, math_item),
            "no_number",
        )
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": "99"}, math_item),
            "wrong_number",
        )

        # Math with texts: every category in order
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": "99"}, math_item, text="#### 10"),
            "text_differs",
        )
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": None}, math_item, text="no digits here"),
            "no_number",
        )
        self.assertEqual(
            error_type(
                {"over_allowance": False, "correct": False, "extracted": "7"},
                math_item,
                text="```python\nprint(7)\n```",
            ),
            "code_block",
        )
        self.assertEqual(
            error_type(
                {"over_allowance": False, "correct": False, "extracted": "10"},
                math_item,
                text="First we get <|python_start|>6*7<|python_end|><|output_start|>42<|output_end|> then #### 10",
            ),
            "number_not_final",
        )
        self.assertEqual(
            error_type(
                {"over_allowance": False, "correct": False, "extracted": "10"},
                math_item,
                text="I guess it is #### 10",
            ),
            "no_calculator_call",
        )
        self.assertEqual(
            error_type(
                {"over_allowance": False, "correct": False, "extracted": "10"},
                math_item,
                text="Try <|python_start|>2**5<|python_end|> so #### 10",
            ),
            "invalid_expression",
        )
        self.assertEqual(
            error_type(
                {"over_allowance": False, "correct": False, "extracted": "10"},
                math_item,
                text="Compute <|python_start|>5+5<|python_end|><|output_start|>10<|output_end|> #### 10",
            ),
            "wrong_computation",
        )

        # Code error categories (pure stdlib ast.parse)
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": "   "}, code_item),
            "no_code",
        )
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": "def broken(:\n"}, code_item),
            "syntax_error",
        )
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": "def wrong_name():\n    return 1"}, code_item),
            "missing_function",
        )
        self.assertEqual(
            error_type({"over_allowance": False, "correct": False, "extracted": "def solve_it():\n    return 999"}, code_item),
            "fails_tests",
        )

    def test_calculator_calls_resets_on_nested_start(self):
        text = "a <|python_start|>bad <|python_start|>3+4<|python_end|><|output_start|>7<|output_end|>"
        self.assertEqual(calculator_calls(text), ["3+4"])

    def test_cli_outputs_csv_and_json_and_save_answer_texts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_dir = root / "suite"
            suite_dir.mkdir()
            math_items = [
                {"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "question": "q0", "answer": "42"},
                {"id": "gsm8k_easy/1", "family": "math", "subset": "gsm8k_easy", "question": "q1", "answer": "10"},
            ]
            code_items = [
                {
                    "id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy",
                    "question": "q", "prompt": "q", "entry_point": "foo",
                    "visible_tests": [], "test": "assert foo() == 1", "imports": "",
                }
            ]
            (suite_dir / "math_val.jsonl").write_text("\n".join(json.dumps(x) for x in math_items) + "\n")
            (suite_dir / "code_val.jsonl").write_text("\n".join(json.dumps(x) for x in code_items) + "\n")

            # Test save_answer_texts recording wrapper
            all_items = math_items + code_items
            lms = {"policy": _DummyLM()}
            solver = recording_solver_class(_DummySolver)(lms, {"num_samples": 1})
            texts = generate_texts(solver, lms, all_items, batch_size=2)
            self.assertEqual(len(texts), 3)
            self.assertEqual(lms["policy"].resets, 2)

            run_dir = root / "run1"
            run_dir.mkdir()
            write_texts(all_items, texts, str(run_dir / "run1_texts.jsonl"))

            # Write matching outputs.jsonl
            outputs = [
                {"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "correct": True, "over_allowance": False, "extracted": "42"},
                {"id": "gsm8k_easy/1", "family": "math", "subset": "gsm8k_easy", "correct": False, "over_allowance": False, "extracted": "42"},
                {"id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy", "correct": False, "over_allowance": False, "extracted": "def bar():\n    return 1"},
            ]
            out_jsonl = run_dir / "run1_outputs.jsonl"
            out_jsonl.write_text("\n".join(json.dumps(x) for x in outputs) + "\n")

            # Verify direct count_error_types sums to subset sizes
            items_by_id = {it["id"]: it for it in all_items}
            texts_by_id = {it["id"]: t for it, t in zip(all_items, texts, strict=True)}
            counts = count_error_types(outputs, items_by_id, texts_by_id)
            self.assertEqual(sum(counts["math/gsm8k_easy"].values()), 2)
            self.assertEqual(counts["math/gsm8k_easy"]["correct"], 1)
            self.assertEqual(counts["math/gsm8k_easy"]["no_calculator_call"], 1)
            self.assertEqual(counts["code/mbpp_easy"]["missing_function"], 1)

            # Verify CLI writing CSV and JSON
            csv_path = root / "errors.csv"
            json_path = root / "errors.json"
            count_main([str(run_dir), "--suite", str(suite_dir), "--output", str(csv_path)])
            count_main([str(run_dir), "--suite", str(suite_dir), "--output", str(json_path)])

            with csv_path.open() as f:
                csv_rows = list(csv.DictReader(f))
            json_rows = json.loads(json_path.read_text())
            self.assertEqual(len(csv_rows), len(json_rows))
            self.assertTrue(any(r["kind"] == "calculator_use" for r in json_rows))

    def test_file_next_to_prefix_match_and_non_batched_solver_resets(self):
        # Multiple runs in the same directory resolve cleanly by matching prefix
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for prefix in ("sft", "rl"):
                (root / f"{prefix}_outputs.jsonl").write_text("{}\n", encoding="utf-8")
                (root / f"{prefix}_texts.jsonl").write_text("{}\n", encoding="utf-8")
            self.assertEqual(
                file_next_to(str(root / "sft_outputs.jsonl"), "texts.jsonl"),
                str(root / "sft_texts.jsonl"),
            )
            self.assertEqual(
                file_next_to(str(root / "rl_outputs.jsonl"), "texts.jsonl"),
                str(root / "rl_texts.jsonl"),
            )

        # Solver without solve_batch resets LM before every individual item even when batch_size > 1
        class _SingleOnlySolver:
            def __init__(self, models, config):
                self.num_samples = config["num_samples"]

            def aggregate_math(self, texts):
                return f"#### {texts[0]}"

            def select_code(self, item, texts):
                return texts[0]

            def solve(self, item):
                return self.aggregate_math(["42"])

        items = [
            {"id": f"m/{i}", "family": "math", "subset": "gsm8k_easy", "question": f"q{i}", "answer": "42"}
            for i in range(3)
        ]
        lms = {"policy": _DummyLM()}
        solver = recording_solver_class(_SingleOnlySolver)(lms, {"num_samples": 1})
        texts = generate_texts(solver, lms, items, batch_size=256)
        self.assertEqual(len(texts), 3)
        self.assertEqual(lms["policy"].resets, 3)


if __name__ == "__main__":
    unittest.main()
