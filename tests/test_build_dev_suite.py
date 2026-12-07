import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_dev_suite import (
    build_dev_suite,
    code_items_from_mbpp_rows,
    extract_mbpp_entry_point,
    mbpp_row_to_conversation,
)
from scripts.data_v1_filters import sft_partition
from tasks.eval_suite import load_suite, render_python_math_question, score_item


def _find_mbpp_row_with_partition(target_partition: str, *, with_helper: bool = False, limit: int = 500) -> dict:
    for i in range(limit):
        if with_helper:
            code = (
                f"def _helper_{i}(x):\n"
                f"    return x * 2\n\n"
                f"def solve_fn_{i}(n):\n"
                f"    return _helper_{i}(n) + OFFSET\n"
            )
            tests = [
                f"assert solve_fn_{i}(3) == 16",
                f"assert solve_fn_{i}(5) == 20",
                f"assert solve_fn_{i}(0) == 10",
            ]
            setup = "OFFSET = 10"
        else:
            code = f"def square_plus_{i}(n):\n    return n * n + 1\n"
            tests = [
                f"assert square_plus_{i}(2) == 5",
                f"assert square_plus_{i}(4) == 17",
            ]
            setup = ""
        row = {
            "task_id": 600 + i,
            "text": f"Write a python function for custom holdout benchmark scenario alpha_{i} over integers.",
            "code": code,
            "test_list": tests,
            "test_setup_code": setup,
        }
        conv = mbpp_row_to_conversation(row)
        if sft_partition(conv) == target_partition:
            return row
    raise RuntimeError(f"Could not find MBPP row with sft_partition == {target_partition!r}")


class BuildDevSuiteTests(unittest.TestCase):
    def test_extract_mbpp_entry_point_picks_tested_function_over_helper(self):
        code = "def helper(x):\n    return x + 1\n\ndef main_func(a, b):\n    return helper(a) + b\n"
        tests = ["assert main_func(1, 2) == 4"]
        self.assertEqual(extract_mbpp_entry_point(code, tests), "main_func")
        self.assertIsNone(extract_mbpp_entry_point("def broken(:\n", tests))
        self.assertIsNone(extract_mbpp_entry_point("x = 42\n", tests))

    def test_mbpp_holdout_preserves_hidden_tests_setup_code_and_decontaminates(self):
        holdout_row = _find_mbpp_row_with_partition("holdout", with_helper=True)
        train_row = _find_mbpp_row_with_partition("train", with_helper=False)

        # Create a contaminated holdout row whose text matches an item in the eval suite
        leaked_row = dict(holdout_row)
        # Ensure we test decontamination even if a row is in holdout partition
        leaked_text = holdout_row["text"]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_dir = root / "val_suite"
            suite_dir.mkdir()
            (suite_dir / "math_val.jsonl").write_text(
                json.dumps({"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "question": "What is 2 + 2?", "answer": "4"}) + "\n"
            )
            (suite_dir / "code_val.jsonl").write_text(
                json.dumps({
                    "id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy",
                    "question": "Unrelated eval coding problem about palindrome strings",
                    "prompt": "Unrelated eval coding problem about palindrome strings",
                    "entry_point": "is_pal", "visible_tests": ["assert is_pal('aba')"],
                    "test": "assert is_pal('aba')", "imports": "",
                }) + "\n"
            )

            items, dropped = code_items_from_mbpp_rows(
                [holdout_row, train_row],
                suite_dir=str(suite_dir),
            )
            self.assertEqual(dropped, 0)
            self.assertEqual(len(items), 1)
            item = items[0]
            self.assertEqual(item["family"], "code")
            self.assertEqual(item["subset"], "mbpp_dev")
            # AST entry_point picks solve_fn_*, NOT _helper_*
            self.assertTrue(item["entry_point"].startswith("solve_fn_"))
            # visible_tests has only 1 assertion; hidden `test` preserves ALL 3 assertions
            self.assertEqual(len(item["visible_tests"]), 1)
            self.assertEqual(item["test"].splitlines(), holdout_row["test_list"])
            # test_setup_code preserved in `imports`
            self.assertEqual(item["imports"], "OFFSET = 10")

            # Verify tasks.eval_suite.score_item passes true solution AND rejects visible-only cheat!
            ok_true, _ = score_item(item, f"```python\n{holdout_row['code']}\n```")
            self.assertTrue(ok_true)
            cheat = f"```python\ndef {item['entry_point']}(n):\n    return 16\n```"
            ok_cheat, _ = score_item(item, cheat)
            self.assertFalse(ok_cheat)

            # Now add leaked_text to the val suite -> row must be dropped by decontamination!
            (suite_dir / "code_val.jsonl").write_text(
                json.dumps({
                    "id": "mbpp_easy/leak", "family": "code", "subset": "mbpp_easy",
                    "question": leaked_text,
                    "prompt": leaked_text,
                    "entry_point": item["entry_point"],
                    "visible_tests": holdout_row["test_list"][:1],
                    "test": holdout_row["test_list"][0],
                    "imports": "",
                }) + "\n"
            )
            items_after_leak, dropped_after_leak = code_items_from_mbpp_rows([leaked_row], suite_dir=str(suite_dir))
            self.assertEqual(len(items_after_leak), 0)
            self.assertEqual(dropped_after_leak, 1)

    def test_build_dev_suite_end_to_end_compatible_with_load_suite(self):
        holdout_mbpp = _find_mbpp_row_with_partition("holdout", with_helper=True)

        gsm_short = {
            "messages": [
                {"role": "user", "content": "A crate holds 4 apples and 5 pears. How many fruits in total?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Total is "},
                        {"type": "python", "text": "4+5"},
                        {"type": "python_output", "text": "9"},
                        {"type": "text", "text": "9.\n#### 9"},
                    ],
                },
            ]
        }
        gsm_long = {
            "messages": [
                {"role": "user", "content": "Three steps: 2+3, then *4, then +1. What is the result?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "python", "text": "2+3"},
                        {"type": "python_output", "text": "5"},
                        {"type": "python", "text": "5*4"},
                        {"type": "python_output", "text": "20"},
                        {"type": "python", "text": "20+1"},
                        {"type": "python_output", "text": "21"},
                        {"type": "text", "text": "\n#### 21"},
                    ],
                },
            ]
        }
        tiny_conv = {
            "messages": [
                {"role": "user", "content": render_python_math_question("Sam buys 3 pens at $4 each. Total cost?")},
                {"role": "assistant", "content": "```python\ndef solution():\n    return 3 * 4\n```"},
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout_dir = root / "holdout"
            holdout_dir.mkdir()
            (holdout_dir / "gsm8k.jsonl").write_text(json.dumps(gsm_short) + "\n" + json.dumps(gsm_long) + "\n")
            (holdout_dir / "tinygsm.jsonl").write_text(json.dumps(tiny_conv) + "\n")

            val_suite = root / "val_suite"
            val_suite.mkdir()
            (val_suite / "math_val.jsonl").write_text(
                json.dumps({"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "question": "Unrelated question 999", "answer": "999"}) + "\n"
            )
            (val_suite / "code_val.jsonl").write_text(
                json.dumps({
                    "id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy",
                    "question": "Unrelated coding task 999", "prompt": "Unrelated coding task 999",
                    "entry_point": "f", "visible_tests": [], "test": "assert f() == 1", "imports": "",
                }) + "\n"
            )

            out_dir = root / "dev_suite"
            summary = build_dev_suite(
                holdout_dir,
                out_dir,
                suite_dir=str(val_suite),
                num_workers=1,
                mbpp_rows=[holdout_mbpp],
            )
            self.assertEqual(summary["subsets"], {
                "math/gsm8k_dev_short": 1,
                "math/gsm8k_dev_long": 1,
                "code/python_math_dev": 1,
                "code/mbpp_dev": 1,
            })

            loaded = load_suite(str(out_dir))
            self.assertEqual(len(loaded), 4)
            by_subset = {it["subset"]: it for it in loaded}
            self.assertTrue(score_item(by_subset["gsm8k_dev_short"], "#### 9")[0])
            self.assertTrue(score_item(by_subset["gsm8k_dev_long"], "#### 21")[0])
            self.assertTrue(score_item(by_subset["python_math_dev"], "```python\ndef solution():\n    return 12\n```")[0])
            self.assertTrue(score_item(by_subset["mbpp_dev"], f"```python\n{holdout_mbpp['code']}\n```")[0])


if __name__ == "__main__":
    unittest.main()
