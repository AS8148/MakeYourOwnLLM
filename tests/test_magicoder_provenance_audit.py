"""Regression cases for benchmark provenance and delivery in Magicoder."""

import unittest

from scripts.data_audit.sft_filters import keep_magicoder_python_v2


def keep(prompt, response=""):
    document = {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]}
    return keep_magicoder_python_v2(document, document)


class MagicoderProvenanceAuditTests(unittest.TestCase):
    def test_fixed_euler_question_does_not_require_attribution_or_solver_name(self):
        for prompt in (
            "Using up to one million tiles, how many different square laminae can be formed?",
            "Find the number of distinct square laminae that can be built with at most 1_000_000 tiles.",
        ):
            with self.subTest(prompt=prompt):
                self.assertFalse(keep(prompt, "```python\ndef solve():\n    return count_for(10**6)\n```"))

    def test_parameterized_euler_adaptation_is_checked_separately(self):
        prompt = (
            "Inspired by Project Euler Problem 173, determine how many different square laminae "
            "can be formed using up to a given number of tiles. Return the count for each positive "
            "limit passed to count_square_laminae. For n=100 the expected answer is 41."
        )
        valid = (
            "```python\nfrom math import sqrt\n\n"
            "def count_square_laminae(n):\n"
            "    return sum(n // (4 * b) - b for b in range(1, int((sqrt(n + 1) - 1) / 2) + 1))\n"
            "```"
        )
        self.assertTrue(keep(prompt, valid))
        unbound = valid.replace("from math import sqrt\n\n", "")
        self.assertFalse(keep(prompt, unbound))
        for instruction in ("Do not use sqrt.", "Compare your approach with one that uses sqrt."):
            with self.subTest(instruction=instruction):
                self.assertFalse(keep(f"{prompt} {instruction}", unbound))
        uses_sqrt = f"{prompt} Use sqrt to bound the side length."
        self.assertTrue(keep(uses_sqrt, valid))
        local_import = unbound.replace("    return ", "    from math import sqrt\n    return ")
        self.assertTrue(keep(uses_sqrt, local_import))

    def test_methodological_euler_reference_is_not_reproduction(self):
        prompt = (
            "Project Euler 173 asks how many square laminae can be formed using up to one million tiles. "
            "Here, given an outer side length, list the valid hole widths, in ascending order."
        )
        self.assertTrue(keep(prompt, "```python\ndef hole_widths(side):\n    return list(range(side % 2 or 2, side, 2))\n```"))

    def test_attributed_linked_list_reproduction_does_not_require_entrypoint(self):
        prompt = (
            "LeetCode #234. Given the head of a singly linked list, return true if it is a palindrome "
            "or false otherwise. Name the function reads_both_ways."
        )
        self.assertFalse(keep(prompt))

    def test_linked_list_examples_do_not_make_eligibility_order_dependent(self):
        prompt = "Given the head, determine whether a singly-linked list is a palindrome and return a boolean."
        for examples, expected in (
            ("[4, 1, 4] returns True; [4, 1, 3] returns False.", True),
            ("[1,2,2,1] returns True; [1,2] returns False.", False),
            ("[1,2,2,1] returns True; [4, 1, 3] returns False.", True),
            ("[1, 2, 2, 1] returns True; [1, 2] returns False.", False),
        ):
            with self.subTest(examples=examples):
                self.assertEqual(keep(f"{prompt} Examples: {examples}"), expected)

    def test_leetcode_reference_with_different_result_is_kept(self):
        prompt = (
            "Borrow the two-pointer scan from LeetCode 234 to test whether a linked list is a palindrome. "
            "Return the first pair of mismatched node positions, or None if no pair differs."
        )
        self.assertTrue(keep(prompt))

    def test_first_unique_index_requires_the_contract_and_both_examples(self):
        contract = "Find the index of the first non-repeating character. If none exists, return -1. "
        self.assertFalse(keep(contract + 'Input: "leetcode"\nOutput: 0\nInput: "loveleetcode"\nOutput: 2'))
        self.assertTrue(keep(contract + 'For "quokka", the output should be 0.'))
        self.assertTrue(keep('Return the first unique character itself: "leetcode" -> "l"; "loveleetcode" -> "v".'))

    def test_unique_email_example_requires_counting_contract(self):
        rules = "Ignore text after '+' in the local name. Remove dots in that local name. "
        example = (
            '["test.email+alex@leetcode.com", "test.e.mail+bob.cathy@leetcode.com", "testemail+david@lee.tcode.com"]'
        )
        self.assertFalse(keep(rules + f"Return the count of distinct email addresses. Example input: {example}; result: 2."))
        source_style = (
            "Everything after the first plus sign in the local name is ignored. The local name is stored without dots. "
            "Return the number of different addresses to which mail is forwarded."
        )
        self.assertFalse(keep(f"{source_style} Example input: {example}; result: 2."))
        self.assertTrue(keep(rules + f"Return the normalized addresses in input order. Example input: {example}."))
        self.assertTrue(keep(rules + 'Return the count of distinct email addresses. Example input: ["a+b@example.org"].'))

    def test_provenance_does_not_override_foreign_only_filter(self):
        self.assertFalse(keep("Implement a counter.", "```rust\nfn count() -> usize { 0 }\n```"))
