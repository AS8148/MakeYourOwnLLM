from collections import Counter
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
from itertools import zip_longest
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import tiktoken
import torch

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from nanochat.sft_packing import SFTPackingState
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts.data_audit import reviewed_sft_closure_repair as repair
from scripts.data_v1_filters import problem_family
from scripts.data_v1_sft import ExactSFTStream
from scripts.sft_selected_roster import build_sft_roster
from tasks.eval_suite import render_python_math_question


_TINY = "reviewed_tinygsm"
_GSM = "reviewed_gsm8k"
_DONOR = ("A train moves at a constant speed of 40 miles per hour. "
          "How far will it travel in 2 hours? How long will it take to travel 120 miles?")
_RESERVE = ("A bag contains 4 blue balls and 12 yellow balls. "
            "If a ball is chosen randomly from the bag, what is the probability that it will be a blue ball?")
_NEIGHBOR = ("A bag holds 3 red balls and 6 white balls. "
             "One ball is drawn at random. What is the probability of drawing a red ball?")


def _digest(raw):
    return sha256(raw).hexdigest()


def _dump(path, value):
    raw = json.dumps(value).encode() + b"\n"
    path.write_bytes(raw)
    return _digest(raw)


def _doc(question, response):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": response}]}


def _domain_donor():
    # An unchanged TinyGSM original observed in the blinded paid-margin audit.
    question = ("If a water tank can be filled by one tap in 12 hours and the other tap can empty "
                "the tank in 8 hours, then how long will it take to fill the tank if both taps "
                "are opened simultaneously?")
    response = (f"```python\ndef solution() -> int:\n    '''\n    {question}\n    '''\n"
                "    capacity = 1\n    fill_time = 12\n    empty_time = 8\n"
                "    combined_time = 1/((1/fill_time)-(1/empty_time))\n"
                "    result = combined_time\n    return result\n```")
    return _doc(render_python_math_question(question), response)


def _tiny(question, code, *, mask_offset=0, question_len=173, response_len=244):
    question = question.replace(" ", " " * (question_len - len(question) + mask_offset + 1), 1)
    response = "```python\n" + code + " #"
    response += "x" * (response_len - len(response) - len("\n```") - mask_offset) + "\n```"
    return _doc(render_python_math_question(question), response)


def _neighbor(question, red=3, *, wrong=False):
    numerator = red + 1 if wrong else red
    response = f"```python\ndef solution():\n    return {numerator} / ({red} + 6)\n```"
    return _doc(render_python_math_question(question), response)


class ReviewedSFTClosureRepairTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        encoding = tiktoken.Encoding(
            "closure-repair-byte-fixture", pat_str=r"(?s).+",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={name: i for i, name in enumerate(SPECIAL_TOKENS, 256)},
        )
        self.tokenizer = RustBPETokenizer(encoding, "<|bos|>")
        token_path = self.base / "tokenizer" / "tokenizer.pkl"
        token_path.parent.mkdir()
        native = pickle.dumps(encoding)
        token_path.write_bytes(native)
        self.token_pin = _digest(native)
        self.baseline = self.base / "stock.json"
        self.held = self.base / "held.json"
        self.output = self.base / "elected.json"
        self.receipt = self.base / "decision.json"
        self.sentinel = self.base / "should-not-exist"

    def _lane(self, alias, registry, train, val):
        root = self.base / "data" / "sft" / alias
        root.mkdir(parents=True)
        outputs = []
        for split, docs in (("train", train), ("val", val)):
            if docs:
                filename = f"{split}.jsonl"
                raw = b"".join(json.dumps(doc).encode() + b"\n" for doc in docs)
                (root / filename).write_bytes(raw)
                outputs.append({"file": filename, "bytes": len(raw), "content_sha256": _digest(raw)})
        spec = {"registry": registry}
        body = {"spec": spec, "version": PIPELINE_VERSION,
                "outputs": [(out["file"], out["content_sha256"]) for out in outputs]}
        pin = _digest(json.dumps(body, sort_keys=True).encode())
        _dump(root / "manifest.json", {"name": alias, "kind": "sft", "spec": spec, "pipeline_version": PIPELINE_VERSION,
                                       "fingerprint": pin, "outputs": outputs,
                                       "counts": {"train": len(train), "val": len(val)}})
        return pin

    def _rendered(self, doc):
        return self.tokenizer.render_conversation(doc, max_tokens=None)

    def _fill(self, question, extent):
        prompt_extent = len(self._rendered(_doc(question, ""))[0])
        return _doc(question, "z" * (extent - prompt_extent))

    def _fixture(self, *, collateral="tiny", neighbor_guard=None, early=False, held=None, locked=False,
                 protected_family=False, mismatch=False, cross_rank=False, hostile=False, repeated=False,
                 joint_collateral=None, donor=None):
        if donor is None:
            donor = _tiny(_DONOR, "def solution():\n    return 40 * 2")
        reserve_code = "def solution():\n    return 4 / (4 + 12)"
        if hostile:
            reserve_code = f"from pathlib import Path\nPath({str(self.sentinel)!r}).touch()\n" + reserve_code
        donor_prompt, donor_response = (m["content"] for m in donor["messages"])
        reserve = _tiny(_RESERVE, reserve_code, mask_offset=int(mismatch),
                        question_len=len(donor_prompt.split("\n", 1)[1]), response_len=len(donor_response))
        question = _NEIGHBOR
        if collateral == "contextual_tiny":
            question = question.replace("What is", "Using the rule above, what is")
        neighbor = _neighbor(question, wrong=collateral == "wrong_tiny")
        self.neighbor_scored = sum(self._rendered(neighbor)[1][1:])
        extent = len(self._rendered(donor)[0])
        capacity = extent + len(self._rendered(neighbor)[0])
        self.seq_len = capacity - 1
        self.microbatch = 2 if joint_collateral == "gsm" else 1
        even = [(_GSM, self._fill("early a", capacity))]
        if collateral:
            even.append((_TINY, neighbor))
        even.extend([(_TINY, donor), (_TINY, reserve)])
        odd = [(_GSM, self._fill("early b", capacity)), (_GSM, self._fill("final b", capacity))]
        if len(even) == 4:
            odd.append((_GSM, _doc("rank one spare", "s")))
        if early:
            even = [(_TINY, neighbor), (_TINY, donor), (_GSM, self._fill("blocker", extent)), (_TINY, reserve)]
        if cross_rank:
            even.pop()
            odd[-1] = (_TINY, reserve)
        if repeated:
            even.append((_TINY, _tiny(_RESERVE.replace("12 yellow", "16 yellow"), "def solution():\n    return 4 / 20")))
            odd.append((_GSM, _doc("rank two spare", "s")))
        if joint_collateral:
            if joint_collateral == "gsm":
                other_neighbor = (_GSM, self._fill("other control", capacity - extent))
            else:
                other_neighbor = (_TINY, _neighbor(_NEIGHBOR.replace("3 red", "4 red"), red=4))
            self.other_neighbor_scored = sum(self._rendered(other_neighbor[1])[1][1:])
            other_donor = _tiny(_DONOR.replace("train", "bus", 1), "def solution():\n    return 40 * 2")
            other_reserve = _tiny(_RESERVE.replace("blue", "green"), reserve_code)
            if joint_collateral == "gsm":
                # Both donors pack on rank 0 in the same microbatch, but only
                # the second shares its packed row with a GSM original.
                even = [even[0], (_GSM, self._fill("early c", capacity)),
                        (_TINY, donor), (_TINY, other_donor), (_TINY, neighbor), other_neighbor,
                        (_TINY, reserve), (_TINY, other_reserve)]
                odd = [(_GSM, self._fill(f"rank one full {i}", capacity)) for i in range(4)]
                odd.extend((_GSM, _doc(f"rank one spare {i}", "s")) for i in range(3))
                self.other_neighbor_key = doc_key(other_neighbor[1])
            else:
                odd = [odd[0], other_neighbor, (_TINY, other_donor), (_TINY, other_reserve)]
        trains = {_TINY: [], _GSM: []}
        rows = []
        for pair in zip_longest(even, odd):
            for item in pair:
                if item is not None:
                    alias, doc = item
                    rows.append([alias, len(trains[alias]), doc_key(doc)])
                    trains[alias].append(doc)
        self.rows = rows
        self.donor_index = next(i for i, row in enumerate(rows) if row[2] == doc_key(donor))
        self.reserve_index = next(i for i, row in enumerate(rows) if row[2] == doc_key(reserve))
        self.neighbor_index = next((i for i, row in enumerate(rows) if row[2] == doc_key(neighbor)), None)
        self.tiny_mask = self._rendered(donor)[1][1:]
        self.candidate_mask = self._rendered(reserve)[1][1:]

        val = [_doc("unrelated validation example", "5"), _doc("other validation example", "9")]
        if held == "native":
            # Known family, but neither the document key nor the exact prompt collides.
            val.append(_doc(_RESERVE.replace("12 yellow", "18 yellow"), "other answer"))
        pins = {_TINY: self._lane(_TINY, "tinygsm", trains[_TINY], []),
                _GSM: self._lane(_GSM, "gsm8k", trains[_GSM], val)}
        self.mixture = f"{_TINY}:@{len(trains[_TINY])},{_GSM}:@{len(trains[_GSM])}"
        self.baseline_pin = _dump(self.baseline, {"schema_version": 1, "source_fingerprints": pins, "rows": rows})
        exact = ["a" * 64]
        if held == "independent":
            exact.append(_digest(reserve["messages"][0]["content"].split("\n", 1)[1].encode()))
        held_layout = {"layout": "test-held", "held_exact_prompt": exact, "held_families": ["b" * 64]}
        if locked:
            # The guard's physical position is not this roster's position.
            held_layout.update(rows=[[doc_key(reserve), "tiny"]], locked=[0])
        if protected_family:
            held_layout["native_and_optional_families"] = [_digest(problem_family(donor_prompt).encode())]
        if neighbor_guard == "held":
            held_layout["held_families"].append(_digest(problem_family(_NEIGHBOR).encode()))
        elif neighbor_guard == "locked":
            held_layout.update(rows=[[doc_key(neighbor), "tiny"]], locked=[0])
        elif neighbor_guard == "protected_family":
            held_layout["native_and_optional_families"] = [_digest(problem_family(_NEIGHBOR).encode())]
        self.held_pin = _dump(self.held, held_layout)

    def _args(self, budget):
        argv = ["--base-dir", str(self.base), "--mixture", self.mixture,
                "--sft-roster", str(self.baseline), "--sft-roster-sha256", self.baseline_pin,
                "--tokenizer-sha256", self.token_pin, "--held", "test-held", str(self.held), self.held_pin,
                "--world-size", "2", "--device-batch-size", str(self.microbatch),
                "--batch-size", str(2 * self.microbatch),
                "--early-iterations", "1", "--final-iterations", "2", "--max-seq-len", str(self.seq_len),
                "--out-roster", str(self.output), "--out-receipt", str(self.receipt)]
        return argv if budget is None else [*argv, "--scored-spill-budget", str(budget)]

    def _run(self, budget=None, *, reject=False):
        original = self.baseline.read_bytes()
        if reject:
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as stopped:
                repair.main(self._args(budget))
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("no roster written", stderr.getvalue())
            self.assertFalse(self.output.exists())
        else:
            repair.main(self._args(budget))
        self.assertEqual(self.baseline.read_bytes(), original)
        return json.loads(self.receipt.read_bytes())

    def _replay(self, path, pin):
        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.base)}):
            dataset, _, _ = build_sft_roster(self.mixture, path=path, expected_sha256=pin)
        result = []
        for rank in range(2):
            stream = ExactSFTStream(dataset, self.tokenizer, seq_len=self.seq_len, microbatch=self.microbatch,
                                    rank=rank, world_size=2, accumulation=1, num_iterations=2,
                                    device="cpu", state=SFTPackingState())
            try:
                result.append([stream.read_update(step)[0] for step in range(2)])
            finally:
                stream.close()
        return result

    def _retained(self, reason):
        receipt = self._run(100)
        self.assertEqual(receipt["decision"], "retained")
        self.assertEqual(self.output.read_bytes(), self.baseline.read_bytes())
        self.assertEqual(receipt["proposed_transpositions"], [])
        if reason:
            self.assertGreater(receipt["candidate_counts"].get(reason, 0), 0)
        return receipt

    def _assert_scope_rejection(self, reason, alias):
        receipt = self._run(self.neighbor_scored, reject=True)
        self.assertEqual(receipt["decision"], "rejected_scored_spill_scope")
        self.assertIsNone(receipt["output_roster_sha256"])
        spill = receipt["causal_spill"]
        self.assertTrue(spill["within_budget"])
        self.assertFalse(spill["scope_verified"])
        self.assertEqual(spill["by_lane"], {alias: self.neighbor_scored})
        self.assertEqual(spill["by_scope"], {reason: {"occurrences": 1, "scored_targets": self.neighbor_scored}})
        [excluded] = receipt["excluded_transpositions"]
        self.assertEqual(excluded["donor_occurrence"], self.donor_index)
        self.assertEqual(excluded["scope_conflicts"], [{"occurrence": self.neighbor_index, "scope": reason}])
        self.assertEqual(receipt["elected_transpositions"], [])

    def test_election_replaces_the_actual_native_paid_choice_and_preserves_the_early_prefix(self):
        self._fixture()
        receipt = self._run(self.neighbor_scored)
        self.assertEqual(receipt["decision"], "elected")
        [swap] = receipt["proposed_transpositions"]
        self.assertEqual((swap["donor_occurrence"], swap["unpaid_reserve_occurrence"], swap["paid_update"]),
                         (self.donor_index, self.reserve_index, 2))
        self.assertEqual(swap["donor_proof"], "task_closure")
        elected = json.loads(self.output.read_bytes())
        stock = json.loads(self.baseline.read_bytes())
        self.assertEqual(elected["source_fingerprints"], stock["source_fingerprints"])
        self.assertEqual(Counter(map(tuple, elected["rows"])), Counter(map(tuple, self.rows)))
        expected = self.rows.copy()
        expected[self.donor_index], expected[self.reserve_index] = expected[self.reserve_index], expected[self.donor_index]
        self.assertEqual(elected["rows"], expected)
        old = self._replay(self.baseline, self.baseline_pin)
        new = self._replay(self.output, receipt["output_roster_sha256"])
        for rank, step in ((0, 0), (1, 0), (1, 1)):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(old[rank][step], new[rank][step], strict=True)))
        old_x, old_y = old[0][1]
        new_x, new_y = new[0][1]
        self.assertTrue(torch.equal(old_y != -1, new_y != -1))
        self.assertFalse(torch.equal(old_y, new_y))
        self.assertTrue(torch.equal(old_y[0, -self.neighbor_scored:], new_y[0, -self.neighbor_scored:]))
        self.assertFalse(torch.equal(old_x, new_x))
        spill = receipt["causal_spill"]
        self.assertEqual(spill["by_lane"], {_TINY: self.neighbor_scored})
        self.assertEqual(spill["by_scope"], {
            "attested_standalone_tiny": {"occurrences": 1, "scored_targets": self.neighbor_scored},
        })
        self.assertEqual(spill["affected_occurrences"], [{
            "rank": 0, "paid_update": 2, "microbatch": 1, "packed_row": 1, "placement_in_microbatch": 2,
            "occurrence": self.neighbor_index, "locator": self.rows[self.neighbor_index],
            "scored_targets_with_changed_causal_inputs": self.neighbor_scored, "scope": "attested_standalone_tiny",
            "causal_donor_occurrences": [self.donor_index],
        }])
        self.assertEqual(receipt["causal_spill"]["replacement_scored_targets"], sum(self.tiny_mask))

    def test_default_budget_rejects_same_mask_with_changed_downstream_context(self):
        self._fixture(donor=_domain_donor())
        receipt = self._run(reject=True)
        self.assertFalse(receipt["causal_spill"]["within_budget"])
        self.assertTrue(receipt["causal_spill"]["scope_verified"])
        self.assertEqual(receipt["decision"], "rejected_scored_spill_budget")
        self.assertEqual(receipt["causal_spill"]["nonreplacement_scored_targets_with_changed_causal_inputs"],
                         self.neighbor_scored)
        self.assertIsNone(receipt["output_roster_sha256"])
        [unrepaired] = receipt["unrepaired_proved_donors"]
        self.assertEqual(unrepaired["donor_proof"], "below_zero")
        self.assertEqual(unrepaired["reason"], "rejected_scored_spill_budget")

    def test_ineligible_gsm_spill_excludes_only_the_donor_in_its_packed_row(self):
        self._fixture(joint_collateral="gsm")
        receipt = self._run(self.neighbor_scored)
        self.assertEqual(receipt["decision"], "elected")
        safe, blocked = receipt["proposed_transpositions"]
        self.assertEqual(safe["donor_occurrence"], self.donor_index)
        for field in ("rank", "paid_update", "microbatch", "rendered_extent", "shifted_mask_sha256"):
            self.assertEqual(safe[field], blocked[field])
        self.assertEqual(receipt["elected_transpositions"], [safe])
        [exclusion] = receipt["excluded_transpositions"]
        self.assertEqual(exclusion["donor_occurrence"], blocked["donor_occurrence"])
        gsm_index = next(i for i, row in enumerate(self.rows) if row[2] == self.other_neighbor_key)
        self.assertEqual(exclusion["scope_conflicts"], [{"occurrence": gsm_index, "scope": "outside_tiny_aliases"}])
        [preflight] = receipt["scope_exclusion_rounds"]
        self.assertEqual(preflight["causal_spill"]["by_lane"], {_TINY: self.neighbor_scored,
                                                               _GSM: self.other_neighbor_scored})
        self.assertFalse(preflight["causal_spill"]["within_budget"])
        self.assertEqual(receipt["scored_spill_budget"], self.neighbor_scored)
        self.assertEqual(receipt["causal_spill"]["by_lane"], {_TINY: self.neighbor_scored})
        self.assertTrue(receipt["causal_spill"]["scope_verified"])

        expected = self.rows.copy()
        expected[self.donor_index], expected[self.reserve_index] = expected[self.reserve_index], expected[self.donor_index]
        self.assertEqual(json.loads(self.output.read_bytes())["rows"], expected)
        before = self._replay(self.baseline, self.baseline_pin)
        after = self._replay(self.output, receipt["output_roster_sha256"])
        old_x, old_y = before[0][1]
        new_x, new_y = after[0][1]
        self.assertFalse(torch.equal(old_x[0], new_x[0]))
        self.assertTrue(torch.equal(old_x[1], new_x[1]))
        self.assertTrue(torch.equal(old_y[1], new_y[1]))

    def test_excluding_gsm_spill_does_not_waive_the_default_zero_budget(self):
        self._fixture(joint_collateral="gsm")
        receipt = self._run(reject=True)
        self.assertEqual(receipt["decision"], "rejected_scored_spill_budget")
        self.assertEqual(receipt["elected_transpositions"], [])
        self.assertEqual(receipt["causal_spill"]["by_lane"], {_TINY: self.neighbor_scored})

    def test_invalid_placement_revealed_in_subset_replay_cannot_authorize_it(self):
        self._fixture(joint_collateral="gsm")
        native_stream = repair._stream

        def invalid_subset_stream(dataset, tokenizer, layout, rank, placements):
            if isinstance(dataset, repair._Transposed) and len(dataset.permutation) == 2:
                stage_placement = placements.stage_placement

                def mischarge(index, charge, scored, truncated):
                    stage_placement(index, charge + (index == self.donor_index), scored, truncated)

                placements.stage_placement = mischarge
            return native_stream(dataset, tokenizer, layout, rank, placements)

        with (patch.object(repair, "_stream", invalid_subset_stream),
              redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit)):
            repair.main(self._args(self.neighbor_scored))
        self.assertIn("joint native replay changed paid slots, charges, or placement order", stderr.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse(self.receipt.exists())

    def test_nonzero_budget_cannot_authorize_context_dependent_tiny_spill(self):
        self._fixture(collateral="contextual_tiny", donor=_domain_donor())
        self._assert_scope_rejection("unattested_tiny", _TINY)

    def test_nonzero_budget_requires_a_correct_static_tiny_reference(self):
        self._fixture(collateral="wrong_tiny")
        self._assert_scope_rejection("unattested_tiny", _TINY)

    def test_nonzero_budget_cannot_change_context_for_a_held_tiny_family(self):
        self._fixture(neighbor_guard="held")
        self._assert_scope_rejection("held_overlap", _TINY)

    def test_nonzero_budget_cannot_change_context_for_a_locked_tiny_original(self):
        self._fixture(neighbor_guard="locked")
        self._assert_scope_rejection("locked_control", _TINY)

    def test_nonzero_budget_cannot_change_context_for_a_protected_tiny_family(self):
        self._fixture(neighbor_guard="protected_family")
        self._assert_scope_rejection("protected_family", _TINY)

    def test_native_paid_domain_defect_is_replaced_by_a_same_mask_reserve_at_zero_spill(self):
        self._fixture(collateral=None, donor=_domain_donor())
        receipt = self._run()
        self.assertEqual(receipt["decision"], "elected")
        [swap] = receipt["elected_transpositions"]
        self.assertEqual((swap["donor_occurrence"], swap["unpaid_reserve_occurrence"], swap["paid_update"]),
                         (self.donor_index, self.reserve_index, 2))
        self.assertEqual(swap["donor_proof"], "below_zero")
        self.assertEqual(receipt["unrepaired_proved_donors"], [])
        self.assertEqual(receipt["causal_spill"]["nonreplacement_scored_targets_with_changed_causal_inputs"], 0)

        elected = json.loads(self.output.read_bytes())
        expected = self.rows.copy()
        expected[self.donor_index], expected[self.reserve_index] = expected[self.reserve_index], expected[self.donor_index]
        self.assertEqual(elected["rows"], expected)
        before = self._replay(self.baseline, self.baseline_pin)
        after = self._replay(self.output, receipt["output_roster_sha256"])
        for rank, step in ((0, 0), (1, 0), (1, 1)):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before[rank][step], after[rank][step], strict=True)))
        _, old_targets = before[0][1]
        _, new_targets = after[0][1]
        self.assertTrue(torch.equal(old_targets.ne(-1), new_targets.ne(-1)))
        self.assertFalse(torch.equal(old_targets, new_targets))

    def test_valid_fractional_physical_quantity_is_not_nominated(self):
        donor = _tiny("A baker starts with 3 cups of flour and uses 1.5 cups. How many cups of flour remain?",
                      "def solution():\n    return 3 - 1.5")
        self._fixture(collateral=None, donor=donor)
        self._retained("donor_not_proven")

    def test_valid_nonnegative_elapsed_duration_is_not_nominated(self):
        donor = _tiny("Two taps can each fill a tank in 3 hours. How long will it take to fill the tank "
                      "if both taps are opened simultaneously?", "def solution():\n    return 3 / 2")
        self._fixture(collateral=None, donor=donor)
        self._retained("donor_not_proven")

    def test_valid_fractional_rate_is_not_nominated(self):
        donor = _tiny("A cyclist rides 3 miles in 2 hours. How many miles per hour did the cyclist average?",
                      "def solution():\n    return 3 / 2")
        self._fixture(collateral=None, donor=donor)
        self._retained("donor_not_proven")

    def test_joint_slate_rejects_budget_that_would_admit_either_rank_alone(self):
        self._fixture(joint_collateral="tiny")
        receipt = self._run(self.neighbor_scored, reject=True)
        self.assertEqual([swap["rank"] for swap in receipt["proposed_transpositions"]], [0, 1])
        self.assertEqual(receipt["applied_transpositions"], 0)
        self.assertEqual(receipt["decision"], "rejected_scored_spill_budget")
        self.assertEqual(receipt["causal_spill"]["by_scope"], {
            "attested_standalone_tiny": {"occurrences": 2, "scored_targets": 2 * self.neighbor_scored},
        })

    def test_independent_exact_held_reserve_is_retained(self):
        self._fixture(held="independent")
        self._retained("held_overlap")

    def test_cross_alias_native_held_family_is_retained(self):
        self._fixture(held="native")
        self._retained("held_overlap")

    def test_earlier_paid_domain_defect_is_outside_the_repair_window(self):
        self._fixture(early=True, donor=_domain_donor())
        receipt = self._retained("early_or_not_complete_and_scored")
        self.assertEqual(receipt["unrepaired_proved_donors"], [])

    def test_paid_domain_defect_is_reported_when_equal_extent_reserve_has_a_different_mask(self):
        self._fixture(mismatch=True, donor=_domain_donor())
        self.assertEqual(len(self.tiny_mask), len(self.candidate_mask))
        self.assertNotEqual(self.tiny_mask, self.candidate_mask)
        receipt = self._retained("certified_donors")
        self.assertEqual(receipt["unrepaired_proved_donors"], [{
            "donor_occurrence": self.donor_index, "donor_locator": self.rows[self.donor_index],
            "donor_proof": "below_zero", "paid_update": 2, "reason": "no_available_attested_exact_geometry_reserve",
        }])

    def test_cross_rank_reserve_replaces_the_paid_donor_without_changing_its_own_paid_rank(self):
        self._fixture(cross_rank=True)
        receipt = self._run(self.neighbor_scored)
        self.assertEqual(receipt["decision"], "elected")
        [swap] = receipt["proposed_transpositions"]
        self.assertEqual((swap["rank"], swap["reserve_rank"]), (0, 1))
        self.assertEqual(receipt["jointly_replayed_ranks"], [0, 1])
        output = json.loads(self.output.read_bytes())["rows"]
        self.assertEqual(output[self.donor_index], self.rows[self.reserve_index])
        self.assertEqual(output[self.reserve_index], self.rows[self.donor_index])
        before = self._replay(self.baseline, self.baseline_pin)
        after = self._replay(self.output, receipt["output_roster_sha256"])
        for old_batch, new_batch in zip(before[1], after[1], strict=True):
            for old, new in zip(old_batch, new_batch, strict=True):
                self.assertTrue(torch.equal(old, new))
        self.assertEqual(receipt["causal_spill"]["by_lane"], {_TINY: self.neighbor_scored})

    def test_existing_locked_control_is_retained(self):
        self._fixture(locked=True)
        self._retained("locked_or_protected_family")

    def test_existing_protected_family_is_retained(self):
        self._fixture(protected_family=True)
        self._retained("locked_or_protected_family")

    def test_repeated_tiny_family_multiplicity_is_retained(self):
        self._fixture(repeated=True)
        self._retained("repeated_selected_tiny_family")

    def test_matching_unpaid_code_is_not_executed_to_attest_the_answer(self):
        self._fixture(hostile=True)
        self._retained("matching_reserves_not_attested")
        self.assertFalse(self.sentinel.exists())

    def test_mutated_native_holdout_fails_without_publishing_outputs(self):
        self._fixture()
        path = self.base / "data" / "sft" / _GSM / "val.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            repair.main(self._args(None))
        self.assertIn("canonical val.jsonl content differs", stderr.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse(self.receipt.exists())
