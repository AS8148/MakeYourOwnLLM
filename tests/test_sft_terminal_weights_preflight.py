import json
import pickle
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tiktoken

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts import prepare_data
from scripts.data_audit import sft_terminal_weights as compiler
from scripts.data_v1_filters import problem_family, sft_partition
from scripts.sft_terminal_weight import batch_sha256
from tasks.eval_suite import render_python_math_question


_TINY = "reviewed_tinygsm"
_GSM = "reviewed_gsm8k"
_CAPACITY = 768
_MARBLES = "Lina put 45 marbles in a bucket. She gave some away. How many marbles are left in the bucket?"
_WATER = "The rain filled a barrel with 30 liters of water. How much water is left in the barrel?"


def _sha(raw):
    return sha256(raw).hexdigest()


def _dump(path, obj):
    raw = json.dumps(obj, sort_keys=True).encode() + b"\n"
    path.write_bytes(raw)
    return _sha(raw)


def _doc(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


class _Fixture:
    def __init__(self, root, monkeypatch):
        self.root = root
        self.config = root / "config"
        self.config.mkdir()
        cfg = (compiler._CONFIG / "reviewed_sft.json").read_bytes()
        self.specs = json.loads(cfg)["sft"]
        (self.config / "reviewed_sft.json").write_bytes(cfg)
        monkeypatch.setattr(compiler, "_CONFIG", self.config)
        self.monkeypatch = monkeypatch
        encoding = tiktoken.Encoding(
            "terminal-weights-byte-fixture", pat_str=r"(?s).+",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={name: i for i, name in enumerate(SPECIAL_TOKENS, 256)},
        )
        self.tokenizer = RustBPETokenizer(encoding, "<|bos|>")
        token_path = root / "tokenizer" / "tokenizer.pkl"
        token_path.parent.mkdir()
        raw = pickle.dumps(encoding)
        token_path.write_bytes(raw)
        self.token_pin = _sha(raw)
        self.publisher = root / "task_data" / "TinyGSM--TinyGSM" / "00000.parquet"
        self.publisher.parent.mkdir(parents=True)
        self.raw_tiny = {}
        self.roster = root / "roster.json"
        self.held = root / "held.json"

    def filler(self, label, extent=_CAPACITY):
        for i in range(100):
            prompt = f"Stock training filler {label} ({chr(97 + i // 26)}{chr(97 + i % 26)})."
            doc = _doc(prompt, "z" * (extent - len(self.render(_doc(prompt, ""))[0])))
            if sft_partition(doc) == "train":
                return (_GSM, doc)
        raise AssertionError("could not construct a staff-cleared fixture row")

    def tiny(self, question, expression, *, extent=None):
        for prefix in ("", "Exercise. ", "Here is a puzzle. ", "A thought experiment. "):
            raw_question = prefix + question
            prompt = render_python_math_question(raw_question)
            code = f"def solution():\n    return {expression}"
            wrap = lambda source: _doc(prompt, f"```python\n{source}\n```")
            if extent is not None:
                comment = "  #"
                size = len(self.render(wrap(code + comment))[0])
                assert size <= extent
                code += comment + "z" * (extent - size)
            doc = wrap(code)
            if sft_partition(doc) == "train":
                self.raw_tiny[doc_key(doc)] = (raw_question, code)
                return (_TINY, doc)
        raise AssertionError("could not construct a staff-cleared TinyGSM fixture row")

    def render(self, doc):
        return self.tokenizer.render_conversation(doc, max_tokens=None)

    def _lane(self, alias, train, *, wrong_manifest_role):
        root = self.root / "data" / "sft" / alias
        root.mkdir(parents=True)
        outputs = []
        val = [_doc(f"Distinct fitted validation question {label} for {alias}.", "Held answer.")
               for label in ("one", "two")]
        for split, docs in (("train", train), ("val", val)):
            filename = f"{split}.jsonl"
            raw = b"".join(json.dumps(doc).encode() + b"\n" for doc in docs)
            (root / filename).write_bytes(raw)
            outputs.append({"file": filename, "bytes": len(raw), "content_sha256": _sha(raw)})
        spec = self.specs[alias]
        parts, _ = prepare_data.sft_parts(alias, spec)
        inputs = [info for info, _ in parts]
        if wrong_manifest_role and alias == _TINY:
            inputs = [{**inputs[0], "role": "validation"}]
        pin = _sha(json.dumps({"spec": spec, "version": PIPELINE_VERSION,
                               "outputs": [(out["file"], out["content_sha256"]) for out in outputs]},
                              sort_keys=True).encode())
        _dump(root / "manifest.json", {"name": alias, "kind": "sft", "spec": spec, "pipeline_version": PIPELINE_VERSION,
                                       "inputs": inputs, "fingerprint": pin, "outputs": outputs,
                                       "counts": {"train": len(train), "val": len(val)}})
        return pin

    def seal(self, ordered, *, held_exact=None, locked=None, protected=None, wrong_manifest_role=False,
             omit_publisher_key=None):
        lanes = {_GSM: {}, _TINY: {}}
        rows = []
        for alias, row in ordered:
            key = doc_key(row)
            ordinal, _ = lanes[alias].setdefault(key, (len(lanes[alias]), row))
            rows.append([alias, ordinal, key])
        pins = {alias: self._lane(alias, [doc for _, doc in entries.values()], wrong_manifest_role=wrong_manifest_role)
                for alias, entries in lanes.items() if entries}
        self.roster_pin = _dump(self.roster, {"schema_version": 1, "source_fingerprints": pins, "rows": rows})
        self.mixture = f"{_GSM}:@{len(lanes[_GSM])},{_TINY}:2"
        locked_key = locked or rows[0][2]
        protected_family = problem_family(protected or ordered[0][1]["messages"][0]["content"])
        self.held_pin = _dump(self.held, {
            "layout": "pinned-fixture", "held_exact_prompt": [_sha((held_exact or "Different question").encode())],
            "held_families": [_sha(b"different family")],
            "native_and_optional_families": [_sha(protected_family.encode())],
            "locked": [0], "rows": [[locked_key]],
            "capacity": _CAPACITY, "charged": _CAPACITY - 1, "donors": {}, "guards": {},
            "native_uses": {}, "paid": [],
        })
        self.monkeypatch.setattr(compiler, "_REVIEWED_PROTECTION_PINS", {"pinned-fixture": self.held_pin})
        originals = [(q, c) for key, (q, c) in self.raw_tiny.items() if key != omit_publisher_key]
        pq.write_table(pa.table({"question": [q for q, _ in originals], "code": [c for _, c in originals]}), self.publisher)
        lock_pin = _dump(self.config / "focused.lock.json", {
            "tokenizer_sha256": self.token_pin,
            "raw_inputs": {"sft": {"tinygsm": {"train": [
                {"file": self.publisher.name, "sha256": _sha(self.publisher.read_bytes())},
            ]}}},
        })
        self.monkeypatch.setattr(compiler, "SEAL_SHA256", lock_pin)
        return rows

    def build(self, *, world_size=1, accumulation=1, microbatch=1):
        layout = compiler._Layout(_CAPACITY - 1, microbatch, world_size * accumulation * microbatch, world_size)
        return compiler.build(self.root, self.mixture, self.roster, self.roster_pin,
                              [("pinned-fixture", self.held, self.held_pin)], layout)

    def cli(self):
        compiler.main([
            "--base-dir", str(self.root), "--sft-roster", str(self.roster), "--sft-roster-sha256", self.roster_pin,
            "--mixture", self.mixture, "--held", "pinned-fixture", str(self.held), self.held_pin,
            "--max-seq-len", str(_CAPACITY - 1), "--device-batch-size", "1", "--batch-size", "1", "--world-size", "1",
            "--out-plan", str(self.root / "plan.json"), "--out-receipt", str(self.root / "receipt.json"),
        ])


@pytest.fixture
def native(tmp_path, monkeypatch):
    return _Fixture(tmp_path, monkeypatch)


def _interleave(left, right):
    return [row for pair in zip(left, right, strict=True) for row in pair]


def test_compiles_shifted_terminal_targets_of_distinct_paid_occurrences(native):
    wrong = native.tiny(_MARBLES, "91 / 2")
    negative = [native.tiny(_WATER.replace("30 liters", f"{amount} liters"), "-3 / 2", extent=_CAPACITY)
                for amount in (30, 31)]
    wrong_tokens, wrong_mask = native.render(wrong[1])
    prefix_extent = _CAPACITY - len(wrong_tokens)
    # Full rows win until 322 rank-local rows have been filled. The next two
    # rows each pack a larger prefix and the same complete TinyGSM original.
    even = [native.filler(f"left early {i}") for i in range(322)]
    for label in ("one", "two"):
        even.extend((native.filler(f"surviving prefix {label}", prefix_extent), wrong))
    even.extend(native.filler(f"left late {i}", _CAPACITY // 2 + 1) for i in range(188))
    right = [native.filler(f"right {i}") for i in range(512)]
    right[324:326] = negative
    # Both ranks need 512 paid rows. The two extra rank-one originals are lookahead.
    right.extend((native.tiny(_MARBLES, "29 / 2", extent=_CAPACITY), native.filler("unpaid right")))
    ordered = _interleave(even, right)
    rows = native.seal(ordered)
    raw, receipt_raw = native.build(world_size=2, accumulation=2, microbatch=2)
    plan, receipt = json.loads(raw), json.loads(receipt_raw)
    assert plan["proof_sha256"] == _sha(receipt_raw)
    assert plan["layout"] == {"seq_len": _CAPACITY - 1, "microbatch": 2, "batch_size": 8,
                              "world_size": 2, "num_iterations": 128}
    assert [(b["rank"], b["update"], b["micro"]) for b in plan["batches"]] == [(0, 81, 1), (1, 82, 0)]
    selected = {(b["rank"], (b["update"] - 1) * 2 + b["micro"]): b for b in plan["batches"]}
    assert [[o["index"] for o in b["occurrences"]] for b in plan["batches"]] == [[646, 650], [649, 651]]
    retained = removed = original = 0
    for rank in range(2):
        stream = sft_data_generator_bos_bestfit(
            "train", [doc for _, doc in ordered], native.tokenizer, seq_len=_CAPACITY - 1, microbatch=2,
            rank=rank, world_size=2, accumulation=2, num_iterations=128, device="cpu",
            state=SFTPackingState(), finite=True,
        )
        for step in range(256):
            x, y = next(stream)
            denominator = int((y >= 0).sum())
            original += denominator
            if b := selected.get((rank, step)):
                assert b["row_batch_sha256"] == batch_sha256(x, y)
                assert b["original_targets"] == denominator
                for row, o in enumerate(b["occurrences"]):
                    assert [o["alias"], o["ordinal"], o["key"]] == rows[o["index"]]
                    ids, mask = (wrong_tokens, wrong_mask) if rank == 0 else native.render(negative[row][1])
                    begin = _CAPACITY - len(ids) + mask.index(1) - 1
                    assert o == dict(index=o["index"], alias=_TINY, ordinal=o["ordinal"], key=o["key"], row=row,
                                     begin=begin, end=_CAPACITY - 1, removed=sum(mask),
                                     rule="off_integer_lattice" if rank == 0 else "below_zero")
                    assert y[row, begin:].tolist() == ids[mask.index(1):]
                    removed += o["removed"]
                    y[row, begin:] = -1
                assert bool((y >= 0).any()) == (rank == 0)  # Real surviving prefixes vs. fully masked.
            retained += int((y >= 0).sum())
        stream.close()
    assert receipt["scored_targets"] == {"original": original, "effective": retained, "removed": removed}
    assert receipt["publisher"]["role"] == "train"
    assert [(p["index"], p["publisher_train_ordinal"], p["rule"]) for p in receipt["publisher"]["proofs"]] == [
        (646, 0, "off_integer_lattice"), (650, 0, "off_integer_lattice"),
        (649, 1, "below_zero"), (651, 2, "below_zero"),
    ]


def test_early_zero_lr_held_protected_truncated_and_unproved_emit_no_plan(native):
    ordered = [native.filler(f"stock {i}") for i in range(128)]
    ordered[79] = native.tiny(_MARBLES, "91 / 2", extent=_CAPACITY)
    ordered[80] = native.tiny(_MARBLES.replace("Lina", "Nora"), "91 / 2", extent=_CAPACITY)
    ordered[81] = native.tiny(_WATER, "-3 / 2", extent=_CAPACITY)
    ordered[82] = native.tiny(_WATER.replace("30 liters", "45 liters"), "-7 / 2", extent=_CAPACITY)
    ordered[83] = native.tiny(_MARBLES, "95 / 2", extent=_CAPACITY + 1)
    ordered[84] = native.tiny(_MARBLES, "44", extent=_CAPACITY)
    ordered[127] = native.tiny(_MARBLES, "97 / 2", extent=_CAPACITY)
    held = native.raw_tiny[doc_key(ordered[80][1])][0]
    protected = native.raw_tiny[doc_key(ordered[82][1])][0]
    native.seal(ordered, held_exact=held, locked=doc_key(ordered[82][1]), protected=protected)
    native.cli()
    assert not (native.root / "plan.json").exists()
    receipt = json.loads((native.root / "receipt.json").read_bytes())
    assert receipt["decision"] == "no_eligible_terminal_occurrence"
    assert receipt["scored_targets"]["original"] == receipt["scored_targets"]["effective"] > 0
    assert receipt["scored_targets"]["removed"] == 0
    assert receipt["funnel"] == {"held_overlap": 1, "locked_control": 1, "protected_family": 1,
                                 "no_reviewed_contradiction": 1, "truncated": 1}


def test_held_only_receipt_cannot_authorize_suppressing_a_locked_control(native, capsys):
    ordered = [native.filler(f"stock {i}") for i in range(128)]
    ordered[80] = native.tiny(_MARBLES, "91 / 2", extent=_CAPACITY)
    native.seal(ordered, locked=doc_key(ordered[80][1]))
    full = json.loads(native.held.read_bytes())
    held_only = {key: full[key] for key in ("layout", "held_exact_prompt", "held_families")}
    native.held_pin = _dump(native.held, held_only)
    with pytest.raises(ValueError, match="independently pinned full reviewed protection layout"):
        native.build()

    # Even a digest from a trusted test fixture does not make a held-only
    # object a complete protection inventory.
    native.monkeypatch.setattr(compiler, "_REVIEWED_PROTECTION_PINS", {"pinned-fixture": native.held_pin})
    with pytest.raises(SystemExit) as failure:
        native.cli()
    assert failure.value.code == 2
    assert "expected full reviewed protection inventory" in capsys.readouterr().err
    assert not (native.root / "plan.json").exists()
    assert not (native.root / "receipt.json").exists()


def test_proved_wrong_followed_by_another_scored_original_is_not_terminal(native):
    ordered = [native.filler(f"early {i}") for i in range(80)]
    wrong = native.tiny(_MARBLES, "91 / 2", extent=520)
    ordered.extend((wrong, native.filler("scored follower", _CAPACITY - 520)))
    ordered.extend(native.filler(f"late {i}", _CAPACITY // 2 + 1) for i in range(47))
    native.seal(ordered)
    plan, receipt = native.build()
    assert plan is None
    assert json.loads(receipt)["scored_targets"]["removed"] == 0


@pytest.mark.parametrize("invalid", ["manifest-role", "publisher-membership", "finite-endpoint"])
def test_rejects_invalid_native_proof_even_with_a_pinned_roster(native, invalid):
    length = 127 if invalid == "finite-endpoint" else 128
    ordered = [native.filler(f"stock {i}") for i in range(length)]
    wrong = native.tiny(_MARBLES, "91 / 2", extent=_CAPACITY)
    native.tiny(_WATER, "-3 / 2")  # Real but unrelated publisher record.
    ordered[80] = wrong
    native.seal(ordered, wrong_manifest_role=invalid == "manifest-role",
                omit_publisher_key=doc_key(wrong[1]) if invalid == "publisher-membership" else None)
    match = {"manifest-role": "invalid reviewed catalog source declaration",
             "publisher-membership": "does not exactly join the pinned publisher train shard",
             "finite-endpoint": "roster exhausted at step 127"}[invalid]
    with pytest.raises(ValueError, match=match):
        native.build()
