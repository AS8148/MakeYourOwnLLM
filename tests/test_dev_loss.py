"""
Behaviour of the one-pass SFT packing (nanochat/sft_dataloader.py) and of
scripts/evaluate_dev_loss.py, with a stand-in tokenizer and model whose loss is known by hand, on
tiny hand-written SFT sources in a temporary NANOCHAT_BASE_DIR.
"""

import json
import math
import os
from collections import Counter

import pytest
import torch

from nanochat.datapipe import source_root
from nanochat.gpt import GPT, GPTConfig
from nanochat.sft_dataloader import ConversationPacker, sft_batch
from scripts import evaluate_dev_loss

BOS, USER_TOKEN, FIRST_DIGIT = 0, 1, 2  # the assistant digit d is the token FIRST_DIGIT + d
TOKEN_BYTES = torch.tensor([0] + [1] * 11)  # BOS counts no byte, every other token one


class DigitTokenizer:
    """Renders BOS, one token per user character (mask 0) and one per assistant digit (mask 1)."""

    def get_bos_token_id(self):
        return BOS

    def render_conversation(self, conversation, max_tokens=2048):
        user, assistant = (message["content"] for message in conversation["messages"])
        ids = [BOS] + [USER_TOKEN] * len(user) + [FIRST_DIGIT + int(d) for d in assistant]
        mask = [0] * (1 + len(user)) + [1] * len(assistant)
        return ids[:max_tokens], mask[:max_tokens]


class DigitLossModel:
    """Stand-in for GPT: the loss of a target token, in nats, is its digit."""

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, inputs, targets, loss_reduction="mean"):
        assert loss_reduction == "none"
        return (targets - FIRST_DIGIT).float()  # (B, T)


def conversation(user, assistant):
    """A conversation of one user message and one assistant message."""
    return {
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    }


def scored_digits(batches):
    """Counter of the digits whose tokens are targets of the loss."""
    targets = torch.cat([batch_targets.view(-1) for _, batch_targets in batches])
    return Counter((targets[targets >= 0] - FIRST_DIGIT).tolist())


# -----------------------------------------------------------------------------
# One-pass packing

# Ten conversations of 2 to 11 tokens, each with its own assistant digit
TEN = [conversation("u" * (i % 4), str(i) * (1 + i % 3)) for i in range(10)]


@pytest.mark.parametrize("batch_size, row_capacity", [(1, 12), (2, 12), (3, 20), (4, 64)])
def test_one_pass_scores_every_conversation_exactly_once(batch_size, row_capacity):
    packer = ConversationPacker(TEN, DigitTokenizer(), batch_size, row_capacity, one_pass=True)
    batches = [sft_batch(*rows, "cpu") for rows in packer]
    assert packer.consumed == len(TEN)
    assert scored_digits(batches) == Counter({i: 1 + i % 3 for i in range(10)})
    # The last batch holds the last conversation: no batch of pure padding
    assert (batches[-1][1] >= 0).any()


def test_rows_start_with_bos_and_padding_has_no_target():
    packer = ConversationPacker(TEN[:2], DigitTokenizer(), 2, 8, one_pass=True)
    ((inputs, targets),) = [sft_batch(*rows, "cpu") for rows in packer]
    # Best fit puts the longer conversation first, then the shorter one, then 2 padding tokens;
    # the second row is pure padding
    one, zero = FIRST_DIGIT + 1, FIRST_DIGIT
    assert inputs[:, 0].tolist() == [BOS, BOS]
    assert inputs[0].tolist() == [BOS, USER_TOKEN, one, one, BOS, zero, BOS]
    assert targets[0].tolist() == [-1, one, one, -1, zero, -1, -1]
    assert targets[1].tolist() == [-1] * 7


def test_endless_stream_restarts_the_data():
    packer = ConversationPacker(TEN[:3], DigitTokenizer(), 1, 64, buffer_size=2)
    stream = iter(packer)
    batches = [sft_batch(*next(stream), "cpu") for _ in range(4)]
    assert packer.epoch > 1
    assert sum(scored_digits(batches).values()) > sum(1 + i % 3 for i in range(3))


# -----------------------------------------------------------------------------
# The dev sets

SOURCES = {
    # name: (train conversations, val conversations); every digit is the loss of its token
    "gsm8k_dev": ([conversation("ab", "11"), conversation("c", "1")], [conversation("d", "333")]),
    "tinygsm_dev": ([conversation("e", "4")], [conversation("fg", "88")]),
    "mbpp_train": ([conversation("h", "9999")], [conversation("i", "44"), conversation("j", "4")]),
}
# Mean digit of each set: gsm8k_dev (1+1+1+3+3+3)/6, tinygsm_dev (4+8+8)/3, mbpp val 4 (no 9)
EXPECTED_MEAN_LOSS = {"gsm8k_dev": 2.0, "tinygsm_dev": 20 / 3, "mbpp_train_val": 4.0}


def write_source(name, train, val):
    """Write a built SFT source: train.jsonl, val.jsonl and a minimal manifest."""
    directory = source_root(name, "sft")
    os.makedirs(directory, exist_ok=True)
    for split, conversations in (("train", train), ("val", val)):
        with open(os.path.join(directory, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for row in conversations:
                f.write(json.dumps(row) + "\n")
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "kind": "sft", "fingerprint": "hand-written"}, f)


@pytest.fixture(autouse=True)
def sources(tmp_path, monkeypatch):
    """The three built sources of SOURCES in a temporary NANOCHAT_BASE_DIR."""
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    for name, (train, val) in SOURCES.items():
        write_source(name, train, val)


def test_each_set_reads_its_files_and_counts_every_conversation_once():
    sets = evaluate_dev_loss.evaluate_dev_sets(
        DigitLossModel(), DigitTokenizer(), TOKEN_BYTES, batch_size=2, max_seq_len=4
    )
    assert {name: s["conversations"] for name, s in sets.items()} == {
        "gsm8k_dev": 3,
        "tinygsm_dev": 2,
        "mbpp_train_val": 2,
    }
    assert {name: s["scored_tokens"] for name, s in sets.items()} == {
        "gsm8k_dev": 6,
        "tinygsm_dev": 3,
        "mbpp_train_val": 3,
    }
    for name, mean_loss in EXPECTED_MEAN_LOSS.items():
        assert sets[name]["bpb"] == pytest.approx(mean_loss / math.log(2))
        assert sets[name]["scored_bytes"] == sets[name]["scored_tokens"]
        assert sets[name]["truncated_conversations"] == 0
    assert sets["mbpp_train_val"]["splits"] == ["val"]


def test_conversation_longer_than_a_row_is_truncated_and_counted():
    sets = evaluate_dev_loss.evaluate_dev_sets(
        DigitLossModel(), DigitTokenizer(), TOKEN_BYTES, batch_size=1, max_seq_len=3
    )
    # A row holds 4 tokens: "ab" -> "11" and "d" -> "333" render as 5 tokens each and keep one
    # and two of their digits; "c" -> "1" fits whole
    assert sets["gsm8k_dev"]["truncated_conversations"] == 2
    assert sets["gsm8k_dev"]["scored_tokens"] == 4


def test_dev_loss_is_half_math_and_half_code():
    sets = {"gsm8k_dev": {"bpb": 1.0}, "tinygsm_dev": {"bpb": 2.0}, "mbpp_train_val": {"bpb": 4.0}}
    report = evaluate_dev_loss.dev_loss_report("sft:d12", 2048, sets)
    assert report["dev_loss"] == pytest.approx(0.5 * 1.0 + 0.5 * (0.5 * 2.0 + 0.5 * 4.0))
    assert report["model"] == "sft:d12"


def test_a_tiny_transformer_gives_a_finite_dev_loss():
    torch.manual_seed(0)
    config = GPTConfig(
        sequence_len=16,
        vocab_size=64,
        n_layer=2,
        n_head=1,
        n_kv_head=1,
        n_embd=32,
        window_pattern="L",
    )
    model = GPT(config)
    model.init_weights()
    model.eval()
    sets = evaluate_dev_loss.evaluate_dev_sets(
        model, DigitTokenizer(), TOKEN_BYTES, batch_size=2, max_seq_len=16
    )
    report = evaluate_dev_loss.dev_loss_report("tiny", 16, sets)
    assert math.isfinite(report["dev_loss"]) and report["dev_loss"] > 0
