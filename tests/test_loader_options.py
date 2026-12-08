"""
Behaviour of the pretraining loader options (nanochat/dataloader.py): --long-documents crop|split
and the mixture schedule (--final-mixture), and of scripts/delivered_token_shares.py, on tiny
hand-written parquet sources in a temporary NANOCHAT_BASE_DIR.

A document is written as the text "k:n": document number k, n tokens with its BOS. The stub
tokenizers encode it as BOS followed by n - 1 content tokens whose ids say where they come from.
"""

import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.dataloader import (
    token_counts,
    token_shares,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.dataset import data_dir, source_dir
from scripts import delivered_token_shares

BOS = 0


def write_source(name, row_groups, split="train"):
    """A built pretraining source of one parquet file; row_groups[i] = [(k, n), ...]."""
    directory = source_dir(name, split)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "shard_00000.parquet")
    with pq.ParquetWriter(path, pa.schema([("text", pa.string())])) as writer:
        for docs in row_groups:
            writer.write_table(pa.table({"text": [f"{k}:{n}" for k, n in docs]}))
    with open(os.path.join(data_dir(), name, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"fingerprint": f"fingerprint-of-{name}"}, f)


def parse_doc(text):
    """(k, n) of the document text "k:n"."""
    k, n = text.split(":")
    return int(k), int(n)


class ReadableTokenizer:
    """Content token p of document k is k * 1000 + p, so batches can be read by eye."""

    def get_bos_token_id(self):
        return BOS

    def encode(self, texts, prepend, num_threads):
        token_lists = []
        for text in texts:
            k, n = parse_doc(text)
            token_lists.append([prepend] + [k * 1000 + p for p in range(1, n)])
        return token_lists


class UniqueTokenizer:
    """
    Every content token it ever encodes gets a fresh id, also when a document is read again in a
    later epoch. origin[id] = (fetch number, position), and fetched lists the encoded documents
    in fetch order as (document number, token list).
    """

    def __init__(self):
        self.origin = {}
        self.fetched = []

    def get_bos_token_id(self):
        return BOS

    def encode(self, texts, prepend, num_threads):
        token_lists = []
        for text in texts:
            k, n = parse_doc(text)
            fetch = len(self.fetched)
            ids = [len(self.origin) + 1 + p for p in range(n - 1)]
            for p, token in enumerate(ids, start=1):
                self.origin[token] = (fetch, p)
            tokens = [prepend] + ids
            self.fetched.append((k, tokens))
            token_lists.append(tokens)
        return token_lists


@pytest.fixture
def base_dir(tmp_path, monkeypatch):
    """An empty temporary NANOCHAT_BASE_DIR."""
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    return tmp_path


def make_loader(tokenizer, mixture, B, T, **options):
    """The loader on the CPU; by default: train split, tokenizer batches and packing buffer of 1."""
    options.setdefault("tokenizer_batch_size", 1)
    options.setdefault("buffer_size", 1)
    return tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, B, T, options.pop("split", "train"), mixture, device="cpu", **options
    )


def read_batches(loader, num_batches):
    """The rows (inputs and last target, T + 1 tokens) and the states of the next batches."""
    batches, states = [], []
    for _ in range(num_batches):
        inputs, targets, state = next(loader)
        rows = [inputs[r].tolist() + [targets[r, -1].item()] for r in range(inputs.size(0))]
        batches.append(rows)
        states.append(state)
    return batches, states


def token_stream(batches):
    """Every token of the batches, in order, as one list."""
    return [token for rows in batches for row in rows for token in row]


# -----------------------------------------------------------------------------
# Default options: the starter's batches

MIXED_LENGTHS = {
    "web": [[(1, 3), (2, 5), (3, 2)], [(4, 4), (5, 6), (6, 3)]],
    "code": [[(21, 9), (22, 4)], [(23, 15), (24, 7)]],
}

# Batches of nanochat's loader on MIXED_LENGTHS with B=2, T=6, mixture web 0.6 / code 0.4,
# buffer_size=3, tokenizer_batch_size=2: best-fit packing, cropping and the balance of the sources
STARTER_BATCHES = {
    42: [
        [[0, 2001, 2002, 2003, 2004, 0, 1001], [0, 22001, 22002, 22003, 0, 3001, 0]],
        [[0, 24001, 24002, 24003, 24004, 24005, 24006], [0, 5001, 5002, 5003, 5004, 5005, 0]],
        [[0, 2001, 2002, 2003, 2004, 0, 1001], [0, 3001, 0, 4001, 4002, 4003, 0]],
        [[0, 6001, 6002, 0, 1001, 1002, 0], [0, 22001, 22002, 22003, 0, 21001, 21002]],
        [[0, 3001, 0, 4001, 4002, 4003, 0], [0, 6001, 6002, 0, 1001, 1002, 0]],
        [
            [0, 24001, 24002, 24003, 24004, 24005, 24006],
            [0, 21001, 21002, 21003, 21004, 21005, 21006],
        ],
        [[0, 3001, 0, 4001, 4002, 4003, 0], [0, 6001, 6002, 0, 1001, 1002, 0]],
        [[0, 3001, 0, 4001, 4002, 4003, 0], [0, 22001, 22002, 22003, 0, 21001, 21002]],
        [[0, 6001, 6002, 0, 1001, 1002, 0], [0, 3001, 0, 24001, 24002, 24003, 24004]],
        [[0, 23001, 23002, 23003, 23004, 23005, 23006], [0, 5001, 5002, 5003, 5004, 5005, 0]],
    ],
    7: [
        [[0, 24001, 24002, 24003, 24004, 24005, 24006], [0, 2001, 2002, 2003, 2004, 0, 3001]],
        [[0, 5001, 5002, 5003, 5004, 5005, 0], [0, 4001, 4002, 4003, 0, 6001, 6002]],
        [[0, 2001, 2002, 2003, 2004, 0, 3001], [0, 5001, 5002, 5003, 5004, 5005, 0]],
        [[0, 4001, 4002, 4003, 0, 22001, 22002], [0, 6001, 6002, 0, 1001, 1002, 0]],
        [
            [0, 24001, 24002, 24003, 24004, 24005, 24006],
            [0, 21001, 21002, 21003, 21004, 21005, 21006],
        ],
        [[0, 3001, 0, 4001, 4002, 4003, 0], [0, 6001, 6002, 0, 4001, 4002, 4003]],
        [[0, 5001, 5002, 5003, 5004, 5005, 0], [0, 2001, 2002, 2003, 2004, 0, 1001]],
        [[0, 22001, 22002, 22003, 0, 21001, 21002], [0, 3001, 0, 2001, 2002, 2003, 2004]],
        [[0, 1001, 1002, 0, 3001, 0, 4001], [0, 5001, 5002, 5003, 5004, 5005, 0]],
        [[0, 21001, 21002, 21003, 21004, 21005, 21006], [0, 6001, 6002, 0, 4001, 4002, 4003]],
    ],
}
STARTER_FETCHED_TOKENS = {42: {"web": 135, "code": 105}, 7: {"web": 125, "code": 83}}


@pytest.mark.parametrize("seed", [42, 7])
@pytest.mark.parametrize("options", [{}, {"long_documents": "crop"}])
def test_default_options_give_the_starter_batches(base_dir, seed, options):
    for name, row_groups in MIXED_LENGTHS.items():
        write_source(name, row_groups)
    loader = make_loader(
        ReadableTokenizer(),
        [("web", 0.6), ("code", 0.4)],
        2,
        6,
        tokenizer_batch_size=2,
        buffer_size=3,
        seed=seed,
        **options,
    )
    batches, states = read_batches(loader, len(STARTER_BATCHES[seed]))
    assert batches == STARTER_BATCHES[seed]
    assert states[-1]["tokens"] == STARTER_FETCHED_TOKENS[seed]


# -----------------------------------------------------------------------------
# Long documents: crop vs split

# Documents of 12, 3, 17, 5 and 9 tokens; rows of 5 tokens (T = 4)
LONG_DOCUMENTS = [[(1, 12), (2, 3)], [(3, 17), (4, 5), (5, 9)]]


def lost_tokens(tokenizer, stream):
    """Content tokens of fully fetched documents (all but the last one) missing from the stream."""
    delivered = set(stream)
    lost = 0
    for _, tokens in tokenizer.fetched[:-1]:
        lost += sum(token not in delivered for token in tokens[1:])
    return lost


def test_split_delivers_every_fetched_token_once(base_dir):
    # A buffer of one entry is refilled only when empty: every document but the last fetched one
    # has been delivered whole, with a single BOS
    write_source("code", LONG_DOCUMENTS)
    tokenizer = UniqueTokenizer()
    loader = make_loader(tokenizer, [("code", 1.0)], 2, 4, long_documents="split")
    batches, states = read_batches(loader, 30)
    stream = token_stream(batches)
    content = [token for token in stream if token != BOS]
    assert len(content) == len(set(content)), "a token was delivered twice"
    assert lost_tokens(tokenizer, stream) == 0
    assert set(content) <= set(tokenizer.origin)
    assert stream.count(BOS) in (len(tokenizer.fetched) - 1, len(tokenizer.fetched))
    # The counts of the state agree: the only fetched tokens not delivered are in the buffer
    counts = token_counts(states[-1])
    assert counts["delivered"]["code"] == len(stream)
    assert counts["fetched"]["code"] == sum(len(tokens) for _, tokens in tokenizer.fetched)


def test_crop_loses_the_rest_of_long_documents(base_dir):
    write_source("code", LONG_DOCUMENTS)
    tokenizer = UniqueTokenizer()
    loader = make_loader(tokenizer, [("code", 1.0)], 2, 4, long_documents="crop")
    batches, states = read_batches(loader, 30)
    stream = token_stream(batches)
    assert lost_tokens(tokenizer, stream) > len(stream) / 2
    counts = token_counts(states[-1])
    assert counts["delivered"]["code"] == len(stream)
    assert counts["fetched"]["code"] > 2 * len(stream)


def test_continuation_pieces_carry_no_bos(base_dir):
    # Document 1 has 12 tokens: BOS and 11 content tokens, cut over rows of 5
    write_source("code", [[(1, 12), (2, 3)]])
    loader = make_loader(ReadableTokenizer(), [("code", 1.0)], 3, 4, long_documents="split")
    batches, _ = read_batches(loader, 1)
    assert batches[0] == [
        [0, 1001, 1002, 1003, 1004],
        [1005, 1006, 1007, 1008, 1009],
        [1010, 1011, 0, 2001, 2002],
    ]


def whole_row_piece(row, tokenizer, row_capacity):
    """(fetch, piece number) if the row is one full-row piece of a document, else None."""
    content = [token for token in row if token != BOS]
    fetches = {tokenizer.origin[token][0] for token in content}
    if len(fetches) != 1:
        return None
    positions = [tokenizer.origin[token][1] for token in content]
    first = 0 if row[0] == BOS else positions[0]
    if first % row_capacity != 0 or positions != list(range(max(first, 1), first + row_capacity)):
        return None
    return fetches.pop(), first // row_capacity


def test_split_with_best_fit_delivers_each_token_once_and_full_pieces_in_order(base_dir):
    # A buffer of several entries lets best-fit packing reorder documents and pieces. Guaranteed:
    # every token at most once, and the full-row pieces of a document delivered whole in order
    write_source("web", [[(1, 3), (2, 2), (3, 4)], [(4, 3), (5, 5)]])
    write_source("code", LONG_DOCUMENTS + [[(6, 23), (7, 16)]])
    tokenizer = UniqueTokenizer()
    buffer_size, tokenizer_batch_size, T = 4, 2, 4
    loader = make_loader(
        tokenizer,
        [("web", 0.5), ("code", 0.5)],
        2,
        T,
        long_documents="split",
        buffer_size=buffer_size,
        tokenizer_batch_size=tokenizer_batch_size,
    )
    batches, _ = read_batches(loader, 300)
    content = [token for token in token_stream(batches) if token != BOS]
    assert len(content) == len(set(content)), "a token was delivered twice"
    pieces = {}
    for rows in batches:
        for row in rows:
            piece = whole_row_piece(row, tokenizer, T + 1)
            if piece is not None:
                pieces.setdefault(piece[0], []).append(piece[1])
    assert sum(len(numbers) >= 3 for numbers in pieces.values()) > 10
    for numbers in pieces.values():
        assert numbers == sorted(numbers)
    # Only the documents with tokens still in the buffer can miss tokens: the buffer holds fewer
    # than buffer_size entries plus the pieces of one refill (at most 5 per document here)
    delivered = set(content)
    incomplete = [
        fetch
        for fetch, (_, tokens) in enumerate(tokenizer.fetched)
        if any(token not in delivered for token in tokens[1:])
    ]
    assert len(incomplete) < buffer_size + 5 * tokenizer_batch_size


def test_split_delivers_long_documents_at_their_weight_without_waiting(base_dir):
    # Many short documents and a few of 300 tokens, rows of 9 tokens. If long documents were cut
    # only to fill the end of a row, they would wait in the buffer until they were its shortest
    # entry, and code would get about 0.1 of the delivered tokens after 300 batches
    write_source("web", [[(10 * i + j, 3 + (i + j) % 3) for j in range(10)] for i in range(5)])
    write_source("code", [[(900 + i, 300)] for i in range(4)])
    tokenizer = UniqueTokenizer()
    loader = make_loader(
        tokenizer,
        [("web", 0.5), ("code", 0.5)],
        2,
        8,
        long_documents="split",
        buffer_size=16,
    )
    batches, states = read_batches(loader, 1000)
    for num_batches in (300, 1000):
        delivered_share = token_shares(states[num_batches - 1])["delivered"]["code"]
        assert delivered_share == pytest.approx(0.5, abs=0.02)
    # No long document waits: the delivered balance takes code at its weight, its full-row pieces
    # oldest first, so only the documents of the last code refills can still have tokens buffered
    delivered = set(token_stream(batches))
    code_fetches = [fetch for fetch, (k, _) in enumerate(tokenizer.fetched) if k >= 900]
    incomplete = [
        fetch
        for fetch in code_fetches
        if any(token not in delivered for token in tokenizer.fetched[fetch][1][1:])
    ]
    assert len(incomplete) <= 2
    assert incomplete == code_fetches[len(code_fetches) - len(incomplete) :]


def window_shares(states, first_batch, end_batch, rows_per_window, B):
    """Delivered token shares of each window of rows_per_window rows in [first_batch, end_batch)."""
    step = rows_per_window // B
    windows = []
    for start in range(first_batch, end_batch - step + 1, step):
        since = states[start - 1] if start > 0 else None
        windows.append(token_shares(states[start + step - 1], since=since)["delivered"])
    return windows


def assert_windows_near(windows, mixture, tolerance):
    """Assert that each window delivers every source within `tolerance` of its weight."""
    for shares in windows:
        for name, weight in mixture:
            assert shares[name] == pytest.approx(weight, abs=tolerance), (name, shares)


def write_burst_sources():
    """Short documents in web and math, documents of 40 to 60 tokens (5 to 7 pieces) in code."""
    write_source(
        "web", [[(100 + 10 * i + j, 3 + (i + j) % 4) for j in range(10)] for i in range(6)]
    )
    write_source(
        "math", [[(300 + 10 * i + j, 2 + (i * j) % 6) for j in range(10)] for i in range(6)]
    )
    write_source(
        "code", [[(500 + 10 * i + j, 40 + 5 * ((i + j) % 5)) for j in range(10)] for i in range(4)]
    )


BURST_MIXTURE = [("web", 0.5), ("math", 0.3), ("code", 0.2)]


@pytest.mark.parametrize("seed", [42, 7])
def test_split_delivers_every_source_at_its_weight_in_every_window_of_rows(base_dir, seed):
    # A refill brings 16 documents of one source, about 100 pieces for code, in a buffer of 32
    # entries. Taking the oldest full-row piece for every empty row would make whole windows code
    # and others none (shares 0 and 1); the delivered balance keeps every window of 32 rows
    # (288 tokens) within 0.05 of the weights
    write_burst_sources()
    loader = make_loader(
        UniqueTokenizer(),
        BURST_MIXTURE,
        2,
        8,
        long_documents="split",
        buffer_size=32,
        tokenizer_batch_size=16,
        seed=seed,
    )
    _, states = read_batches(loader, 1000)
    assert_windows_near(window_shares(states, 0, 1000, 32, 2), BURST_MIXTURE, 0.05)


def test_split_schedule_balances_delivered_tokens_per_phase_and_across_resume(base_dir):
    # web and math in the first mixture, code joins in the final one; windows of 32 rows. The
    # first window after the switch still drains entries fetched under the first mixture
    write_burst_sources()
    first, final = [("web", 0.6), ("math", 0.4)], BURST_MIXTURE
    switch, num_batches = 400, 1000
    options = {
        "long_documents": "split",
        "buffer_size": 32,
        "tokenizer_batch_size": 16,
        "final_mixture": final,
        "final_mixture_start_batch": switch,
    }
    loader = make_loader(UniqueTokenizer(), first, 2, 8, **options)
    _, states = read_batches(loader, num_batches)
    assert_windows_near(window_shares(states, 0, switch, 32, 2), first + [("code", 0.0)], 0.05)
    assert_windows_near(window_shares(states, switch + 16, num_batches, 32, 2), final, 0.05)
    # Resume after the switch: the delivered counts at the switch come back with the state
    cut = switch + 100
    resumed = make_loader(UniqueTokenizer(), first, 2, 8, resume_state_dict=states[cut], **options)
    _, resumed_states = read_batches(resumed, num_batches - cut)
    switch_delivered = states[switch]["final_mixture_start_delivered_tokens"]
    assert resumed_states[-1]["final_mixture_start_delivered_tokens"] == switch_delivered
    assert_windows_near(window_shares(resumed_states, 1, num_batches - cut, 32, 2), final, 0.05)
    since_switch = token_shares(resumed_states[-1], since=states[switch - 1])["delivered"]
    assert_shares(since_switch, final, 0.01)


def shares_after(mixture, long_documents, num_batches=500):
    """Delivered token shares of a two-source mixture: web of short documents, code of long ones."""
    write_source("web", [[(1, 4), (2, 4), (3, 4)], [(4, 4), (5, 4)]])
    write_source("code", [[(21, 20), (22, 20)], [(23, 20)]])
    loader = make_loader(
        UniqueTokenizer(),
        mixture,
        2,
        8,
        long_documents=long_documents,
        buffer_size=8,
        tokenizer_batch_size=2,
    )
    _, states = read_batches(loader, num_batches)
    return token_shares(states[-1])


def test_split_delivers_the_mixture_weights_and_crop_does_not(base_dir):
    mixture = [("web", 0.5), ("code", 0.5)]
    split = shares_after(mixture, "split")
    crop = shares_after(mixture, "crop")
    for shares in (split, crop):
        assert shares["fetched"]["code"] == pytest.approx(0.5, abs=0.01)
    assert split["delivered"]["code"] == pytest.approx(0.5, abs=0.02)
    assert crop["delivered"]["code"] < 0.4


def test_validation_loader_ignores_long_documents_and_the_schedule(base_dir):
    for split in ("train", "val"):
        write_source("web", [[(1, 3), (2, 9)], [(3, 12), (4, 2)]], split=split)
        write_source("code", [[(21, 15), (22, 4)]], split=split)
    options = {
        "long_documents": "split",
        "final_mixture": [("code", 1.0)],
        "final_mixture_start_batch": 1,
    }
    loader = make_loader(ReadableTokenizer(), [("web", 1.0)], 2, 4, split="val")
    default_batches, _ = read_batches(loader, 6)
    loader = make_loader(ReadableTokenizer(), [("web", 1.0)], 2, 4, split="val", **options)
    batches, _ = read_batches(loader, 6)
    assert batches == default_batches
    assert all(row[0] == BOS for rows in batches for row in rows)


# -----------------------------------------------------------------------------
# Mixture schedule

T_ONE_ROW = 4  # documents of T + 1 tokens fill exactly one row


def write_one_row_sources(names, num_row_groups=4, docs_per_row_group=3):
    """Sources whose documents fill exactly one row; document numbers say the source."""
    for source_idx, name in enumerate(names):
        row_groups = []
        for rg in range(num_row_groups):
            first = 100 * (source_idx + 1) + rg * docs_per_row_group
            row_groups.append([(first + i, T_ONE_ROW + 1) for i in range(docs_per_row_group)])
        write_source(name, row_groups)


def source_of_row(row, names):
    """The source of a one-row document of write_one_row_sources."""
    return names[row[1] // 1000 // 100 - 1]


def phase_sources(batches, names):
    """The set of sources of the rows of each batch."""
    return [{source_of_row(row, names) for row in rows} for rows in batches]


def test_schedule_switches_at_the_given_batch(base_dir):
    names = ["alpha", "beta"]
    write_one_row_sources(names)
    loader = make_loader(
        ReadableTokenizer(),
        [("alpha", 1.0)],
        2,
        T_ONE_ROW,
        final_mixture=[("beta", 1.0)],
        final_mixture_start_batch=5,
    )
    batches, states = read_batches(loader, 10)
    assert phase_sources(batches, names) == 5 * [{"alpha"}] + 5 * [{"beta"}]
    # beta, a source of the final mixture only, is not read before the switch
    assert states[4]["tokens"]["beta"] == 0
    assert states[4]["sources"]["beta"] == {"pq_idx": 0, "rg_idx": 0, "epoch": 1}
    switched = [state["final_mixture_start_tokens"] is not None for state in states]
    assert switched == 5 * [False] + 5 * [True]
    assert [state["batch_index"] for state in states] == list(range(10))


FIRST_MIXTURE = [("alpha", 0.75), ("beta", 0.25)]
FINAL_MIXTURE = [("alpha", 0.25), ("beta", 0.5), ("gamma", 0.25)]
SWITCH, NUM_BATCHES = 40, 80


def schedule_loader(tokenizer, resume_state_dict=None, **options):
    """A loader of 2 rows of T_ONE_ROW tokens: FIRST_MIXTURE, then FINAL_MIXTURE from SWITCH on."""
    return make_loader(
        tokenizer,
        FIRST_MIXTURE,
        2,
        T_ONE_ROW,
        final_mixture=FINAL_MIXTURE,
        final_mixture_start_batch=SWITCH,
        resume_state_dict=resume_state_dict,
        **options,
    )


def assert_shares(shares, mixture, tolerance=0.03):
    """Assert that every source of the mixture has a share within `tolerance` of its weight."""
    for name, weight in mixture:
        assert shares[name] == pytest.approx(weight, abs=tolerance), (name, shares)


def test_schedule_balances_each_phase_to_its_mixture(base_dir):
    # The first phase fetches alpha at 0.75: balancing the final phase on all tokens fetched
    # would starve alpha after the switch, so the final phase counts its own tokens only
    write_one_row_sources(["alpha", "beta", "gamma"])
    _, states = read_batches(schedule_loader(ReadableTokenizer()), NUM_BATCHES)
    before_switch, end = states[SWITCH - 1], states[-1]
    first_phase = token_shares(before_switch)
    final_phase = token_shares(end, since=before_switch)
    for kind in ("fetched", "delivered"):
        assert_shares(first_phase[kind], FIRST_MIXTURE + [("gamma", 0.0)])
        assert_shares(final_phase[kind], FINAL_MIXTURE)


@pytest.mark.parametrize("cut", [10, SWITCH - 1, SWITCH, SWITCH + 15])
def test_resume_continues_in_the_right_phase(base_dir, cut):
    names = ["alpha", "beta", "gamma"]
    write_one_row_sources(names)
    _, states = read_batches(schedule_loader(ReadableTokenizer()), NUM_BATCHES)
    # The resumed loader rebuilds the micro-batch whose state it was given
    resumed = schedule_loader(ReadableTokenizer(), resume_state_dict=states[cut])
    batches, resumed_states = read_batches(resumed, NUM_BATCHES - cut)
    assert [state["batch_index"] for state in resumed_states] == list(range(cut, NUM_BATCHES))
    for batch_index, sources in enumerate(phase_sources(batches, names), start=cut):
        if batch_index < SWITCH:
            assert "gamma" not in sources
    # The final phase is balanced on its own tokens, also across the resume
    if cut >= SWITCH:
        switch_tokens = states[SWITCH]["final_mixture_start_tokens"]
        assert resumed_states[-1]["final_mixture_start_tokens"] == switch_tokens
    before_switch = states[SWITCH - 1] if cut >= SWITCH else resumed_states[SWITCH - 1 - cut]
    assert_shares(token_shares(resumed_states[-1], since=before_switch)["fetched"], FINAL_MIXTURE)


def test_schedule_with_seed_and_split(base_dir):
    names = ["alpha", "beta", "gamma"]
    for source_idx, name in enumerate(names):
        first = 100 * (source_idx + 1)
        write_source(
            name,
            [[(first + 3 * rg + i, 3 + 4 * i + rg) for i in range(3)] for rg in range(4)],
        )
    tokenizer = UniqueTokenizer()
    options = {"seed": 7, "long_documents": "split", "buffer_size": 4, "tokenizer_batch_size": 2}
    batches, states = read_batches(schedule_loader(tokenizer, **options), NUM_BATCHES)
    content = [token for token in token_stream(batches) if token != BOS]
    assert len(content) == len(set(content)), "a token was delivered twice"
    # gamma is read only after the switch
    assert states[SWITCH - 1]["tokens"]["gamma"] == 0
    assert states[SWITCH - 1]["sources"]["gamma"] == {"position": -1, "epoch": 1}
    assert states[-1]["tokens"]["gamma"] > 0
    assert_shares(token_shares(states[-1], since=states[SWITCH - 1])["fetched"], FINAL_MIXTURE, 0.1)
    # Resume after the switch: the final mixture goes on, with the seeded order and split packing
    resumed = schedule_loader(UniqueTokenizer(), resume_state_dict=states[SWITCH + 5], **options)
    _, resumed_states = read_batches(resumed, NUM_BATCHES - SWITCH - 5)
    final_phase = token_shares(resumed_states[-1], since=states[SWITCH - 1])
    assert_shares(final_phase["fetched"], FINAL_MIXTURE, 0.1)
    assert resumed_states[-1]["sources"]["gamma"]["position"] >= 0


# -----------------------------------------------------------------------------
# The tool


def test_delivered_token_shares_tool_reports_both_modes_and_phases(base_dir, monkeypatch):
    # Three sources and a command line with a switch to the final mixture at 3/4 of the run
    write_source("web", [[(1, 4), (2, 4), (3, 4)], [(4, 4), (5, 4)]])
    write_source("code", [[(21, 20), (22, 20)], [(23, 20)]])
    write_source("math", [[(31, 6), (32, 7)], [(33, 5)]])
    output = base_dir / "shares.json"
    argv = [
        "delivered_token_shares",
        "--mixture",
        "web:0.5,code:0.5",
        "--final-mixture",
        "web:0.2,code:0.4,math:0.4",
        "--final-mixture-start",
        "0.75",
        "--device-batch-size",
        "2",
        "--max-seq-len",
        "8",
        "--num-batches",
        "400",
        "--buffer-size",
        "8",
        "--seed",
        "3",
        "--output",
        str(output),
    ]
    # Run the tool with a tokenizer that needs no trained vocabulary
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(delivered_token_shares, "get_tokenizer", UniqueTokenizer)
    delivered_token_shares.main()

    # Layout of the report: switch batch, fingerprints, both modes, three phases, row fields
    report = json.loads(output.read_text())
    assert report["final_mixture_start_batch"] == 300
    assert report["fingerprints"] == {
        name: f"fingerprint-of-{name}" for name in ("web", "code", "math")
    }
    assert set(report["results"]) == {"crop", "split"}
    for phases in report["results"].values():
        assert [phase["name"] for phase in phases] == [
            "first mixture",
            "final mixture",
            "whole run",
        ]
        assert [phase["batches"] for phase in phases] == [[0, 300], [300, 400], [0, 400]]
        for phase in phases:
            for row in phase["sources"].values():
                assert set(row) == {
                    "weight",
                    "fetched_tokens",
                    "delivered_tokens",
                    "fetched_share",
                    "delivered_share",
                    "epoch",
                }
    # Weights and shares of the phases
    first, final, whole = report["results"]["split"]
    assert first["sources"]["math"]["fetched_tokens"] == 0
    # each phase is reported against the weights of its own mixture
    assert {name: row["weight"] for name, row in first["sources"].items()} == {
        "web": 0.5,
        "code": 0.5,
        "math": 0.0,
    }
    assert {name: row["weight"] for name, row in final["sources"].items()} == {
        "web": 0.2,
        "code": 0.4,
        "math": 0.4,
    }
    assert whole["sources"]["code"]["weight"] == pytest.approx(0.75 * 0.5 + 0.25 * 0.4)
    assert first["sources"]["code"]["delivered_share"] == pytest.approx(0.5, abs=0.03)
    assert report["results"]["crop"][0]["sources"]["code"]["delivered_share"] < 0.4
