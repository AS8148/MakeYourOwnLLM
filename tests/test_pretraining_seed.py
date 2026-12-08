"""
Behaviour of --seed in pretraining: the data order of nanochat/dataloader.py and the initial weights
of scripts/base_train.py, on tiny hand-written parquet sources in a temporary NANOCHAT_BASE_DIR.

Every document of the test sources is exactly one row long (T + 1 tokens), so best-fit packing puts
one document per row in the order the documents were read: the batches show the read order.
"""

import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat import dataloader
from nanochat.common import compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.dataset import source_dir
from nanochat.gpt import GPT, GPTConfig

B, T = 2, 4  # rows per batch, tokens per row
BOS = 0

# Row groups per file. The 1-row-group file is smaller than 2 DDP ranks, so the starter shards its
# rows instead of its row groups. Every row group has 3 documents.
FILES = [3, 1, 4]
ROWS_PER_ROW_GROUP = 3
NUM_ROW_GROUPS = sum(FILES)
NUM_DOCS = NUM_ROW_GROUPS * ROWS_PER_ROW_GROUP


def doc_name(source, file_idx, rg_idx, row):
    """The text of a test document: its source, file, row group and row."""
    return f"{source}/f{file_idx}/g{rg_idx}/r{row}"


def row_group_of(doc):
    """The (file, row group) a document of the test sources comes from."""
    _, file_part, rg_part, _ = doc.split("/")
    return int(file_part[1:]), int(rg_part[1:])


def row_group_docs(source, file_idx, rg_idx):
    """The documents of one row group of a test source, in row order."""
    return [doc_name(source, file_idx, rg_idx, row) for row in range(ROWS_PER_ROW_GROUP)]


def write_source(source, files=FILES, split="train"):
    """Write a pretraining source with one parquet file of files[i] row groups per entry i."""
    directory = source_dir(source, split)
    os.makedirs(directory, exist_ok=True)
    for file_idx, num_row_groups in enumerate(files):
        path = os.path.join(directory, f"shard_{file_idx:05d}.parquet")
        with pq.ParquetWriter(path, pa.schema([("text", pa.string())])) as writer:
            for rg_idx in range(num_row_groups):
                writer.write_table(pa.table({"text": row_group_docs(source, file_idx, rg_idx)}))


class StubTokenizer:
    """Encodes every document as BOS followed by T copies of a token id that names the document."""

    def __init__(self):
        self.ids = {}
        self.docs = {}

    def get_bos_token_id(self):
        return BOS

    def encode(self, texts, prepend, num_threads):
        token_lists = []
        for text in texts:
            doc_id = self.ids.setdefault(text, len(self.ids) + 1)
            self.docs[doc_id] = text
            token_lists.append([prepend] + [doc_id] * T)
        return token_lists


@pytest.fixture
def base_dir(tmp_path, monkeypatch):
    """A temporary NANOCHAT_BASE_DIR with the train sources alpha and beta."""
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    write_source("alpha")
    write_source("beta")
    return tmp_path


def simulate_rank(monkeypatch, rank, world_size):
    """Make the loader see itself as `rank` of `world_size` DDP ranks."""
    monkeypatch.setattr(
        dataloader, "get_dist_info", lambda: (world_size > 1, rank, rank, world_size)
    )


def read_docs(num_docs, seed, source="alpha", resume_state_dict=None):
    """The first `num_docs` documents the train loader delivers, and the state after each batch."""
    tokenizer = StubTokenizer()
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer,
        B,
        T,
        "train",
        [(source, 1.0)],
        tokenizer_batch_size=2,
        device="cpu",
        resume_state_dict=resume_state_dict,
        buffer_size=1,
        seed=seed,
    )
    docs, states = [], []
    while len(docs) < num_docs:
        inputs, _, state_dict = next(loader)
        assert (inputs[:, 0] == BOS).all()
        docs += [tokenizer.docs[int(doc_id)] for doc_id in inputs[:, 1]]
        states.append(state_dict)
    return docs[:num_docs], states


def starter_epoch(source, rank, world_size, files=FILES):
    """The documents a rank reads in one epoch of the starter's order, written out by hand."""
    docs = []
    for file_idx, num_row_groups in enumerate(files):
        if num_row_groups < world_size:
            for rg_idx in range(num_row_groups):
                docs += row_group_docs(source, file_idx, rg_idx)[rank::world_size]
        else:
            for rg_idx in range(rank, num_row_groups, world_size):
                docs += row_group_docs(source, file_idx, rg_idx)
    return docs


def row_group_order(docs):
    """The sequence of row groups of a document stream that reads whole row groups."""
    assert len(docs) % ROWS_PER_ROW_GROUP == 0
    order = []
    for i in range(0, len(docs), ROWS_PER_ROW_GROUP):
        group = docs[i : i + ROWS_PER_ROW_GROUP]
        assert len({row_group_of(doc) for doc in group}) == 1, f"not a whole row group: {group}"
        order.append(row_group_of(group[0]))
    return order


def single_rank_epochs(seed, num_epochs, source="alpha"):
    """The row-group order of each epoch with one rank."""
    docs, _ = read_docs(num_epochs * NUM_DOCS, seed, source)
    order = row_group_order(docs)
    return [order[e * NUM_ROW_GROUPS : (e + 1) * NUM_ROW_GROUPS] for e in range(num_epochs)]


# -----------------------------------------------------------------------------
# Data order


@pytest.mark.parametrize("world_size", [1, 2])
def test_starter_seed_reads_files_and_row_groups_in_starter_order(
    base_dir, monkeypatch, world_size
):
    for rank in range(world_size):
        simulate_rank(monkeypatch, rank, world_size)
        expected = 2 * starter_epoch("alpha", rank, world_size)
        docs, _ = read_docs(len(expected), seed=42)
        assert docs == expected


def test_other_seeds_change_the_order_and_the_same_seed_repeats_it(base_dir):
    first = single_rank_epochs(seed=1, num_epochs=1)
    assert single_rank_epochs(seed=1, num_epochs=1) == first
    assert single_rank_epochs(seed=2, num_epochs=1) != first
    assert row_group_order(starter_epoch("alpha", 0, 1)) != first[0]


def test_seeded_order_depends_on_the_source_name(base_dir):
    # alpha and beta have the same files and row groups
    assert single_rank_epochs(1, 1, "alpha") != single_rank_epochs(1, 1, "beta")


def test_seeded_epoch_visits_every_row_group_once_in_a_new_order(base_dir):
    all_row_groups = sorted({row_group_of(doc) for doc in starter_epoch("alpha", 0, 1)})
    epochs = single_rank_epochs(seed=7, num_epochs=2)
    for epoch in epochs:
        assert sorted(epoch) == all_row_groups
    assert epochs[0] != epochs[1]


def test_ranks_stride_over_the_same_permutation(base_dir, monkeypatch):
    # The stride runs over the 8 row groups of the source, so the 1-row-group file is read whole
    world_size = 2
    epochs = single_rank_epochs(seed=7, num_epochs=2)
    per_rank = {}
    for rank in range(world_size):
        simulate_rank(monkeypatch, rank, world_size)
        expected = [epoch[rank::world_size] for epoch in epochs]
        num_docs = sum(len(part) for part in expected) * ROWS_PER_ROW_GROUP
        docs, _ = read_docs(num_docs, seed=7)
        assert row_group_order(docs) == expected[0] + expected[1]
        per_rank[rank] = set(expected[0])
    # Disjoint row groups whose union is the whole source
    assert not per_rank[0] & per_rank[1]
    assert sorted(per_rank[0] | per_rank[1]) == sorted(epochs[0])


@pytest.mark.parametrize("seed", [42, 7])
def test_source_smaller_than_the_ranks_shards_its_rows(tmp_path, monkeypatch, seed):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    write_source("tiny", files=[1])
    docs = {}
    for rank in range(2):
        simulate_rank(monkeypatch, rank, 2)
        docs[rank], _ = read_docs(2, seed, source="tiny")
    rows = row_group_docs("tiny", 0, 0)
    assert docs[0] == [rows[0], rows[2]]
    assert docs[1] == [rows[1], rows[1]]  # rank 1 has a single row: it is read again every epoch


def expected_after_resume(epochs, rank, world_size, cut_state):
    """
    The (epoch, row group) pairs a rank reads after resuming from rank 0's saved state: the same
    permutations, from the stride after the one of rank 0's last row group.
    """
    cut = (cut_state["epoch"], cut_state["position"] // world_size)
    row_groups = []
    for epoch_idx, epoch in enumerate(epochs):
        for position in range(rank, len(epoch), world_size):
            if (epoch_idx + 1, position // world_size) > cut:
                row_groups.append((epoch_idx + 1, epoch[position]))
    return row_groups


@pytest.mark.parametrize("world_size", [1, 2])
def test_resume_continues_the_same_order_without_repeating(base_dir, monkeypatch, world_size):
    # The resume granularity is a row group: the rest of the row group being read when the
    # checkpoint was saved is skipped, as in the starter's order
    epochs = single_rank_epochs(seed=7, num_epochs=3)
    simulate_rank(monkeypatch, 0, world_size)
    _, rank0_states = read_docs(2 * NUM_DOCS // world_size, seed=7)
    # Cut after every batch of the first two epochs, including the epoch boundary
    for cut, state_dict in enumerate(rank0_states):
        cut_state = state_dict["sources"]["alpha"]
        for rank in range(world_size):
            simulate_rank(monkeypatch, rank, world_size)
            expected = expected_after_resume(epochs, rank, world_size, cut_state)[:4]
            num_docs = len(expected) * ROWS_PER_ROW_GROUP
            resumed, _ = read_docs(num_docs, seed=7, resume_state_dict=state_dict)
            assert row_group_order(resumed) == [row_group for _, row_group in expected]
            # Nothing read before the cut is read again in the rest of the first epoch
            if cut_state["epoch"] == 1:
                before_cut, _ = read_docs((cut + 1) * B, seed=7)
                rest_of_epoch = sum(epoch == 1 for epoch, _ in expected) * ROWS_PER_ROW_GROUP
                assert not set(resumed[:rest_of_epoch]) & set(before_cut)


def test_validation_split_keeps_the_starter_order_for_every_seed(base_dir):
    write_source("alpha", files=[2, 2], split="val")
    expected = starter_epoch("alpha", 0, 1, files=[2, 2])
    for seed in (42, 7):
        tokenizer = StubTokenizer()
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, B, T, "val", [("alpha", 1.0)], device="cpu", buffer_size=1, seed=seed
        )
        docs = []
        for _ in range(len(expected) // B):
            docs += [tokenizer.docs[int(doc_id)] for doc_id in next(loader)[0][:, 1]]
        assert docs == expected


# -----------------------------------------------------------------------------
# Initial weights


def initial_weights(seed):
    """Weights of a depth-2 model initialized as scripts/base_train.py does (None = the starter)."""
    compute_init("cpu")
    if seed is not None:
        torch.manual_seed(seed)
    config = GPTConfig(
        sequence_len=16,
        vocab_size=64,
        n_layer=2,
        n_head=1,
        n_kv_head=1,
        n_embd=32,
        window_pattern="L",
    )
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


def same_weights(a, b):
    """Whether two state dicts have the same names and equal tensors."""
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def test_starter_seed_gives_the_starter_initial_weights():
    assert same_weights(initial_weights(42), initial_weights(None))


def test_seed_sets_the_initial_weights():
    assert same_weights(initial_weights(1), initial_weights(1))
    assert not same_weights(initial_weights(1), initial_weights(2))
    assert not same_weights(initial_weights(1), initial_weights(None))
