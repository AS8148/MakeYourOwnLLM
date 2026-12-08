"""
Distributed dataloaders for pretraining on a *mixture* of data sources.

Mixture sampling:
   - Each source (see nanochat/dataset.py) is streamed independently, sharded across DDP ranks.
   - Whenever the document buffer needs refilling, we pull the next batch of documents from
     the source that is most behind its target share of tokens. This deterministically keeps
     the token proportions of the stream at the mixture weights (measured before packing).
   - When a source is exhausted it restarts from the beginning (epoch += 1 for that source).
     Watch the per-source epoch counters in the training logs to see how often you repeat data!

Data order (--seed of scripts/base_train.py, train split only):
   - With the starter's seed (42, the default), every source is read file by file, row group by
     row group.
   - With any other seed, every epoch of a source visits its (file, row group) pairs in a
     permutation that depends only on (seed, source name, epoch), so runs with different seeds see
     the same data in different orders. The validation split always uses the starter's order.

Mixture schedule (--final-mixture of scripts/base_train.py, train split only; without it, a single
mixture, as in the starter):
   - From a given micro-batch on, the sources are balanced towards a second mixture, which may
     contain other sources. "Most behind its target share" then counts only the tokens fetched
     since the switch, so the final phase gets the final weights whatever the first phase fetched.
   - The switch changes which source is fetched next, from the first row of that micro-batch.
     Rows after it first drain the entries already in the buffer (fetched under the first
     mixture).
   - With "split" (below), delivery is balanced too, from the switch on, on the tokens delivered
     since the switch, so the delivered shares follow the final mixture within a few dozen rows.
   - With "crop", the delivered tokens change over within the content of the buffer, which fills
     up with documents longer than a row.

BOS-aligned bestfit packing (nanochat's; --long-documents crop, the default):
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, cuts the shortest document to fill exactly
   - 100% utilization (no padding)
   - The rest of a cut document is discarded. A document longer than a row never fits, so it
     waits in the buffer until it is the shortest entry, and then most of it is lost: sources of
     long documents (code) deliver fewer tokens than their weight.

Long documents in pieces (--long-documents split of scripts/base_train.py, train split only):
   - Every fetched token is delivered once, and every source at its weight over every few dozen
     rows.
   - When fetched, a document longer than a row is cut into consecutive pieces of one row
     (T + 1 tokens) and a last, shorter piece. The pieces enter the buffer in document order, so
     every entry fits a row.
   - Every pick balances what is delivered. Among the sources with an entry that fits the space
     left in the row, it takes the one most behind its target share of delivered tokens, and that
     source's largest entry that fits, oldest first among equals.
   - "Most behind" is the deficit of the fetch balance, on delivered tokens. After a switch, it is
     measured against the final mixture, on the tokens delivered since the switch.
   - A source with nothing that fits is skipped, so no space is left empty.
   - A refill brings tokenizer_batch_size documents of one source, possibly hundreds of pieces, so
     the buffer can hold too little of the others. So before every pick, the loader also fetches
     until the source most behind its delivered share has an entry.
   - What it fetches is still chosen by the fetch balance: that source, having nothing buffered,
     is behind on fetched tokens too.
   - When nothing fits, the shortest entry is cut and its rest goes back to the buffer.
   - Only the first piece of a document keeps its BOS, because BOS marks the start of a real
     document. So a row may start with a continuation piece, and a piece may follow another
     document in a row without a BOS between them.
   - Order: the tokens of a piece stay in order, and the full-row pieces of a document that are
     delivered whole (as one row each) come out in document order. The last piece, and the parts
     of an entry cut at the end of a row, may come earlier or later.
   - Each pick scans the buffer once, as nanochat's best-fit does.

Buffer and loader state:
   - buffer_size counts buffer entries (documents, or pieces with "split"). A refill can add more
     entries than buffer_size (a long document adds many pieces). The buffer is refilled when it
     is below buffer_size, and with "split" also before a pick, as said above.
   - The loader state counts, per source, the tokens fetched (what the mixture balances) and the
     tokens delivered into rows (what the model trains on); see token_shares.
"""

import random

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files

# The seed that keeps the starter's data order (42 is also the seed compute_init gives torch), so
# that the default --seed of base_train reproduces the baseline's batches
STARTER_SEED = 42
# What packing does with the rest of a document cut to fill a row (the first is the starter's)
LONG_DOCUMENT_MODES = ("crop", "split")

# -----------------------------------------------------------------------------
# Reading the sources

def _source_batches(name, split, resume_state, tokenizer_batch_size):
    """
    Infinite iterator over document batches of a single source.
    Each yield is (text_batch, state) where state = {pq_idx, rg_idx, epoch} allows approximate resumption.
    Row groups are strided across DDP ranks. If a file has fewer row groups than ranks,
    every rank reads every row group and keeps a rank-strided subset of its rows instead.
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    parquet_paths = list_parquet_files(name, split)
    assert len(parquet_paths) != 0, f"No {split} parquet files found for data source '{name}'"

    resume_pq_idx = resume_state["pq_idx"] if resume_state is not None else 0
    resume_rg_idx = resume_state["rg_idx"] if resume_state is not None else None
    epoch = resume_state.get("epoch", 1) if resume_state is not None else 1
    first_pass = True

    while True:  # iterate infinitely (multi-epoch)
        pq_idx = resume_pq_idx if first_pass else 0
        while pq_idx < len(parquet_paths):
            pf = pq.ParquetFile(parquet_paths[pq_idx])
            row_sharding = pf.num_row_groups < ddp_world_size # small file: shard rows instead of row groups
            rg_start, rg_step = (0, 1) if row_sharding else (ddp_rank, ddp_world_size)
            rg_idx = rg_start
            # Start from the resume point if resuming on the same file (the saved state is the one of rank 0)
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // rg_step
                rg_idx = (base_idx + 1) * rg_step + rg_start # advance by one so we don't repeat data after resuming
                resume_rg_idx = None # only do this once
            while rg_idx < pf.num_row_groups:
                batch = pf.read_row_group(rg_idx).column('text').to_pylist()
                if row_sharding:
                    batch = batch[ddp_rank::ddp_world_size]
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size], {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}
                rg_idx += rg_step
            pq_idx += 1
        first_pass = False
        epoch += 1


def _shuffled_source_batches(name, split, resume_state, tokenizer_batch_size, seed):
    """
    Infinite iterator over document batches of a single source, in a seeded order of its row groups.
    Every epoch shuffles the list of all (file, row group) pairs of the source with a seed made of
    (seed, source name, epoch). All DDP ranks compute the same list and stride over it, so they
    read disjoint row groups. Each yield is (text_batch, state) where
    state = {position, pq_idx, rg_idx, epoch} and position is the index in the shuffled list,
    which is what resumption uses (at the granularity of a row group, as in _source_batches).
    If the whole source has fewer row groups than ranks, every rank reads every row group and keeps
    a rank-strided subset of its rows instead.
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    parquet_paths = list_parquet_files(name, split)
    assert len(parquet_paths) != 0, f"No {split} parquet files found for data source '{name}'"
    parquet_files = [pq.ParquetFile(path) for path in parquet_paths]
    row_groups = [
        (pq_idx, rg_idx)
        for pq_idx, pf in enumerate(parquet_files)
        for rg_idx in range(pf.num_row_groups)
    ]
    # The stride runs over the row groups of the whole source, so a small file needs no row
    # sharding: only a source with fewer row groups than ranks does
    row_sharding = len(row_groups) < ddp_world_size
    start, step = (0, 1) if row_sharding else (ddp_rank, ddp_world_size)

    if resume_state is None:
        position, epoch = start, 1
    else:
        assert "position" in resume_state, (
            f"The resume state of source '{name}' has no 'position': the checkpoint was "
            f"trained in the starter's order. Resume it with --seed {STARTER_SEED}.")
        # The saved state is the one of rank 0: every rank continues at the stride after it,
        # as _source_batches does, so no row group is read twice
        position = (resume_state["position"] // step + 1) * step + start
        epoch = resume_state["epoch"]

    while True:  # iterate infinitely (multi-epoch)
        order = list(row_groups)
        # random.Random hashes a string seed with SHA-512: same order in every process and rank
        random.Random(f"{seed}:{name}:{epoch}").shuffle(order)
        while position < len(order):
            pq_idx, rg_idx = order[position]
            batch = parquet_files[pq_idx].read_row_group(rg_idx).column("text").to_pylist()
            if row_sharding:
                batch = batch[ddp_rank::ddp_world_size]
            state = {"position": position, "pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}
            for i in range(0, len(batch), tokenizer_batch_size):
                yield batch[i:i+tokenizer_batch_size], state
            position += step
        position = start
        epoch += 1


def _source_iterators(split, source_names, resume_sources, tokenizer_batch_size, seed):
    """
    The document-batch iterator and the current state of every source, in the starter's order,
    or in the seeded order for the "train" split with a seed other than STARTER_SEED.
    """
    if split == "train" and seed != STARTER_SEED:
        iterators = {
            name: _shuffled_source_batches(
                name, split, resume_sources.get(name), tokenizer_batch_size, seed)
            for name in source_names
        }
        # position -1 = nothing read yet, so a resume starts at the first row group of the list
        initial_state = {"position": -1, "epoch": 1}
    else:
        iterators = {
            name: _source_batches(name, split, resume_sources.get(name), tokenizer_batch_size)
            for name in source_names
        }
        initial_state = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}
    source_states = {name: dict(resume_sources.get(name, initial_state)) for name in source_names}
    return iterators, source_states

# -----------------------------------------------------------------------------
# Packing documents of a mixture into rows

class _MixturePacker:
    """
    The document buffer of the loader and the per-source token counts that balance the mixture.
    Refills fetch from the source most behind its target share of fetched tokens; fill_row packs
    the buffer into a row by best fit, with "crop" or "split" (see the module docstring).
    Counts per source: tokens fetched (source_tokens), tokens delivered into rows
    (delivered_tokens), and both counts at the switch to the final mixture once it has happened.
    """

    def __init__(self, tokenizer, tokenizer_threads, row_capacity, buffer_size, long_documents,
                 mixture, final_mixture, iterators, source_states, resume_state_dict):
        """An empty buffer; the counts start at zero, or at those of resume_state_dict."""
        self.tokenizer = tokenizer
        self.tokenizer_threads = tokenizer_threads
        self.bos_token = tokenizer.get_bos_token_id()
        self.row_capacity = row_capacity
        self.buffer_size = buffer_size
        self.long_documents = long_documents
        self.mixture = mixture
        self.final_mixture = final_mixture
        self.iterators = iterators
        self.source_states = source_states
        self.source_names = list(iterators)
        self.source_tokens = {name: 0 for name in self.source_names}
        self.delivered_tokens = {name: 0 for name in self.source_names}
        # Tokens fetched and delivered per source when the final mixture took over (None before)
        self.final_mixture_start_tokens = None
        self.final_mixture_start_delivered = None
        if resume_state_dict is not None:
            fetched = resume_state_dict["tokens"]
            self.source_tokens.update({k: v for k, v in fetched.items() if k in self.source_tokens})
            delivered = resume_state_dict.get("delivered_tokens", {})
            self.delivered_tokens.update(
                {k: v for k, v in delivered.items() if k in self.delivered_tokens})
            self.final_mixture_start_tokens = resume_state_dict.get("final_mixture_start_tokens")
            self.final_mixture_start_delivered = resume_state_dict.get(
                "final_mixture_start_delivered_tokens")
        self.doc_buffer = []
        self.buffer_sources = [] # the source of each document of doc_buffer

    def switch_to_final_mixture(self):
        """
        Balance towards the final mixture, on the tokens counted since the switch. The loader calls
        it before every micro-batch from the switch on; the counts at the switch are recorded once
        (a loader resumed after the switch has them from its state).
        """
        if self.final_mixture_start_tokens is None:
            self.final_mixture_start_tokens = dict(self.source_tokens)
            self.final_mixture_start_delivered = dict(self.delivered_tokens)

    def balance_targets(self, counts, counts_at_switch):
        """
        The mixture and the token counts that "most behind its target share" uses: the first
        mixture on all counts, or after the switch the final mixture on the counts since the switch.
        """
        if self.final_mixture_start_tokens is None:
            return self.mixture, counts
        since_switch = {name: n - counts_at_switch.get(name, 0) for name, n in counts.items()}
        return self.final_mixture, since_switch

    def refill_buffer(self):
        """Add the next document batch of one source to the buffer (with "split", as pieces)."""
        # pick the source that is most behind its target share of fetched tokens
        active_mixture, counts = self.balance_targets(
            self.source_tokens, self.final_mixture_start_tokens)
        total_tokens = sum(counts[name] for name, _ in active_mixture)
        name = max(active_mixture, key=lambda nw: nw[1] * (total_tokens + 1) - counts[nw[0]])[0]
        doc_batch, self.source_states[name] = next(self.iterators[name])
        token_lists = self.tokenizer.encode(
            doc_batch, prepend=self.bos_token, num_threads=self.tokenizer_threads)
        for tokens in token_lists:
            if self.long_documents == "split":
                # Pieces of at most one row: an empty row takes a whole piece, so long documents
                # do not wait in the buffer until they are its shortest entry
                row_capacity = self.row_capacity
                pieces = [tokens[i:i + row_capacity] for i in range(0, len(tokens), row_capacity)]
            else:
                pieces = [tokens]
            for piece in pieces:
                self.doc_buffer.append(piece)
                self.buffer_sources.append(name)
            self.source_tokens[name] += len(tokens)

    def delivered_deficits(self):
        """
        How far each source is behind its target share of delivered tokens (the deficit of the
        fetch balance, on delivered tokens), the active mixture's sources first. A source outside
        the active mixture (left in the buffer by the first one) has weight 0.
        """
        active_mixture, counts = self.balance_targets(
            self.delivered_tokens, self.final_mixture_start_delivered)
        weights = dict(active_mixture)
        total_tokens = sum(counts[name] for name in weights)
        names = list(weights) + [name for name in self.source_names if name not in weights]
        return {name: weights.get(name, 0.0) * (total_tokens + 1) - counts[name] for name in names}

    def largest_fitting_entry(self, remaining):
        """Index of the largest entry that fits in `remaining` tokens, or -1 (nanochat's pick)."""
        best_idx = -1
        best_len = 0
        for i, doc in enumerate(self.doc_buffer):
            doc_len = len(doc)
            if doc_len <= remaining and doc_len > best_len:
                best_idx = i
                best_len = doc_len
        return best_idx

    def balanced_fitting_entry(self, remaining, deficits):
        """
        Index of the entry that "split" places in `remaining` free tokens of a row, or -1 if none
        fits: among the sources with an entry that fits, the one most behind its target share of
        delivered tokens, and its largest entry that fits (oldest first among equals).
        """
        buffer_sources = self.buffer_sources # a local name: this loop runs over the whole buffer
        largest = {} # source -> (length, index) of its largest entry that fits
        for i, doc in enumerate(self.doc_buffer):
            doc_len = len(doc)
            if doc_len <= remaining:
                name = buffer_sources[i]
                if doc_len > largest.get(name, (0, -1))[0]:
                    largest[name] = (doc_len, i)
        if not largest:
            return -1
        name = max(largest, key=lambda name: deficits[name])
        return largest[name][1]

    def fill_row(self, row):
        """Fill a row (a tensor of row_capacity tokens) from the buffer, refilling it as needed."""
        pos = 0
        while pos < self.row_capacity:
            # Ensure buffer has documents
            while len(self.doc_buffer) < self.buffer_size:
                self.refill_buffer()

            remaining = self.row_capacity - pos

            if self.long_documents == "split":
                # The buffer can be full of one source (a refill of long documents is many
                # pieces): fetch until the source most behind its delivered share has entries,
                # otherwise the others would fill rows in bursts. The fetch balance still
                # chooses what is fetched; the source most behind on delivered tokens is also
                # behind on fetched ones, since it has nothing left in the buffer
                deficits = self.delivered_deficits()
                while max(deficits, key=deficits.get) not in self.buffer_sources:
                    self.refill_buffer()
                best_idx = self.balanced_fitting_entry(remaining, deficits)
            else:
                # Find largest doc that fits entirely
                best_idx = self.largest_fitting_entry(remaining)

            if best_idx >= 0:
                doc = self.doc_buffer.pop(best_idx)
                doc_len = len(doc)
                row[pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                pos += doc_len
                self.delivered_tokens[self.buffer_sources.pop(best_idx)] += doc_len
            else:
                # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                shortest_idx = min(
                    range(len(self.doc_buffer)), key=lambda i: len(self.doc_buffer[i]))
                doc = self.doc_buffer.pop(shortest_idx)
                row[pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                pos += remaining
                name = self.buffer_sources.pop(shortest_idx)
                self.delivered_tokens[name] += remaining
                if self.long_documents == "split":
                    # The rest is packed later like any document, without a BOS of its own
                    self.doc_buffer.append(doc[remaining:])
                    self.buffer_sources.append(name)

    def state_dict(self, batch_index):
        """The loader state after micro-batch batch_index, which resume_state_dict takes back."""
        return {
            "sources": {name: dict(s) for name, s in self.source_states.items()},
            "tokens": dict(self.source_tokens), # fetched: what the mixture balances
            "delivered_tokens": dict(self.delivered_tokens), # placed into rows: what the model sees
            "batch_index": batch_index,
            "final_mixture_start_tokens": self.final_mixture_start_tokens,
            "final_mixture_start_delivered_tokens": self.final_mixture_start_delivered,
        }

# -----------------------------------------------------------------------------
# The loader

def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split, mixture,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, seed=STARTER_SEED,
    long_documents="crop", final_mixture=None, final_mixture_start_batch=None,
):
    """
    BOS-aligned dataloader with Best-Fit Cropping over a mixture of sources.

    mixture: list of (source_name, weight) with weights summing to 1 (see dataset.load_mixture).
    For the "val" split, sources without validation files are skipped (and weights renormalized).
    seed: order of the row groups of the "train" split (STARTER_SEED = the starter's order).
    long_documents: "crop" (the starter's) or "split", see the module docstring.
    final_mixture, final_mixture_start_batch: the mixture schedule of the module docstring; the
    switch happens at the micro-batch of index final_mixture_start_batch (counted per rank from
    the start of the run, resumes included). None = a single mixture.
    The validation split ignores long_documents and the schedule, so that validation bpb stays
    comparable with the starter's.

    Algorithm for each row (_MixturePacker.fill_row):
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    Yields (inputs, targets, state_dict); state_dict can be passed back as resume_state_dict.
    state_dict["batch_index"] is the index of the yielded micro-batch, and a loader resumed from
    a state yields its first micro-batch with that same index: base_train saves the state of a
    micro-batch it has prefetched but not trained on, and the resumed run trains on a new one.
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    assert long_documents in LONG_DOCUMENT_MODES, f"long_documents: one of {LONG_DOCUMENT_MODES}"
    assert (final_mixture is None) == (final_mixture_start_batch is None), (
        "final_mixture and final_mixture_start_batch go together")
    if split == "val":
        mixture = [(name, w) for name, w in mixture if list_parquet_files(name, "val")]
        assert mixture, "None of the sources in the mixture has validation files"
        total = sum(w for _, w in mixture)
        mixture = [(name, w / total) for name, w in mixture]
        long_documents, final_mixture = "crop", None

    row_capacity = T + 1
    # Every source of both mixtures has an iterator from the start; a generator reads nothing
    # until it is first asked for documents, so a source of the final mixture only is read only
    # after the switch
    source_names = list(dict.fromkeys(name for name, _ in mixture + (final_mixture or [])))
    resume_sources = resume_state_dict["sources"] if resume_state_dict is not None else {}
    iterators, source_states = _source_iterators(
        split, source_names, resume_sources, tokenizer_batch_size, seed)
    packer = _MixturePacker(
        tokenizer, tokenizer_threads, row_capacity, buffer_size, long_documents,
        mixture, final_mixture, iterators, source_states, resume_state_dict)
    batch_index = resume_state_dict.get("batch_index", 0) if resume_state_dict is not None else 0

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = device == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # for building rows without creating Python lists
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        if final_mixture is not None and batch_index >= final_mixture_start_batch:
            packer.switch_to_final_mixture()
        for row_idx in range(B):
            packer.fill_row(row_buffer[row_idx])

        # Copy to pinned CPU buffer, then single HtoD transfer
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])

        state_dict = packer.state_dict(batch_index)

        # Single HtoD copy into persistent GPU buffer and yield
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state_dict
        batch_index += 1

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets

# -----------------------------------------------------------------------------
# Token counts of a loader state

def token_counts(state_dict, since=None):
    """
    Tokens fetched and delivered per source, {"fetched": {...}, "delivered": {...}}, from the start
    of the run (since=None) or from an earlier state of the same loader to state_dict. The counts
    are those of one rank: the ranks read different rows of the same sources.
    """
    counts = {}
    for kind, key in (("fetched", "tokens"), ("delivered", "delivered_tokens")):
        before = since[key] if since is not None else {}
        counts[kind] = {name: n - before.get(name, 0) for name, n in state_dict[key].items()}
    return counts


def token_shares(state_dict, since=None):
    """The counts of token_counts as shares of their total, per kind."""
    shares = {}
    for kind, counts in token_counts(state_dict, since).items():
        total = sum(counts.values())
        shares[kind] = {name: n / total if total > 0 else 0.0 for name, n in counts.items()}
    return shares
