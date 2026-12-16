"""
Distributed dataloaders for pretraining on a *mixture* of data sources.

Mixture sampling:
   - Each source (see nanochat/dataset.py) is streamed independently, sharded across DDP ranks.
   - Whenever the document buffer needs refilling, we pull the next batch of documents from
     the source that is most behind its target share of tokens. This deterministically keeps
     the token proportions of the stream at the mixture weights (measured before packing).
   - When a source is exhausted it restarts from the beginning (epoch += 1 for that source).
     Watch the per-source epoch counters in the training logs to see how often you repeat data!

BOS-aligned bestfit packing (unchanged from nanochat):
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding)

The opt-in lossless training loader instead streams all next-token pairs, one
source per row, and balances sources using the targets it actually produces.

Both training loaders can shuffle files and row groups with a data seed before sharding them
across ranks, and can switch to a final mixture at a given micro-batch. Used by
scripts/base_train.py (--lossless-packing, --data-seed, --final-mixture).
"""

import json
from hashlib import sha256
from os.path import basename
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat._packing import LengthBuckets
from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files


def _source_batches(name, split, resume_state, tokenizer_batch_size, *, parquet_paths=None):
    """
    Infinite iterator over document batches of a single source.
    Each yield is (text_batch, state) where state = {pq_idx, rg_idx, epoch} allows approximate resumption.
    Row groups are strided across DDP ranks. If a file has fewer row groups than ranks,
    every rank reads every row group and keeps a rank-strided subset of its rows instead.
    """
    _ddp, ddp_rank, _ddp_local_rank, ddp_world_size = get_dist_info()
    if parquet_paths is None:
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


def ordered_data_identity(source_paths, tokenizer_path, *, resume_state_dict=None):
    """Bind a training cursor to tokenizer bytes and the ordered Parquet layout.

    Hash footers' row counts, not document payloads: the caller checks the documents
    themselves through the source manifests' fingerprints.
    """
    from nanochat.datapipe import sha256_file

    saved = resume_state_dict.get("identity") if resume_state_dict is not None else None
    if resume_state_dict is not None and saved is None:
        raise ValueError("Ordered PT resume requires a saved tokenizer and Parquet layout identity")

    tokenizer_sha256 = sha256_file(tokenizer_path)
    if saved is not None and saved["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("Ordered PT resume requires the checkpoint's tokenizer.pkl bytes")

    layout = sha256()
    for name, paths in source_paths.items():
        for path in paths:
            metadata = pq.read_metadata(path)
            rows = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
            layout.update(json.dumps((name, basename(path), rows), separators=(",", ":")).encode())
            layout.update(b"\n")
    parquet_layout_sha256 = layout.hexdigest()
    if saved is not None and saved["parquet_layout_sha256"] != parquet_layout_sha256:
        raise ValueError(
            "Ordered PT resume requires the checkpoint's exact training Parquet layout")
    return {"tokenizer_sha256": tokenizer_sha256, "parquet_layout_sha256": parquet_layout_sha256}


def _ordered_indices(size, data_seed, *key):
    """Return range(size), shuffled with the seed (data_seed, *key) unless data_seed is None."""
    if data_seed is None:
        return range(size)
    order = list(range(size))
    Random(repr((data_seed, *key))).shuffle(order)
    return order


def _row_group_texts(pf, group, start, stride, batch_size):
    """Yield (offset, texts) for the rows start, start + stride, ... of one row group."""
    column = pf.read_row_group(group, columns=["text"]).column("text")
    if stride != 1:
        column = column.take(pa.array(range(start, len(column), stride), type=pa.int64()))
    elif start:
        column = column.slice(start)
    for idx in range(0, len(column), batch_size):
        yield idx, column.slice(idx, batch_size).to_pylist()


def _file_text_batches(pf, groups, file_cursor, row_phase, file_resume, rank, world_size,
                       batch_size):
    """Yield this rank's text batches of one open file; return (row phase after it, yielded)."""
    shard_rows = len(groups) < world_size
    group_start = file_resume["rg_idx"] if file_resume else 0
    yielded = False
    for rg_idx in range(group_start, len(groups)):
        if not shard_rows and (file_cursor["group_phase"] + rg_idx) % world_size != rank:
            continue
        group = groups[rg_idx]
        size = pf.metadata.row_group(group).num_rows
        phase = row_phase
        first, stride = 0, 1
        if shard_rows:
            # Carry the phase across small groups/files, so even a
            # source made of single-row files is split among all ranks.
            first, stride = (rank - phase) % world_size, world_size
            row_phase = (phase + size) % world_size
        row_start = file_resume["row"] if rg_idx == group_start and file_resume else 0
        start = first + row_start * stride
        if start >= size:
            continue
        for idx, texts in _row_group_texts(pf, group, start, stride, batch_size):
            yielded = True
            yield texts, {
                "pq_idx": file_cursor["pq_idx"], "rg_idx": rg_idx, "epoch": file_cursor["epoch"],
                "group_phase": file_cursor["group_phase"], "row_phase": phase,
                "row": row_start + idx,
            }
    return row_phase, yielded


def _ordered_text_batches(name, paths, rank, world_size, data_seed, batch_size, resume):
    """Yield text batches and their starting cursors in the rank's document stream."""
    if not paths:
        raise ValueError(f"No train parquet files found for data source '{name}'")
    epoch = resume["epoch"] if resume else 1
    while True:
        file_start = resume["pq_idx"] if resume else 0
        group_phase = resume["group_phase"] if resume else 0
        row_phase = resume["row_phase"] if resume else 0
        yielded = False
        files = _ordered_indices(len(paths), data_seed, name, epoch, "files")
        for pq_idx in range(file_start, len(files)):
            file_idx = files[pq_idx]
            file_cursor = {"pq_idx": pq_idx, "epoch": epoch, "group_phase": group_phase}
            file_resume = resume if pq_idx == file_start else None
            with pq.ParquetFile(paths[file_idx]) as pf:
                groups = _ordered_indices(
                    pf.num_row_groups, data_seed, name, epoch, "groups", file_idx)
                row_phase, file_yielded = yield from _file_text_batches(
                    pf, groups, file_cursor, row_phase, file_resume, rank, world_size, batch_size)
            yielded = yielded or file_yielded
            if len(groups) >= world_size:
                # A short final stride in this file changes the starting
                # rank of the next group-sharded file, even on resume.
                group_phase = (group_phase + len(groups)) % world_size
        if not yielded and resume is None:
            raise ValueError(f"Train source '{name}' has no documents on rank {rank}/{world_size}")
        resume = None
        epoch += 1


def _seeded_bestfit_batches(name, paths, rank, world_size, seed, batch_size, resume):
    """Yield the seeded text batches with the cursor of their next row, where best-fit resumes."""
    batches = _ordered_text_batches(name, paths, rank, world_size, seed, batch_size, resume)
    for texts, cursor in batches:
        yield texts, dict(cursor, row=cursor["row"] + len(texts))


def _device_batches(B, T, device, pack_rows):
    """Yield (inputs, targets, state) for the rows pack_rows writes into a (B, T + 1) buffer."""
    # Pre-allocate contiguous input/target views for a single HtoD transfer.
    device = torch.device(device)
    use_cuda = device.type == "cuda"
    row_buffer = torch.empty((B, T + 1), dtype=torch.long)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
    copy_finished = torch.cuda.Event() if use_cuda else None
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        state = pack_rows(row_buffer)
        # Packing can overlap the previous copy, but staging cannot overwrite
        # the persistent pinned buffer until the device has read it.
        if copy_finished is not None:
            copy_finished.synchronize()
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        if copy_finished is not None:
            copy_finished.record(torch.cuda.current_stream(device))
        yield inputs, targets, state


def _check_final_mixture(final_mixture, final_mixture_start_batch):
    """Check that a final mixture comes with a valid micro-batch at which it starts."""
    if (final_mixture is None) != (final_mixture_start_batch is None):
        raise ValueError("final_mixture and final_mixture_start_batch must be provided together")
    if final_mixture is not None:
        if not final_mixture:
            raise ValueError("final_mixture must be non-empty")
        if (
            isinstance(final_mixture_start_batch, bool)
            or not isinstance(final_mixture_start_batch, int)
            or final_mixture_start_batch < 0
        ):
            raise ValueError("final_mixture_start_batch must be a nonnegative integer")


class _SourceTokenStream:
    """Stream BOS-delimited docs. Only the first BOS per rank/source is input-only.

    Later document/epoch BOS tokens are targets like any other token. A row
    continuation reuses only the previous target as context, never as a target.
    """

    def __init__(self, tokenizer, threads, batches, resume):
        self.tokenizer = tokenizer
        self.threads = threads
        self.bos = tokenizer.get_bos_token_id()
        self.batches = batches
        self.cursor = resume["cursor"] if resume else None
        self.offset = resume["offset"] if resume else 0
        self.previous = resume["previous"] if resume else None
        self.docs = ()
        self.doc = 0

    def fill(self, row):
        """Write the next len(row) tokens of the stream into row, continuing the cut document."""
        pos = 0
        if self.previous is not None:
            row[0] = self.previous
            pos = 1
        while pos < len(row):
            if self.doc == len(self.docs):
                texts, self.cursor = next(self.batches)
                self.docs = self.tokenizer.encode(texts, prepend=self.bos, num_threads=self.threads)
                self.doc = 0
            tokens = self.docs[self.doc]
            size = min(len(tokens) - self.offset, len(row) - pos)
            end = self.offset + size
            piece = tokens if size == len(tokens) else tokens[self.offset:end]
            row[pos:pos + size] = torch.tensor(piece, dtype=torch.long)
            pos += size
            if end == len(tokens):
                self.doc += 1
                self.offset = 0
            else:
                self.offset = end
        self.previous = int(row[-1])

    def state(self):
        """Return the cursor of the next unread document and the position inside it."""
        cursor = self.cursor
        if cursor is not None and self.doc:
            cursor = dict(cursor, row=cursor["row"] + self.doc)
        return {"cursor": cursor, "offset": self.offset, "previous": self.previous}


def tokenizing_distributed_data_loader_with_state_lossless(
    tokenizer, B, T, mixture, tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None, *, data_seed=None, source_paths=None,
    final_mixture=None, final_mixture_start_batch=None,
):
    """Yield training (inputs, targets, state after this batch), without cropping.

    Choose each row's source by its largest deficit in delivered targets. Count
    all T targets, including real document BOS targets; no padding or row BOS
    is inserted. A partial document resumes by row/token offset, not saved text
    or token buffers. Resume requires unchanged parquet layout and tokenizer.
    When final_mixture and final_mixture_start_batch are provided, switch to
    final_mixture once batch_index >= final_mixture_start_batch and balance
    deficits on targets delivered since the switch.
    """
    _check_final_mixture(final_mixture, final_mixture_start_batch)
    _, rank, _, world_size = get_dist_info()
    all_sources = list(dict.fromkeys(name for name, _ in [*mixture, *(final_mixture or ())]))
    resume_sources = resume_state_dict["sources"] if resume_state_dict is not None else {}
    target_tokens = {name: 0 for name in all_sources}
    if resume_state_dict is not None:
        target_tokens.update(resume_state_dict["target_tokens"])
    batch_index = (resume_state_dict.get("next_batch_index", 0)
                   if resume_state_dict is not None else 0)
    saved_phase2_start = (
        resume_state_dict.get("final_mixture_start_target_tokens")
        if resume_state_dict is not None else None
    )
    phase2_start_tokens = dict(saved_phase2_start) if saved_phase2_start is not None else None
    streams = {}
    for name in all_sources:
        paths = list_parquet_files(name, "train") if source_paths is None else source_paths[name]
        resume = resume_sources.get(name)
        batches = _ordered_text_batches(
            name, paths, rank, world_size, data_seed, tokenizer_batch_size,
            resume["cursor"] if resume else None,
        )
        streams[name] = _SourceTokenStream(tokenizer, tokenizer_threads, batches, resume)

    def pack_rows(rows):
        """Fill each row from the source with the largest deficit; return the loader state."""
        nonlocal batch_index, phase2_start_tokens
        if final_mixture is not None and batch_index >= final_mixture_start_batch:
            if phase2_start_tokens is None:
                phase2_start_tokens = target_tokens.copy()
            active_mixture = final_mixture
            phase2_total = sum(target_tokens[n] - phase2_start_tokens.get(n, 0)
                               for n in all_sources)
            for row in rows:
                phase2_total += T
                name, _ = max(
                    active_mixture,
                    key=lambda nw: nw[1] * phase2_total
                    - (target_tokens[nw[0]] - phase2_start_tokens.get(nw[0], 0)),
                )
                streams[name].fill(row)
                target_tokens[name] += T
        else:
            total = sum(target_tokens.values())
            for row in rows:
                total += T
                name, _ = max(mixture, key=lambda nw: nw[1] * total - target_tokens[nw[0]])
                streams[name].fill(row)
                target_tokens[name] += T
        batch_index += 1
        sources = {name: stream.state() for name, stream in streams.items()}
        wraps = {name: s["cursor"]["epoch"] - 1 if s["cursor"] is not None else 0
                 for name, s in sources.items()}
        state = {
            "sources": sources,
            "target_tokens": target_tokens.copy(),
            "wraps": wraps,
            "next_batch_index": batch_index,
        }
        if final_mixture is not None:
            state["final_mixture_start_target_tokens"] = (
                None if phase2_start_tokens is None else phase2_start_tokens.copy()
            )
        return state

    try:
        yield from _device_batches(B, T, device, pack_rows)
    finally:
        for stream in streams.values():
            stream.batches.close()


def summarize_lossless_packing(rank_states):
    """Sum targets and source wraps at the last consumed batch on each rank."""
    return {
        key: {name: sum(state[key][name] for state in rank_states) for name in rank_states[0][key]}
        for key in ("target_tokens", "wraps")
    }


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split, mixture,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, *, source_paths=None, data_seed=None,
    final_mixture=None, final_mixture_start_batch=None,
):
    """
    BOS-aligned dataloader with Best-Fit Cropping over a mixture of sources.

    mixture: list of (source_name, weight) with weights summing to 1 (see dataset.load_mixture).
    For the "val" split, sources without validation files are skipped (and weights renormalized),
    and final_mixture / final_mixture_start_batch are ignored.
    source_paths can pin the exact parquet files of each source.
    data_seed optionally shuffles train files and groups before DDP sharding.
    Best-fit resume is approximate (the unconsumed document buffer is not saved).

    Algorithm for each row:
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    Yields (inputs, targets, state_dict); state_dict can be passed back as resume_state_dict.
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    _check_final_mixture(final_mixture, final_mixture_start_batch)
    if data_seed is not None and split != "train":
        raise ValueError("data_seed is supported only for training")
    if split == "val":
        final_mixture = None
        final_mixture_start_batch = None
        mixture = [(name, w) for name, w in mixture
                   if (list_parquet_files(name, "val") if source_paths is None
                       else source_paths[name])]
        assert mixture, "None of the sources in the mixture has validation files"
        total = sum(w for _, w in mixture)
        mixture = [(name, w / total) for name, w in mixture]

    all_sources = list(dict.fromkeys(name for name, _ in [*mixture, *(final_mixture or ())]))
    row_capacity = T + 1
    resume_sources = resume_state_dict["sources"] if resume_state_dict is not None else {}
    if data_seed is not None:
        _, rank, _, world_size = get_dist_info()
        iterators = {
            name: _seeded_bestfit_batches(
                name,
                list_parquet_files(name, split) if source_paths is None else source_paths[name],
                rank, world_size, data_seed, tokenizer_batch_size, resume_sources.get(name),
            )
            for name in all_sources
        }
    elif source_paths is None:
        iterators = {name: _source_batches(name, split, resume_sources.get(name), tokenizer_batch_size)
                     for name in all_sources}
    else:
        iterators = {name: _source_batches(name, split, resume_sources.get(name),
                                           tokenizer_batch_size, parquet_paths=source_paths[name])
                     for name in all_sources}
    begin = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}
    if data_seed is not None:
        begin.update(group_phase=0, row_phase=0, row=0)
    source_states = {name: dict(resume_sources.get(name, begin)) for name in all_sources}
    source_tokens = {name: 0 for name in all_sources}
    if resume_state_dict is not None:
        source_tokens.update({k: v for k, v in resume_state_dict["tokens"].items() if k in source_tokens})
        # base_train saves the state of the last trained batch of a seeded run (resume at the
        # next batch) and the state of the prefetched batch otherwise (resume rebuilds it)
        batch_key = "next_batch_index" if data_seed is not None else "batch_index"
        batch_index = resume_state_dict.get(batch_key, 0)
        saved_start_tokens = resume_state_dict.get("final_mixture_start_tokens")
        final_mixture_start_tokens = (dict(saved_start_tokens)
                                      if saved_start_tokens is not None else None)
    else:
        batch_index = 0
        final_mixture_start_tokens = None
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = LengthBuckets()

    def refill_buffer(active_mixture, baseline_tokens):
        """Tokenize the next text batch of the source most behind its share into the buffer."""
        # pick the source that is most behind its target share of tokens
        if baseline_tokens is None:
            total_tokens = sum(source_tokens.values())
            name = max(active_mixture,
                       key=lambda nw: nw[1] * (total_tokens + 1) - source_tokens[nw[0]])[0]
        else:
            total_tokens = sum(source_tokens[n] - baseline_tokens.get(n, 0) for n in all_sources)
            name = max(
                active_mixture,
                key=lambda nw: nw[1] * (total_tokens + 1)
                - (source_tokens[nw[0]] - baseline_tokens.get(nw[0], 0)),
            )[0]
        doc_batch, source_states[name] = next(iterators[name])
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            length = len(tokens)
            doc_buffer.append(length, tokens)
            source_tokens[name] += length

    def pack_rows(row_buffer):
        """Fill the rows by best fit from the document buffer; return the loader state."""
        nonlocal batch_index, final_mixture_start_tokens
        current_batch_index = batch_index
        if final_mixture is not None and current_batch_index >= final_mixture_start_batch:
            if final_mixture_start_tokens is None:
                final_mixture_start_tokens = dict(source_tokens)
            active_mixture = final_mixture
            baseline_tokens = final_mixture_start_tokens
        else:
            active_mixture = mixture
            baseline_tokens = None
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer(active_mixture, baseline_tokens)

                remaining = row_capacity - pos

                doc = doc_buffer.pop_fit(remaining)
                if doc is not None:
                    doc_len = len(doc)
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    doc = doc_buffer.pop_shortest()
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        batch_index = current_batch_index + 1
        state = {
            "sources": {name: dict(s) for name, s in source_states.items()},
            "tokens": dict(source_tokens),
        }
        if final_mixture is not None:
            state["batch_index"] = current_batch_index
            state["next_batch_index"] = batch_index
            state["final_mixture_start_tokens"] = (
                None if final_mixture_start_tokens is None else dict(final_mixture_start_tokens)
            )
        return state

    try:
        yield from _device_batches(B, T, device, pack_rows)
    finally:
        for it in iterators.values():
            it.close()

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets
