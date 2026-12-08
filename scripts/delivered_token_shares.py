"""
Measure the token shares a pretraining mixture actually delivers to the model.

The train loader (nanochat/dataloader.py) balances the sources on the tokens it fetches; packing
then cuts the documents that do not fit in a row, and with --long-documents crop (the starter's)
the rest of a cut document is lost. This tool replays the train loader on CPU, without a model,
once with crop and once with split, and reports per source: the mixture weight, the share of the
fetched tokens, the share of the delivered tokens and the epoch the source is in at the end. With
--final-mixture it reports the two phases of the mixture schedule and the whole run.

It reads the tokenizer and the built pretraining sources of $NANOCHAT_BASE_DIR, as base_train does,
and needs no GPU. The counts are those of one rank (base_train's are per rank too).

Examples:
python -m scripts.delivered_token_shares --mixture configs/mixtures/example_math_code.json \
    --output delivered_token_shares.json
python -m scripts.delivered_token_shares --mixture "fineweb:0.5,finemath:0.3,codeparrot:0.2" \
    --final-mixture "fineweb:0.2,finemath:0.4,codeparrot:0.4" --final-mixture-start 0.8 \
    --num-tokens 100000000 --seed 1 --output delivered_token_shares_schedule.json
"""

import argparse
import json
import math

from nanochat.dataloader import (
    LONG_DOCUMENT_MODES,
    STARTER_SEED,
    token_counts,
    token_shares,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.datapipe import fingerprints
from nanochat.dataset import format_mixture, load_mixture
from nanochat.tokenizer import get_tokenizer

# The default buffer_size of the loader, which base_train uses
BASE_TRAIN_BUFFER_SIZE = 1000
# A replay of a few minutes on CPU (33M tokens at the default batch shape)
DEFAULT_NUM_BATCHES = 1000


def replay_loader(args, mixture, final_mixture, final_mixture_start_batch, long_documents):
    """Replay the train loader; return its states before the switch and after args.num_batches."""
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        get_tokenizer(),
        args.device_batch_size,
        args.max_seq_len,
        split="train",
        mixture=mixture,
        device="cpu",
        buffer_size=args.buffer_size,
        seed=args.seed,
        long_documents=long_documents,
        final_mixture=final_mixture,
        final_mixture_start_batch=final_mixture_start_batch,
    )
    state_before_switch = None
    for batch_index in range(args.num_batches):
        _, _, state = next(loader)
        if final_mixture is not None and batch_index == final_mixture_start_batch - 1:
            state_before_switch = state
    return state_before_switch, state


def phase_table(weights, since, until):
    """Per source: weight, tokens and shares fetched and delivered between two loader states."""
    counts = token_counts(until, since)
    shares = token_shares(until, since)
    return {
        name: {
            "weight": weights.get(name, 0.0),
            "fetched_tokens": counts["fetched"][name],
            "delivered_tokens": counts["delivered"][name],
            "fetched_share": shares["fetched"][name],
            "delivered_share": shares["delivered"][name],
            "epoch": until["sources"][name]["epoch"],
        }
        for name in until["tokens"]
    }


def print_phase(long_documents, phase):
    """Print one phase of one replay as a table."""
    first, last = phase["batches"]
    print(
        f"\n--long-documents {long_documents}, {phase['name']} (batches {first:,} to {last - 1:,})"
    )
    print(f"{'source':<28} {'weight':>7} {'fetched':>8} {'delivered':>10} {'epoch':>6}")
    for name, row in phase["sources"].items():
        print(
            f"{name:<28} {row['weight']:>7.3f} {row['fetched_share']:>8.3f} "
            f"{row['delivered_share']:>10.3f} {row['epoch']:>6}"
        )


def parse_args(argv=None):
    """The command-line options of the tool."""
    parser = argparse.ArgumentParser(description="Token shares a mixture delivers, crop vs split")
    parser.add_argument("--mixture", type=str, required=True, help="as in base_train")
    parser.add_argument(
        "--final-mixture", type=str, default=None, help="as in base_train (default: none)"
    )
    parser.add_argument(
        "--final-mixture-start",
        type=float,
        default=None,
        help="fraction of the batches at which --final-mixture takes over",
    )
    parser.add_argument("--device-batch-size", type=int, default=32, help="rows per batch")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="tokens per row")
    length = parser.add_mutually_exclusive_group()
    length.add_argument(
        "--num-batches", type=int, default=None, help=f"batches (default {DEFAULT_NUM_BATCHES})"
    )
    length.add_argument("--num-tokens", type=int, default=None, help="or tokens, rounded up")
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=BASE_TRAIN_BUFFER_SIZE,
        help=f"documents kept for best-fit packing (base_train: {BASE_TRAIN_BUFFER_SIZE})",
    )
    parser.add_argument(
        "--seed", type=int, default=STARTER_SEED, help="data order, as in base_train"
    )
    parser.add_argument("--output", type=str, required=True, help="JSON file of the results")
    return parser.parse_args(argv)


def replay_num_batches(args):
    """The number of batches to replay: --num-batches, or --num-tokens in whole batches."""
    tokens_per_batch = args.device_batch_size * args.max_seq_len
    if args.num_tokens is not None:
        return math.ceil(args.num_tokens / tokens_per_batch)
    if args.num_batches is None:
        return DEFAULT_NUM_BATCHES
    return args.num_batches


def mixture_schedule(args):
    """
    The mixture, the final mixture and the batch at which the final mixture takes over, counted
    in batches as the loader counts them; (mixture, None, None) without --final-mixture.
    """
    mixture = load_mixture(args.mixture)
    assert (args.final_mixture is None) == (args.final_mixture_start is None), (
        "--final-mixture and --final-mixture-start go together"
    )
    if args.final_mixture is None:
        return mixture, None, None
    final_mixture = load_mixture(args.final_mixture)
    final_mixture_start_batch = round(args.final_mixture_start * args.num_batches)
    assert 0 < final_mixture_start_batch < args.num_batches, (
        f"--final-mixture-start {args.final_mixture_start} puts the switch at batch "
        f"{final_mixture_start_batch} of {args.num_batches}: leave batches to both mixtures"
    )
    return mixture, final_mixture, final_mixture_start_batch


def whole_run_weights(mixture, final_mixture, final_mixture_start_batch, num_batches):
    """The weight of each source over the whole run; every batch has the same number of tokens."""
    first_weights = dict(mixture)
    if final_mixture is None:
        return first_weights
    final_weights = dict(final_mixture)
    first_fraction = final_mixture_start_batch / num_batches
    sources = list(dict.fromkeys(name for name, _ in mixture + final_mixture))
    return {
        name: first_fraction * first_weights.get(name, 0.0)
        + (1 - first_fraction) * final_weights.get(name, 0.0)
        for name in sources
    }


def replay_phases(args, mixture, final_mixture, final_mixture_start_batch, long_documents):
    """
    Replay the loader with one packing mode and return its phases: with a schedule the first
    and the final mixture, then always the whole run.
    """
    switch_state, end_state = replay_loader(
        args, mixture, final_mixture, final_mixture_start_batch, long_documents
    )
    phases = []
    if final_mixture is not None:
        phases.append(
            {
                "name": "first mixture",
                "batches": [0, final_mixture_start_batch],
                "sources": phase_table(dict(mixture), None, switch_state),
            }
        )
        phases.append(
            {
                "name": "final mixture",
                "batches": [final_mixture_start_batch, args.num_batches],
                "sources": phase_table(dict(final_mixture), switch_state, end_state),
            }
        )
    whole_run = whole_run_weights(
        mixture, final_mixture, final_mixture_start_batch, args.num_batches
    )
    phases.append(
        {
            "name": "whole run",
            "batches": [0, args.num_batches],
            "sources": phase_table(whole_run, None, end_state),
        }
    )
    return phases


def main(argv=None):
    """Replay the train loader with crop and with split, print the shares and write the report."""
    args = parse_args(argv)

    # Length of the replay
    args.num_batches = replay_num_batches(args)
    assert args.num_batches > 0, f"--num-batches must be positive, not {args.num_batches}"

    # Mixtures and switch point
    mixture, final_mixture, final_mixture_start_batch = mixture_schedule(args)
    sources = list(dict.fromkeys(name for name, _ in mixture + (final_mixture or [])))
    print(f"Mixture: {format_mixture(mixture)}")
    if final_mixture is not None:
        print(
            f"Final mixture from batch {final_mixture_start_batch:,}: "
            f"{format_mixture(final_mixture)}"
        )
    print(f"{args.num_batches:,} batches of {args.device_batch_size} x {args.max_seq_len} tokens")

    # One replay per packing mode
    results = {}
    for long_documents in LONG_DOCUMENT_MODES:
        phases = replay_phases(
            args, mixture, final_mixture, final_mixture_start_batch, long_documents
        )
        for phase in phases:
            print_phase(long_documents, phase)
        results[long_documents] = phases

    report = {
        "mixture": dict(mixture),
        "final_mixture": dict(final_mixture) if final_mixture is not None else None,
        "final_mixture_start_batch": final_mixture_start_batch,
        "num_batches": args.num_batches,
        "device_batch_size": args.device_batch_size,
        "max_seq_len": args.max_seq_len,
        "buffer_size": args.buffer_size,
        "seed": args.seed,
        "fingerprints": fingerprints(sources, "pretrain"),
        "results": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
