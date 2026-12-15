"""Measure the paid SFT prefix with the native packer, without model inference."""

import argparse
import json
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from struct import pack

from nanochat.datapipe import fingerprints
from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from scripts.sft_selected_roster import (
    add_roster_arguments,
    build_sft_roster,
    sft_roster_options,
)
from scripts.sft_validation import match_validation
from tasks.registry import (
    DEFAULT_SFT_DATA_SEED,
    TaskView,
    build_sft_mixture,
    mixture_sources,
)


def add_exposure_arguments(parser):
    parser.add_argument("--data-seed", type=int, default=argparse.SUPPRESS,
                        help=f"stock training row selection and shuffle seed (default: legacy order, seed {DEFAULT_SFT_DATA_SEED})")
    parser.add_argument("--sft-exposure", default=argparse.SUPPRESS,
                        help="write the exact paid SFT exposure to a new JSON file")


def load_sft_optimizer_state(source, device, *, rank, model_tag, step, required):
    from nanochat.checkpoint_manager import load_optimizer_state

    state = load_optimizer_state(source, device, rank=rank, model_tag=model_tag, step=step)
    if required and state is None:
        raise FileNotFoundError(
            f"Requested SFT optimizer checkpoint shard is missing for rank {rank} "
            f"(source={source}, model_tag={model_tag}, step={step}); "
            "restore the missing shard, or use --load-optimizer 0 for an intentional fresh optimizer"
        )
    return state


def require_exact_endpoint(step, requested, detail=""):
    if step != requested:
        raise ValueError(f"SFT roster exhausted at step {step:,} before the required endpoint of {requested:,} steps{detail}; "
                         "use a larger roster or lower --num-iterations")


def new_exposure_path(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"SFT exposure output already exists: {path}")
    return path


def write_exposure(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def _source_row(task, index):
    while isinstance(task, TaskView):
        index = task.source_index(index)
        task = task.task
    return task, index


@dataclass
class _LaneExposure:
    charged_positions: int = 0
    assistant_targets: int = 0
    placed_conversations: int = 0
    truncated_conversations: int = 0
    ordinals: set = field(default_factory=set)

    def merge(self, other):
        self.charged_positions += other.charged_positions
        self.assistant_targets += other.assistant_targets
        self.placed_conversations += other.placed_conversations
        self.truncated_conversations += other.truncated_conversations
        self.ordinals.update(other.ordinals)

    def artifact(self):
        return {
            "charged_positions": self.charged_positions,
            "assistant_targets": self.assistant_targets,
            "placed_conversations": self.placed_conversations,
            "complete_conversations": self.placed_conversations - self.truncated_conversations,
            "truncated_conversations": self.truncated_conversations,
            "unique_conversations": len(self.ordinals),
            "repeated_conversations": self.placed_conversations - len(self.ordinals),
        }


class SFTExposure:
    """Count physical source-row occurrences placed in paid batches, excluding lookahead."""

    def __init__(self, dataset, *, seq_len, microbatch):
        self.dataset = dataset
        self.positions_per_batch = seq_len * microbatch
        self.charged_positions = 0
        self.lanes = defaultdict(_LaneExposure)
        self._pending = []
        self._aliases = {}
        self._staged = deque()
        self._paid_digest = sha256(b"data-v1-sft-paid-batches-v2\0")
        self.lane_rows = Counter()
        for task in self.dataset.tasks:
            if len(task):
                source, _ = _source_row(task, 0)
                alias = Path(source.filepath).parent.name
                self._aliases[source] = alias
                self.lane_rows[alias] += len(task)

    def stage_placement(self, index, charged_positions, assistant_targets, truncated):
        task, row = _source_row(*self.dataset.locate(index))
        self._pending.append((self._aliases[task], row, charged_positions, assistant_targets, truncated))

    def stage_batch(self, inputs, targets):
        locators = json.dumps([(alias, row) for alias, row, *_ in self._pending], separators=(",", ":")).encode()
        digest = sha256(pack("<QQQ", *inputs.shape, len(locators)))
        digest.update(locators)
        digest.update(memoryview(inputs.numpy().astype("<i4", copy=False)).cast("B"))
        digest.update(memoryview(targets.numpy().astype("<i8", copy=False)).cast("B"))
        self._staged.append((digest.digest(), self._pending))
        self._pending = []

    def pay_batch(self):
        digest, placements = self._staged.popleft()
        self._paid_digest.update(digest)
        self.charged_positions += self.positions_per_batch
        for alias, row, charged, targets, truncated in placements:
            lane = self.lanes[alias]
            lane.charged_positions += charged
            lane.assistant_targets += targets
            lane.placed_conversations += 1
            lane.truncated_conversations += truncated
            lane.ordinals.add(row)

    def rank_summary(self):
        return self.charged_positions, dict(self.lanes), self._paid_digest.hexdigest()

    def report(self, ranks, *, mode, mixture, data_seed, layout, requested_steps,
               completed_steps, source_fingerprints):
        require_exact_endpoint(completed_steps, requested_steps)
        planned_positions = requested_steps * layout["batch_size"] * layout["seq_len"]
        charged_positions = sum(positions for positions, _, _ in ranks)
        if charged_positions != planned_positions:
            raise ValueError(f"SFT exposure charged {charged_positions:,} positions; expected {planned_positions:,}")
        lanes = {name: _LaneExposure() for name in source_fingerprints}
        for _, rank_lanes, _ in ranks:
            for alias, lane in rank_lanes.items():
                lanes[alias].merge(lane)
        consumed_lanes = {alias: lane.artifact() for alias, lane in lanes.items()}
        return {
            "schema_version": 2,
            "mode": mode,
            "mixture": mixture,
            "data_seed": DEFAULT_SFT_DATA_SEED if data_seed is None else data_seed,
            "requested_steps": requested_steps,
            "completed_steps": completed_steps,
            "layout": layout,
            **({"sft_roster_sha256": self.dataset.roster_sha256} if hasattr(self.dataset, "roster_sha256") else {}),
            "source_fingerprints": source_fingerprints,
            "planned": {
                "charged_positions": planned_positions,
                "lane_rows": {alias: self.lane_rows[alias] for alias in lanes},
            },
            "consumed": {
                "charged_positions": charged_positions,
                "assistant_targets": sum(lane.assistant_targets for lane in lanes.values()),
                "padding_positions": charged_positions - sum(lane.charged_positions for lane in lanes.values()),
                "lanes": consumed_lanes,
                "paid_batch_sha256_by_rank": {str(rank): digest for rank, (_, _, digest) in enumerate(ranks)},
            },
        }


class ExactSFTStream:
    """Stage a full rank-local accumulation window before any of its batches are paid."""

    def __init__(self, dataset, tokenizer, *, seq_len, microbatch, rank, world_size,
                 accumulation, num_iterations, device, state, exposure=None, target_transform=None):
        self.rank = rank
        self.accumulation = accumulation
        self.num_iterations = num_iterations
        self.exposure = exposure
        self._target_transform = target_transform
        self.loss_normalizers = None
        self._stream = sft_data_generator_bos_bestfit(
            "train", dataset, tokenizer, seq_len=seq_len, microbatch=microbatch, rank=rank, world_size=world_size,
            accumulation=accumulation, num_iterations=num_iterations, device=device, state=state,
            finite=True, stage_batch=self._stage_batch if target_transform is None else self._stage_weighted_batch,
            stage_placement=exposure.stage_placement if exposure is not None else None,
        )

    def _stage_batch(self, inputs, targets, *, mask):
        self._has_targets = bool(mask.any())
        if self.exposure is not None:
            self.exposure.stage_batch(inputs, targets)

    def _stage_weighted_batch(self, inputs, targets, *, mask):
        self._stage_batch(inputs, targets, mask=mask)
        if self._has_targets:
            original = self._target_transform(self.rank, self._update, self._micro, inputs, targets)
            if original is not None:
                if type(original) is not int or original <= 0:
                    raise ValueError("SFT target transform must return a positive original target denominator")
                self._staged_normalizers[self._micro] = original
        self._micro += 1

    def read_update(self, step):
        if self._target_transform is not None:
            self._update, self._micro = step + 1, 0
            self.loss_normalizers = None
            self._staged_normalizers = {}
        batches = []
        for micro_step in range(self.accumulation):
            batch = next(self._stream, None)
            if batch is None:
                detail = f" (rank {self.rank} has {micro_step} of {self.accumulation} required microbatches)"
                require_exact_endpoint(step, self.num_iterations, detail)
            if not self._has_targets:
                raise ValueError(f"SFT paid microbatch has no supervised targets at step {step + 1}, "
                                 f"rank {self.rank}, microbatch {micro_step + 1}")
            batches.append(batch)
        if self._target_transform is not None:
            self.loss_normalizers = self._staged_normalizers
        return batches

    def close(self):
        self._stream.close()


def preflight(dataset, tokenizer, *, mixture, data_seed, seq_len, microbatch, batch_size,
              world_size, num_iterations, source_fingerprints):
    """Measure the requested CPU prefix using the same finite stream and update validation as training."""
    if seq_len < 2 or min(microbatch, world_size, batch_size, num_iterations) <= 0:
        raise ValueError("SFT preflight requires sequence length >= 2 and positive batch sizes, ranks and iterations")
    accumulation, remainder = divmod(batch_size, microbatch * world_size)
    if remainder:
        raise ValueError("--batch-size must be a multiple of --device-batch-size x --world-size")
    if len(dataset) < world_size:
        raise ValueError("SFT roster must have at least one row per rank")
    exposures = [SFTExposure(dataset, seq_len=seq_len, microbatch=microbatch) for _ in range(world_size)]
    with ExitStack() as stack:
        streams = []
        for rank, exposure in enumerate(exposures):
            stream = ExactSFTStream(
                dataset, tokenizer, seq_len=seq_len, microbatch=microbatch, rank=rank, world_size=world_size,
                accumulation=accumulation, num_iterations=num_iterations, device="cpu", state=SFTPackingState(),
                exposure=exposure,
            )
            stack.callback(stream.close)
            streams.append(stream)
        for step in range(num_iterations):
            for stream in streams:
                stream.read_update(step)
            for exposure in exposures:
                for _ in range(accumulation):
                    exposure.pay_batch()
    layout = {"seq_len": seq_len, "microbatch": microbatch, "batch_size": batch_size,
                  "world_size": world_size, "accumulation": accumulation}
    return exposures[0].report([exposure.rank_summary() for exposure in exposures], mode="preflight", mixture=mixture,
                               data_seed=data_seed, layout=layout, requested_steps=num_iterations,
                               completed_steps=num_iterations, source_fingerprints=source_fingerprints)


def main():
    from nanochat.tokenizer import get_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    add_exposure_arguments(parser)
    add_roster_arguments(parser)
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--num-iterations", required=True, type=int)
    parser.add_argument("--max-seq-len", required=True, type=int)
    parser.add_argument("--device-batch-size", required=True, type=int)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()
    if not hasattr(args, "sft_exposure"):
        parser.error("--sft-exposure is required for preflight")
    path = new_exposure_path(args.sft_exposure)
    data_seed = getattr(args, "data_seed", None)
    try:
        roster = sft_roster_options(args)
        selected_data = build_sft_roster(args.mixture, **roster) if roster is not None else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if selected_data is None:
        dataset, _, _ = build_sft_mixture(args.mixture, data_seed=data_seed)
        source_fingerprints = fingerprints(mixture_sources(args.mixture), "sft")
    else:
        dataset, validation, _ = selected_data
        match_validation(dataset, validation, world_size=args.world_size)
        source_fingerprints = dataset.source_fingerprints
    report = preflight(dataset, get_tokenizer(), mixture=args.mixture, data_seed=data_seed, seq_len=args.max_seq_len,
                       microbatch=args.device_batch_size, batch_size=args.batch_size, world_size=args.world_size,
                       num_iterations=args.num_iterations, source_fingerprints=source_fingerprints)
    write_exposure(path, report)


if __name__ == "__main__":
    main()
