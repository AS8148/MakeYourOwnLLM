"""
The exact-step SFT stream and the loading of the parent optimizer state, for scripts/chat_sft.py.

With --require-exact-steps, chat_sft trains for exactly --num-iterations optimizer steps: each step
reads one full gradient-accumulation window of packed batches (nanochat/sft_packing.py) before
training on any of them, and fails if the mixture runs out before the last step or if a batch has
no supervised target (its loss would be NaN).
"""

from nanochat.checkpoint_manager import load_optimizer_state
from nanochat.sft_packing import sft_data_generator_bos_bestfit


def load_sft_optimizer_state(source, device, *, rank, model_tag, step, required):
    """Load this rank's parent optimizer shard; if required, fail when it is missing."""
    state = load_optimizer_state(source, device, rank=rank, model_tag=model_tag, step=step)
    if required and state is None:
        raise FileNotFoundError(
            f"Requested SFT optimizer checkpoint shard is missing for rank {rank} "
            f"(source={source}, model_tag={model_tag}, step={step}); "
            "restore the missing shard, or use --load-optimizer 0 for a fresh optimizer"
        )
    return state


def require_exact_endpoint(step, requested, detail=""):
    """Fail when the SFT stream runs out before the requested number of optimizer steps."""
    if step != requested:
        raise ValueError(
            f"SFT mixture exhausted at step {step:,} before the required endpoint of "
            f"{requested:,} steps{detail}; use a larger mixture or lower --num-iterations"
        )


class ExactSFTStream:
    """Read a full rank-local accumulation window before any of its batches is trained on."""

    def __init__(self, dataset, tokenizer, *, seq_len, microbatch, rank, world_size, accumulation,
                 num_iterations, device, state):
        self.rank = rank
        self.accumulation = accumulation
        self.num_iterations = num_iterations
        self._has_targets = False
        self._stream = sft_data_generator_bos_bestfit(
            "train", dataset, tokenizer, seq_len=seq_len, microbatch=microbatch, rank=rank,
            world_size=world_size, accumulation=accumulation, num_iterations=num_iterations,
            device=device, state=state, finite=True, stage_batch=self._stage_batch,
        )

    def _stage_batch(self, _inputs, _targets, *, mask):
        """Record whether the batch being built has at least one supervised target."""
        self._has_targets = bool(mask.any())

    def read_update(self, step):
        """Read one full gradient-accumulation window and check every microbatch has targets."""
        batches = []
        for micro_step in range(self.accumulation):
            batch = next(self._stream, None)
            if batch is None:
                detail = (f" (rank {self.rank} has {micro_step} of {self.accumulation} "
                          "required microbatches)")
                require_exact_endpoint(step, self.num_iterations, detail)
            if not self._has_targets:
                raise ValueError(
                    f"SFT microbatch has no supervised targets at step {step + 1}, "
                    f"rank {self.rank}, microbatch {micro_step + 1}"
                )
            batches.append(batch)
        return batches

    def close(self):
        """Close the underlying generator cleanly."""
        self._stream.close()
