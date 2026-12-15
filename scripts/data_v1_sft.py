"""Exact finite SFT batch stream, optimizer state loader, and endpoint guard."""

from __future__ import annotations

from typing import Any

from nanochat.sft_packing import sft_data_generator_bos_bestfit


def load_sft_optimizer_state(
    source: str,
    device: Any,
    *,
    rank: int,
    model_tag: str | None,
    step: int,
    required: bool,
) -> Any:
    """Load an SFT optimizer checkpoint shard, raising FileNotFoundError if required and absent."""
    from nanochat.checkpoint_manager import load_optimizer_state

    state = load_optimizer_state(source, device, rank=rank, model_tag=model_tag, step=step)
    if required and state is None:
        raise FileNotFoundError(
            f"Requested SFT optimizer checkpoint shard is missing for rank {rank} "
            f"(source={source}, model_tag={model_tag}, step={step}); "
            "restore the missing shard, or use --load-optimizer 0 for an intentional fresh optimizer"
        )
    return state


def require_exact_endpoint(step: int, requested: int, detail: str = "") -> None:
    """Fail loudly when a finite SFT stream exhausts before `requested` optimizer steps."""
    if step != requested:
        raise ValueError(
            f"SFT roster exhausted at step {step:,} before the required endpoint of {requested:,} steps{detail}; "
            "use a larger roster or lower --num-iterations"
        )


class ExactSFTStream:
    """Stage a full rank-local accumulation window before any of its batches are consumed."""

    def __init__(
        self,
        dataset: Any,
        tokenizer: Any,
        *,
        seq_len: int,
        microbatch: int,
        rank: int,
        world_size: int,
        accumulation: int,
        num_iterations: int,
        device: Any,
        state: Any,
    ) -> None:
        self.rank = rank
        self.accumulation = accumulation
        self.num_iterations = num_iterations
        self._has_targets = False
        self._stream = sft_data_generator_bos_bestfit(
            "train",
            dataset,
            tokenizer,
            seq_len=seq_len,
            microbatch=microbatch,
            rank=rank,
            world_size=world_size,
            accumulation=accumulation,
            num_iterations=num_iterations,
            device=device,
            state=state,
            finite=True,
            stage_batch=self._stage_batch,
        )

    def _stage_batch(self, _inputs: Any, _targets: Any, *, mask: Any) -> None:
        self._has_targets = bool(mask.any())

    def read_update(self, step: int) -> list[Any]:
        """Read one full gradient-accumulation window and verify every microbatch has targets."""
        batches = []
        for micro_step in range(self.accumulation):
            batch = next(self._stream, None)
            if batch is None:
                detail = f" (rank {self.rank} has {micro_step} of {self.accumulation} required microbatches)"
                require_exact_endpoint(step, self.num_iterations, detail)
            if not self._has_targets:
                raise ValueError(
                    f"SFT paid microbatch has no supervised targets at step {step + 1}, "
                    f"rank {self.rank}, microbatch {micro_step + 1}"
                )
            batches.append(batch)
        return batches

    def close(self) -> None:
        """Close the underlying generator cleanly."""
        self._stream.close()
