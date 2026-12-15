"""Pretraining Muon momentum schedule shared by `scripts.base_train` and `runs/experiment.sh`."""

DEFAULT_MUON_MOMENTUM_WARMUP_STEPS = 400


def muon_momentum(step: int, warmup_steps: int, warmdown_start: int, warmdown_steps: int) -> float:
    """Return Muon momentum at `step`: linear warmup 0.85->0.97, plateau 0.97, linear warmdown 0.97->0.90."""
    if step < warmup_steps:
        progress = step / warmup_steps
        return (1 - progress) * 0.85 + progress * 0.97
    if warmdown_steps and step >= warmdown_start:
        progress = (step - warmdown_start) / warmdown_steps
        return 0.97 * (1 - progress) + 0.90 * progress
    return 0.97
