"""Pretraining schedule shared by the trainer and experiment runner."""

DEFAULT_MUON_MOMENTUM_WARMUP_STEPS = 400


def muon_momentum(step, warmup_steps, warmdown_start, warmdown_steps):
    if step < warmup_steps:
        progress = step / warmup_steps
        return (1 - progress) * 0.85 + progress * 0.97
    if warmdown_steps and step >= warmdown_start:
        progress = (step - warmdown_start) / warmdown_steps
        return 0.97 * (1 - progress) + 0.90 * progress
    return 0.97
