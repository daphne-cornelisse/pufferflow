"""Reusable synthetic ring-road experiments for macro-metric evaluation."""

from .simulation import (
    RingRoadConfig,
    RingRoadResult,
    RingRoadVariant,
    default_variants,
    reverse_wave_direction,
    simulate_ring_road,
)


def run_default_experiment(*args, **kwargs):
    """Import plotting dependencies only when the full experiment is requested."""

    from .experiment import run_default_experiment as _run_default_experiment

    return _run_default_experiment(*args, **kwargs)

__all__ = [
    "RingRoadConfig",
    "RingRoadResult",
    "RingRoadVariant",
    "default_variants",
    "reverse_wave_direction",
    "run_default_experiment",
    "simulate_ring_road",
]
