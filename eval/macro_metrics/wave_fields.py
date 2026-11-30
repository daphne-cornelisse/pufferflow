"""Shared preprocessing for optional wave-structure metrics."""

from __future__ import annotations

import numpy as np


def free_flow_reference(
    ground_truth_speed: np.ndarray, *, quantile: float = 0.9
) -> np.ndarray:
    """Per-position GT speed reference shared by GT and simulated fields."""
    ground_truth_speed = np.asarray(ground_truth_speed, dtype=np.float64)
    if ground_truth_speed.ndim != 2:
        raise ValueError("speed fields must have shape (position, time)")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("reference quantile must be in (0, 1]")
    if np.any(~np.isfinite(ground_truth_speed).any(axis=1)):
        raise ValueError("every position must have finite ground-truth support")
    return np.nanquantile(ground_truth_speed, quantile, axis=1)


def speed_deficit(speed: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Nonnegative speed shortfall relative to a per-position reference."""
    speed = np.asarray(speed, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if speed.ndim != 2 or reference.shape != (speed.shape[0],):
        raise ValueError("reference must contain one value per field position")
    return np.where(
        np.isfinite(speed), np.maximum(reference[:, None] - speed, 0.0), np.nan
    )
