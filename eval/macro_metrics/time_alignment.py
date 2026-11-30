"""Bounded global time alignment for direction-specific speed fields."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wave_fields import free_flow_reference, speed_deficit


@dataclass(frozen=True)
class TimeAlignmentResult:
    """Scalar scores and diagnostics at the best permitted global time lag."""

    best_lag_bins: int
    best_lag_seconds: float
    lag_at_search_bound: bool
    deficit_cosine_similarity: float
    unaligned_deficit_cosine_similarity: float
    alignment_cosine_gain: float
    deficit_pearson_correlation: float
    deficit_mae_mps: float
    deficit_rmse_mps: float
    symmetric_deficit_error_percent: float
    congestion_intensity_ratio: float
    overlap_time_bins: int
    overlap_cells: int
    lag_bins: np.ndarray
    lag_seconds: np.ndarray
    cosine_by_lag: np.ndarray
    symmetric_error_by_lag: np.ndarray
    position_mae_mps: np.ndarray
    aligned_gt_deficit: np.ndarray
    aligned_sim_deficit: np.ndarray

    def summary(self) -> dict[str, float | int]:
        """JSON-friendly scalar metrics, excluding diagnostic arrays."""
        return {
            "best_lag_bins": self.best_lag_bins,
            "best_lag_seconds": self.best_lag_seconds,
            "lag_at_search_bound": self.lag_at_search_bound,
            "deficit_cosine_similarity": self.deficit_cosine_similarity,
            "unaligned_deficit_cosine_similarity": self.unaligned_deficit_cosine_similarity,
            "alignment_cosine_gain": self.alignment_cosine_gain,
            "deficit_pearson_correlation": self.deficit_pearson_correlation,
            "deficit_mae_mps": self.deficit_mae_mps,
            "deficit_rmse_mps": self.deficit_rmse_mps,
            "symmetric_deficit_error_percent": self.symmetric_deficit_error_percent,
            "congestion_intensity_ratio": self.congestion_intensity_ratio,
            "overlap_time_bins": self.overlap_time_bins,
            "overlap_cells": self.overlap_cells,
        }


def _overlap(field: np.ndarray, lag_bins: int) -> np.ndarray:
    """Slice a field so GT(t) is compared with simulation(t + lag)."""
    if lag_bins >= 0:
        stop = field.shape[1] - lag_bins
        return field[:, lag_bins:] if lag_bins else field[:, :stop]
    return field[:, : field.shape[1] + lag_bins]


def _gt_overlap(field: np.ndarray, lag_bins: int) -> np.ndarray:
    if lag_bins >= 0:
        return field[:, : field.shape[1] - lag_bins]
    return field[:, -lag_bins:]


def _paired_values(
    gt_deficit: np.ndarray, sim_deficit: np.ndarray, lag_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt_aligned = _gt_overlap(gt_deficit, lag_bins)
    sim_aligned = _overlap(sim_deficit, lag_bins)
    common = np.isfinite(gt_aligned) & np.isfinite(sim_aligned)
    return gt_aligned, sim_aligned, common


def _cosine(truth: np.ndarray, simulation: np.ndarray) -> float:
    denominator = float(np.linalg.norm(truth) * np.linalg.norm(simulation))
    if denominator <= np.finfo(np.float64).eps:
        return float("nan")
    return float(np.dot(truth, simulation) / denominator)


def _symmetric_error_percent(truth: np.ndarray, simulation: np.ndarray) -> float:
    scale = float(np.abs(truth).sum() + np.abs(simulation).sum())
    if scale <= np.finfo(np.float64).eps:
        return 0.0
    return float(200.0 * np.abs(simulation - truth).sum() / scale)


def align_speed_fields(
    ground_truth_speed: np.ndarray,
    simulated_speed: np.ndarray,
    *,
    time_bin_seconds: float = 1.0,
    max_lag_seconds: float = 10.0,
    reference_quantile: float = 0.9,
) -> TimeAlignmentResult:
    """Align one simulation by a bounded, roadway-global temporal translation.

    A positive lag compares ``GT(t, x)`` with ``simulation(t + lag, x)`` and
    therefore means that the simulated congestion pattern occurred later.
    Position is never shifted.  The lag maximizing cosine similarity of the
    continuous speed-deficit fields is selected; amplitude errors are then
    reported separately at that lag.
    """
    ground_truth_speed = np.asarray(ground_truth_speed, dtype=np.float64)
    simulated_speed = np.asarray(simulated_speed, dtype=np.float64)
    if ground_truth_speed.shape != simulated_speed.shape or ground_truth_speed.ndim != 2:
        raise ValueError("GT and simulation must be equally shaped position-time fields")
    if time_bin_seconds <= 0.0:
        raise ValueError("time-bin duration must be positive")
    if max_lag_seconds < 0.0:
        raise ValueError("maximum lag must be nonnegative")
    max_lag_bins = int(np.floor(max_lag_seconds / time_bin_seconds + 1.0e-12))
    if max_lag_bins >= ground_truth_speed.shape[1]:
        raise ValueError("maximum lag must leave at least one overlapping time bin")

    reference = free_flow_reference(ground_truth_speed, quantile=reference_quantile)
    gt_deficit = speed_deficit(ground_truth_speed, reference)
    sim_deficit = speed_deficit(simulated_speed, reference)
    lag_bins = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=np.int64)
    cosine_by_lag = np.full(lag_bins.shape, np.nan, dtype=np.float64)
    symmetric_by_lag = np.full(lag_bins.shape, np.nan, dtype=np.float64)
    for index, lag in enumerate(lag_bins):
        gt_aligned, sim_aligned, common = _paired_values(
            gt_deficit, sim_deficit, int(lag)
        )
        if not np.any(common):
            continue
        truth = gt_aligned[common]
        simulation = sim_aligned[common]
        cosine_by_lag[index] = _cosine(truth, simulation)
        symmetric_by_lag[index] = _symmetric_error_percent(truth, simulation)
    finite = np.isfinite(cosine_by_lag)
    if not np.any(finite):
        raise ValueError("No lag has finite common congestion energy")
    candidates = np.flatnonzero(finite)
    best_similarity = float(np.max(cosine_by_lag[finite]))
    tied = candidates[np.isclose(cosine_by_lag[candidates], best_similarity)]
    best_index = int(
        min(tied, key=lambda index: (abs(int(lag_bins[index])), int(lag_bins[index])))
    )
    best_lag = int(lag_bins[best_index])
    zero_index = int(np.flatnonzero(lag_bins == 0)[0])
    gt_aligned, sim_aligned, common = _paired_values(
        gt_deficit, sim_deficit, best_lag
    )
    truth = gt_aligned[common]
    simulation = sim_aligned[common]
    delta = simulation - truth
    truth_centered = truth - truth.mean()
    simulation_centered = simulation - simulation.mean()
    pearson = _cosine(truth_centered, simulation_centered)
    gt_intensity = float(truth.sum())
    intensity_ratio = (
        float(simulation.sum() / gt_intensity)
        if gt_intensity > np.finfo(np.float64).eps
        else float("nan")
    )
    position_mae = np.full(gt_aligned.shape[0], np.nan, dtype=np.float64)
    for position in range(gt_aligned.shape[0]):
        mask = common[position]
        if np.any(mask):
            position_mae[position] = float(
                np.mean(np.abs(sim_aligned[position, mask] - gt_aligned[position, mask]))
            )
    return TimeAlignmentResult(
        best_lag_bins=best_lag,
        best_lag_seconds=float(best_lag * time_bin_seconds),
        lag_at_search_bound=bool(max_lag_bins and abs(best_lag) == max_lag_bins),
        deficit_cosine_similarity=float(cosine_by_lag[best_index]),
        unaligned_deficit_cosine_similarity=float(cosine_by_lag[zero_index]),
        alignment_cosine_gain=float(
            cosine_by_lag[best_index] - cosine_by_lag[zero_index]
        ),
        deficit_pearson_correlation=pearson,
        deficit_mae_mps=float(np.mean(np.abs(delta))),
        deficit_rmse_mps=float(np.sqrt(np.mean(delta * delta))),
        symmetric_deficit_error_percent=float(symmetric_by_lag[best_index]),
        congestion_intensity_ratio=intensity_ratio,
        overlap_time_bins=gt_aligned.shape[1],
        overlap_cells=int(common.sum()),
        lag_bins=lag_bins,
        lag_seconds=lag_bins.astype(np.float64) * time_bin_seconds,
        cosine_by_lag=cosine_by_lag,
        symmetric_error_by_lag=symmetric_by_lag,
        position_mae_mps=position_mae,
        aligned_gt_deficit=gt_aligned,
        aligned_sim_deficit=sim_aligned,
    )
