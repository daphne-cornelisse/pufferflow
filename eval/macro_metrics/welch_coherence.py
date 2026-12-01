"""Position-localized Welch 2-D coherence for wave-field evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wave_fields import free_flow_reference, speed_deficit


@dataclass(frozen=True)
class WelchCoherenceResult:
    """Scalar coherence scores and localized frequency diagnostics."""

    coherence_distance: float
    weighted_coherence: float
    gt_wave_power_coverage: float
    wave_power_ratio: float
    welch_segments: int
    spatial_windows: int
    eligible_modes: int
    total_modes: int
    temporal_frequencies_hz: np.ndarray
    spatial_window_centers_bins: np.ndarray
    localized_coherence: np.ndarray
    localized_log_power_ratio_db: np.ndarray
    localized_score_mask: np.ndarray
    gt_local_wave_power: np.ndarray
    sim_local_wave_power: np.ndarray

    def summary(self) -> dict[str, float | int]:
        """JSON-friendly scalar metrics, excluding diagnostic arrays."""
        return {
            "coherence_distance": self.coherence_distance,
            "weighted_coherence": self.weighted_coherence,
            "gt_wave_power_coverage": self.gt_wave_power_coverage,
            "wave_power_ratio": self.wave_power_ratio,
            "welch_segments": self.welch_segments,
            "spatial_windows": self.spatial_windows,
            "eligible_modes": self.eligible_modes,
            "total_modes": self.total_modes,
            "spectral_mode_coverage": self.eligible_modes / self.total_modes,
        }


def _window_starts(length: int, width: int, step: int) -> np.ndarray:
    if width < 3 or width > length:
        raise ValueError("Hann-window width must be in [3, field length]")
    if step < 1:
        raise ValueError("window step must be positive")
    starts = list(range(0, length - width + 1, step))
    final = length - width
    if starts[-1] != final:
        starts.append(final)
    return np.asarray(starts, dtype=np.int64)


def compare_localized_welch_coherence(
    ground_truth_speed: np.ndarray,
    simulated_speed: np.ndarray,
    *,
    time_bin_seconds: float = 1.0,
    reference_quantile: float = 0.9,
    max_frequency_hz: float = 0.25,
    temporal_window_seconds: float = 20.0,
    temporal_step_seconds: float = 5.0,
    spatial_window_bins: int = 16,
    spatial_step_bins: int = 8,
    min_mode_power_fraction: float = 1.0e-4,
) -> WelchCoherenceResult:
    """Compare corresponding roadway regions with Welch 2-D coherence.

    A 2-D FFT is taken inside overlapping, fixed spatial windows and repeated
    temporal Welch segments.  Magnitude-squared coherence is therefore
    insensitive to a consistent phase offset (including a modest global time
    lag), while keeping the spatial windows anchored to roadway position.

    The primary distance is ``1 -`` power-weighted coherence.  Modes are
    eligible when either field has material power relative to the strongest GT
    mode, so strong extra simulated modes are not silently discarded.  The
    separate GT power-coverage diagnostic is important: coherence is
    amplitude-insensitive and becomes weakly identified when simulated wave
    power is absent.
    """
    ground_truth_speed = np.asarray(ground_truth_speed, dtype=np.float64)
    simulated_speed = np.asarray(simulated_speed, dtype=np.float64)
    if ground_truth_speed.shape != simulated_speed.shape or ground_truth_speed.ndim != 2:
        raise ValueError("GT and simulation must be equally shaped position-time fields")
    if not np.isfinite(ground_truth_speed).all() or not np.isfinite(simulated_speed).all():
        raise ValueError("Welch coherence requires finite smoothed speed fields")
    if time_bin_seconds <= 0.0:
        raise ValueError("time-bin duration must be positive")
    nyquist = 0.5 / time_bin_seconds
    if not 0.0 < max_frequency_hz <= nyquist:
        raise ValueError("maximum frequency must be in (0, Nyquist]")
    if not 0.0 < min_mode_power_fraction < 1.0:
        raise ValueError("minimum mode-power fraction must be in (0, 1)")

    temporal_window_bins = int(
        np.floor(temporal_window_seconds / time_bin_seconds + 0.5)
    )
    temporal_step_bins = int(
        np.floor(temporal_step_seconds / time_bin_seconds + 0.5)
    )
    if temporal_window_bins < 3 or temporal_step_bins < 1:
        raise ValueError("temporal window and step are too short for the time grid")
    position_count, time_count = ground_truth_speed.shape
    time_starts = _window_starts(
        time_count, temporal_window_bins, temporal_step_bins
    )
    if len(time_starts) < 2:
        raise ValueError("Welch coherence requires at least two temporal segments")
    space_starts = _window_starts(
        position_count, spatial_window_bins, spatial_step_bins
    )

    reference = free_flow_reference(ground_truth_speed, quantile=reference_quantile)
    gt_deficit = speed_deficit(ground_truth_speed, reference)
    sim_deficit = speed_deficit(simulated_speed, reference)
    temporal_weights = np.hanning(temporal_window_bins)
    spatial_weights = np.hanning(spatial_window_bins)
    window = spatial_weights[:, None] * temporal_weights[None, :]
    frequencies = np.fft.rfftfreq(
        temporal_window_bins, d=time_bin_seconds
    )
    frequency_mask = (frequencies > 0.0) & (frequencies <= max_frequency_hz)
    if not np.any(frequency_mask):
        raise ValueError("frequency band contains no nonzero FFT bins")
    frequencies = frequencies[frequency_mask]

    spectrum_shape = (
        len(space_starts),
        spatial_window_bins,
        int(frequency_mask.sum()),
    )
    gt_power = np.zeros(spectrum_shape, dtype=np.float64)
    sim_power = np.zeros_like(gt_power)
    cross_power = np.zeros(spectrum_shape, dtype=np.complex128)
    for time_start in time_starts:
        time_slice = slice(time_start, time_start + temporal_window_bins)
        for spatial_index, space_start in enumerate(space_starts):
            space_slice = slice(space_start, space_start + spatial_window_bins)
            gt_segment = gt_deficit[space_slice, time_slice]
            sim_segment = sim_deficit[space_slice, time_slice]
            gt_transform = np.fft.rfft2(
                (gt_segment - np.mean(gt_segment)) * window
            )[:, frequency_mask]
            sim_transform = np.fft.rfft2(
                (sim_segment - np.mean(sim_segment)) * window
            )[:, frequency_mask]
            gt_power[spatial_index] += np.square(np.abs(gt_transform))
            sim_power[spatial_index] += np.square(np.abs(sim_transform))
            cross_power[spatial_index] += gt_transform * np.conj(sim_transform)

    gt_power /= len(time_starts)
    sim_power /= len(time_starts)
    cross_power /= len(time_starts)
    maximum_gt_power = float(np.max(gt_power))
    if maximum_gt_power <= np.finfo(np.float64).eps:
        raise ValueError("ground truth has insufficient 2-D wave power")
    mode_threshold = min_mode_power_fraction * maximum_gt_power
    score_mask = (gt_power >= mode_threshold) | (sim_power >= mode_threshold)
    denominator = gt_power * sim_power
    numerical_floor = np.square(maximum_gt_power) * np.finfo(np.float64).eps
    coherence = np.zeros_like(gt_power)
    valid = score_mask & (denominator > numerical_floor)
    coherence[valid] = (
        np.square(np.abs(cross_power[valid])) / denominator[valid]
    )
    coherence = np.clip(coherence, 0.0, 1.0)
    weights = np.where(score_mask, gt_power + sim_power, 0.0)
    total_weight = float(np.sum(weights))
    if total_weight <= np.finfo(np.float64).eps:
        raise ValueError("no spectral modes passed the coherence power threshold")
    weighted_coherence = float(np.sum(weights * coherence) / total_weight)
    segment_count = int(len(time_starts))

    gt_relevant = gt_power >= mode_threshold
    sim_supported = sim_power >= mode_threshold
    gt_relevant_power = float(np.sum(gt_power[gt_relevant]))
    gt_covered_power = float(np.sum(gt_power[gt_relevant & sim_supported]))
    gt_coverage = gt_covered_power / gt_relevant_power
    gt_scored_power = float(np.sum(gt_power[score_mask]))
    sim_scored_power = float(np.sum(sim_power[score_mask]))

    local_weights = np.where(score_mask, gt_power + sim_power, 0.0)
    local_weight_sum = np.sum(local_weights, axis=1)
    localized_coherence = np.divide(
        np.sum(local_weights * coherence, axis=1),
        local_weight_sum,
        out=np.full(local_weight_sum.shape, np.nan),
        where=local_weight_sum > 0.0,
    )
    gt_local_power = np.sum(gt_power, axis=1)
    sim_local_power = np.sum(sim_power, axis=1)
    local_floor = max(
        float(np.max(gt_local_power)) * min_mode_power_fraction,
        np.finfo(np.float64).tiny,
    )
    local_log_ratio = 10.0 * np.log10(
        np.maximum(sim_local_power, local_floor)
        / np.maximum(gt_local_power, local_floor)
    )
    local_score_mask = local_weight_sum > 0.0

    return WelchCoherenceResult(
        coherence_distance=float(1.0 - weighted_coherence),
        weighted_coherence=weighted_coherence,
        gt_wave_power_coverage=float(gt_coverage),
        wave_power_ratio=float(sim_scored_power / gt_scored_power),
        welch_segments=segment_count,
        spatial_windows=int(len(space_starts)),
        eligible_modes=int(score_mask.sum()),
        total_modes=int(score_mask.size),
        temporal_frequencies_hz=frequencies,
        spatial_window_centers_bins=(
            space_starts.astype(np.float64) + spatial_window_bins / 2.0
        ),
        localized_coherence=localized_coherence,
        localized_log_power_ratio_db=local_log_ratio,
        localized_score_mask=local_score_mask,
        gt_local_wave_power=gt_local_power,
        sim_local_wave_power=sim_local_power,
    )
