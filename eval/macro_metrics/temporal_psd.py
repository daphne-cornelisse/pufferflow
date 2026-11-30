"""Position-resolved temporal power spectra for optional wave evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wave_fields import free_flow_reference, speed_deficit


@dataclass(frozen=True)
class TemporalPSDResult:
    """Scalar spectral scores and position-frequency diagnostics."""

    log_psd_mae_db: float
    log_psd_rmse_db: float
    spectral_cosine_similarity: float
    wave_band_power_ratio: float
    eligible_positions: int
    total_positions: int
    scored_frequency_position_bins: int
    total_frequency_position_bins: int
    frequencies_hz: np.ndarray
    gt_log_psd_db: np.ndarray
    sim_log_psd_db: np.ndarray
    score_mask: np.ndarray
    position_log_psd_mae_db: np.ndarray
    gt_position_wave_power: np.ndarray
    sim_position_wave_power: np.ndarray

    def summary(self) -> dict[str, float | int]:
        """JSON-friendly scalar metrics, excluding diagnostic arrays."""
        return {
            "log_psd_mae_db": self.log_psd_mae_db,
            "log_psd_rmse_db": self.log_psd_rmse_db,
            "spectral_cosine_similarity": self.spectral_cosine_similarity,
            "wave_band_power_ratio": self.wave_band_power_ratio,
            "eligible_positions": self.eligible_positions,
            "total_positions": self.total_positions,
            "scored_frequency_position_bins": self.scored_frequency_position_bins,
            "total_frequency_position_bins": self.total_frequency_position_bins,
            "position_coverage": self.eligible_positions / self.total_positions,
            "spectral_bin_coverage": (
                self.scored_frequency_position_bins
                / self.total_frequency_position_bins
            ),
        }


def _window_values(count: int, window: str) -> np.ndarray:
    if window == "hann":
        return np.hanning(count)
    if window == "none":
        return np.ones(count, dtype=np.float64)
    raise ValueError("temporal window must be 'hann' or 'none'")


def _temporal_power(
    deficit: np.ndarray, time_bin_seconds: float, window: str
) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(deficit).all():
        raise ValueError("temporal PSD requires finite smoothed speed fields")
    count = deficit.shape[1]
    weights = _window_values(count, window)
    normalization = float(np.square(weights).sum())
    if normalization <= np.finfo(np.float64).eps:
        raise ValueError("temporal field is too short for the requested window")
    detrended = deficit - deficit.mean(axis=1, keepdims=True)
    transform = np.fft.rfft(detrended * weights[None, :], axis=1)
    power = np.square(np.abs(transform)) / normalization
    frequencies = np.fft.rfftfreq(count, d=time_bin_seconds)
    return frequencies, power


def compare_position_temporal_psd(
    ground_truth_speed: np.ndarray,
    simulated_speed: np.ndarray,
    *,
    time_bin_seconds: float = 1.0,
    reference_quantile: float = 0.9,
    max_frequency_hz: float = 0.25,
    temporal_window: str = "hann",
    min_position_power_fraction: float = 0.01,
    log_power_floor_fraction: float = 1.0e-6,
) -> TemporalPSDResult:
    """Compare temporal spectra at identical roadway positions.

    Time phase is discarded independently at every position, while the
    position axis is retained.  Positions are scored when either GT or the
    simulation has wave-band power above a GT-derived threshold, so strong
    extra simulated oscillations are not ignored.  The shared log-power floor
    prevents wave-free numerical noise from dominating the distance.
    """
    ground_truth_speed = np.asarray(ground_truth_speed, dtype=np.float64)
    simulated_speed = np.asarray(simulated_speed, dtype=np.float64)
    if ground_truth_speed.shape != simulated_speed.shape or ground_truth_speed.ndim != 2:
        raise ValueError("GT and simulation must be equally shaped position-time fields")
    if time_bin_seconds <= 0.0:
        raise ValueError("time-bin duration must be positive")
    nyquist = 0.5 / time_bin_seconds
    if not 0.0 < max_frequency_hz <= nyquist:
        raise ValueError("maximum frequency must be in (0, Nyquist]")
    if not 0.0 <= min_position_power_fraction <= 1.0:
        raise ValueError("minimum position power fraction must be in [0, 1]")
    if not 0.0 < log_power_floor_fraction < 1.0:
        raise ValueError("log-power floor fraction must be in (0, 1)")

    reference = free_flow_reference(ground_truth_speed, quantile=reference_quantile)
    gt_deficit = speed_deficit(ground_truth_speed, reference)
    sim_deficit = speed_deficit(simulated_speed, reference)
    frequencies, gt_power = _temporal_power(
        gt_deficit, time_bin_seconds, temporal_window
    )
    sim_frequencies, sim_power = _temporal_power(
        sim_deficit, time_bin_seconds, temporal_window
    )
    if not np.array_equal(frequencies, sim_frequencies):
        raise AssertionError("GT and simulation produced different frequency grids")
    frequency_mask = (frequencies > 0.0) & (frequencies <= max_frequency_hz)
    if not np.any(frequency_mask):
        raise ValueError("frequency band contains no nonzero FFT bins")
    frequencies = frequencies[frequency_mask]
    gt_power = gt_power[:, frequency_mask]
    sim_power = sim_power[:, frequency_mask]
    gt_position_power = gt_power.sum(axis=1)
    sim_position_power = sim_power.sum(axis=1)
    maximum_gt_position_power = float(gt_position_power.max())
    maximum_gt_bin_power = float(gt_power.max())
    if maximum_gt_position_power <= np.finfo(np.float64).eps:
        raise ValueError("ground truth has insufficient temporal wave power")
    position_threshold = min_position_power_fraction * maximum_gt_position_power
    eligible_positions = (
        (gt_position_power >= position_threshold)
        | (sim_position_power >= position_threshold)
    )
    score_mask = np.broadcast_to(
        eligible_positions[:, None], gt_power.shape
    ).copy()
    floor = max(
        maximum_gt_bin_power * log_power_floor_fraction,
        np.finfo(np.float64).tiny,
    )
    gt_log_psd = 10.0 * np.log10(np.maximum(gt_power, floor))
    sim_log_psd = 10.0 * np.log10(np.maximum(sim_power, floor))
    log_delta = sim_log_psd[score_mask] - gt_log_psd[score_mask]
    gt_scored_power = gt_power[score_mask]
    sim_scored_power = sim_power[score_mask]
    denominator = float(
        np.linalg.norm(gt_scored_power) * np.linalg.norm(sim_scored_power)
    )
    spectral_cosine = (
        float(np.dot(gt_scored_power, sim_scored_power) / denominator)
        if denominator > np.finfo(np.float64).eps
        else float("nan")
    )
    gt_wave_power = float(gt_scored_power.sum())
    wave_power_ratio = (
        float(sim_scored_power.sum() / gt_wave_power)
        if gt_wave_power > np.finfo(np.float64).eps
        else float("nan")
    )
    position_mae = np.full(gt_power.shape[0], np.nan, dtype=np.float64)
    position_mae[eligible_positions] = np.mean(
        np.abs(sim_log_psd[eligible_positions] - gt_log_psd[eligible_positions]),
        axis=1,
    )
    return TemporalPSDResult(
        log_psd_mae_db=float(np.mean(np.abs(log_delta))),
        log_psd_rmse_db=float(np.sqrt(np.mean(np.square(log_delta)))),
        spectral_cosine_similarity=spectral_cosine,
        wave_band_power_ratio=wave_power_ratio,
        eligible_positions=int(eligible_positions.sum()),
        total_positions=gt_power.shape[0],
        scored_frequency_position_bins=int(score_mask.sum()),
        total_frequency_position_bins=int(score_mask.size),
        frequencies_hz=frequencies,
        gt_log_psd_db=gt_log_psd,
        sim_log_psd_db=sim_log_psd,
        score_mask=score_mask,
        position_log_psd_mae_db=position_mae,
        gt_position_wave_power=gt_position_power,
        sim_position_wave_power=sim_position_power,
    )
