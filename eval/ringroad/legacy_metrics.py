"""Legacy spectral metrics extracted from ``synth_ringroad.ipynb``."""

from __future__ import annotations

import numpy as np


def legacy_2d_log_psd_distance(
    reference_speed_kmh: np.ndarray, candidate_speed_kmh: np.ndarray
) -> float:
    """Notebook 2-D log-power RMSE, with a temporal-only Hann window."""

    reference = np.asarray(reference_speed_kmh, dtype=np.float64)
    candidate = np.asarray(candidate_speed_kmh, dtype=np.float64)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("speed fields must be equally shaped position-time arrays")
    temporal_window = np.hanning(reference.shape[1])[None, :]

    def log_power(field: np.ndarray) -> np.ndarray:
        transform = np.fft.fft2((field - np.mean(field)) * temporal_window)
        return np.log1p(np.square(np.abs(transform)))

    delta = log_power(candidate) - log_power(reference)
    return float(np.sqrt(np.mean(np.square(delta))))


def legacy_2d_coherence_distance(
    reference_speed_kmh: np.ndarray,
    candidate_speed_kmh: np.ndarray,
    *,
    window_time_bins: int = 50,
    step_time_bins: int = 15,
) -> float:
    """Notebook Welch-style ``1 - coherence`` over 2-D FFT windows."""

    reference = np.asarray(reference_speed_kmh, dtype=np.float64)
    candidate = np.asarray(candidate_speed_kmh, dtype=np.float64)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("speed fields must be equally shaped position-time arrays")
    if window_time_bins < 2 or window_time_bins > reference.shape[1]:
        raise ValueError("window_time_bins must fit within the field")
    if step_time_bins < 1:
        raise ValueError("step_time_bins must be positive")

    position_bins = reference.shape[0]
    window = np.hanning(window_time_bins)[None, :]
    reference_power = np.zeros((position_bins, window_time_bins))
    candidate_power = np.zeros_like(reference_power)
    cross_power = np.zeros(reference_power.shape, dtype=np.complex128)
    segment_count = 0
    for start in range(
        0, reference.shape[1] - window_time_bins + 1, step_time_bins
    ):
        reference_segment = reference[:, start : start + window_time_bins]
        candidate_segment = candidate[:, start : start + window_time_bins]
        reference_fft = np.fft.fft2(
            (reference_segment - np.mean(reference_segment)) * window
        )
        candidate_fft = np.fft.fft2(
            (candidate_segment - np.mean(candidate_segment)) * window
        )
        reference_power += np.square(np.abs(reference_fft))
        candidate_power += np.square(np.abs(candidate_fft))
        cross_power += reference_fft * np.conj(candidate_fft)
        segment_count += 1
    if segment_count == 0:
        raise ValueError("coherence configuration produced no Welch segments")

    coherence = np.square(np.abs(cross_power)) / (
        reference_power * candidate_power + 1.0e-12
    )
    weights = reference_power + candidate_power
    total_weight = float(np.sum(weights))
    if total_weight <= np.finfo(np.float64).eps:
        raise ValueError("speed fields contain insufficient spectral power")
    weighted_coherence = float(np.sum(coherence * weights) / total_weight)
    return 1.0 - weighted_coherence
