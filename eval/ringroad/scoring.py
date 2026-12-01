"""Scoring adapters for production and legacy ring-road macro metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from eval.macro_metrics.speed_field import SpeedField, velocity_error
from eval.macro_metrics.temporal_psd import (
    TemporalPSDResult,
    compare_position_temporal_psd,
)
from eval.macro_metrics.time_alignment import TimeAlignmentResult, align_speed_fields
from eval.macro_metrics.welch_coherence import (
    WelchCoherenceResult,
    compare_localized_welch_coherence,
)

from .legacy_metrics import (
    legacy_2d_coherence_distance,
    legacy_2d_log_psd_distance,
)
from .simulation import RingRoadResult, RingRoadVariant


@dataclass(frozen=True)
class VariantDiagnostics:
    """Array-valued diagnostics retained separately from scalar score tables."""

    alignment: TimeAlignmentResult
    temporal_psd: TemporalPSDResult
    welch_coherence: WelchCoherenceResult


def _prefix(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def score_variant(
    reference: RingRoadResult,
    candidate: RingRoadResult,
    variant: RingRoadVariant,
    *,
    maximum_alignment_lag_s: float = 10.0,
) -> tuple[dict[str, Any], VariantDiagnostics]:
    """Score one field with every retained production and legacy metric."""

    if reference.speed_mps.shape != candidate.speed_mps.shape:
        raise ValueError("reference and candidate speed fields must share a grid")
    if not np.array_equal(reference.time_s, candidate.time_s):
        raise ValueError("reference and candidate time grids differ")
    if not np.array_equal(reference.position_m, candidate.position_m):
        raise ValueError("reference and candidate position grids differ")

    count = np.ones(reference.speed_mps.shape, dtype=np.int64)
    velocity = velocity_error(
        SpeedField(reference.speed_mps, count),
        SpeedField(candidate.speed_mps, count),
    )
    alignment = align_speed_fields(
        reference.speed_mps,
        candidate.speed_mps,
        time_bin_seconds=reference.config.sample_interval_s,
        max_lag_seconds=maximum_alignment_lag_s,
    )
    temporal_psd = compare_position_temporal_psd(
        reference.speed_mps,
        candidate.speed_mps,
        time_bin_seconds=reference.config.sample_interval_s,
    )
    welch_coherence = compare_localized_welch_coherence(
        reference.speed_mps,
        candidate.speed_mps,
        time_bin_seconds=reference.config.sample_interval_s,
    )
    record: dict[str, Any] = {
        "variant_key": variant.key,
        "variant_label": variant.label,
        "variant_description": variant.description,
        "generation": variant.generation,
        "is_reference": variant.key == "reference",
        "wave_count": variant.config.wave_count,
        "maximum_speed_mps": variant.config.maximum_speed_mps,
        "perturbation_phase_rad": variant.config.perturbation_phase_rad,
        "perturbation_amplitude_m": variant.config.perturbation_amplitude_m,
        "sensitivity_per_s": variant.config.resolved_sensitivity(),
        "minimum_field_speed_mps": float(np.min(candidate.speed_mps)),
        "maximum_field_speed_mps": float(np.max(candidate.speed_mps)),
    }
    record.update(_prefix("velocity", velocity))
    record.update(_prefix("alignment", alignment.summary()))
    record.update(_prefix("temporal_psd", temporal_psd.summary()))
    record.update(_prefix("welch_coherence", welch_coherence.summary()))
    record["legacy_2d_log_psd_rmse"] = legacy_2d_log_psd_distance(
        reference.speed_kmh, candidate.speed_kmh
    )
    record["legacy_2d_coherence_distance"] = legacy_2d_coherence_distance(
        reference.speed_kmh, candidate.speed_kmh
    )
    return record, VariantDiagnostics(
        alignment=alignment,
        temporal_psd=temporal_psd,
        welch_coherence=welch_coherence,
    )


def score_experiment(
    variants: tuple[RingRoadVariant, ...],
    results: dict[str, RingRoadResult],
    *,
    maximum_alignment_lag_s: float = 10.0,
) -> tuple[list[dict[str, Any]], dict[str, VariantDiagnostics]]:
    """Score all variants against the first, reference variant."""

    if not variants or variants[0].key != "reference":
        raise ValueError("the first variant must be the reference")
    reference = results[variants[0].key]
    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, VariantDiagnostics] = {}
    for variant in variants:
        row, variant_diagnostics = score_variant(
            reference,
            results[variant.key],
            variant,
            maximum_alignment_lag_s=maximum_alignment_lag_s,
        )
        rows.append(row)
        diagnostics[variant.key] = variant_diagnostics
    return rows, diagnostics


PRIMARY_METRICS: tuple[dict[str, str], ...] = (
    {
        "key": "velocity_mape_percent",
        "title": "Production velocity error",
        "label": "Conventional MAPE (%)  ↓ better",
    },
    {
        "key": "alignment_symmetric_deficit_error_percent",
        "title": "Production bounded time alignment",
        "label": "Symmetric deficit error (%)  ↓ better",
    },
    {
        "key": "temporal_psd_log_psd_mae_db",
        "title": "Production position-resolved PSD",
        "label": "Log-PSD MAE (dB)  ↓ better",
    },
    {
        "key": "welch_coherence_coherence_distance",
        "title": "Production localized Welch coherence",
        "label": "1 − weighted coherence  ↓ better",
    },
    {
        "key": "legacy_2d_log_psd_rmse",
        "title": "Legacy 2-D log-PSD",
        "label": "Log-power RMSE (not dB)  ↓ better",
    },
    {
        "key": "legacy_2d_coherence_distance",
        "title": "Legacy Welch 2-D coherence",
        "label": "1 − weighted coherence  ↓ better",
    },
)
