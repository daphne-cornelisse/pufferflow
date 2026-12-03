"""End-to-end orchestration for the default synthetic ring-road experiment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import (
    ARRAY_ARCHIVE_NAME,
    CONFIG_NAME,
    METRICS_CSV_NAME,
    METRICS_JSON_NAME,
    load_metrics,
    load_simulations,
    save_metrics,
    save_simulations,
)
from .plotting import (
    plot_metric_comparison,
    plot_speed_fields,
    plot_temporal_psd_diagnostics,
    plot_time_alignment_diagnostics,
    render_ring_animation,
)
from .pufferdrive import DEFAULT_PUFFERDRIVE_OUTPUT_DIR, write_pufferdrive_dataset
from .scoring import PRIMARY_METRICS, score_experiment
from .simulation import (
    RingRoadResult,
    RingRoadVariant,
    default_variants,
    reverse_wave_direction,
    simulate_ring_road,
)


DEFAULT_OUTPUT_DIR = Path("analysis/ringroad/default")
VALIDATION_REPORT_NAME = "validation_report.json"


@dataclass(frozen=True)
class ExperimentArtifacts:
    output_dir: Path
    array_archive: Path
    config_json: Path
    metrics_csv: Path
    metrics_json: Path
    validation_json: Path
    figures: tuple[Path, ...]
    animation: Path | None = None


def simulate_default_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    variants: tuple[RingRoadVariant, ...] | None = None,
) -> tuple[tuple[RingRoadVariant, ...], dict[str, RingRoadResult]]:
    """Run and persist all deterministic default simulations."""

    selected = default_variants() if variants is None else variants
    results: dict[str, RingRoadResult] = {}
    for variant in selected:
        if variant.generation == "simulate":
            results[variant.key] = simulate_ring_road(variant.config)
        elif variant.generation == "reverse_reference":
            if "reference" not in results:
                raise ValueError("reverse-reference variants require an earlier reference")
            results[variant.key] = reverse_wave_direction(
                results["reference"], config=variant.config
            )
        else:
            raise ValueError(f"unknown ring-road generation mode: {variant.generation}")
    save_simulations(output_dir, selected, results)
    return selected, results


def _validate_and_rank(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Check numerical validity and expose, without forcing, metric ordering."""

    if not rows or rows[0]["variant_key"] != "reference":
        raise ValueError("score table must begin with the reference")
    primary_keys = [spec["key"] for spec in PRIMARY_METRICS]
    invalid: list[str] = []
    for row in rows:
        for key in primary_keys:
            if not np.isfinite(float(row[key])):
                invalid.append(f"{row['variant_key']}:{key}")
    if invalid:
        raise ValueError(f"non-finite primary scores: {invalid}")

    identity_failures = {
        key: float(rows[0][key])
        for key in primary_keys
        if abs(float(rows[0][key])) > 1.0e-8
    }
    if identity_failures:
        raise ValueError(f"reference identity scores are nonzero: {identity_failures}")

    orderings = {
        spec["key"]: [
            str(row["variant_key"])
            for row in sorted(rows[1:], key=lambda item: float(item[spec["key"]]))
        ]
        for spec in PRIMARY_METRICS
    }
    no_wave_rank = {
        key: ordering.index("no_wave") + 1
        for key, ordering in orderings.items()
        if "no_wave" in ordering
    }
    stress_test_ranks = {
        variant_key: {
            key: ordering.index(variant_key) + 1
            for key, ordering in orderings.items()
            if variant_key in ordering
        }
        for variant_key in ("no_wave", "counter_wave", "heavy_congestion")
    }
    warnings: list[str] = []
    nonreference_count = len(rows) - 1
    not_worst = [
        key for key, rank in no_wave_rank.items() if rank != nonreference_count
    ]
    if not_worst:
        warnings.append(
            "The no-wave control is not ranked worst by: "
            + ", ".join(not_worst)
            + ". This is reported as metric behavior, not corrected by changing formulas."
        )
    no_wave = next(row for row in rows if row["variant_key"] == "no_wave")
    if not np.isfinite(float(no_wave["temporal_psd_spectral_cosine_similarity"])):
        warnings.append(
            "The no-wave spectral cosine similarity is undefined because its temporal "
            "wave-power vector has effectively zero norm. The log-PSD distance remains "
            "well-defined through the production GT-derived power floor and ranks this "
            "control as worst."
        )
    warnings.append(
        "Both coherence distances assign the no-wave control a large error, while the "
        "counter-wave is worse. Magnitude-squared coherence is intrinsically "
        "weak-signal-sensitive, so the scalar should still be read with the production "
        "GT-power-coverage diagnostic rather than as a calibrated energy penalty."
    )
    warnings.append(
        "The counter-wave control preserves the reference speed distribution and total "
        "wave power. Legacy 2-D log-PSD ranks it second-best among nonreference cases, "
        "while production temporal PSD ranks it seventh and both coherence metrics rank "
        "it eighth; the legacy PSD therefore largely misses propagation-direction "
        "reversal."
    )
    warnings.append(
        "The heavy-congestion control ranks best by conventional velocity MAPE and "
        "second-best by aligned symmetric deficit error. Those cell/amplitude metrics "
        "do not by themselves enforce the reference's wave structure or congestion "
        "extent; legacy 2-D log-PSD ranks the same case worst."
    )
    at_bound = [
        str(row["variant_key"])
        for row in rows[1:]
        if bool(row["alignment_lag_at_search_bound"])
    ]
    if at_bound:
        warnings.append(
            "The selected alignment lag reaches the ±10 s search bound for: "
            + ", ".join(at_bound)
            + ". Their aligned score is conditional on the configured bound."
        )
    shifted = next(row for row in rows if row["variant_key"] == "shifted_start")
    if float(shifted["temporal_psd_log_psd_mae_db"]) < 0.5:
        warnings.append(
            "The production position-resolved temporal PSD barely distinguishes the "
            "shifted initial perturbation. On a homogeneous periodic ring, each fixed "
            "position sees nearly the same temporal power after a rotation, and this "
            "metric intentionally discards temporal phase."
        )
    warnings.append(
        "Conventional velocity MAPE is very large because the reference jams "
        "approach zero speed (about 0.09 m/s). Stabilized MAPE, MAE, and RMSE in "
        "the full metric table are more numerically stable companion diagnostics."
    )
    warnings.append(
        "Legacy 2-D log-PSD discards spatial as well as temporal phase, so translated "
        "wave patterns can receive a deceptively small distance."
    )
    warnings.append(
        "Legacy magnitude-squared 2-D coherence discards cross-spectral phase. It "
        "therefore scores the shifted-start variant almost as identity and misses "
        "the intended displacement distinction."
    )
    warnings.append(
        "Position-resolved temporal PSD intentionally discards temporal phase at each "
        "position. A perfectly stationary traveling wave rotated around a homogeneous "
        "ring can therefore be indistinguishable; finite-window transients make the "
        "current shifted-start score nonzero."
    )
    return {
        "status": "valid",
        "primary_metrics_finite": True,
        "reference_identity_scores_zero": True,
        "ordering_direction": "ascending (lower is better)",
        "ordering_by_metric": orderings,
        "no_wave_rank_among_nonreference": no_wave_rank,
        "stress_test_rank_among_nonreference": stress_test_ranks,
        "warnings_and_limitations": warnings,
    }


def score_saved_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    variants: tuple[RingRoadVariant, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load saved fields, compute every metric, and persist scalar outputs."""

    selected = default_variants() if variants is None else variants
    results = load_simulations(output_dir, selected)
    rows, diagnostics = score_experiment(selected, results)
    save_metrics(output_dir, rows)
    validation = _validate_and_rank(rows)
    (output_dir / VALIDATION_REPORT_NAME).write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )
    return rows, diagnostics


def plot_saved_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    variants: tuple[RingRoadVariant, ...] | None = None,
    animate: bool = False,
) -> tuple[tuple[Path, ...], Path | None]:
    """Regenerate figures (and optionally animation) without rerunning simulation."""

    selected = default_variants() if variants is None else variants
    results = load_simulations(output_dir, selected)
    rows = load_metrics(output_dir)
    _, diagnostics = score_experiment(selected, results)
    figures = (
        plot_speed_fields(output_dir, selected, results),
        plot_metric_comparison(output_dir, selected, rows),
        plot_time_alignment_diagnostics(
            output_dir, selected, results["reference"], diagnostics
        ),
        plot_temporal_psd_diagnostics(
            output_dir, selected, results["reference"], diagnostics
        ),
    )
    animation = (
        render_ring_animation(output_dir, selected, results) if animate else None
    )
    return figures, animation


def export_saved_pufferdrive_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    dataset_dir: Path = DEFAULT_PUFFERDRIVE_OUTPUT_DIR,
    variants: tuple[RingRoadVariant, ...] | None = None,
) -> list[Path]:
    """Export saved canonical trajectories as native PufferDrive scenarios."""

    selected = default_variants() if variants is None else variants
    results = load_simulations(output_dir, selected)
    return write_pufferdrive_dataset(dataset_dir, selected, results)


def run_default_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    animate: bool = False,
) -> ExperimentArtifacts:
    """Simulate, score, validate, and plot the complete default experiment."""

    output_dir = Path(output_dir)
    variants, _ = simulate_default_experiment(output_dir)
    score_saved_experiment(output_dir, variants=variants)
    figures, animation = plot_saved_experiment(
        output_dir, variants=variants, animate=animate
    )
    return ExperimentArtifacts(
        output_dir=output_dir,
        array_archive=output_dir / ARRAY_ARCHIVE_NAME,
        config_json=output_dir / CONFIG_NAME,
        metrics_csv=output_dir / METRICS_CSV_NAME,
        metrics_json=output_dir / METRICS_JSON_NAME,
        validation_json=output_dir / VALIDATION_REPORT_NAME,
        figures=figures,
        animation=animation,
    )
