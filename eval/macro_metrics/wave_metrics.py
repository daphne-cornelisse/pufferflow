#!/usr/bin/env python3
"""Score saved speed fields with optional, position-sensitive wave metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .temporal_psd import TemporalPSDResult, compare_position_temporal_psd
from .time_alignment import TimeAlignmentResult, align_speed_fields
from .welch_coherence import (
    WelchCoherenceResult,
    compare_localized_welch_coherence,
)


METRICS = ("time_alignment", "temporal_psd", "welch_coherence")
DIRECTIONS = {"wb": "westbound", "eb": "eastbound"}


def _distribution(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"count": 0}
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "median": float(np.median(finite)),
        "minimum": float(np.min(finite)),
        "maximum": float(np.max(finite)),
        "p05": float(np.quantile(finite, 0.05)),
        "p95": float(np.quantile(finite, 0.95)),
    }


def _load_mape(
    summary_path: Path | None,
    *,
    direction_name: str,
    rollout_count: int,
    scene: int | None,
    checkpoint: str | None,
) -> dict[int, float]:
    if summary_path is None or not summary_path.is_file():
        return {}
    with summary_path.open() as file:
        payload = json.load(file)
    output: dict[int, float] = {}
    for row in payload.get("rollout_metrics", []):
        if row.get("mode") != "smoothed":
            continue
        if scene is not None and int(row.get("scene", -1)) != scene:
            continue
        if checkpoint is not None and row.get("checkpoint") != checkpoint:
            continue
        rollout = int(row["rollout"])
        if rollout >= rollout_count:
            continue
        direction = row.get("by_direction", {}).get(direction_name, {})
        value = direction.get("mape_percent")
        if value is not None:
            output[rollout] = float(value)
    return output


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in METRICS:
        matching = [row[metric] for row in rows if metric in row]
        if not matching:
            continue
        scalar_keys = [
            key
            for key, value in matching[0].items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        output[metric] = {
            key: _distribution([float(item[key]) for item in matching])
            for key in scalar_keys
        }
        boolean_keys = [key for key, value in matching[0].items() if isinstance(value, bool)]
        for key in boolean_keys:
            true_count = sum(bool(item[key]) for item in matching)
            output[metric][key] = {
                "count": len(matching),
                "true_count": true_count,
                "fraction": true_count / len(matching),
            }
    mape = [float(row["velocity_mape_percent"]) for row in rows if "velocity_mape_percent" in row]
    if mape:
        output["velocity_mape_percent"] = _distribution(mape)
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    flat_rows = []
    for row in rows:
        flat: dict[str, Any] = {"rollout": row["rollout"]}
        if "velocity_mape_percent" in row:
            flat["velocity_mape_percent"] = row["velocity_mape_percent"]
        for metric in METRICS:
            for key, value in row.get(metric, {}).items():
                flat[f"{metric}.{key}"] = value
        flat_rows.append(flat)
    fieldnames = []
    for row in flat_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def _default_output_prefix(fields_path: Path, direction: str) -> Path:
    stem = fields_path.stem
    if stem.endswith("_fields"):
        stem = stem[: -len("_fields")]
    return fields_path.parent / f"{stem}_{direction}_wave_metrics"


def _field_identity(fields_path: Path) -> tuple[int | None, str | None, str]:
    """Infer the scene and checkpoint written by velocity_mape.py."""
    stem = fields_path.stem.removesuffix("_fields")
    if not stem.startswith("scene") or "_" not in stem:
        return None, None, "Scene"
    scene_token, checkpoint = stem.split("_", 1)
    scene_text = scene_token.removeprefix("scene")
    try:
        scene = int(scene_text)
    except ValueError:
        return None, checkpoint, f"Scene {scene_text}"
    return scene, checkpoint, f"Scene {scene}"


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from .wave_plotting import (
        plot_temporal_psd_diagnostics,
        plot_time_alignment_diagnostics,
        plot_wave_metric_summary,
        plot_welch_coherence_diagnostics,
    )

    with np.load(args.fields) as archive:
        field_key = f"sim_smoothed_{args.direction}"
        truth_key = f"gt_smoothed_{args.direction}"
        if field_key not in archive or truth_key not in archive:
            raise KeyError(f"Saved archive does not contain {truth_key!r} and {field_key!r}")
        ground_truth = np.asarray(archive[truth_key], dtype=np.float64)
        simulations = np.asarray(archive[field_key], dtype=np.float64)
        time_edges = np.asarray(archive["time_edges"], dtype=np.float64)
        position_edges = np.asarray(archive["position_edges"], dtype=np.float64)
    if simulations.ndim != 3 or simulations.shape[1:] != ground_truth.shape:
        raise ValueError("Expected simulation fields with rollout-position-time dimensions")
    time_widths = np.diff(time_edges)
    if not np.allclose(time_widths, time_widths[0]):
        raise ValueError("Wave metrics require uniformly spaced time bins")
    time_bin_seconds = float(time_widths[0])
    if not np.isfinite(ground_truth).all() or not np.isfinite(simulations).all():
        raise ValueError(
            "Wave metrics require finite smoothed fields; use the saved smoothed arrays"
        )

    scene, checkpoint, scene_label = _field_identity(args.fields)
    summary_path = args.summary_json
    if summary_path is None:
        candidate = args.fields.parent / "summary.json"
        summary_path = candidate if candidate.is_file() else None
    direction_name = DIRECTIONS[args.direction]
    mape_by_rollout = _load_mape(
        summary_path,
        direction_name=direction_name,
        rollout_count=simulations.shape[0],
        scene=scene,
        checkpoint=checkpoint,
    )
    time_results: list[TimeAlignmentResult] = []
    psd_results: list[TemporalPSDResult] = []
    coherence_results: list[WelchCoherenceResult] = []
    rows: list[dict[str, Any]] = []
    for rollout, simulation in enumerate(simulations):
        row: dict[str, Any] = {"rollout": rollout}
        if rollout in mape_by_rollout:
            row["velocity_mape_percent"] = mape_by_rollout[rollout]
        if "time_alignment" in args.metrics:
            result = align_speed_fields(
                ground_truth,
                simulation,
                time_bin_seconds=time_bin_seconds,
                max_lag_seconds=args.max_lag_seconds,
                reference_quantile=args.reference_quantile,
            )
            time_results.append(result)
            row["time_alignment"] = result.summary()
        if "temporal_psd" in args.metrics:
            result = compare_position_temporal_psd(
                ground_truth,
                simulation,
                time_bin_seconds=time_bin_seconds,
                reference_quantile=args.reference_quantile,
                max_frequency_hz=args.max_frequency_hz,
                temporal_window=args.temporal_window,
                min_position_power_fraction=args.min_position_power_fraction,
                log_power_floor_fraction=args.log_power_floor_fraction,
            )
            psd_results.append(result)
            row["temporal_psd"] = result.summary()
        if "welch_coherence" in args.metrics:
            result = compare_localized_welch_coherence(
                ground_truth,
                simulation,
                time_bin_seconds=time_bin_seconds,
                reference_quantile=args.reference_quantile,
                max_frequency_hz=args.max_frequency_hz,
                temporal_window_seconds=args.coherence_window_seconds,
                temporal_step_seconds=args.coherence_step_seconds,
                spatial_window_bins=args.coherence_spatial_window_bins,
                spatial_step_bins=args.coherence_spatial_step_bins,
                min_mode_power_fraction=args.coherence_min_mode_power_fraction,
            )
            coherence_results.append(result)
            row["welch_coherence"] = result.summary()
        rows.append(row)

    output_prefix = args.output_prefix or _default_output_prefix(
        args.fields, args.direction
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    csv_path = output_prefix.with_suffix(".csv")
    checkpoint_label = checkpoint or args.fields.stem.removesuffix("_fields")
    result_payload: dict[str, Any] = {
        "protocol": {
            "fields": str(args.fields),
            "direction": direction_name,
            "field_mode": "smoothed",
            "rollouts": int(simulations.shape[0]),
            "time_bin_seconds": time_bin_seconds,
            "position_bin_meters": float(np.median(np.diff(position_edges))),
            "metrics": list(args.metrics),
            "reference_quantile": args.reference_quantile,
            "max_lag_seconds": args.max_lag_seconds,
            "lag_convention": "positive means simulation occurred later than GT",
            "max_frequency_hz": args.max_frequency_hz,
            "temporal_window": args.temporal_window,
            "min_position_power_fraction": args.min_position_power_fraction,
            "log_power_floor_fraction": args.log_power_floor_fraction,
            "coherence_window_seconds": args.coherence_window_seconds,
            "coherence_step_seconds": args.coherence_step_seconds,
            "coherence_spatial_window_bins": args.coherence_spatial_window_bins,
            "coherence_spatial_step_bins": args.coherence_spatial_step_bins,
            "coherence_min_mode_power_fraction": (
                args.coherence_min_mode_power_fraction
            ),
            "coherence_definition": (
                "position-localized Welch 2-D magnitude-squared coherence; "
                "distance = 1 - power-weighted coherence"
            ),
            "spatial_alignment": "fixed; position is never shifted",
        },
        "aggregate": _aggregate(rows),
        "rollout_metrics": rows,
        "outputs": {"json": str(json_path), "csv": str(csv_path)},
    }
    if summary_path is not None:
        result_payload["protocol"]["velocity_mape_summary"] = str(summary_path)

    representative: dict[str, dict[str, int]] = {}
    if not args.no_plots:
        summary_figure = Path(f"{output_prefix}_summary.png")
        plot_wave_metric_summary(
            rows,
            summary_figure,
            direction_name=direction_name,
            checkpoint=checkpoint_label,
            scene_label=scene_label,
        )
        result_payload["outputs"]["summary_figure"] = str(summary_figure)
        rollout_ids = list(range(simulations.shape[0]))
        if time_results:
            alignment_figure = Path(f"{output_prefix}_time_alignment.png")
            representative["time_alignment"] = plot_time_alignment_diagnostics(
                time_results,
                alignment_figure,
                rollout_ids=rollout_ids,
                ground_truth_speed=ground_truth,
                simulated_speed=simulations,
                time_edges=time_edges,
                position_edges=position_edges,
                reference_quantile=args.reference_quantile,
            )
            result_payload["outputs"]["time_alignment_figure"] = str(alignment_figure)
        if psd_results:
            psd_figure = Path(f"{output_prefix}_temporal_psd.png")
            representative["temporal_psd"] = plot_temporal_psd_diagnostics(
                psd_results,
                psd_figure,
                rollout_ids=rollout_ids,
                ground_truth_speed=ground_truth,
                simulated_speed=simulations,
                time_edges=time_edges,
                position_edges=position_edges,
            )
            result_payload["outputs"]["temporal_psd_figure"] = str(psd_figure)
        if coherence_results:
            coherence_figure = Path(f"{output_prefix}_welch_coherence.png")
            representative["welch_coherence"] = plot_welch_coherence_diagnostics(
                coherence_results,
                coherence_figure,
                rollout_ids=rollout_ids,
                ground_truth_speed=ground_truth,
                simulated_speed=simulations,
                time_edges=time_edges,
                position_edges=position_edges,
            )
            result_payload["outputs"]["welch_coherence_figure"] = str(
                coherence_figure
            )
    result_payload["representative"] = representative
    with json_path.open("w") as file:
        json.dump(result_payload, file, indent=2)
        file.write("\n")
    _write_csv(csv_path, rows)
    return result_payload


def parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "fields", type=Path, help="Saved *_fields.npz archive from velocity_mape.py"
    )
    argument_parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRICS,
        default=list(METRICS),
        help="Independent metrics to calculate (default: both)",
    )
    argument_parser.add_argument("--direction", choices=tuple(DIRECTIONS), default="wb")
    argument_parser.add_argument(
        "--summary-json",
        type=Path,
        help="Optional velocity-MAPE summary; defaults to summary.json beside the fields",
    )
    argument_parser.add_argument("--output-prefix", type=Path)
    argument_parser.add_argument("--max-lag-seconds", type=float, default=10.0)
    argument_parser.add_argument("--reference-quantile", type=float, default=0.9)
    argument_parser.add_argument("--max-frequency-hz", type=float, default=0.25)
    argument_parser.add_argument(
        "--temporal-window", choices=("hann", "none"), default="hann"
    )
    argument_parser.add_argument(
        "--min-position-power-fraction", type=float, default=0.01
    )
    argument_parser.add_argument("--log-power-floor-fraction", type=float, default=1.0e-6)
    argument_parser.add_argument("--coherence-window-seconds", type=float, default=20.0)
    argument_parser.add_argument("--coherence-step-seconds", type=float, default=5.0)
    argument_parser.add_argument(
        "--coherence-spatial-window-bins", type=int, default=16
    )
    argument_parser.add_argument(
        "--coherence-spatial-step-bins", type=int, default=8
    )
    argument_parser.add_argument(
        "--coherence-min-mode-power-fraction", type=float, default=1.0e-4
    )
    argument_parser.add_argument("--no-plots", action="store_true")
    return argument_parser


def main() -> None:
    args = parser().parse_args()
    result = evaluate(args)
    print(json.dumps(result["aggregate"], indent=2))
    for name, path in result["outputs"].items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
