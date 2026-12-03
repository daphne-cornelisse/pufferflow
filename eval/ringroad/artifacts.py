"""Persistence helpers for reproducible ring-road experiment artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .simulation import RingRoadResult, RingRoadVariant


ARRAY_ARCHIVE_NAME = "ringroad_arrays.npz"
CONFIG_NAME = "experiment_config.json"
METRICS_CSV_NAME = "metrics.csv"
METRICS_JSON_NAME = "metrics.json"


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def save_simulations(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
    results: dict[str, RingRoadResult],
) -> Path:
    """Save fields and trajectories in one compressed, reloadable archive."""

    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = [results[variant.key] for variant in variants]
    archive_path = output_dir / ARRAY_ARCHIVE_NAME
    np.savez_compressed(
        archive_path,
        variant_keys=np.array([variant.key for variant in variants]),
        variant_labels=np.array([variant.label for variant in variants]),
        time_s=ordered[0].time_s,
        position_m=ordered[0].position_m,
        speed_mps=np.stack([result.speed_mps for result in ordered]),
        trajectory_time_s=ordered[0].trajectory_time_s,
        trajectory_position_m=np.stack(
            [result.trajectory_position_m for result in ordered]
        ),
        trajectory_speed_mps=np.stack(
            [result.trajectory_speed_mps for result in ordered]
        ),
    )
    config_payload = {
        "format_version": 2,
        "speed_units": "m/s",
        "position_units": "m",
        "time_units": "s",
        "variants": [
            {
                "key": variant.key,
                "label": variant.label,
                "description": variant.description,
                "generation": variant.generation,
                "config": variant.config.to_dict(),
            }
            for variant in variants
        ],
    }
    (output_dir / CONFIG_NAME).write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )
    return archive_path


def load_simulations(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
) -> dict[str, RingRoadResult]:
    """Load an archive and verify that it matches the requested variants."""

    archive_path = output_dir / ARRAY_ARCHIVE_NAME
    with np.load(archive_path, allow_pickle=False) as archive:
        keys = [str(value) for value in archive["variant_keys"]]
        expected = [variant.key for variant in variants]
        if keys != expected:
            raise ValueError(f"archive variants {keys} do not match expected {expected}")
        time_s = archive["time_s"].copy()
        position_m = archive["position_m"].copy()
        speed = archive["speed_mps"].copy()
        trajectory_time_s = archive["trajectory_time_s"].copy()
        trajectory_position = archive["trajectory_position_m"].copy()
        trajectory_speed = archive["trajectory_speed_mps"].copy()
    return {
        variant.key: RingRoadResult(
            config=variant.config,
            time_s=time_s.copy(),
            position_m=position_m.copy(),
            speed_mps=speed[index],
            trajectory_time_s=trajectory_time_s.copy(),
            trajectory_position_m=trajectory_position[index],
            trajectory_speed_mps=trajectory_speed[index],
        )
        for index, variant in enumerate(variants)
    }


def save_metrics(output_dir: Path, rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Write the complete scalar metric table as CSV and structured JSON."""

    output_dir.mkdir(parents=True, exist_ok=True)
    normalized = [
        {key: _json_value(value) for key, value in row.items()} for row in rows
    ]
    csv_path = output_dir / METRICS_CSV_NAME
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(normalized[0]))
        writer.writeheader()
        writer.writerows(normalized)
    json_path = output_dir / METRICS_JSON_NAME
    json_path.write_text(
        json.dumps({"format_version": 1, "metrics": normalized}, indent=2) + "\n",
        encoding="utf-8",
    )
    return csv_path, json_path


def load_metrics(output_dir: Path) -> list[dict[str, Any]]:
    payload = json.loads((output_dir / METRICS_JSON_NAME).read_text(encoding="utf-8"))
    if payload.get("format_version") != 1:
        raise ValueError("unsupported ring-road metrics format")
    return payload["metrics"]
