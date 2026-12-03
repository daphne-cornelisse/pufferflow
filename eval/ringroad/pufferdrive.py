"""PufferDrive export and evaluation adapters for synthetic ring roads."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from utils.common import (
    DRIVE_LOG_MAX,
    LANE_SURFACE_STREET,
    ROAD_EDGE_BOUNDARY,
    SAMPLE_HZ,
    validate_scenario,
    write_log_binary,
    write_sdc_index,
)
from utils.dynamics import (
    ACCEL_MAX,
    ACCEL_MIN,
    NUM_ACCEL_BINS,
    NUM_STEER_BINS,
    STEER_MAX,
    bin_center,
    quantize_bin,
)

from .scoring import VariantDiagnostics, score_variant
from .simulation import RingRoadResult, RingRoadVariant


DEFAULT_PUFFERDRIVE_OUTPUT_DIR = Path("analysis/ringroad/pufferdrive")
RING_ROAD_STEP_M = 5.0
LANE_WIDTH_M = 3.7
VEHICLE_WIDTH_M = 1.8
INITIAL_GOAL_AHEAD_M = 10.0
CURVATURE_STEER_BIN_OFFSET = 2


def _point(x: float, y: float, z: float = 0.0) -> dict[str, float]:
    return {"x": float(x), "y": float(y), "z": float(z)}


def variant_direction(variant: RingRoadVariant) -> int:
    """Return +1 for counterclockwise travel and -1 for the reflection case."""

    return -1 if variant.generation == "reverse_reference" else 1


def ring_to_cartesian(
    position_m: np.ndarray | float,
    circumference_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map periodic longitudinal position to a circle centered at the origin."""

    position = np.asarray(position_m, dtype=np.float64)
    radius = circumference_m / (2.0 * np.pi)
    theta = 2.0 * np.pi * position / circumference_m
    return radius * np.cos(theta), radius * np.sin(theta)


def cartesian_to_ring(
    x_m: np.ndarray | float,
    y_m: np.ndarray | float,
    circumference_m: float,
) -> np.ndarray:
    """Project Cartesian positions onto periodic coordinate ``s in [0, L)``."""

    theta = np.mod(
        np.arctan2(
            np.asarray(y_m, dtype=np.float64),
            np.asarray(x_m, dtype=np.float64),
        ),
        2.0 * np.pi,
    )
    return theta * circumference_m / (2.0 * np.pi)


def _circle_geometry(
    radius_m: float,
    circumference_m: float,
    direction: int,
    spacing_m: float = RING_ROAD_STEP_M,
) -> list[dict[str, float]]:
    segments = max(8, int(math.ceil(circumference_m / spacing_m)))
    theta = direction * np.linspace(0.0, 2.0 * np.pi, segments + 1)
    return [
        _point(radius_m * np.cos(value), radius_m * np.sin(value))
        for value in theta
    ]


def circular_roads(
    circumference_m: float,
    *,
    direction: int,
    lane_width_m: float = LANE_WIDTH_M,
) -> list[dict[str, Any]]:
    """Create a directed centerline and two physical lane boundaries."""

    if direction not in (-1, 1):
        raise ValueError("ring direction must be -1 or +1")
    radius = circumference_m / (2.0 * np.pi)
    roads = [
        {
            "id": 0,
            "type": "lane",
            "map_element_id": LANE_SURFACE_STREET,
            "geometry": _circle_geometry(radius, circumference_m, direction),
            "width": lane_width_m,
            "length": circumference_m,
            "height": 0.0,
            "mark_as_expert": 0,
        }
    ]
    for road_id, edge_radius in enumerate(
        (radius - lane_width_m / 2.0, radius + lane_width_m / 2.0), start=1
    ):
        roads.append(
            {
                "id": road_id,
                "type": "road_edge",
                "map_element_id": ROAD_EDGE_BOUNDARY,
                "geometry": _circle_geometry(
                    edge_radius, 2.0 * np.pi * edge_radius, direction
                ),
                "width": 0.1,
                "length": 2.0 * np.pi * edge_radius,
                "height": 0.0,
                "mark_as_expert": 0,
            }
        )
    return roads


def _action_compatible_trajectory(
    result: RingRoadResult,
    direction: int,
) -> dict[str, Any]:
    """Adapt OVM speeds to an exactly replayable discrete bicycle trajectory.

    The body center remains on the requested 1,200 m ring. A compact-car
    wheelbase is selected so constant ring curvature is exactly two steering
    bins from zero. Longitudinal accelerations are clipped and rounded to the
    production grid while tracking the OVM target speed at every 0.1 s step.
    """

    config = result.config
    center_radius = config.circumference_m / (2.0 * np.pi)
    steer_step = 2.0 * STEER_MAX / (NUM_STEER_BINS - 1)
    steer_magnitude = CURVATURE_STEER_BIN_OFFSET * steer_step
    tangent = math.tan(steer_magnitude)
    rear_radius = center_radius / math.sqrt(1.0 + 0.25 * tangent * tangent)
    wheelbase = rear_radius * tangent
    vehicle_length = wheelbase / 0.6
    body_heading_offset = math.atan2(0.5 * wheelbase, rear_radius)
    rear_speed_scale = rear_radius / center_radius
    target_rear_speed = result.trajectory_speed_mps * rear_speed_scale
    rear_speed = np.empty_like(target_rear_speed)
    rear_speed[0] = target_rear_speed[0]
    dt = config.trajectory_sample_interval_s
    clipped_acceleration_count = 0
    for frame in range(1, len(result.trajectory_time_s)):
        desired_acceleration = (target_rear_speed[frame] - rear_speed[frame - 1]) / dt
        clipped_acceleration_count += int(
            np.count_nonzero(
                (desired_acceleration < ACCEL_MIN)
                | (desired_acceleration > ACCEL_MAX)
            )
        )
        bins = np.array(
            [
                quantize_bin(value, ACCEL_MIN, ACCEL_MAX, NUM_ACCEL_BINS)
                for value in desired_acceleration
            ],
            dtype=np.int64,
        )
        acceleration = np.array(
            [
                bin_center(ACCEL_MIN, ACCEL_MAX, NUM_ACCEL_BINS, int(bucket))
                for bucket in bins
            ]
        )
        rear_speed[frame] = np.maximum(
            rear_speed[frame - 1] + acceleration * dt,
            0.0,
        )

    center_speed = rear_speed / rear_speed_scale
    ring_position = np.empty_like(result.trajectory_position_m)
    ring_position[0] = result.trajectory_position_m[0]
    for frame in range(1, len(result.trajectory_time_s)):
        ring_position[frame] = (
            ring_position[frame - 1] + direction * center_speed[frame] * dt
        ) % config.circumference_m
    x, y = ring_to_cartesian(ring_position, config.circumference_m)
    phi = 2.0 * np.pi * ring_position / config.circumference_m
    heading = phi + direction * (np.pi / 2.0 - body_heading_offset)
    lateral_speed = direction * rear_speed * tangent * 0.5
    vx = rear_speed * np.cos(heading) - lateral_speed * np.sin(heading)
    vy = rear_speed * np.sin(heading) + lateral_speed * np.cos(heading)

    source_delta = (
        ring_position - result.trajectory_position_m + config.circumference_m / 2.0
    ) % config.circumference_m - config.circumference_m / 2.0
    speed_delta = center_speed - result.trajectory_speed_mps
    command_count = (len(result.trajectory_time_s) - 1) * config.vehicle_count
    return {
        "ring_position_m": ring_position,
        "speed_mps": center_speed,
        "x_m": x,
        "y_m": y,
        "heading_rad": heading,
        "vx_mps": vx,
        "vy_mps": vy,
        "vehicle_length_m": vehicle_length,
        "wheelbase_m": wheelbase,
        "steer_magnitude_rad": steer_magnitude,
        "steer_bin_offset": CURVATURE_STEER_BIN_OFFSET,
        "source_position_rmse_m": float(
            np.sqrt(np.mean(source_delta * source_delta))
        ),
        "source_position_max_abs_m": float(np.max(np.abs(source_delta))),
        "source_speed_rmse_mps": float(np.sqrt(np.mean(speed_delta * speed_delta))),
        "source_speed_max_abs_mps": float(np.max(np.abs(speed_delta))),
        "clipped_acceleration_count": clipped_acceleration_count,
        "command_count": command_count,
        "clipped_acceleration_fraction": (
            clipped_acceleration_count / command_count if command_count else 0.0
        ),
    }


def pufferdrive_teacher_result(
    variant: RingRoadVariant,
    result: RingRoadResult,
) -> RingRoadResult:
    """Return the action-compatible teacher on the established macro grid."""

    adapted = _action_compatible_trajectory(result, variant_direction(variant))
    valid = np.ones(adapted["ring_position_m"].shape, dtype=bool)
    field = _periodic_field(
        adapted["ring_position_m"], adapted["speed_mps"], valid, result
    )
    return RingRoadResult(
        config=result.config,
        time_s=result.time_s.copy(),
        position_m=result.position_m.copy(),
        speed_mps=field,
        trajectory_time_s=result.trajectory_time_s.copy(),
        trajectory_position_m=adapted["ring_position_m"],
        trajectory_speed_mps=adapted["speed_mps"],
    )


def build_pufferdrive_scenario(
    variant: RingRoadVariant,
    result: RingRoadResult,
) -> dict[str, Any]:
    """Convert one canonical 10 Hz result to a PufferDrive log scenario."""

    config = result.config
    expected_interval = 1.0 / SAMPLE_HZ
    if not np.isclose(config.trajectory_sample_interval_s, expected_interval):
        raise ValueError("PufferDrive ring trajectories must be sampled at 10 Hz")
    state_count, vehicle_count = result.trajectory_position_m.shape
    if state_count != len(result.trajectory_time_s):
        raise ValueError("trajectory time and state arrays differ")
    if state_count > DRIVE_LOG_MAX:
        raise ValueError(
            f"ring trajectory has {state_count} states; PufferDrive accepts {DRIVE_LOG_MAX}"
        )
    if vehicle_count != config.vehicle_count:
        raise ValueError("trajectory vehicle count does not match its configuration")

    direction = variant_direction(variant)
    adapted = _action_compatible_trajectory(result, direction)
    positions = adapted["ring_position_m"]
    speeds = adapted["speed_mps"]
    x = adapted["x_m"]
    y = adapted["y_m"]
    heading = adapted["heading_rad"]
    vx = adapted["vx_mps"]
    vy = adapted["vy_mps"]
    objects: list[dict[str, Any]] = []
    for vehicle in range(vehicle_count):
        goal_s = (
            positions[0, vehicle] + direction * INITIAL_GOAL_AHEAD_M
        ) % config.circumference_m
        goal_x, goal_y = ring_to_cartesian(goal_s, config.circumference_m)
        objects.append(
            {
                "id": vehicle,
                "type": "vehicle",
                "length": adapted["vehicle_length_m"],
                "width": VEHICLE_WIDTH_M,
                "height": 1.5,
                "position": [
                    _point(px, py) for px, py in zip(x[:, vehicle], y[:, vehicle])
                ],
                "velocity": [
                    _point(dx, dy) for dx, dy in zip(vx[:, vehicle], vy[:, vehicle])
                ],
                "heading": [float(value) for value in heading[:, vehicle]],
                "valid": [True] * state_count,
                "goalPosition": _point(goal_x, goal_y),
                "mark_as_expert": 0,
                "source_direction": direction,
            }
        )

    scenario_id = f"ringroad_{variant.key}"
    counter_note = None
    if direction < 0:
        counter_note = (
            "Exact spatial reflection of the reference: wave propagation and "
            "vehicle circulation are both reversed. This is a metric stress case, "
            "not an ordinary forward-driving congestion wave."
        )
    scenario = {
        "name": scenario_id,
        "scenario_id": scenario_id,
        "objects": objects,
        "roads": circular_roads(config.circumference_m, direction=direction),
        "tl_states": [],
        "metadata": {
            "schema": "synthetic_ringroad_pufferdrive_v1",
            "sdc_track_index": 0,
            "frame_interval_micros": int(round(1_000_000 / SAMPLE_HZ)),
            "frame_count": state_count,
            "duration_seconds": float(result.trajectory_time_s[-1]),
            "variant_key": variant.key,
            "variant_label": variant.label,
            "variant_description": variant.description,
            "generation": variant.generation,
            "simulation_config": config.to_dict(),
            "coordinate_system": {
                "type": "periodic_ring",
                "center_m": {"x": 0.0, "y": 0.0},
                "circumference_m": config.circumference_m,
                "radius_m": config.circumference_m / (2.0 * np.pi),
                "ring_position_origin": "+x axis",
                "positive_direction": "counterclockwise",
                "vehicle_direction_sign": direction,
            },
            "all_vehicles_policy_controlled": True,
            "continuous_route_required": True,
            "pufferdrive_kinematic_adapter": {
                "purpose": (
                    "Make the 10 Hz teacher exactly representable by the production "
                    "257-bin acceleration/steering action grid."
                ),
                "vehicle_length_m": adapted["vehicle_length_m"],
                "wheelbase_m": adapted["wheelbase_m"],
                "constant_steer_magnitude_rad": adapted["steer_magnitude_rad"],
                "constant_steer_bin_offset": adapted["steer_bin_offset"],
                "source_position_rmse_m": adapted["source_position_rmse_m"],
                "source_position_max_abs_m": adapted["source_position_max_abs_m"],
                "source_speed_rmse_mps": adapted["source_speed_rmse_mps"],
                "source_speed_max_abs_mps": adapted["source_speed_max_abs_mps"],
                "clipped_acceleration_count": adapted["clipped_acceleration_count"],
                "command_count": adapted["command_count"],
                "clipped_acceleration_fraction": adapted[
                    "clipped_acceleration_fraction"
                ],
            },
            "counter_wave_limitation": counter_note,
        },
    }
    validate_scenario(scenario)
    return scenario


def write_pufferdrive_dataset(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
    results: dict[str, RingRoadResult],
) -> list[Path]:
    """Write all variants as JSON, native binaries, SDC indices, and manifest."""

    json_dir = output_dir / "json"
    binary_dir = output_dir / "binaries"
    json_dir.mkdir(parents=True, exist_ok=True)
    binary_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    manifest_variants = []
    for map_index, variant in enumerate(variants):
        scenario = build_pufferdrive_scenario(variant, results[variant.key])
        path = json_dir / f"ringroad_{map_index:03d}_{variant.key}.json"
        path.write_text(json.dumps(scenario) + "\n", encoding="utf-8")
        write_log_binary(scenario, binary_dir / f"map_{map_index:03d}.bin")
        written.append(path)
        manifest_variants.append(
            {
                "map_id": map_index,
                "variant_key": variant.key,
                "scenario_id": scenario["scenario_id"],
                "json": str(path.relative_to(output_dir)),
                "binary": f"binaries/map_{map_index:03d}.bin",
                "direction_sign": variant_direction(variant),
                "kinematic_adapter": scenario["metadata"][
                    "pufferdrive_kinematic_adapter"
                ],
                "counter_wave_limitation": scenario["metadata"][
                    "counter_wave_limitation"
                ],
            }
        )
    write_sdc_index(binary_dir / "sdc.bin", [0] * len(written))
    manifest = {
        "schema": "synthetic_ringroad_pufferdrive_dataset_v1",
        "sample_hz": SAMPLE_HZ,
        "state_count": len(next(iter(results.values())).trajectory_time_s),
        "duration_seconds": float(
            next(iter(results.values())).trajectory_time_s[-1]
        ),
        "continuous_route_config": True,
        "variants": manifest_variants,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return written


def _periodic_field(
    position_m: np.ndarray,
    speed_mps: np.ndarray,
    valid: np.ndarray,
    reference: RingRoadResult,
) -> np.ndarray:
    """Interpolate 10 Hz trajectories onto the reference's 1 Hz periodic grid."""

    config = reference.config
    stride = int(
        round(config.sample_interval_s / config.trajectory_sample_interval_s)
    )
    frames = np.arange(0, position_m.shape[0] - 1, stride)
    if len(frames) != len(reference.time_s):
        raise ValueError("rollout clock does not match the reference field clock")
    field = np.empty_like(reference.speed_mps)
    for output_frame, source_frame in enumerate(frames):
        usable = (
            valid[source_frame]
            & np.isfinite(position_m[source_frame])
            & np.isfinite(speed_mps[source_frame])
        )
        if int(usable.sum()) < 2:
            field[:, output_frame] = np.nan
            continue
        positions = position_m[source_frame, usable] % config.circumference_m
        speeds = speed_mps[source_frame, usable]
        order = np.argsort(positions)
        positions = positions[order]
        speeds = speeds[order]
        extended_position = np.concatenate(
            (
                [positions[-1] - config.circumference_m],
                positions,
                [positions[0] + config.circumference_m],
            )
        )
        extended_speed = np.concatenate(([speeds[-1]], speeds, [speeds[0]]))
        field[:, output_frame] = np.interp(
            reference.position_m, extended_position, extended_speed
        )
    return field


def cartesian_rollout_result(
    reference: RingRoadResult,
    x_m: np.ndarray,
    y_m: np.ndarray,
    speed_mps: np.ndarray,
    valid: np.ndarray | None = None,
) -> RingRoadResult:
    """Project a PufferDrive rollout back to ring coordinate and its macro field."""

    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    speed = np.asarray(speed_mps, dtype=np.float64)
    if x.shape != y.shape or x.shape != speed.shape:
        raise ValueError("rollout position and speed arrays must share a shape")
    expected = reference.trajectory_position_m.shape
    if x.shape == expected[::-1]:
        x, y, speed = x.T, y.T, speed.T
        if valid is not None:
            valid = np.asarray(valid, dtype=bool).T
    if x.shape != expected:
        raise ValueError(f"rollout arrays have shape {x.shape}, expected {expected}")
    usable = (
        np.ones(x.shape, dtype=bool)
        if valid is None
        else np.asarray(valid, dtype=bool)
    )
    if usable.shape != x.shape:
        raise ValueError("rollout validity mask has the wrong shape")
    ring_position = cartesian_to_ring(x, y, reference.config.circumference_m)
    field = _periodic_field(ring_position, speed, usable, reference)
    return RingRoadResult(
        config=reference.config,
        time_s=reference.time_s.copy(),
        position_m=reference.position_m.copy(),
        speed_mps=field,
        trajectory_time_s=reference.trajectory_time_s.copy(),
        trajectory_position_m=ring_position,
        trajectory_speed_mps=speed,
    )


def score_cartesian_rollout(
    reference: RingRoadResult,
    x_m: np.ndarray,
    y_m: np.ndarray,
    speed_mps: np.ndarray,
    valid: np.ndarray | None = None,
) -> tuple[dict[str, Any], VariantDiagnostics]:
    """Score a Cartesian rollout with the shared production and legacy metrics."""

    candidate = cartesian_rollout_result(reference, x_m, y_m, speed_mps, valid)
    label = RingRoadVariant(
        key="pufferdrive_rollout",
        label="PufferDrive rollout",
        description="Policy rollout projected onto periodic ring coordinate.",
        config=reference.config,
        generation="pufferdrive",
    )
    return score_variant(reference, candidate, label)
