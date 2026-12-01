"""Deterministic optimal-velocity-model simulations on a periodic road."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class RingRoadConfig:
    """Physical and numerical settings for one synthetic ring-road run."""

    circumference_m: float = 1200.0
    vehicle_count: int = 60
    maximum_speed_mps: float = 24.0
    optimal_velocity_width_m: float = 6.5
    sensitivity_per_s: float | None = None
    critical_headway_m: float = 20.0
    wave_count: int = 2
    perturbation_phase_rad: float = 0.0
    perturbation_amplitude_m: float = 1.5
    integration_step_s: float = 0.02
    burn_in_s: float = 80.0
    duration_s: float = 150.0
    sample_interval_s: float = 1.0
    spatial_bins: int = 24
    bottleneck_start_m: float | None = None
    bottleneck_end_m: float | None = None
    bottleneck_speed_factor: float = 1.0

    def resolved_sensitivity(self) -> float:
        if self.sensitivity_per_s is not None:
            return float(self.sensitivity_per_s)
        slope_at_critical_headway = (
            self.maximum_speed_mps / (2.0 * self.optimal_velocity_width_m)
        )
        return 0.65 * slope_at_critical_headway

    def to_dict(self) -> dict[str, float | int | None]:
        payload = asdict(self)
        payload["resolved_sensitivity_per_s"] = self.resolved_sensitivity()
        return payload


@dataclass(frozen=True)
class RingRoadVariant:
    """Named modification of the common reference configuration."""

    key: str
    label: str
    description: str
    config: RingRoadConfig
    generation: str = "simulate"


@dataclass(frozen=True)
class RingRoadResult:
    """Sampled Eulerian field and vehicle trajectories, all in SI units."""

    config: RingRoadConfig
    time_s: np.ndarray
    position_m: np.ndarray
    speed_mps: np.ndarray
    trajectory_position_m: np.ndarray
    trajectory_speed_mps: np.ndarray

    @property
    def speed_kmh(self) -> np.ndarray:
        return self.speed_mps * 3.6

    @property
    def trajectory_speed_kmh(self) -> np.ndarray:
        return self.trajectory_speed_mps * 3.6


def _validate_config(config: RingRoadConfig) -> tuple[int, int, int]:
    positive = {
        "circumference_m": config.circumference_m,
        "vehicle_count": config.vehicle_count,
        "maximum_speed_mps": config.maximum_speed_mps,
        "optimal_velocity_width_m": config.optimal_velocity_width_m,
        "critical_headway_m": config.critical_headway_m,
        "integration_step_s": config.integration_step_s,
        "duration_s": config.duration_s,
        "sample_interval_s": config.sample_interval_s,
        "spatial_bins": config.spatial_bins,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if config.wave_count < 1:
        raise ValueError("wave_count must be at least one")
    if config.burn_in_s < 0.0:
        raise ValueError("burn_in_s must be nonnegative")
    if config.perturbation_amplitude_m < 0.0:
        raise ValueError("perturbation_amplitude_m must be nonnegative")
    bottleneck_bounds = (config.bottleneck_start_m, config.bottleneck_end_m)
    if (bottleneck_bounds[0] is None) != (bottleneck_bounds[1] is None):
        raise ValueError("bottleneck start and end must both be set or both be omitted")
    if bottleneck_bounds[0] is not None:
        start, end = bottleneck_bounds
        if not 0.0 <= float(start) < float(end) <= config.circumference_m:
            raise ValueError("bottleneck must be a non-wrapping interval within the ring")
        if not 0.0 < config.bottleneck_speed_factor <= 1.0:
            raise ValueError("bottleneck_speed_factor must be in (0, 1]")

    sample_steps_float = config.sample_interval_s / config.integration_step_s
    sample_steps = int(round(sample_steps_float))
    if not np.isclose(sample_steps_float, sample_steps):
        raise ValueError("sample_interval_s must be an integer multiple of integration_step_s")
    burn_steps_float = config.burn_in_s / config.integration_step_s
    burn_steps = int(round(burn_steps_float))
    if not np.isclose(burn_steps_float, burn_steps):
        raise ValueError("burn_in_s must be an integer multiple of integration_step_s")
    sample_count_float = config.duration_s / config.sample_interval_s
    sample_count = int(round(sample_count_float))
    if not np.isclose(sample_count_float, sample_count):
        raise ValueError("duration_s must be an integer multiple of sample_interval_s")
    return burn_steps, sample_steps, sample_count


def simulate_ring_road(config: RingRoadConfig = RingRoadConfig()) -> RingRoadResult:
    """Run the notebook's deterministic OVM and sample a periodic speed field.

    The integrator and interpolation match the final notebook implementation.
    Unlike the notebook, stored speeds stay in m/s; conversion to km/h is made
    explicit at plotting and legacy-metric boundaries.
    """

    burn_steps, sample_steps, sample_count = _validate_config(config)
    vehicle_index = np.arange(config.vehicle_count, dtype=np.float64)
    positions = (
        vehicle_index * (config.circumference_m / config.vehicle_count)
        + config.perturbation_amplitude_m
        * np.sin(
            2.0
            * np.pi
            * config.wave_count
            * vehicle_index
            / config.vehicle_count
            + config.perturbation_phase_rad
        )
    ) % config.circumference_m
    speeds = np.full(config.vehicle_count, config.maximum_speed_mps * 0.5)
    sensitivity = config.resolved_sensitivity()
    spatial_grid = np.linspace(
        0.0, config.circumference_m, config.spatial_bins, endpoint=False
    )

    def optimal_velocity(headway_m: np.ndarray) -> np.ndarray:
        return 0.5 * config.maximum_speed_mps * (
            np.tanh(
                (headway_m - config.critical_headway_m)
                / config.optimal_velocity_width_m
            )
            + np.tanh(
                config.critical_headway_m / config.optimal_velocity_width_m
            )
        )

    field_frames = np.empty((sample_count, config.spatial_bins), dtype=np.float64)
    trajectory_positions = np.empty(
        (sample_count, config.vehicle_count), dtype=np.float64
    )
    trajectory_speeds = np.empty_like(trajectory_positions)
    total_steps = burn_steps + sample_count * sample_steps
    frame = 0
    for step in range(total_steps):
        headway = (np.roll(positions, -1) - positions) % config.circumference_m
        target_speed = optimal_velocity(headway)
        if config.bottleneck_start_m is not None:
            in_bottleneck = (
                (positions >= config.bottleneck_start_m)
                & (positions < config.bottleneck_end_m)
            )
            target_speed = target_speed * np.where(
                in_bottleneck, config.bottleneck_speed_factor, 1.0
            )
        acceleration = sensitivity * (target_speed - speeds)
        speeds = np.clip(
            speeds + acceleration * config.integration_step_s,
            0.0,
            config.maximum_speed_mps,
        )
        positions = (
            positions + speeds * config.integration_step_s
        ) % config.circumference_m

        if step >= burn_steps and (step - burn_steps) % sample_steps == 0:
            trajectory_positions[frame] = positions
            trajectory_speeds[frame] = speeds
            order = np.argsort(positions)
            sorted_position = positions[order]
            sorted_speed = speeds[order]
            extended_position = np.concatenate(
                (
                    [sorted_position[-1] - config.circumference_m],
                    sorted_position,
                    [sorted_position[0] + config.circumference_m],
                )
            )
            extended_speed = np.concatenate(
                ([sorted_speed[-1]], sorted_speed, [sorted_speed[0]])
            )
            field_frames[frame] = np.interp(
                spatial_grid, extended_position, extended_speed
            )
            frame += 1

    if frame != sample_count:
        raise AssertionError(f"recorded {frame} frames, expected {sample_count}")
    return RingRoadResult(
        config=config,
        time_s=np.arange(sample_count, dtype=np.float64) * config.sample_interval_s,
        position_m=spatial_grid,
        speed_mps=field_frames.T,
        trajectory_position_m=trajectory_positions,
        trajectory_speed_mps=trajectory_speeds,
    )


def reverse_wave_direction(
    reference: RingRoadResult, *, config: RingRoadConfig | None = None
) -> RingRoadResult:
    """Reflect a periodic result in space, reversing all propagation directions.

    Position zero remains fixed, while grid index ``i`` maps to ``-i mod N``.
    Vehicle positions receive the same physical reflection. Speed values remain
    nonnegative magnitudes even though the reflected trajectories travel in the
    opposite direction around the ring.
    """

    reflected_field = np.roll(np.flip(reference.speed_mps, axis=0), 1, axis=0)
    reflected_positions = (
        -reference.trajectory_position_m
    ) % reference.config.circumference_m
    return RingRoadResult(
        config=reference.config if config is None else config,
        time_s=reference.time_s.copy(),
        position_m=reference.position_m.copy(),
        speed_mps=reflected_field,
        trajectory_position_m=reflected_positions,
        trajectory_speed_mps=reference.trajectory_speed_mps.copy(),
    )


def default_variants(
    base: RingRoadConfig = RingRoadConfig(),
) -> tuple[RingRoadVariant, ...]:
    """Reference, notebook variants, and a uniform no-wave control."""

    stable_sensitivity = 2.5 * (
        base.maximum_speed_mps / (2.0 * base.optimal_velocity_width_m)
    )
    return (
        RingRoadVariant(
            "reference",
            "Reference (2 waves)",
            "Two-wave reference with the baseline OVM parameters.",
            replace(base, wave_count=2, maximum_speed_mps=24.0, perturbation_phase_rad=0.0),
        ),
        RingRoadVariant(
            "shifted_start",
            "Shifted initial perturbation",
            "Same dynamics and wave count, with the perturbation phase shifted by pi/2.",
            replace(
                base,
                wave_count=2,
                maximum_speed_mps=24.0,
                perturbation_phase_rad=np.pi / 2.0,
            ),
        ),
        RingRoadVariant(
            "faster",
            "Faster dynamics",
            "Higher maximum speed with sensitivity retuned by the notebook rule.",
            replace(base, wave_count=2, maximum_speed_mps=32.0, perturbation_phase_rad=0.0),
        ),
        RingRoadVariant(
            "slower",
            "Slower dynamics",
            "Lower maximum speed with sensitivity retuned by the notebook rule.",
            replace(base, wave_count=2, maximum_speed_mps=16.0, perturbation_phase_rad=0.0),
        ),
        RingRoadVariant(
            "three_waves",
            "Three seeded waves",
            "Three-wave initial perturbation at the reference dynamics.",
            replace(base, wave_count=3, maximum_speed_mps=24.0, perturbation_phase_rad=0.0),
        ),
        RingRoadVariant(
            "one_wave",
            "One seeded wave",
            "One-wave initial perturbation at the reference dynamics.",
            replace(base, wave_count=1, maximum_speed_mps=24.0, perturbation_phase_rad=0.0),
        ),
        RingRoadVariant(
            "no_wave",
            "Stable no-wave control",
            "Uniform initial spacing with sensitivity above the OVM stability threshold.",
            replace(
                base,
                wave_count=2,
                maximum_speed_mps=24.0,
                perturbation_phase_rad=0.0,
                perturbation_amplitude_m=0.0,
                sensitivity_per_s=stable_sensitivity,
            ),
        ),
        RingRoadVariant(
            "counter_wave",
            "Counter-propagating waves",
            "Spatial reflection of the reference, reversing wave and vehicle direction.",
            replace(base, wave_count=2, maximum_speed_mps=24.0),
            generation="reverse_reference",
        ),
        RingRoadVariant(
            "heavy_congestion",
            "Localized heavy congestion",
            "A persistent localized bottleneck creates a broad low-speed queue.",
            replace(
                base,
                wave_count=2,
                maximum_speed_mps=24.0,
                bottleneck_start_m=0.0,
                bottleneck_end_m=450.0,
                bottleneck_speed_factor=0.55,
            ),
        ),
    )
