"""Figures for the optional shift-tolerant wave-structure metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch

from .temporal_psd import TemporalPSDResult
from .time_alignment import TimeAlignmentResult
from .wave_fields import free_flow_reference, speed_deficit
from .welch_coherence import WelchCoherenceResult


COLORS = ("#4c72b0", "#dd8452", "#55a868", "#c44e52")


def _style_axis(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(alpha=0.22, linewidth=0.7)


def _histogram(axis, values, title, xlabel, *, color=COLORS[0]) -> None:
    values = np.asarray(values, dtype=np.float64)
    bins = min(10, max(5, int(np.ceil(np.sqrt(values.size)))))
    axis.hist(values, bins=bins, color=color, edgecolor=color, alpha=0.25)
    axis.scatter(
        values,
        np.full(values.shape, 0.96),
        marker="|",
        s=55,
        linewidths=1.0,
        color=color,
        transform=axis.get_xaxis_transform(),
        clip_on=False,
    )
    axis.axvline(np.median(values), color=color, linestyle="--", linewidth=1.4)
    axis.set_ylim(bottom=0.0)
    axis.margins(y=0.18)
    axis.set_title(title, loc="left", fontsize=10, fontweight="semibold")
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Rollouts")
    _style_axis(axis)


def _scatter(axis, x, y, title, xlabel, ylabel) -> None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    axis.scatter(x[finite], y[finite], s=32, color=COLORS[2], alpha=0.8)
    if finite.sum() >= 2:
        correlation = float(np.corrcoef(x[finite], y[finite])[0, 1])
        axis.text(
            0.98,
            0.04,
            f"Pearson r = {correlation:.2f}",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#555555",
        )
    axis.set_title(title, loc="left", fontsize=10, fontweight="semibold")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    _style_axis(axis)


def _box_axis_row(figure, row_axes, label, color) -> None:
    """Draw a subtle labeled boundary around one metric family."""
    visible = [axis for axis in row_axes if axis.get_visible()]
    if not visible:
        return
    positions = [axis.get_position() for axis in visible]
    left = min(position.x0 for position in positions) - 0.018
    right = max(position.x1 for position in positions) + 0.012
    bottom = min(position.y0 for position in positions) - 0.035
    top = max(position.y1 for position in positions) + 0.055
    boundary = FancyBboxPatch(
        (left, bottom),
        right - left,
        top - bottom,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        transform=figure.transFigure,
        facecolor=color,
        edgecolor=color,
        alpha=0.075,
        linewidth=1.6,
        clip_on=False,
        zorder=-10,
    )
    figure.add_artist(boundary)
    figure.text(
        left + 0.009,
        top - 0.018,
        label,
        color=color,
        fontsize=10.5,
        fontweight="semibold",
        ha="left",
        va="center",
    )


def plot_wave_metric_summary(
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    direction_name: str,
    checkpoint: str,
    scene_label: str,
) -> None:
    """Plot ensemble distributions and their relationship to velocity MAPE."""
    has_alignment = all("time_alignment" in row for row in rows)
    has_psd = all("temporal_psd" in row for row in rows)
    has_coherence = all("welch_coherence" in row for row in rows)
    mape = np.asarray(
        [row.get("velocity_mape_percent", np.nan) for row in rows], dtype=np.float64
    )
    family_count = int(has_alignment) + int(has_psd) + int(has_coherence)
    if family_count == 0:
        raise ValueError("no wave metric is present in every rollout row")
    figure, axes = plt.subplots(
        family_count, 3, figsize=(15.5, 4.35 * family_count + 0.5), squeeze=False
    )
    row_index = 0
    family_rows: list[tuple[np.ndarray, str, str]] = []

    if has_alignment:
        row_axes = axes[row_index]
        row_index += 1
        family_rows.append(
            (row_axes, "BOUNDED GLOBAL TIME ALIGNMENT", COLORS[0])
        )
        alignment_error = [
            row["time_alignment"]["symmetric_deficit_error_percent"]
            for row in rows
        ]
        lags = [row["time_alignment"]["best_lag_seconds"] for row in rows]
        _histogram(
            row_axes[0],
            alignment_error,
            "Bounded global alignment distance",
            "Symmetric speed-deficit error (%) · lower is better",
        )
        unique_lags = np.unique(lags)
        if unique_lags.size > 1:
            step = float(np.min(np.diff(unique_lags)))
        else:
            step = 1.0
        lag_edges = np.arange(min(lags) - step / 2, max(lags) + 1.5 * step, step)
        row_axes[1].hist(
            lags, bins=lag_edges, color=COLORS[1], edgecolor="white", alpha=0.8
        )
        row_axes[1].axvline(0.0, color="#333333", linewidth=1.0)
        row_axes[1].set_title(
            "Selected global time lag", loc="left", fontsize=10, fontweight="semibold"
        )
        row_axes[1].set_xlabel("Lag (s); positive = simulation later")
        row_axes[1].set_ylabel("Rollouts")
        _style_axis(row_axes[1])
        if np.isfinite(mape).any():
            _scatter(
                row_axes[2],
                mape,
                alignment_error,
                "Velocity MAPE versus aligned wave distance",
                "Smoothed velocity MAPE (%)",
                "Aligned deficit error (%)",
            )

    if has_psd:
        row_axes = axes[row_index]
        row_index += 1
        family_rows.append(
            (row_axes, "POSITION-RESOLVED TEMPORAL PSD", COLORS[2])
        )
        psd_error = [row["temporal_psd"]["log_psd_mae_db"] for row in rows]
        spectral_cosine = [
            row["temporal_psd"]["spectral_cosine_similarity"] for row in rows
        ]
        _histogram(
            row_axes[0],
            psd_error,
            "Position-resolved temporal PSD distance",
            "Mean absolute log-power difference (dB) · lower is better",
            color=COLORS[2],
        )
        if np.isfinite(mape).any():
            _scatter(
                row_axes[2],
                mape,
                psd_error,
                "Velocity MAPE versus spectral distance",
                "Smoothed velocity MAPE (%)",
                "Log-PSD MAE (dB)",
            )
        elif has_alignment:
            _scatter(
                row_axes[2],
                alignment_error,
                psd_error,
                "Alignment versus spectral distance",
                "Aligned deficit error (%)",
                "Log-PSD MAE (dB)",
            )
        _histogram(
            row_axes[1],
            spectral_cosine,
            "Position-frequency spectral similarity",
            "Linear-power cosine similarity · higher is better",
            color=COLORS[3],
        )

    if has_coherence:
        row_axes = axes[row_index]
        family_rows.append(
            (row_axes, "POSITION-LOCALIZED WELCH 2-D COHERENCE", COLORS[3])
        )
        coherence_distance = [
            row["welch_coherence"]["coherence_distance"] for row in rows
        ]
        power_coverage_percent = [
            100.0 * row["welch_coherence"]["gt_wave_power_coverage"]
            for row in rows
        ]
        _histogram(
            row_axes[0],
            coherence_distance,
            "Localized Welch coherence distance",
            "1 − weighted coherence · lower is better",
            color=COLORS[3],
        )
        _histogram(
            row_axes[1],
            power_coverage_percent,
            "GT wave-power coverage",
            "GT relevant power also present in simulation (%) · higher is better",
            color=COLORS[1],
        )
        if np.isfinite(mape).any():
            _scatter(
                row_axes[2],
                mape,
                coherence_distance,
                "Velocity MAPE versus coherence distance",
                "Smoothed velocity MAPE (%)",
                "1 − weighted coherence",
            )
        else:
            _scatter(
                row_axes[2],
                power_coverage_percent,
                coherence_distance,
                "Power coverage versus coherence distance",
                "GT wave-power coverage (%)",
                "1 − weighted coherence",
            )

    figure.suptitle(
        f"{scene_label} {direction_name} wave metrics · {checkpoint} · n={len(rows)}",
        fontsize=15,
        y=0.985,
    )
    figure.text(
        0.5,
        0.945,
        "Time is shifted only for the global-alignment metric; roadway position is never shifted",
        ha="center",
        fontsize=9.5,
        color="#555555",
    )
    figure.tight_layout(rect=(0.025, 0.025, 0.99, 0.91), h_pad=5.2, w_pad=2.0)
    figure.canvas.draw()
    for row_axes, label, color in family_rows:
        _box_axis_row(figure, row_axes, label, color)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _representative_indices(values: list[float]) -> dict[str, int]:
    ordered = sorted(range(len(values)), key=lambda index: (values[index], index))
    return {
        "best": ordered[0],
        "median": ordered[(len(ordered) - 1) // 2],
        "worst": ordered[-1],
    }


def plot_time_alignment_diagnostics(
    results: list[TimeAlignmentResult],
    output_path: Path,
    *,
    rollout_ids: list[int],
    ground_truth_speed: np.ndarray,
    simulated_speed: np.ndarray,
    time_edges: np.ndarray,
    position_edges: np.ndarray,
    reference_quantile: float,
) -> dict[str, int]:
    """Show GT and representative speed fields with alignment diagnostics."""
    errors = [result.symmetric_deficit_error_percent for result in results]
    selected_local = _representative_indices(errors)
    selected = {label: rollout_ids[index] for label, index in selected_local.items()}
    reference = free_flow_reference(
        ground_truth_speed, quantile=reference_quantile
    )
    gt_deficit = speed_deficit(ground_truth_speed, reference)
    selected_residuals = {
        label: np.abs(
            results[index].aligned_sim_deficit - results[index].aligned_gt_deficit
        )
        for label, index in selected_local.items()
    }
    diagnostic_max = max(
        float(np.nanquantile(gt_deficit, 0.98)),
        max(float(np.nanquantile(values, 0.98)) for values in selected_residuals.values()),
    )
    speed_norm = Normalize(0.0, 35.0, clip=True)
    diagnostic_norm = Normalize(0.0, max(diagnostic_max, np.finfo(float).eps))
    time_bin_seconds = float(np.median(np.diff(time_edges)))

    figure = plt.figure(figsize=(17, 13.5))
    grid = figure.add_gridspec(
        5,
        3,
        height_ratios=(1.0, 1.0, 1.0, 1.0, 0.05),
        width_ratios=(1.0, 1.0, 0.78),
        hspace=0.38,
        wspace=0.28,
    )
    axes = np.empty((4, 3), dtype=object)
    for row in range(4):
        for column in range(3):
            axes[row, column] = figure.add_subplot(grid[row, column])
    speed_colorbar_axis = figure.add_subplot(grid[4, 0])
    diagnostic_colorbar_axis = figure.add_subplot(grid[4, 1])
    note_axis = figure.add_subplot(grid[4, 2])
    note_axis.axis("off")

    speed_mesh = axes[0, 0].pcolormesh(
        time_edges,
        position_edges,
        np.ma.masked_invalid(ground_truth_speed),
        cmap="viridis",
        norm=speed_norm,
        shading="flat",
    )
    diagnostic_mesh = axes[0, 1].pcolormesh(
        time_edges,
        position_edges,
        np.ma.masked_invalid(gt_deficit),
        cmap="cividis",
        norm=diagnostic_norm,
        shading="flat",
    )
    axes[0, 0].set_title(
        "Ground truth · smoothed speed field",
        loc="left",
        fontsize=9.5,
        fontweight="semibold",
    )
    axes[0, 1].set_title(
        "Ground truth · speed-deficit field",
        loc="left",
        fontsize=9.5,
        fontweight="semibold",
    )
    _histogram(
        axes[0, 2],
        errors,
        "Ensemble aligned-deficit distance",
        "Symmetric deficit error (%) · lower is better",
        color=COLORS[0],
    )

    for row_index, (label, local_index) in enumerate(selected_local.items(), start=1):
        result = results[local_index]
        rollout = rollout_ids[local_index]
        speed_mesh = axes[row_index, 0].pcolormesh(
            time_edges,
            position_edges,
            np.ma.masked_invalid(simulated_speed[local_index]),
            cmap="viridis",
            norm=speed_norm,
            shading="flat",
        )
        residual = selected_residuals[label]
        aligned_time_edges = (
            np.arange(residual.shape[1] + 1, dtype=np.float64) * time_bin_seconds
        )
        diagnostic_mesh = axes[row_index, 1].pcolormesh(
            aligned_time_edges,
            position_edges,
            np.ma.masked_invalid(residual),
            cmap="cividis",
            norm=diagnostic_norm,
            shading="flat",
        )
        detail = (
            f"{label.capitalize()} · r{rollout:02d} · lag {result.best_lag_seconds:+.0f} s · "
            f"error {result.symmetric_deficit_error_percent:.1f}%"
        )
        axes[row_index, 0].set_title(
            f"{detail} · smoothed speed field",
            loc="left",
            fontsize=9.3,
            fontweight="semibold",
        )
        axes[row_index, 1].set_title(
            "Absolute aligned speed-deficit residual", loc="left", fontsize=9.3
        )
        axes[row_index, 2].plot(
            result.lag_seconds, result.cosine_by_lag, color=COLORS[0], linewidth=2.0
        )
        axes[row_index, 2].axvline(
            result.best_lag_seconds, color=COLORS[1], linestyle="--", linewidth=1.4
        )
        axes[row_index, 2].set_title("Global lag search", loc="left", fontsize=9.3)
        axes[row_index, 2].set_ylabel("Deficit cosine similarity")
        _style_axis(axes[row_index, 2])
        if row_index == 3:
            axes[row_index, 0].set_xlabel("Time from scene start (s)")
            axes[row_index, 1].set_xlabel("Aligned overlap time (s)")
            axes[row_index, 2].set_xlabel("Global lag (s); positive = simulation later")
    for row in range(4):
        axes[row, 0].set_ylabel("Longitudinal position, x (m)")
        axes[row, 1].set_ylabel("Longitudinal position, x (m)")
    speed_bar = figure.colorbar(
        speed_mesh, cax=speed_colorbar_axis, orientation="horizontal"
    )
    speed_bar.set_label("Mean local speed (m/s)")
    diagnostic_bar = figure.colorbar(
        diagnostic_mesh, cax=diagnostic_colorbar_axis, orientation="horizontal"
    )
    diagnostic_bar.set_label("GT deficit / aligned absolute deficit error (m/s)")
    figure.suptitle(
        "Bounded global time alignment · GT and metric-ranked westbound fields",
        fontsize=15,
        y=0.985,
    )
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.93)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return selected


def plot_temporal_psd_diagnostics(
    results: list[TemporalPSDResult],
    output_path: Path,
    *,
    rollout_ids: list[int],
    ground_truth_speed: np.ndarray,
    simulated_speed: np.ndarray,
    time_edges: np.ndarray,
    position_edges: np.ndarray,
) -> dict[str, int]:
    """Show GT and representative speed fields with temporal-PSD diagnostics."""
    errors = [result.log_psd_mae_db for result in results]
    selected_local = _representative_indices(errors)
    selected = {label: rollout_ids[index] for label, index in selected_local.items()}
    selected_results = [results[index] for index in selected_local.values()]
    finite_log_values = np.concatenate(
        [
            result.gt_log_psd_db[result.score_mask]
            for result in selected_results
        ]
        + [
            result.sim_log_psd_db[result.score_mask]
            for result in selected_results
        ]
    )
    log_norm = Normalize(
        float(np.quantile(finite_log_values, 0.02)),
        float(np.quantile(finite_log_values, 0.98)),
    )
    absolute_differences = [
        np.where(
            result.score_mask,
            np.abs(result.sim_log_psd_db - result.gt_log_psd_db),
            np.nan,
        )
        for result in selected_results
    ]
    difference_norm = Normalize(
        0.0,
        max(
            float(np.nanquantile(values, 0.98)) for values in absolute_differences
        ),
    )
    speed_norm = Normalize(0.0, 35.0, clip=True)
    figure = plt.figure(figsize=(17, 13.5))
    grid = figure.add_gridspec(
        5,
        3,
        height_ratios=(1.0, 1.0, 1.0, 1.0, 0.05),
        width_ratios=(1.0, 1.0, 0.88),
        hspace=0.38,
        wspace=0.19,
    )
    axes = np.empty((4, 3), dtype=object)
    for row in range(4):
        for column in range(3):
            axes[row, column] = figure.add_subplot(grid[row, column])
    speed_colorbar_axis = figure.add_subplot(grid[4, 0])
    spectrum_colorbar_axis = figure.add_subplot(grid[4, 1])
    difference_colorbar_axis = figure.add_subplot(grid[4, 2])

    exemplar = selected_results[0]
    frequency_edges = _centers_to_edges(exemplar.frequencies_hz)
    speed_mesh = axes[0, 0].pcolormesh(
        time_edges,
        position_edges,
        np.ma.masked_invalid(ground_truth_speed),
        cmap="viridis",
        norm=speed_norm,
        shading="flat",
    )
    spectrum_mesh = axes[0, 1].pcolormesh(
        frequency_edges,
        position_edges,
        exemplar.gt_log_psd_db,
        cmap="magma",
        norm=log_norm,
        shading="flat",
    )
    axes[0, 0].set_title(
        "Ground truth · smoothed speed field",
        loc="left",
        fontsize=9.5,
        fontweight="semibold",
    )
    axes[0, 1].set_title(
        "Ground truth · position-resolved temporal PSD",
        loc="left",
        fontsize=9.5,
        fontweight="semibold",
    )
    _histogram(
        axes[0, 2],
        errors,
        "Ensemble temporal-PSD distance",
        "Log-PSD MAE (dB) · lower is better",
        color=COLORS[2],
    )

    difference_mesh = None
    for row_index, ((label, local_index), difference) in enumerate(
        zip(selected_local.items(), absolute_differences), start=1
    ):
        result = results[local_index]
        rollout = rollout_ids[local_index]
        frequency_edges = _centers_to_edges(result.frequencies_hz)
        speed_mesh = axes[row_index, 0].pcolormesh(
            time_edges,
            position_edges,
            np.ma.masked_invalid(simulated_speed[local_index]),
            cmap="viridis",
            norm=speed_norm,
            shading="flat",
        )
        spectrum_mesh = axes[row_index, 1].pcolormesh(
            frequency_edges,
            position_edges,
            np.ma.masked_where(~result.score_mask, result.sim_log_psd_db),
            cmap="magma",
            norm=log_norm,
            shading="flat",
        )
        difference_mesh = axes[row_index, 2].pcolormesh(
            frequency_edges,
            position_edges,
            np.ma.masked_invalid(difference),
            cmap="cividis",
            norm=difference_norm,
            shading="flat",
        )
        detail = (
            f"{label.capitalize()} · r{rollout:02d} · log-PSD MAE "
            f"{result.log_psd_mae_db:.2f} dB"
        )
        axes[row_index, 0].set_title(
            f"{detail} · smoothed speed field",
            loc="left",
            fontsize=9.2,
            fontweight="semibold",
        )
        axes[row_index, 1].set_title(
            "Simulated position-resolved temporal PSD", loc="left", fontsize=9.2
        )
        axes[row_index, 2].set_title("Absolute log-power difference", loc="left", fontsize=9.2)
        if row_index == 3:
            axes[row_index, 0].set_xlabel("Time from scene start (s)")
            axes[row_index, 1].set_xlabel("Temporal frequency (Hz)")
            axes[row_index, 2].set_xlabel("Temporal frequency (Hz)")
    for row in range(4):
        axes[row, 0].set_ylabel("Longitudinal position, x (m)")
        axes[row, 1].set_ylabel("Longitudinal position, x (m)")
    assert difference_mesh is not None
    speed_bar = figure.colorbar(
        speed_mesh, cax=speed_colorbar_axis, orientation="horizontal"
    )
    speed_bar.set_label("Mean local speed (m/s)")
    spectrum_bar = figure.colorbar(
        spectrum_mesh, cax=spectrum_colorbar_axis, orientation="horizontal"
    )
    spectrum_bar.set_label("Temporal speed-deficit power (dB)")
    difference_bar = figure.colorbar(
        difference_mesh, cax=difference_colorbar_axis, orientation="horizontal"
    )
    difference_bar.set_label("Absolute log-power difference (dB)")
    figure.suptitle(
        "Position-resolved temporal PSD · GT and metric-ranked westbound fields",
        fontsize=15,
        y=0.985,
    )
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.93)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return selected


def plot_welch_coherence_diagnostics(
    results: list[WelchCoherenceResult],
    output_path: Path,
    *,
    rollout_ids: list[int],
    ground_truth_speed: np.ndarray,
    simulated_speed: np.ndarray,
    time_edges: np.ndarray,
    position_edges: np.ndarray,
) -> dict[str, int]:
    """Show GT and coherence-ranked fields with localized spectra."""
    distances = [result.coherence_distance for result in results]
    selected_local = _representative_indices(distances)
    selected = {label: rollout_ids[index] for label, index in selected_local.items()}
    selected_results = [results[index] for index in selected_local.values()]
    exemplar = selected_results[0]
    frequency_edges = _centers_to_edges(exemplar.temporal_frequencies_hz)
    position_bin_meters = float(np.median(np.diff(position_edges)))
    local_position_centers = (
        position_edges[0]
        + exemplar.spatial_window_centers_bins * position_bin_meters
    )
    local_position_edges = _centers_to_edges(local_position_centers)

    gt_power = exemplar.gt_local_wave_power
    all_power = [gt_power] + [result.sim_local_wave_power for result in selected_results]
    maximum_gt_power = float(np.max(gt_power))
    power_floor = max(maximum_gt_power * 1.0e-6, np.finfo(np.float64).tiny)
    log_power = [10.0 * np.log10(np.maximum(power, power_floor)) for power in all_power]
    finite_log_power = np.concatenate([values.ravel() for values in log_power])
    power_norm = Normalize(
        float(np.quantile(finite_log_power, 0.02)),
        float(np.quantile(finite_log_power, 0.98)),
    )
    coherence_norm = Normalize(0.0, 1.0, clip=True)
    speed_norm = Normalize(0.0, 35.0, clip=True)

    figure = plt.figure(figsize=(17, 13.5))
    grid = figure.add_gridspec(
        5,
        3,
        height_ratios=(1.0, 1.0, 1.0, 1.0, 0.05),
        width_ratios=(1.0, 1.0, 0.88),
        hspace=0.38,
        wspace=0.19,
    )
    axes = np.empty((4, 3), dtype=object)
    for row in range(4):
        for column in range(3):
            axes[row, column] = figure.add_subplot(grid[row, column])
    speed_colorbar_axis = figure.add_subplot(grid[4, 0])
    power_colorbar_axis = figure.add_subplot(grid[4, 1])
    coherence_colorbar_axis = figure.add_subplot(grid[4, 2])

    speed_mesh = axes[0, 0].pcolormesh(
        time_edges,
        position_edges,
        np.ma.masked_invalid(ground_truth_speed),
        cmap="viridis",
        norm=speed_norm,
        shading="flat",
    )
    power_mesh = axes[0, 1].pcolormesh(
        frequency_edges,
        local_position_edges,
        log_power[0],
        cmap="magma",
        norm=power_norm,
        shading="flat",
    )
    axes[0, 0].set_title(
        "Ground truth · smoothed speed field",
        loc="left",
        fontsize=9.5,
        fontweight="semibold",
    )
    axes[0, 1].set_title(
        "Ground truth · localized 2-D wave power",
        loc="left",
        fontsize=9.5,
        fontweight="semibold",
    )
    _histogram(
        axes[0, 2],
        distances,
        "Ensemble localized-coherence distance",
        "1 − weighted coherence · lower is better",
        color=COLORS[3],
    )

    coherence_mesh = None
    for row_index, (label, local_index) in enumerate(selected_local.items(), start=1):
        result = results[local_index]
        rollout = rollout_ids[local_index]
        speed_mesh = axes[row_index, 0].pcolormesh(
            time_edges,
            position_edges,
            np.ma.masked_invalid(simulated_speed[local_index]),
            cmap="viridis",
            norm=speed_norm,
            shading="flat",
        )
        power_mesh = axes[row_index, 1].pcolormesh(
            frequency_edges,
            local_position_edges,
            log_power[row_index],
            cmap="magma",
            norm=power_norm,
            shading="flat",
        )
        coherence_mesh = axes[row_index, 2].pcolormesh(
            frequency_edges,
            local_position_edges,
            np.ma.masked_where(
                ~result.localized_score_mask, result.localized_coherence
            ),
            cmap="viridis",
            norm=coherence_norm,
            shading="flat",
        )
        detail = (
            f"{label.capitalize()} · r{rollout:02d} · distance "
            f"{result.coherence_distance:.3f} · GT power coverage "
            f"{100.0 * result.gt_wave_power_coverage:.0f}%"
        )
        axes[row_index, 0].set_title(
            f"{detail} · smoothed speed field",
            loc="left",
            fontsize=9.2,
            fontweight="semibold",
        )
        axes[row_index, 1].set_title(
            "Simulated localized 2-D wave power", loc="left", fontsize=9.2
        )
        axes[row_index, 2].set_title(
            "Magnitude-squared coherence", loc="left", fontsize=9.2
        )
        if row_index == 3:
            axes[row_index, 0].set_xlabel("Time from scene start (s)")
            axes[row_index, 1].set_xlabel("Temporal frequency (Hz)")
            axes[row_index, 2].set_xlabel("Temporal frequency (Hz)")
    for row in range(4):
        axes[row, 0].set_ylabel("Longitudinal position, x (m)")
        axes[row, 1].set_ylabel("Spatial-window center, x (m)")
        if row:
            axes[row, 2].set_ylabel("Spatial-window center, x (m)")
    assert coherence_mesh is not None
    speed_bar = figure.colorbar(
        speed_mesh, cax=speed_colorbar_axis, orientation="horizontal"
    )
    speed_bar.set_label("Mean local speed (m/s)")
    power_bar = figure.colorbar(
        power_mesh, cax=power_colorbar_axis, orientation="horizontal"
    )
    power_bar.set_label("Localized speed-deficit power (dB)")
    coherence_bar = figure.colorbar(
        coherence_mesh, cax=coherence_colorbar_axis, orientation="horizontal"
    )
    coherence_bar.set_label("Magnitude-squared coherence (higher is better)")
    figure.suptitle(
        "Position-localized Welch 2-D coherence · GT and metric-ranked westbound fields",
        fontsize=15,
        y=0.985,
    )
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.93)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return selected


def _centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float64)
    if centers.size == 1:
        width = max(float(centers[0]), 1.0)
        return np.array([centers[0] - width / 2, centers[0] + width / 2])
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    return np.concatenate(
        ([centers[0] - (midpoints[0] - centers[0])], midpoints, [centers[-1] + (centers[-1] - midpoints[-1])])
    )
