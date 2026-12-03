"""Scientific figures and optional animation for ring-road experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize

try:
    import seaborn as sns
except ModuleNotFoundError:  # The pufferi24 environment currently omits seaborn.
    class _SeabornStyleFallback:
        """Small compatibility layer using Matplotlib's bundled seaborn style."""

        @staticmethod
        def set_style(style: str) -> None:
            if style != "ticks":
                raise ValueError("the fallback only implements the requested ticks style")
            try:
                plt.style.use("seaborn-v0_8-ticks")
            except OSError:
                plt.style.use("default")

        @staticmethod
        def color_palette(n_colors: int | None = None):
            colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            count = len(colors) if n_colors is None else n_colors
            return [colors[index % len(colors)] for index in range(count)]

        @staticmethod
        def despine(*, ax) -> None:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    sns = _SeabornStyleFallback()

from .scoring import PRIMARY_METRICS, VariantDiagnostics
from .simulation import RingRoadResult, RingRoadVariant


DPI = 100
FIELD_CMAP = "RdYlGn"

# Qualitative experimental prior used only to color the comparison bars.  It
# is intentionally independent of every metric value shown in the figure.
PATTERN_SIMILARITY = {
    "reference": 1.00,
    "shifted_start": 0.90,
    "faster": 0.70,
    "slower": 0.70,
    "three_waves": 0.45,
    "one_wave": 0.40,
    "heavy_congestion": 0.10,
    "counter_wave": 0.05,
    "no_wave": 0.00,
}


def _style() -> None:
    sns.set_style("ticks")


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_speed_fields(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
    results: dict[str, RingRoadResult],
) -> Path:
    """Plot every main speed field with common physical axes and limits."""

    _style()
    arrays = [results[variant.key].speed_kmh for variant in variants]
    vmin = float(min(np.min(field) for field in arrays))
    vmax = float(max(np.max(field) for field in arrays))
    reference = results[variants[0].key]
    extent = [
        0.0,
        reference.config.duration_s,
        0.0,
        reference.config.circumference_m,
    ]
    column_count = 3 if len(variants) == 9 else min(4, len(variants))
    row_count = int(np.ceil(len(variants) / column_count))
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(4.8 * column_count, 4.0 * row_count),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    image = None
    used_axes = axes.ravel()[: len(variants)]
    for index, (ax, variant) in enumerate(zip(used_axes, variants)):
        image = ax.imshow(
            results[variant.key].speed_kmh,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=FIELD_CMAP,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        config = variant.config
        if variant.generation == "reverse_reference":
            subtitle = "spatially reflected reference"
        elif config.bottleneck_start_m is not None:
            bottleneck_length = config.bottleneck_end_m - config.bottleneck_start_m
            subtitle = (
                f"{bottleneck_length:.0f} m bottleneck, "
                f"target speed ×{config.bottleneck_speed_factor:.2g}"
            )
        elif config.perturbation_amplitude_m == 0.0:
            subtitle = (
                f"stable uniform start, vmax={config.maximum_speed_mps:.0f} m/s"
            )
        else:
            subtitle = (
                f"{config.wave_count} wave{'s' if config.wave_count != 1 else ''}, "
                f"vmax={config.maximum_speed_mps:.0f} m/s, "
                f"phase={config.perturbation_phase_rad / np.pi:.2g}π"
            )
        if index == 0:
            subtitle += " (reference)"
        ax.set_title(f"{variant.label}\n{subtitle}", fontsize=10)
    for ax in axes.ravel()[len(variants) :]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Ring position (m)")
    if image is None:
        raise AssertionError("no speed fields were plotted")
    colorbar = fig.colorbar(image, ax=used_axes.tolist(), shrink=0.86, pad=0.015)
    colorbar.set_label("Speed (km/h)")
    fig.suptitle("Synthetic ring-road speed fields", fontsize=14, fontweight="bold")
    return _save(fig, output_dir / "speed_fields.png")


def _metric_text(value: float) -> str:
    if abs(value) < 5.0e-8:
        value = 0.0
    if 0.0 < abs(value) < 0.01:
        return f"{value:.4f}"
    if abs(value) >= 100.0:
        return f"{value:.0f}"
    if abs(value) >= 10.0:
        return f"{value:.1f}"
    return f"{value:.2f}"


def plot_metric_comparison(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
    rows: list[dict[str, object]],
) -> Path:
    """Give each production and legacy primary metric an independent scale."""

    _style()
    row_by_key = {str(row["variant_key"]): row for row in rows}
    labels = [variant.label for variant in variants]
    y = np.arange(len(variants))
    similarity = np.asarray(
        [PATTERN_SIMILARITY.get(variant.key, 0.5) for variant in variants]
    )
    similarity_norm = Normalize(0.0, 1.0)
    similarity_cmap = plt.get_cmap("RdBu")
    colors = similarity_cmap(similarity_norm(similarity))
    column_count = 3
    row_count = int(np.ceil(len(PRIMARY_METRICS) / column_count))
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(18.0, 5.7 * row_count),
        constrained_layout=False,
        squeeze=False,
    )
    flat_axes = axes.ravel()
    for ax, spec in zip(flat_axes, PRIMARY_METRICS):
        values = np.array(
            [float(row_by_key[variant.key][spec["key"]]) for variant in variants]
        )
        bars = ax.barh(y, values, color=colors, height=0.64)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel(spec["label"])
        ax.set_title(spec["title"], fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        sns.despine(ax=ax)
        finite_max = float(np.max(np.abs(values)))
        padding = max(0.03 * finite_max, 0.01)
        lower = min(0.0, float(np.min(values)) - padding)
        upper = max(padding * 3.0, float(np.max(values)) + 5.0 * padding)
        ax.set_xlim(lower, upper)
        for bar, value in zip(bars, values):
            ax.text(
                max(float(value), 0.0) + padding,
                bar.get_y() + bar.get_height() / 2.0,
                _metric_text(float(value)),
                va="center",
                fontsize=8.5,
            )
    for unused_ax in flat_axes[len(PRIMARY_METRICS):]:
        unused_ax.axis("off")
    fig.text(
        0.12,
        0.135,
        "Production metrics",
        va="top",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.12,
        0.11,
        "Velocity MAPE compares cells directly.\n"
        "Bounded alignment permits only a global ±10 s time lag.\n"
        "Position-resolved PSD discards temporal phase at each position.\n"
        "Localized coherence tests phase locking in fixed roadway windows.",
        va="top",
        fontsize=10,
        linespacing=1.5,
    )
    fig.text(
        0.56,
        0.135,
        "Legacy notebook metrics",
        va="top",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.56,
        0.11,
        "2-D log-PSD discards both time and spatial phase.\n"
        "Welch 2-D coherence measures phase locking and may be\n"
        "unstable or uninformative when wave power is weak.",
        va="top",
        fontsize=10,
        linespacing=1.5,
    )
    colorbar_axis = fig.add_axes((0.35, 0.19, 0.30, 0.014))
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=similarity_norm, cmap=similarity_cmap),
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_ticks((0.0, 0.5, 1.0))
    colorbar.set_ticklabels(("Dissimilar", "Intermediate", "Similar"))
    colorbar.set_label(
        "Qualitative pattern similarity (scenario design; not a metric output)",
        labelpad=4,
    )
    fig.subplots_adjust(
        left=0.11, right=0.985, bottom=0.27, top=0.92, hspace=0.28, wspace=0.62
    )
    fig.suptitle(
        "Macro-metric comparison across ring-road variants",
        fontsize=14,
        fontweight="bold",
    )
    return _save(fig, output_dir / "metric_comparison.png")


def _selected_variants(
    variants: tuple[RingRoadVariant, ...], keys: tuple[str, ...]
) -> list[RingRoadVariant]:
    by_key = {variant.key: variant for variant in variants}
    missing = [key for key in keys if key not in by_key]
    if missing:
        raise ValueError(f"unknown diagnostic variants: {missing}")
    return [by_key[key] for key in keys]


def plot_time_alignment_diagnostics(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
    reference: RingRoadResult,
    diagnostics: dict[str, VariantDiagnostics],
    *,
    selected_keys: tuple[str, ...] = (
        "shifted_start",
        "counter_wave",
        "heavy_congestion",
        "no_wave",
    ),
) -> Path:
    """Show lag searches and aligned deficit residuals for meaningful cases."""

    _style()
    selected = _selected_variants(variants, selected_keys)
    residuals = [
        diagnostics[variant.key].alignment.aligned_sim_deficit
        - diagnostics[variant.key].alignment.aligned_gt_deficit
        for variant in selected
    ]
    limit = max(float(np.nanpercentile(np.abs(residual), 99.0)) for residual in residuals)
    limit = max(limit, np.finfo(np.float64).eps)
    fig, axes = plt.subplots(
        len(selected),
        2,
        figsize=(13.5, 3.5 * len(selected)),
        constrained_layout=True,
        squeeze=False,
    )
    image = None
    for row_index, (variant, residual) in enumerate(zip(selected, residuals)):
        result = diagnostics[variant.key].alignment
        curve_ax, residual_ax = axes[row_index]
        curve_ax.plot(result.lag_seconds, result.cosine_by_lag, marker="o", ms=3)
        curve_ax.axvline(0.0, color="0.5", linestyle=":", linewidth=1)
        curve_ax.axvline(
            result.best_lag_seconds,
            color=sns.color_palette()[3],
            linestyle="--",
            linewidth=1.5,
            label=f"selected lag = {result.best_lag_seconds:+.0f} s",
        )
        curve_ax.set_title(f"{variant.label}: bounded lag search")
        curve_ax.set_xlabel("Simulation lag relative to reference (s)")
        curve_ax.set_ylabel("Deficit cosine similarity (↑ better)")
        curve_ax.grid(True, alpha=0.3)
        curve_ax.legend(loc="best", fontsize=9)
        sns.despine(ax=curve_ax)

        lag_bins = result.best_lag_bins
        gt_start = max(-lag_bins, 0)
        overlap_times = reference.time_s[
            gt_start : gt_start + result.overlap_time_bins
        ]
        extent = [
            float(overlap_times[0]),
            float(overlap_times[-1] + reference.config.sample_interval_s),
            0.0,
            reference.config.circumference_m,
        ]
        image = residual_ax.imshow(
            residual,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        residual_ax.set_title(
            f"Aligned deficit residual: simulation − reference\n"
            f"symmetric error = {result.symmetric_deficit_error_percent:.1f}%"
        )
        residual_ax.set_xlabel("Reference time (s)")
        residual_ax.set_ylabel("Ring position (m)")
    if image is None:
        raise AssertionError("no alignment diagnostics were plotted")
    colorbar = fig.colorbar(image, ax=axes[:, 1].tolist(), shrink=0.9, pad=0.015)
    colorbar.set_label("Speed-deficit residual (m/s)")
    fig.suptitle(
        "Production bounded-global-time-alignment diagnostics",
        fontsize=14,
        fontweight="bold",
    )
    return _save(fig, output_dir / "time_alignment_diagnostics.png")


def plot_temporal_psd_diagnostics(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
    reference: RingRoadResult,
    diagnostics: dict[str, VariantDiagnostics],
    *,
    selected_keys: tuple[str, ...] = (
        "shifted_start",
        "counter_wave",
        "heavy_congestion",
        "no_wave",
    ),
) -> Path:
    """Compare position-frequency spectra for three interpretable variants."""

    _style()
    selected = _selected_variants(variants, selected_keys)
    selected_results = [diagnostics[variant.key].temporal_psd for variant in selected]
    log_min = min(
        float(np.nanmin(array))
        for result in selected_results
        for array in (result.gt_log_psd_db, result.sim_log_psd_db)
    )
    log_max = max(
        float(np.nanmax(array))
        for result in selected_results
        for array in (result.gt_log_psd_db, result.sim_log_psd_db)
    )
    delta_max = max(
        float(np.nanpercentile(np.abs(result.sim_log_psd_db - result.gt_log_psd_db), 99.0))
        for result in selected_results
    )
    delta_max = max(delta_max, np.finfo(np.float64).eps)
    fig, axes = plt.subplots(
        len(selected),
        3,
        figsize=(16.5, 3.5 * len(selected)),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    spectrum_image = None
    delta_image = None
    for row_index, (variant, result) in enumerate(zip(selected, selected_results)):
        extent = [
            float(result.frequencies_hz[0]),
            float(result.frequencies_hz[-1]),
            0.0,
            reference.config.circumference_m,
        ]
        spectrum_image = axes[row_index, 0].imshow(
            result.gt_log_psd_db,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            vmin=log_min,
            vmax=log_max,
            interpolation="nearest",
        )
        axes[row_index, 1].imshow(
            result.sim_log_psd_db,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            vmin=log_min,
            vmax=log_max,
            interpolation="nearest",
        )
        delta_image = axes[row_index, 2].imshow(
            np.abs(result.sim_log_psd_db - result.gt_log_psd_db),
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="magma",
            vmin=0.0,
            vmax=delta_max,
            interpolation="nearest",
        )
        axes[row_index, 0].set_title(f"{variant.label}\nReference log-PSD")
        axes[row_index, 1].set_title("Variant log-PSD")
        axes[row_index, 2].set_title(
            f"Absolute difference\nMAE = {result.log_psd_mae_db:.1f} dB"
        )
        axes[row_index, 0].set_ylabel("Ring position (m)")
        for ax in axes[row_index]:
            ax.set_xlabel("Temporal frequency (Hz)")
    if spectrum_image is None or delta_image is None:
        raise AssertionError("no PSD diagnostics were plotted")
    spectrum_bar = fig.colorbar(
        spectrum_image, ax=axes[:, :2].ravel().tolist(), shrink=0.9, pad=0.012
    )
    spectrum_bar.set_label("Log power (dB)")
    delta_bar = fig.colorbar(
        delta_image, ax=axes[:, 2].tolist(), shrink=0.9, pad=0.012
    )
    delta_bar.set_label("Absolute log-power difference (dB)")
    fig.suptitle(
        "Production position-resolved temporal-PSD diagnostics",
        fontsize=14,
        fontweight="bold",
    )
    return _save(fig, output_dir / "temporal_psd_diagnostics.png")


def render_ring_animation(
    output_dir: Path,
    variants: tuple[RingRoadVariant, ...],
    results: dict[str, RingRoadResult],
    *,
    frames_per_second: int = 15,
) -> Path:
    """Render synchronized rings in the same panel order as the speed fields."""

    _style()
    column_count = 3 if len(variants) == 9 else min(4, len(variants))
    row_count = int(np.ceil(len(variants) / column_count))
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(4.2 * column_count, 4.2 * row_count),
        constrained_layout=True,
        squeeze=False,
    )
    theta_road = np.linspace(0.0, 2.0 * np.pi, 200)
    scatters = []
    maximum_kmh = max(
        result.config.maximum_speed_mps * 3.6 for result in results.values()
    )
    used_axes = axes.ravel()[: len(variants)]
    for ax, variant in zip(used_axes, variants):
        result = results[variant.key]
        ax.plot(
            np.cos(theta_road),
            np.sin(theta_road),
            color="#cccccc",
            lw=6,
            zorder=1,
        )
        ax.plot(
            np.cos(theta_road),
            np.sin(theta_road),
            color="#888888",
            lw=1,
            ls="--",
            zorder=2,
        )
        theta = 2.0 * np.pi * result.trajectory_position_m[0] / result.config.circumference_m
        scatter = ax.scatter(
            np.cos(theta),
            np.sin(theta),
            c=result.trajectory_speed_kmh[0],
            cmap=FIELD_CMAP,
            vmin=0.0,
            vmax=maximum_kmh,
            s=42,
            edgecolors="black",
            linewidths=0.35,
            zorder=4,
        )
        ax.plot(
            [1.0, 1.11],
            [0.0, 0.0],
            color="#333333",
            linewidth=1.4,
            solid_capstyle="round",
            zorder=5,
        )
        scatters.append(scatter)
        ax.set_title(variant.label)
        ax.set_aspect("equal")
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.axis("off")
    for ax in axes.ravel()[len(variants) :]:
        ax.axis("off")
    colorbar = fig.colorbar(scatters[0], ax=used_axes.tolist(), shrink=0.75)
    colorbar.set_label("Vehicle speed (km/h)")
    title = fig.suptitle(
        "Synthetic ring-road trajectories — t = 0 s\n"
        "Position x = 0 at right-hand tick; x increases counterclockwise",
        fontweight="bold",
    )
    reference = results[variants[0].key]
    frame_stride = max(
        1,
        int(
            round(
                reference.config.sample_interval_s
                / reference.config.trajectory_sample_interval_s
            )
        ),
    )
    animation_frames = np.arange(
        0, reference.trajectory_position_m.shape[0] - 1, frame_stride
    )

    def update(frame: int):
        for scatter, variant in zip(scatters, variants):
            result = results[variant.key]
            theta = (
                2.0
                * np.pi
                * result.trajectory_position_m[frame]
                / result.config.circumference_m
            )
            scatter.set_offsets(np.column_stack((np.cos(theta), np.sin(theta))))
            scatter.set_array(result.trajectory_speed_kmh[frame])
        time_s = reference.trajectory_time_s[frame]
        title.set_text(
            f"Synthetic ring-road trajectories — t = {time_s:.0f} s\n"
            "Position x = 0 at right-hand tick; x increases counterclockwise"
        )
        return [*scatters, title]

    animation = FuncAnimation(
        fig, update, frames=animation_frames, interval=60, blit=False
    )
    path = output_dir / "ring_road_jams.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=frames_per_second))
    plt.close(fig)
    return path
