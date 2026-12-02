# Synthetic ring-road macro experiments

This package extracts the optimal-velocity-model experiment from
`synth_ringroad.ipynb` so simulation, scoring, and plotting have one reusable
implementation. Generated arrays, tables, figures, and optional animation live
under `analysis/ringroad/` and are intentionally not tracked.

In addition to the notebook's five variants, the default suite includes a
no-wave control with exactly uniform initial spacing and zero perturbation
amplitude. Its density and desired-speed curve match the two-wave reference.
Because the baseline OVM is deliberately linearly unstable, zero perturbation
alone eventually amplifies floating-point noise into jams. The control therefore
uses sensitivity `2.5 * V'(h*)`, above the OVM stability threshold, so numerical
perturbations decay and the saved field remains genuinely wave-free.

Two additional stress tests are also included:

- The counter-wave case is an exact periodic spatial reflection of the
  reference field and trajectories. It preserves amplitudes and wave count but
  reverses propagation direction.
- The heavy-congestion case remains an OVM simulation, with a 450 m localized
  bottleneck that reduces target speed to 55%. It creates a persistent broad
  low-speed region and queue boundary while retaining internally consistent
  trajectories.

Run the complete default experiment (animation is off):

```bash
python -m eval.ringroad.cli run --output-dir analysis/ringroad/default
```

The stages can also be run independently. `score` and `plot` reuse the saved
arrays and do not rerun the OVM:

```bash
python -m eval.ringroad.cli simulate --output-dir analysis/ringroad/default
python -m eval.ringroad.cli score --output-dir analysis/ringroad/default
python -m eval.ringroad.cli plot --output-dir analysis/ringroad/default
```

Add `--animate` to `run` or `plot` to render `ring_road_jams.gif`. The GIF uses
the same 3×3 variant ordering as `speed_fields.png`, a shared simulation clock
and speed scale, and fixed ring orientation, so the two artifacts can be
compared panel by panel. The `plot` command reuses saved trajectories and does
not rerun simulation.

## Extracted baseline and explicit corrections

- The final notebook implementation records 150 seconds after an 80-second
  burn-in at 1-second intervals (an earlier duplicated cell used 300 seconds).
- The final notebook coherence settings are 50-second windows stepped by 15
  seconds (an earlier cell used 80/20). These final settings are the defaults.
- The notebook mixed physical simulation units with km/h arrays. Saved arrays
  now use meters, seconds, and m/s. Production metrics consume m/s directly;
  plots and both legacy notebook metrics convert explicitly to km/h.
- Space remains unwindowed in the two legacy 2-D spectral metrics because the
  ring is periodic. Time receives the notebook's Hann window.
- Invalid time-step/sample combinations and Welch configurations now raise
  clear errors rather than silently truncating or producing undefined scores.
- The current `pufferi24` environment does not install the optional `seaborn`
  package, so figures use Matplotlib's bundled `seaborn-v0_8-ticks` style and
  default categorical palette without adding a new dependency.

## Metrics

Production functions are imported directly rather than copied:

- `velocity_error()` gives conventional and stabilized MAPE, MAE, RMSE, bias,
  and support diagnostics.
- `align_speed_fields()` gives bounded global time alignment and all scalar
  diagnostics from `TimeAlignmentResult.summary()`.
- `compare_position_temporal_psd()` gives position-resolved temporal spectral
  comparisons and all scalar diagnostics from `TemporalPSDResult.summary()`.
- `compare_localized_welch_coherence()` gives position-localized Welch 2-D
  coherence, GT wave-power coverage, and scalar diagnostics from
  `WelchCoherenceResult.summary()`.

The extracted notebook's `legacy_2d_log_psd_distance()` and
`legacy_2d_coherence_distance()` are kept clearly labeled as legacy metrics.
The 2-D log-PSD is invariant to spatial translations as well as temporal ones.
The production position-resolved temporal PSD retains position, but on a
homogeneous periodic ring a rotated traveling wave can still have essentially
the same temporal power at every position. That is an honest limitation of
this synthetic geometry, not a reason to alter the production formula.

The extracted legacy magnitude-squared coherence also discards cross-spectral phase.
Consequently, it can report nearly perfect coherence for a consistently shifted
wave field; this limitation is reported rather than patched with a new metric.
The production coherence metric instead evaluates fixed overlapping roadway
windows, which restores coarse spatial localization while retaining tolerance
to a consistent time-phase offset. It still reports wave-power coverage because
coherence by itself is not an amplitude or missing-wave penalty.
