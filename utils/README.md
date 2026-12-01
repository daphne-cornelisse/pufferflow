# Drive dataset utilities

These are the offline processing utilities from PufferFlow's `i24` branch. The dataset layout, class IDs, units, frame conventions, and binary layouts are described in [data_format.md](data_format.md).

| Utility | Purpose |
|---|---|
| `i24.py` | Clean and sample the I-24 ground-truth tracks at 10 Hz. Export scenario JSON, compact trajectory binaries, the designated-vehicle index, and a source manifest. |
| `womd.py` | Convert Waymo scenario JSON to PufferFlow map binaries. |
| `common.py` | Validate scenarios, classify actors, and write the shared binary formats. |
| [dynamics.py](../ocean/drive/offline/dynamics.py) | PufferFlow's reference bicycle inverse, quantizer, and open-loop replay. |
| `sanity.py` | Upstream visual inspection utility for the original PufferFlow offline-library ABI. |

From the repository root, run the following to reproduce the Drive-port I-24 comparison. The second command reads the full scenario JSON, uses the copied compact writer, and adapts each record to the PufferDrive layout while preserving source frames and recording IDs. The third command uses the port's existing C bicycle dynamics for cars and trucks.

```bash
python3 utils/i24.py --i24-root /path/to/I24-3D --all-scenes --all-sdcs --output-dir data/i24
python3 ocean/drive/offline/drive_i24_maps.py data/i24 data/i24_port_maps
./puffer ade data/i24_port_maps logs/i24_ade
```

The table is in `logs/i24_ade/recordings.csv`. For behavioral-cloning preparation, `./puffer bc-prepare data/i24_port_maps data/bc_i24` produces labelled observations for the designated vehicle in each scenario. Its neighbors remain in the observations. Recordings 1 and 2 supply training rows, and recording 3 supplies validation rows. The [Drive guide](../ocean/drive/README.md) covers the anchor model and training command.

To calibrate the continuous expert's action bounds, run the following from the repository root.

```bash
python3 -m ocean.drive.offline.drive_i24_bounds data/i24/json > i24_bounds.csv
```

The CSV reports per-recording and pooled vehicle-mean ADE plus the number of commands outside each limit. The grid includes independent acceleration and steering ablations and a replay with both action limits removed. Every replay uses the port's length-based wheelbase and 45 m/s speed cap.

Use `--principal-steer` to test wrapping each inferred steering angle to the equivalent value in [−π/2, π/2] before clipping. Both angles have the same tangent in the bicycle model. This isolates the effect of the inverse's angle convention when logged longitudinal velocity is negative.

## Bounded expert trajectory repair

Run the same offline calibration on both datasets from the repository root. The tool needs NumPy, a C compiler, and the Drive build's Linux raylib headers. Each output directory must be new.

```bash
python3 -m ocean.drive.offline.repair_replay data/i24_port_maps data/clean_expert_i24
python3 -m ocean.drive.offline.repair_replay ../PufferDrive/data/womd_bicycle_10000/binaries data/clean_expert_womd10k
```

**Bounds.** Longitudinal acceleration and braking are symmetric at ±11 m/s². The ±120° steering-wheel limit is converted with a constant **assumed** 15:1 steering ratio for every vehicle, giving ±8° (±0.139626 rad) at the modeled front wheel. The datasets do not supply calibrated per-vehicle ratios. Use `--ratio` to change the assumption. The existing speed cap is 45 m/s. The 257 uniformly spaced bins per head span these new bounds. These offline labels therefore have a different bin-to-command mapping from the current RL policy.

**Selection and inference.**

1. Use the existing 10 Hz valid flags and vehicle eligibility (at least ten valid states and a displacement of at least one metre from the first valid state). Score one focal vehicle per I-24 map and every eligible vehicle appearance per WOMD map. Recenter positions on the first valid frame for floating-point precision. Each contiguous segment starts at the original pose and velocity. Never bridge gaps.
2. Establish the baseline with the existing velocity/heading inverse at the new command limits. Flag tracks with mean open-loop continuous ADE strictly above 0.5 m. This is an error threshold, not a claim that the vehicle's maneuver was impossible. Easy tracks keep their original observations and bounded inverse labels.
3. For each flagged track, smooth XY inside each valid segment with the centered binomial kernel [1, 4, 6, 4, 1]/16 (±0.2 s). The points next to the endpoints use [1, 2, 1]/4 and the endpoints stay fixed. This filter preserves straight constant-speed travel and dampens frame-to-frame position jitter. It can round real corners. The reference for scoring is always the original XY.
4. Reconstruct a bounded bicycle trajectory from the original initial state. At each fitting step, use up to four future smoothed positions (0.4 s), expressed relative to the reconstructed vehicle frame. Estimate constant longitudinal speed by least squares on displacement versus time, then limit the acceleration needed to reach it. Estimate steering by least squares on lateral offsets using the first-order center-of-body bicycle displacement per unit steering tangent, `J = 0.5 d (1 + d / wheelbase)`, where `d` is signed predicted travel. Use `atan(sum(J * lateral) / (sum(J²) + 0.01 m²))` and apply the front-wheel bound. The denominator term damps ill-conditioned steering estimates near standstill. This reconstructs speed and heading without directly differentiating noisy logged velocity or heading. A separate ablation runs the same fit on unsmoothed XY.
5. Freeze the inferred actions and replay them in a second pass with the native bicycle integrator. For discrete ADE, round each frozen command to the nearest of 257 uniformly spaced bins. Neither replay receives position corrections. Compute mean XY error over valid transitions per trajectory, then weight trajectories equally. Compare both replays to the original positions. Adopt a repair only if continuous ADE strictly improves and discrete ADE does not increase. Report the candidate and retained results separately in the CSV. These are in-sample reconstruction errors with future positions available at label-generation time.
6. Persist only accepted repairs in `repaired.f32`. Use `tracks.csv` to identify the source map, actor index, frame count and zero-based row offset. A negative offset means use the original track and the baseline inverse with the recorded bounds. Each row is seven little-endian float32 values: x, y (original map coordinates, m), heading (rad), vx, vy (m/s), acceleration (m/s²), front-wheel steering angle (rad). The command at t advances to t+1. Segment ends have NaN commands and invalid frames have all-NaN rows. The stored poses are bicycle reconstructions, not independent observations. Source maps and the running RL configuration are untouched. The current native BC loader reads map binaries, not these sidecars.

## Offline visualizations

Save offline plots and videos under the corresponding dataset's `assets/` directory, for example `data/i24/assets/`. Run `python3 -m ocean.drive.offline.i24_expert_video --seed 42` to generate 30-second, 10 Hz GIFs of all three I-24 recordings. The renderer follows the bird’s-eye design in `utils/sanity.py`. It reads each exported vehicle’s full focal trajectory and joins the tracks by recording, absolute timestamp and map origin. Every valid logged vehicle intersecting the camera crop appears in green, including vehicles entering or leaving during the clip. Orange and dashed blue outlines show continuous and discrete expert replay for vehicles with ADE results. Each replay starts at the original valid segment boundary. The camera follows a seeded random eligible anchor. If the recording has no track long enough for 30 seconds, it follows an eligible anchor until its track ends, then switches to the nearest eligible vehicle covering the remaining time. The title identifies the current camera vehicle. The three diagnostic panels show its displacement error, x position and y position against clip time. Coordinates are in metres relative to the first center position in a fixed map frame. A line break and vertical marker identify camera handoffs. The 1920 × 1152 GIFs use Matplotlib at 160 DPI and stream frames through FFmpeg.

The [offline Drive guide](../ocean/drive/offline/README.md) covers BC training and evaluation. See the [anchor results](../ocean/drive/offline/assets/README.md) for the mixed checkpoint.
