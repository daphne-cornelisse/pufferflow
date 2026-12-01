# Drive curriculum training

Build from the repository root. Set `LIBTORCH` to the root of a LibTorch distribution containing `include/` and `lib/`. The reference environment's installed Torch distribution also provides these C++ headers and libraries. Training uses the C simulator, the fused CUDA Drive encoder, the LibTorch C++ LSTM, and PufferLib 5’s FP32 CUDA kernels for GAE, PPO, and Muon.

```bash
export LIBTORCH=/home/daphne/code/PufferDrive/.venv/lib/python3.12/site-packages/torch
bash build.sh drive
./puffer train puffer_drive_curriculum \
  --wandb --wandb-project spiced_sp_flow --wandb-group DR \
  --wandb-run-name DR_2b_lr4.51e-3 --tag DR
```

The 2B-step budget and reference hyperparameters are in `config/drive.ini`. The four training maps are in `data/carla/binaries`. Each scene starts with 128 cars. The trainer samples a target speed for each car and increases density from 128 to 176 cars in steps of eight across seven equal intervals of the training budget. The final scene in each buffer takes the remaining agent slots. Episode length grows from 128 to 256. Both schedules are configurable in `config/drive.ini`. The fixed evaluation uses 128 cars per town and a 300-step episode at a target speed of 10 m/s.

Each standalone run and Protein trial writes its merged config to `logs/drive/<run_id>.ini` at startup. After each update it atomically refreshes the file with downsampled scalar curves under `[metrics]`. The last entry of each curve is its latest observed value. Full-resolution metrics and histograms are in `logs/drive/<run_id>/history.jsonl`, videos are alongside that history, and policy weights are in `checkpoints/drive/<run_id>/`. The roots follow `base.log_dir` and `base.checkpoint_dir`. The run ID is the Protein trial ID, the supplied `--base.run_id`, or an automatically assigned ID.

To rerun a saved standalone or sweep configuration, copy the settings preceding `[metrics]` into an overlay and give the new process a fresh ID and result pipe setting:

```bash
sed '/^\[metrics\]$/,$d' logs/drive/RUN_ID.ini > /tmp/drive-replay.ini
DRIVE_SWEEP_CONFIG=/tmp/drive-replay.ini ./puffer train --base.run_id=None --base.result_fd=0
```

With `--wandb`, it also streams metrics using curl and jq with netrc credentials or `WANDB_API_KEY`. Compare the final training metric `metrics/safe_cruising_score` and fixed evaluation metric `eval/carla_safe_cruising_rate`. The source run `jil34n5x` reported 0.80482 and 0.90180 respectively.

The trainer logs the native learner’s PPO diagnostics under `losses/`, episode aggregates under `environment/`, and cruise metrics under `metrics/`. Cruise scores are emitted when a scene finishes. W&B keeps the last reported score in its summary between episodes. Every 50 updates the trainer logs an advantage histogram.

The first update, every 250th update, and the final update include a self-play evaluation and a fixed CARLA evaluation. The self-play evaluation records a follow-camera MP4 from one of the four towns under `media/videos/` in the run directory. W&B publishes it as `render/self_play`.

To render a saved native policy, run `./puffer render CHECKPOINT OUTPUT.mp4`. The camera stays with the selected car while it is active and follows another car if that one leaves the scene.

Run the native Protein curriculum sweep with `./puffer sweep config/curriculum.ini --wandb`. The overlay specifies the search ranges and initial trial. It samples the training budget, learning rate, entropy coefficient, gamma, lambda, goal reward, speed reward weight and width, acceleration penalty, and LSTM layer count (1–3). Trial runs use the W&B group `drive_port_curriculum`, with sampled parameters stored in each run's config.

## Expert replay and behavioral cloning

The [offline guide](offline/README.md) contains the training commands. The [anchor audit](offline/assets/README.md) reports the mixed I-24 and WOMD checkpoint’s results.

Build the normal Drive executable as above. The offline input is a directory of PufferDrive trajectory binaries (`map_*.bin` from the PufferDrive WOMD or I-24 exporter). Each file contains the logged actor positions, velocities, headings, validity flags, goals, and road geometry. For full-length I-24 data from the copied PufferFlow converters, follow [the utility commands](../../utils/README.md). If starting with WOMD JSON, the source checkout's `utils/womd.py --data_folder JSON_DIR --output_dir MAP_DIR` produces this format. The native commands take new output paths.

```bash
./puffer ade data/womd_bicycle_1000/binaries logs/womd_ade
./puffer bc-prepare data/womd_bicycle_1000/binaries data/bc_womd
./puffer bc-train data/bc_womd checkpoints/anchor/womd.pt 3 cpu
```

**ADE.** For each consecutive pair of valid 10 Hz vehicle states, the PufferFlow inverse computes acceleration from the change in signed longitudinal velocity and steering from the wrapped heading change, wheelbase, and next velocity. Both replays clip to the Drive command limits. The discrete replay rounds each command to the nearest of the 257 bins per head. Both use the port's bicycle integrator. Each contiguous valid interval starts at its logged pose and velocity and then runs open-loop. The first pose and transitions across gaps contribute no error. Eligibility requires at least ten valid states and movement of at least one metre from the first valid position. Eligibility is independent of replay error.

The metric averages Euclidean position error over stepped frames per vehicle, then averages vehicles equally. `ade.csv` contains both errors and the number of scored transitions for every eligible track. `scenes.csv` records the input maps and counts. `summary.txt` records the aggregate. The 1,000 WOMD scenarios are a subset of the 10,000. I-24 uses a designated vehicle per scenario and aggregates by source recording in `recordings.csv`. Log replay uses `move_expert` to place each vehicle at its recorded pose.

| Input | Scenes | Eligible track appearances | Scored transitions | Continuous ADE (m) | Discrete ADE (m) |
|---|---:|---:|---:|---:|---:|
| WOMD 1k | 1,000 | 11,014 | 667,937 | 0.6670 | 0.7065 |
| WOMD 10k | 10,000 | 112,756 | 6,849,085 | 0.6579 | 0.6952 |

The I-24 full-length calibration used the following paired mean ADE values in metres. Each eligible source vehicle contributes once, even when it appears as a neighbor in other windows. The port applies its length-scaled bicycle to both cars and trucks.

| I-24 recording | Vehicles | Scored transitions | Log replay | Inferred continuous | Inferred discrete |
|---|---:|---:|---:|---:|---:|
| 1 | 312 | 48,702 | 0.000 | 0.234 | 1.351 |
| 2 | 114 | 32,079 | 0.000 | 0.725 | 2.143 |
| 3 | 280 | 90,710 | 0.000 | 1.271 | 2.170 |

**Demonstrations.** `bc-prepare` also places actors at their logged poses each frame and calls the online observation encoder. It pairs the 1,575 floats for a vehicle at frame *t* with the acceleration and steering bins inferred for *t → t+1*. It uses the Drive INI's fixed target speed and reward conditioning. Every eligible WOMD vehicle supplies labels. On I-24, only the designated vehicle supplies labels. Nearby logged actors supply observation context. The two split files are row-major float32 with the labels in the final two columns. The schema records feature count, class counts, and row counts. A deterministic scenario-ID split keeps each WOMD scene in one partition. I-24 instead uses source recordings 1 and 2 for training and recording 3 for validation. A vehicle appearing as context in many windows contributes labels only in its own window.

**Anchor.** `bc-train DATASET CHECKPOINT [EPOCHS] [cpu|cuda]` trains PufferFlow's feed-forward anchor architecture on the port's observations. It standardizes features using training rows only, applies three 704-unit ReLU layers, and predicts two 257-class categorical distributions. Adam minimizes the summed acceleration and steering cross-entropies with batch size 1,024 and learning rate 0.001. The default is ten epochs, with CUDA when available. The checkpoint is the epoch with the lowest held-out summed negative log-likelihood (NLL). The TorchScript export includes normalization and accepts float32 observations shaped `[B, 1575]`, returning acceleration and steering **logits** in that order. Loading with `torch::jit::load` and applying softmax per head gives the frozen anchor distributions. Training checks both reloaded heads against the in-memory model before publishing a checkpoint.

The three-epoch CPU run on WOMD 1k used 608,900 training examples from 905 scenes and 59,037 validation examples from 95 scenes. Epoch 1 had the best validation NLL (7.762, versus 8.244 for constant smoothed training-set action frequencies). Its exact-bin validation accuracies were 4.20% for acceleration and 24.48% for steering. These are supervised metrics. Evaluating the learned anchor in closed-loop driving is a separate experiment.

### I-24 anchor-regularized self-play

The curriculum overlay enables the frozen I-24 BC anchor. For a single run with this overlay, use:

```bash
DRIVE_SWEEP_CONFIG=config/curriculum.ini ./puffer train --train.total_timesteps=3000000000
```

The trainer verifies the checkpoint's action-bin values against the simulator before starting. It evaluates the anchor on observations from the RL rollout, using the anchor's training-time conditioning for its own inputs. PPO receives the sum of the per-head forward KL divergences from the frozen anchor to the current policy, averaged over active transitions and weighted by `train.anchor_coef`. The logs contain the unweighted `losses/anchor_kl`, the weighted `losses/reg_loss`, and the combined `losses/total`. A coefficient of zero disables anchor inference.
