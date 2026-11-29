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

The trainer writes history and policy checkpoints under `logs/<run>/`. With `--wandb`, it also streams metrics using curl and jq with netrc credentials or `WANDB_API_KEY`. Compare the final training metric `metrics/safe_cruising_score` and fixed evaluation metric `eval/carla_safe_cruising_rate`. The source run `jil34n5x` reported 0.80482 and 0.90180 respectively.

The trainer logs the native learner’s PPO diagnostics under `losses/`, episode aggregates under `environment/`, and cruise metrics under `metrics/`. Cruise scores are emitted when a scene finishes. W&B keeps the last reported score in its summary between episodes. Every 50 updates the trainer logs an advantage histogram.

The first update, every 250th update, and the final update include a self-play evaluation and a fixed CARLA evaluation. The self-play evaluation records a follow-camera MP4 from one of the four towns under `media/videos/` in the run directory. W&B publishes it as `render/self_play`.

To render a saved native policy, run `./puffer render CHECKPOINT OUTPUT.mp4`. The camera stays with the selected car while it is active and follows another car if that one leaves the scene.

Run the native Protein curriculum sweep with `./puffer sweep config/curriculum.ini --wandb`. The overlay specifies the search ranges and initial trial. It samples the training budget, learning rate, entropy coefficient, gamma, lambda, goal reward, speed reward weight and width, acceleration penalty, and LSTM layer count (1–3). Trial runs use the W&B group `drive_port_curriculum`, with sampled parameters stored in each run's config.
