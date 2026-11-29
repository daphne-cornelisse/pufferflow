# Drive curriculum training

Build from the repository root. Set `LIBTORCH` to the root of a LibTorch distribution containing `include/` and `lib/`. The reference environment's installed Torch distribution also provides these C++ headers and libraries. Training uses the C simulator, the fused CUDA Drive encoder, and the LibTorch C++ LSTM and Adam APIs.

```bash
export LIBTORCH=/home/daphne/code/PufferDrive/.venv/lib/python3.12/site-packages/torch
bash build.sh drive
./puffer train puffer_drive_curriculum \
  --wandb --wandb-project spiced_sp_flow --wandb-group DR \
  --wandb-run-name DR_2b_lr4.51e-3 --tag DR
```

The 2B-step budget and reference hyperparameters are in `config/drive.ini`. The four training maps are in `data/carla/binaries`. Each scene starts with 128 cars. The trainer samples a target speed for each car and increases density by eight when mean absolute advantage falls below 0.05, up to 176 cars per scene. The fixed evaluation uses 128 cars per town and a 300-step episode at a target speed of 10 m/s.

The trainer writes history and policy checkpoints under `logs/<run>/`. With `--wandb`, it also streams metrics using curl and jq with netrc credentials or `WANDB_API_KEY`. Compare the final training metric `metrics/safe_cruising_score` and fixed evaluation metric `eval/carla_safe_cruising_rate`. The source run `jil34n5x` reported 0.80482 and 0.90180 respectively.
