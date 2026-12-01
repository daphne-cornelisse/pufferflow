# Drive offline experiments

[Current anchor results and video](assets/README.md) · [Dataset preparation and repair rules](../../../utils/README.md)

## I-24 BC anchor for spiced self-play

From the repository root, with the native Drive trainer built:

```bash
python3 -m ocean.drive.offline.i24_anchor_data data/i24_port_maps data/clean_expert_i24 data/bc_i24_all_rl
./puffer bc-train data/bc_i24_all_rl checkpoints/anchor/i24_all_spiced.pt 100 cuda --spiced
python3 -m ocean.drive.offline.i24_anchor_eval data/i24_port_maps data/bc_i24_all_rl checkpoints/anchor/i24_all_spiced.pt logs/i24_full_ade logs/i24_anchor_all_ade --device cuda
```

The preparation command stages the accepted reconstructed focal poses, keeps logged neighbors as context, and invokes the native observation encoder. Each observation at time t receives the saved expert command for t → t+1. Tracks without a repair use the original poses and calibrated inverse. The repair bounds constrain the physical expert labels. For BC, each label is rounded to the nearest bin of the actual RL acceleration and front-wheel steering lookup tables. Ties choose the lower bin. Both 257-element tables are saved in the dataset and embedded in the TorchScript checkpoint as `action_grid`. The evaluation verifies exact equality with the online grid.

Every eligible focal transition from recordings 1, 2 and 3 contributes to training. There is no validation split. The all-data run uses seed 42, Adam at 0.0001, batch size 2,048, 100 epochs, and the final checkpoint. The two factorized heads minimize summed categorical NLL. The frozen TorchScript model includes the training-set observation normalization and returns raw logits per action head.

Closed-loop evaluation starts from the original pose and velocity at each valid segment boundary. At each 0.1 s step the native encoder receives the focal vehicle’s predicted state and the other vehicles’ logged states. The policy controls the focal vehicle for the full valid interval without collision termination. The controls are either per-head argmax or independently sampled per-head (one stochastic rollout, seed 42). The original XY is the common scoring target. For comparison the evaluator reports log replay, the calibrated continuous expert, and those same expert commands executed on the RL bin grid. Reported ADE is averaged per vehicle and then across vehicles. This is in-sample reconstruction with human-replay neighbors. The self-play RL regularizer is a separate stage.

To continue the all-data anchor until a specified training accuracy is reached, use the native GPU trainer:

```bash
./puffer bc-continue data/bc_i24_all_rl checkpoints/anchor/i24_all_spiced.pt checkpoints/anchor/i24_all_within10.pt 0.99
```

The trainer restores the checkpoint weights and starts fresh Adam state at a learning rate of 0.0001. It checks the input normalization and action grid against the checkpoint. Every five additional epochs it scores the full training set with fixed weights. A head is correct when its highest-probability bin lies within ten bins (inclusive) of the label. The stopping metric averages the two heads equally. The output is checkpointed every 50 additional epochs and when the threshold is reached.

## Combined I-24 and WOMD 1k SDC anchor

Prepare with `python3 -m ocean.drive.offline.mixed_anchor_data data/bc_i24_all_rl data/womd_bicycle_1000/binaries data/bc_i24_womd1k_sdc`. The first 171,491 rows are the existing I-24 demonstrations. The next 90,000 come from the designated self-driving car in each of the 1,000 WOMD map headers. Other actors supply observation context. All consecutive valid SDC transitions are included, including stationary segments. The same bounded expert, repair acceptance criteria, online observation encoder, and RL action grid are used. The manifest `sources.csv` gives the per-track row ranges.

Train from scratch with `./puffer bc-train data/bc_i24_womd1k_sdc checkpoints/anchor/i24_womd1k_sdc_initial.pt 1 cuda --spiced`, then `./puffer bc-continue data/bc_i24_womd1k_sdc checkpoints/anchor/i24_womd1k_sdc_initial.pt checkpoints/anchor/i24_womd1k_sdc_within10.pt 0.99`. Training samples transitions uniformly from both datasets together. The stopping metric is the pooled within-ten-bin accuracy averaged equally across acceleration and steering.

## Audit the mixed checkpoint

Run these commands from the repository root. The I-24 evaluation uses the I-24 row manifest and its RL-grid expert labels. The checkpoint is the mixed anchor in both evaluations.

```bash
anchor=checkpoints/anchor/i24_womd1k_sdc_within10.pt
python3 -m ocean.drive.offline.anchor_accuracy data/bc_i24_womd1k_sdc "$anchor"
python3 -m ocean.drive.offline.i24_anchor_eval data/i24_port_maps data/bc_i24_all_rl "$anchor" logs/i24_full_ade logs/i24_womd1k_sdc_anchor/i24_audit --prefix-steps 90
python3 -m ocean.drive.offline.womd_anchor_audit ../PufferDrive/data/womd_bicycle_10000/binaries data/bc_i24_womd1k_sdc "$anchor" logs/i24_womd1k_sdc_anchor/womd_unseen_1k.csv --count 1000 --seed 42
python3 -m ocean.drive.offline.i24_expert_video --scene 3 --all-agents --anchor "$anchor"
```

The WOMD audit excludes scenario IDs in the BC training manifest before sampling from the remaining maps. It uses the same SDC observation builder and repairs as training. The GIF includes independent closed-loop trajectories for each visible eligible vehicle and stays in the I-24 dataset’s assets directory.

Prepared demonstrations, checkpoints, audit tables and videos live in the local workspace. The commands above generate them from the source datasets.
