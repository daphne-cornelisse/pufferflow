# Drive dataset utilities

These are the offline processing utilities from PufferFlow's `i24` branch. The dataset layout, class IDs, units, frame conventions, and binary layouts are described in [data_format.md](data_format.md).

| Utility | Purpose |
|---|---|
| `i24.py` | Clean and sample the I-24 ground-truth tracks at 10 Hz. Export scenario JSON, compact trajectory binaries, the designated-vehicle index, and a source manifest. |
| `womd.py` | Convert Waymo scenario JSON to PufferFlow map binaries. |
| `common.py` | Validate scenarios, classify actors, and write the shared binary formats. |
| `dynamics.py` | PufferFlow's reference bicycle inverse, quantizer, and open-loop replay. |
| `sanity.py` | Upstream visual inspection utility for the original PufferFlow offline-library ABI. |

From the repository root, run the following to reproduce the Drive-port I-24 comparison. The second command reads the full scenario JSON, uses the copied compact writer, and adapts each record to the PufferDrive layout while preserving source frames and recording IDs. The third command uses the port's existing C bicycle dynamics for cars and trucks.

```bash
python3 utils/i24.py --i24-root /path/to/I24-3D --all-scenes --all-sdcs --output-dir data/i24
python3 scripts/drive_i24_maps.py data/i24 data/i24_port_maps
./puffer ade data/i24_port_maps logs/i24_ade
```

The table is in `logs/i24_ade/recordings.csv`. For behavioral-cloning preparation, `./puffer bc-prepare data/i24_port_maps data/bc_i24` produces labelled observations for the designated vehicle in each scenario. Its neighbors remain in the observations. Recordings 1 and 2 supply training rows, and recording 3 supplies validation rows. The [Drive guide](../ocean/drive/README.md) covers the anchor model and training command.
