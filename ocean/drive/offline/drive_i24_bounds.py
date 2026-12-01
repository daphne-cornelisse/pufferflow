"""Compare symmetric continuous-action limits on the full I-24 focal tracks.

Run from the repository root with python -m ocean.drive.offline.drive_i24_bounds data/i24/json
and redirect stdout to a CSV file. Bounds and clip counts concern actions only.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

from ocean.drive.offline import dynamics as dyn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--principal-steer", action="store_true",
                        help="Use the equivalent steering angle in [-pi/2, pi/2] before clipping")
    args = parser.parse_args()
    raw = dyn.Limits(-math.inf, math.inf, math.inf, dyn.MAX_SPEED)
    grid = [dyn.Limits(-a, a, s, dyn.MAX_SPEED) for a, s in
            product((8, 16, 24, 32, 48, math.inf), (0.5, 0.7, 1.0, 1.3, math.inf))]
    totals = defaultdict(lambda: [0, 0, 0.0, 0, 0])
    seen = set()
    for path in sorted(args.scenes.glob("i24_*.json")):
        with path.open() as f:
            scene = json.load(f)
        meta = scene["metadata"]
        recording = int(meta["source_scene"])
        obj = scene["objects"][meta["sdc_track_index"]]
        key = recording, int(obj["id"])
        if key in seen or key[1] != int(meta["source_sdc_id"]):
            raise ValueError(f"Invalid focal vehicle in {path}")
        seen.add(key)
        runs = dyn.contiguous_poses(obj)
        poses = [p for run in runs for p in run]
        if len(poses) < 10 or max(math.dist(p[:2], poses[0][:2]) for p in poses) < 1:
            continue
        wheelbase = max(1.0, 0.6 * obj["length"])
        segments = [(run[0], [(q, *dyn.inverse_action(*p[2:], *q[2:], wheelbase, raw))
                               for p, q in zip(run, run[1:])]) for run in runs]
        if args.principal_steer:
            # The bicycle uses tan(steer), which is periodic over pi. atan2
            # can return an angle near pi when the logged signed speed is negative.
            segments = [(start, [(q, a, math.remainder(s, math.pi)) for q, a, s in pairs])
                        for start, pairs in segments]
        steps = sum(len(pairs) for _, pairs in segments)
        if not steps:
            continue
        for limits in grid:
            error = 0.0
            accel_hits = steer_hits = 0
            for pred, pairs in segments:
                for target, accel, steer in pairs:
                    accel_hits += abs(accel) > limits.accel_max
                    steer_hits += abs(steer) > limits.steer_max
                    pred = dyn.bicycle_step(*pred, wheelbase,
                                            dyn.clip(accel, limits.accel_min, limits.accel_max),
                                            steer, limits)[:5]
                    error += math.dist(pred[:2], target[:2])
            for group in (recording, "all"):
                row = totals[limits, group]
                row[0] += 1
                row[1] += steps
                row[2] += error / steps
                row[3] += accel_hits
                row[4] += steer_hits
    if not totals:
        raise ValueError("No eligible I-24 focal tracks")
    writer = csv.writer(sys.stdout)
    writer.writerow(["accel_limit_m_s2", "steer_limit_rad", "recording", "vehicles",
                     "steps", "continuous_ade_m", "accel_clipped_steps", "steer_clipped_steps"])
    for (limits, group), (n, steps, error, a, s) in totals.items():
        writer.writerow([limits.accel_max, limits.steer_max, group, n, steps, error / n, a, s])


if __name__ == "__main__":
    main()
