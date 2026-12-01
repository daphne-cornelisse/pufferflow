"""Score the trained checkpoint on a seeded sample of unseen WOMD SDCs."""
import argparse
import configparser
import csv
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from .i24_anchor_eval import bindings, rollout
from .mixed_anchor_data import sdc_examples
from .repair_replay import native


@torch.inference_mode()
def run(args):
    with (args.dataset / "sources.csv").open() as f:
        training = {r["scenario"] for r in csv.DictReader(f) if r["dataset"] == "WOMD"}
    candidates = {}
    for path in args.maps.glob("map_*.bin"):
        with path.open("rb") as f:
            scenario = f.read(16).rstrip(b"\0").decode()
        if scenario not in training:
            if scenario in candidates:
                raise ValueError(f"Duplicate scenario {scenario}")
            candidates[scenario] = path
    selection = random.Random(args.seed).sample(sorted(candidates), args.count)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    model = torch.jit.load(str(args.checkpoint), map_location=args.device).eval()
    _, width, _, _, _, _ = (args.dataset / "schema.txt").read_text().split()
    width = int(width)
    ini = configparser.ConfigParser()
    ini.read("config/drive.ini")
    conditioning = [ini["env"].getfloat(k) for k in
                    ("target_speed","reward_vehicle_collision","reward_offroad_collision","reward_goal")]
    bounds = dict(line.split() for line in (args.dataset / "expert_bounds.txt").read_text().splitlines())
    limits = [float(bounds["accel_limit_m_s2"]), np.deg2rad(float(bounds["front_wheel_limit_deg"]))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        lib = bindings(tmp)
        replay = native(tmp)
        grid = np.empty((2,257),dtype="f4")
        lib.eval_grid(grid.ctypes.data)
        np.testing.assert_array_equal(grid, model.action_grid.cpu().numpy())
        np.testing.assert_array_equal(grid, np.fromfile(args.dataset/"action_grid.f32","<f4").reshape(2,257))
        report = Path(tmp) / "scores.csv"
        with report.open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["scenario","agent","steps","accel_hits","steer_hits","expert","argmax","sampled"])
            for i in range(0,len(selection),24):
                group, batches = [], []
                offset = 0
                for scenario in selection[i:i+24]:
                    path = candidates[scenario]
                    name, actor, _, frames, _, data = sdc_examples(path,lib,replay,conditioning,limits,grid,width)
                    if name != scenario or not len(data):
                        raise ValueError(f"Invalid SDC data in {path}")
                    group.append(dict(map=path.name, scenario=name, agent=actor, frames=frames,
                                      steps=len(data), row_offset=offset))
                    offset += len(data)
                    batches.append(data)
                data = np.concatenate(batches)
                batch = torch.from_numpy(data).to(args.device)
                predicted = torch.stack([h.argmax(1) for h in model(batch[:,:-2])],1)
                hits = ((predicted-batch[:,-2:]).abs()<=10).cpu().numpy()
                errors = [rollout(lib,group,args,model,data,conditioning,mode)
                          for mode in ("expert","argmax","sampled")]
                for j,r in enumerate(group):
                    counts=hits[r["row_offset"]:r["row_offset"]+r["steps"]].sum(0)
                    writer.writerow([r["scenario"],r["agent"],r["steps"],*counts,*[v[j] for v in errors]])
        report.replace(args.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("maps","dataset","checkpoint","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--count",type=int,default=1000)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--device",default="cpu")
    run(parser.parse_args())
