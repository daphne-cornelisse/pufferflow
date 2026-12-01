"""Measure per-head within-ten-bin accuracy from a mixed-anchor row manifest."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def check(dataset, checkpoint):
    _, width, _, _, count, _ = (dataset / "schema.txt").read_text().split()
    width = int(width)
    data = np.memmap(dataset/"train.f32", dtype="<f4", mode="c").reshape(int(count), width+2)
    model = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    torch.set_num_threads(4)
    np.testing.assert_array_equal(model.action_grid.numpy(),
                                  np.fromfile(dataset/"action_grid.f32", "<f4").reshape(2,257))
    with (dataset/"sources.csv").open() as f:
        manifest = list(csv.DictReader(f))
    groups = defaultdict(lambda: np.zeros(3,dtype=np.int64))
    offset = 0
    for row in manifest:
        n = int(row["examples"])
        if int(row["row_offset"]) != offset:
            raise ValueError("Source manifest offsets differ from data order")
        sample = torch.from_numpy(data[offset:offset+n])
        for batch in sample.split(2048):
            if not len(batch):
                continue
            modes = torch.stack([head.argmax(1) for head in model(batch[:,:width])],1)
            hits = ((modes-batch[:,width:]).abs()<=10).sum(0).numpy()
            groups[row["dataset"]] += [len(batch), *hits]
        offset += n
    if offset != len(data):
        raise ValueError("Source manifest does not cover the training set")
    groups["all"] = sum(groups.values())
    print("dataset,rows,accel_hits,steer_hits,average_accuracy")
    for source,(n,a,s) in groups.items():
        print(f"{source},{n},{a},{s},{(a+s)/(2*n):.9f}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("checkpoint",type=Path)
    args=parser.parse_args()
    check(args.dataset,args.checkpoint)
