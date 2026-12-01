"""Calibrate bounded bicycle expert labels on PufferDrive trajectory binaries."""
import argparse
import csv
import ctypes as ct
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def native(tmp):
    root = Path(__file__).resolve().parents[3]
    lib = Path(tmp) / "repair.so"
    subprocess.run(["cc", "-std=gnu11", "-O3", "-fno-strict-aliasing", "-fPIC", "-shared",
                    "-fvisibility=hidden", "-ffunction-sections", "-fdata-sections",
                    "-Wl,--gc-sections,-z,defs", "-Isrc", "-Ivendor",
                    "-Iraylib-5.5_linux_amd64/include", "ocean/drive/offline/repair_replay.c", "-lm",
                    "-o", str(lib)], cwd=root, check=True)
    replay = ct.CDLL(str(lib)).replay_vehicle
    replay.argtypes = [ct.c_int, ct.c_void_p, ct.c_float, ct.c_float, ct.c_float,
                       ct.c_int, ct.c_void_p, ct.c_void_p]
    replay.restype = ct.c_int
    return replay


def process(args, out, replay):
    index = args.maps / "i24.tsv"
    recording = {s: int(r) for s, r, _ in (line.split() for line in index.read_text().splitlines())} if index.exists() else {}
    maps = sorted(args.maps.glob("map_*.bin"))
    if not maps:
        raise ValueError("No trajectory maps")
    with (out / "tracks.csv").open("w") as table, (out / "repaired.f32").open("wb") as poses:
        writer = csv.writer(table)
        writer.writerow("scene,map,actor_index,agent_id,recording,steps,baseline_cont,baseline_disc,fit_raw_cont,fit_raw_disc,candidate_cont,candidate_disc,final_cont,final_disc,offset_rows,frames".split(","))
        for path in maps:
            data = path.read_bytes()
            name, focal, npred = struct.unpack_from("<16sii", data)
            name = name.rstrip(b'\0').decode()
            start = 24 + 4*npred
            actors, roads = struct.unpack_from("<ii", data, start)
            pos = start + 8
            for i in range(actors):
                _, kind, agent, n = struct.unpack_from("<iiii", data, pos)
                pos += 16
                block = pos
                pos += 52*n + 28
                if kind != 1 or (recording and i != focal):
                    continue
                fields = np.frombuffer(data, dtype="<f4", count=8*n, offset=block).reshape(8,n).copy()
                valid = fields[7].view("<i4") != 0
                if valid.sum() < 10:
                    continue
                origin = fields[:2,np.flatnonzero(valid)[0]].copy()
                fields[:2] -= origin[:,None]
                if np.hypot(fields[0,valid],fields[1,valid]).max() < 1:
                    continue
                length, = struct.unpack_from("<f", data, pos-24)

                def score(mode, states=None):
                    sums = np.zeros(2, dtype=np.float64)
                    steps = replay(n, fields.ctypes.data, length, 11., math.radians(120/args.ratio),
                                   mode, states.ctypes.data if states is not None else None, sums.ctypes.data)
                    if steps < 0:
                        raise MemoryError("Replay allocation failed")
                    return steps, sums/max(1,steps)

                steps, baseline = score(0)
                if not steps:
                    continue
                raw_fit = candidate = final = baseline
                offset = -1
                if baseline[0] > .5:
                    _, raw_fit = score(2)
                    states = np.full((n,7), np.nan, dtype="<f4")
                    _, candidate = score(1, states)
                    if np.all(candidate <= baseline) and candidate[0] < baseline[0]:
                        final = candidate
                        states[:,:2] += origin
                        offset = poses.tell() // 28
                        states.tofile(poses)
                writer.writerow([name,path.name,i,agent,recording[name] if recording else "WOMD",steps,
                                 *baseline,*raw_fit,*candidate,*final,offset,n])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ratio", type=float, default=15., help="steering wheel to front wheel angle ratio")
    args = parser.parse_args()
    if not math.isfinite(args.ratio) or args.ratio <= 0 or math.radians(120/args.ratio) > .70:
        parser.error("Front-wheel bound must fit the native integrator's 0.70 rad envelope")
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "result"
        out.mkdir()
        process(args,out,native(tmp))
        (out / "bounds.txt").write_text(f"accel_limit_m_s2 11\nsteering_wheel_limit_deg 120\nsteering_ratio {args.ratio}\nfront_wheel_limit_deg {120/args.ratio}\n")
        out.rename(args.output)


if __name__ == "__main__":
    main()
