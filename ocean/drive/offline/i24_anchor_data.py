"""Prepare native BC observations paired with the calibrated I-24 expert actions."""
import argparse
import csv
import ctypes as ct
import math
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from ocean.drive.offline.repair_replay import native


def prepare(maps, repairs, output, binary):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    bounds = dict(line.split() for line in (repairs/"bounds.txt").read_text().splitlines())
    limits = np.array([float(bounds["accel_limit_m_s2"]),
                       math.radians(float(bounds["front_wheel_limit_deg"]))], dtype="f4")
    sidecar = np.memmap(repairs/"repaired.f32", mode="r", dtype="<f4").reshape(-1,7)
    with (repairs/"tracks.csv").open() as f:
        tracks = list(csv.DictReader(f))
    source_index = {s:(int(r),int(a)) for s,r,a in
                    (line.split() for line in (maps/"i24.tsv").read_text().splitlines())}
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"maps"
        stage.mkdir()
        result = Path(tmp)/"dataset"
        replay = native(tmp)
        grid = np.empty((2,257),dtype="<f4")
        grid_fn=ct.CDLL(str(Path(tmp)/"repair.so")).drive_action_grid
        grid_fn.argtypes=[ct.c_void_p]
        grid_fn.restype=None
        grid_fn(grid.ctypes.data)
        labels = {}
        with (stage/"i24.tsv").open("w") as index:
            for r in tracks:
                scene = r["scene"]
                actor = int(r["agent_id"])
                recording = int(r["recording"])
                assert source_index[scene] == (recording,actor) and scene not in labels
                path = maps/r["map"]
                data = bytearray(path.read_bytes())
                sid,focal,predicted = struct.unpack_from("<16sii",data)
                # Full I-24 maps from drive_i24_maps always place the SDC first.
                assert sid.rstrip(b"\0").decode()==scene and focal==int(r["actor_index"])==0
                pos = 32+4*predicted
                _,kind,agent,n = struct.unpack_from("<4i",data,pos)
                assert kind==1 and agent==actor and n==int(r["frames"])
                fields = np.frombuffer(data,"<f4",count=13*n,offset=pos+16).reshape(13,n)
                valid = fields[7].view("<i4") != 0
                transitions = valid & np.r_[valid[1:],False]
                offset = int(r["offset_rows"])
                if offset>=0:
                    states = sidecar[offset:offset+n]
                    assert np.array_equal(np.isfinite(states[:,5]),transitions)
                    for col,field in enumerate((0,1,6,3,4)):
                        fields[field,valid] = states[valid,col]
                else:
                    inputs = fields[:8].copy()
                    inputs[:2] -= inputs[:2,np.flatnonzero(valid)[0],None]
                    length, = struct.unpack_from("<f",data,pos+16+52*n+4)
                    states = np.full((n,7),np.nan,"f4")
                    sums = np.zeros(2)
                    steps = replay(n,inputs.ctypes.data,length,*limits,0,states.ctypes.data,sums.ctypes.data)
                    assert steps==int(r["steps"])
                commands = states[transitions,5:]
                assert len(commands)==int(r["steps"]) and np.all(abs(commands)<=limits)
                labels[scene] = np.column_stack([
                    np.abs(commands[:,head,None]-values).argmin(axis=1)
                    for head,values in enumerate(grid)
                ])
                (stage/path.name).write_bytes(data)
                index.write(f"{scene}\t{recording}\t{agent}\n")

        subprocess.run([str(binary.resolve()),"bc-prepare",str(stage),str(result)], check=True)
        schema,obs,na,ns,ntrain,nval=(result/"schema.txt").read_text().split()
        assert schema=="drive_bc_v1" and na==ns=="257"
        datasets={split:np.memmap(result/(split+".f32"),dtype="<f4",mode="r+",
                                  shape=(int(count),int(obs)+2))
                  for split,count in (("train",ntrain),("validation",nval))}
        offsets=dict.fromkeys(datasets,0)
        with (result/"scenes.csv").open() as f:
            for r in csv.DictReader(f):
                target = labels.pop(r["scenario_id"])
                split = r["split"]
                assert len(target)==int(r["examples"]) and int(r["tracks"])==1
                assert split==("validation" if source_index[r["scenario_id"]][0]==3 else "train")
                i=offsets[split]
                datasets[split][i:i+len(target),-2:] = target
                offsets[split]+=len(target)
        assert not labels
        for split,ds in datasets.items():
            assert offsets[split]==len(ds)
            ds.flush()
        # Native intermediate ADE describes the old grid; retain the calibrated report.
        for filename in ("summary.txt","ade.csv","recordings.csv"):
            (result/filename).unlink()
        for filename in ("bounds.txt","tracks.csv"):
            shutil.copyfile(repairs/filename,result/filename)
        # Include every labelled transition. Native preparation writes scenes 1/2
        # first and scene 3 separately, so keep this order in the row manifest.
        with (result/"train.f32").open("ab") as train, (result/"validation.f32").open("rb") as val:
            shutil.copyfileobj(val,train)
        (result/"validation.f32").unlink()
        (result/"schema.txt").write_text(f"{schema} {obs} {na} {ns} {int(ntrain)+int(nval)} 0\n")
        with (result/"scenes.csv").open() as f:
            scenes=list(csv.DictReader(f))
        with (result/"scenes.csv").open("w") as f:
            writer=csv.DictWriter(f,fieldnames=[*scenes[0],"recording","row_offset"])
            writer.writeheader()
            offset=0
            for row in sorted(scenes,key=lambda r:r["split"]!="train"):
                row.update(split="train",recording=source_index[row["scenario_id"]][0],row_offset=offset)
                writer.writerow(row)
                offset+=int(row["examples"])
        assert offset==int(ntrain)+int(nval)
        grid.tofile(result/"action_grid.f32")
        (result/"bounds.txt").rename(result/"expert_bounds.txt")
        (result/"bounds.txt").write_text(f"acceleration_m_s2 {grid[0,0]} {grid[0,-1]}\nfront_wheel_rad {grid[1,0]} {grid[1,-1]}\n")
        result.rename(output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("maps","repairs","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--binary",type=Path,default=Path("./puffer"))
    args=parser.parse_args()
    prepare(args.maps,args.repairs,args.output,args.binary)
