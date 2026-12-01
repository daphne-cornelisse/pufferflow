"""Append one designated WOMD SDC per map to a prepared all-data I-24 BC split."""
import argparse
import configparser
import csv
import math
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np

from ocean.drive.offline.i24_anchor_eval import bindings
from ocean.drive.offline.repair_replay import native


def sdc(data):
    name, focal, predicted = struct.unpack_from("<16sii", data)
    offset = 24 + 4*predicted
    actors, _ = struct.unpack_from("<ii", data, offset)
    if not 0 <= focal < actors:
        raise ValueError(f"Invalid SDC index in {name!r}")
    offset += 8
    for index in range(focal+1):
        _, kind, actor, n = struct.unpack_from("<iiii", data, offset)
        offset += 16
        if index == focal:
            assert kind == 1
            fields = np.frombuffer(data, "<f4", 8*n, offset).reshape(8,n).copy()
            length, = struct.unpack_from("<f", data, offset+52*n+4)
            return name.rstrip(b"\0").decode(), actor, focal, length, fields
        offset += 52*n+28


def sdc_examples(path,lib,replay,config,limits,grid,width):
    name, actor, focal, length, fields=sdc(path.read_bytes())
    valid=fields[7].view("<i4")!=0
    ticks=np.flatnonzero(valid[:-1] & valid[1:])
    if not len(ticks):
        return name,actor,focal,len(valid),False,np.empty((0,width+2),dtype="<f4")
    origin=fields[:2,np.flatnonzero(valid)[0]].copy()
    fields[:2]-=origin[:,None]
    def score(mode):
        states=np.full((len(valid),7),np.nan,"f4")
        errors=np.zeros(2)
        steps=replay(len(valid),fields.ctypes.data,length,*limits,mode,states.ctypes.data,errors.ctypes.data)
        assert steps==len(ticks)
        return states,errors/steps
    states,baseline=score(0)
    repaired=False
    if baseline[0]>.5:
        proposed,err=score(1)
        if np.all(err<=baseline) and err[0]<baseline[0]:
            states=proposed
            states[:,:2]+=origin
            repaired=True
    rows=np.empty((len(ticks),width+2),"<f4")
    env=lib.eval_open(bytes(path),*config)
    if not env:
        raise ValueError(path)
    try:
        for j,t in enumerate(ticks):
            if not lib.teacher_observe(env,int(t),states[t].ctypes.data if repaired else None,rows[j].ctypes.data):
                raise ValueError(f"Missing transition {name} at frame {t}")
    finally:
        lib.eval_close(env)
    for h,values in enumerate(grid):
        rows[:,width+h]=np.abs(states[ticks,5+h,None]-values).argmin(axis=1)
    assert np.isfinite(rows).all()
    return name,actor,focal,len(valid),repaired,rows


def prepare(args, out, tmp):
    version, width, ah, sh, count, held = (args.i24/"schema.txt").read_text().split()
    assert (version,ah,sh,held)==("drive_bc_v1","257","257","0")
    width, count = int(width), int(count)
    assert (args.i24/"train.f32").stat().st_size == count*(width+2)*4
    for filename in ("train.f32","action_grid.f32","bounds.txt","expert_bounds.txt"):
        shutil.copyfile(args.i24/filename,out/filename)
    bounds=dict(line.split() for line in (out/"expert_bounds.txt").read_text().splitlines())
    limits=[float(bounds["accel_limit_m_s2"]),math.radians(float(bounds["front_wheel_limit_deg"]))]
    grid=np.fromfile(out/"action_grid.f32","<f4").reshape(2,257)
    lib=bindings(tmp)
    actual=np.empty_like(grid)
    lib.eval_grid(actual.ctypes.data)
    np.testing.assert_array_equal(actual,grid)
    replay=native(tmp)
    ini=configparser.ConfigParser()
    ini.read("config/drive.ini")
    config=[ini["env"].getfloat(k) for k in ("target_speed","reward_vehicle_collision","reward_offroad_collision","reward_goal")]
    with (out/"train.f32").open("ab") as dest, (out/"sources.csv").open("w") as manifest:
        writer=csv.writer(manifest)
        writer.writerow(["dataset","scenario","actor_index","agent_id","row_offset","examples","repaired"])
        with (args.i24/"scenes.csv").open() as f:
            for r in csv.DictReader(f):
                writer.writerow(["I24",r["scenario_id"],0,"",r["row_offset"],r["examples"],""])
        maps=sorted(args.maps.glob("map_*.bin"))
        assert len(maps)==1000
        seen=set()
        for path in maps:
            name,actor,focal,_,repaired,rows=sdc_examples(path,lib,replay,config,limits,grid,width)
            assert name not in seen
            seen.add(name)
            rows.tofile(dest)
            writer.writerow(["WOMD",name,focal,actor,count,len(rows),repaired])
            count+=len(rows)
    (out/"schema.txt").write_text(f"{version} {width} {ah} {sh} {count} 0\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("i24","maps","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out=Path(tmp)/"dataset"
        out.mkdir()
        prepare(args,out,tmp)
        out.rename(args.output)
