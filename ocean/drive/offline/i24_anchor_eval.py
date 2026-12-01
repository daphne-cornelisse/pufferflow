"""Evaluate a frozen anchor against the original I-24 tracks with logged neighbors."""
import argparse
import configparser
import csv
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch


def bindings(tmp):
    root=Path(__file__).resolve().parents[3]
    libpath=Path(tmp)/"eval.so"
    subprocess.run(["cc","-std=gnu11","-O3","-shared","-fPIC","-fvisibility=hidden",
                    "-ffunction-sections","-fdata-sections","-I.","-Isrc","-Ivendor",
                    "-Iraylib-5.5_linux_amd64/include","ocean/drive/offline/i24_anchor_eval.c",
                    "-Wl,--gc-sections,-z,defs","raylib-5.5_linux_amd64/lib/libraylib.a",
                    "-lm","-lGL","-lX11","-lpthread","-ldl","-o",str(libpath)],cwd=root,check=True)
    lib=ct.CDLL(str(libpath))
    ptr=ct.c_void_p
    lib.eval_open.argtypes=[ct.c_char_p]+[ct.c_float]*4
    lib.eval_open.restype=ptr
    lib.eval_observe.argtypes=[ptr,ct.c_int,ptr]
    lib.teacher_observe.argtypes=[ptr,ct.c_int,ptr,ptr]
    lib.eval_step.argtypes=[ptr,ct.c_int,ct.c_int]
    lib.eval_step.restype=ct.c_double
    lib.eval_close.argtypes=[ptr]
    lib.eval_close.restype=None
    lib.eval_grid.argtypes=[ptr]
    lib.eval_grid.restype=None
    lib.eval_pose.argtypes=[ptr,ptr]
    lib.eval_pose.restype=None
    return lib


def rollout(lib, group, args, policy, data, config, mode, prefix_steps=0):
    states=[]
    steps=np.zeros(len(group),dtype=int)
    errors=np.zeros(len(group))
    prefix_errors=np.zeros(len(group))
    obs=np.empty((len(group),data.shape[1]-2),dtype="f4")
    try:
        for r in group:
            env=lib.eval_open(bytes(args.maps/r["map"]),*config)
            if not env:
                raise ValueError(r["map"])
            states.append(env)
        for t in range(max(int(r["frames"]) for r in group)-1):
            active=[j for j,env in enumerate(states) if lib.eval_observe(env,t,obs[j].ctypes.data)]
            if not active:
                continue
            if mode=="expert":
                actions=np.stack([data[int(group[j]["row_offset"])+steps[j],-2:] for j in active])
            else:
                logits=policy(torch.from_numpy(obs[active]).to(args.device))
                if mode=="sampled":
                    heads=[torch.multinomial(x.softmax(1),1)[:,0] for x in logits]
                else:
                    heads=[x.argmax(1) for x in logits]
                actions=torch.stack(heads,1).cpu().numpy()
            for j,(a,s) in zip(active,actions):
                error=lib.eval_step(states[j],int(a),int(s))
                errors[j]+=error
                if steps[j]<prefix_steps:
                    prefix_errors[j]+=error
                steps[j]+=1
        assert np.array_equal(steps,[int(r["steps"]) for r in group])
        if prefix_steps:
            return errors/steps, prefix_errors/np.minimum(steps,prefix_steps)
        return errors/steps
    finally:
        for env in states:
            lib.eval_close(env)


@torch.inference_mode()
def main(args):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    policy=torch.jit.load(str(args.checkpoint),map_location=args.device).eval()
    with (args.data/"tracks.csv").open() as f:
        tracks={r["scene"]:r for r in csv.DictReader(f)}
    with (args.data/"scenes.csv").open() as f:
        rows=[{**tracks[r["scenario_id"]],**r} for r in csv.DictReader(f)]
    rows.sort(key=lambda r:int(r["frames"]))
    schema,features,ha,hs,count,holdout=(args.data/"schema.txt").read_text().split()
    assert (schema,ha,hs,holdout)==("drive_bc_v1","257","257","0")
    data=np.memmap(args.data/"train.f32",dtype="<f4",mode="r").reshape(int(count),int(features)+2)
    ini=configparser.ConfigParser()
    ini.read("config/drive.ini")
    config=[ini["env"].getfloat(k) for k in ("target_speed","reward_vehicle_collision","reward_offroad_collision","reward_goal")]
    with (args.replay/"ade.csv").open() as f:
        logged={r["scenario_id"]:r for r in csv.DictReader(f)}
    assert len(rows)==len(logged) and sum(int(r["steps"]) for r in rows)==len(data)
    with tempfile.TemporaryDirectory() as tmp:
        lib=bindings(tmp)
        grid=np.empty((2,257),"f4")
        lib.eval_grid(grid.ctypes.data)
        np.testing.assert_array_equal(grid,policy.action_grid.cpu().numpy())
        np.testing.assert_array_equal(grid,np.fromfile(args.data/"action_grid.f32","<f4").reshape(2,257))
        metrics=[]
        for start in range(0,len(rows),24):
            group=rows[start:start+24]
            modes={}
            for mode in ("expert","argmax","sampled"):
                scores=rollout(lib,group,args,policy,data,config,mode,args.prefix_steps)
                if args.prefix_steps:
                    modes[mode],modes[f"{mode}_first_{args.prefix_steps}"]=scores
                else:
                    modes[mode]=scores
            for i,r in enumerate(group):
                log=logged[r["scenario_id"]]
                assert (log["agent_id"],log["steps"])==(r["agent_id"],r["steps"])
                metrics.append(dict(scene=r["scenario_id"],recording=r["recording"],agent=r["agent_id"],
                                    steps=r["steps"],log_replay=float(log["log_ade_m"]),
                                    continuous_expert=float(r["final_cont"]),
                                    **{k:float(v[i]) for k,v in modes.items()}))
            print(f"Scored {len(metrics)}/{len(rows)}",flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"tracks.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    with (args.output/"summary.csv").open("w") as f:
        writer=csv.writer(f)
        keys=["log_replay","continuous_expert","expert","argmax","sampled"]
        if args.prefix_steps:
            keys.extend(f"{mode}_first_{args.prefix_steps}" for mode in ("expert","argmax","sampled"))
        writer.writerow(["recording","tracks","steps",*keys])
        for recording in ["1","2","3","all"]:
            subset=[r for r in metrics if recording=="all" or r["recording"]==recording]
            writer.writerow([recording,len(subset),sum(int(r["steps"]) for r in subset),
                             *[np.mean([r[k] for r in subset]) for k in keys]])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("maps","data","checkpoint","replay","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--prefix-steps",type=int,default=0,help="Also report ADE over the first N scored transitions per track")
    args=parser.parse_args()
    if args.prefix_steps<0:
        parser.error("prefix-steps must be nonnegative")
    main(args)
