"""Render time-aligned expert action replay in each I-24 recording's map frame."""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import seaborn as sns

from ocean.drive.offline import dynamics
from ocean.drive.offline.repair_replay import native
from utils.sanity import _box

GT, CONT, DISC = "#318746", "#b6500c", "#364eb1"
FRAMES = 300


def xy(seq):
    return np.array([(p["x"], p["y"]) for p in seq])


def recording_tracks(dataset, number):
    manifest=json.loads((dataset/"manifest.json").read_bytes())
    tracks={}
    for path,source in zip(manifest["files"],manifest["selected_sdcs"],strict=True):
        if source["scene"]!=number:
            continue
        scene=json.loads((dataset/path).read_bytes())
        m=scene["metadata"]
        obj=scene["objects"][m["sdc_track_index"]]
        assert obj["id"]==source["id"] and obj["id"] not in tracks
        origin=np.array([m["coordinate_origin_m"][k] for k in ("x","y")])
        tick=round(10*m["source_start_time_unix"])
        tracks[obj["id"]]=(obj,origin,tick,xy(obj["position"])+origin,Path(path))
    return tracks


def camera(tracks,rows,rng):
    for want_handoff in (False,True):
        for agent in rng.permutation(list(rows)):
            obj,_,tick,world,_=tracks[agent]
            n=len(world)
            if n<100 or (n<FRAMES)!=want_handoff:
                continue
            begin=max(0,(n-FRAMES)//2)
            stop=min(n,begin+FRAMES)
            if not all(obj["valid"][begin:stop]):
                continue
            ids=[agent]*(stop-begin)
            if want_handoff:
                handoff=tick+stop
                choices=[]
                for other in rows:
                    body,_,first,pos,_=tracks[other]
                    j=handoff-first
                    needed=FRAMES-len(ids)
                    if j>=0 and j+needed<=len(pos) and all(body["valid"][j:j+needed]):
                        choices.append((np.linalg.norm(world[stop-1]-pos[j]),other))
                if not choices:
                    continue
                ids.extend([min(choices)[1]]*needed)
            return tick+begin,np.array(ids)
    raise ValueError("No camera track coverage for requested duration")


def replay(row, obj, saved, native_replay, limits):
    gt = np.column_stack((xy(obj["position"]),obj["heading"],xy(obj["velocity"]))).astype("f4")
    valid=np.array(obj["valid"])
    n=len(gt)
    offset=int(row["offset_rows"])
    if offset>=0:
        commands=saved[offset:offset+n,5:]
    else:
        fields=np.zeros((8,n),"f4")
        fields[:2]=gt[:,:2].T-gt[np.flatnonzero(valid)[0],:2,None]
        fields[3:5]=gt[:,3:].T
        fields[6]=gt[:,2]
        fields[7].view("i4")[:]=valid
        states=np.full((n,7),np.nan,"f4")
        sums=np.zeros(2)
        steps=native_replay(n,fields.ctypes.data,obj["length"],limits.accel_max,limits.steer_max,0,
                            states.ctypes.data,sums.ctypes.data)
        assert steps==int(row["steps"])
        commands=states[:,5:]
    tracks=[np.full((n,3),np.nan) for _ in range(2)]
    peaks=(limits.accel_max,limits.steer_max)
    for t in np.flatnonzero(valid):
        if t==0 or not valid[t-1]:
            states=[tuple(map(float,gt[t]))]*2
        else:
            u=commands[t-1]
            bins=[dynamics.quantize_bin(v,-p,p,257) for v,p in zip(u,peaks)]
            rounded=[dynamics.bin_center(-p,p,257,b) for p,b in zip(peaks,bins)]
            states=[dynamics.bicycle_step(*p,max(1,.6*obj["length"]),*cmd,limits)[:5]
                    for p,cmd in zip(states,(u,rounded))]
        for track,state in zip(tracks,states):
            track[t]=state[:3]
    # Reproduce the published per-agent ADE before cropping the replay.
    scored=np.r_[False,valid[1:] & valid[:-1]]
    for k,track in zip(("final_cont","final_disc"),tracks):
        err=np.linalg.norm(track[scored,:2]-gt[scored,:2],axis=1).mean()
        if abs(err-float(row[k]))>.015:
            raise ValueError(f"{row['scene']} {k}: replay {err}, recorded {row[k]}")
    return tracks


def anchor_context(checkpoint,dataset,tmp):
    import configparser
    import torch
    from ocean.drive.offline.i24_anchor_eval import bindings

    torch.set_num_threads(1)
    policy=torch.jit.load(str(checkpoint),map_location="cpu").eval()
    with (dataset/"scenes.csv").open() as f:
        scenes={r["scenario_id"]:r for r in csv.DictReader(f)}
    _,width,_,_,n,_=(dataset/"schema.txt").read_text().split()
    data=np.memmap(dataset/"train.f32",dtype="<f4",mode="r").reshape(int(n),int(width)+2)
    ini=configparser.ConfigParser()
    ini.read("config/drive.ini")
    settings=[ini["env"].getfloat(k) for k in ("target_speed","reward_vehicle_collision","reward_offroad_collision","reward_goal")]
    lib=bindings(tmp)
    grid=np.empty((2,257),"f4")
    lib.eval_grid(grid.ctypes.data)
    np.testing.assert_array_equal(policy.action_grid.numpy(),grid)
    return policy,scenes,data,settings,lib


def anchor_paths(context,row,maps,obj):
    import torch
    policy,scenes,data,settings,lib=context
    scene=scenes[row["scene"]]
    width=data.shape[1]-2
    paths=[]
    with torch.inference_mode():
        for mode in ("anchor","expert"):
            env=lib.eval_open(bytes(maps/scene["map"]),*settings)
            if not env:
                raise ValueError(scene["map"])
            try:
                path=np.full((len(obj["valid"]),3),np.nan,"f4")
                obs=np.empty((1,int(width)),"f4")
                steps=0
                total=0.
                for t in range(len(path)-1):
                    if not lib.eval_observe(env,t,obs.ctypes.data):
                        continue
                    lib.eval_pose(env,path[t].ctypes.data)
                    if mode=="anchor":
                        actions=[int(head.argmax(1).item()) for head in policy(torch.from_numpy(obs))]
                    else:
                        actions=data[int(scene["row_offset"])+steps,-2:].astype(int)
                    total+=lib.eval_step(env,*actions)
                    lib.eval_pose(env,path[t+1].ctypes.data)
                    steps+=1
                assert steps==int(row["steps"])
                print(f"agent {obj['id']} {mode} full-track ADE {total/steps:.5f} m",flush=True)
                paths.append(path.astype(float))
            finally:
                lib.eval_close(env)
    return paths


def render(dataset,clean_dir,number,rows,rng,native_replay,checkpoint=None,context=None,maps=None,all_agents=False):
    tracks=recording_tracks(dataset,number)
    start,centers=camera(tracks,rows,rng)
    cam=np.array([tracks[agent][3][start+t-tracks[agent][2]] for t,agent in enumerate(centers)])
    anchor=tracks[centers[0]]
    scene=json.loads((dataset/anchor[4]).read_bytes())
    saved=np.memmap(clean_dir/"repaired.f32",mode="r",dtype="<f4").reshape(-1,7)
    bounds=dict(line.split() for line in (clean_dir/"bounds.txt").read_text().splitlines())
    accel=float(bounds["accel_limit_m_s2"])
    limits=dynamics.Limits(-accel,accel,math.radians(float(bounds["front_wheel_limit_deg"])),45)
    series={}
    for agent,(obj,origin,tick,world,_) in tracks.items():
        left=max(0,tick-start)
        right=min(FRAMES,tick+len(world)-start)
        if right<=left:
            continue
        window=slice(start+left-tick,start+right-tick)
        gt=np.column_stack((world,obj["heading"]))
        valid=np.array(obj["valid"],dtype=bool)
        # Include an actor even if only a corner of its body touches the crop.
        radius=.5*math.hypot(obj["length"],obj["width"])
        visible=np.all(abs(world[window]-cam[left:right])<=[55+radius,20+radius],axis=1)
        if not np.any(valid[window] & visible):
            continue
        paths=[gt]
        overlays=[]
        if checkpoint and agent in rows and (all_agents or agent in centers):
            overlays=anchor_paths(context,rows[agent],maps,obj)
        elif not checkpoint and agent in rows:
            overlays=replay(rows[agent],obj,saved,native_replay,limits)
        if overlays:
            for path in overlays:
                path[:,:2]+=origin
                paths.append(path)
        clipped=np.full((len(paths),FRAMES,3),np.nan)
        for i,path in enumerate(paths):
            clipped[i,left:right]=np.where(valid[window,None],path[window],np.nan)
        series[agent]=clipped

    sns.set_theme(style="white",context="notebook")
    fig=plt.figure(figsize=(12,7.2))
    grid=fig.add_gridspec(2,3,height_ratios=[2.5,1],hspace=.35,wspace=.38)
    ax=fig.add_subplot(grid[0,:])
    panels=[fig.add_subplot(grid[1,i]) for i in range(3)]
    fig.subplots_adjust(left=.065,right=.975,top=.85,bottom=.12)
    title=fig.suptitle("",x=.065,ha="left",weight="normal")
    fig.legend(handles=[Patch(facecolor=GT,label="Logged ground truth"),
                        Line2D([],[],color=CONT,label="BC anchor (argmax)" if checkpoint else "Continuous expert"),
                        Line2D([],[],color=DISC,ls="--",label="Expert on RL grid" if checkpoint else "Discrete expert")],
               loc="upper left",bbox_to_anchor=(.08,.93),ncol=3,frameon=False)
    times=np.arange(FRAMES)/10
    changes=np.flatnonzero(centers[1:]!=centers[:-1])+1
    segments=np.split(np.arange(FRAMES),changes)
    # Use one map origin throughout; a camera handoff starts a distinct line.
    # Subtract the first center position for readable coordinates in metres.
    origin=cam[0]
    for indices in segments:
        agent=centers[indices[0]]
        paths=series[agent]
        for i,color,style in ((0,GT,"-"),(1,CONT,":"),(2,DISC,"--")):
            for component,panel in enumerate(panels[1:]):
                panel.plot(times[indices],paths[i,indices,component]-origin[component],
                           color=color,ls=style,lw=1.4)
            if i:
                error=np.linalg.norm(paths[i,indices,:2]-paths[0,indices,:2],axis=1)
                panels[0].plot(times[indices],error,color=color,ls=style,lw=1.4)
    for panel,label in zip(panels,("Position error (m)","Position x (m)","Position y (m)")):
        panel.set(xlim=(0,30),xlabel="Clip time (s)",ylabel=label)
        for change in changes:
            panel.axvline(times[change],color="#828282",lw=.7,ls="--")
        sns.despine(ax=panel)
    panels[0].set_ylim(0,max(.1,panels[0].get_ylim()[1]))
    cursors=[panel.axvline(0,color="#333333",lw=.8) for panel in panels]
    assets=dataset/"assets"
    assets.mkdir(exist_ok=True)
    kind=f"{checkpoint.stem}_anchor_rollout" if checkpoint else "expert_replay"
    if all_agents:
        kind+="_all_agents"
    output=assets/f"scene_{number}_{kind}.gif"
    temporary=output.with_suffix(".partial.gif")
    # Stream high-resolution frames so peak memory does not scale with duration.
    writer=FFMpegWriter(fps=10,codec="gif",extra_args=[
        "-filter_complex_threads","1","-filter_complex",
        "split[a][b];[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1:dither=none",
        "-loop","0"])
    seen=set()
    with writer.saving(fig,str(temporary),dpi=160):
        for t in range(FRAMES):
            ax.clear()
            cx,cy=cam[t]
            title.set_text(f"I-24 scene {number}   /   tracking vehicle {centers[t]}")
            ax.set(xlim=(cx-55,cx+55),ylim=(cy-20,cy+20),aspect="equal")
            ax.set_axis_off()
            for road in scene["roads"]:
                if road["type"] not in ("road_edge","road_line"):
                    continue
                points=xy(road["geometry"])+anchor[1]
                edge=road["type"]=="road_edge"
                ax.plot(*points.T,color="#8f969d" if edge else "#c5cbd0",ls="-" if edge else "--",lw=.9)
            for agent,paths in series.items():
                o=tracks[agent][0]
                x,y=paths[0,t,:2]
                if not np.isfinite(x):
                    continue
                # Exact axis-aligned extents of the oriented ground-truth box.
                c=abs(math.cos(paths[0,t,2])); s=abs(math.sin(paths[0,t,2]))
                hx=(c*o["length"]+s*o["width"])/2
                hy=(s*o["length"]+c*o["width"])/2
                if abs(x-cx)>55+hx or abs(y-cy)>20+hy:
                    continue
                seen.add(agent)
                for i,(path,color) in enumerate(zip(paths,(GT,CONT,DISC))):
                    x,y,h=path[t]
                    _box(ax,x,y,h,o["length"],o["width"],facecolor=GT if i==0 else "none",
                         edgecolor=color,lw=[.6,1.7,1.2][i],ls="--" if i==2 else "-",alpha=.65 if i==0 else 1)
                if all_agents and len(paths)>1:
                    ax_x,ax_y=paths[1,t,:2]
                    if np.linalg.norm(paths[1,t,:2]-paths[0,t,:2])>o["length"]:
                        ax.text(ax_x,ax_y-o["width"]/2-.4,str(o["id"]),fontsize=7,ha="center",
                                va="top",color=CONT,clip_on=True)
                x,y=paths[0][t,:2]
                ax.text(x,y+o["width"]/2+.45,str(o["id"]),fontsize=8,ha="center",clip_on=True)
            for cursor in cursors:
                cursor.set_xdata([times[t]]*2)
            writer.grab_frame()
    plt.close(fig)
    temporary.replace(output)
    print(output, "camera",[(t/10,int(a)) for t,a in enumerate(centers) if t==0 or a!=centers[t-1]],"vehicle count",len(seen),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=Path("data/i24"))
    parser.add_argument("--clean-dir",type=Path,default=Path("data/clean_expert_i24"))
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--anchor",type=Path,help="Render closed-loop BC control of the camera vehicle")
    parser.add_argument("--all-agents",action="store_true",help="Show independent anchor and expert rollouts for every visible eligible vehicle")
    parser.add_argument("--scene",type=int,choices=(1,2,3))
    parser.add_argument("--bc-data",type=Path,default=Path("data/bc_i24_all_rl"))
    parser.add_argument("--maps",type=Path,default=Path("data/i24_port_maps"))
    args=parser.parse_args()
    with (args.clean_dir/"tracks.csv").open() as f:
        rows=list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as tmp:
        lib=native(tmp)
        context=anchor_context(args.anchor,args.bc_data,tmp) if args.anchor else None
        for scene in ([args.scene] if args.scene else [1,2,3]):
            render(args.dataset,args.clean_dir,scene,
                   {int(r["agent_id"]):r for r in rows if int(r["recording"])==scene},
                   np.random.default_rng([args.seed,scene]),lib,args.anchor,context,args.maps,args.all_agents)


if __name__=="__main__":
    main()
