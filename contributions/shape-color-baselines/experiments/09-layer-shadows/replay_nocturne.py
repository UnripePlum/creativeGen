"""Replay the chosen Nocturne geometry, wall audit and film from three SDXL seeds."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from audit_layers import audit
from connected_cover import run as connected_cover
from ray_repair import repair
from render import render_study
from render_opening import opening
from replay import HERE, digest, fit, generate
from search import ROOT


def copied_inputs(recipe, out):
    compare = []
    for source in recipe["sources"]:
        file = ROOT/source["archived_source"]
        target = out/"inputs"/Path(source["config"]).stem/"raw"/file.name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,target)
        realized = digest(target)
        compare.append(dict(path=target.relative_to(out).as_posix(),expected_sha256=source["sha256"],
                            observed_sha256=realized,matches=realized==source["sha256"]))
    return compare


def compose(approach, body, output):
    arguments = ["ffmpeg","-v","error","-y","-i",str(approach),"-i",str(body),
                 "-f","lavfi","-t","2.083333","-i","anullsrc=r=48000:cl=stereo",
                 "-filter_complex","[1:v]trim=start_frame=22,setpts=PTS-STARTPTS[body];"
                 "[1:a]atrim=start=0.916666667,asetpts=PTS-STARTPTS,volume=9dB,afade=t=in:d=0.12[track];"
                 "[0:v][2:a][body][track]concat=n=2:v=1:a=1[v][a]",
                 "-map","[v]","-map","[a]","-c:v","libx264","-crf","16","-pix_fmt","yuv420p",
                 "-c:a","aac","-b:a","160k","-movflags","+faststart",str(output)]
    subprocess.run(arguments,check=True)


def replay(out,use_archive,movie,size):
    recipe = json.loads((HERE/"nocturne-replay.json").read_bytes())
    out.mkdir(parents=True,exist_ok=True)
    observations = copied_inputs(recipe,out) if use_archive else generate(recipe,out)
    first = fit(recipe,out)
    clean = out/"clean.npz"
    repair(first,clean,3.2,20,1,True)
    connected_cover(clean,out/"connected",False,35)
    shape = out/"connected/branched-2.npz"
    actual = {}
    for name,file in (("fit",first),("clean",clean),("shape",shape)):
        with np.load(file) as arrays:
            actual[name] = {key:hashlib.sha256(arrays[key].tobytes()).hexdigest()==expected
                            for key,expected in recipe["reference_arrays"][name].items()}
    audit(shape,out/"mechanics")
    stage = out/"film"
    render_study(shape,stage,size,.11,movie,.63,"gallery",signed=True,penumbra=.29,tilt=(0.,0.),tight=True,
                 timing="deliberate",protect_thin=True,score="nocturne")
    rows = json.loads((stage/"render.json").read_bytes())
    wall = [row["wall_vs_target_iou"] for row in rows if row["wall_vs_target_iou"] is not None]
    seamless = None
    if movie:
        camera = out/"approach"
        opening(shape,camera,size,"gallery",.63,(0.,0.),.29,True,True)
        seamless = digest(camera/"frame-49.png")==digest(stage/"state-0.png")
        if not seamless:
            raise RuntimeError("Opening and choreography no longer match at the cut")
        compose(camera/"opening.mp4",stage/"layer-turns.mp4",out/"NOCTURNE.mp4")
    report = dict(used_archived_inputs=use_archive,source_sha256=observations,geometry_arrays=actual,
                  wall_vs_target_iou=wall,camera_matches_at_cut=seamless,full_film=movie)
    (out/"replay-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--archive",action="store_true",help="Read the three archived PNGs instead of regenerating them")
    parser.add_argument("--movie",action="store_true")
    parser.add_argument("--size",nargs=2,type=int,default=(1920,1080))
    args = parser.parse_args()
    replay(args.out.resolve(),args.archive,args.movie,tuple(args.size))
