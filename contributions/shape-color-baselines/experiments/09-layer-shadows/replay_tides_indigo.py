"""Replay the indigo Tides artwork from the three archived or regenerated SDXL inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from balance_slabs import solve as balance
from connected_cover import run as choose_connected
from polish_piece import modify
from ray_repair import repair
from render import render_study
from render_opening import opening
from replay import HERE, digest, fit, generate
from replay_nocturne import copied_inputs
from sculpt_bridges import run as add_ribs
from search import ROOT


def combine(approach,body,destination):
    filtergraph = (
        '[0:v]setpts=PTS-STARTPTS[opening];'
        '[1:v]trim=start_frame=22,setpts=PTS-STARTPTS[movie];'
        '[opening][movie]concat=n=2:v=1:a=0[v];'
        '[2:a]atrim=end_sample=100000,asetpts=PTS-STARTPTS[silence];'
        '[1:a]atrim=start_sample=44000,asetpts=PTS-STARTPTS,afade=t=in:d=0.12[score];'
        '[silence][score]concat=n=2:v=0:a=1[a]'
    )
    command = ['ffmpeg','-v','error','-y','-i',str(approach),'-i',str(body),'-f','lavfi','-i',
               'anullsrc=channel_layout=stereo:sample_rate=48000','-filter_complex',filtergraph,
               '-map','[v]','-map','[a]','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',
               '-c:a','aac','-b:a','160k','-movflags','+faststart',str(destination)]
    subprocess.run(command,check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(destination),'-f','null','-'],check=True)


def run(out,archived,movie,size):
    recipe = json.loads((HERE/'tides-indigo-replay.json').read_bytes())
    out.mkdir(parents=True,exist_ok=True)
    inputs = copied_inputs(recipe,out) if archived else generate(recipe,out)
    fitted = fit(recipe,out)
    clean = out/'clean.npz'
    repair(fitted,clean,3.2,18,1,True)
    choose_connected(clean,out/'connected',False,35)
    joined = out/'connected/solid.npz'
    add_ribs(joined,out/'ribs')
    narrow = out/'ribs/narrow.npz'
    open_slab = out/'balanced/guarded.npz'
    balance(narrow,open_slab,(.65,.55),210,.125,True)
    modify(open_slab,out/'retouched',[20])
    polished = out/'retouched/compact.npz'
    hashes = {}
    for name,path in dict(fit=fitted,clean=clean,connected=joined,ribs=narrow,
                         balanced=open_slab,film=polished).items():
        with np.load(path) as data:
            hashes[name]={key:hashlib.sha256(data[key].tobytes()).hexdigest()==expected
                          for key,expected in recipe['reference_arrays'][name].items()}
    frame=ROOT/recipe['framing']
    footage=out/'indigo-film'
    render_study(polished,footage,size,.095,movie,.78,'gallery',signed=True,penumbra=.29,tilt=(.65,.55),
                 timing='deliberate',protect_thin=True,score='tidal',soft_normals=True,framing=frame,
                 satin=True,environment='indigo')
    rows=json.loads((footage/'render.json').read_bytes())
    wall=[row['wall_vs_target_iou'] for row in rows if row['wall_vs_target_iou'] is not None]
    matching=None
    if movie:
        entry=out/'approach'
        opening(polished,entry,size,'gallery',.78,(.65,.55),.29,True,True,frame,True,.095,'indigo',True)
        matching=digest(entry/'frame-49.png')==digest(footage/'state-0.png')
        if not matching:
            raise RuntimeError('The camera approach and first frame do not align.')
        combine(entry/'opening.mp4',footage/'layer-turns.mp4',out/'A_GRAMMAR_OF_TIDES.mp4')
    summary=dict(archived=archived,inputs=inputs,geometry_arrays=hashes,actual_wall_iou=wall,
                 camera_cut_matches=matching,film_decoded=movie,dimensions=list(size))
    (out/'replay-report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--archive',action='store_true')
    p.add_argument('--movie',action='store_true')
    p.add_argument('--size',nargs=2,type=int,default=(1920,1080))
    a=p.parse_args()
    run(a.out.resolve(),a.archive,a.movie,tuple(a.size))
