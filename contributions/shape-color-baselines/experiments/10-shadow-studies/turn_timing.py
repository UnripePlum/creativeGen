"""Use the actual posed volume to compare phase offsets for the same layer turns."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from two_walls import light_disk, rays
from search import layer_mask, poses, rotate


def path_curves(steps,layers):
    times = np.linspace(0.,1.,steps)
    duration = .46
    spreads=(0.,.10,.20,.30,.40,.52) if layers>1 else (0.,)
    for spread in spreads:
        spacing=np.linspace(-spread/2.,spread/2.,layers)
        if not spread:
            schedules=[tuple(spacing)]
        else:
            schedules=permutations(spacing)
        for onsets in schedules:
            # The same acceleration ramp and duration are used for every layer.
            delays=(1.-duration)/2.+np.asarray(onsets)
            t=np.clip((times[:,None]-delays)/duration,0.,1.)
            yield onsets,t*t*t*(10.+t*(-15.+6.*t))


def masks(points,n,directions,window,point_distance):
    images=[]
    for yaw in directions:
        obscured=np.bincount(rays(points,yaw,n,point_distance),minlength=n*n)>0
        images.append(window&~obscured.reshape(n,n))
    return np.stack(images)


def measure(frames,anchors,active):
    results=[]
    fragmentation=[]
    for pair in frames:
        intersection = (pair&anchors).sum(axis=(2,3))
        union = (pair|anchors).sum(axis=(2,3))
        overlap = intersection/np.maximum(union,1)
        results.append(overlap.max(axis=0))
        lost=0.
        for image in pair:
            groups,count=ndimage.label(image)
            if count:
                areas=np.bincount(groups[image])
                lost += (image.sum()-areas.max())/image.size
        fragmentation.append(lost)
    history=np.stack(results)
    worse=np.min(history,axis=1)
    better=np.max(history,axis=1)
    merit=.57*better[active].mean()+.43*worse[active].mean()-.85*np.mean(np.asarray(fragmentation)[active])
    return float(merit),history,fragmentation


def compare_group(points,group,anchors,n,directions,window,point_distance):
    subset=[layer_mask(points,n,axis,layer) for axis,layer,_ in group]
    anchors=anchors&window
    cached={}
    results=[]
    for onsets,curve in path_curves(21,len(group)):
        frames=[]
        for values in curve:
            key=tuple(values.round(8))
            if key not in cached:
                pose=points.astype(np.float32)
                for (axis,_,sign),active,value in zip(group,subset,values):
                    pose[active]=rotate(points[active],axis,sign*np.pi/2*value)
                cached[key]=masks(pose,n,directions,window,point_distance)
            frames.append(cached[key])
        active=((curve>0.)&(curve<1.)).any(axis=1)
        merit,overlap,noise=measure(frames,anchors,active)
        seen=overlap[active]
        results.append(dict(onsets=onsets,merit=merit,average_best=float(seen.max(axis=1).mean()),
                            average_worst=float(seen.min(axis=1).mean()),
                            readable_frames=int((seen.max(axis=1)>=.65).sum()),active_frames=int(active.sum()),
                            loose_light=float(np.mean(np.asarray(noise)[active])),
                            angles=curve.tolist(),overlap=overlap.tolist()))
    best=max(results,key=lambda row:row['merit'])
    print({k:v for k,v in best.items() if k not in ('angles','overlap')},flush=True)
    return dict(selected=best,controls=results)


def run(study_file,out):
    metadata=json.loads((study_file/'study.json').read_bytes())
    if not metadata['bright']:
        raise ValueError('This timing comparison measures positive apertures')
    n=metadata['n']
    groups=metadata['selected']['route']
    with np.load(study_file/'cube.npz') as asset:
        points=asset['points']
        anchors=asset['casts'].reshape(-1,2,n,n)
    moves=[move for group in groups for move in group]
    stops=np.r_[0,np.cumsum([len(group) for group in groups])]
    stages=poses(points,n,moves)
    window=light_disk(n,.417)
    directions=(0.,metadata['angle'])
    results=[]
    for i,group in enumerate(groups):
        results.append(compare_group(stages[stops[i]],group,anchors[i:i+2],n,directions,window,
                                     metadata.get('point_distance',0.)))
    payload=results[0] if len(results)==1 else dict(groups=results)
    out.write_text(json.dumps(payload,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.study,args.out)
