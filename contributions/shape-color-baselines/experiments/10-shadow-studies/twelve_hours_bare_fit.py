"""Refit the cube geometry to the unmasked rays of the two room inlets."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse

from clock_cubies import SEGMENTS
from four_grid import CELLS, connected, lattice
from twelve_hours import HOURS, segment_planes, sky_shape
from twelve_hours_rays import inverse_states, ray_paths
from twelve_hours_transport import ConnectedRoom


def targets(samples, scale, profile, inset):
    axis = (np.arange(samples)+.5)/samples-.5
    x,z = np.meshgrid(axis,-axis)
    segments = segment_planes(x,z,scale,inset=inset)
    masks = []
    for i,hour in enumerate(HOURS):
        active = [c in SEGMENTS[int(d)] for d in f"{hour:02d}" for c in "abcdefg"]
        masks.extend((segments[active].any(axis=0),sky_shape(-x,z,i,scale,profile)))
    gates = [(abs(x-u)<rx)&(abs(z-v)<rz) for _,u,v,rx,rz in ConnectedRoom.ports]
    return np.asarray(masks),gates


def carve(body, states, paths, wanted, gates, n):
    protection = np.zeros(n**3+1,dtype=np.float32)
    for i,target in enumerate(wanted):
        lamp=i%2
        clear=target[gates[lamp]]
        indices=states[i//2][paths[lamp][clear]]
        body[indices]=False
        core = ndimage.distance_transform_edt(target)[gates[lamp]][clear]
        priority = (.8+.24*core.clip(0.,8.)).astype(np.float32)
        if lamp:
            priority *= 1.55
        np.add.at(protection,indices,np.broadcast_to(priority[:,None],indices.shape))
    protection[-1]=0.
    return protection


def live_negative(body, states, paths, wanted, gates, n):
    batches,power = [],[]
    for i,target in enumerate(wanted):
        lamp=i%2
        gate=gates[lamp]
        missed=~target[gate]
        candidates=states[i//2][paths[lamp][missed]]
        live=~body[candidates].any(axis=1)
        batches.append(candidates[live])
        distance=ndimage.distance_transform_edt(~target)[gate][missed][live]
        if lamp:
            noon = HOURS[i//2]==12
            score=1.6+1.1*np.minimum(distance/15.,1.)
            if noon:
                score *= np.where(distance>4,3.6,1.)
        else:
            score=np.where(distance<4.,3.5,2.)
            if HOURS[i//2] in (6,10,12,0):
                score *= 1.45
        power.append(score)
    rays=np.concatenate(batches)
    ray_id,positions=np.nonzero(rays<n**3)
    matrix=sparse.csr_matrix((np.ones(len(ray_id),dtype=np.uint8),
        (rays[ray_id,positions],ray_id)),shape=(n**3,len(rays)))
    return matrix,np.concatenate(power)


def close_gaps(body, matrix, power, protection, n, budget, guard, caps=None):
    inverse=matrix.T.tocsr()
    benefits=matrix@power
    active=np.ones(len(power),dtype=bool)
    slot=n//CELLS
    voxels=lattice(n)
    shifts=np.r_[np.eye(3,dtype=int),-np.eye(3,dtype=int)]
    volume=body[:-1].reshape((n,)*3)
    near=np.zeros(volume.shape,dtype=bool)
    for axis in range(3):
        subshape=[1]*3
        subshape[axis]=n
        line=np.arange(n)
        for step in (-1,1):
            joint=(line//slot==(line-step)//slot).reshape(subshape)
            near |= np.roll(volume,step,axis=axis)&joint
    near=near.ravel()
    used=np.zeros_like(caps[1]) if caps is not None else None
    denied=np.zeros(n**3,dtype=bool)
    added=0
    while added<budget:
        score=np.where(near&~body[:-1]&~denied,benefits-guard*protection[:-1],-np.inf)
        index=int(score.argmax())
        if score[index]<=0.:
            break
        if caps is not None:
            usage,limits=caps
            lo,hi=usage.indptr[index:index+2]
            features=usage.indices[lo:hi]
            cost=usage.data[lo:hi]
            if np.any(used[features]+cost>limits[features]):
                denied[index]=True
                continue
            used[features]+=cost
        hits=matrix.indices[matrix.indptr[index]:matrix.indptr[index+1]]
        for ray in hits[active[hits]]:
            neighbors=inverse.indices[inverse.indptr[ray]:inverse.indptr[ray+1]]
            benefits[neighbors] -= power[ray]
        active[hits]=False
        body[index]=True
        added+=1
        nearby=voxels[index]+shifts
        adjacent=(nearby//slot==voxels[index]//slot).all(axis=1)
        near[np.ravel_multi_index(nearby[adjacent].T,(n,)*3)]=True
    return active


def reopen_strokes(body, states, changes, n, scale, tilt, samples, inset):
    axis=(np.arange(samples)+.5)/samples-.5
    x,z=np.meshgrid(axis,-axis)
    segments=segment_planes(x,z,scale,inset=inset)
    for hour,k in changes:
        rays=ray_paths(n,samples,segments[k],tilt,0)
        body[states[HOURS.index(hour)][rays]]=False
    body[:-1],_=connected(body[:-1],n)


def run(study, output, budget=1400, guard=7.8, inset=.0036, samples=252,
        restore_only=False, open_stroke=None):
    metadata=json.loads((study/"study.json").read_bytes())
    config=metadata["selected"]
    n=metadata["n"]
    with np.load(study/"cube.npz") as original:
        before=np.zeros(n**3+1,dtype=bool)
        before[np.ravel_multi_index(original["indices"].T,(n,)*3)] = True
        old_goals=original["goals"]
    states=list(inverse_states(n,config["route"]))
    body=before.copy()
    if open_stroke:
        wanted=old_goals
        reopen_strokes(body,states,open_stroke,n,config["scale"],config["tilt"][0],samples,inset)
        result=dict(removed=int((before&~body).sum()),open_strokes=open_stroke,
                    samples=samples,inset=inset)
    else:
        wanted,gates=targets(samples,config["scale"],metadata.get("sky_profile"),inset)
        paths=[ray_paths(n,samples,window,config["tilt"][lamp],lamp)
               for lamp,window in enumerate(gates)]
        protection=carve(body,states,paths,wanted,gates,n)
        if restore_only:
            body=before.copy()
        else:
            body[:-1],_=connected(body[:-1],n)
        matrix,power=live_negative(body,states,paths,wanted,gates,n)
        remainder=close_gaps(body,matrix,power,protection,n,budget,guard)
        result=dict(removed=int((before&~body).sum()),added=int((body&~before).sum()),
            samples=samples,inset=inset,remaining_negative=int(remainder.sum()),
            negative_before=len(remainder),budget=budget,guard=guard)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"cube.npz",indices=np.argwhere(body[:-1].reshape((n,)*3)),goals=wanted)
    (output/"study.json").write_bytes((study/"study.json").read_bytes())
    (output/"fit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--budget",type=int,default=1400)
    parser.add_argument("--guard",type=float,default=7.8)
    parser.add_argument("--inset",type=float,default=.0036)
    parser.add_argument("--samples",type=int,default=252)
    parser.add_argument("--restore-only",action="store_true")
    parser.add_argument("--open-stroke",nargs=2,action="append",type=int,metavar=("HOUR","STROKE"),
                        help="Reopen an individual stroke while retaining the preceding fit")
    args=parser.parse_args()
    if any(hour not in HOURS or stroke not in range(14) for hour,stroke in args.open_stroke or ()):
        parser.error("--open-stroke takes a clock hour and a stroke from 0 to 13")
    run(**vars(args))
