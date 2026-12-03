"""Grow attached geometry where the rounded cube still leaks bare-wall light."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse

from clock_cubies import SEGMENTS
from four_grid import lattice, quarter
from twelve_hours import HOURS, segment_planes, sky_shape
from twelve_hours_bare_fit import close_gaps
from twelve_hours_noon import energy, footprints
from twelve_hours_transport import ConnectedRoom


def receiver_losses(front, sky, n, scale, profile, inset, noon_only, finish):
    size=front.shape[-1]
    step=round((size-1)/(1.72*n))
    axis=np.arange(size)/(step*n)-.86
    x,z=np.meshgrid(axis,-axis)
    segments=segment_planes(x,z,scale,inset=inset)
    full=segment_planes(x,z,scale)
    for index,hour in enumerate(HOURS):
        used=np.array([c in SEGMENTS[int(d)] for d in f"{hour:02d}" for c in "abcdefg"])
        for lamp,(table,goal) in enumerate(((front,segments[used].any(axis=0)),
                                          (sky,sky_shape(-x,z,index,scale,profile)))):
            _,u,v,rx,rz=ConnectedRoom.ports[lamp]
            gate=(abs(x-u)<rx)&(abs(z-v)<rz)
            actual=table[index]&gate
            distance=ndimage.distance_transform_edt(~goal)
            core=ndimage.distance_transform_edt(goal)
            if lamp:
                priority=1.45+1.35*(distance>6.)
                if hour==12:
                    priority*=np.where(distance>8.,11.,1.)
                elif hour in (6,18):
                    priority*=np.where(distance>9.,2.9,1.)
                guard=2.5+.095*np.minimum(core,20.)
            else:
                priority=np.where(distance<12.,3.25,2.1)
                if hour==22:
                    priority*=np.where(full[5],10.,1.)
                if hour in (6,10,12,22,0):
                    priority*=1.35
                guard=1.45+.11*np.minimum(core,12.)
            stray=(actual&(distance>2.))*priority
            keep=(actual&(distance<=1.))*guard
            if noon_only:
                stray *= (distance>12.) if lamp and hour==12 else 0.
            if finish:
                if lamp:
                    stray *= (distance>10.) if hour==12 else 0.
                    keep *= 2.
                else:
                    stray *= (full[5]*3. + .12) if hour==22 else .035
                    if hour==6:
                        keep *= np.where(full[5],19.,2.2)
                    if hour==0:
                        keep *= np.where(full[11],19.,2.2)
            yield index,lamp,stray.astype(np.float32),keep.astype(np.float32)


def incidence(body,metadata,front,sky,inset,guard,stride,noon_only,finish,minimum):
    n=metadata["n"]
    fit=metadata["selected"]
    size=front.shape[-1]
    step=round((size-1)/(1.72*n))
    slopes=np.tan(np.deg2rad(fit["tilt"]))
    empty=lattice(n)[~body[:-1]]
    position=empty
    gain=np.zeros(len(empty))
    risk=np.zeros(len(empty))
    measurements=list(receiver_losses(front,sky,n,fit["scale"],metadata["sky_profile"],inset,noon_only,finish))
    ray_tables=[]
    sampling=np.zeros((size,size),dtype=bool)
    sampling[stride//2::stride,stride//2::stride]=True
    for pose,lamp,leak,keep in measurements:
        boxes=footprints(position,n,step,slopes[lamp],bool(lamp),size)
        gain+=energy(leak,boxes)
        risk+=energy(keep,boxes)
        yy,xx=np.nonzero((leak>0.)&sampling)
        ray_tables.append((yy,xx,leak[yy,xx]))
        if lamp:
            position=quarter(position,n,fit["route"][pose])

    promising=gain>guard*risk
    points=empty[promising]
    if not len(points):
        raise ValueError("The measured leak has no candidate that preserves the protected rays")
    flat=np.ravel_multi_index(points.T,(n,)*3)
    position=points
    voxel_ids,ray_ids,powers=[],[],[]
    offset=0
    for (pose,lamp,_,_), (yy,xx,weight) in zip(measurements,ray_tables):
        if len(weight):
            lookup=np.full((size,size),-1,dtype=np.int32)
            lookup[yy,xx]=np.arange(len(yy))+offset
            r0,r1,c0,c1=footprints(position,n,step,slopes[lamp],bool(lamp),size)
            first_r=(r0+(stride//2-r0)%stride)
            first_c=(c0+(stride//2-c0)%stride)
            for dy in range(0,int((r1-first_r).max()),stride):
                for dx in range(0,int((c1-first_c).max()),stride):
                    row,col=first_r+dy,first_c+dx
                    within=(row<r1)&(col<c1)
                    base=np.flatnonzero(within)
                    ray=lookup[row[base],col[base]]
                    alive=ray>=0
                    voxel_ids.append(flat[base[alive]])
                    ray_ids.append(ray[alive])
            powers.append(weight)
            offset+=len(weight)
        if lamp:
            position=quarter(position,n,fit["route"][pose])
    values=np.concatenate(powers)
    links=(np.concatenate(voxel_ids),np.concatenate(ray_ids))
    result=sparse.csr_matrix((np.ones(len(links[0]),dtype=np.uint8),links),shape=(n**3,offset))
    protection=np.zeros(n**3+1)
    protection[flat]=risk[promising]/stride**2
    caps = protected_strokes(metadata,front,sky,points,flat,step,minimum) if minimum else None
    return result,values,protection,caps


def protected_strokes(metadata, front, sky, points, flat, step, minimum):
    """Reserve enough actual transmitted rays at each lit stroke and sky shape."""
    n=metadata["n"]
    fit=metadata["selected"]
    size=front.shape[-1]
    axis=np.arange(size)/(step*n)-.86
    x,z=np.meshgrid(axis,-axis)
    segments=segment_planes(x,z,fit["scale"])
    slopes=np.tan(np.deg2rad(fit["tilt"]))
    limits=[]
    voxel_rows, feature_cols, costs=[],[],[]
    position=points
    for i,hour in enumerate(HOURS):
        for lamp in (0,1):
            boxes=footprints(position,n,step,slopes[lamp],bool(lamp),size)
            if lamp:
                actual=sky[i]
                shapes=[sky_shape(-x,z,i,fit["scale"],metadata["sky_profile"])]
            else:
                actual=front[i]
                lit=np.array([c in SEGMENTS[int(d)] for d in f"{hour:02d}" for c in "abcdefg"])
                shapes=segments[lit]
            for shape in shapes:
                yy,xx=np.nonzero(shape)
                y0,y1,x0,x1=yy.min(),yy.max()+1,xx.min(),xx.max()+1
                visible=(shape&actual)[y0:y1,x0:x1]
                budget=.02*visible.sum() if lamp else max(.016*len(yy),visible.sum()-minimum*len(yy))
                r0,r1,c0,c1=boxes
                local=((r0-y0).clip(0,y1-y0),(r1-y0).clip(0,y1-y0),
                       (c0-x0).clip(0,x1-x0),(c1-x0).clip(0,x1-x0))
                reach=energy(visible,local)
                affected=reach>0
                voxel_rows.append(flat[affected])
                feature_cols.append(np.full(affected.sum(),len(limits),dtype=np.int32))
                costs.append(reach[affected].astype(np.int32))
                limits.append(budget)
        position=quarter(position,n,fit["route"][i])
    links=np.concatenate(voxel_rows),np.concatenate(feature_cols)
    return (sparse.csr_matrix((np.concatenate(costs),links),shape=(n**3,len(limits))),
            np.asarray(limits))


def run(study, calibration, output, budget, guard, stride, inset, noon_only, finish, minimum, tabs):
    metadata=json.loads((study/"study.json").read_bytes())
    n=metadata["n"]
    with np.load(study/"cube.npz") as cube:
        body=np.zeros(n**3+1,dtype=bool)
        body[np.ravel_multi_index(cube["indices"].T,(n,)*3)]=True
        goals=cube["goals"]
        previous_tabs=cube["tabs"] if "tabs" in cube else np.empty((0,3),dtype=np.int32)
    before=body.copy()
    with np.load(calibration) as rays:
        matrix,power,protection,caps=incidence(body,metadata,rays["transmitted"],rays["sky_transmitted"],
                                                  inset,guard,stride,noon_only,finish,minimum)
    remaining=close_gaps(body,matrix,power,protection,n,budget,guard,caps)
    added=np.argwhere((body&~before)[:-1].reshape((n,)*3))
    plugs=np.concatenate((previous_tabs,added)) if tabs else previous_tabs
    changes=dict(added=len(added),solid_tabs=len(plugs),sampled_leak=len(remaining),
                 modeled_remaining=int(remaining.sum()),guard=guard,stride=stride,minimum=minimum)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"cube.npz",indices=np.argwhere(body[:-1].reshape((n,)*3)),goals=goals,tabs=plugs)
    (output/"study.json").write_bytes((study/"study.json").read_bytes())
    (output/"repair.json").write_text(json.dumps(changes,indent=2),encoding="utf-8")
    print(changes,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--budget",type=int,default=400)
    parser.add_argument("--guard",type=float,default=1.15)
    parser.add_argument("--stride",type=int,default=2)
    parser.add_argument("--inset",type=float,default=.0036)
    parser.add_argument("--noon-only",action="store_true",help="Target detached noon light after the general fit")
    parser.add_argument("--finish",action="store_true",help="Protect the recut strokes and prioritize the last noon and 22:00 leaks")
    parser.add_argument("--minimum",type=float,default=0.,help="Reserve this fraction of rays in every active stroke")
    parser.add_argument("--tabs",action="store_true",help="Keep the added cells as small solid baffles within each piece")
    run(**vars(parser.parse_args()))
