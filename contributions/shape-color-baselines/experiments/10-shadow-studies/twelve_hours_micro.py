"""Add small, attached geometric baffles in the bright gaps of the 22:00 projection."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from clock_cubies import SEGMENTS
from four_grid import CELLS, lattice, quarter
from search import rotate
from twelve_hours import HOURS, segment_planes, sky_shape
from twelve_hours_noon import energy, footprints


def turn(center, half, cells, group):
    center,half=center.copy(),half.copy()
    for axis,layer,sign in group:
        active=cells[:,axis]==layer
        center[active]=rotate(center[active],axis,sign*np.pi/2)
        u,v=(axis+1)%3,(axis+2)%3
        half[active,u],half[active,v]=half[active,v].copy(),half[active,u].copy()
    return center,half,quarter(cells,CELLS,group)


def bounds(center,half,n,step,slope,side,size):
    if side:
        center=center[:,[1,0,2]]*[-1.,1.,1.]
        half=half[:,[1,0,2]]
    sx,sz=slope
    u=center[:,0]-center[:,1]*sx
    v=center[:,2]-center[:,1]*sz
    rx=(half[:,0]+abs(sx)*half[:,1])*step
    rz=(half[:,2]+abs(sz)*half[:,1])*step
    c,r=(u+.86*n)*step,(.86*n-v)*step
    lo=lambda a,b: np.ceil(a-b).astype(int).clip(0,size)
    hi=lambda a,b: (np.floor(a+b).astype(int)+1).clip(0,size)
    return lo(r,rz),hi(r,rz),lo(c,rx),hi(c,rx),center,half


def cast_candidates(volume, amount, direction, route, n, step):
    cells=lattice(n)
    posed=cells
    for group in route[:HOURS.index(22)]:
        posed=quarter(posed,n,group)
    active=~volume.ravel()&(energy(amount,footprints(posed,n,step,direction,False,len(amount)))>0.)
    empty=cells[active]
    slot=n//CELLS
    all_boxes=[]
    for axis in range(3):
        for sign in (-1,1):
            anchor=empty.copy()
            anchor[:,axis]+=sign
            attached=(anchor//slot==empty//slot).all(axis=1)
            attached &= volume[tuple(anchor.clip(0,n-1).T)]
            base=empty[attached]
            case=base//slot
            for a,b in ((-.23,-.23),(-.23,.23),(.23,-.23),(.23,.23),(0.,0.)):
                offset=np.zeros(3)
                offset[axis]=.20*sign
                offset[(axis+1)%3],offset[(axis+2)%3]=a,b
                half=np.full(3,.245)
                half[axis]=.62
                center=base+.5-n/2+offset
                lo=np.maximum(center-half,case*slot-n/2+.05)
                hi=np.minimum(center+half,(case+1)*slot-n/2-.05)
                all_boxes.append(np.stack((lo,hi),axis=1))
    return np.unique(np.concatenate(all_boxes),axis=0)


def exact_coverage(layout, target, step, slope, n):
    r0,r1,c0,c1,center,half=layout
    known=np.full(target.shape,-1,dtype=np.int32)
    rr,cc=np.nonzero(target)
    known[rr,cc]=np.arange(len(rr))
    rows,cols=[],[]
    for du in range(int((c1-c0).max())):
        for dv in range(int((r1-r0).max())):
            r,c=r0+dv,c0+du
            available=np.flatnonzero((r<r1)&(c<c1))
            ray=known[r[available],c[available]]
            placed=available[ray>=0]
            ids=ray[ray>=0]
            yz=(.86*n-r[placed]/step)
            ux=(c[placed]/step-.86*n)
            base=center[placed]-half[placed]
            top=center[placed]+half[placed]
            px=np.sort((np.stack((base[:,0]-ux,top[:,0]-ux),axis=1))/slope[0],axis=1)
            pz=np.sort((np.stack((base[:,2]-yz,top[:,2]-yz),axis=1))/slope[1],axis=1)
            enter=np.maximum(np.maximum(px[:,0],pz[:,0]),base[:,1])
            leave=np.minimum(np.minimum(px[:,1],pz[:,1]),top[:,1])
            hits=enter<=leave
            rows.append(placed[hits])
            cols.append(ids[hits])
    link=(np.concatenate(rows),np.concatenate(cols))
    return sparse.csr_matrix((np.ones(len(link[0]),dtype=np.uint8),link),shape=(len(center),len(rr)))


def crop_energy(mask,layout):
    yy,xx=np.nonzero(mask)
    if not len(yy):
        return np.zeros(len(layout[0]))
    y0,y1,x0,x1=yy.min(),yy.max()+1,xx.min(),xx.max()+1
    local=tuple((val-off).clip(0,top-off)
                for val,off,top in zip(layout[:4],(y0,y0,x0,x0),(y1,y1,x1,x1)))
    return energy(mask[y0:y1,x0:x1],local)


def fit(volume, metadata, front, sky, budget):
    n=metadata["n"]
    selected=metadata["selected"]
    size=front.shape[-1]
    step=round((size-1)/(1.72*n))
    slopes=np.tan(np.deg2rad(selected["tilt"]))
    axis=np.arange(size)/(step*n)-.86
    x,z=np.meshgrid(axis,-axis)
    segments=segment_planes(x,z,selected["scale"])
    tight=segment_planes(x,z,selected["scale"],inset=.0036)
    truth=np.array([[c in SEGMENTS[int(d)] for d in f"{h:02d}" for c in "abcdefg"] for h in HOURS])
    night=HOURS.index(22)
    struck=front[night]&~tight[truth[night]].any(axis=0)&(x>-.215)&(x<-.066)&(z>.023)&(z<.145)
    boxes=cast_candidates(volume,struck,slopes[0],selected["route"],n,step)
    center,half=boxes.mean(axis=1),np.diff(boxes,axis=1)[:,0,:]/2
    cells=np.floor((center+n/2)/(n//CELLS)).astype(int)
    costs,limits=[],[]
    for i,hour in enumerate(HOURS):
        for side in (0,1):
            layout=bounds(center,half,n,step,slopes[side],bool(side),size)
            if side:
                desired=(sky_shape(-x,z,i,selected["scale"],metadata["sky_profile"]),)
                beam=sky[i]
            else:
                desired=segments[truth[i]]
                beam=front[i]
                if i==night:
                    coverage=exact_coverage(layout,struck,step,slopes[side],n)
            for goal in desired:
                visible=goal&beam
                anchor=visible.sum()
                limit=max(.018*goal.sum(),anchor-.60*goal.sum()) if not side else .011*anchor
                costs.append(crop_energy(visible,layout))
                limits.append(limit)
        center,half,cells=turn(center,half,cells,selected["route"][i])
    costs=np.asarray(costs,dtype=np.float32).T
    limits=np.asarray(limits,dtype=np.float32)
    left=np.ones(coverage.shape[1],dtype=bool)
    used=np.zeros(len(limits),dtype=np.float32)
    forbidden=np.zeros(len(boxes),dtype=bool)
    selected_ids=[]
    penalties=costs.sum(axis=1)
    for _ in range(budget):
        acceptable=~forbidden&np.all(costs+used<=limits,axis=1)
        score=np.where(acceptable,coverage@left.astype(np.float32)-.12*penalties,-np.inf)
        choice=int(score.argmax())
        if score[choice]<=0.:
            break
        selected_ids.append(choice)
        forbidden[choice]=True
        used+=costs[choice]
        ids=coverage.indices[coverage.indptr[choice]:coverage.indptr[choice+1]]
        left[ids]=False
    return boxes[selected_ids],int(left.sum()),coverage.shape[1]


def run(study,calibration,output,budget):
    metadata=json.loads((study/"study.json").read_bytes())
    with np.load(study/"cube.npz") as old:
        payload={key:old[key] for key in old.files}
    volume=np.zeros((metadata["n"],)*3,dtype=bool)
    volume[tuple(payload["indices"].T)]=True
    with np.load(calibration) as rays:
        boxes,remaining,before=fit(volume,metadata,rays["transmitted"],rays["sky_transmitted"],budget)
    payload["micro_baffles"]=boxes
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"cube.npz",**payload)
    (output/"study.json").write_bytes((study/"study.json").read_bytes())
    result=dict(micro_baffles=len(boxes),unwanted_before=before,modeled_remaining=remaining)
    (output/"micro-fit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--budget",type=int,default=70)
    run(**vars(parser.parse_args()))
