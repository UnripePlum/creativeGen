"""Fit thin, cell-bound baffles to holes seen in the unfiltered wall projection."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from clock_cubies import SEGMENTS
from clock_stage import rectangles
from four_grid import CELLS, lattice, quarter
from search import rotate
from twelve_hours import HOURS, segment_planes, sky_shape


def orientations(route):
    cells=lattice(CELLS)
    matrices=np.tile(np.eye(3),(len(cells),1,1))
    order=np.arange(len(cells))
    states=[]
    for group in route:
        lookup=np.empty_like(order)
        lookup[np.ravel_multi_index(cells.T,(CELLS,)*3)]=order
        states.append((cells.copy(),matrices.copy(),lookup))
        for axis,layer,sign in group:
            change=cells[:,axis]==layer
            matrices[change]=rotate(matrices[change].reshape(-1,3),axis,sign*np.pi/2).reshape(-1,3,3)
        cells=quarter(cells,CELLS,group)
    return states


def physical(u,v,depth,slope,side):
    x=u+depth*slope[0]
    z=v+depth*slope[1]
    if side:
        return np.stack((np.full_like(x,depth),-x,z),axis=-1)
    return np.stack((x,np.full_like(x,depth),z),axis=-1)


def wall_ids(points,slope,n,step,side):
    if side:
        x,y=-points[:,1],points[:,0]
    else:
        x,y=points[:,0],points[:,1]
    col=np.rint((x-y*slope[0]+.86*n)*step).astype(np.int32)
    row=np.rint((.86*n-points[:,2]+y*slope[1])*step).astype(np.int32)
    return row,col


def goals(front,sky,n,scale,profile,step):
    size=front.shape[-1]
    axis=np.arange(size)/(n*step)-.86
    x,z=np.meshgrid(axis,-axis)
    strokes=segment_planes(x,z,scale,inset=.0024)
    protected=[]
    targets=[]
    for i,hour in enumerate(HOURS):
        on=np.array([c in SEGMENTS[int(d)] for d in f"{hour:02d}" for c in "abcdefg"])
        digit=strokes[on].any(axis=0)
        symbol=sky_shape(-x,z,i,scale,profile)
        for wanted,actual,scale_weight in ((digit,front[i],1.),(symbol,sky[i],1.6)):
            # A kept ray has to have reached the wall in the measured mesh.
            region=actual&wanted
            margin=ndimage.binary_dilation(region,iterations=1)
            core=ndimage.distance_transform_edt(region).clip(0.,12.)
            protected.append((scale_weight*(margin+.20*core)).astype(np.float32))
            targets.append(wanted)
    return protected,targets


def target_area(raw,target,side,n,step,hour=22,scale=1.):
    axis=np.arange(raw.shape[-1])/(n*step)-.86
    x,z=np.meshgrid(axis,-axis)
    if side:
        # Only repair separated light in the immediate vicinity of the sun.
        gate=(np.abs(x)<.365)&(np.abs(z-.025)<.296)
        non_sun=raw&gate
        labels,_=ndimage.label(non_sun)
        counts=np.bincount(labels.ravel()); counts[0]=0
        return non_sun&(labels!=counts.argmax())&~ndimage.binary_dilation(target,iterations=10)
    if hour==18:
        # On 18, the ghost top bar turns the first digit into a 7.
        hook=(x>-.23*scale)&(x<-.058*scale)&(z>.081*scale)&(z<.148*scale)
        return raw&hook&~ndimage.binary_dilation(target,iterations=2)
    # The upper bowl of the first 2 is the persistent joined region.
    return raw&(x>-.216)&(x<-.047)&(z>.016)&(z<.152)&~ndimage.binary_dilation(target,iterations=1)


def project_risk(rest,ids,protect,states,slopes,n,step):
    cost=np.zeros(len(rest),dtype=np.float32)
    worst=np.zeros(len(rest),dtype=np.float32)
    for j,(_,rot,_) in enumerate(states):
        points=np.einsum("ni,nij->nj",rest,rot[ids])
        for side in (0,1):
            r,c=wall_ids(points,slopes[side],n,step,side)
            a=protect[2*j+side]
            valid=(r>=0)&(r<a.shape[0])&(c>=0)&(c<a.shape[1])
            hits=np.zeros(len(rest),dtype=np.float32)
            hits[valid]=a[r[valid],c[valid]]
            cost+=hits
            np.maximum(worst,hits,out=worst)
    return cost,worst


def sample_planes(volume, states, active, raw, protect, slopes, pose, side, n, step, stride, risk):
    ys,xs=np.nonzero(active)
    padding=10
    rows=np.arange(max(0,ys.min()-padding),min(raw.shape[0],ys.max()+padding+1),stride)
    cols=np.arange(max(0,xs.min()-padding),min(raw.shape[1],xs.max()+padding+1),stride)
    rr,cc=np.meshgrid(rows,cols,indexing="ij")
    u,v=cc/step-.86*n,.86*n-rr/step
    lookup=states[pose][2]
    rot=states[pose][1]
    wanted=ndimage.maximum_filter(active,size=stride)[rr,cc]
    keep_local=ndimage.maximum_filter(protect[2*pose+side],size=stride+1)[rr,cc]
    geometry=[]
    slot=n//CELLS
    for d in np.arange(-n/2+.52,n/2-.40,.62):
        world=physical(u,v,d,slopes[side],side)
        tagged=np.floor((world+n/2)/slot).astype(np.int32)
        valid=((tagged>=0)&(tagged<CELLS)).all(axis=-1)
        rel=(world+n/2)-tagged*slot
        valid &= ((rel>.32)&(rel<slot-.32)).all(axis=-1)
        linear=np.ravel_multi_index(tagged.clip(0,CELLS-1).reshape(-1,3).T,(CELLS,)*3)
        ids=lookup[linear]
        rest=np.einsum("ni,nji->nj",world.reshape(-1,3),rot[ids])
        voxels=np.floor(rest+n/2).astype(int).clip(0,n-1)
        solid=volume[tuple(voxels.T)].reshape(rr.shape)&valid
        cost,peak=project_risk(rest,ids,protect,states,slopes,n,step)
        cost,peak=cost.reshape(rr.shape),peak.reshape(rr.shape)
        admissible=(keep_local<.01)&(peak<=risk)&valid
        candidates=[]
        for cell in np.unique(ids[valid.ravel()]):
            here=(ids.reshape(rr.shape)==cell)&valid
            anchor=here&solid&admissible
            if not np.any(anchor):
                continue
            room=here&admissible
            filled=ndimage.binary_propagation(anchor,mask=room)
            if (filled&~solid&wanted).any():
                candidates.append((int(cell),anchor,filled,solid,cost,here))
        if candidates:
            geometry.append((float(d),candidates))
    return rows,cols,wanted,geometry


def louver_mesh(mask,rows,cols,d,part,rotation,n,step,side,slope,stride):
    faces,normals,tags=[],[],[]
    for c0,c1,r0,r1 in rectangles(mask):
        u0,u1=(cols[c0]-.5*stride)/step-.86*n,(cols[c1-1]+.5*stride)/step-.86*n
        v1,v0=.86*n-(rows[r0]-.5*stride)/step,.86*n-(rows[r1-1]+.5*stride)/step
        ub=np.array((u0,u1,u1,u0))
        vb=np.array((v0,v0,v1,v1))
        a=physical(ub,vb,d-.115,slope,side)
        b=physical(ub,vb,d+.115,slope,side)
        a,b=a@rotation.T,b@rotation.T
        base=np.asarray(np.unravel_index(part,(CELLS,)*3))
        low,high=base*(n//CELLS)-n/2+.050,(base+1)*(n//CELLS)-n/2-.050
        # The baffle belongs to one rigid piece. Tiling never crosses a seam.
        a,b=a.clip(low,high),b.clip(low,high)
        sides=[np.array((a[i],b[i],b[(i+1)%4],a[(i+1)%4])) for i in range(4)]
        for quad in (a,b[::-1],*sides):
            vector=np.cross(quad[1]-quad[0],quad[2]-quad[0])
            length=np.linalg.norm(vector)
            if length>1.e-9:
                faces.append(quad)
                normals.append(vector/length)
                tags.append(base)
    return faces,normals,tags


def fit(study,calibration,output,hour,side,panels,stride,risk,reach):
    meta=json.loads((study/"study.json").read_bytes())
    n=meta["n"]
    selected=meta["selected"]
    with np.load(study/"cube.npz") as shape:
        payload={key:shape[key] for key in shape.files}
    with np.load(calibration) as measured:
        front,sky=measured["transmitted"],measured["sky_transmitted"]
    step=round((front.shape[-1]-1)/(1.72*n))
    volume=np.zeros((n,)*3,dtype=bool)
    volume[tuple(payload["indices"].T)]=True
    states=orientations(selected["route"])
    slopes=np.tan(np.deg2rad(selected["tilt"]))
    protect,targets=goals(front,sky,n,selected["scale"],meta["sky_profile"],step)
    pose=HOURS.index(hour)
    raw=(sky if side else front)[pose]
    active=target_area(raw,targets[2*pose+side],side,n,step,hour,selected["scale"])
    if not active.any():
        raise ValueError("No separated light in the selected wall region")
    rows,cols,left,options=sample_planes(volume,states,active,raw,protect,slopes,pose,side,
                                         n,step,stride,risk)
    first=int(left.sum())
    edits=[]
    meshes=[[],[],[]]
    small_spot=side and hour==12
    border=ndimage.distance_transform_edt(~left)
    for _ in range(panels):
        neighborhood=ndimage.binary_dilation(left,iterations=reach)
        best=-np.inf if small_spot else 0.
        choice=None
        for index,(depth,candidates) in enumerate(options):
            for cell,anchor,filled,solid,cost,here in candidates:
                patch=ndimage.binary_propagation(anchor&neighborhood,mask=filled&neighborhood&here)
                gain=patch&left
                if not gain.any():
                    continue
                if small_spot:
                    # Grow the shortest bridge from the seam to solid material.
                    for distance in range(2,reach):
                        allowed=(border<=distance)&here
                        bridge=ndimage.binary_propagation(anchor&allowed,mask=filled&allowed)
                        if (bridge&left).sum()==gain.sum():
                            patch=bridge
                            break
                measure=float(gain.sum())-.11*float((patch&~solid).sum())-.40*float(cost[patch&~solid].sum())
                if measure>best:
                    best=measure
                    choice=(index,depth,cell,patch,gain)
        if choice is None:
            break
        idx,d,cell,patch,gain=choice
        left &= ~gain
        rotation=states[pose][1][cell]
        for source,result in zip(louver_mesh(patch,rows,cols,d,cell,rotation,n,step,side,slopes[side],stride),meshes):
            result.extend(source)
        edits.append(dict(depth=d,cell=cell,ray_samples=int(gain.sum())))
        options.pop(idx)
    keys=("baffle_faces","baffle_normals","baffle_tags")
    for key, mesh in zip(keys,meshes):
        if mesh:
            values=np.asarray(mesh)
            payload[key]=np.concatenate((payload[key],values)) if key in payload else values
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"cube.npz",**payload)
    (output/"study.json").write_bytes((study/"study.json").read_bytes())
    report=dict(hour=hour,side=bool(side),risk=risk,stride=stride,reach=reach,pixels_before=int(active.sum()),
                sampled_before=first,sampled_remaining=int(left.sum()),panels=edits,
                faces=len(meshes[0]))
    (output/"louver-fit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--hour",type=int,choices=(12,18,22),default=22)
    parser.add_argument("--side",type=int,choices=(0,1),default=0)
    parser.add_argument("--panels",type=int,default=6)
    parser.add_argument("--stride",type=int,default=2)
    parser.add_argument("--risk",type=float,default=0.)
    parser.add_argument("--reach",type=int,default=3)
    fit(**vars(parser.parse_args()))
