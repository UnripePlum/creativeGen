"""Refit the selected routes by tracing the actual slanted rays through voxels."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse

from four_grid import connected, lattice, quarter
from twelve_hours import HOURS, masks, merit, number_merit, montage, segment_planes, sky_exposure, sky_shape, turn_angles, verify_route


def ray_paths(n, samples, gate, tilt, side):
    """Cover every voxel crossed within each depth interval, including edge crossings."""
    rows, cols = np.nonzero(gate.reshape(samples,samples))
    x = (cols+.5)*n/samples
    z = n-(rows+.5)*n/samples
    y = np.arange(n,dtype=np.int32)[None,:]
    near, far = y-n/2+1.e-6,y-n/2+1.-1.e-6
    sx, sz = np.tan(np.deg2rad(tilt))
    x0,x1 = [np.floor(x[:,None]+p*sx).astype(np.int32) for p in (near,far)]
    z0,z1 = [np.floor(z[:,None]+p*sz).astype(np.int32) for p in (near,far)]
    x_turn = np.maximum(x0,x1)-x[:,None]
    z_turn = np.maximum(z0,z1)-z[:,None]
    x_first = (x_turn/sx if sx else np.full_like(x_turn,np.inf)) < (
        z_turn/sz if sz else np.full_like(z_turn,np.inf))
    xc,zc = np.where(x_first,x1,x0),np.where(x_first,z0,z1)
    cross_x,cross_z = x0!=x1,z0!=z1
    results = []
    for px,pz,exists in ((x0,z0,True),(xc,zc,cross_x&cross_z),(x1,z1,cross_x|cross_z)):
        if side:
            px,py = y,n-1-px
        else:
            py = y
        valid = (px>=0)&(px<n)&(py>=0)&(py<n)&(pz>=0)&(pz<n)&exists
        results.append(np.where(valid,(px*n+py)*n+pz,n**3).astype(np.int32))
    return np.stack(results,axis=-1).reshape(len(rows),-1)


def inverse_states(n, route):
    indices=lattice(n)
    posed=indices.copy()
    order=np.arange(n**3+1,dtype=np.int32)
    for group in route:
        lookup=order.copy()
        lookup[np.ravel_multi_index(posed.T,(n,)*3)] = order[:-1]
        yield lookup
        posed=quarter(posed,n,group)


def turning_rays(n,samples,gate,tilt,group,phase):
    """Invert the current rotation inside each layer before checking material."""
    rows,cols=np.nonzero(gate.reshape(samples,samples))
    outward=np.arange(-.75*n,.75*n,.29,dtype=np.float32)[None,:]
    sx,sz=np.tan(np.deg2rad(tilt))
    x=(cols[:,None]+.5)/samples*n-n/2
    z=n/2-(rows[:,None]+.5)/samples*n
    world=np.broadcast_arrays(outward,-(x+sx*outward),z+sz*outward)
    axis=group[0][0]
    lanes=np.floor((world[axis]+n/2)/(n/4)).astype(int).clip(0,3)
    angles=np.zeros(4)
    for (_,layer,_),angle in zip(group,turn_angles(group,phase)):
        angles[layer]=-angle
    a,b=(axis+1)%3,(axis+2)%3
    cosine,sine=np.cos(angles[lanes]),np.sin(angles[lanes])
    previous=list(world)
    previous[a]=world[a]*cosine-world[b]*sine
    previous[b]=world[a]*sine+world[b]*cosine
    indices=np.floor(np.stack(previous,axis=-1)+n/2).astype(np.int32)
    valid=((indices>=0)&(indices<n)).all(axis=2)
    i,j,k=np.moveaxis(indices,-1,0)
    rays=np.where(valid,(i*n+j)*n+k,n**3)
    duplicate=np.zeros_like(valid)
    duplicate[:,1:]=rays[:,1:]==rays[:,:-1]
    rays[duplicate]=n**3
    return rays


def sky_bridges(n,samples,sky_gate,tilt,route,poses,scale,profile):
    if profile is None or not profile.get("bridge"):
        return []
    q=(np.arange(samples)+.5)/samples-.5
    x,z=np.meshgrid(q,-q)
    result=[]
    for time in profile["bridge"]:
        key=int(time)
        target=sky_shape(-x,z,time,scale,profile).ravel()[sky_gate]
        rays=turning_rays(n,samples,sky_gate,tilt,route[key],time-key)
        result.append((poses[key][rays],target))
    return result


def restore_blockers(opaque, poses, goals, gates, paths, n, budget, scale, dawn, bridges, clean, digit_guard, prioritized, sky_keep, sky_priority):
    """Trade dimming at the edge of a correct shape for closing several false rays."""
    all_rays = []
    weights = []
    features = []
    samples = int(np.sqrt(goals.shape[-1]))
    q=(np.arange(samples)+.5)/samples-.5
    x,z=np.meshgrid(q,-q)
    segments=segment_planes(x,z,scale).reshape(14,-1)
    segment_ids=segments.argmax(axis=0)
    dawn, late = (dawn,1.) if np.isscalar(dawn) else dawn
    dark_code=180+len(bridges)
    front_dark=(4.4 if clean else 3.1)*digit_guard
    for i,gate in enumerate(gates):
        rays = poses[i//2][paths[i%2]]
        on = ~opaque[rays].any(axis=1)
        goal = goals[i,gate][on]
        all_rays.append(rays[on])
        dark_weight = front_dark if i%2==0 else 2.7
        if clean and i%2:
            target=goals[i].reshape(samples,samples)
            distance=ndimage.distance_transform_edt(~target).ravel()[gate][on]
            dark_weight*=1.+1.15*np.minimum(distance/(samples*.095),1.)
        if i%2:
            dark_weight*=sky_priority.get(str(HOURS[i//2]),1.)
        if i==1:
            dark_weight *= dawn
        if i==21:
            dark_weight *= late
        codes=(segment_ids[gate][on]+i//2*14) if i%2==0 else np.full(len(goal),168+i//2)
        if i%2==0 and prioritized:
            urgency=np.ones(14)
            for hour,segment,factor in prioritized:
                if HOURS[i//2]==hour:
                    urgency[segment]*=factor
            dark_weight=dark_weight*urgency[codes%14]
        weights.append(np.where(goal,-3.9 if i%2==0 else -3.2,dark_weight))
        features.append(np.where(goal,codes,dark_code))
    for i,(rays,target) in enumerate(bridges):
        on=~opaque[rays].any(axis=1)
        goal=target[on]
        all_rays.append(rays[on])
        weights.append(np.where(goal,-2.9 if clean else -2.5,2.9 if clean else 1.4))
        features.append(np.where(goal,180+i,dark_code))
    power = np.concatenate(weights)
    features=np.concatenate(features)
    count=dark_code+1
    lost=np.zeros(count,dtype=int)
    sky_loss=np.full(12,.20)
    for hour,loss in sky_keep:
        sky_loss[HOURS.index(hour)]=loss
    limit=(np.bincount(features,minlength=count)*np.r_[
        np.full(168,.14 if clean else .16),sky_loss,np.full(len(bridges),.26 if clean else .32),1.]).astype(int)
    voxel_ids,ray_ids=[],[]
    begin=0
    for batch in all_rays:
        where=np.nonzero(batch<n**3)
        voxel_ids.append(batch[where])
        ray_ids.append(where[0]+begin)
        begin+=len(batch)
    index=(np.concatenate(voxel_ids),np.concatenate(ray_ids))
    by_voxel=sparse.csr_matrix((np.ones(len(index[0]),dtype=np.int8),index),
                               shape=(n**3,len(power)))
    by_ray=by_voxel.T.tocsr()
    valid=np.ones(len(power),dtype=bool)
    benefits = by_voxel@power
    slots = lattice(n)//(n//4)
    body = opaque[:-1].reshape(n,n,n)
    near = np.zeros(body.shape,dtype=bool)
    for axis in range(3):
        for side in (-1,1):
            aligned = np.roll(body,side,axis=axis)
            coordinates = np.arange(n)
            legal = coordinates//(n//4)==(coordinates-side)//(n//4)
            shape = [1,1,1]
            shape[axis] = n
            near |= aligned & legal.reshape(shape)
    near = near.ravel()
    pos = lattice(n)
    delta = np.r_[np.eye(3,dtype=int),-np.eye(3,dtype=int)]
    for _ in range(budget):
        usable = np.where(near&~opaque[:-1],benefits,-np.inf)
        choice = int(usable.argmax())
        if usable[choice] <= 0.:
            break
        found = by_voxel.indices[by_voxel.indptr[choice]:by_voxel.indptr[choice+1]]
        dead = found[valid[found]]
        incoming=np.bincount(features[dead],minlength=count)
        if np.any(lost+incoming>limit):
            near[choice]=False
            continue
        lost+=incoming
        opaque[choice] = True
        valid[dead] = False
        for ray in dead:
            affected = by_ray.indices[by_ray.indptr[ray]:by_ray.indptr[ray+1]]
            benefits[affected] -= power[ray]
        neighbors = pos[choice]+delta
        allowed = (neighbors//(n//4)==slots[choice]).all(axis=1)
        near[np.ravel_multi_index(neighbors[allowed].T,(n,n,n))] = True
    return opaque


def fit_resolution(n,route,tilt,scale,segmented,budget,dawn=1.,profile=None):
    samples = (profile or {}).get("sample_factor",2)*n
    goals,gates = masks(samples,scale,segmented,profile)
    if segmented:
        q=(np.arange(samples)+.5)/samples-.5
        x,z=np.meshgrid(q,-q)
        exposed=sky_exposure(-x,z,scale,profile)
        gates[1::2]&=exposed.ravel()
    slopes=np.broadcast_to(np.asarray(tilt),(2,2))
    paths=[ray_paths(n,samples,gates[k],slopes[k],k) for k in (0,1)]
    states=list(inverse_states(n,route))
    opaque=np.ones(n**3+1,dtype=bool)
    opaque[-1]=False
    for i,(goal,gate) in enumerate(zip(goals,gates)):
        relevant=goal[gate]
        ray_ids=paths[i%2][relevant]
        opaque[states[i//2][ray_ids]]=False
    bridges=sky_bridges(n,samples,gates[1],slopes[1],route,states,scale,profile)
    for rays,target in bridges:
        opaque[rays[target]]=False
    raw=opaque.copy()
    opaque[:-1],pieces=connected(opaque[:-1],n)
    if budget:
        opaque=restore_blockers(opaque,states,goals,gates,paths,n,budget,scale,dawn,bridges,profile is not None and profile.get("clean",False),
                                profile.get("digit_guard",1.) if profile else 1.,
                                profile.get("prioritized",[]) if profile else [],
                                profile.get("sky_keep",[]) if profile else [],
                                profile.get("sky_priority",{}) if profile else {})
    actual=np.zeros_like(goals)
    for i,gate in enumerate(gates):
        ray_ids=states[i//2][paths[i%2]]
        beam=~opaque[ray_ids].any(axis=1)
        if not budget:
            assert np.all(beam[goals[i,gate]])
        actual[i,gate]=beam
    iou=(actual&goals).sum(axis=1)/np.maximum(1,(actual|goals).sum(axis=1))
    rank=merit(iou,opaque.mean())
    if segmented:
        rank+=number_merit(actual,samples,scale)
        rank+=.18*iou[1::2].min()+.10*iou[15::2].mean()
    intermediate=[]
    for rays,target in bridges:
        visible=~opaque[rays].any(axis=1)
        intermediate.append(float((visible&target).sum()/max(1,(visible|target).sum())))
    count=sum(piece["kept"]>0 for piece in pieces)
    return dict(value=rank,route=route,tilt=tilt,scale=scale,ious=iou.tolist(),cubies=count,
                intermediate_iou=intermediate,mass=float(opaque.mean()),net_voxel_change=int(opaque.sum()-raw.sum())
                ),opaque[:-1],goals.reshape(-1,samples,samples),actual.reshape(-1,samples,samples)


def run(source, output, n, limit, budget, export, variant_lamps):
    info=json.loads((source/"study.json").read_bytes())
    options=[]
    tested=set()
    trials=sorted(info["trials"],key=lambda row:row["value"], reverse=True)
    for option in trials:
        key=json.dumps((option["route"],option["tilt"],option["scale"]))
        if key in tested:
            continue
        tested.add(key)
        assert verify_route(option["route"])==12
        main=option["tilt"]
        lighting=[main]
        if variant_lamps:
            lighting.extend((main,side) for side in ((8.,8.),(11.,5.),(13.,15.),(17.,7.),
                                                       (18.,16.),(7.,13.),(12.,-3.)))
        for lighting_pair in lighting:
            options.append(fit_resolution(n,option["route"],lighting_pair,option["scale"],
                                          info["segmented"],budget))
            print(options[-1][0]["value"],lighting_pair,np.round(options[-1][0]["ious"],2),flush=True)
        if len(tested)==limit:
            break
    ranked=sorted(options,key=lambda row:(row[0]["cubies"],row[0]["value"]),reverse=True)
    for k,(row,solid,goals,actual) in enumerate(ranked[:export]):
        destination=output if k==0 else output/f"candidate-{k+1}"
        destination.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(destination/"cube.npz",indices=lattice(n)[solid],goals=goals,casts=actual)
        (destination/"study.json").write_text(json.dumps(dict(n=n,hours=HOURS,selected=row,
            trials=[d for d,*_ in options],segmented=info["segmented"],repair_budget=budget),
            indent=2),encoding="utf-8")
        montage(destination/"masks.jpg",goals,actual)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--grid",type=int,default=64)
    parser.add_argument("--limit",type=int,default=7)
    parser.add_argument("--repair",type=int,default=0)
    parser.add_argument("--export",type=int,default=1)
    parser.add_argument("--vary-lamps",action="store_true")
    args=parser.parse_args()
    run(args.source,args.output,args.grid,args.limit,args.repair,args.export,args.vary_lamps)
