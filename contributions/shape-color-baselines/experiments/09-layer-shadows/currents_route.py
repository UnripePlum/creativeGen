"""Choreograph a closed stage sequence by comparing actual intermediate shadows."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from current_study import BITS,FOUR,STATES,TILT
from render import e04,load_model,transform
from search import depth_audit,layer_mask,poses,project,rotate
from stencil_currents import normalized


HOLDS=np.array([0,3,6,9,12])
PARTS=(.21,.49,.77)


def grid_masks(scene,slots):
    index=np.arange(scene.n)-scene.n//2
    x,z=scene.light_origin
    rows=np.rint((z+index)*scene.light_step).astype(int)
    cols=np.rint((index-x)*scene.light_step).astype(int)
    layers=[]
    between=[]
    for depth in range(3):
        label=layer_mask(slots,scene.n,1,depth-1)
        xyz=scene.faces[label].reshape(-1,3)
        tri=np.arange(len(xyz)).reshape(-1,4)[:,[0,1,2,0,2,3]].reshape(-1,3)

        def cast(turned):
            samples=scene.light_coordinates(rotate(xyz,1,turned*np.pi/2))
            dist,_=e04.rasterize(samples,tri,scene.light_size,scene.light_size)
            return dist[np.ix_(rows,cols)]<scene.wall

        layers.append(np.stack([cast(i) for i in range(4)]))
        between.append(np.stack([[cast(i+sign*position) for position in PARTS]
                                 for i in range(4) for sign in (-1,1)]).reshape((4,2,len(PARTS),scene.n,scene.n)))
    return np.stack(layers),np.stack(between)


def spacing(a,b):
    return (a^b).sum(axis=(-2,-1))/(a|b).sum(axis=(-2,-1)).clip(1)


def maximum_island(mask):
    tags,count=ndimage.label(mask,np.ones((3,3),dtype=bool))
    sizes=np.bincount(tags.ravel())[1:]
    return 1.-sizes.max(initial=0)/max(1,mask.sum())


def dynamics(layers,between):
    seen=np.stack([np.logical_or.reduce([group[turn] for group,turn in zip(layers,angles)]) for angles in STATES])
    speed=np.zeros((64,3,2),dtype=np.float32)
    scatter=np.zeros_like(speed)
    for index,angles in enumerate(STATES):
        for depth in range(3):
            steady=layers[(depth+1)%3,angles[(depth+1)%3]]|layers[(depth+2)%3,angles[(depth+2)%3]]
            for sign in (-1,1):
                shifted=angles.copy()
                shifted[depth]=(shifted[depth]+sign)%4
                arm=int(sign>0)
                path=between[depth,angles[depth],arm]|steady[None]
                around=np.concatenate((seen[index,None],path,seen[(shifted@FOUR),None]),axis=0)
                speed[index,depth,arm]=spacing(around[:-1],around[1:]).max()
                scatter[index,depth,arm]=np.mean([maximum_island(n) for n in path])
    proxies=np.stack([normalized(mask) for mask in seen])
    portrait=np.packbits(proxies.reshape(64,-1),axis=1)
    likeness=np.zeros((64,64),dtype=np.float32)
    for orientation in range(4):
        variant=np.packbits(np.rot90(proxies,orientation,axes=(1,2)).reshape(64,-1),axis=1)
        intersection=BITS[portrait[:,None]&variant[None]].sum(axis=-1)
        union=BITS[portrait[:,None]|variant[None]].sum(axis=-1)
        np.maximum(likeness,intersection/union.clip(1),out=likeness)
    openings=[]
    for mask in seen:
        holes=ndimage.binary_fill_holes(mask)&~mask
        openings.append(holes.sum()/max(1,mask.sum()))
    return seen,1-likeness,speed,scatter,np.asarray(openings)


def reveal(start,steps,signs):
    encoded=np.eye(3,dtype=np.int16)[steps]*signs[...,None]
    delta=np.concatenate((np.zeros((len(steps),1,3),dtype=np.int16),encoded.cumsum(1)),axis=1)
    all_pose=(start[:,None,:]+delta)%4
    return all_pose@FOUR


def rank(keys,steps,signs,gap,speed,scatter,openings):
    chosen=keys[:,HOLDS[:-1]]
    pairs=gap[chosen[:,:,None],chosen[:,None,:]][:,np.triu_indices(4,1)[0],np.triu_indices(4,1)[1]]
    rotating=((signs+1)//2).astype(int)
    current=keys[:,:-1]
    flicker=speed[current,steps,rotating]
    breakup=scatter[current,steps,rotating]
    opening=abs(np.diff(openings[keys[:,HOLDS]],axis=1))
    unique=np.array([len(set(entry[:-1])) for entry in keys])
    same=(steps[:,1:]==steps[:,:-1]).sum(axis=1)
    score=(.83*pairs.mean(1)+.91*pairs.min(1)+.63*opening.max(1)+.21*opening.mean(1)
           -.30*flicker.max(1)-.18*breakup.mean(1)-.010*(12-unique)-.012*same)
    return score,np.column_stack((pairs.mean(1),pairs.min(1),opening.max(1),flicker.max(1),breakup.mean(1),unique))


def search(n,seed,measure):
    _,gap,speed,scatter,openings=measure
    rng=np.random.default_rng(seed)
    choice=None
    for start in range(0,n,512):
        count=min(512,n-start)
        step=(rng.uniform(size=(count,12)).argsort(axis=1)%3)
        directions=np.ones((count,12),dtype=int)
        for axis in range(3):
            by_axis=np.argsort(np.where(step==axis,rng.uniform(size=step.shape),-1.),axis=1)[:,-4:]
            direction=rng.choice([0,2,4],size=count,p=[.35,.43,.22])
            for i in range(4):
                directions[np.arange(count),by_axis[:,i]]=np.where(i<direction,-1,1)
        beginning=STATES[rng.integers(64,size=count)]
        seen=reveal(beginning,step,directions)
        np.testing.assert_array_equal(seen[:,0],seen[:,-1])
        scores,summary=rank(seen,step,directions,gap,speed,scatter,openings)
        top=int(np.argmax(scores))
        if choice is None or scores[top]>choice[0]:
            choice=(scores[top],beginning[top],step[top],directions[top],seen[top],summary[top])
    return choice


def emit(model,info,start,actions,timing,out):
    n=info['n']
    with np.load(model) as data:
        points=data['points'].copy()
        fields=data['slab_fields'].copy()
        arms=data['arms'].copy()
    for depth,quarters in enumerate(start):
        selected=layer_mask(points,n,1,depth-1)
        points[selected]=np.rint(rotate(points[selected],1,int(quarters)*np.pi/2)).astype(points.dtype)
        fields[depth]=np.rot90(fields[depth],-int(quarters),axes=(0,2))
        arms[depth]=np.rot90(arms[depth],-int(quarters))
    frames=poses(points,n,actions)
    np.testing.assert_array_equal(frames[0],frames[-1])
    masks=np.stack([project(frames[i],n) for i in HOLDS])
    depth,audit=depth_audit(points,n)
    specs=dict(info,stage_start_quarters=start.tolist(),moves=actions,checkpoints=HOLDS.tolist(),
               labels=['shadow']*len(HOLDS),depth_states=audit,route_choreography=timing)
    out.with_suffix('.json').write_text(json.dumps(specs,indent=2),encoding='utf-8')
    np.savez_compressed(out,points=points,targets=masks,shadows=masks,slab_fields=fields,depth_shadows=depth,arms=arms)


def run(model,framing,out,tries,seed):
    info,scene,tags,_,_=load_model(model,.082,(512,288),1,.62,'gallery',solid_slabs=True,
                                  tilt=TILT,framing=framing,protect_thin=True)
    films=dynamics(*grid_masks(scene,tags))
    score,start,steps,signs,route,data=search(tries,seed,films)
    base=np.array([(-1,0,1,-1,1,0,1,-1,0,1,0,-1)])+1
    marks=np.ones_like(base)
    path=reveal(np.zeros((1,3),dtype=np.int16),base,marks)
    _,gap,speed,scatter,holes=films
    old_score,old=rank(path,base,marks,gap,speed,scatter,holes)
    columns=['mean_shape_difference','smallest_held_shape_difference','biggest_opening_change',
             'peak_quarter_motion_wall_change','fragment_fraction_in_motion','distinct_poses']
    result=dict(proposed=dict(score=float(score),held_angles=(STATES[route[HOLDS]]*90).tolist(),
                              **dict(zip(columns,data.tolist()))),
                baseline=dict(score=float(old_score[0]),held_angles=(STATES[path[0,HOLDS]]*90).tolist(),
                              **dict(zip(columns,old[0].tolist()))),
                shadow_camera_independent=True,attempts=tries,midturn_samples=[p*90 for p in PARTS],loop_closed=True)
    out.mkdir(parents=True,exist_ok=True)
    steps_performed=[(1,int(step)-1,int(sign)) for step,sign in zip(steps,signs)]
    emit(model,info,start,steps_performed,result,out/'choreographed.npz')
    (out/'route-comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--tries',type=int,default=62464)
    p.add_argument('--seed',type=int,default=127777)
    a=p.parse_args()
    run(a.model,a.camera,a.out,a.tries,a.seed)
