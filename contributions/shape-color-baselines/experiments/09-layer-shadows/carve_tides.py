"""Carve negative space while preserving the registered shadows and slot connectivity."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from connected_cover import ray_system
from optical_slab_refine import preserves_local_connectivity
from organic_hull import body_stats
from search import depth_audit, lattice, poses, project


def order(grain,body,n,coordinates):
    interior=ndimage.distance_transform_edt(body.reshape((n,)*3)).ravel()
    x,y,z=coordinates.T
    rank = interior
    if grain in ('channels','skin-channels'):
        spacings=(7.15,10.40,8.65)
        first=(x+.36*z+.17*y+2.0)%spacings[0]-spacings[0]*.5
        second=(z-.18*x+.41*y+1.2)%spacings[1]-spacings[1]*.5
        across=(y+.39*x-.29*z+.8)%spacings[2]-spacings[2]*.5
        vertical=np.hypot(first,across)
        angled=np.hypot(second,.85*across+.31*first)
        cut=np.minimum(vertical,angled)
        rank=np.where(cut<2.35,10.-cut+.60*interior,-np.inf)
    if grain=='ridge':
        ripple=np.cos(.83*x+.19*z+.33*y+.65*np.sin(.14*z))
        cross=np.cos(.49*z-.35*x+.69*y+.40*np.cos(.23*x))
        rank=1.6*(ripple+cross)+.82*interior
    candidates=np.flatnonzero(body&np.isfinite(rank))
    return candidates[np.argsort(-rank[candidates],kind='stable')]


def front_skin(body,points,n):
    ids=np.flatnonzero(body)
    yaw,pitch=np.deg2rad((-38.,3.))
    look=np.array([np.sin(yaw)*np.cos(pitch),np.cos(yaw)*np.cos(pitch),-np.sin(pitch)])
    right=np.array([np.cos(yaw),-np.sin(yaw),0.])
    up=np.cross(right,look)
    coords=points[ids]
    cell=np.rint(coords@np.stack((right,up),axis=1)).astype(int)+n
    labels=cell[:,0]*(2*n+1)+cell[:,1]
    nearest=np.full((2*n+1)**2,np.inf)
    depth=coords@look
    np.minimum.at(nearest,labels,depth)
    protected=np.zeros_like(body)
    # Retain the lower near surface during the opening, leaving the other faces free.
    take=(depth-nearest[labels]<1.7)&(coords[:,2]<-.015*n)
    protected[ids[take]]=True
    return protected


def carved(body,points,n,graining,part,tau,mapping,required):
    occupied=body.copy()
    count=np.bincount(mapping[occupied].ravel(),minlength=len(required))
    labels=np.unravel_index(np.arange(len(points)),(n,)*3)
    step=n//3
    volume=occupied.reshape((n,)*3)
    pieces={cell: np.pad(volume[tuple(slice(i*step,(i+1)*step) for i in cell)],1)
            for cell in product(range(3),repeat=3)}
    removed=0
    guide=order(graining,body,n,points)
    if graining=='skin-channels':
        guide=guide[~front_skin(body,points,n)[guide]]
    for cell in guide:
        rays=mapping[cell]
        if np.any(count[rays]<=1):
            continue
        position=[axis[cell] for axis in labels]
        chunk=tuple(a//step for a in position)
        local=tuple(a%step+1 for a in position)
        occupancy=pieces[chunk]
        if not preserves_local_connectivity(occupancy,local):
            continue
        if graining=='hollow':
            around=sum(occupancy[tuple(local[i]+(d if i==axis else 0) for i in range(3))]
                       for axis in range(3) for d in (-1,1))
            if around<tau:
                continue
        occupied[cell]=False
        occupancy[local]=False
        count[rays]-=1
        removed+=1
        if removed==part:
            break
    np.testing.assert_array_equal(np.bincount(mapping[occupied].ravel(),minlength=len(required)),count)
    np.testing.assert_array_equal(count>0,required)
    return occupied,removed


def compare(model,out):
    info=json.loads(model.with_suffix('.json').read_bytes())
    n=info['n']
    with np.load(model) as data:
        original,targets,observed,previous_depth=(data[key] for key in ('points','targets','shadows','depth_shadows'))
    points=lattice(n)
    masses=np.ravel_multi_index((original+n//2).T,(n,)*3)
    body=np.zeros(len(points),dtype=bool)
    body[masses]=True
    mapping,required,allowed=ray_system(points,original,observed,info,True)
    assert allowed[body].all()
    out.mkdir(parents=True,exist_ok=True)
    reference_stats=body_stats(original,n)
    variants=[]
    for name,portion,guard in (('hollow',.42,5),('channels',.29,0),('ridge',.39,0),('skin-channels',.29,0)):
        found,removed=carved(body,points,n,name,round(portion*len(original)),guard,mapping,required)
        world=points[found]
        depth,lengths=depth_audit(world,n)
        stage=poses(world,n,info['moves'])
        shadow=np.stack([project(stage[i],n) for i in info['checkpoints']])
        np.testing.assert_array_equal(shadow,observed)
        np.testing.assert_array_equal(depth,previous_depth)
        record=dict(name=name,deleted=removed,body=body_stats(world,n),same_wall_mask_count=67)
        assert record['body']['components']==reference_stats['components']
        metadata=dict(info,carving=record,depth_states=lengths,voxels=len(world),components=record['body']['components'])
        np.savez_compressed(out/name,points=world,targets=targets,shadows=shadow,depth_shadows=depth)
        (out/f'{name}.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        variants.append(record)
        print(json.dumps(record),flush=True)
    (out/'carving.json').write_text(json.dumps(dict(original=reference_stats,variants=variants),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    compare(a.model,a.out)
