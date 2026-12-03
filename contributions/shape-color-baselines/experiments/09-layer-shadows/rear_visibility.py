"""Search coupled additions and deletions for stronger rear-layer shadow changes."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from maximize_edges import depth_route, distance_from_parts
from organic_hull import body_stats
from search import depth_audit, lattice, pixel_ids, poses, project


def atlas_system(n):
    size=n*n
    states,edges=depth_route()
    mapped=np.stack([np.argsort(np.rot90(np.arange(size).reshape(n,n),-spin).ravel()) for spin in range(4)])
    table=np.concatenate([mapped[states[:,layer]].T for layer in range(3)])
    return table,edges


def present(membership,body):
    return body[membership].any(1)


def altitude(n,points):
    route=(points[:,1]+n//2)//(n//3)
    indices=route*n*n+pixel_ids(points,n)
    shape=tuple((np.bincount(indices).max(),))
    if shape[0]!=n//3:
        raise RuntimeError('Each projected pixel must hold one depth slab.')
    return np.argsort(indices,kind='stable').reshape(3*n*n,n//3)


def strength(delta,layer):
    rear=delta[...,layer==2]
    sharp=np.partition(rear,9,axis=-1)[...,:10]
    a=np.min(delta[...,layer==0],axis=-1)
    b=np.min(delta[...,layer==1],axis=-1)
    return 4.2*sharp.min(axis=-1)+1.4*sharp.mean(axis=-1)+.072*rear.mean(axis=-1)+.012*(a+b)


def weakest(atlas,edges):
    before,after,axis=edges.T
    return ((atlas[before]>0)^(atlas[after]>0)).sum(1)


def modifications(atlas,table,edges,columns,sign,updates):
    src,dst,_=edges.T
    rays=table[columns]
    values=atlas[np.arange(64)[None,:],rays]
    flip=values==(0 if sign>0 else 1)
    one,two=rays[:,src],rays[:,dst]
    start,end=flip[:,src],flip[:,dst]
    a=np.where(atlas[dst[None],one]>0,-sign,sign)*start
    b=np.where(atlas[src[None],two]>0,-sign,sign)*end
    delta=np.where((one==two)&start&end,0,a+b)
    return updates+delta


def allowed_removal(points,n,body,removed):
    volume=body.reshape((n,)*3)
    width=n//3
    loc=np.unique((points[removed]+n//2)//width,axis=0)
    for slot in loc:
        use=tuple(slice(k*width,(k+1)*width) for k in slot)
        starts=slot*width
        actual=volume[use]
        candidate=actual.copy()
        origin=points[removed]+n//2-starts
        inside=((origin>=0)&(origin<width)).all(1)
        candidate[tuple(origin[inside].T)]=False
        if ndimage.label(candidate)[1]>ndimage.label(actual)[1]:
            return False
    return True


def sample(model,out,repeats,attempts,seed):
    info=json.loads(model.with_suffix('.json').read_bytes())
    n=info['n']
    with np.load(model) as data:
        original,target,named,old_atlas=[data[k] for k in ('points','targets','shadows','depth_shadows')]
    points=lattice(n)
    alphabet=altitude(n,points)
    original_map=np.zeros(len(points),dtype=bool)
    original_map[np.ravel_multi_index((original+n//2).T,(n,)*3)]=True
    tracking=poses(points,n,info['moves'])
    measure=np.stack([pixel_ids(tracking[step],n)+i*n*n for i,step in enumerate(info['checkpoints'])],axis=1)
    permitted=named.ravel()[measure].all(1)
    within=distance_from_parts(original_map,n)<=1.1
    permitted &= within
    src,dst,axis=depth_route()[1].T
    table,edges=atlas_system(n)
    chosen=present(alphabet,original_map)
    calls=np.zeros((64,n*n),dtype=np.uint8)
    for ray in table[chosen]:
        calls[np.arange(64),ray]+=1
    np.testing.assert_array_equal(calls>0,old_atlas.reshape(calls.shape))
    old_delta=weakest(calls,edges)
    preset=np.bincount(measure[original_map].ravel(),minlength=named.size)
    desired_boundary=ndimage.generate_binary_structure(3,1)
    reference_mass=len(original)
    best=(float(strength(old_delta,axis)),original_map.copy(),old_delta.copy(),[])
    random=np.random.default_rng(seed)
    focus_threshold=np.array([old_delta[axis==i].min() for i in (0,1)])*.91
    results=[]
    for restart in range(repeats):
        body=original_map.copy()
        profile=chosen.copy()
        atlas=calls.copy()
        rays=preset.copy()
        count=old_delta.copy()
        score=float(strength(count,axis))
        trace=[]
        for t in range(attempts):
            boundary=np.zeros((n,)*3,dtype=bool)
            volume=body.reshape((n,)*3)
            width=n//3
            for x,y,z in product(range(0,n,width),repeat=3):
                field=np.s_[x:x+width,y:y+width,z:z+width]
                boundary[field]=ndimage.binary_dilation(volume[field],structure=desired_boundary)&~volume[field]
            place=permitted & boundary.ravel()
            grow=np.flatnonzero(~profile&place[alphabet].any(1))
            trim=np.flatnonzero(profile)
            match=[]
            if len(grow) and body.sum()<1.032*reference_mass:
                effect=modifications(atlas,table,edges,grow,1,count)
                match.append((grow,1,strength(effect,axis)-.004))
            if len(trim) and body.sum()>.88*reference_mass:
                effect=modifications(atlas,table,edges,trim,-1,count)
                match.append((trim,-1,strength(effect,axis)+.004))
            if not match:
                break
            next_round=[]
            stepsize=.54*(1-t/attempts)+.075
            for ids,sign,expect in match:
                candidates=np.argsort(-(expect+stepsize*random.gumbel(0,1,len(ids))))[:32]
                for at in candidates:
                    total=float(expect[at])
                    if total<score-2.1*stepsize:
                        continue
                    next_round.append((total+stepsize*random.normal(),int(ids[at]),sign))
            did_work=False
            for _,column,sign in sorted(next_round,reverse=True):
                members=alphabet[column]
                if sign>0:
                    choices=members[place[members]]
                    if not len(choices):
                        continue
                    neighborhood=distance_from_parts(body,n)[choices]
                    changed=choices[np.argmin(neighborhood)][None]
                else:
                    changed=members[body[members]]
                    if not len(changed):
                        continue
                ids,counts=np.unique(measure[changed],return_counts=True)
                if sign<0 and (np.any(rays[ids]<=counts) or not allowed_removal(points,n,body,changed)):
                    continue
                lookup=table[column]
                atlas[np.arange(64),lookup]+=np.uint8(1) if sign>0 else np.uint8(0)
                if sign<0:
                    atlas[np.arange(64),lookup]-=1
                transfer=weakest(atlas,edges)
                minimum=np.array([transfer[axis==i].min() for i in (0,1)])
                if np.any(minimum<focus_threshold):
                    if sign>0:
                        atlas[np.arange(64),lookup]-=1
                    else:
                        atlas[np.arange(64),lookup]+=1
                    continue
                body[changed]=sign>0
                profile[column]=sign>0
                rays[ids]+=sign*counts
                count=transfer
                score=float(strength(count,axis))
                trace.append(dict(column=column,operation=sign,removed_or_added=len(changed),score=score,
                                  rear_min=int(count[axis==2].min())))
                if score>best[0]:
                    best=(score,body.copy(),count.copy(),trace.copy())
                did_work=True
                break
            if not did_work:
                break
        results.append(dict(restart=restart+1,best=float(max((item['score'] for item in trace),default=score)),
                            accepted=len(trace),final_rear=int(count[axis==2].min())))
        print(results[-1],flush=True)
    grade,volume,changes,path=best
    adjusted=points[volume]
    motion=poses(adjusted,n,info['moves'])
    actual=np.stack([project(motion[i],n) for i in info['checkpoints']])
    np.testing.assert_array_equal(actual,named)
    derived,summary=depth_audit(adjusted,n)
    verify=(derived[src]^derived[dst]).sum((1,2))
    np.testing.assert_array_equal(changes,verify)
    stats=dict(before=[int(old_delta[axis==i].min()) for i in range(3)],
               after=[int(changes[axis==i].min()) for i in range(3)],
               body_before=body_stats(original,n),body_after=body_stats(adjusted,n),
               fixed_three_masks=True,restarts=results,seed=seed,grade=grade,best_path=path)
    description=dict(info,rear_visibility=stats,depth_states=summary,voxels=len(adjusted))
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=adjusted,targets=target,shadows=actual,depth_shadows=derived)
    out.with_suffix('.json').write_text(json.dumps(description,indent=2),encoding='utf-8')
    print({key:stats[key] for key in ('before','after','body_before','body_after')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--chains',type=int,default=12)
    parser.add_argument('--steps',type=int,default=145)
    parser.add_argument('--seed',type=int,default=91348)
    opts=parser.parse_args()
    sample(opts.model,opts.out,opts.chains,opts.steps,opts.seed)
