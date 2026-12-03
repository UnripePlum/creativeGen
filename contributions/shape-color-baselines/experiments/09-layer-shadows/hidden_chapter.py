"""Search for an extra readable shadow without moving the first three anchors."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from connected_cover import ray_system
from organic_hull import body_stats
from search import OUT, contact_sheet, depth_audit, lattice, metrics, pixel_ids, poses, project
from sequence_search import normalize, shifted


MOVES = tuple(product(range(3),(-1,0,1),(-1,1)))


def routes(home,n,previous,limit,seed):
    """Include every one-turn pose and a deterministic sample of longer paths."""
    rng = np.random.default_rng(seed)
    base = home.copy()
    seen = {base.tobytes()}
    planned = [((move,), i) for i,move in enumerate(MOVES) if move[:2]!=tuple(previous[:2])]
    for count in (2,3):
        available = [()] if count==2 else planned[:16]
        candidates = []
        for first in available:
            for a,b in product(MOVES,repeat=2):
                if a[:2]==b[:2] or (first and a[:2]==first[0][-1][:2]):
                    continue
                if not first and a[:2]==tuple(previous[:2]):
                    continue
                path = (*first[0],a,b) if first else (a,b)
                candidates.append(path)
        for i in rng.permutation(len(candidates))[:max(1,limit//2)]:
            planned.append((candidates[i],int(i)))
    for path,_ in planned:
        next_state = poses(home,n,path)[-1]
        stamp = next_state.tobytes()
        if stamp in seen:
            continue
        seen.add(stamp)
        yield path,pixel_ids(next_state,n)


def targets(n,folders,subjects):
    rows=[]
    for folder in folders:
        for source in sorted(folder.glob('*.png')):
            if source.stem.rsplit('-',1)[0] not in subjects:
                continue
            for fit in (.68,.79,.87):
                try:
                    shape = normalize(source,n,fit)
                except ValueError:
                    continue
                for y,x in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
                    translated=shifted(shape,y,x)
                    if translated.sum()==shape.sum():
                        rows.append((source,fit,(y,x),translated))
    if not rows:
        raise ValueError('No usable extra target masks were found.')
    bank=np.stack([row[-1].ravel() for row in rows])
    return rows,bank


def shadow(indices,selection,frame):
    seen=np.zeros(frame,dtype=bool)
    seen[indices[selection]]=True
    return seen


def rank_routes(root,bank,initial,n,prior,limit,seed):
    tested=[]
    target_area=bank.sum(axis=1)
    for path,hit in routes(root,n,prior,limit,seed):
        already=shadow(hit,initial,n*n)
        created=shadow(hit,np.ones(len(hit),dtype=bool),n*n)
        cap=(bank&created).sum(axis=1)/target_area
        iou=(bank&already).sum(axis=1)/(bank|already).sum(axis=1)
        for index in np.argsort(.75*cap+.25*iou)[-7:]:
            merit=.75*cap[index]+.25*iou[index]-.008*len(path)
            tested.append((float(merit),int(index),path,float(iou[index]),float(cap[index]),hit))
    return sorted(tested,key=lambda item:item[0],reverse=True)


def assemble(required,coverage,seen,selected,extra_index,target,cost,preference,keep):
    extra=shadow(extra_index,selected,len(target))
    inside=target[extra_index]
    while True:
        wants = required & ~seen
        wanted_extra = target & ~extra
        advance = wants[coverage].sum(axis=1)
        restore = wanted_extra[extra_index]
        if not advance.any() and not restore.any():
            break
        spill = ~extra[extra_index]&~inside
        priority = 2.15*advance + .86*restore - preference*spill + keep - .094*cost
        candidates=(advance>0) if wants.any() else restore
        best=int(np.argmax(np.where(candidates,priority,-np.inf)))
        if not advance[best] and priority[best]<.11:
            break
        selected[best]=True
        seen[coverage[best]]=True
        extra[extra_index[best]]=True
    np.testing.assert_array_equal(seen,required)
    return extra


def solve(model,out,folders,subjects,limit,seed):
    info=json.loads(model.with_suffix('.json').read_bytes())
    with np.load(model) as data:
        original,legacy,required_masks=[data[key] for key in ('points','targets','shadows')]
    n=info['n']
    points=lattice(n)
    maps,required,allowed=ray_system(points,original,required_masks,info,False)
    ids=np.ravel_multi_index((original+n//2).T,(n,)*3)
    origin=np.zeros(len(points),dtype=bool)
    origin[ids]=True
    np.testing.assert_array_equal(origin&allowed,origin)
    distance=ndimage.distance_transform_edt(~origin.reshape((n,)*3)).ravel()
    focus=points[allowed]
    base=origin[allowed]
    maps=maps[allowed]
    root=poses(focus,n,info['moves'])[-1]
    labels,bank=targets(n,folders,subjects)
    candidates=rank_routes(root,bank,base,n,info['moves'][-1],limit,seed)
    print(f'Tested {len(candidates)//7} distinct poses against {len(bank)} transformed outlines.',flush=True)
    out.mkdir(parents=True,exist_ok=True)

    seen_keys=set()
    ranks=[]
    for _,shape,route,prior,bound,hit in candidates:
        file,fit,offset,target=labels[shape]
        # Avoid spending all fit calls on translations of one target at one pose.
        identity=(route,file)
        if identity in seen_keys:
            continue
        seen_keys.add(identity)
        for penalty in (1.5,3.2):
            selected=base&target.ravel()[hit]
            covered=np.zeros_like(required)
            covered[maps[selected]]=True
            cast=assemble(required,maps,covered,selected,hit,target.ravel(),distance[allowed],penalty,.3*base)
            similarity=(base&selected).sum()/(base|selected).sum()
            iou=(cast&target.ravel()).sum()/(cast|target.ravel()).sum()
            ranks.append((float(iou+.10*similarity-.008*len(route)),float(iou),float(similarity),
                          shape,route,float(prior),float(bound),penalty,selected,cast.reshape(n,n)))
        if len(seen_keys)%15==0:
            high=max(ranks,key=lambda item:item[0])
            print('Fitted',len(seen_keys),'best fourth IoU and volume overlap',high[1:3],flush=True)
        if len(seen_keys)>=90:
            break

    published=[]
    top=sorted(ranks,key=lambda item:item[0],reverse=True)
    used=set()
    for rank,iou,similarity,shape,route,prior,bound,penalty,selected,cast in top:
        source,fit,offset,target=labels[shape]
        subject=source.stem.rsplit('-',1)[0]
        if (subject in used and len(published)<3) or ((source,route) in used):
            continue
        used.update((subject,(source,route)))
        strongest=len(published)+1
        archive=out/f'extra-{strongest}'
        all_moves=[*info['moves'],*route]
        checkpoints=[*info['checkpoints'],len(all_moves)]
        body=focus[selected]
        fit_targets=np.concatenate((legacy,target[None]))
        shows=poses(body,n,all_moves)
        silhouettes=np.stack([project(shows[i],n) for i in checkpoints])
        np.testing.assert_array_equal(silhouettes[:-1],required_masks)
        np.testing.assert_array_equal(silhouettes[-1],cast)
        depth,diagnostic=depth_audit(body,n)
        names=[*info['subjects'],subject]
        record=dict(source=source.resolve().relative_to(OUT).as_posix(),fit=fit,shift=offset,extra_route=route,rank=rank,
                    baseline_fourth_iou=prior,upper_bound_fourth_recall=bound,extra_iou=iou,spill_penalty=penalty,
                    volume_overlap=similarity,body=body_stats(body,n),original_three_preserved=True)
        revised=dict(info,moves=all_moves,checkpoints=checkpoints,subjects=names,
                     labels=[*info['labels'],source.stem],depth_states=diagnostic,extra_shadow=record,
                     source_paths=[*info['source_paths'],record['source']],fits=[*info['fits'],fit],
                     offsets=[*info['offsets'],offset],voxels=len(body),components=record['body']['components'],
                     iou=metrics(silhouettes,fit_targets).tolist())
        np.savez_compressed(archive,points=body,targets=fit_targets,shadows=silhouettes,depth_shadows=depth)
        archive.with_suffix('.json').write_text(json.dumps(revised,indent=2),encoding='utf-8')
        contact_sheet(fit_targets,silhouettes,n,names,archive.with_suffix('.png'),names)
        published.append(record)
        if strongest>=6:
            break
    (out/'extra-study.json').write_text(json.dumps(dict(solutions=published,fitted=len(ranks),
                                                         ranked_cases=len(candidates)),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--sources',nargs='+',type=Path,required=True)
    parser.add_argument('--subjects',nargs='+',default=('lighthouse','anchor','jellyfish','octopus'))
    parser.add_argument('--routes',type=int,default=280)
    parser.add_argument('--seed',type=int,default=71907)
    args=parser.parse_args()
    solve(args.model,args.out,args.sources,args.subjects,args.routes,args.seed)
