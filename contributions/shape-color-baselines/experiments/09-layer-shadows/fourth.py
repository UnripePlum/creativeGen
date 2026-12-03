"""Test whether an existing scope can sustain a fourth intentionally designed shadow."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from search import contact_sheet, depth_audit, fit_exact, fit_relaxed, lattice, metrics, move, pixel_ids, poses, project
from sequence_search import shifted, target_pools


def extend(model,out,subject,chosen_seeds,count,seed):
    info=json.loads(model.with_suffix(".json").read_bytes())
    n=info["n"]
    with np.load(model) as data:
        targets=data["targets"].copy()
    route=info["moves"]
    checkpoints=info["checkpoints"]
    points=lattice(n)
    start=poses(points,n,route)
    fixed=np.stack([pixel_ids(start[i],n) for i in checkpoints])
    fourth=target_pools([subject],n,chosen_seeds)[0]
    rng=np.random.default_rng(seed)
    rules=tuple(product(range(3),(-1,0,1),(-1,1)))
    programs=[(move_rule,) for move_rule in rules]
    programs += [tuple(rules[i] for i in rng.integers(0,len(rules),2+j%6)) for j in range(count)]
    winners=[]
    for i,tail in enumerate(programs):
        final=start[-1]
        for action in tail:
            final=move(final,n,action)
        idx=np.concatenate([fixed,pixel_ids(final,n)[None]],axis=0)
        unique,lookup=np.unique(idx.T,axis=0,return_inverse=True)
        indices=unique.T.copy()
        for path,fit,mask in fourth:
            for y,x in ((0,0),(4,0),(-4,0),(0,4),(0,-4)):
                positioned=shifted(mask,y,x)
                if positioned.sum()!=mask.sum():
                    continue
                combined=np.concatenate([targets,positioned[None]])
                hard,shadow,_=fit_exact(indices,combined,n)
                score=metrics(shadow,combined)
                winners.append((float(score.min()),float(score.mean()),tail,str(path),fit,y,x))
        if i%40==0:
            print("route",i+1,"hard fit lower bound",round(max(r[0] for r in winners),4),flush=True)
    winner=[]
    for _,_,tail,source,fit,dy,dx in sorted(winners,key=lambda x:x[:2],reverse=True)[:24]:
        mask=next(mask for p,f,mask in fourth if str(p)==source and f==fit)
        combined=np.concatenate([targets,shifted(mask,dy,dx)[None]])
        final=start[-1]
        for action in tail:
            final=move(final,n,action)
        indices,lookup=np.unique(np.concatenate([fixed,pixel_ids(final,n)[None]],axis=0).T,
                                 axis=0,return_inverse=True)
        indices=indices.T.copy()
        hard,_,allowed=fit_exact(indices,combined,n)
        for budget in (.08,.18,.27):
            picked=fit_relaxed(indices,allowed,hard.copy(),combined,n,budget)
            geometry=points[picked[lookup]]
            full_route=route+list(tail)
            snaps=checkpoints+[len(full_route)]
            course=poses(geometry,n,full_route)
            shadows=np.stack([project(course[i],n) for i in snaps])
            score=metrics(shadows,combined)
            winner.append(((float(score.min()),float(score.mean())),geometry,shadows,combined,full_route,snaps,
                           dict(source=Path(source).stem,fit=fit,shift=[dy,dx],budget=budget),score.tolist()))
    _,geometry,shadows,combined,route,snaps,selection,score=max(winner,key=lambda row:row[0])
    labels=info["labels"]+[selection["source"]]
    subjects=info["subjects"]+[subject]
    depth,audit=depth_audit(geometry,n)
    settings=dict(n=n, labels=labels, subjects=subjects, iou=score, moves=route, checkpoints=snaps,
                  trials=len(winners),tail_candidates=len(programs),fourth=selection,depth_states=audit)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=geometry,targets=combined,shadows=shadows,depth_shadows=depth)
    out.with_suffix(".json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    contact_sheet(combined,shadows,n,labels,out.with_name(out.stem+"-targets.png"),subjects)
    print(json.dumps(settings),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--subject",default="lighthouse")
    parser.add_argument("--seeds",type=int,nargs="*",default=[8161,8165])
    parser.add_argument("--routes",type=int,default=160)
    parser.add_argument("--seed",type=int,default=9701)
    args=parser.parse_args()
    extend(args.model,args.out,args.subject,args.seeds,args.routes,args.seed)
