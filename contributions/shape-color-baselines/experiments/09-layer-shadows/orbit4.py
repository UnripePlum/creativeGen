"""Four named shadows across a closed front/rear/undo-front/undo-rear cycle."""

import argparse
import heapq
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from depth_search import relief_geometry
from orbit_search import orbits, shift_bits
from search import OUT, contact_sheet, depth_audit, metrics, poses, project
from sequence_search import shifted, target_pools


def build(forward,rear,weights,false_cost):
    materials=np.arange(4096,dtype=np.int32)
    a,b,c=tuple((materials>>(4*i))&15 for i in range(3))
    front,back=shift_bits(a,forward),shift_bits(c,rear)
    encoded=(a|b|c)|((front|b|c)<<4)|((front|b|back)<<8)|((a|b|back)<<12)
    output,inverse=np.unique(encoded,return_index=True)
    by_output=torch.from_numpy(output).cuda().long()
    population=torch.from_numpy(np.bitwise_count(np.arange(65536,dtype=np.uint16))).cuda()
    answers=[]
    with torch.no_grad():
        for first in range(0,65536,512):
            ref=torch.arange(first,first+512,device="cuda")[:,None]
            missing=ref&~by_output[None,:]
            extra=by_output[None,:]&~ref
            matrix=torch.zeros_like(missing,dtype=torch.float32)
            for i,w in enumerate(weights):
                block=15<<(4*i)
                matrix+=(population[block&missing]+false_cost*population[block&extra])*w
            answers.append(matrix.argmin(dim=1).cpu().numpy())
    best=np.concatenate(answers)
    return output[best].astype(np.uint16),materials[inverse[best]].astype(np.uint16)


def iou_bits(ref,observed):
    quality=[]
    for i in range(4):
        bits=15<<(4*i)
        quality.append(np.bitwise_count(ref&observed&bits).sum()/
                       max(1,np.bitwise_count((ref|observed)&bits).sum()))
    return float(min(quality)),float(np.mean(quality))


def run(out, n, subjects, seeds, draws, random_seed):
    groups=target_pools(subjects,n,seeds)
    area=orbits(n)
    rng=np.random.default_rng(random_seed)
    variants=[]
    for group in groups:
        entries=[]
        for path,fit,mask in group:
            for dy,dx in product((-6,-3,0,3,6),repeat=2):
                candidate=shifted(mask,dy,dx)
                if candidate.sum()!=mask.sum():
                    continue
                bits=(candidate.ravel()[area]*np.array([1,2,4,8],dtype=np.uint16)).sum(axis=1,dtype=np.uint16)
                entries.append((path,fit,(dy,dx),candidate,bits))
        variants.append(entries)
    sign_options=list(product((-1,1),repeat=2))
    tables={sign:build(*sign,[1,1,1,1],1.0) for sign in sign_options}
    heap=[]
    for t in range(draws):
        group=[pool[int(rng.integers(len(pool)))] for pool in variants]
        ref=np.bitwise_or.reduce([row[4]<<(4*k) for k,row in enumerate(group)])
        for i,sign in enumerate(sign_options):
            predictions,_=tables[sign]
            score=iou_bits(ref,predictions[ref])
            entry=(score,t*4+i,sign,group,ref)
            if len(heap)<64:
                heapq.heappush(heap,entry)
            elif score>heap[0][0]:
                heapq.heapreplace(heap,entry)
        if (t+1)%10000==0:
            print(t+1,max(e[0] for e in heap),flush=True)
    proposals=[]
    best_routes=heapq.nlargest(44,heap)
    for sign in sign_options:
        same=[e for e in best_routes if e[2]==sign]
        if same:
            for weights in ([1,1,1,1],[1,1.45,1.6,1],[1.4,1.2,1,1.6]):
                for false_cost in (.75,1,1.45):
                    choices,geometry=build(*sign,weights,false_cost)
                    for _,_,_,group,ref in same:
                        own=iou_bits(ref,choices[ref])
                        proposals.append((own,group,geometry[ref],sign,weights,false_cost))
    score,group,packed,(front,rear),weights,cost=max(proposals,key=lambda row:row[0])
    walls=np.stack([row[3] for row in group])
    parts=np.zeros((3,n*n),dtype=bool)
    for i,part in enumerate(parts):
        part[area]=((packed>>(4*i))[:,None]&[1,2,4,8])!=0
    parts[1,n*n//2]=walls[:,n//2,n//2].sum()>2
    points=relief_geometry(parts.reshape(3,n,n),n)
    path=[(1,-1,front),(1,1,rear),(1,-1,-front),(1,1,-rear)]
    splits=poses(points,n,path)
    np.testing.assert_array_equal(points,splits[-1])
    shadows=np.stack([project(p,n) for p in splits[:4]])
    depth,audit=depth_audit(points,n)
    labels=[v[0].stem for v in group]
    info=dict(n=n,subjects=subjects,labels=labels,moves=path,checkpoints=[0,1,2,3],loop_state=4,
              iou=metrics(shadows,walls).tolist(),trials=4*draws,weights=weights,false_cost=cost,
              source_paths=[str(v[0].relative_to(OUT)) for v in group],fits=[v[1] for v in group],
              translations=[v[2] for v in group],depth_states=audit)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=points,targets=walls,shadows=shadows,depth_shadows=depth)
    out.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    contact_sheet(walls,shadows,n,labels,out.with_name(out.stem+"-targets.png"),subjects)
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--grid",type=int,default=51)
    parser.add_argument("--subjects",nargs=4,default=["umbrella","mushroom","jellyfish","octopus"])
    parser.add_argument("--seeds",nargs="*",type=int,default=[])
    parser.add_argument("--draws",type=int,default=60000)
    parser.add_argument("--seed",type=int,default=9238)
    args=parser.parse_args()
    run(args.out,args.grid,args.subjects,args.seeds,args.draws,args.seed)
