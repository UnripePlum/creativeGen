"""Solve the independent depth layers by exact enumeration of four-pixel rotation orbits."""

import argparse
import heapq
from itertools import product
import json
from pathlib import Path

import numpy as np

from depth_search import relief_geometry
from search import OUT, contact_sheet, depth_audit, metrics, poses, project
from sequence_search import normalize, shifted, target_pools

STATES = 1<<12
PATTERNS = np.arange(STATES,dtype=np.uint16)


def orbits(n):
    """Enumerate clockwise quarter turns of wall pixels about its center."""
    center=n//2
    ids=[]
    visited=set()
    for y,x in product(range(n),repeat=2):
        if (y,x) in visited or (y,x)==(center,center):
            continue
        ring=[]
        for _ in range(4):
            visited.add((y,x))
            ring.append(y*n+x)
            y,x=x,n-1-y
        ids.append(ring)
    return np.asarray(ids)


def shift_bits(code,turn):
    turn%=4
    return ((code<<turn)|(code>>(4-turn)))&15


def candidate_codes(forward,rear):
    a,b,c=tuple((PATTERNS>>(4*i))&15 for i in range(3))
    front=shift_bits(a,forward)
    back=shift_bits(c,rear)
    outputs=(a|b|c)|((front|b|c)<<4)|((front|b|back)<<8)
    # Every output code can have several physical solutions. Prefer rich
    # silhouettes for each layer, with less duplication of the same wall pixel.
    used=(a>0).astype(int)+(b>0).astype(int)+(c>0).astype(int)
    tie=used*32 + np.bitwise_count(PATTERNS).astype(int)
    order=np.argsort(-tie,kind="stable")
    values,which=np.unique(outputs[order],return_index=True)
    return values,PATTERNS[order[which]]


def pack(masks,orbit):
    masks=masks.reshape(3,-1)
    bits=(masks[:,orbit]*np.array([1,2,4,8],dtype=np.uint16)).sum(axis=2,dtype=np.uint16)
    return bits[0]|(bits[1]<<4)|(bits[2]<<8)


def lookup(forward,rear,weights,false_cost):
    values,forms=candidate_codes(forward,rear)
    # C4 orbits are independent. Twelve bits describe three wall views of
    # an orbit, so all target-to-geometry solutions fit a small lookup table.
    miss=PATTERNS[:,None]&~values[None,:]
    spill=values[None,:]&~PATTERNS[:,None]
    costs=np.zeros(miss.shape,dtype=np.float32)
    for i,w in enumerate(weights):
        select=15<<(4*i)
        costs+=(np.bitwise_count(miss&select)+false_cost*np.bitwise_count(spill&select))*w
    best=costs.argmin(axis=1)
    return values[best],forms[best]


def evaluate(target,out):
    values=[]
    for k in range(3):
        bits=15<<(4*k)
        hits=np.bitwise_count((target&out)&bits).sum()
        union=np.bitwise_count((target|out)&bits).sum()
        values.append(float(hits/max(1,union)))
    return min(values),float(np.mean(values))


def solve(n,subjects,seeds,output,breadth,random_seed):
    rng=np.random.default_rng(random_seed)
    area=orbits(n)
    pools=target_pools(subjects,n,seeds)
    # Precompute the effect of shifts of each target independently. The geometry
    # lookup can then score a new triplet without voxel enumeration.
    variants = []
    for pool in pools:
        entries=[]
        for path,fit,mask in pool:
            for dy,dx in product(range(-6,7,3),repeat=2):
                placed=shifted(mask,dy,dx)
                if placed.sum()!=mask.sum():
                    continue
                packed=(placed.ravel()[area]*np.array([1,2,4,8],dtype=np.uint16)).sum(axis=1,dtype=np.uint16)
                entries.append((path,fit,(dy,dx),placed,packed))
        variants.append(entries)
    pair_tables = {turns:lookup(*turns, (1,1,1), 1.12) for turns in product((-1,1),repeat=2)}
    print([len(a) for a in variants], "placement variants; testing",breadth,"triplets",flush=True)
    best_samples=[]
    streams = 0
    for draw in range(breadth):
        triplet=[pool[int(rng.integers(len(pool)))] for pool in variants]
        bits=triplet[0][4]|(triplet[1][4]<<4)|(triplet[2][4]<<8)
        for turns,(pred,_) in pair_tables.items():
            output_bits=pred[bits]
            score=evaluate(bits,output_bits)
            entry=(score,streams,turns,triplet)
            streams += 1
            if len(best_samples)<150:
                heapq.heappush(best_samples,entry)
            elif score>best_samples[0][0]:
                heapq.heapreplace(best_samples,entry)
        if (draw+1)%10000==0:
            if best_samples:
                print(draw+1,"best",max(c[0] for c in best_samples),flush=True)
    leaders=heapq.nlargest(60,best_samples)
    final=[]
    memo={}
    for (initial,_,turns,triplet) in leaders:
        masks=np.stack([c[3] for c in triplet])
        target=pack(masks,area)
        score=(-1.0,-1.0)
        best=None
        for weights in ((1,1,1),(1,2,1),(1,1,2),(2,1,1),(1,1.4,1.7),(1.4,1.7,1)):
            for cost in (.70,.86,1,1.3,1.65,2.2):
                key=(*turns,weights,cost)
                if key not in memo:
                    memo[key]=lookup(*turns,weights,cost)
                pred,forms=memo[key]
                values=evaluate(target,pred[target])
                if best is None or values>score:
                    score=values
                    best=(*key,forms[target])
        final.append((score,triplet,masks,best))
    score,triplet,masks,best=max(final,key=lambda v:v[0])
    forward,rear,weights,cost,codes=best
    bits=np.array([1,2,4,8],dtype=np.uint16)
    parts=np.zeros((3,n*n),dtype=bool)
    for k,part in enumerate(parts):
        part[area]=(((codes>>(4*k))[:,None]&bits[None])!=0)
    # The center pixel is invariant under all turns.
    if masks[:,n//2,n//2].sum()>=2:
        parts[1,n*n//2]=True
    body=relief_geometry(parts.reshape(3,n,n),n)
    moves=[(1,-1,forward),(1,1,rear)]
    shadows=np.stack([project(v,n) for v in poses(body,n,moves)])
    depth,audit=depth_audit(body,n)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,points=body,targets=masks,shadows=shadows,depth_shadows=depth)
    labels=[c[0].stem for c in triplet]
    desc=dict(n=n, moves=moves,checkpoints=[0,1,2],subjects=subjects,labels=labels,
              observed_iou=metrics(shadows,masks).tolist(),iou=metrics(shadows,masks).tolist(),
              fit=[c[1] for c in triplet],shifts=[c[2] for c in triplet],orbit_parameters=[weights,cost],
              tried_triplets=breadth,tried_assignments=breadth*4,depth_states=audit,
              source_paths=[str(c[0].relative_to(OUT)) for c in triplet])
    output.with_suffix(".json").write_text(json.dumps(desc,indent=2),encoding="utf-8")
    contact_sheet(masks,shadows,n,labels,output.with_name(output.stem+"-targets.png"),subjects)
    print(json.dumps(desc),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--subjects",nargs=3,default=["umbrella","mushroom","jellyfish"])
    parser.add_argument("--grid",type=int,default=51)
    parser.add_argument("--draws",type=int,default=65000)
    parser.add_argument("--seed",type=int,default=9135)
    parser.add_argument("--seeds",type=int,nargs="*",default=[])
    args=parser.parse_args()
    solve(args.grid,args.subjects,args.seeds,args.output,args.draws,args.seed)
