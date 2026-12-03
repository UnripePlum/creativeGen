"""Search four distinct shadows under an exact closed turn sequence."""

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from depth_search import relief_geometry
from detail_orbits import quality
from orbit4 import build
from orbit_search import orbits
from search import OUT, contact_sheet, depth_audit, poses, project
from sequence_search import normalize, shifted, target_pools


def word(mask,area):
    return (mask.ravel()[area]*np.array([1,2,4,8],dtype=np.uint16)).sum(axis=1,dtype=np.uint16)


def reference(groups,choices):
    return np.bitwise_or.reduce([groups[i][choices[:,i]]<<(4*i) for i in range(4)])


def rank_match(target,actual,population,contrast):
    ts = [(target >> (4*i))&15 for i in range(4)]
    ps = [(actual >> (4*i))&15 for i in range(4)]
    margin,own = [],[]
    for i,(current,observed) in enumerate(zip(ts,ps)):
        measure = lambda a,b: population[a&b].sum(1)/population[a|b].sum(1).clamp_min(1)
        true = measure(current,observed)
        own.append(true)
        if contrast:
            strongest = torch.stack([measure(competitor,observed) for j,competitor in enumerate(ts) if i!=j]).amax(0)
            margin.append(true-strongest)
    diagonal = torch.stack(own)
    clarity = torch.stack(margin).amin(0) if contrast else torch.zeros_like(diagonal[0])
    rank = diagonal.amin(0)+.30*diagonal.mean(0)+contrast*clarity
    return rank,diagonal.amin(0),clarity


def place_pool(subjects,seeds,n,area):
    groups = target_pools(subjects,n,seeds)
    variants = []
    step = max(1,n//17)
    for entries in groups:
        pool = []
        for path,fit,mask in entries:
            for x,y in product(range(-2*step,2*step+1,step),repeat=2):
                moved = shifted(mask,y,x)
                if moved.sum()==mask.sum():
                    pool.append((path,fit,(y,x),word(moved,area)))
        variants.append(pool)
    return variants


def best_choices(packed,tables,turns,keep,draws,rng,contrast):
    population = torch.tensor([i.bit_count() for i in range(16)],device="cuda",dtype=torch.int32)
    best = {turn:[] for turn in turns}
    for start in range(0,draws,1200):
        size = min(1200,draws-start)
        choices = np.column_stack([rng.integers(len(rows),size=size) for rows in packed])
        target = torch.from_numpy(reference(packed,choices).astype(np.int32)).cuda()
        for turn,lookup in tables.items():
            s,nominal,margin = rank_match(target,lookup[target],population,contrast)
            value,index = torch.topk(s,min(keep,len(s)))
            subset = choices[index.cpu().numpy()]
            best[turn].extend((float(v),tuple(int(i) for i in selection))
                              for v,selection in zip(value.cpu(),subset))
            best[turn] = sorted(set(best[turn]),reverse=True)[:keep]
        if (start+size)%24000==0:
            print("placements",start+size,"best score",max(rows[0][0] for rows in best.values()),flush=True)
    return best


def evolve(out,n,fine,subjects,seeds,draws,keep,seed,contrast,half):
    rng = np.random.default_rng(seed)
    rings = orbits(n)
    coarse = place_pool(subjects,seeds,n,rings)
    packed = [np.stack([entry[3] for entry in rows]) for rows in coarse]
    turns = list(product((-1,1,2) if half else (-1,1),repeat=2))
    devices = {}
    for turn in turns:
        values,forms = build(*turn,[1,1,1,1],1.)
        devices[turn] = torch.from_numpy(values.astype(np.int32)).cuda()
    print("placement options",[len(p) for p in coarse],"moves",turns,flush=True)
    survivors = best_choices(packed,devices,turns,keep,draws,rng,contrast)
    ring = orbits(fine)
    pop = torch.tensor([i.bit_count() for i in range(16)],device="cuda",dtype=torch.int32)

    @lru_cache(maxsize=144)
    def source(path,fit):
        return normalize(path,fine,fit)

    @lru_cache(maxsize=800)
    def place(path,fit,y,x):
        unshifted = source(path,fit)
        mask = shifted(unshifted,y,x)
        return unshifted.sum()==mask.sum(), word(mask,ring)

    final = []
    for turn in turns:
        cache = {}
        for weights,cost in (([1,1,1,1],.76),([1,1,1,1],1.0),([1,1,1,1],1.29),([1.3,1.3,1,1],.88)):
            values,forms = build(*turn,weights,cost)
            cache[tuple(weights),cost] = torch.from_numpy(values.astype(np.int32)).cuda(),forms
        for coarse_score,choice in survivors[turn]:
            preset = [coarse[i][k][:3] for i,k in enumerate(choice)]
            base = [(path,fit,round(y*fine/n),round(x*fine/n)) for path,fit,(y,x) in preset]
            if not all(place(*args)[0] for args in base):
                continue
            for option,(memo,forms) in cache.items():
                current = base.copy()
                for step in (2,1):
                    for position in range(4):
                        path,fit,y,x = current[position]
                        alternatives = [(path,fit,y+dy,x+dx) for dy,dx in product((-step,0,step),repeat=2)]
                        alternatives = [r for r in alternatives if place(*r)[0]]
                        fixed = [place(*entry)[1]<<(4*j) for j,entry in enumerate(current) if j!=position]
                        packed_v = np.stack([np.bitwise_or.reduce([*fixed,place(*r)[1]<<(4*position)])
                                             for r in alternatives]).astype(np.int32)
                        pixels = torch.from_numpy(packed_v).cuda()
                        value,low,gap = rank_match(pixels,memo[pixels],pop,contrast)
                        index = int(value.argmax())
                        current[position] = alternatives[index]
                final.append((float(value[index]),turn,current.copy(),packed_v[index],forms,option,
                              float(low[index]),float(gap[index])))
    final.sort(key=lambda row:row[0],reverse=True)
    if not final:
        raise ValueError("No shortlisted four-pose arrangement fit on the fine grid")
    winners = []
    seen_layouts = set()
    for score,turn,arrangements,bits,forms,option,low,margin in final:
        key = (turn,tuple(path.stem for path,*_ in arrangements))
        if key in seen_layouts:
            continue
        seen_layouts.add(key)
        material = forms[bits]
        walls = np.stack([shifted(normalize(path,fine,fit),y,x) for path,fit,y,x in arrangements])
        layer = np.zeros((3,fine*fine),dtype=bool)
        for i in range(3):
            layer[i,ring] = ((material[:,None]>>(4*i)) & [1,2,4,8])!=0
        layer[1,fine*fine//2] = walls[:,fine//2,fine//2].sum()>2
        body = relief_geometry(layer.reshape(3,fine,fine),fine)
        front,rear = turn
        route = [(1,-1,front),(1,1,rear),(1,-1,-front),(1,1,-rear)]
        course = poses(body,fine,route)
        np.testing.assert_array_equal(body,course[-1])
        poses_seen = np.stack([project(state,fine) for state in course[:4]])
        depth,audit = depth_audit(body,fine)
        metrics = quality(poses_seen,walls)
        labels = [p.stem for p,*_ in arrangements]
        result = dict(n=fine,moves=route,checkpoints=[0,1,2,3],loop_state=4,subjects=subjects,
                      labels=labels,**metrics,depth_states=audit,rank_score=score,search_min=low,margin=margin,
                      source_paths=[str(p.relative_to(OUT)) for p,*_ in arrangements],
                      fits=[r[1] for r in arrangements],translations=[r[2:] for r in arrangements],
                      loss_weights=option,coarse_assignments=draws*len(turns),refined_settings=len(final))
        out.mkdir(parents=True,exist_ok=True)
        stem = out/f"candidate-{len(winners)+1}"
        stem.with_suffix(".json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=body,targets=walls,shadows=poses_seen,depth_shadows=depth)
        contact_sheet(walls,poses_seen,fine,labels,stem.with_suffix(".png"),subjects)
        winners.append(result)
        print("candidate",len(winners),labels,metrics,flush=True)
        if len(winners)>=8:
            break
    (out/"search.json").write_text(json.dumps(dict(seed=seed,contrast=contrast,coarse=n,fine=fine,
                                                  winners=winners),indent=2),encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--subjects",nargs=4,default=["bud","bloom","moth","bird"])
    parser.add_argument("--seeds",nargs="*",type=int,default=[])
    parser.add_argument("--grid",type=int,default=51)
    parser.add_argument("--fine",type=int,default=69)
    parser.add_argument("--draws",type=int,default=120000)
    parser.add_argument("--keep",type=int,default=20)
    parser.add_argument("--seed",type=int,default=9914)
    parser.add_argument("--contrast",type=float,default=.43)
    parser.add_argument("--half-turn",action="store_true")
    arg = parser.parse_args()
    evolve(arg.out,arg.grid,arg.fine,arg.subjects,arg.seeds,arg.draws,arg.keep,arg.seed,arg.contrast,arg.half_turn)
