"""Visit every depth configuration before returning to the initial state."""

import argparse
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from detail_orbits import list_layers
from search import poses, project


def reflected(dim):
    if dim==1:
        return [(i,) for i in range(4)]
    shorter = reflected(dim-1)
    return [(i,*q) for i in range(4) for q in (shorter if i%2==0 else reversed(shorter))]


def material_maps(parts):
    maps = []
    for state in product(range(4),repeat=3):
        masks = np.stack([np.rot90(part,-i) for part,i in zip(parts,state)])
        maps.append(np.sum(masks*np.array([1,2,4])[:,None,None],axis=0).astype(np.uint8))
    return np.stack(maps)


def path_score(path,weights,layers):
    travel = np.roll(path,-1)
    distance = weights[path,travel].sum()
    axes = layers[path,travel]
    repeats = np.count_nonzero(axes==np.roll(axes,1))
    triples = np.count_nonzero((axes==np.roll(axes,1))&(axes==np.roll(axes,2)))
    axis_use = np.bincount(axes,minlength=3)
    balance = np.abs(axis_use-len(path)/3).sum()
    return float(distance-.064*repeats-.10*triples-.17*balance)


def squares(spaces):
    shape = (4,4,4)
    found = set()
    for pos in spaces:
        for a,b in ((0,1),(0,2),(1,2)):
            east,north = np.eye(3,dtype=int)[[a,b]]
            q = np.ravel_multi_index(np.stack((pos,pos+east,pos+east+north,pos+north)).T%4,shape)
            found.add(tuple(q))
    return sorted(found)


def covers(neighbors):
    walked = set()
    cycles = []
    for root in range(64):
        if root in walked:
            continue
        path,previous,at = [],-1,root
        while at not in walked:
            walked.add(at)
            path.append(at)
            a,b = neighbors[at]
            previous,at = at, b if a==previous else a
        cycles.append(np.asarray(path))
    return cycles


def optimize_cover(paths,spaces,weights,layers,steps,seed):
    rng = np.random.default_rng(seed)
    state = np.stack((np.roll(paths,1),np.roll(paths,-1)),axis=1)[np.argsort(paths)]
    initial = path_score(paths,weights,layers)
    target = initial
    best = initial,paths.copy()
    choices = squares(spaces)
    successful = 0
    for i in range(steps):
        a,b,c,d = choices[int(rng.integers(len(choices)))]
        if (b in state[a] and d in state[c]) and (d not in state[a] and c not in state[b]):
            prev,next = [b,a,d,c],[d,c,b,a]
        elif (d in state[a] and c in state[b]) and (b not in state[a] and d not in state[c]):
            prev,next = [d,c,b,a],[b,a,d,c]
        else:
            continue
        batch = np.array([a,b,c,d])
        directions = (state[batch]==np.array(prev)[:,None]).argmax(axis=1)
        state[batch,directions] = next
        loop = covers(state)
        scores = [path_score(p,weights,layers) for p in loop]
        value = sum(scores)-.37*(len(loop)-1)
        release = .46*max(.045,1-i/steps)
        if value<target and rng.random()>=np.exp((value-target)/release):
            state[batch,directions] = prev
            continue
        target = value
        successful += 1
        if len(loop)==1 and value>best[0]:
            best = value,loop[0].copy()
    return best,successful


def random_cycles(valid,weights,layers,draws,seed):
    rng = np.random.default_rng(seed)
    connections = np.stack([np.flatnonzero(row) for row in valid])
    selected = []
    for _ in range(draws):
        path = [0]
        available = np.ones(64,dtype=bool)
        available[0] = False
        for step in range(1,64):
            adjacent = connections[path[-1]]
            neighbors = adjacent[available[adjacent]]
            if step==63:
                neighbors = neighbors[valid[neighbors,0]]
            if not len(neighbors):
                break
            degrees = available[connections[neighbors]].sum(axis=1)
            axis = layers[path[-1],neighbors]
            previous = layers[path[-2],path[-1]] if len(path)>1 else -1
            score = -degrees*.30+weights[path[-1],neighbors]*.35-(axis==previous)*.045
            rank = score+rng.gumbel(0,.105,size=len(neighbors))
            best = int(neighbors[rank.argmax()])
            available[best] = False
            path.append(best)
        if len(path)==64:
            path = np.array(path)
            selected.append((path_score(path,weights,layers),path))
    return selected


def route(parts,steps,seed):
    spaces = np.array(list(product(range(4),repeat=3)))
    shift = (spaces[:,None]-spaces[None,:])%4
    valid = (np.count_nonzero(shift,axis=-1)==1)&np.isin(shift,[0,1,3]).all(axis=-1)
    rotate_layer = shift.argmax(axis=-1)
    colors = material_maps(parts)
    area = (colors[:,None]!=colors[None,:]).sum(axis=(2,3))
    visible = ((colors[:,None]>0)|(colors[None,:]>0)).sum(axis=(2,3))
    difference = (area/visible.clip(1))*valid
    cascade = np.array(reflected(3))
    shape = (4,4,4)
    best = None
    for order in permutations(range(3)):
        for sign in product((-1,1),repeat=3):
            for offset in product(range(4),repeat=3):
                beginning = ((cascade[:,order]*sign)+offset)%4
                indices = np.ravel_multi_index(beginning.T,shape)
                score = path_score(indices,difference,rotate_layer)
                if best is None or score>best[0]:
                    best = score,indices
    starter,path = best
    trials = random_cycles(valid,difference,rotate_layer,min(1900,max(80,steps//75)),seed+1)
    lead = max([(starter,path),*trials],key=lambda q:q[0])
    (score,path),accepted = optimize_cover(lead[1],spaces,difference,rotate_layer,steps,seed)
    path = np.roll(path,-int(np.flatnonzero(path==0)[0]))
    assert len(np.unique(path))==64 and valid[path,np.roll(path,-1)].all()
    return spaces[path], dict(gray_score=starter,optimized_score=score,accepted_square_flips=accepted,
                              random_loop_candidates=len(trials),turns_per_layer=np.bincount(
                                  rotate_layer[path,np.roll(path,-1)],minlength=3).tolist(),
                              contrast_min=float(difference[path,np.roll(path,-1)].min()),
                              contrast_mean=float(difference[path,np.roll(path,-1)].mean()))


def build(model,out,steps,seed):
    meta = json.loads(model.with_suffix(".json").read_bytes())
    n = meta["n"]
    with np.load(model) as source:
        points,masks = source["points"],source["depth_shadows"]
    path,report = route(list_layers(points,n),steps,seed)
    moves = []
    for p,q in zip(path,np.roll(path,-1,axis=0)):
        layer, = np.flatnonzero(p!=q)
        sign = 1 if ((q[layer]-p[layer])%4)==1 else -1
        moves.append((1,int(layer-1),sign))
    states = poses(points,n,moves)
    np.testing.assert_array_equal(states[-1],states[0])
    seen = np.stack([project(p,n) for p in states[:-1]])
    np.testing.assert_array_equal(seen,masks[np.ravel_multi_index(path.T,(4,4,4))])
    assert len({s.tobytes() for s in seen})==64
    checkpoints = [0,8,16,24,32,40,48,56]
    out.parent.mkdir(parents=True,exist_ok=True)
    meta.update(moves=moves,checkpoints=checkpoints,loop_state=64,timing="tour",
                color_tour=dict(**report,all_poses=path.tolist(),state_count=len(seen)))
    out.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=points,targets=seen[checkpoints],shadows=seen[checkpoints],depth_shadows=masks)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=100000)
    p.add_argument("--seed",type=int,default=9950)
    a = p.parse_args()
    build(a.model,a.out,a.steps,a.seed)
