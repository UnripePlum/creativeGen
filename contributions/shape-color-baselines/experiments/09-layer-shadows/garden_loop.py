"""Select a short closed sequence that emphasizes visible color shifts."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from garden_palette import calculate, paths


def choose(model,pigments,out,samples,beats,seed):
    raw = json.loads(pigments.read_bytes())
    colors = np.array([part['optical_absorption'] for part in raw['materials']])/2.2
    strips,_ = paths(model,(.62,.52))
    states = np.array(list(product(range(4),repeat=3)))
    field = np.stack([np.stack([strips[j,a,::2,::2] for j,a in enumerate(q)],axis=-1) for q in states])
    projected = calculate(field,colors)
    steps = np.array([a for a in product((-1,0,1),repeat=3) if 1<=sum(abs(t) for t in a)<=2])
    edges = np.stack([np.ravel_multi_index(((p[None]+steps)%4).T,(4,4,4)) for p in states])
    appearance = np.max(np.abs(projected[:,None]-projected[edges]),axis=-1)
    changed = (appearance>=18/201).sum(axis=(2,3))
    size = np.maximum((field.sum(axis=-1)>.04).sum(axis=(1,2)),1)
    distance = 0.60*changed/np.maximum(size[:,None],size[edges])+.40*appearance.mean(axis=(2,3))*7.0
    fallback = None
    rotations = np.abs(steps).sum(axis=1)
    rng = np.random.default_rng(seed)
    accepted = 0
    for _ in range(samples):
        state = 0
        todo = []
        visits = {0}
        current = []
        for step in range(beats):
            neighbors = edges[state]
            if step == beats-1:
                choices = np.flatnonzero(neighbors==0)
            else:
                choices = np.flatnonzero(~np.isin(neighbors,list(visits)))
                if step == 0:
                    choices = choices[(steps[choices,0]!=0)&(rotations[choices]==1)]
                if step == 1:
                    choices = choices[(steps[choices,2]!=0)&(rotations[choices]==1)]
                if step == beats-2:
                    choices = choices[(edges[neighbors[choices]]==0).any(axis=1)]
            if not len(choices):
                break
            rank = distance[state,choices]+rng.gumbel(0,.19,len(choices))
            selected = choices[rank.argmax()]
            current.append((state,selected))
            todo.append(steps[selected])
            state = neighbors[selected]
            visits.add(state)
        if len(todo)!=beats or state!=0:
            continue
        movement = np.abs(np.stack(todo)).sum(axis=0)
        if (movement<2).any() or not 2<=np.count_nonzero(np.abs(todo).sum(axis=1)==2)<=beats-3:
            continue
        accepted += 1
        pair = tuple(np.array(current).T)
        contrast = distance[pair]
        value = .50*contrast.mean()+.32*contrast.min()-.018*np.abs(movement-movement.mean()).sum()
        if fallback is None or value>fallback[0]:
            fallback = value,todo,current,movement
    if fallback is None:
        raise RuntimeError('No closed loop met the criteria')
    value,todo,current,movement = fallback
    sequence = np.vstack((np.zeros(3,dtype=int),np.cumsum(todo,axis=0)))
    scored = changed[tuple(np.array(current).T)].tolist()
    report = dict(cumulative_quarters=sequence.tolist(),samples=samples,candidate_cycles=accepted,beats=beats,
                  optical_score=float(value),physical_turns_by_layer=movement.tolist(),visible_pixels_by_transition=scored,
                  positive_direction='mesh rotation about fixed positive Y',palette=raw['name'])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('pigments',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--samples',type=int,default=18000)
    parser.add_argument('--beats',type=int,default=8)
    parser.add_argument('--seed',type=int,default=9717)
    args = parser.parse_args()
    choose(args.model,args.pigments,args.out,args.samples,args.beats,args.seed)
