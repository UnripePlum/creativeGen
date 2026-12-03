"""Search compositions that preserve generated motifs through every depth combination."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from depth_search import relief_geometry
from search import OUT, depth_audit, poses, project
from sequence_search import normalize, shifted, target_pools


def evaluate(parts):
    # All four common rotations are equivalent to one relative configuration.
    a,b,c = [np.stack([np.rot90(mask,i) for i in range(4)]) for mask in parts]
    front,middle,rear = a[:,None],b[0,None,None],c[None,:]
    all_views = front|middle|rear
    visibility = np.stack([(front & ~(middle|rear)).sum(axis=(2,3))/a[0].sum(),
                           (middle & ~(front|rear)).sum(axis=(2,3))/b[0].sum(),
                           (rear & ~(front|middle)).sum(axis=(2,3))/c[0].sum()])
    fill = all_views.mean(axis=(2,3))
    average = float(visibility.mean())
    worst = float(visibility.min())
    interplay = 1-abs(average-.82)/.82
    # Keep individual motifs legible while allowing deliberate overlap.
    score = .90*worst+.42*interplay+.26*min(float(fill.min())/.18,1)
    return score,worst,average


def compose(out,subjects,seeds,n,draws,seed):
    rng = np.random.default_rng(seed)
    base = target_pools(subjects,n,seeds)
    options = []
    for group in base:
        unique = sorted(set(row[0] for row in group))
        layers = []
        for path,fit in product(unique,(.39,.47,.55,.63)):
            original = normalize(path,n,fit)
            limit = n//4
            for y,x in product(range(-limit,limit+1,4),repeat=2):
                if (y*y+x*x)**.5 > n*.29:
                    continue
                trial = shifted(original,y,x)
                if original.sum()==trial.sum():
                    layers.append((path,fit,(y,x),trial))
        options.append(layers)
    selected = []
    for j in range(draws):
        chosen = [group[int(rng.integers(len(group)))] for group in options]
        parts = np.stack([row[3] for row in chosen])
        score = evaluate(parts)
        if len(selected)<24 or score>selected[-1][0]:
            selected.append((score,j,chosen,parts))
            selected.sort(key=lambda e:e[0],reverse=True)
            selected = selected[:24]
    out.mkdir(parents=True,exist_ok=True)
    summaries = []
    for i,(score,_,chosen,parts) in enumerate(selected[:5]):
        body = relief_geometry(parts,n)
        moves = [(1,-1,1),(1,1,1),(1,-1,-1),(1,1,-1)]
        states = poses(body,n,moves)
        np.testing.assert_array_equal(states[0],states[-1])
        shadows = np.stack([project(p,n) for p in states[:4]])
        projection,stats = depth_audit(body,n)
        info = dict(n=n,moves=moves,checkpoints=[0,1,2,3],loop_state=4,
                    subjects=subjects,labels=[p.stem for p,*_ in chosen],
                    source_paths=[str(p.relative_to(OUT)) for p,*_ in chosen],
                    fit=[entry[1] for entry in chosen],offsets=[entry[2] for entry in chosen],
                    unique_fraction_min=score[1],unique_fraction_mean=score[2],
                    draw_seed=seed,draws=draws,depth_states=stats)
        stem = out/f"composition-{i+1}"
        stem.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=body,targets=shadows,shadows=shadows,depth_shadows=projection,
                            input_layer_masks=parts)
        summaries.append(info)
    print(json.dumps(summaries[0]),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--subjects",nargs=3,required=True)
    parser.add_argument("--seeds",nargs="*",type=int,default=[])
    parser.add_argument("--grid",type=int,default=69)
    parser.add_argument("--draws",type=int,default=18000)
    parser.add_argument("--seed",type=int,default=9967)
    args = parser.parse_args()
    compose(args.out,args.subjects,args.seeds,args.grid,args.draws,args.seed)
