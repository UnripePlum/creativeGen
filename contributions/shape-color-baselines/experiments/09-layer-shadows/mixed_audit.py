"""Sample legal mixed-axis states and distinguish geometry duplicates from shadow duplicates."""

import argparse
from collections import Counter
from hashlib import blake2b
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from search import layer_mask, move, project


def stable_hash(array):
    return blake2b(array.tobytes(),digest_size=16).digest()


def mixed_audit(model,out,walks,length,seed):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as data:
        geometry = data["points"]
    rng = np.random.default_rng(seed)
    moves = tuple(product(range(3),(-1,0,1),(-1,1)))
    geometries = set()
    illustrations = []
    by_shadow = Counter()
    stationary_by_turn = Counter()
    stationary_cases = []
    consecutive = []
    sampled = walks*length
    selected = set(rng.choice(sampled,size=min(36,sampled),replace=False))
    for walk in range(walks):
        seen = project(geometry,n)
        state = geometry
        last = -1
        history = []
        for step in range(length):
            index = int(rng.integers(17 if last>=0 else 18))
            if last>=0:
                # Do not spend a sample on immediately undoing the last move.
                inverse = last ^ 1
                index += index>=inverse
            action = moves[index]
            history.append(action)
            previous = state
            state = move(state,n,action)
            new = project(state,n)
            changed = np.count_nonzero(new ^ seen)
            consecutive.append(changed)
            if changed==0:
                stationary_by_turn[str(action)] += 1
                if len(stationary_cases)<256:
                    active = layer_mask(previous,n,*action[:2])
                    holder = previous[~active]
                    still = project(holder,n)
                    before_only = project(previous[active],n) & ~still
                    after_only = project(state[active],n) & ~still
                    stationary_cases.append(dict(walk=walk+1,turn=step+1,actions=history.copy(),
                                                 moving_voxels=int(active.sum()),
                                                 outside_held_shadow_before=int(before_only.sum()),
                                                 outside_held_shadow_after=int(after_only.sum())))
            seen = new
            key = walk*length+step
            if key in selected:
                illustrations.append((key,seen))
            position_ids = np.ravel_multi_index((state+n//2).T,(n,)*3).astype('<u4')
            body_id = stable_hash(np.sort(position_ids))
            if body_id not in geometries:
                geometries.add(body_id)
                by_shadow[stable_hash(np.packbits(seen))] += 1
            last = index
    out.mkdir(parents=True,exist_ok=True)
    report = dict(walks=walks,turns_per_walk=length,seed=seed,sampled_moves=sampled,
                  unique_geometry_states=len(geometries),unique_shadows=len(by_shadow),
                  shadows_shared_by_multiple_geometries=sum(v>1 for v in by_shadow.values()),
                  changed_consecutive_turns=sum(v>0 for v in consecutive),
                  static_turns_by_action=dict(stationary_by_turn),
                  changed_pixels_percentiles=np.percentile(consecutive,[0,5,25,50,75,95,100]).tolist())
    (out/"mixed-axes.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (out/"static-turns.json").write_text(json.dumps(stationary_cases,indent=2),encoding="utf-8")
    width = 143
    cols = 6
    panel = Image.new("RGB",(cols*width, ((len(illustrations)+cols-1)//cols)*width),"#1a2126")
    draw = ImageDraw.Draw(panel)
    for i,(index,seen) in enumerate(illustrations):
        x,y = (i%cols)*width,(i//cols)*width
        image = Image.fromarray(np.where(seen,35,220).astype(np.uint8)).resize((116,116),Image.Resampling.NEAREST)
        panel.paste(image,(x+13,y+8))
        draw.text((x+13,y+125),f"Walk {index//length+1} / turn {index%length+1}",fill="#e2d6c1")
    panel.save(out/"sampled-shadows.png")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--walks",type=int,default=300)
    parser.add_argument("--turns",type=int,default=90)
    parser.add_argument("--seed",type=int,default=9517)
    args = parser.parse_args()
    mixed_audit(args.model,args.out,args.walks,args.turns,args.seed)
