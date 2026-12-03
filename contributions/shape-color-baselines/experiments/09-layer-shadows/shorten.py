"""Search for shorter layer-turn paths with exactly the same endpoint permutation."""

import argparse
from collections import deque
from itertools import product
import json
from pathlib import Path

import numpy as np

from search import lattice, move, poses

ACTIONS=tuple(product(range(3),(-1,0,1),(-1,1)))


def invert(route):
    return tuple((axis,layer,-turn) for axis,layer,turn in reversed(route))


def signature_points():
    centers=np.array(list(product((-3,0,3),repeat=3)),dtype=np.int16)
    return (centers[:,None,:]+[[0,0,0],[1,0,0],[0,1,0]]).reshape(-1,3).astype(np.int8)


def neighborhood(start,depth):
    found={start.tobytes():()}
    queue=deque([(start,())])
    while queue:
        node,chain=queue.popleft()
        if len(chain)==depth:
            continue
        for command in ACTIONS:
            if chain and invert(chain[-1:])==(command,):
                continue
            next_node=move(node,9,command)
            key=next_node.tobytes()
            if key not in found:
                found[key]=chain+(command,)
                queue.append((next_node,found[key]))
    return found


def compact(route):
    if len(route)<2:
        return route
    original=signature_points()
    end=poses(original,9,route)[-1]
    depth=min(3,(len(route)-1+1)//2)
    left,right=neighborhood(original,depth),neighborhood(end,depth)
    common=left.keys()&right.keys()
    alternatives=[left[key]+invert(right[key]) for key in common]
    return min([route,*alternatives],key=lambda p:(len(p),p))


def shorten(path,out):
    spec=json.loads(path.with_suffix(".json").read_bytes())
    pieces=[]
    anchors=spec["checkpoints"]
    old_moves=tuple(tuple(m) for m in spec["moves"])
    new_checkpoints=[0]
    all_points=lattice(9)
    for a,b in zip(anchors,anchors[1:]):
        section=old_moves[a:b]
        shortened=compact(section)
        np.testing.assert_array_equal(poses(all_points,9,section)[-1],poses(all_points,9,shortened)[-1])
        pieces.extend(shortened)
        new_checkpoints.append(len(pieces))
        print(a,b,len(section),"->",len(shortened),flush=True)
    pieces.extend(old_moves[anchors[-1]:])
    with np.load(path) as data:
        payload={name:data[name] for name in data.files}
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**payload)
    spec.update(moves=pieces, checkpoints=new_checkpoints, original_moves=old_moves)
    out.with_suffix(".json").write_text(json.dumps(spec,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    shorten(args.model,args.out)
