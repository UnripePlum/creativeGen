"""Find one static transmission filter using measured rays from all twelve poses."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from clock_cubies import SEGMENTS
from twelve_hours import HOURS


def fit(source, destination):
    with np.load(source) as data:
        source_rays,indices,counts=(data[key] for key in ("transmitted","indices","counts"))
    expected=np.asarray([[c in SEGMENTS[int(d)] for d in f"{h:02d}" for c in "abcdefg"]
                         for h in HOURS],dtype=bool)
    rays=source_rays.reshape(12,-1)
    weights=np.zeros(rays.shape[-1],dtype=np.float32)
    before,after=[],[]
    for i,subset in enumerate(np.split(indices,np.cumsum(counts)[:-1])):
        values=rays[:,subset]
        types,group,count=np.unique(values.T,axis=0,return_inverse=True,return_counts=True)
        goal=expected[:,i]
        response=types.T.astype(float)
        upper = list(zip(np.where(goal,.65-response.T,response.T-.26).T,np.zeros(12)))
        # The same physical filter remains in place for all twelve poses.
        matrices=np.vstack([row for row,_ in upper]+[-np.ones(len(count))])
        rhs=np.r_[np.zeros(12),-.07*len(subset)]
        result=linprog(-np.ones(len(count)),A_ub=matrices,b_ub=rhs,
                       bounds=list(zip(np.zeros(len(count)),count)),method="highs")
        if result.success:
            weights[subset]=(result.x/count)[group]
        else:
            weights[subset]=1.
        before.append(values.mean(axis=1))
        after.append(np.average(values,axis=1,weights=weights[subset]))
    before,after=np.asarray(before).T,np.asarray(after).T
    print("on min / off max before",before[expected].min(),before[~expected].max(),flush=True)
    print("on min / off max after",after[expected].min(),after[~expected].max(),flush=True)
    print("all poses decoded",np.all((after>.50)==expected),flush=True)
    np.savez_compressed(destination,weights=weights.reshape(source_rays.shape[1:]),
                        unfiltered=before,filtered=after)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    fit(args.source,args.output)
