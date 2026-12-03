"""Keep useful detached material through short, scored bridges inside each cubie."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

from four_grid import CELLS, aperture, board, evaluate, lattice, locations, score, stock_for


def adjacency(slot):
    coordinates = lattice(slot)
    origins, destinations = [], []
    for axis in range(3):
        for delta in (-1,1):
            shifted = coordinates.copy()
            shifted[:,axis] += delta
            inside = (shifted[:,axis]>=0)&(shifted[:,axis]<slot)
            origins.append(np.flatnonzero(inside))
            destinations.append(np.ravel_multi_index(shifted[inside].T,(slot,)*3))
    return np.concatenate(origins),np.concatenate(destinations)


def off_body_mass(shown, goals):
    """Count target pixels detached from the main recognized figure."""
    mass = []
    for screen,target in zip(shown,goals):
        labels,count = ndimage.label(screen&target, structure=np.ones((3,3), dtype=bool))
        groups = np.bincount(labels.ravel(), minlength=count+1)[1:]
        mass.append(groups.sum()-groups.max(initial=0))
    return np.array(mass)


def bridge(study_dir, output, preserve_figures):
    report = json.loads((study_dir/"study.json").read_bytes())
    with np.load(study_dir/"cube.npz") as source:
        points,goals = source["indices"],source["goals"]
    n = report["n"]
    route = report["selected"]["route"]
    indices = lattice(n)
    ray_map = locations(indices,n,route,report["yaw"])
    targets = goals.reshape(len(goals),-1)
    aperture_mask = aperture(n)
    untrimmed = stock_for(targets,ray_map,True)
    current = np.zeros(len(indices),dtype=bool)
    current[np.ravel_multi_index(points.T,(n,)*3)] = True
    original = current.copy()
    original_iou,start = evaluate(original,ray_map,targets,aperture_mask,n,True)
    current_score = score(original_iou,original.mean(),True)
    detachment_limit = np.maximum(off_body_mass(start,goals), goals.sum(axis=(1,2))*.028)
    rng = np.random.default_rng(885)
    slot = n // CELLS
    origins,destinations = adjacency(slot)
    grid_labels = np.arange(len(indices)).reshape((n,)*3)
    details = []
    for cell in np.ndindex(CELLS,CELLS,CELLS):
        crop = tuple(slice(k*slot,(k+1)*slot) for k in cell)
        cell_indices = grid_labels[crop].ravel()
        regions,count = ndimage.label(untrimmed[cell_indices].reshape((slot,)*3))
        regions = regions.ravel()
        detached = [np.flatnonzero(regions == k) for k in range(1,count+1)
                    if not current[cell_indices[regions==k]].any()]
        for fragment in sorted(detached,key=len,reverse=True):
            occupied = np.flatnonzero(current[cell_indices])
            if current[cell_indices[fragment]].any():
                continue
            # Already dark rays can accommodate a bridge vertex with no new optical cost.
            casts = np.stack([np.bincount(row[current],minlength=n*n)>0 for row in ray_map])
            conflicts = targets&~casts
            conflicts = np.take_along_axis(conflicts,ray_map[:,cell_indices],axis=1)
            best = None
            trials = 7 if preserve_figures else 1
            for option in range(trials):
                weights = np.ones(len(goals)) if option==0 else rng.uniform(.25,2.50,len(goals))
                cost = (conflicts*weights[:,None]).sum(axis=0)+.04
                if option:
                    cost += rng.uniform(0.,.11,len(cost))
                graph = sparse.csr_matrix((cost[destinations],(origins,destinations)),shape=(slot**3,slot**3))
                distance,previous,_ = dijkstra(graph,directed=True,indices=occupied,min_only=True,
                                               return_predecessors=True)
                endpoint = int(fragment[np.argmin(distance[fragment])])
                path = []
                while endpoint >= 0 and not current[cell_indices[endpoint]]:
                    path.append(endpoint)
                    endpoint = int(previous[endpoint])
                addition = cell_indices[np.unique(np.r_[fragment,path])]
                trial = current.copy()
                trial[addition] = True
                values,casts = evaluate(trial,ray_map,targets,aperture_mask,n,True)
                merit = score(values,trial.mean(),True)
                if preserve_figures and np.any(off_body_mass(casts,goals)>detachment_limit):
                    continue
                if merit > current_score + 1e-8 and (best is None or merit>best[0]):
                    best = merit, trial, len(path)
            if best is not None:
                current_score,current,path_length = best
                details.append(dict(slot=cell,path_voxels=path_length,retained_fragment=len(fragment)))
    final,casts = evaluate(current,ray_map,targets,aperture_mask,n,True)
    for cell in np.ndindex(CELLS,CELLS,CELLS):
        crop = tuple(slice(k*slot,(k+1)*slot) for k in cell)
        assert ndimage.label(current.reshape((n,)*3)[crop])[1] == 1
    report["bridge_trial"] = dict(previous_iou=original_iou.tolist(), bridges=details,
                                  preserve_figures=preserve_figures, detached_pixels=off_body_mass(casts,goals).tolist(),
                                  restored=int(np.count_nonzero(current&untrimmed&~original)),
                                  new_nonstock=int(np.count_nonzero(current&~untrimmed)))
    report["selected"] = dict(route=route,cubies=64,score=current_score,iou=final.tolist(),voxels=int(current.sum()))
    del report["cells"]
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"cube.npz",indices=indices[current],goals=goals,casts=casts)
    board(output/"projection-study.jpg",("fish","moon","bird","fish","moon","bird"),goals,casts)
    (output/"study.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report["selected"],flush=True)
    print(report["bridge_trial"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--preserve-figures",action="store_true")
    args = parser.parse_args()
    bridge(args.study,args.output,args.preserve_figures)

