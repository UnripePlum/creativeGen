"""Create three connected sculptures with independent turns and an open common axis."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

from point_fit import map_points, spot
from search import depth_audit, lattice, metrics, poses, project


def ray_cost(observed, targets, pairs, size, least):
    mismatch = np.zeros(size)
    for mask, aim, (ids, hits) in zip(observed, targets, pairs):
        distance = ndimage.distance_transform_edt(~mask)
        penalty = (~mask)*(1+.45*distance+1.2*~aim)
        flat = np.r_[penalty.ravel(),0.]
        terms = (hits*flat[ids]).reshape(-1,size)
        mismatch += terms.sum(axis=0)
    return (1+least*mismatch)**1.3


def neighboring_graph(cost, permitted):
    index = np.arange(cost.size).reshape(cost.shape)
    edges = []
    for axis in range(3):
        start = tuple(slice(None,-1) if d==axis else slice(None) for d in range(3))
        end = tuple(slice(1,None) if d==axis else slice(None) for d in range(3))
        active = permitted[start] & permitted[end]
        m,n = index[start][active],index[end][active]
        edges.append((m,n,(cost[start][active]+cost[end][active])*.5))
    source,destination,weights = (np.concatenate(group) for group in zip(*edges))
    return sparse.csr_matrix((weights,(source,destination)),shape=(cost.size,cost.size))


def join(seed, hub, permitted, cost, width):
    sphere = ndimage.generate_binary_structure(3,1)
    shape = seed|hub
    start = shape.copy()
    permissible = neighboring_graph(np.where(shape,.045,cost),permitted)
    hub_position = tuple(np.argwhere(hub)[0])
    while True:
        labels, count = ndimage.label(shape)
        if count == 1:
            return shape, int((shape&~start).sum())
        origin = labels==labels[hub_position]
        sources = np.flatnonzero(origin)
        destinations = np.flatnonzero(shape&~origin)
        distances, predecessors, _ = dijkstra(permissible,directed=False,indices=sources,
                                               min_only=True,return_predecessors=True)
        index = destinations[np.argmin(distances[destinations])]
        if not np.isfinite(distances[index]):
            raise RuntimeError('A material island could not reach the shaft.')
        trace = np.zeros(shape.size,dtype=bool)
        while not origin.ravel()[index]:
            trace[index] = True
            index = predecessors[index]
        trace = trace.reshape(shape.shape)
        if width:
            ribs = ndimage.binary_dilation(trace,structure=sphere,iterations=width)
            trace |= ribs & permitted & (cost <= (3.5 + np.max(cost[trace])))
        shape |= trace


def build(model,out,limits):
    metadata = json.loads(model.with_suffix('.json').read_bytes())
    n = metadata['n']
    w = n//3
    states = metadata['checkpoints']
    moves = metadata['moves']
    if any(axis != 1 for axis,_,_ in moves):
        raise ValueError('One separate part per slab requires turns around the common depth axis.')
    tilt = tuple(metadata.get('fit_tilt',(0.,0.)))
    with np.load(model) as data:
        original,targets = data['points'], data['targets']
        observed = data['directional_shadows' if 'directional_shadows' in data else 'shadows']
    full = lattice(n)
    route = poses(full,n,moves)
    pairs = [map_points(route[i],n,0.,'box',tilt) for i in states]
    derived = np.zeros((n,n,n),dtype=bool)
    derived[tuple((original+n//2).T)] = True
    xx,yy,zz = full.T.reshape(3,n,n,n)
    distance = np.hypot(xx,zz)
    allowed = distance>=1.70
    ring = (distance<=3.45)&allowed
    center_y = np.abs((yy+w//2) % w-w//2)
    ring &= center_y<=2
    results = []
    out.mkdir(parents=True,exist_ok=True)
    combinations = (
        ('shortest', limits[0], 0., 0),
        ('narrow', limits[0], 3., 0),
        ('thick', limits[0], 3., 1),
        ('clean', limits[1], 6., 1),
        ('compact', limits[2], 6., 1),
    )
    for name, minimum, importance, width in combinations:
        weighted = ray_cost(observed,targets,pairs,len(full),importance).reshape(n,n,n)
        body = np.zeros_like(derived)
        changes = []
        for i in range(3):
            selection = np.s_[:,i*w:(i+1)*w,:]
            old = derived[selection]&allowed[selection]
            labels, previous = ndimage.label(old)
            count = np.bincount(labels.ravel())
            active = (labels!=0)&(count[labels]>=minimum)
            raw, bridges = join(active,ring[selection],allowed[selection],weighted[selection],width)
            body[selection] = raw
            changes.append(dict(original_pieces=previous,candidates=int(ndimage.label(active)[1]),
                                new_piece_count=int(ndimage.label(raw)[1]),added_ribs=bridges,
                                omitted_original=int((old&~raw).sum())))
        adjusted = full[body.ravel()]
        view = spot(n,pairs,body.ravel())
        poses_ = poses(adjusted,n,moves)
        shadows = np.stack([project(poses_[i],n) for i in states])
        depth, audit = depth_audit(adjusted,n)
        ious = metrics(view,targets).tolist()
        report = dict(name=name,parts=changes,shaft_radius_grid_units=1.7,voxels=len(adjusted),
                      tilt=tilt,weight=importance,bridge_width=width,minimum_component=minimum,
                      ray_spill=(view&~observed).sum(axis=(1,2)).tolist(),optical_iou=ious,
                      baseline_iou=metrics(observed,targets).tolist(),depth_states=audit)
        description = dict(metadata,volumetric_slabs=report,directional_iou=ious,depth_states=audit)
        translucent = body&~derived
        np.savez_compressed(out/f'{name}.npz',points=adjusted,targets=targets,shadows=shadows,
                            directional_shadows=view,depth_shadows=depth,
                            core_points=full[(body&derived).ravel()],scaffold_points=full[translucent.ravel()])
        (out/f'{name}.json').write_text(json.dumps(description,indent=2),encoding='utf-8')
        results.append(report)
        print(json.dumps(report),flush=True)
    (out/'comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--min-size',nargs=3,type=int,default=(10,26,66))
    args = parser.parse_args()
    build(args.model,args.out,args.min_size)
