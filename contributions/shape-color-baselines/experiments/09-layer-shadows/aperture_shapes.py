"""Inverse-design three turning shutters so the unobstructed rays form images."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from connect_relief import bridge
from depth_search import relief_geometry
from orbit_search import lookup, orbits, pack
from search import OUT, contact_sheet, depth_audit, metrics, poses, project
from sequence_search import shifted, target_pools


def brightness(reference,observed,aperture,contrast=0.):
    ranks = []
    differences = []
    images = [((aperture&~reference)>>(4*k))&15 for k in range(3)]
    for k,image in enumerate(images):
        cast = ((aperture&~observed)>>(4*k))&15
        match = np.bitwise_count(image&cast).sum()/max(1,np.bitwise_count(image|cast).sum())
        ranks.append(float(match))
        if contrast:
            compete = max(np.bitwise_count(other&cast).sum()/max(1,np.bitwise_count(other|cast).sum())
                          for j,other in enumerate(images) if k!=j)
            differences.append(float(match-compete))
    return min(ranks)+contrast*min(differences or [0.]),min(ranks),sum(ranks)/len(ranks)


def join_frame(parts,rim,reference):
    count = []
    cost = 1+13*np.mean(reference,axis=0)
    fixed = []
    for plate in parts:
        seed = plate|rim
        before = seed.copy()
        while True:
            tags,num = ndimage.label(seed)
            if num==1:
                break
            axis = tags[rim][0]
            near = tags==axis
            distant = (tags>0)&~near
            path = bridge(near,distant,cost)
            seed[tuple(np.asarray(path).T)] = True
        fixed.append(seed)
        count.append(int(np.count_nonzero(seed&~before)))
    return np.stack(fixed),count


def run(out,subjects,seeds,n,draws,seed,contrast):
    region = orbits(n)
    axis = np.arange(n)-n//2
    rad = np.hypot(axis[:,None],axis[None,:])/n
    aperture = rad < .46
    perimeter = (rad>=.46)&(rad<.508)
    encoded = np.bitwise_or.reduce(pack(np.repeat(aperture[None],3,axis=0),region),axis=0)
    pools = target_pools(subjects,n,seeds,(OUT/"iris-subjects/raw",))
    proposals = []
    flags = np.array([1,2,4,8],dtype=np.uint16)
    for part in pools:
        by_subject = []
        for path,fit,mask in part:
            for dy,dx in product((-4,0,4),repeat=2):
                placed = shifted(mask,dy,dx)
                n_open = (placed&aperture).sum()
                if n_open < .047*n*n or n_open < .95*placed.sum():
                    continue
                pierced = placed&aperture
                dark = aperture&~pierced
                bits = (dark.ravel()[region]*flags).sum(axis=1,dtype=np.uint16)
                by_subject.append((path,fit,(dy,dx),pierced,bits))
        proposals.append(by_subject)
    if any(not p for p in proposals):
        raise ValueError('A source subject has no eligible placement inside the iris')
    rng = np.random.default_rng(seed)
    tables = {moves:lookup(*moves,(1.,1.,1.),.95) for moves in product((-1,1),repeat=2)}
    selected = []
    for i in range(draws):
        group = [available[int(rng.integers(len(available)))] for available in proposals]
        targets = group[0][4]|(group[1][4]<<4)|(group[2][4]<<8)
        for moves,(pred,physical) in tables.items():
            score = brightness(targets,pred[targets],encoded,contrast)
            if len(selected)<10 or score>selected[-1][0]:
                selected.append((score,group,moves,physical[targets]))
                selected.sort(key=lambda row:row[0],reverse=True)
                del selected[10:]
    _,group,(front,rear),material = selected[0]
    positive = np.stack([entry[3] for entry in group])
    negative = (aperture[None]&~positive)|perimeter[None]
    parts = np.zeros((3,n*n),dtype=bool)
    for i,slab in enumerate(parts):
        slab[region] = ((material[:,None]>>(4*i))&flags)!=0
    parts = parts.reshape(3,n,n)
    if int((~positive[:,n//2,n//2]).sum())>=2:
        parts[1,n//2,n//2] = True
    moves = [(1,-1,front),(1,1,rear)]
    connected,bridges = join_frame(parts,perimeter,positive)
    out.mkdir(parents=True,exist_ok=True)
    records = []
    for name,layer_masks in (('original',parts|perimeter),('connected',connected)):
        shape = relief_geometry(layer_masks,n)
        path = poses(shape,n,moves)
        walls = np.stack([project(p,n) for p in path])
        transmitted = aperture[None]&~walls
        states,audit = depth_audit(shape,n)
        all_lit = aperture[None]&~states
        description = dict(n=n,moves=moves,checkpoints=[0,1,2],subjects=subjects,labels=[r[0].stem for r in group],
                           source_paths=[r[0].relative_to(OUT).as_posix() for r in group],fits=[r[1] for r in group],
                           offsets=[r[2] for r in group],candidate_draws=draws*len(tables),contrast_weight=contrast,
                           iou=metrics(walls,negative).tolist(),transmitted_iou=metrics(transmitted,positive).tolist(),
                           components=[ndimage.label(a)[1] for a in layer_masks],bridge_counts=bridges if name=='connected' else None,
                           unique_transmitted_states=len({p.tobytes() for p in all_lit}),depth_states=audit)
        records.append(dict(name=name,**description))
        np.savez_compressed(out/f'{name}.npz',points=shape,targets=negative,shadows=walls,depth_shadows=states,
                            aperture=aperture,transmitted_targets=positive,layer_masks=layer_masks)
        (out/f'{name}.json').write_text(json.dumps(description,indent=2),encoding='utf-8')
        contact_sheet(positive,transmitted,n,description['labels'],out/f'{name}-light-targets.png',subjects)
    (out/'comparison.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(records),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--subjects',nargs=3,default=['bat','moon','octopus'])
    parser.add_argument('--seeds',type=int,nargs='*',default=[])
    parser.add_argument('--grid',type=int,default=57)
    parser.add_argument('--draws',type=int,default=160000)
    parser.add_argument('--seed',type=int,default=9421)
    parser.add_argument('--contrast',type=float,default=0.)
    args = parser.parse_args()
    run(args.out,args.subjects,args.seeds,args.grid,args.draws,args.seed,args.contrast)
