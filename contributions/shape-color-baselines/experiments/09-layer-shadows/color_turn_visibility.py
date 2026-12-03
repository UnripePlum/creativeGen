"""Balance the readability of a colored shadow against visibility of each depth turn."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from search import pixel_ids


def layered_length(points,n):
    slots=(points+n//2)//(n//3)
    _,slotids = np.unique(slots,axis=0,return_inverse=True)
    centers = np.unique(slots,axis=0)
    count = len(centers)
    home = pixel_ids(points,n)
    depth = np.zeros((3,n,n,count),dtype=np.float32)
    for j,slot in enumerate(centers):
        depth[slot[1],:,:,j] = np.bincount(home[slotids==j],minlength=n*n).reshape(n,n)
    layers = np.stack([np.rot90(depth,k,axes=(1,2)) for k in (0,-1,-2,-3)])
    states = list(product(range(4),repeat=3))
    routes = []
    for start,angles in enumerate(states):
        for layer in range(3):
            target=list(angles)
            target[layer]=(target[layer]+1)%4
            routes.append((start,states.index(tuple(target)),layer))
    paths = np.stack([layers[list(angles),np.arange(3)].sum(axis=0) for angles in states])
    return (centers-1)*(n//3),paths/(2.2*n),np.array(routes)


def evaluate(rays,coefficients,edges):
    exposure = np.exp(-rays@coefficients)
    before,after,axis = edges.T
    difference = np.abs(exposure[before]-exposure[after]).max(axis=-1)
    altered = np.count_nonzero(difference>=.075,axis=(1,2))
    shadow = (rays.sum(axis=-1)>0)
    lower = exposure.mean(axis=-1)[shadow]
    stats = dict(minimum_changed_samples=[int(altered[axis==i].min()) for i in range(3)],
                 average_changes=float(altered.mean()),lower_tail=float(np.percentile(altered,2)),
                 median_transmitted_brightness=float(np.median(lower)),
                 bright_shadow_fraction=float(np.mean(lower>.82)))
    fluorescence = np.ptp(exposure,axis=-1)[shadow]
    sat = float(np.median(fluorescence))
    stats['median_channel_separation']=sat
    rank = altered.min() + .19*stats['lower_tail'] - 105.*abs(stats['median_transmitted_brightness']-.44)
    rank -= 45*max(0,sat-.34)
    return float(rank),stats,exposure


def save_graphic(color,edges,out):
    board=Image.new('RGB',(916,228*len(edges)),'#1c2631')
    note=ImageDraw.Draw(board)
    for i,(left,right,layer) in enumerate(edges):
        note.text((11,15+i*228),f'{("Front","Middle","Rear")[layer]} · {left:02d} to {right:02d}',
                  fill='#f1d6a2')
        for j,pose in enumerate((left,right)):
            tile=np.rint(235*color[pose]).clip(0,255).astype(np.uint8)
            icon=Image.fromarray(tile).resize((199,199),Image.Resampling.NEAREST)
            board.paste(icon,(242+j*331,i*228+14))
    board.save(out,quality=91)


def run(model,out,trials,seed):
    info=json.loads(model.with_suffix('.json').read_bytes())
    n=info['n']
    with np.load(model) as data:
        source=data['points']
    slots,counts,edges = layered_length(source,n)
    groups=slots[:,1]//(n//3)+1
    reference = np.array([[58,24,15],[24,46,69],[34,17,56]],dtype=np.float32)
    candidates = [('three base tints',reference[groups]),('neutral glass',np.full((len(slots),3),39.,dtype=np.float32))]
    rng = np.random.default_rng(seed)
    for index in range(trials):
        scale = rng.uniform(.62,1.65)
        scheme = reference[groups]*scale* rng.uniform(.68,1.35,(len(slots),3))
        scheme += rng.uniform(0,9.,(len(slots),3))
        candidates.append((f'variant-{index+1}',scheme.astype(np.float32)))
    outcomes=[]
    keep=[]
    for index,(name,pigments) in enumerate(candidates):
        rank,measure,transmission=evaluate(counts,pigments,edges)
        entry=dict(name=name,rank=rank,**measure)
        outcomes.append(entry)
        if index<2:
            keep.append((entry,pigments,transmission))
        if index==2 or (index>2 and rank>keep[-1][0]['rank']):
            keep=[*keep[:2],(entry,pigments,transmission)]
    out.mkdir(parents=True,exist_ok=True)
    labeled=('base','achromatic','calibrated')
    for label,(record,coefficient,transmission) in zip(labeled,keep):
        material=dict(measure=record,materials=[dict(slot=slot.tolist(),optical_absorption=color.tolist())
                                               for slot,color in zip(slots,coefficient)])
        (out/f'{label}.json').write_text(json.dumps(material,indent=2),encoding='utf-8')
        rear = edges[edges[:,2]==2]
        contrast = np.abs(transmission[rear[:,0]]-transmission[rear[:,1]]).max(axis=-1)
        weakest=np.argsort((contrast>.075).sum(axis=(1,2)))[:3]
        save_graphic(transmission,rear[weakest],out/f'{label}-quiet-turns.jpg')
    summary=dict(aligned_voxel_ray_lengths=True,palette_draws=trials,seed=seed,representatives=[row[0] for row in keep],
                 candidates=outcomes)
    (out/'color-search.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary['representatives']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--trials',type=int,default=240)
    p.add_argument('--seed',type=int,default=16351)
    args=p.parse_args()
    run(args.model,args.out,args.trials,args.seed)
