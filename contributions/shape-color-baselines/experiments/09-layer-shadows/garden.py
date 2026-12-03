"""Choose generated botanical cutouts for a 64-state colored light sculpture."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from depth_search import relief_geometry
from search import depth_audit, poses, project
from sequence_search import shifted


def stencil(path,n,fit,simplify=0.,window=False):
    with Image.open(path) as src:
        gray = np.asarray(src.convert("L").resize((320,320),Image.Resampling.LANCZOS))
    rim = np.concatenate((gray[3],gray[-4],gray[:,3],gray[:,-4]))
    if np.median(rim)<108:
        gray = 255-gray
    paper = np.quantile(gray,.84)
    solid = ndimage.binary_closing(gray<max(54,.66*paper),iterations=2)
    rr,cc = np.ogrid[-159.5:160.5,-159.5:160.5]
    framing = rr**2+cc**2<=151**2
    shape = None
    for pixels,ignore_edges in ((solid,True),(solid&framing,False)):
        marks,count = ndimage.label(pixels,np.ones((3,3),dtype=bool))
        if not count:
            continue
        sizes = np.bincount(marks.ravel())
        sizes[0] = 0
        if ignore_edges:
            touching = np.unique(np.concatenate((marks[3],marks[-4],marks[:,3],marks[:,-4])))
            sizes[touching] = 0
        candidate = (sizes>=max(65,.030*sizes.max()))[marks]
        if .039<candidate.mean()<.61:
            shape = candidate
            break
    if shape is None:
        return None
    art = Image.fromarray(shape)
    art = art.crop(art.getbbox())
    width,height = (max(1,round(d*fit*n/max(art.size))) for d in art.size)
    resized = art.convert("L").resize((width,height),Image.Resampling.LANCZOS)
    crop = np.asarray(resized)>127
    if simplify:
        field = ndimage.gaussian_filter(np.asarray(resized,dtype=np.float32)/255,simplify*n/69)
        crop = field>=.43
        retained = ndimage.binary_opening(crop,ndimage.generate_binary_structure(2,1))
        if np.count_nonzero(retained)>=.62*np.count_nonzero(crop):
            crop = ndimage.binary_dilation(retained)&crop
    if np.count_nonzero(crop)<.035*n*n:
        return None
    grid = np.zeros((n,n),dtype=bool)
    y,x = (n-height)//2,(n-width)//2
    grid[y:y+height,x:x+width] = crop
    if window:
        coords = (np.indices((n,n))-n//2)/n
        radius = np.sqrt((coords**2).sum(axis=0))
        if path.stem.startswith("rings-"):
            grid &= (radius>.24)&(radius<.47)
        else:
            grid &= radius<.376
        if grid.sum()<.035*n*n:
            return None
    return grid


def sources(root,subjects,n,simplify,window):
    pools,lookup = [],{}
    for subject in subjects:
        choices = []
        for path in sorted(root.glob(subject+"-*.png")):
            for fit in (.68,.79,.90):
                source = stencil(path,n,fit,simplify,window)
                if source is None:
                    continue
                offsets = ((0,0),) if window and subject=="rings" else ((0,0),(-3,0),(3,0),(0,-3),(0,3))
                for dy,dx in offsets:
                    positioned = shifted(source,dy,dx)
                    if positioned.sum()!=source.sum():
                        continue
                    k = path.name,fit,dy,dx
                    turns = np.stack([np.rot90(positioned,i).ravel() for i in range(4)])
                    lookup[k] = turns
                    choices.append(k)
        if not choices:
            raise ValueError(f"No eligible cutout for {subject}")
        pools.append(choices)
    return pools,lookup


def rank(first,second,third,n,simplify,require_motion=0.):
    """Measure balance, overlap and changing color structure across 16 relative states."""
    b = len(first)
    codes = (first[:,:,None].astype(np.uint8) | (second[:,0,None,None].astype(np.uint8)<<1) |
             (third[:,None].astype(np.uint8)<<2)).reshape(b,16,-1)
    size = n*n
    prefix = np.arange(b*16,dtype=np.int32).reshape(b,16,1)*8
    populations = np.bincount((codes+prefix).ravel(),minlength=b*16*8).reshape(b,16,8)
    present = size-populations[...,0]
    areas = present/size
    ratios = populations[...,1:]/np.maximum(1,present[...,None])
    entropy = (-ratios*np.log(ratios.clip(1e-5,1))).sum(axis=-1)/np.log(7)
    overlap = 1-ratios[...,[0,1,3]].sum(axis=-1)
    private = ratios[...,[0,1,3]].min(axis=-1)
    xy = (np.indices((n,n)).reshape(2,-1)-n//2)/n
    radius = np.sqrt((xy**2).sum(axis=0))
    framing = (codes!=0).astype(np.float32)@xy.T
    centered = np.linalg.norm(framing/np.maximum(1,present[...,None]),axis=-1)
    hue_edge = (codes!=0)@radius/present.clip(1)
    mosaic = codes.reshape(b,16,n,n)
    switches = ((mosaic[:,:,1:]!=mosaic[:,:,:-1]).sum(axis=(2,3))+
                (mosaic[:,:,:,1:]!=mosaic[:,:,:,:-1]).sum(axis=(2,3)))
    edge_density = switches/np.maximum(1,present)
    shift_pixels = np.stack([np.count_nonzero(mask[:,0]!=mask[:,1],axis=1) for mask in (first,second,third)],axis=1)
    minimum_motion = shift_pixels.min(axis=1)/np.maximum(1,present.max(axis=1))
    # High entropy requires actual mixed colors. Positive and negative space
    # constraints keep the panel from collecting into a congested black blob.
    value = (.92*entropy.mean(1)+.44*entropy.min(1)+.55*(1-abs(overlap.mean(1)-.30))
             +1.05*private.min(1)-.65*np.abs(areas.mean(1)-.34)-.65*centered.max(1)
             -.31*np.abs(hue_edge.mean(1)-.24)-simplify*.095*edge_density.mean(1)
             +require_motion*minimum_motion)
    return value,entropy,overlap,private,centered,edge_density,minimum_motion


def build(raw,subjects,out,n,refined,draws,seed,simplify,window,require_motion):
    pools,forms = sources(raw,subjects,n,simplify,window)
    rng = np.random.default_rng(seed)
    winners = []
    for start in range(0,draws,80):
        count = min(80,draws-start)
        sampled = [[pool[int(i)] for i in rng.integers(len(pool),size=count)] for pool in pools]
        layers = [np.stack([forms[k] for k in candidates]) for candidates in sampled]
        score,*_ = rank(*layers,n,simplify,require_motion)
        for idx in np.argsort(score)[-12:]:
            candidate = tuple(group[idx] for group in sampled)
            winners.append((float(score[idx]),candidate))
        winners = sorted(set(winners),reverse=True)[:90]
        if (start+count)%8000==0:
            print("layouts",start+count,"best",winners[0][0],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    candidates = []
    for _,choice in winners:
        picked = []
        for filename,fit,dy,dx in choice:
            mask = stencil(raw/filename,refined,fit,simplify,window)
            if mask is None:
                break
            mask = shifted(mask,round(dy*refined/n),round(dx*refined/n))
            picked.append(mask)
        if len(picked)!=3:
            continue
        rotations = [np.stack([np.rot90(m,i).ravel() for i in range(4)])[None] for m in picked]
        score,entropy,overlap,private,centered,edges,motion = rank(*rotations,refined,simplify,require_motion)
        metrics = dict(rank=float(score[0]),entropy_min=float(entropy.min()),overlap_mean=float(overlap.mean()),
                       private_min=float(private.min()),max_center_drift=float(centered.max()),
                       mean_color_boundary_density=float(edges.mean()),worst_layer_visible_change=float(motion[0]))
        candidates.append((metrics["rank"],choice,picked,metrics))
    candidates.sort(key=lambda r:r[0],reverse=True)
    produced = []
    varied_sources = set()
    for _,choice,picked,measured in candidates:
        distinct = tuple(r[0] for r in choice)
        if distinct in varied_sources:
            continue
        varied_sources.add(distinct)
        original = relief_geometry(np.stack(picked),refined)
        moves = [(1,-1,1),(1,1,1),(1,-1,-1),(1,1,-1)]
        states = poses(original,refined,moves)
        np.testing.assert_array_equal(states[0],states[-1])
        masks = np.stack([project(p,refined) for p in states[:4]])
        stack,echo = depth_audit(original,refined)
        labels = [Path(entry[0]).stem for entry in choice]
        info = dict(n=refined,sources=choice,subjects=subjects,labels=labels,
                    moves=moves,checkpoints=[0,1,2,3],loop_state=4,depth_states=echo,
                    coarse_layouts=draws,seed=seed,simplification=simplify,window=window,
                    motion_weight=require_motion,composition=measured)
        result = out/f"garden-{len(produced)+1}"
        result.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        np.savez_compressed(result,points=original,targets=masks,shadows=masks,depth_shadows=stack)
        produced.append(info)
        if len(produced)>=10:
            break
    (out/"search.json").write_text(json.dumps(dict(eligible_layouts=[len(p) for p in pools],
                                                  winners=produced),indent=2),encoding="utf-8")
    print(json.dumps(produced[0]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--subjects",nargs=3,default=["frond","coral","petals"])
    p.add_argument("--grid",type=int,default=39)
    p.add_argument("--fine",type=int,default=69)
    p.add_argument("--draws",type=int,default=48000)
    p.add_argument("--seed",type=int,default=9919)
    p.add_argument("--simplify",type=float,default=0.)
    p.add_argument("--window",action="store_true")
    p.add_argument("--motion-weight",type=float,default=0.)
    a = p.parse_args()
    build(a.raw,a.subjects,a.out,a.grid,a.fine,a.draws,a.seed,a.simplify,a.window,a.motion_weight)
