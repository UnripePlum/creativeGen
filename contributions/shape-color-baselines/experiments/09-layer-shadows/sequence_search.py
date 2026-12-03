"""Search mixed-axis turning sequences and jointly fit their target silhouettes."""

import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from search import (OUT, FRONT, REAR, TOP, SIDE, configuration_checks, contact_sheet,
                    coverage, depth_audit, extract_mask, fit_exact, fit_relaxed, fit_relaxed_incremental, lattice,
                    metrics, pixel_ids, poses, project)


def normalize(path,n,fit):
    with Image.open(path) as image:
        if path.parent.name=='prepared-glyphs' or (path.parent.name in ('prepared','prepared-revised') and
                                                   path.parent.parent.name=='tides-clean'):
            mask = (np.asarray(image.convert("L"))<128).astype(np.uint8)*255
        elif path.parent.parent.name in ("metamorphosis","papercut"):
            mask = trace_outer_shape(image, path.stem.split('-')[0])
        elif path.parent.parent.name in ("clean-sea","iris-subjects"):
            try:
                mask = standard_mask(image)
            except ValueError:
                mask = trace_outer_shape(image,path.stem.split('-')[0])
        else:
            mask = standard_mask(image)
    cut = Image.fromarray(mask)
    cut = cut.crop(cut.getbbox()).convert("L")
    factor = fit*n/max(cut.size)
    width,height = (max(1,round(l*factor)) for l in cut.size)
    soft = np.asarray(cut.resize((width,height),Image.Resampling.LANCZOS))
    content = soft>=128
    both = np.zeros((n,n),bool)
    top,left = (n-height)//2,(n-width)//2
    both[top:top+height,left:left+width] = content
    connected = ndimage.binary_closing(both,ndimage.generate_binary_structure(2,1))
    return both | connected


def standard_mask(image):
    try:
        mask,_ = extract_mask(image)
        return mask
    except ValueError:
        # Some otherwise usable icons sit on a gray radial backdrop.
        gray = np.asarray(image.convert("L"))
        for threshold in (104,88,128):
            candidate = gray < threshold
            labels,count = ndimage.label(candidate,np.ones((3,3),dtype=bool))
            if count:
                sizes = np.bincount(labels.ravel())[1:]
                largest = int(np.argmax(sizes))
                if .02 <= sizes[largest]/candidate.size <= .58 and sizes[largest] >= .70*candidate.sum():
                    return labels == largest+1
        raise


def trace_outer_shape(image, subject):
    """Derive an opaque shadow target from the outer contour of a generated drawing."""
    gray = np.asarray(image.convert("L").resize((320,320),Image.Resampling.LANCZOS))
    dark = gray < 125
    if subject=="heart":
        dark = dark[38:-38,38:-38]
    stroke = ndimage.binary_closing(dark,iterations=3)
    tags,count = ndimage.label(stroke,np.ones((3,3),dtype=bool))
    if not count:
        raise ValueError("No ink contour in this drawing")
    sizes = np.bincount(tags.ravel())[1:]
    focus = tags==sizes.argmax()+1
    filled = ndimage.binary_fill_holes(focus)
    if subject=="vessel":
        holes,count = ndimage.label(filled & ~focus)
        for code,(y,x) in enumerate(ndimage.center_of_mass(filled & ~focus,holes,range(1,count+1)),1):
            if (x<.34*dark.shape[1] or x>.66*dark.shape[1]) and y<.55*dark.shape[0]:
                filled[holes==code] = False
    if not .022<=filled.mean()<=.72:
        raise ValueError("Filled outline is too small or covers the frame")
    return filled.astype(np.uint8)*255


def target_pools(subjects,n,seeds,additional=()):
    pools = []
    approved = set(seeds)
    for subject in subjects:
        group = []
        for folder in (*additional,OUT/"clean-sea"/"raw",OUT/"papercut"/"raw", OUT/"metamorphosis"/"raw", OUT/"canopies"/"raw", OUT/"maritime"/"raw",
                       OUT/"icons"/"raw", OUT/"raw"):
            for file in sorted(folder.glob(f"{subject}-*.png")):
                if approved and int(file.stem.split("-")[-1]) not in approved:
                    continue
                for fit in (.76,.88):
                    try:
                        grid = normalize(file,n,fit)
                    except ValueError:
                        break
                    if grid.sum() >= n*n*.055:
                        group.append((file,fit,grid))
        if not group:
            raise ValueError(f"No acceptable target for {subject}")
        pools.append(group)
    return pools


def routes(count,seed):
    yield (FRONT,REAR),1
    yield (FRONT,TOP),1
    yield (FRONT,REAR,TOP),1
    yield (FRONT,REAR,SIDE),1
    rng = np.random.default_rng(seed)
    choices = tuple(product(range(3),(-1,0,1),(-1,1)))
    emitted = set()
    for i in range(count):
        first = (FRONT,) if i%3==0 else (FRONT,TOP) if i%3==1 else (FRONT,TOP,SIDE)
        second = [REAR]
        for _ in range(1+i%5):
            second.append(choices[int(rng.integers(len(choices)))])
        path, midpoint = first+tuple(second),len(first)
        if (path,midpoint) not in emitted:
            emitted.add((path,midpoint))
            yield path,midpoint


def short_routes(maximum):
    """Enumerate short tours whose first two turns visibly isolate front and rear."""
    options = tuple(product(range(3),(-1,0,1),(-1,1)))
    for front,rear in product((-1,1),repeat=2):
        opening = ((1,-1,front),(1,1,rear))
        for count in range(maximum-1):
            for ending in product(options,repeat=count):
                path = opening+ending
                if any(a[:2]==b[:2] and a[2]!=b[2] for a,b in zip(path,path[1:])):
                    continue
                yield path,1


def patterns(points,n,route,midpoint):
    course = poses(points,n,route)
    all_maps = [pixel_ids(course[i],n) for i in (0,midpoint,len(route))]
    array = np.stack(all_maps,axis=1)
    unique,inverse = np.unique(array,axis=0,return_inverse=True)
    return unique.T.copy(),inverse


def rank(values,masks,targets=None,contrast=0.,edge_priority=0.):
    difference = min(np.count_nonzero(a ^ b) / max(1,np.count_nonzero(a | b))
                     for i,a in enumerate(masks) for b in masks[:i])
    if contrast or edge_priority:
        strength = []
        regions = []
        for i,(mask,own) in enumerate(zip(masks,values)):
            competing = max(np.count_nonzero(mask & target)/max(1,np.count_nonzero(mask | target))
                            for j,target in enumerate(targets) if j!=i)
            strength.append(own-competing)
            if edge_priority:
                target = targets[i]
                for strip in np.array_split(np.arange(mask.shape[1]),5):
                    expected = target[:,strip]
                    if expected.sum()>=.055*target.sum():
                        regions.append(np.count_nonzero(mask[:,strip]&expected)/expected.sum())
        regional = min(regions) if regions else 0.
        adjusted = values.min()+contrast*min(strength)+edge_priority*regional
        return (float(adjusted),float(values.min()),float(values.mean()),float(difference))
    return (float(values.min()), float(values.mean()), float(difference))


def shifted(mask, dy, dx):
    result = np.roll(mask,(dy,dx),axis=(0,1))
    if dy>0: result[:dy,:] = False
    if dy<0: result[dy:,:] = False
    if dx>0: result[:,:dx] = False
    if dx<0: result[:,dx:] = False
    return result


def align(indices, targets, n):
    """Coordinate search in wall coordinates, starting from centered goals."""
    _,covered,_ = fit_exact(indices,targets,n)
    best = rank(metrics(covered,targets),covered)
    offsets = [(0,0) for _ in targets]
    base = targets.copy()
    step = max(1,n//32)
    for sweep in (3*step,step):
        for i,mask in enumerate(base):
            dy,dx = offsets[i]
            for shift_y,shift_x in product((-sweep,0,sweep),repeat=2):
                new_y,new_x = dy+shift_y,dx+shift_x
                trial = targets.copy()
                trial[i] = shifted(mask,new_y,new_x)
                if trial[i].sum() != mask.sum():
                    continue
                _,covered,_ = fit_exact(indices,trial,n)
                score = rank(metrics(covered,trial),covered)
                if score>best:
                    best = score
                    targets = trial
                    offsets[i] = (new_y,new_x)
    return targets,offsets


class BatchedTrials:
    """Evaluate the same exact binary projection in batches on the local GPU."""

    def __init__(self, combinations, n, contrast, edge_priority=0.):
        import torch

        self.torch = torch
        self.n = n
        self.contrast = contrast
        self.edge_priority = edge_priority
        self.views = len(combinations[0][2])
        self.targets = torch.from_numpy(np.stack([r[2] for r in combinations]).reshape(-1,self.views,n*n)).cuda()

    def leaders(self, indices, batch=192, retain=12):
        torch = self.torch
        rays = torch.from_numpy(indices).cuda().long()
        results = []
        for start in range(0,len(self.targets),batch):
            place = self.targets[start:start+batch]
            allowed = place[:,0,rays[0]].clone()
            for i in range(1,self.views):
                allowed &= place[:,i,rays[i]]
            allowed = allowed.to(torch.uint8)
            output = torch.zeros((len(place),self.views,self.n*self.n),device="cuda",dtype=torch.uint8)
            output.scatter_reduce_(2,rays[None].expand(len(place),-1,-1),
                                   allowed[:,None].expand(-1,self.views,-1),reduce="amax",include_self=True)
            actual = output.bool()
            seen = (actual&place).sum(dim=2)/(actual|place).sum(dim=2).clamp_min(1)
            fitness = seen.amin(dim=1)+.0001*seen.mean(dim=1)
            if self.contrast:
                margins = []
                for i in range(self.views):
                    comparisons = [((actual[:,i]&place[:,k]).sum(dim=1)/
                                    (actual[:,i]|place[:,k]).sum(dim=1).clamp_min(1))
                                   for k in range(self.views) if k!=i]
                    margins.append(seen[:,i]-torch.stack(comparisons).amax(dim=0))
                fitness += self.contrast*torch.stack(margins).amin(dim=0)
            if self.edge_priority:
                strips = np.array_split(np.arange(self.n),5)
                actual_h = actual.reshape(len(place),self.views,self.n,self.n)
                targets_h = place.reshape_as(actual_h)
                full = place.sum(dim=2)
                values = []
                for support in strips:
                    need = targets_h[...,support]
                    total = need.sum(dim=(2,3))
                    hits = (actual_h[...,support]&need).sum(dim=(2,3))
                    roof = torch.where(total>=full*.055,hits/total.clamp_min(1),1.)
                    values.append(roof.amin(dim=1))
                fitness += self.edge_priority*torch.stack(values).amin(dim=0)
            best,j = torch.topk(fitness,min(retain,len(fitness)))
            results.extend((float(value),start+int(index)) for value,index in zip(best.cpu(),j.cpu()))
        results.sort(reverse=True)
        return [t[1] for t in results[:retain]]


def search(subjects,n,count,seed,seeds,out,final_grid,finalists,incremental,short_max=0,spill_margin=None,contrast=0.,
           cuda_search=False,edge_priority=0.,additional=()):
    configuration_checks(n)
    points = lattice(n)
    pools = target_pools(subjects,n,seeds,additional)
    combinations = []
    for group in product(*pools):
        files,fits,masks = zip(*group)
        masks = np.stack(masks)
        overlap = max(np.count_nonzero(a&b)/np.count_nonzero(a|b) for i,a in enumerate(masks) for b in masks[:i])
        if overlap <= .81:
            combinations.append((files,fits,masks))
    print(f"{len(combinations)} triples from {[len(g) for g in pools]} targets",flush=True)
    results,leaders = [],[]
    checker = BatchedTrials(combinations,n,contrast,edge_priority) if cuda_search else None
    candidates = short_routes(short_max) if short_max else routes(count,seed)
    for route_ix,(route,checkpoint) in enumerate(candidates):
        ids,_ = patterns(points,n,route,checkpoint)
        best = []
        indexes = checker.leaders(ids) if checker else range(len(combinations))
        for i in indexes:
            files,fits,targets = combinations[i]
            _,observed,_ = fit_exact(ids,targets,n)
            score = rank(metrics(observed,targets),observed,targets,contrast,edge_priority)
            best.append((score,files,fits,route,checkpoint,targets))
        best.sort(key=lambda row:row[0],reverse=True)
        results.extend(best[:5])
        leaders.append(best[0])
        if route_ix%10==0:
            print("routes",route_ix+1,"leading score",max(row[0][0] for row in leaders),flush=True)
    results.sort(key=lambda row:row[0],reverse=True)
    leaders.sort(key=lambda row:row[0],reverse=True)
    per_length = [next((entry for entry in leaders if len(entry[3])==l),None) for l in range(2,7)]
    one_click = [row for row in leaders if row[4]==1]
    chase = ([row for row in per_length if row is not None]+leaders[:finalists]
             +results[:max(4,finalists//2)]+(one_click[:max(3,finalists//4)] if incremental else []))
    seen = set()
    finals = []
    fitter = fit_relaxed_incremental if incremental else fit_relaxed
    n = final_grid
    points = lattice(n)
    for _,files,fits,route,checkpoint,_ in chase:
        key = (files,fits,route,checkpoint)
        if key in seen:
            continue
        seen.add(key)
        ids,inverse = patterns(points,n,route,checkpoint)
        targets = np.stack([normalize(file,n,fit) for file,fit in zip(files,fits)])
        targets,offsets = align(ids,targets,n)
        valid,_,allowed = fit_exact(ids,targets,n)
        legal = np.ones(ids.shape[1],dtype=bool)
        if spill_margin is not None:
            outline = np.stack([ndimage.distance_transform_edt(~mask)<=spill_margin for mask in targets])
            legal = np.take_along_axis(outline.reshape(len(outline),-1),ids,axis=1).all(axis=0)
        for budget in (0,.07,.15,.24):
            if budget==0:
                fitted = valid
            else:
                fitted = np.zeros_like(valid)
                fitted[legal] = fitter(ids[:,legal],allowed[:,legal],valid[legal].copy(),targets,n,budget)
            voxels = points[fitted[inverse]]
            covered = coverage(ids,fitted,n)
            scores = rank(metrics(covered,targets),covered,targets,contrast,edge_priority)
            finals.append((scores, dict(
                n=n, recipe="sequence-search", moves=route, checkpoints=[0,checkpoint,len(route)],
                labels=[p.stem for p in files], source_paths=[str(p.relative_to(OUT)) for p in files],
                subjects=subjects, fits=fits, offsets=offsets,budget=budget,spill_margin=spill_margin,contrast=contrast,
                edge_priority=edge_priority,
                iou=metrics(covered,targets).tolist(),
                voxels=len(voxels),rank=scores),voxels,targets,covered))
    finals.sort(key=lambda row:row[0],reverse=True)
    out.mkdir(parents=True,exist_ok=True)
    configurations = [row[1] for row in finals]
    (out/"search.json").write_text(json.dumps(dict(recipes=len(leaders),triples=len(combinations),incremental=incremental,
                                                cuda_search=cuda_search,
                                                exact_trials=len(leaders)*len(combinations),
                                                route_lengths=Counter(len(r[3]) for r in leaders),
                                                candidates=configurations),indent=2),encoding="utf-8")
    preferred = [row for row in finals if row[1]["checkpoints"][1]==1]
    for name, entry in (("best",finals[0]),("one-click",preferred[0])):
        scores,info,voxels,targets,shadows = entry
        depth,memo = depth_audit(voxels,n)
        info["depth_states"] = memo
        positions = poses(voxels,n,info["moves"])
        for expected,state in zip(shadows,info["checkpoints"]):
            np.testing.assert_array_equal(project(positions[state],n),expected)
        np.savez_compressed(out/f"{name}.npz",points=voxels,targets=targets,shadows=shadows,depth_shadows=depth)
        (out/f"{name}.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        contact_sheet(targets,shadows,n,info["labels"],out/f"{name}-targets.png",subjects)
        print(name, info["iou"], info["labels"], info["checkpoints"],info["moves"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--subjects",nargs=3,default=["boat","wave","lighthouse"])
    parser.add_argument("--grid",type=int,default=33)
    parser.add_argument("--final-grid",type=int,default=57)
    parser.add_argument("--routes",type=int,default=87)
    parser.add_argument("--seed",type=int,default=9029)
    parser.add_argument("--seeds",type=int,nargs="*",default=[])
    parser.add_argument("--finalists",type=int,default=14)
    parser.add_argument("--incremental",action="store_true")
    parser.add_argument("--short-max",type=int,choices=(2,3,4,5),default=0)
    parser.add_argument("--spill-margin",type=float)
    parser.add_argument("--contrast",type=float,default=0.)
    parser.add_argument("--cuda-search",action="store_true")
    parser.add_argument("--edge-priority",type=float,default=0.)
    parser.add_argument("--input-pool",type=Path,action="append",default=[])
    args = parser.parse_args()
    search(args.subjects,args.grid,args.routes,args.seed,args.seeds,args.out,args.final_grid,args.finalists,
           args.incremental,args.short_max,args.spill_margin,args.contrast,args.cuda_search,args.edge_priority,
           args.input_pool)
