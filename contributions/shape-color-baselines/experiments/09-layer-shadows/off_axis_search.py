"""Give a fixed oblique beam more leverage over two independent depth turns."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from beam_robustness import ray_pixels
from search import OUT, contact_sheet, coverage, depth_audit, fit_exact, fit_relaxed_incremental, lattice, metrics, move, poses, project
from sequence_search import BatchedTrials, align, normalize, rank, target_pools


def indices(course,n,tilt):
    lights = np.stack([ray_pixels(p,n,(*tilt,0.)) for p in course])
    valid = (lights<n*n).all(axis=0)
    unique,inverse = np.unique(lights[:,valid].T,axis=0,return_inverse=True)
    return unique.T.copy(),inverse,valid


def directional(points,n,angle):
    values = np.zeros(n*n+1,dtype=bool)
    values[ray_pixels(points,n,(*angle,0.))] = True
    return values[:-1].reshape(n,n)


def recipe_rank(observed,targets):
    values = metrics(observed,targets)
    return rank(values,observed,targets,.37,.20)


def depth_views(points,n,angle):
    views = []
    for turns in product(range(4),repeat=3):
        position = points
        for layer,amount in zip((-1,0,1),turns):
            for _ in range(amount):
                position = move(position,n,(1,layer,1))
        views.append(directional(position,n,angle))
    return np.stack(views)


def refine(pool,points,n,turns,angle):
    paths,fits,_ = pool
    course = poses(points,n,turns)[:len(paths)]
    ids,inverse,valid = indices(course,n,angle)
    targets = np.stack([normalize(path,n,fit) for path,fit in zip(paths,fits)])
    targets,offsets = align(ids,targets,n)
    initial,_,permitted = fit_exact(ids,targets,n)
    bore = np.stack([ndimage.distance_transform_edt(~m)<=1.55 for m in targets])
    legal = np.take_along_axis(bore.reshape(len(bore),-1),ids,axis=1).all(axis=0)
    best = None
    for budget in (0.,.055,.12,.19):
        if budget:
            included = np.zeros_like(initial)
            included[legal] = fit_relaxed_incremental(ids[:,legal],permitted[:,legal],initial[legal].copy(),targets,n,budget)
        else:
            included = initial
        candidate = coverage(ids,included,n)
        score = recipe_rank(candidate,targets)
        if best is None or score>best[0]:
            best = score,points[valid][included[inverse]],candidate,budget
    score,body,observed,budget = best
    settings = dict(n=n,moves=turns,checkpoints=list(range(len(paths))),fit_tilt=angle,source_paths=[path.relative_to(OUT).as_posix() for path in paths],
                    labels=[path.stem for path in paths],fits=fits,offsets=offsets,budget=budget,
                    directional_iou=metrics(observed,targets).tolist(),rank=score,voxels=len(body))
    return score,settings,body,targets,observed


def run(out,subjects,seeds,coarse,fine):
    pools = target_pools(subjects,coarse,seeds)
    choices = []
    for set_of_shapes in product(*pools):
        paths,fits,masks = zip(*set_of_shapes)
        choices.append((paths,fits,np.stack(masks)))
    result = {"straight":[],"oblique":[]}
    points = lattice(coarse)
    final_points = lattice(fine)
    routes = [((1,-1,a),(1,1,b)) for a,b in product((-1,1),repeat=2)]
    if len(subjects)==4:
        routes = [(*path,(1,-1,-path[0][2]),(1,1,-path[1][2])) for path in routes]
    beams = [(0.,0.)]+[(x,z) for x,z in product((-20.,-12.,-6.,0.,6.,12.,20.),(-14.,0.,14.)) if x or z]
    evaluator = BatchedTrials(choices,coarse,.37,.20)
    for yaw,pitch in beams:
        category = "straight" if yaw==pitch==0. else "oblique"
        for path in routes:
            ids,_,_ = indices(poses(points,coarse,path)[:len(subjects)],coarse,(yaw,pitch))
            for ix in evaluator.leaders(ids):
                targets = choices[ix][-1]
                _,beam,_ = fit_exact(ids,targets,coarse)
                score = recipe_rank(beam,targets)
                result[category].append((score,ix,path,(yaw,pitch)))
        print(yaw,pitch,max(row[0] for row in result[category]),flush=True)
    summary = dict(coarse_grid=coarse,final_grid=fine,target_triples=len(choices),
                   directions=len(beams),routes=len(routes),scoreboards={})
    out.mkdir(parents=True,exist_ok=True)
    for category,entries in result.items():
        entries.sort(reverse=True)
        # Keep one leading recipe per source trio and beam, so a single similar
        # placement cannot occupy the whole high-resolution shortlist.
        used = set()
        hunt = []
        for _,index,path,angle in entries:
            signatures = tuple(choices[index][0]),path,angle
            if signatures in used:
                continue
            used.add(signatures)
            hunt.append(refine(choices[index],final_points,fine,path,angle))
            if len(hunt)==30:
                break
        hunt.sort(key=lambda row:row[0],reverse=True)
        summary["scoreboards"][category] = [row[1] for row in hunt]
        for place,(_,settings,body,targets,cast) in enumerate(hunt[:3],1):
            journey = poses(body,fine,settings["moves"])
            seen = journey[:len(subjects)]
            np.testing.assert_array_equal(cast,np.stack([directional(p,fine,settings["fit_tilt"]) for p in seen]))
            static,readout = depth_audit(body,fine)
            alternate = depth_views(body,fine,settings["fit_tilt"])
            shadows = np.stack([project(p,fine) for p in seen])
            stem = out/f"{category}-{place}"
            settings.update(subjects=subjects,iou=metrics(shadows,targets).tolist(),depth_states=readout,
                            unique_directional_depth=len({image.tobytes() for image in alternate}))
            if len(subjects)==4:
                np.testing.assert_array_equal(journey[0],journey[-1])
                settings["loop_state"] = len(settings["moves"])
            np.savez_compressed(stem,points=body,targets=targets,shadows=shadows,depth_shadows=static,
                                directional_shadows=cast,directional_depth_shadows=alternate)
            stem.with_suffix(".json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
            contact_sheet(targets,cast,fine,settings["labels"],stem.with_suffix(".png"),subjects)
        print(category,hunt[0][1],flush=True)
    (out/"comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--subjects",nargs="+",default=["bat","moon","octopus"])
    parser.add_argument("--seeds",type=int,nargs="*",default=[])
    parser.add_argument("--grid",type=int,default=39)
    parser.add_argument("--final-grid",type=int,default=57)
    args = parser.parse_args()
    if len(args.subjects) not in (3,4):
        parser.error("Choose three names for two turns or four names for the closed loop")
    run(args.out,args.subjects,args.seeds,args.grid,args.final_grid)
