"""Use a generated camera silhouette to guide the body while keeping named shadows exact."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from garden import stencil
from organic_hull import body_stats, slot_distance
from search import coverage, depth_audit, lattice, pixel_ids, poses, project
from sequence_search import shifted


def camera_ids(points,n,azimuth=-36,elevation=8):
    a,e = np.deg2rad([azimuth,elevation])
    right = np.array([np.cos(a),-np.sin(a),0])
    toward = np.array([np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),-np.sin(e)])
    up = np.cross(right,toward)
    scale = .64
    x = np.clip(np.rint(n//2+scale*(points@right)).astype(int),0,n-1)
    y = np.clip(np.rint(n//2-scale*(points@up)).astype(int),0,n-1)
    return y*n+x


def recover(points,n,indices,theater,can_be_seen,goal,depth,relax):
    active = goal.ravel()[theater]
    recorded = coverage(indices,active,n).reshape(len(indices),-1)
    camera = np.bincount(theater[active],minlength=n*n)>0
    while True:
        need = (~np.take_along_axis(recorded,indices,axis=1)).sum(axis=0)
        if not np.any(need):
            break
        merit = need*(1/(1+relax*~camera[theater]))+.028*depth
        merit[need==0] = -1
        pick = int(merit.argmax())
        active[pick] = True
        recorded[np.arange(len(indices)),indices[:,pick]] = True
        camera[theater[pick]] = True
    unique = len(set(theater[active].tolist()))
    return points[active],camera.reshape(n,n),float(unique/max(1,len(can_be_seen)))


def fit(model,raw,out,subjects):
    baseline = json.loads(model.with_suffix(".json").read_bytes())
    n = baseline["n"]
    with np.load(model) as data:
        old,targets,shadows = data["points"],data["targets"],data["shadows"]
    full = lattice(n)
    stage = poses(full,n,baseline["moves"])
    indices = np.stack([pixel_ids(stage[i],n) for i in baseline["checkpoints"]])
    allowed = np.take_along_axis(shadows.reshape(len(shadows),-1),indices,axis=1).all(axis=0)
    available = full[allowed]
    views = indices[:,allowed]
    screen = camera_ids(available,n)
    camera_support = np.unique(screen)
    reference = np.bincount(camera_ids(old,n),minlength=n*n).reshape(n,n)>0
    depth = slot_distance(allowed.reshape((n,)*3),n).ravel()[allowed]
    best = []
    tried = 0
    for subject in subjects:
        for candidate in sorted(raw.glob(subject+"-*.png")):
            for amount in (.47,.58,.70,.84):
                goal = stencil(candidate,n,amount,.84)
                if goal is None:
                    continue
                for y,x in product((-5,0,5),repeat=2):
                    candidate_mask = shifted(goal,y,x)
                    if candidate_mask.sum()!=goal.sum():
                        continue
                    projected = coverage(views,candidate_mask.ravel()[screen],n)
                    match = [(m&reference_mask).sum()/reference_mask.sum()
                             for m,reference_mask in zip(projected,shadows)]
                    if min(match)<.57:
                        continue
                    room = np.count_nonzero(candidate_mask.ravel()[camera_support])/candidate_mask.sum()
                    overlap = np.count_nonzero(candidate_mask&reference)/np.count_nonzero(candidate_mask|reference)
                    value = min(match)+.35*room-.15*overlap
                    best.append((value,candidate,amount,(y,x),candidate_mask))
                    tried += 1
    if not best:
        raise ValueError("No source contour can preserve even 57% of the held shadows")
    best.sort(key=lambda row:row[0],reverse=True)
    alternatives = []
    for _,source,amount,offset,goal in best[:55]:
        for penalty in (.48,1.15,2.1):
            body,mask,relative = recover(available,n,views,screen,camera_support,goal,depth,penalty)
            source_iou = float((goal&mask).sum()/(goal|mask).sum())
            prior_iou = float((goal&reference).sum()/(goal|reference).sum())
            volume = body_stats(body,n)
            key = source_iou-.0008*volume["fragments_under_16"]-.16*volume["surface_per_volume"]
            details = dict(reference=source.name,prior_size=amount,offset=offset,match_with_prior=source_iou,
                           previous_match=prior_iou,penalty=penalty,camera_support_used=relative,body=volume)
            alternatives.append((key,details,body,mask,goal))
    alternatives.sort(key=lambda row:row[0],reverse=True)
    out.mkdir(parents=True,exist_ok=True)
    achieved = []
    seen = set()
    for score,details,body,observed,goal in alternatives:
        name = details["reference"]
        if name in seen:
            continue
        seen.add(name)
        moved = poses(body,n,baseline["moves"])
        actual = np.stack([project(moved[p],n) for p in baseline["checkpoints"]])
        np.testing.assert_array_equal(actual,shadows)
        depths,diversity = depth_audit(body,n)
        model = dict(baseline)
        model.update(depth_states=diversity,camera_prior=details)
        stem = out/f"camera-{len(achieved)+1}"
        stem.with_suffix(".json").write_text(json.dumps(model,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=body,targets=targets,shadows=shadows,depth_shadows=depths,
                            generated_camera_mask=goal,camera_mask=observed)
        board = Image.new("RGB",(732,270),"#152027")
        draw = ImageDraw.Draw(board)
        for i,(label,m) in enumerate((("Generated body outline",goal),("Previous body outline",reference),
                                      ("New body outline",observed))):
            image = Image.fromarray(np.where(m,29,235).astype(np.uint8)).resize((220,220),Image.Resampling.NEAREST)
            board.paste(image,(10+i*244,33))
            draw.text((10+i*244,10),label,fill="#f2e4cb")
        board.save(stem.with_suffix(".png"))
        achieved.append(details)
        if len(achieved)>=6:
            break
    result = dict(eligible=tried,base=body_stats(old,n),exact_main_wall_masks=True,shortlist=achieved)
    (out/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--subjects",nargs="+",default=["frond","feather","fan"])
    args = p.parse_args()
    fit(args.model,args.raw,args.out,args.subjects)
