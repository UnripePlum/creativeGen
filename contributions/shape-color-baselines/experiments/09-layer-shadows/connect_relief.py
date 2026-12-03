"""Join the pieces of each optical layer into one continuous relief."""

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from depth_search import relief_geometry
from detail_orbits import list_layers
from search import depth_audit, metrics, poses, project


NEIGHBORS = ((-1,0),(1,0),(0,-1),(0,1))


def bridge(rooted,remaining,cost):
    height,width = rooted.shape
    speed = np.full(rooted.shape,np.inf)
    speed[rooted] = 0
    choices = [(0.,int(y),int(x)) for y,x in np.argwhere(rooted)]
    heapq.heapify(choices)
    came = np.full((height,width,2),-1,dtype=np.int32)
    seen = np.zeros_like(rooted)
    while choices:
        traveled,y,x = heapq.heappop(choices)
        if seen[y,x]:
            continue
        seen[y,x] = True
        if remaining[y,x]:
            command = [(y,x)]
            while not rooted[y,x]:
                y,x = came[y,x]
                command.append((y,x))
            return command
        for dy,dx in NEIGHBORS:
            ny,nx = y+dy,x+dx
            if not (0<=ny<height and 0<=nx<width) or seen[ny,nx]:
                continue
            value = traveled+cost[ny,nx]
            if value<speed[ny,nx]:
                speed[ny,nx] = value
                came[ny,nx] = (y,x)
                heapq.heappush(choices,(value,ny,nx))
    raise RuntimeError("The detached island could not be attached within the rotor area")


def layer(mask,other,inner,outer,width,hide):
    n = mask.shape[0]
    center = n//2
    y,x = np.ogrid[-center:center+1,-center:center+1]
    radius = np.hypot(y,x)
    aperture = radius<inner
    hub = (radius<=outer)&~aperture
    original = mask & ~aperture
    seed = hub|original
    branches = np.zeros_like(mask)
    hidden = 1.-np.prod([1.-np.mean([np.rot90(part,i) for i in range(4)],axis=0) for part in other],axis=0)
    cost = 1. + .8*(radius/n)**2 + hide*(1-hidden)**2
    cost[aperture] = np.inf
    roots = np.where(hub)
    while True:
        group,_ = ndimage.label(seed)
        hubcode = group[roots[0][0],roots[1][0]]
        trunk = group==hubcode
        remains = (group>0)&~trunk
        if not remains.any():
            break
        route = bridge(trunk,remains,cost)
        path = np.zeros_like(mask)
        path[tuple(np.asarray(route).T)] = True
        if width>1:
            path = ndimage.binary_dilation(path,iterations=width-1) & ~aperture
        branches |= path&~seed
        seed |= path
    assert ndimage.label(seed)[1]==1 and not (seed&aperture).any()
    return seed,branches,int(hub.sum()),int(aperture.sum())


def compare(model,out):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    if any(turn[0]!=1 for turn in spec["moves"]):
        raise ValueError("Connected reliefs rotate only around the front-to-back axis")
    n = spec["n"]
    with np.load(model) as archive:
        base = list_layers(archive["points"],n)
        before = archive["depth_shadows"]
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    panel = Image.new('RGB',(840,206*4+30),'#1c2528')
    note = ImageDraw.Draw(panel)
    for i,(name,width,hide) in enumerate((('reference',0,0),('fine',1,11.),('balanced',2,11.),('core',2,3.))):
        if width:
            plugged = [layer(mask,[other for j,other in enumerate(base) if j!=k],1.65,4.5,width,hide)
                       for k,mask in enumerate(base)]
            assembled = np.stack([row[0] for row in plugged])
            bridge_pixels = [int(row[1].sum()) for row in plugged]
            shaft_area = plugged[0][3]
        else:
            assembled = base
            bridge_pixels = [0,0,0]
            shaft_area = 0
        body = relief_geometry(assembled,n)
        states = poses(body,n,spec['moves'])
        walls = np.stack([project(states[i],n) for i in spec['checkpoints']])
        depth,audit = depth_audit(body,n)
        record = dict(name=name,connected_parts=[ndimage.label(mask)[1] for mask in assembled],
                      new_planar_pixels=(assembled&~base).sum(axis=(1,2)).tolist(),
                      support_pixels=bridge_pixels,shaft_aperture_pixels=shaft_area,
                      depth_iou_mean=float(metrics(depth,before).mean()),depth_iou_min=float(metrics(depth,before).min()),
                      unique_depth_states=audit['unique'])
        rows.append(record)
        snapshot = dict(spec,support_web=record,depth_states=audit,iou=[1.]*len(walls))
        np.savez_compressed(out/f'{name}.npz',points=body,targets=walls,shadows=walls,depth_shadows=depth,layer_masks=assembled)
        (out/f'{name}.json').write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
        yy = 18+i*206
        note.text((14,yy),f"{name}  /  components {record['connected_parts']}",fill='#ebddc5')
        for j,shape in enumerate(assembled):
            image = np.where(shape,30,239).astype(np.uint8)
            tile = Image.fromarray(image).resize((174,174),Image.Resampling.NEAREST)
            panel.paste(tile,(15+j*269,yy+20))
    panel.save(out/'comparison.png')
    (out/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(rows),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    compare(args.model,args.out)
