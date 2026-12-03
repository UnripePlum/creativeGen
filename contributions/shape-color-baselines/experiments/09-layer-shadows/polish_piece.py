"""Locate a distracting sculpture fragment, then move its optical work elsewhere."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from continuous import volume_surface
from refine_parts import label_parts
from render import e04, load_model, transform
from search import coverage, depth_audit, lattice, layer_mask, metrics, pixel_ids, poses, rotate


def inspect(model,framing,out,pose=0,smooth=.78):
    config,stage,cells,_,_ = load_model(model,.095,(1280,720),1,smooth,'gallery',signed=True,
                                   tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=framing)
    stage.prepare_satin()
    n = config['n']
    plan=config['moves'][:pose]
    if not 0<=pose<=len(config['moves']):
        raise ValueError('The requested pose must be a held quarter-turn state.')

    def posed(faces,normals,slots):
        for axis,layer,sign in plan:
            moving=layer_mask(slots,n,axis,layer)
            angle=sign*np.pi/2
            faces,normals=transform(faces,normals,moving,axis,angle)
            slots[moving]=np.rint(rotate(slots[moving],axis,angle)).astype(slots.dtype)
        return faces,normals

    plain = stage.render(*posed(stage.faces,stage.normal,cells))
    with np.load(model) as data:
        parts = label_parts(data['points'],n)
    show = np.asarray(plain).copy()
    meshes,indices = [],[]
    for i,(points,_) in enumerate(parts):
        raw,direction,_,slot=volume_surface(points,n,.095,smooth,protect_thin=True)
        mesh,_=posed(raw,direction,slot)
        meshes.append(mesh)
        indices.extend([i]*len(mesh))
    mesh = np.concatenate(meshes)
    projected = stage.view_coordinates(mesh.reshape(-1,3))
    first = np.arange(len(mesh),dtype=np.int32)*4
    tris = first[:,None]+[0,1,2]
    distance,index = e04.rasterize(projected,tris,stage.width,stage.height)
    painted = (distance<stage.canvas_depth)&(index<len(tris))
    known = np.full(distance.shape,-1,dtype=np.int32)
    known[painted] = np.asarray(indices)[index[painted]]
    rng = np.random.default_rng(117834)
    colors = rng.uniform(65,255,(len(parts),3))
    show[painted] = .49*show[painted]+.51*colors[known[painted]]
    labeled = Image.fromarray(show)
    draw = ImageDraw.Draw(labeled)
    audit = []
    for i,(piece,number) in enumerate(parts):
        y,x = np.nonzero(known==i)
        record = dict(id=i+1,voxels=int(number),center=piece.mean(axis=0).tolist(),visible_area=len(x))
        if len(x):
            limits = [int(x.min()),int(y.min()),int(x.max()),int(y.max())]
            record['pixel_bounds'] = limits
            if len(x)>42:
                px,py = (int(np.median(x)),int(np.median(y)))
                draw.text((px,py),str(i+1),fill='white',stroke_width=2,stroke_fill='black')
        audit.append(record)
    out.mkdir(parents=True,exist_ok=True)
    labeled.save(out/'piece-labels.png')
    plain.save(out/'unmarked.png')
    (out/'pieces.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)


def modify(model,out,remove,attached=False):
    data = json.loads(model.with_suffix('.json').read_bytes())
    n = data['n']
    with np.load(model) as snapshot:
        base,targets,reference = (snapshot[key] for key in ('points','targets','shadows'))
    pieces = label_parts(base,n)
    removed = np.concatenate([pieces[key-1][0] for key in remove])
    grid = lattice(n)
    to_id = lambda coords: np.ravel_multi_index((coords+n//2).T,(n,)*3)
    full = np.zeros(len(grid),dtype=bool)
    full[to_id(base)] = True
    cut = np.zeros_like(full)
    cut[to_id(removed)] = True
    departure = full & ~cut
    maps = np.stack([pixel_ids(stage,n) for i,stage in enumerate(poses(grid,n,data['moves']))
                     if i in data['checkpoints']])
    out.mkdir(parents=True,exist_ok=True)
    choices = []
    distances = np.stack([ndimage.distance_transform_edt(~shape) for shape in reference])
    path_options = np.take_along_axis(distances.reshape(len(reference),-1),maps,axis=1)
    cavities = np.stack([ndimage.binary_fill_holes(view)&~view for view in reference])
    crosses_hole = np.take_along_axis(cavities.reshape(len(reference),-1),maps,axis=1).any(axis=0)
    experiments = (('omission',1.,False,0.),('compact',1.5,True,0.),
                   ('free',.0,True,0.),('far',2.5,True,0.),
                   ('one-pixel',1.5,True,1.),('outer-shell',1.5,True,1.44))
    for name,margin,replace,allowance in experiments:
        actual = departure.copy()
        excluded = ndimage.distance_transform_edt(~cut.reshape(n,n,n)).ravel()<=margin
        within = (path_options<=allowance).all(axis=0)&~excluded&~crosses_hole
        candidates = np.flatnonzero(within&~actual)
        guides = maps[:,candidates]
        named = reference.reshape((len(reference),-1))
        iteration = 0
        if replace:
            while True:
                projected = coverage(maps,actual,n).reshape(named.shape)
                needs = named&~projected
                if not needs.any():
                    break
                gain = np.take_along_axis(needs,guides,axis=1).sum(axis=0)
                if not gain.any():
                    break
                if iteration%8==0:
                    away = ndimage.distance_transform_edt(~actual.reshape(n,n,n)).ravel()[candidates]
                new_spill = (~np.take_along_axis(named|projected,guides,axis=1)).sum(axis=0)
                rank = gain - .091*away.clip(0,9) - .46*new_spill
                eligible=(gain>0)&~actual[candidates]
                if attached:
                    from maximize_edges import distance_from_parts
                    within_part=distance_from_parts(actual,n)[candidates]<=1.01
                    eligible &= within_part
                if not eligible.any():
                    break
                i = int(np.argmax(np.where(eligible,rank,-np.inf)))
                actual[candidates[i]] = True
                iteration += 1
        seen = coverage(maps,actual,n)
        pieces_out = label_parts(grid[actual],n)
        depth,verified = depth_audit(grid[actual],n)
        info = dict(removed_ids=remove,removed_voxels=int(cut.sum()),replaced_points=int((actual&~full).sum()),
                    missing_rays=(reference&~seen).sum((1,2)).tolist(),voxel_iou=metrics(seen,targets).tolist(),
                    components=len(pieces_out),margin_grid_units=margin,new_adjacent_rays=(seen&~reference).sum((1,2)).tolist(),
                    max_optical_allowance=allowance,found_exact_mask=np.array_equal(reference,seen),
                    attached_replacements_required=attached)
        desc = dict(data,removed_piece=info,depth_states=verified,voxels=int(actual.sum()),iou=info['voxel_iou'])
        np.savez_compressed(out/f'{name}.npz',points=grid[actual],targets=targets,shadows=seen,depth_shadows=depth)
        (out/f'{name}.json').write_text(json.dumps(desc,indent=2),encoding='utf-8')
        choices.append(dict(name=name,**info))
    (out/'comparison.json').write_text(json.dumps(choices,indent=2),encoding='utf-8')
    print(json.dumps(choices),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--framing',type=Path)
    operation.add_argument('--remove',nargs='+',type=int)
    parser.add_argument('--pose',type=int,default=0)
    parser.add_argument('--smooth',type=float,default=.78)
    parser.add_argument('--attached',action='store_true')
    args = parser.parse_args()
    if args.framing:
        inspect(args.model,args.framing,args.out,args.pose,args.smooth)
    else:
        modify(args.model,args.out,args.remove,args.attached)
