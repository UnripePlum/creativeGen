"""Test continuous shadow inference on independent triangle-rasterized sculptures."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from continuous import solid_slab_surface
from continuous_currents import (cast, draw_angles, evidence, grids, observed_rank, panel,
                                 refine, saved_model, verify)
from current_study import TILT, body_volume
from currents_inference import resize
from render import Scene, e04
from search import rotate
from train_currents import SHAPE, independent_forms
from train_layers import iou, sample


OPTICS = {'parallel': ((0., 0.), 0., 0.),
          'angled': (TILT, 0., 0.),
          'led': (TILT, 3.25, .82)}


def measured(scene, geometry, layers, motion):
    results = []
    n = scene.n
    origin_x, origin_z = scene.light_origin
    center = (np.arange(SHAPE[0])-SHAPE[0]//2)*n/SHAPE[0]
    domain = (center[:, None]+np.array([-.28, .28])*n/SHAPE[0])
    xx = ((domain-origin_x)*scene.light_step).ravel()
    yy = ((origin_z+domain)*scene.light_step).ravel()
    x, y = np.meshgrid(xx, yy)
    for pose in motion:
        faces = np.concatenate([rotate(geometry[mask].reshape(-1,3), 1, angle)
                                for mask, angle in zip(layers, pose)])
        projection = scene.light_coordinates(faces)
        if scene.source_radius:
            scene.finite_source_shadow(projection, faces)
            raw = scene.finite_shadow
            reduced = ndimage.map_coordinates(raw, np.meshgrid(center+n//2, center+n//2, indexing='ij'),
                                             order=1, mode='constant')
        else:
            depth, _ = e04.rasterize(projection, scene.tri, scene.light_size, scene.light_size)
            fine = depth<scene.optical_depth_coord(scene.wall)
            sampled = ndimage.map_coordinates(fine.astype(np.float32), [y,x], order=1, mode='constant')
            reduced = sampled.reshape(SHAPE[0], 2, SHAPE[1], 2).mean((1,3))
        results.append(reduced)
    return np.stack(results)


def library(raw, files, count, seed):
    for i, points in enumerate(independent_forms(raw, count, seed, True)):
        n = 63
        forms = resize(points, n)
        yield f'independent-{i+1:02d}', n, body_volume(forms,n), points, None
    for file in files:
        with np.load(file) as source:
            n = int(json.loads(file.with_suffix('.json').read_bytes())['n'])
            truth = resize(source['arms'], SHAPE[0]) if 'arms' in source else None
            fields = source['slab_fields'] if 'slab_fields' in source else None
            yield file.stem, n, source['points'], truth, fields


def create(raw, files, out, cases, seed, optics):
    out.mkdir(parents=True, exist_ok=True)
    order = torch.Generator().manual_seed(seed+3923)
    known, other = draw_angles(cases+len(files), 3, order, 'cpu', True)
    all_angles = torch.cat((known, other), dim=1).numpy()
    activity = {item:[] for item in optics}
    names, dimensions, forms = [], [], []
    for index,(name,n,points,truth,fields) in enumerate(library(raw,files,cases,seed)):
        faces, norm, shade, tags = solid_slab_surface(points,n,.082,.62,protect_thin=True,sampled_fields=fields)
        zones = [tags[:,1]==i*(n//3) for i in (-1,0,1)]
        if not all(zone.any() for zone in zones):
            raise ValueError(f'{name} has an empty rotational slab.')
        for lamp in optics:
            angles,distance,radius = OPTICS[lamp]
            stage = Scene(n, faces, norm, shade, (100,60), 1, 'gallery',
                          tilt=angles, point_distance=distance, source_radius=radius)
            stage.wall = 1.63*n
            stage.rows, stage.cols = np.empty(0,dtype=int), np.empty(0,dtype=int)
            arrived = measured(stage, faces, zones, all_angles[index])
            if np.min(arrived.sum((1,2)))<20:
                raise RuntimeError(f'{name} has a missing or invalid received shadow.')
            activity[lamp].append(arrived)
        names.append(name)
        dimensions.append(n)
        forms.append(truth if truth is not None else np.zeros((3,*SHAPE),dtype=bool))
        print(name, n, len(faces), flush=True)
    np.savez_compressed(out/'mesh-observations.npz', names=np.asarray(names), sizes=dimensions, truth=np.stack(forms),
                        angles=all_angles, **{key:np.stack(values) for key,values in activity.items()})
    config=dict(seed=seed,independent_cases=cases,art_scenes=[str(p) for p in files],
                masks_per_scene=all_angles.shape[1],first_observed=3,optics={key:OPTICS[key] for key in optics})
    (out/'mesh-source.json').write_text(json.dumps(config,indent=2),encoding='utf-8')


def nominal(size, tilt, distance, device):
    n = np.asarray(size)
    depth = (n//3/n)[:,None]*np.array([-1.,0.,1.])
    scale = 1/(1+depth/distance) if distance else np.ones_like(depth)
    shear = np.tan(np.deg2rad(tilt))*np.array([-1.,1.])
    shift = 2*depth[:,:,None]*scale[:,:,None]*shear
    return (torch.as_tensor(shift,dtype=torch.float32,device=device)[:,None],
            torch.as_tensor(scale,dtype=torch.float32,device=device)[:,None])


def compare(data_path, out, paths, draws, seed):
    target = torch.device('cuda')
    verify(target)
    models = {path.parent.name:saved_model(path,target)[0].eval() for path in paths}
    out.mkdir(parents=True,exist_ok=True)
    report={}
    with np.load(data_path) as data:
        names, size, truth = data['names'], data['sizes'], data['truth']
        rotations = torch.from_numpy(data['angles']).to(target)
        anchor, holdout = rotations[:,:3], rotations[:,3:]
        for lamp in (key for key in OPTICS if key in data.files):
            all_wall = torch.from_numpy(data[lamp]).to(device=target,dtype=torch.float32)
            known,later = all_wall[:,:3], all_wall[:,3:]
            tilt,distance,_ = OPTICS[lamp]
            visible = known>=.50
            unseen = later>=.50
            shifted, scaled = nominal(size, tilt, distance, target)
            check = grids(holdout, SHAPE, shifted, scaled)
            results, examples = {}, {}
            estimated = {}
            canonical = None
            for geometry in ('calibrated', 'unadjusted'):
                if geometry=='unadjusted' and lamp=='parallel':
                    continue
                of, zoom = (shifted,scaled) if geometry=='calibrated' else (None,None)
                lens = grids(anchor,SHAPE,of,zoom)
                cond,hull,counts = evidence(known,anchor,lens,of,zoom)
                dist = np.stack([ndimage.distance_transform_edt(one)
                                 for one in (hull>.5).reshape(-1,*SHAPE).cpu().numpy()])
                field = torch.as_tensor(dist,dtype=hull.dtype,device=target).reshape_as(hull)
                expected = (.66*hull+.24*field/(1+field)).clamp(0,1)
                for label, network in models.items():
                    proposals = sample(network,cond.repeat_interleave(draws,dim=0),
                                       counts.repeat_interleave(draws,dim=0),seed,28)
                    repeated_shift = None if of is None else of.repeat_interleave(draws,dim=0)
                    repeated_scale = None if zoom is None else zoom.repeat_interleave(draws,dim=0)
                    view = grids(anchor.repeat_interleave(draws,dim=0),SHAPE,repeated_shift,repeated_scale)
                    merit = observed_rank(proposals,view,known.repeat_interleave(draws,dim=0)).reshape(len(names),draws)
                    guessed = proposals.reshape(len(names),draws,*proposals.shape[1:])
                    guess = guessed[torch.arange(len(names),device=target),merit.argmax(1)]
                    estimated[geometry,label]=(guess,lens)
                    if canonical is None:
                        canonical = (guess>=.5).float().mean((1,2,3))
                if geometry=='calibrated':
                    estimated[geometry,'geometric']=(expected,lens)
            for (geometry,label),(guess,lens) in estimated.items():
                form = refine(guess,lens,known,canonical,72,.12)
                casted_known = cast(form,grids(anchor,SHAPE,shifted,scaled),3)
                casted_hidden = cast(form,check,holdout.shape[1])
                match = torch.stack((iou(casted_known>=.5,visible).mean(1),
                                     iou(casted_hidden>=.5,unseen).mean(1),
                                     form.sum((1,2,3))),dim=1)
                compare_label=f'{geometry} {label}'
                results[compare_label]=match.cpu().tolist()
                index=len(names)-1
                examples[compare_label+' fitted']=(casted_hidden[index].cpu().numpy(),form[index].cpu().numpy())
            examples['target']=(unseen[-1].cpu().numpy(),truth[-1])
            panel(out/f'{lamp}.jpg',examples)
            primary=np.array([name.startswith('independent-') for name in names])
            groups={'independent':primary,'art':~primary}
            averages={group:{name:np.asarray(values)[choose].mean(0).tolist() for name,values in results.items()}
                      for group,choose in groups.items() if choose.any()}
            print(lamp, json.dumps(averages), flush=True)
            report[lamp]=dict(mean=averages,per_sculpture=results)
    labels=['observed_raster_iou','hidden_raster_iou','material_pixels']
    (out/'mesh-inference.json').write_text(json.dumps(dict(scenes=names.tolist(),metrics=labels,
                                  results=report,seed=seed,draws=draws),indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest='command',required=True)
    generate=modes.add_parser('measure')
    generate.add_argument('raw',type=Path)
    generate.add_argument('out',type=Path)
    generate.add_argument('art',nargs='+',type=Path)
    generate.add_argument('--cases',type=int,default=24)
    generate.add_argument('--seed',type=int,default=726838)
    generate.add_argument('--optics',choices=list(OPTICS),nargs='+',default=list(OPTICS))
    fit=modes.add_parser('compare')
    fit.add_argument('record',type=Path)
    fit.add_argument('out',type=Path)
    fit.add_argument('models',type=Path,nargs='+')
    fit.add_argument('--draws',type=int,default=6)
    fit.add_argument('--seed',type=int,default=708890)
    a=p.parse_args()
    if a.command=='measure':
        create(a.raw,a.art,a.out,a.cases,a.seed,a.optics)
    else:
        compare(a.record,a.out,a.models,a.draws,a.seed)
