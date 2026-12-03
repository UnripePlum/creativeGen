"""Measure physically rendered held poses with a finite light and unseen placements."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from camera_search import bounds
from render import Scene,load_model,transform
from search import layer_mask,metrics


CONDITIONS=((3.70,(0.,0.),.42),(4.40,(0.,0.),.54),(5.20,(.9,-.7),.73),(5.65,(-.8,.6),.48))


def stages(model):
    info,scene,tags,_,target=load_model(model,.18,(880,496),1,.40,'gallery',solid_slabs=True,
                                       protect_thin=True,soft_normals=True)
    poses=[]
    body,normal=scene.faces,scene.normal
    for turn in range(len(info['moves'])+1):
        if turn in info['checkpoints']:
            poses.append((body,normal))
        if turn<len(info['moves']):
            axis,layer,sign=info['moves'][turn]
            if axis!=1:
                raise ValueError('A fixed axle requires all supported slabs to turn around the depth axis.')
            body,normal=transform(body,normal,layer_mask(tags,scene.n,axis,layer),axis,sign*np.pi/2)
    return info,scene.color,poses,target


def frame(light,world):
    light.wall=2.05*light.n
    light.camera_angles(-31,7)
    wall=world.copy()
    x,z=light.light_plane(*world[:,[0,2,1]].T)
    scale=1+light.wall/light.light_distance
    wall[:,[0,2]]=np.column_stack((x,z))*scale+light.wall*light.light_slope
    wall[:,1]=light.wall
    plane=np.concatenate((world,wall))@np.stack((light.right,light.up),axis=1)
    lo,hi=plane.min(axis=0),plane.max(axis=0)
    light.focal_x,light.focal_z=(lo+hi)*.5
    light.ppu=light.height/max((hi-lo)/np.array([.86*light.width/light.height,.79]))
    light.environment='indigo'
    light.prepare_canvas()
    light.prepare_satin()


def check(base,fitted,out):
    variants=[stages(path) for path in (base,fitted)]
    cloud=bounds(np.concatenate([bounds(body.reshape(-1,3)) for _,_,series,_ in variants for body,_ in series]))
    out.mkdir(parents=True,exist_ok=True)
    comparisons=[]
    sheet=Image.new('RGB',(1248,250*len(CONDITIONS)), '#151f27')
    title=ImageDraw.Draw(sheet)
    for row,(distance,offset,radius) in enumerate(CONDITIONS):
        lift=[]
        for col,(info,pigments,series,aim) in enumerate(variants):
            n=info['n']
            source=tuple(np.asarray(info['fit_tilt'])+offset)
            scene=Scene(n,*series[0],pigments,(880,496),1,'gallery',penumbra=.23,tilt=source,
                        point_distance=distance,source_radius=radius)
            frame(scene,cloud)
            actual=[]
            for pose,(faces,normals) in enumerate(series):
                image=scene.render(faces,normals)
                occupancy=scene.finite_shadow>=.5
                score=float(metrics(occupancy[None],aim[pose,None])[0])
                record=dict(pose=pose,central_ray_iou=float(metrics(scene.wall_mask()[None],aim[pose,None])[0]),
                            finite_emitter_iou=score,coverage=scene.projection_in_camera(),
                            occluded_fraction=scene.occluded_wall_fraction)
                actual.append(record)
                if pose==1:
                    image.save(out/f'light-{row+1}-model-{col+1}.png')
                    name=('Original geometry','Refit for a nearer light')[col]
                    title.text((7+624*col,6+250*row),f'{name} / distance {distance:.2f} / radius {radius:.2f}',fill='#efdcbe')
                    sheet.paste(image.resize((412,232),Image.Resampling.LANCZOS),(7+624*col,19+250*row))
                    ink=np.rint(230-194*scene.finite_shadow).astype(np.uint8)
                    detail=Image.fromarray(ink).resize((186,186),Image.Resampling.NEAREST)
                    sheet.paste(detail,(431+624*col,43+250*row))
            lift.append(dict(poses=actual,minimum_iou=min(each['finite_emitter_iou'] for each in actual)))
        comparisons.append(dict(distance_sculpture_widths=distance,angle_offset=offset,radius_grid_units=radius,
                                original=lift[0],refit=lift[1]))
    sheet.save(out/'finite-lamp-comparison.jpg',quality=93)
    report=dict(finite_emitter_samples=13,all_four_settings=comparisons)
    (out/'finite-lamp.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print([(row['original']['minimum_iou'],row['refit']['minimum_iou']) for row in comparisons],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('refit',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    check(args.base,args.refit,args.out)
