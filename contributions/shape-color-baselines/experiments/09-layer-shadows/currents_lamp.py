"""Test the same rotating sculpture under nearby finite lamps and a shape compensation."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from current_study import STATES,TILT,layout_counts
from rear_fan import topology
from render import Scene,e04,load_model,transform
from search import layer_mask,metrics


def rescale(faces,normals,light_distance):
    moved=faces.copy()
    y=faces[:,:,1]
    moved[:,:,[0,2]]*=1.+y[...,None]/light_distance
    before=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
    after=np.cross(moved[:,1]-moved[:,0],moved[:,2]-moved[:,0])
    hand=np.sign((before*normals).sum(axis=1))
    direction=after/np.linalg.norm(after,axis=1,keepdims=True).clip(1.e-10)
    return moved,np.where((hand!=0)[:,None],hand[:,None]*direction,normals)


def scene_at(orig,shape,norm,settings,distance,radius,tilt=TILT):
    values={**settings,'focal_x':settings['center_x_widths']+.115*float(bool(distance)),
            'span':settings['view_height_widths']+.17*float(bool(distance))}
    n=orig.n
    scene=Scene(n,shape,norm,orig.color,(672,378),1,'gallery',penumbra=.24,tilt=tilt,
                point_distance=distance,source_radius=radius)
    scene.environment='plaster'
    scene.camera_angles(values['azimuth'],values['elevation'])
    scene.wall=values['wall_widths']*n
    scene.focal_x=values['focal_x']*n
    scene.focal_z=values['center_z_widths']*n
    scene.ppu=scene.height/(values['span']*n)
    scene.lens_distance=values['lens_distance_widths']*n
    scene.prepare_satin()
    scene.prepare_canvas()
    return scene


def all_depth_shifts(scene,tags):
    parts=[]
    for i in range(3):
        chosen=layer_mask(tags,scene.n,1,i-1)
        triangles=np.arange(4*int(chosen.sum()),dtype=np.int32).reshape(-1,4)[:,[0,1,2,0,2,3]].reshape(-1,3)
        proofs=[]
        for phase in range(4):
            full,_=transform(scene.faces,scene.normal,chosen,1,phase*np.pi/2)
            positions=scene.light_coordinates(full[chosen].reshape(-1,3))
            depth,_=e04.rasterize(positions,triangles,scene.light_size,scene.light_size)
            proofs.append(depth<scene.optical_depth_coord(scene.wall))
        parts.append(np.stack(proofs))
    packed=[np.packbits(m.reshape(4,-1),axis=1)[None] for m in parts]
    scores,private,_,_=layout_counts(1,scene.light_size,packed)
    count=len({np.logical_or.reduce([m[t] for m,t in zip(parts,pose)]).tobytes() for pose in STATES})
    return dict(unique_central_ray_masks=count,least_central_ray_change=scores[0].min(axis=1).tolist(),
                least_unique_layer_contribution=private[0].min(axis=1).tolist())


def held(scene,tags,states):
    result=[]
    for angles in states:
        faces,norm=scene.faces,scene.normal
        for layer,i in enumerate(angles):
            selected=layer_mask(tags,scene.n,1,layer-1)
            faces,norm=transform(faces,norm,selected,1,i*np.pi/2)
        photograph=scene.render(faces,norm)
        received=scene.finite_shadow>=.50 if scene.source_radius else scene.wall_mask()
        result.append((photograph,received.copy(),scene.projection_in_camera(),scene.occluded_wall_fraction))
    return result


def run(model,framing,out):
    info,orig,tags,_,_=load_model(model,.082,(672,378),1,.62,'gallery',solid_slabs=True,tilt=TILT,
                                  soft_normals=True,protect_thin=True,framing=framing)
    frame=json.loads(framing.read_bytes())
    phases=[info['rear_fan'][name] for name in ('rear_before','rear_after')]+[[0,0,0]]
    reference=scene_at(orig,orig.faces,orig.normal,frame,0.,0.)
    target=held(reference,tags,phases)
    cases=[(0.,0.,'Directional reference',False)]
    for width,radius in ((3.25,.82),(4.45,.66),(6.25,.91)):
        cases.extend([(width,radius,f'LED {width:.2f} widths',False),(width,radius,f'LED {width:.2f}, scaled parts',True)])
    out.mkdir(parents=True,exist_ok=True)
    canvas=Image.new('RGB',(1408,285*len(cases)),'#142127')
    draw=ImageDraw.Draw(canvas)
    records=[]
    for i,(distance,radius,title,compensated) in enumerate(cases):
        shape,norm=orig.faces,orig.normal
        if compensated:
            shape,norm=rescale(shape,norm,distance*orig.n)
        scene=scene_at(orig,shape,norm,frame,distance,radius)
        poses=held(scene,tags,phases)
        changed=all_depth_shifts(scene,tags)
        checks=[]
        draw.text((12,285*i+5),title,fill='#efe4cd')
        for j,((pic,mask,coverage,overlap),(_,ideal,_,_)) in enumerate(zip(poses,target)):
            largest,_=topology(mask)
            check=dict(angles=(np.array(phases[j])*90).tolist(),iou_with_parallel_lamp=float(metrics(mask[None],ideal[None])[0]),
                       largest_closed_opening_fraction=largest,central_shadow_coverage=coverage,object_wall_overlap=overlap)
            checks.append(check)
            canvas.paste(pic.resize((466,262),Image.Resampling.LANCZOS),(470*j,285*i+19))
        entry=dict(distance_in_sculpture_widths=distance,emitter_radius_grid=radius,radial_compensation=compensated,
                   diffuse_sample_rays=13 if radius else 1,poses=checks,**changed)
        records.append(entry)
        print(title,changed['least_central_ray_change'],[row['iou_with_parallel_lamp'] for row in checks],flush=True)
    canvas.save(out/'lamps-compared.jpg',quality=91)
    (out/'currents-lamp.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.scene,a.camera,a.out)
