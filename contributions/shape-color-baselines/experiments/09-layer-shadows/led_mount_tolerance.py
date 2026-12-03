"""Export a three-part LED-compensated sculpture and test lamp placement errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from currents_lamp import TILT,held,rescale,scene_at
from export_relief import inspect,write
from rear_fan import topology
from render import load_model
from search import layer_mask,metrics


def export(mesh,normals,tags,n,scale,out):
    out.mkdir(parents=True,exist_ok=True)
    marks=[]
    for i,name in enumerate(('front','middle','rear')):
        use=layer_mask(tags,n,1,i-1)
        faces=mesh[use,:3].copy()
        cross=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
        reversed_=(cross*normals[use]).sum(axis=1)<0
        faces[reversed_]=faces[reversed_][:,[0,2,1]]
        faces=faces[:,:,[0,2,1]]
        faces[:,:,1]*=-1
        faces[:,:,2]-=faces[:,:,2].min()
        millimeters=faces*scale
        props=inspect(millimeters)
        write(out/f'{name}.stl',millimeters)
        marks.append(dict(name=name,**props))
    complete=all(p['surface_components']==1 and p['boundary_edges']==p['nonmanifold_edges']==0 and
                 p['signed_volume_mm3']>0 for p in marks)
    data=dict(mm_per_grid_unit=scale,topology_ok=complete,
              minimum_hole_radius_mm=min(p['axis_open_radius_mm'] for p in marks),parts=marks)
    (out/'mesh-check.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    return data


def run(model,framing,out,design,scale):
    notes,scene,slots,_,_=load_model(model,.082,(672,378),1,.62,'gallery',solid_slabs=True,tilt=TILT,
                                     soft_normals=True,protect_thin=True,framing=framing)
    camera=json.loads(framing.read_bytes())
    params=notes['rear_fan']
    keys=[params['rear_before'],params['rear_after'],[0,0,0]]
    reference=held(scene_at(scene,scene.faces,scene.normal,camera,0.,0.),slots,keys)
    tuned,normals=rescale(scene.faces,scene.normal,design*scene.n)
    dims=export(tuned,normals,slots,scene.n,scale,out/'led-stl')
    variations=((design,(0.,0.),.82),(design*.91,(0.,0.),.82),(design*1.09,(0.,0.),.82),
                (design,(-.68,.52),.82),(design,(.72,-.57),.82),(design,(0.,0.),1.47))
    collage=Image.new('RGB',(1320,379*len(variations)),'#17232a')
    annotation=ImageDraw.Draw(collage)
    collected=[]
    for i,(at,slope,diameter) in enumerate(variations):
        trial=dict(light_distance_mm=at*scene.n*scale,axis_off_degrees=slope,radius_mm=diameter*scale)
        title=f'{trial["light_distance_mm"]:.1f} mm, angle offset {slope}, emitter radius {trial["radius_mm"]:.2f} mm'
        annotation.text((12,i*379+8),title,fill='#f0e6ce')
        offsets=(TILT[0]+slope[0],TILT[1]+slope[1])
        for j,(label,vertices,orient) in enumerate((('original',scene.faces,scene.normal),('compensated',tuned,normals))):
            shot=scene_at(scene,vertices,orient,camera,at,diameter,offsets)
            checked=held(shot,slots,keys)
            casts=[]
            for posing,(_,mask,coverage,overlap) in enumerate(checked):
                score=float(metrics(mask[None],reference[posing][1][None])[0])
                open_=topology(mask)[0]
                casts.append(dict(iou=score,largest_enclosed_bright_fraction=open_,camera_coverage=coverage,self_occlusion=overlap))
            trial[label]=casts
            face=checked[0][0].resize((646,346),Image.Resampling.LANCZOS)
            collage.paste(face,(12+660*j,26+i*379))
        collected.append(trial)
    collage.save(out/'placements.jpg',quality=92)
    report=dict(design_mm=design*scene.n*scale,wall_mm=camera['wall_widths']*scene.n*scale,
                axial_fit_mm=dims['minimum_hole_radius_mm']-1.24*scale,
                emitter_rays=13,reports=collected)
    (out/'led-tolerance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print({key:value for key,value in report.items() if key!='reports'},flush=True)
    print([(entry['light_distance_mm'],min(p['iou'] for p in entry['original']),
            min(p['iou'] for p in entry['compensated'])) for entry in collected],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--design',type=float,default=3.25)
    p.add_argument('--millimeters',type=float,default=1.6)
    a=p.parse_args()
    run(a.scene,a.camera,a.out,a.design,a.millimeters)
