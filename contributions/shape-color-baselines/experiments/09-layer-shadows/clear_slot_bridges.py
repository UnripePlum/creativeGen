"""Compare solid and clear versions of the new connections inside Reef slots."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from clear_supports import paint
from continuous import smooth_normals,volume_surface
from guarded_surface import photograph
from render import Scene,load_model,transform
from search import layer_mask,metrics,rotate


TILT=(.65,.55)


def stage(model,framing,size):
    config,scene,tags,_,targets=load_model(model,.055,size,1,.62,'gallery',signed=True,tilt=TILT,
                                            protect_thin=True,soft_normals=True,framing=framing)
    scene.environment='patina'
    scene.prepare_satin()
    scene.prepare_canvas()
    return config,scene,tags,targets


def range_rows(scene,transfer,wall,opaque):
    n=scene.n
    step=scene.light_step
    coord=np.arange(n)-n//2
    x,z=scene.light_origin
    rows=np.rint((z+coord)*step).astype(int)
    cols=np.rint((coord-x)*step).astype(int)
    grid=transfer[np.ix_(rows,cols)]
    soft_spill=int(((~wall)&(grid<.90)).sum())
    dark_spill=int(((~wall)&(grid<.50)).sum())
    extra=opaque&~wall
    return dict(opaque_extra_samples=int(extra.sum()),clear_absorption_over_ten_percent=soft_spill,
                clear_absorption_over_fifty_percent=dark_spill,lowest_transmittance_outside_base=float(grid[~wall].min(initial=1.)))


def compare(model,connected,framing,out):
    size=(704,396)
    info,original,slots,goal=stage(model,framing,size)
    n=info['n']
    with np.load(connected) as bits:
        extra=bits['added_points']
    bridge,normals,colors,tags=volume_surface(extra,n,.055,.34,protect_thin=True)
    normals=smooth_normals(bridge,normals)
    pane=Scene(n,bridge,normals,colors,size,1,'gallery',.29,TILT)
    _,joined,bind,_=stage(connected,framing,size)
    baseline=photograph(original,original.faces,original.normal,slots,info,goal)
    solid=photograph(joined,joined.faces,joined.normal,bind,info,goal)
    out.mkdir(parents=True,exist_ok=True)
    plate=Image.new('RGB',(1415,1114),'#122028')
    note=ImageDraw.Draw(plate)
    for i,subtitle in enumerate(('Opaque original','Fully opaque connections','Clear connections · low absorption','Clear connections · higher absorption')):
        note.text((13,i*276+8),subtitle,fill='#eee5d0')
    base_geom,base_norm=original.faces,original.normal
    material={'.021':[],'.055':[]}
    for state,move in enumerate([*info['moves'],None]):
        if state in info['checkpoints']:
            k=info['checkpoints'].index(state)
            for i,listing in enumerate((baseline,solid)):
                picture=listing[k][0].resize((470,264),Image.Resampling.LANCZOS)
                plate.paste(picture,(472*k,i*276+21))
            for i,param in enumerate(material,2):
                picture,transfer,body=paint(original,pane,base_geom,base_norm,bridge,normals,float(param))
                wall=original.wall_mask()
                span=np.arange(n)-n//2
                u,v=joined.light_origin
                r=np.rint((v+span)*joined.light_step).astype(int)
                c=np.rint((span-u)*joined.light_step).astype(int)
                solid_mask=solid[k][1][np.ix_(r,c)]
                metrics_=range_rows(original,transfer,wall,solid_mask)
                metrics_.update(state=state,clear_pixels_visible=int(body.sum()),actual_opaque_hero_iou=float(metrics(wall[None],goal[k:k+1])[0]))
                material[param].append(metrics_)
                plate.paste(picture.resize((470,264),Image.Resampling.LANCZOS),(472*k,i*276+21))
        if move is None:
            break
        axis,layer,sign=move
        a=layer_mask(slots,n,axis,layer)
        b=layer_mask(tags,n,axis,layer)
        angle=sign*np.pi/2
        base_geom,base_norm=transform(base_geom,base_norm,a,axis,angle)
        bridge,normals=transform(bridge,normals,b,axis,angle)
        slots[a]=np.rint(rotate(slots[a],axis,angle)).astype(slots.dtype)
        tags[b]=np.rint(rotate(tags[b],axis,angle)).astype(tags.dtype)
    plate.save(out/'clear-bridge-comparison.jpg',quality=92)
    result=dict(added_voxels=len(extra),supports_cross_slot_seams=False,measures=material,
                optical_model='Beer-Lambert absorption and surface reflection',physical_printed=False)
    (out/'clear-bridge-results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('joined',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    compare(a.source,a.joined,a.camera,a.out)
