"""Render and attribute the same fixed wall projection to its physical depth layers."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from render import Scene,load_model,transform
from search import layer_mask,rotate


PAINT=np.array(((89,175,182),(223,145,86),(178,151,220)),dtype=np.float32)


def panel(model,framing,out):
    info,original,tags,_,_=load_model(model,.095,(720,405),1,.78,'gallery',signed=True,penumbra=.29,
                                      tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=framing)
    camera=json.loads(framing.read_bytes())
    n=original.n
    shape,normal=original.faces,original.normal
    out.mkdir(parents=True,exist_ok=True)
    width,height=1480,249
    legends=('Full object','Light-side layer','Middle layer','Wall-side layer','Coverage of the same wall')
    piece=Image.new('RGB',(width,height*len(info['checkpoints'])+33),'#101a24')
    draw=ImageDraw.Draw(piece)
    for column,caption in enumerate(legends):
        draw.text((8+column*296,7),caption,fill='#edcf9e')
    findings=[]
    for step in range(len(info['moves'])+1):
        if step in info['checkpoints']:
            row=info['checkpoints'].index(step)
            groups=[layer_mask(tags,n,1,i) for i in (-1,0,1)]
            sets=(np.ones(len(shape),dtype=bool),*groups)
            seen=[]
            for col,group in enumerate(sets):
                modelled,facing=shape[group],normal[group]
                stage=Scene(n,modelled,facing,original.color[group],(720,405),1,'gallery',penumbra=.29,tilt=(.65,.55))
                stage.environment='indigo'
                stage.camera_angles(camera['azimuth'],camera['elevation'])
                stage.wall=camera['wall_widths']*n
                stage.focal_x=camera['center_x_widths']*n
                stage.focal_z=camera['center_z_widths']*n
                stage.ppu=stage.height/(camera['view_height_widths']*n)
                stage.lens_distance=camera.get('lens_distance_widths',0.)*n
                stage.prepare_canvas()
                stage.prepare_satin()
                image=stage.render(modelled,facing)
                seen.append(stage.wall_mask())
                image.save(out/f'pose-{step}-depth-{col}.png')
                piece.paste(image.resize((288,162),Image.Resampling.LANCZOS),(5+296*col,33+height*row))
            full,*masks=seen
            np.testing.assert_array_equal(full,np.any(masks,axis=0))
            grouped=np.stack(masks)
            multiplicity=grouped.sum(0)
            coverage=[int((foreground&(multiplicity==1)).sum()) for foreground in masks]
            share_n=np.bincount(multiplicity.ravel(),minlength=4)[1:]
            count=[int(mask.sum()) for mask in masks]
            all_color=(grouped.transpose(1,2,0).astype(float)@PAINT)/np.maximum(1,multiplicity[...,None])
            all_color=np.where(multiplicity[...,None]>0,all_color,[230,222,190])
            blurred=Image.fromarray(all_color.clip(0,255).astype(np.uint8)).resize((162,162),Image.Resampling.NEAREST)
            piece.paste(blurred,(1189+58,33+height*row))
            draw.text((8,203+height*row),f'{info["subjects"][row].title()} after {step} turns',fill='#edd2aa')
            for col,(total,unique) in enumerate(zip(count,coverage),1):
                draw.text((8+296*col,203+height*row),f'{unique} unique / {total} total',fill='#edd2aa')
            draw.text((1190,203+height*row),f'{int(share_n[1]+share_n[2])} samples overlap',fill='#edd2aa')
            findings.append(dict(turn=step,for_subject=info['subjects'][row],all_samples=int(full.sum()),
                                 current_layers_total=count,current_layers_unique=coverage,
                                 shadow_covered_by_exactly_1_2_3_layers=share_n.tolist(),union_matches=True))
        if step<len(info['moves']):
            axis,layer,sign=info['moves'][step]
            active=layer_mask(tags,n,axis,layer)
            angle=sign*np.pi/2
            shape,normal=transform(shape,normal,active,axis,angle)
            tags[active]=np.rint(rotate(tags[active],axis,angle)).astype(tags.dtype)
    piece.save(out/'layer-cast.jpg',quality=95)
    report=dict(projection_uses_actual_triangles=True,depth_depends_on_current_pose=True,held=findings)
    (out/'layer-cast.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('framing',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    panel(a.model,a.framing,a.out)
