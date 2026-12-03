"""Render the workbench's authored browser samples in the offline triangle renderer."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from render import Scene,surface,transform
from search import lattice,layer_mask,metrics,poses,project,rotate


def audit(samples,out):
    examples=json.loads(samples.read_bytes())
    report=[]
    sheet=Image.new('RGB',(1340,270*len(examples)), '#18232a')
    label=ImageDraw.Draw(sheet)
    out.mkdir(parents=True,exist_ok=True)
    for row,sample in enumerate(examples):
        n=sample['n']
        shapes=np.asarray(sample['walls'],dtype=bool).reshape(-1,n,n)
        target=np.asarray(sample['targets'],dtype=bool).reshape(-1,n,n)
        point=lattice(n)[sample['filled']]
        moves=sample['moves']
        checks=sample['checkpoints']
        cross=poses(point,n,moves)
        np.testing.assert_array_equal(np.stack([project(cross[i],n) for i in checks]),shapes)
        mesh,normal,colors,tags=surface(point,n,.10)
        room=Scene(n,mesh,normal,colors,(900,506),1,'gallery',penumbra=.18,tilt=(0,0))
        room.environment='indigo'
        room.camera_angles(-42,7)
        room.wall=n*1.92
        room.focal_x=n*.51
        room.focal_z=n*-.027
        room.ppu=room.height/(n*1.43)
        room.prepare_canvas()
        wall=[]
        for step in range(len(moves)+1):
            if step in checks:
                i=checks.index(step)
                photo=room.render(mesh,normal)
                photo.save(out/f'example-{row+1}-pose-{i+1}.png')
                x,y=7+i*444,270*row+19
                sheet.paste(photo.resize((432,243),Image.Resampling.LANCZOS),(x,y))
                label.text((x,y-16),f'Example {row+1} / {step} turns',fill='#ecdfc5')
                frame=room.wall_mask()
                wall.append(dict(turns=step,iou_against_workbench=float(metrics(frame[None],shapes[i,None])[0]),
                                 iou_against_target=float(metrics(frame[None],target[i,None])[0]),
                                 complete_projection=room.projection_in_camera()))
            if step<len(moves):
                axis,layer,sign=moves[step]
                moving=layer_mask(tags,n,axis,layer)
                angle=sign*np.pi/2
                mesh,normal=transform(mesh,normal,moving,axis,angle)
                tags[moving]=np.rint(rotate(tags[moving],axis,angle)).astype(tags.dtype)
        report.append(dict(name=sample['name'],checked_voxels=len(point),holds=wall))
    sheet.save(out/'physical-check.jpg',quality=93)
    (out/'physical-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    audit(a.samples,a.out)
