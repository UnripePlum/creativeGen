"""Remove each physical slab and compare the resulting wall projection."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render import Scene, load_model, transform
from search import layer_mask, rotate


def check(model,out,size,smooth,clearance,tilt,style,protect):
    sequence,base,tags,_,_ = load_model(model,clearance,size,2,smooth,style,signed=True,penumbra=.28,tilt=tilt,
                                       tight=True,protect_thin=protect)
    faces,normal,color = base.faces,base.normal,base.color
    out.mkdir(parents=True,exist_ok=True)
    panel = Image.new('RGB',(1600,210*len(sequence['checkpoints'])+34),'#1d2428')
    labels = ImageDraw.Draw(panel)
    trials = []
    for stage in range(len(sequence['moves'])+1):
        if stage in sequence['checkpoints']:
            row = len(trials)
            recorded = []
            configurations = [('full',np.ones(len(faces),dtype=bool))]
            configurations += [(label,~layer_mask(tags,base.n,1,layer)) for label,layer in
                               (('without-front',-1),('without-middle',0),('without-rear',1))]
            configurations.append(('empty',np.zeros(len(faces),dtype=bool)))
            for j,(name,active) in enumerate(configurations):
                scene = Scene(base.n,faces[active],normal[active],color[active],size,2,style,penumbra=.28,tilt=tilt,tight=True)
                image = scene.render(scene.faces,scene.normal)
                observed = scene.wall_mask()
                if j==0:
                    criterion = observed
                if np.any(observed&~criterion):
                    raise AssertionError("Removing an opaque part cannot add any blocked light rays")
                if name=='empty':
                    assert not observed.any()
                recorded.append(dict(scene=name,mesh_faces=int(active.sum()),wall_pixels=int(observed.sum()),
                                     pixels_released=int(np.count_nonzero(criterion&~observed))))
                image.save(out/f'{stage:02d}-{name}.png')
                if row==0:
                    labels.text((6+j*320,10),name,fill='#ebddc7')
                panel.paste(image.resize((314,177),Image.Resampling.LANCZOS),(j*320,33+row*210))
            trials.append(dict(state=stage,views=recorded))
        if stage<len(sequence['moves']):
            axis,layer,sign = sequence['moves'][stage]
            moving = layer_mask(tags,base.n,axis,layer)
            angle = sign*np.pi/2
            faces,normal = transform(faces,normal,moving,axis,angle)
            tags[moving] = np.rint(rotate(tags[moving],axis,angle)).astype(tags.dtype)
    panel.save(out/'controls.jpg',quality=94)
    report = dict(checked=len(trials),directional_light_center=tilt,only_physical_mesh_removed=True,poses=trials)
    (out/'controls.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',nargs=2,type=int,default=(960,540))
    parser.add_argument('--smooth',type=float,default=.63)
    parser.add_argument('--clearance',type=float,default=.11)
    parser.add_argument('--tilt',type=float,nargs=2,default=(0.,0.))
    parser.add_argument('--style',choices=('gallery','beam'),default='gallery')
    parser.add_argument('--protect-thin',action='store_true')
    args = parser.parse_args()
    check(args.model,args.out,tuple(args.size),args.smooth,args.clearance,tuple(args.tilt),args.style,args.protect_thin)
