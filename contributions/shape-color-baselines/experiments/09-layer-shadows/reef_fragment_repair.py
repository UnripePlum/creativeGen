"""Move the optical work of a distracting intermediate shadow to other geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from adaptive_motion import TILT
from connected_cover import ray_system
from guarded_surface import photograph
from refine_parts import label_parts
from render import load_model,transform
from search import depth_audit,lattice,layer_mask,metrics,poses,project,rotate


def selected_rays(candidates,scatter,eligible,need):
    cover=np.zeros(len(need),dtype=bool)
    cover[scatter[candidates]]=True
    while (need&~cover).any():
        todo=need&~cover
        gains=todo[scatter[eligible]].sum(1)
        choice=np.argmax(gains)
        if not gains[choice]:
            return
        id_=eligible[choice]
        candidates[id_]=True
        cover[scatter[id_]]=True


def rounded_cut(original,mapping,cloud,pixels,focus,scale):
    yy,xx=np.nonzero(focus)
    middle=np.array([(xx.min()+xx.max())*.5,(yy.min()+yy.max())*.5])
    span=np.array([(xx.max()-xx.min())*.5,(yy.max()-yy.min())*.5])
    from_center=abs((pixels-middle)/span)
    prominence=np.linalg.norm(from_center,axis=1)
    proposals=np.flatnonzero(original&focus[pixels[:,1],pixels[:,0]]&(prominence>scale))
    pixels_needed=np.bincount(mapping[original].ravel(),minlength=mapping.max()+1)
    keep=original.copy()
    edge=np.c_[np.eye(3,dtype=int),-np.eye(3,dtype=int)].T
    near=ndimage.generate_binary_structure(3,1)
    side=round(len(cloud)**(1/3))
    field=np.pad(keep.reshape((side,)*3),1)
    ring=np.stack(np.meshgrid(*([np.arange(-1,2)]*3),indexing='ij'),axis=-1)
    for index in proposals[np.argsort(prominence[proposals])[::-1]]:
        if np.any(pixels_needed[mapping[index]]<=1):
            continue
        point=cloud[index]+side//2+1
        local=tuple(slice(value-1,value+2) for value in point)
        around=field[local].copy()
        key=(point-1)//(side//3)
        nearby=(point+ring-1)//(side//3)
        around&=(nearby==key).all(axis=-1)
        around[1,1,1]=False
        pieces,_=ndimage.label(around,near)
        adjacent=pieces[tuple((edge+1).T)]
        if len(np.unique(adjacent[adjacent>0]))>1:
            continue
        field[tuple(point)]=False
        keep[index]=False
        pixels_needed[mapping[index]]-=1
    return keep


def run(model,camera,probe,out,rounding):
    info,scene,tag,_,target=load_model(model,.055,(820,462),1,.62,'gallery',signed=True,tilt=TILT,
                                      protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.48)
    measure=json.loads((probe/'sixth-turn-fragment.json').read_bytes())
    test=np.load(probe/'sixth-turn-fragment.npy')
    n=scene.n
    with np.load(model) as data:
        points,shots,desired=[data[key] for key in ('points','shadows','targets')]
    cloud=lattice(n)
    original=np.zeros(len(cloud),dtype=bool)
    original[np.ravel_multi_index((points+n//2).T,(n,)*3)]=True
    # Original held masks are stated orthographically. The critical patch uses
    # the same oblique stage as the rendered film and is checked independently.
    ordinary={key:value for key,value in info.items() if key!='fit_tilt'}
    mapping,required,allowed=ray_system(cloud,points,shots,ordinary,False)
    old_slots=np.unique((points+n//2)//(n//3),axis=0)
    district=((cloud+n//2)//(n//3)).astype(np.int16)
    recognized=np.any((district[:,None]==old_slots).all(2),axis=1)
    distance=ndimage.distance_transform_edt(~original.reshape((n,)*3)).ravel()
    allowed&=recognized&(distance<=4.5)
    allowed|=original
    j=measure['after_turns']
    fall=poses(cloud,n,info['moves'][:j])[-1].astype(float)
    axis,layer,sign=info['moves'][j]
    moving=layer_mask(fall,n,axis,layer)
    fall[moving]=rotate(fall[moving],axis,sign*measure['angle_fraction']*np.pi/2)
    coord=np.rint(scene.light_coordinates(fall)[:,:2]).astype(int)
    coord=np.clip(coord,0,scene.light_size-1)
    out.mkdir(parents=True,exist_ok=True)
    examples=[]

    def render(file):
        spec,room,groups,_,goal=load_model(file,.055,(820,462),1,.62,'gallery',signed=True,tilt=TILT,
                                          protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.48)
        room.environment='patina'
        room.prepare_satin()
        room.prepare_canvas()
        held=photograph(room,room.faces,room.normal,groups,spec,goal)
        body,normal=room.faces,room.normal
        for a,l,sgn in info['moves'][:j]:
            active=layer_mask(groups,n,a,l)
            body,normal=transform(body,normal,active,a,sgn*np.pi/2)
            groups[active]=np.rint(rotate(groups[active],a,sgn*np.pi/2)).astype(groups.dtype)
        selected=layer_mask(groups,n,axis,layer)
        body,normal=transform(body,normal,selected,axis,sign*measure['angle_fraction']*np.pi/2)
        photo=room.render(body,normal)
        return photo,[item[1] for item in held],int((room.shadow&test).sum())

    image,baseline,reference=render(model)
    examples.append(('Original',image))
    findings=[]
    choices=(('broad',.78),('curve',.90),('corners',1.04)) if rounding else (('tight',0),('open',4),('rim',9))
    for key,radius in choices:
        forced=np.zeros_like(required)
        if rounding:
            keep=rounded_cut(original,mapping,cloud,coord,test,radius)
        else:
            blocker=ndimage.binary_dilation(test,iterations=radius) if radius else test
            overlap=blocker[coord[:,1],coord[:,0]]
            keep=original&~overlap
            diverted=allowed&~overlap
            achievable=np.zeros(len(required),dtype=bool)
            achievable[mapping[diverted]]=True
            forced=required&~achievable
            # Retain original material only for named rays that have no outside donor.
            retained=np.flatnonzero(original&overlap)
            retained=retained[np.argsort(distance[retained],kind='stable')]
            selected_rays(keep,mapping,retained,forced)
            # Closest viable donors resolve ties and limit the number of isolated pieces.
            certified=np.flatnonzero(diverted)
            certified=certified[np.argsort(distance[certified],kind='stable')]
            selected_rays(keep,mapping,certified,required)
        shape=cloud[keep]
        play=poses(shape,n,info['moves'])
        forecast=np.stack([project(play[k],n) for k in info['checkpoints']])
        np.testing.assert_array_equal(forecast,shots)
        series,stats=depth_audit(shape,n)
        file=out/f'{key}.npz'
        np.savez_compressed(file,points=shape,targets=desired,shadows=forecast,depth_shadows=series)
        file.with_suffix('.json').write_text(json.dumps(dict(info,depth_states=stats,voxel_count=len(shape)),indent=2))
        photo,actual,new=render(file)
        report=dict(name=key,removed=int((original&~keep).sum()),added=int((keep&~original).sum()),
                    source_fragment_samples=reference,remaining_fragment_samples=new,forced_named_rays=int(forced.sum()),
                    agreement_at_named_actual_walls=metrics(np.stack(actual),np.stack(baseline)).tolist(),
                    components=len(label_parts(shape,n)))
        print(report,flush=True)
        examples.append((key,photo))
        findings.append(report)
    board=Image.new('RGB',(1520,470),'#15242b')
    captions=ImageDraw.Draw(board)
    for i,(name,photo) in enumerate(examples):
        x=(i%2)*760
        y=(i//2)*235
        captions.text((x+11,y+3),name,fill='#e8e0cc')
        board.paste(photo.resize((378,213),Image.Resampling.LANCZOS),(x+4,y+20))
        if i==0:
            titles='before'
        else:
            row=findings[i-1]
            titles=f"{row['remaining_fragment_samples']} of {reference} rays remain"
        captions.text((x+394,y+92), titles, fill='#e8e0cc')
    board.save(out/'fragment-repair.jpg',quality=93)
    (out/'fragment-repair.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('probe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--rounding',action='store_true')
    a=p.parse_args()
    run(a.model,a.camera,a.probe,a.out,a.rounding)
