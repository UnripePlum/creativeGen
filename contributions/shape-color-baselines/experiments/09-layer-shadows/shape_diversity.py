"""Sample legal mixed turns and choose separated silhouettes up to 90-degree rotation."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from render import load_model, transform
from search import layer_mask, move, project, rotate


LEGAL=tuple(product(range(3),(-1,0,1),(-1,1)))


def normalize(mask,size):
    tags,number=ndimage.label(mask,np.ones((3,3),dtype=np.uint8))
    if number>1:
        count=np.bincount(tags.ravel())
        reserve=(tags>0)&(count[tags]>=4)
        if reserve.any():
            mask=reserve
    tight=Image.fromarray((255*mask).astype(np.uint8))
    tight=tight.crop(tight.getbbox())
    factor=(size-4)/max(tight.size)
    shape=tuple(max(1,round(i*factor)) for i in tight.size)
    stamp=tight.resize(shape,Image.Resampling.LANCZOS)
    tile=Image.new('L',(size,size),0)
    tile.paste(stamp,((size-shape[0])//2,(size-shape[1])//2))
    return np.asarray(tile)>=128


def encoded(shape):
    return int.from_bytes(np.packbits(shape).tobytes(),'little')


def difference(other,tile):
    overlap=max(((rotated&tile).bit_count()/(rotated|tile).bit_count()) for rotated in other)
    return 1-overlap


def take_walks(points,n,walks,turns,seed):
    random=np.random.default_rng(seed)
    used=set()
    rows=[]
    starting=project(points,n)
    changes=[]
    for walk in range(walks):
        body=points
        previous=starting
        commands=[]
        last=-1
        for step in range(turns):
            ready=int(random.integers(17 if last!=-1 else 18))
            if last!=-1 and ready>=(last^1):
                ready+=1
            commands.append(LEGAL[ready])
            body=move(body,n,commands[-1])
            silhouette=project(body,n)
            changes.append(int((silhouette!=previous).sum()))
            previous=silhouette
            last=ready
            key=encoded(silhouette)
            if key not in used:
                used.add(key)
                reduced=normalize(silhouette,32)
                encoded_rotations=[encoded(np.rot90(reduced,k)) for k in range(4)]
                rows.append((walk,step,tuple(commands),silhouette,encoded_rotations))
    return rows,changes


def collect(rows,seed,limit):
    random=np.random.default_rng(seed)
    gap=np.ones(len(rows))
    chosen=[]
    for i in range(limit):
        if i==0:
            index=int(random.integers(len(rows)))
        else:
            index=int(gap.argmax())
            if gap[index]<=0:
                break
        chosen.append((index,float(gap[index])))
        known=rows[index][-1][0]
        next_gap=np.array([difference(rotations,known) for *_,rotations in rows])
        gap=np.minimum(gap,next_gap)
    return chosen,gap


def pose_geometry(scene,tags,route):
    shape,directions=scene.faces,scene.normal
    current=tags.copy()
    for axis,layer,sign in route:
        members=layer_mask(current,scene.n,axis,layer)
        angle=sign*np.pi/2
        shape,directions=transform(shape,directions,members,axis,angle)
        current[members]=np.rint(rotate(current[members],axis,angle)).astype(current.dtype)
    return shape,directions


def experiment(model,out,framing,walks,turns,seed,limit):
    with np.load(model) as saved:
        body=saved['points']
    n=json.loads(model.with_suffix('.json').read_bytes())['n']
    rows,changes=take_walks(body,n,walks,turns,seed)
    chosen,gaps=collect(rows,seed+12513,limit)
    out.mkdir(parents=True,exist_ok=True)
    _,scene,tags,_,_=load_model(model,.095,(736,414),1,.78,'gallery',signed=True,
                               penumbra=.29,tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=framing)
    scene.environment='indigo'
    scene.prepare_satin()
    scene.prepare_canvas()
    series=[]
    page=Image.new('RGB',(1448,226*((len(chosen)+3)//4)), '#0f1a23')
    text=ImageDraw.Draw(page)
    for i,(index,margin) in enumerate(chosen):
        walk,step,commands,silhouette,_=rows[index]
        photo=scene.render(*pose_geometry(scene,tags,commands))
        label=f'study-{i+1:02d}'
        photo.save(out/f'{label}.jpg',quality=94)
        actual=scene.wall_mask()
        measured=float((silhouette&actual).sum()/max(1,(silhouette|actual).sum()))
        note=dict(id=i+1,walk=walk+1,turn_number=step+1,steps=commands,minimum_normalized_distance_to_previous=margin,
                  wall_against_grid_iou=measured,visible_in_camera=scene.projection_in_camera(),
                  occluded_by_body=scene.occluded_wall_fraction)
        series.append(note)
        x,y=12+362*(i%4),226*(i//4)
        page.paste(photo.resize((350,197),Image.Resampling.LANCZOS),(x,y+21))
        text.text((x,y+4),f'{i+1:02d}  /  {step+1} turns',fill='#e9d9b6')
    page.save(out/'mixed-gallery.jpg',quality=92)
    called=dict(sampled_moves=walks*turns,known_different_grid_masks=len(rows),seed=seed,
                consecutive_changes=sum(v>0 for v in changes),normalized_side=32,
                align_up_to_90_degrees=True,greedy_set_coverage_at_distance_035=float((gaps<=.35).mean()),
                minimum_physical_coverage=min(row['visible_in_camera'] for row in series),scenes=series)
    (out/'diversity.json').write_text(json.dumps(called,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in called.items() if k!='scenes'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('framing',type=Path)
    parser.add_argument('--walks',type=int,default=75)
    parser.add_argument('--turns',type=int,default=100)
    parser.add_argument('--seed',type=int,default=26_11_060)
    parser.add_argument('--samples',type=int,default=24)
    args=parser.parse_args()
    experiment(args.model,args.out,args.framing,args.walks,args.turns,args.seed,args.samples)
