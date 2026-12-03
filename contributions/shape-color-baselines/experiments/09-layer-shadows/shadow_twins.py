"""Compare two generated bodies that cast the same three familiar shadows."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cinematic_take import ease, keys, place
from render import FPS, load_model, transform
from search import layer_mask, metrics, poses, project, rotate
from reef_routes import ACTIONS


PALE = '#e8dec8'
DARK = '#111e22'


@dataclass
class Body:
    file: Path
    n: int
    moves: list
    stops: list
    geometry: np.ndarray
    grid_hidden: list


def candidates(paths):
    bodies=[]
    for file in paths:
        info=json.loads(file.with_suffix('.json').read_bytes())
        n=info['n']
        with np.load(file) as data:
            body=data['points']
        stages=poses(body,n,info['moves'])
        end=stages[-1]
        hidden=[]
        for axis,layer,sign in ACTIONS:
            moving=layer_mask(end,n,axis,layer)
            if not moving.any():
                hidden.append(None)
                continue
            changed=end.copy()
            changed[moving]=np.rint(rotate(end[moving],axis,sign*np.pi/2))
            hidden.append(project(changed,n))
        bodies.append(Body(file,n,info['moves'],info['checkpoints'],body,hidden))
    return bodies


def near(a,b):
    return float(metrics(a[None],b[None])[0])


def round_pairs(collection, limit):
    ranking=[]
    for left,right in combinations(collection,2):
        if left.moves!=right.moves or left.n!=right.n:
            continue
        n=left.n
        l,r=[np.ravel_multi_index((body.geometry+n//2).T,(n,)*3) for body in (left,right)]
        shared=len(np.intersect1d(l,r))
        separation=1-shared/(len(l)+len(r)-shared)
        for choice,(a,b) in enumerate(zip(left.grid_hidden,right.grid_hidden)):
            if a is None or b is None:
                continue
            delta=1-near(a,b)
            quality=.66*delta+.34*separation
            ranking.append((quality,delta,separation,choice,left,right))
    return sorted(ranking,key=lambda row:row[0],reverse=True)[:limit]


def world(body,camera,size):
    _,scene,groups,_,_=load_model(body.file,.065,size,1,.70,'gallery',signed=True,penumbra=.26,
                                   tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.35)
    scene.environment='patina'
    scene.prepare_satin()
    frame=keys(json.loads(camera.read_bytes()))
    frame[4]*=1.13
    place(scene,frame)
    return scene,groups


def projected(scene,slots,actions,checks):
    shape,normal=scene.faces,scene.normal
    groups=slots.copy()
    for j in range(len(actions)+1):
        if j in checks:
            photo=scene.render(shape,normal)
            yield photo,scene.shadow.copy(),scene.projection_in_camera(),scene.occluded_wall_fraction
        if j==len(actions):
            break
        axis,layer,sign=actions[j]
        moving=layer_mask(groups,scene.n,axis,layer)
        shape,normal=transform(shape,normal,moving,axis,sign*np.pi/2)
        groups[moving]=np.rint(rotate(groups[moving],axis,sign*np.pi/2)).astype(groups.dtype)


def choose(pool,camera):
    cache={}
    shortlisted=[]
    for quantized,delta,separation,which,left,right in pool:
        result=[]
        for entry in (left,right):
            identify=(entry.file,which)
            if identify not in cache:
                scene,groups=world(entry,camera,(620,350))
                last=ACTIONS[which]
                cache[identify]=list(projected(scene,groups,[*entry.moves,last],[*entry.stops,len(entry.moves)+1]))
            result.append(cache[identify])
        l,r=result
        likeness=np.asarray([near(a[1],b[1]) for a,b in zip(l,r)])
        coverage=min(item[2] for strip in result for item in strip)
        occlusion=max(item[3] for strip in result for item in strip)
        score=.67*(1-likeness[-1])+.23*separation+.42*likeness[:3].min()
        score-=2*(1-coverage)+occlusion
        report=dict(inputs=[str(left.file),str(right.file)],same_turn=ACTIONS[which],volume_difference=separation,
                    coarse_score=quantized,coarse_hidden_difference=delta,raster_wall_iou=likeness.tolist(),
                    min_full_shadow=coverage,max_occlusion=occlusion,score=score)
        shortlisted.append((score,left,right,which,report,result))
    return sorted(shortlisted,key=lambda row:row[0],reverse=True)


def panel(out,pair):
    sheet=Image.new('RGB',(1510,831),DARK)
    text=ImageDraw.Draw(sheet)
    stills=pair[-1]
    for i, title in enumerate(('Sail','Wave','Whale','One more quarter turn')):
        x=i*376+4
        text.text((x+10,10),title,fill=PALE)
        for row in range(2):
            tile=stills[row][i][0].resize((370,208),Image.Resampling.LANCZOS)
            sheet.paste(tile,(x,row*212+33))
        for row in range(2):
            mask=stills[row][i][1]
            cut=Image.fromarray(np.uint8(221-174*mask)).convert('RGB')
            yy,xx=np.nonzero(stills[0][i][1]|stills[1][i][1])
            pane=cut.crop((xx.min()-8,yy.min()-8,xx.max()+9,yy.max()+9))
            pane.thumbnail((175,153),Image.Resampling.LANCZOS)
            sheet.paste(pane,(x+91-pane.width//2,484+row*167))
        text.text((x+198,510),f"Wall overlap {pair[-2]['raster_wall_iou'][i]:.3f}",fill=PALE)
    text.text((8,806),'Each row keeps its original sculpture, light and receiver. Both scenes turn the same layer in the last column.',fill=PALE)
    sheet.save(out/'twins-compared.jpg',quality=94)


def video(out, pair, camera):
    _,left,right,turn,_,_=pair
    moves=[*left.moves,ACTIONS[turn]]
    stages=[world(model,camera,(780,438)) for model in (left,right)]
    bodies=[(scene.faces,scene.normal,slots) for scene,slots in stages]
    width,height=1600,568
    canvas=Image.new('RGB',(width,height),DARK)
    draw=ImageDraw.Draw(canvas)
    label_font=ImageFont.load_default(size=23)
    labels=('Sculpture A','Sculpture B')
    frames=0
    file=out/'SAME_SHADOWS.mp4'
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(FPS),
         '-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(file)]
    pipe=subprocess.Popen(cmd,stdin=subprocess.PIPE)

    def show(scene,cue):
        for i,(photo,label) in enumerate(zip(scene,labels)):
            x=11+798*i
            canvas.paste(photo,(x,59))
            draw.text((x+2,24),label,fill=PALE,font=label_font)
        draw.rectangle((0,507,width,568),fill=DARK)
        draw.text((15,523),cue,fill=PALE,font=label_font)
        return canvas.tobytes()

    captions={0:'Both sculptures cast a sail.',left.stops[1]:'Both cast a wave.',
              left.stops[2]:'Both cast a whale.',len(moves):'The identical extra turn reveals different shadows.'}
    try:
        for j in range(len(moves)+1):
            stills=[scene.render(shape,normal) for (scene,_),(shape,normal,_) in zip(stages,bodies)]
            pixels=show(stills,captions.get(j,''))
            hold={0:42,left.stops[1]:38,left.stops[2]:38,len(moves):62}.get(j,3)
            for _ in range(hold):
                pipe.stdin.write(pixels)
            frames+=hold
            if j==len(moves):
                break
            axis,layer,sign=moves[j]
            selected=[layer_mask(groups,left.n,axis,layer) for _,_,groups in bodies]
            fixed=[scene.fixed_piece_buffers(shape,moving) for (scene,_),(shape,_,_),moving in zip(stages,bodies,selected)]
            length=15 if j in (0,len(moves)-1) else 11
            for tick in range(length):
                angle=sign*ease((tick+1)/(length+1))*np.pi/2
                images=[]
                for (scene,_),(shape,normal,_),mask,saved in zip(stages,bodies,selected,fixed):
                    posed,norm=transform(shape,normal,mask,axis,angle)
                    images.append(scene.render(posed,norm,fixed=saved))
                pipe.stdin.write(show(images,'Same quarter turn in both scenes.' if j==len(moves)-1 else ''))
            frames+=length
            for i,((shape,normal,groups),moving) in enumerate(zip(bodies,selected)):
                turned,direction=transform(shape,normal,moving,axis,sign*np.pi/2)
                groups[moving]=np.rint(rotate(groups[moving],axis,sign*np.pi/2)).astype(groups.dtype)
                bodies[i]=(turned,direction,groups)
            print('Paired turn',j+1,flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError('The paired film encoding failed.')
    finally:
        if pipe.poll() is None:
            pipe.stdin.close()
            pipe.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(file),'-f','null','-'],check=True)
    return frames


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('source',type=Path,nargs='+')
    p.add_argument('--film',action='store_true')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    pairs=choose(round_pairs(candidates(a.source),14),a.camera)
    panel(a.out,pairs[0])
    report=dict(selected=pairs[0][-2],tested=[pair[-2] for pair in pairs])
    path=a.out/'twins.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report['selected'],flush=True)
    if a.film:
        report['frames']=video(a.out,pairs[0],a.camera)
        path.write_text(json.dumps(report,indent=2),encoding='utf-8')
