"""Propose several physical sculptures from three supplied shadow images."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage
import torch

from current_study import CAMERA,STATES,body_volume
from currents_inference import resize
from guarded_surface import photograph
from render import load_model
from search import depth_audit,metrics,poses,project
from train_currents import SHAPE,evidence,geometry_control,mask_iou,numpy_cast,projected
from train_layers import LayerDiffusion,sample


def normalized_image(file,registered=False):
    with Image.open(file) as source:
        rgba=source.convert('RGBA')
    white=Image.new('RGBA',rgba.size,(255,255,255,255))
    picture=Image.alpha_composite(white,rgba).convert('L')
    raw=np.asarray(picture)
    border=np.r_[raw[0],raw[-1],raw[:,0],raw[:,-1]]
    if np.median(border)<128:
        raw=255-raw
    threshold=min(172,max(80,.66*np.quantile(raw,.85)))
    mask=raw<threshold
    labels,count=ndimage.label(mask,np.ones((3,3),dtype=bool))
    size=np.bincount(labels.ravel(),minlength=1)
    size[0]=0
    keep=size>=max(6,.018*size.max(initial=0))
    clean=keep[labels]
    if not count or not clean.any():
        raise ValueError(f'No recognizable dark cutout in {file.name}')
    foreground=Image.fromarray(clean.astype(np.uint8)*255)
    if registered:
        if foreground.size[0]!=foreground.size[1]:
            raise ValueError(f'Registered inputs need a square canvas: {file.name}')
        return np.asarray(foreground.resize(SHAPE,Image.Resampling.LANCZOS))>=128
    foreground=foreground.crop(foreground.getbbox())
    n=SHAPE[0]
    side=np.array(foreground.size)
    dimensions=np.maximum(1,np.rint(side/max(side)*(.84*n))).astype(int)
    pixels=np.asarray(foreground.resize(tuple(dimensions),Image.Resampling.LANCZOS))>=128
    canvas=np.zeros(SHAPE,dtype=bool)
    y,x=(n-np.array(pixels.shape))//2
    canvas[y:y+pixels.shape[0],x:x+pixels.shape[1]]=pixels
    return canvas


def route_candidates():
    second,third=np.meshgrid(np.arange(1,64),np.arange(1,64),indexing='ij')
    second,third=STATES[second.ravel()],STATES[third.ravel()]
    first_moves=np.minimum(second,4-second).sum(1)
    following=abs(third-second)
    moves=first_moves+np.minimum(following,4-following).sum(1)
    keep=(second!=third).any(1)&(moves<=7)
    return np.stack([np.zeros_like(second[keep]),second[keep],third[keep]],axis=1),moves[keep]


def solve_poses(wanted,device):
    possible,complexity=route_candidates()
    shape=torch.from_numpy(wanted.astype(np.float32)).to(device)
    best=None
    for head in range(0,len(possible),144):
        plan=torch.from_numpy(possible[head:head+144]).to(device)
        observed=shape[None].expand(len(plan),-1,-1,-1)
        _,allowed=evidence(observed,plan)
        silhouette=projected(allowed,plan)
        coverage=silhouette.sum((2,3))/observed.sum((2,3)).clamp_min(1)
        costs=torch.from_numpy(complexity[head:head+len(plan)]).to(device)
        scores=.73*coverage.min(1).values+.27*coverage.mean(1)-.006*costs
        pick=int(torch.argmax(scores))
        merit=float(scores[pick])
        if best is None or merit>best[0]:
            best=(merit,possible[head+pick],silhouette[pick].cpu().numpy()>.5,coverage[pick].cpu().numpy())
    return best[1:]


def register(shadow,pose):
    factor,dy,dx=pose
    center=np.array(shadow.shape)//2
    offset=center-(center+np.array([dy,dx]))/factor
    return ndimage.affine_transform(shadow,np.eye(2)/factor,offset=offset,order=0)


def registration(wanted,device):
    plan,_,original=solve_poses(wanted,device)
    adjustments=np.tile([1.,0.,0.],(3,1))
    working=wanted.copy()
    for _ in range(4):
        previous=adjustments.copy()
        for selected in (1,2,0):
            current=adjustments[selected]
            trials=np.asarray([(scale,dy,dx) for scale in (.91,1.,1.09)
                               for dy in (-3.,0.,3.) for dx in (-3.,0.,3.)])
            trials[:,0]*=current[0]
            trials[:,1:]+=current[1:]
            choices=trials[(abs(trials[:,1:])<=6).all(1)&(trials[:,0]>=.88)&(trials[:,0]<=1.12)]
            changed=np.stack([register(wanted[selected],item) for item in choices])
            match=np.repeat(working[None],len(choices),axis=0)
            match[:,selected]=changed
            source=torch.from_numpy(match.astype(np.float32)).to(device)
            recipe=torch.from_numpy(plan)[None].to(device).expand(len(choices),-1,-1)
            _,fits=evidence(source,recipe)
            wall=projected(fits,recipe)
            covered=wall.sum((2,3))/source.sum((2,3)).clamp_min(1)
            utility=(.73*covered.min(1).values+.27*covered.mean(1)).cpu().numpy()
            penalty=.0045*np.linalg.norm(choices[:,1:],axis=1)+.062*abs(np.log(choices[:,0]))
            index=int(np.argmax(utility-penalty))
            adjustments[selected]=choices[index]
            working[selected]=changed[index]
        plan,_,_=solve_poses(working,device)
        if np.array_equal(adjustments,previous):
            break
    plan,achievable,coverage=solve_poses(working,device)
    if (.73*coverage.min()+.27*coverage.mean()<=.73*original.min()+.27*original.mean()):
        plan,achievable,coverage=solve_poses(wanted,device)
        return wanted,plan,achievable,coverage,np.tile([1.,0.,0.],(3,1)),original
    return working,plan,achievable,coverage,adjustments,original


def actions(states):
    sequence=[]
    holds=[0]
    for previous,following in zip(states,states[1:]):
        for i,(a,b) in enumerate(zip(previous,following)):
            count=int((b-a)%4)
            sequence.extend([(1,i-1,1)]*count if count<=2 else [(1,i-1,-1)])
        holds.append(len(sequence))
    return sequence,holds


def file_scene(plates,targets,route,framing,path):
    n=69
    patches=resize(plates,n)
    points=body_volume(patches,n)
    moves,stops=actions(route)
    visited=poses(points,n,moves)
    target=resize(targets,n)
    walls=np.stack([project(visited[k],n) for k in stops])
    atlas,audit=depth_audit(points,n)
    data=dict(n=n,moves=moves,checkpoints=stops,subjects=['input']*3,labels=['shape']*3,depth_states=audit)
    path.with_suffix('.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    np.savez_compressed(path,points=points,targets=target,shadows=walls,depth_shadows=atlas,arms=patches)
    model,scene,tags,_,_=load_model(path,.082,(856,481),1,.62,'gallery',solid_slabs=True,
                                    tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=framing)
    scene.environment='plaster'
    scene.prepare_satin()
    scene.prepare_canvas()
    return photograph(scene,scene.faces,scene.normal,tags,model,target)


def connected(form):
    return [ndimage.label(mask)[1] for mask in form]


def run(checkpoint,images,out,seed,draws,registered,fit_layout):
    wanted=np.stack([normalized_image(path,registered) for path in images])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu':
        torch.set_num_threads(4)
    source=torch.load(checkpoint,map_location=device,weights_only=True)
    model=LayerDiffusion(source['width']).to(device)
    model.load_state_dict(source['model'])
    model.eval()
    if fit_layout:
        wanted,route,achievable,coverage,adjusted,first_bound=registration(wanted,device)
    else:
        route,achievable,coverage=solve_poses(wanted,device)
        adjusted=np.tile([1.,0.,0.],(3,1))
        first_bound=coverage
    if coverage.min()<.09:
        raise ValueError('The three supplied inputs have too few compatible rays for this common-axis generator.')
    exposed=torch.from_numpy(achievable.astype(np.float32))[None].to(device)
    states=torch.from_numpy(route)[None].to(device)
    cond,allow=evidence(exposed,states)
    amounts=torch.tensor([3/8,float(4*cond.mean())],device=device)[None]
    legal=allow[0].cpu().numpy()>.5
    proposals=[]
    for first in range(0,draws,12):
        count=min(12,draws-first)
        candidates=sample(model,cond.repeat(count,1,1,1),amounts.repeat(count,1),seed+first,35).cpu().numpy()
        for draw in candidates:
            generated=geometry_control(legal,achievable,route,draw>.5)
            count_parts=connected(generated)
            if not all(count_parts):
                continue
            raw_walls=numpy_cast(draw>.5,route)
            score=float(mask_iou(raw_walls,achievable).mean())-.020*sum(count_parts)
            proposals.append((score,generated,count_parts))
    proposals.sort(key=lambda item:item[0],reverse=True)
    if not proposals:
        raise ValueError('The compatible images did not support material in all three depth layers.')
    first=proposals[0]
    alternate=max(proposals[:min(12,len(proposals))],key=lambda x:x[0]+.52*(1-mask_iou(x[1],first[1]).mean()))
    out.mkdir(parents=True,exist_ok=True)
    camera=out/'camera.json'
    camera.write_text(json.dumps({**CAMERA,'center_x_widths':.43,'view_height_widths':1.46},indent=2),encoding='utf-8')
    canvas=Image.new('RGB',(1395,800),'#1a272e')
    caption=ImageDraw.Draw(canvas)
    for col,(drawing,fit) in enumerate(zip(wanted,achievable)):
        for i,mask in enumerate((drawing,fit)):
            tile=Image.fromarray(np.where(mask[...,None],np.array([31,44,50]),np.array([240,231,204])).astype(np.uint8))
            named=('Aligned input' if fit_layout else 'Input') if not i else 'Reachable rays'
            offset=465*col+85+173*i
            caption.text((offset,12),named,fill='#f2e3c5')
            canvas.paste(tile.resize((138,138),Image.Resampling.NEAREST),(offset,29))
    rows=[]
    for i,proposal in enumerate((first,alternate)):
        score,formed,components=proposal
        frames=file_scene(formed,wanted,route,camera,out/f'sculpture-{i+1}.npz')
        caption.text((14,182+i*298),f'Generated geometry {i+1}',fill='#f2e3c5')
        for col,(image,_,_) in enumerate(frames):
            canvas.paste(image.resize((463,260),Image.Resampling.LANCZOS),(465*col,199+i*298))
        rows.append(dict(ranking_score=score,components_by_depth=components,actual_wall_iou=[frame[2] for frame in frames]))
    canvas.save(out/'inputs-and-physical-shadows.jpg',quality=93)
    result=dict(seed=seed,inputs=[str(path) for path in images],target_max_cover=coverage.tolist(),
                planned_poses_degrees=(route*90).tolist(),coaxial=True,evaluated_draws=draws,selected=rows,
                candidate_iou=float(mask_iou(first[1],alternate[1]).mean()),initial_cover=first_bound.tolist(),
                registration_scale_y_x=adjusted.tolist())
    (out/'generated.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('images',type=Path,nargs=3)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=500312)
    p.add_argument('--draws',type=int,default=36)
    p.add_argument('--registered',action='store_true')
    p.add_argument('--fit-layout',action='store_true')
    a=p.parse_args()
    run(a.checkpoint,a.images,a.out,a.seed,a.draws,a.registered,a.fit_layout)
