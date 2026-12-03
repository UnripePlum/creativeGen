"""Generate alternate sculptures that agree on three projections but differ elsewhere."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

from current_study import body_volume
from render import load_model, transform
from search import depth_audit, layer_mask, rotate
from train_currents import SHAPE, STATES, evidence, geometry_control, mask_iou, numpy_cast
from train_layers import LayerDiffusion, sample


OBSERVED=np.array(((0,0,0),(1,0,0),(1,0,1)))


def resize(masks, n):
    result=[]
    for mask in masks:
        picture=Image.fromarray(mask.astype(np.uint8)*255)
        result.append(np.asarray(picture.resize((n,n),Image.Resampling.LANCZOS))>=128)
    return np.stack(result)


def divergence(a,b):
    return 1-float(mask_iou(a,b).mean())


def mount(net, reference, unobserved, draws, seed, device):
    known=numpy_cast(reference,OBSERVED)
    observed=torch.from_numpy(known.astype(np.float32))[None].to(device)
    states=torch.from_numpy(OBSERVED)[None].to(device)
    support,legal=evidence(observed,states)
    quantities=torch.tensor([3/8,float(4*support.mean())],device=device)[None]
    generated=[]
    for first in range(0,draws,16):
        count=min(16,draws-first)
        proposals=sample(net,support.repeat(count,1,1,1),quantities.repeat(count,1),seed+first,35).cpu().numpy()
        for proposal in proposals:
            raw=proposal>.5
            fixed=geometry_control(legal[0].cpu().numpy()>.5,known,OBSERVED,raw)
            unseen=numpy_cast(fixed,unobserved)
            regions=[ndimage.label(form)[1] for form in fixed]
            worth=float(mask_iou(numpy_cast(raw,OBSERVED),known).mean())
            generated.append((fixed,unseen,worth,regions))
    return known,generated


def nominate(groups, original):
    screened=[j for j,(_,_,quality,parts) in enumerate(groups) if quality>.86 and max(parts)<=5]
    if not screened:
        raise ValueError('None of the proposals was coherent enough to compare outside the three observed poses.')
    start=max(screened,key=lambda j:groups[j][2]-.011*sum(groups[j][3]))
    base=groups[start][1]
    choose=max(screened,key=lambda j:.75*divergence(groups[j][1],base)+.25*divergence(groups[j][1],original)
               -.004*sum(groups[j][3]))
    contrast=max((j for j in screened if j!=choose),default=start,
                 key=lambda j:.8*divergence(groups[choose][1],groups[j][1])+.2*groups[j][2])
    return choose,contrast,len(screened)


def volume(pattern,out):
    n=69
    forms=resize(pattern,n)
    points=body_volume(forms,n)
    audit,report=depth_audit(points,n)
    info=dict(n=n,moves=[(1,-1,1),(1,1,1)],checkpoints=[0,1,2],depth_states=report,
              subjects=['shape','shape','shape'],labels=['shape','shape','shape'])
    shadows=np.stack([np.rot90(forms[0],-i[0])|np.rot90(forms[1],-i[1])|np.rot90(forms[2],-i[2])
                      for i in OBSERVED])
    out.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    np.savez_compressed(out,points=points,targets=shadows,shadows=shadows,depth_shadows=audit)
    return out


def photographed(model, camera, stops):
    _,scene,tag,_,_=load_model(model,.082,(600,338),1,.66,'gallery',solid_slabs=True,tilt=(.65,.55),
                              soft_normals=True,protect_thin=True,framing=camera)
    scene.environment='plaster'
    scene.prepare_satin()
    scene.prepare_canvas()
    images=[]
    for state in stops:
        mesh,normals=scene.faces,scene.normal
        for layer,angle in enumerate(state):
            if angle:
                move=layer_mask(tag,scene.n,1,layer-1)
                mesh,normals=transform(mesh,normals,move,1,angle*np.pi/2)
        picture=scene.render(mesh,normals)
        if scene.projection_in_camera()<1. or scene.occluded_wall_fraction>1e-5:
            raise ValueError('Generated shape occludes or crops the comparison shadow.')
        images.append((picture,scene.wall_mask().copy()))
    return images


def run(checkpoint,sculpture,framing,out,draws,seed):
    device=torch.device('cuda')
    record=torch.load(checkpoint,map_location=device,weights_only=True)
    net=LayerDiffusion(record['width']).to(device)
    net.load_state_dict(record['model'])
    net.eval()
    with np.load(sculpture) as data:
        target=resize(data['arms'],SHAPE[0])
    stayed=np.array([item for item in STATES if not (item==OBSERVED).all(axis=1).any()])
    ortho=numpy_cast(target,stayed)
    known,pool=mount(net,target,stayed,draws,seed,device)
    first,second,eligible=nominate(pool,ortho)
    pair=pool[first][0],pool[second][0]
    more=np.argsort(mask_iou(pool[first][1],pool[second][1]))[:2]
    reveal=stayed[more]
    stops=np.vstack((OBSERVED,reveal))
    panels=[target,*pair]
    out.mkdir(parents=True,exist_ok=True)
    camera=json.loads(framing.read_bytes())
    camera['view_height_widths']=max(1.47,camera['view_height_widths'])
    camera['center_x_widths']-=.062
    (out/'camera.json').write_text(json.dumps(camera,indent=2),encoding='utf-8')
    sheet=Image.new('RGB',(1505,597),'#142129')
    label=ImageDraw.Draw(sheet)
    label.text((14,9),'Three observed shadow poses',fill='#f3e5c8')
    label.text((918,9),'Two unobserved poses chosen to show the difference',fill='#f3e5c8')
    examined=[]
    for i,pattern in enumerate(panels):
        model=volume(pattern,out/f'candidate-{i}.npz')
        render=photographed(model,out/'camera.json',stops)
        examined.append(np.stack([at[1] for at in render]))
        for j,(image,_) in enumerate(render):
            image.thumbnail((299,170))
            sheet.paste(image,(301*j,24+i*190))
        label.text((9,196+i*190),['Reference prior to generation','Generated sculpture one','Generated sculpture two'][i],
                   fill='#eee6d4')
    sheet.save(out/'same-three-different-rest.jpg',quality=93)
    for shape in pair:
        np.testing.assert_array_equal(numpy_cast(shape,OBSERVED),known)
    details=dict(draws=draws,eligible=eligible,chosen_draws=[first,second],exact_discrete_observations=3,
                 unobserved_poses=len(stayed),mean_between_unobserved=1-divergence(pool[first][1],pool[second][1]),
                 revealed_angles=(reveal*90).tolist(),between_rendered_wall_iou=mask_iou(examined[1],examined[2]).tolist(),
                 generated_one_vs_reference_render=mask_iou(examined[0],examined[1]).tolist(),
                 generated_two_vs_reference_render=mask_iou(examined[0],examined[2]).tolist())
    (out/'distinct.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    print(json.dumps(details),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('framing',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--draws',type=int,default=72)
    p.add_argument('--seed',type=int,default=9104201)
    a=p.parse_args()
    run(a.checkpoint,a.source,a.framing,a.out,a.draws,a.seed)
