"""Compare a learned volume against matched geometric inverse-projection controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from point_fit import map_points
from search import depth_audit, lattice, metrics, poses, project
from train_volumes import VolumeDiffusion, sample, sculptures


def light_rays(n,moves,tilt,checkpoints=None):
    full = lattice(n)
    itinerary = poses(full,n,moves)
    if checkpoints is not None:
        itinerary = [itinerary[i] for i in checkpoints]
    mapping = []
    for view,hold in enumerate(itinerary):
        ids,hits = map_points(hold,n,0.,'box',tilt)
        ids = np.where(hits>0,ids+view*n*n,len(itinerary)*n*n)
        mapping.append(ids.reshape(-1,len(full)).T)
    return np.concatenate(mapping,axis=1)


def expose(rays,enabled,shape):
    light = np.zeros(np.prod(shape)+1,dtype=bool)
    light[rays[enabled]] = True
    return light[:-1].reshape(shape)


def connected(volume,n):
    slab = n//3
    selection = volume.reshape(n,n,n)
    return [ndimage.label(selection[:,i*slab:(i+1)*slab,:])[1] for i in range(3)]


def to_grid(volume,n):
    return volume.reshape((n,)*3).transpose(1,2,0)[:,::-1,:]


def from_grid(volume):
    return volume[:,::-1,:].transpose(2,0,1).ravel()


def compatible(rays,aim,slack):
    if slack:
        permitted = np.stack([ndimage.distance_transform_edt(~image)<=slack for image in aim])
    else:
        permitted = aim
    feasible = np.r_[permitted.ravel(),True][rays].all(axis=1)
    return feasible


def compact(core,n,limit):
    expanded = core.reshape(n,n,n)
    result = np.zeros_like(expanded)
    for i,part in enumerate(np.split(expanded,3,axis=1)):
        labels,_ = ndimage.label(part)
        size = np.bincount(labels.ravel())
        mask = (labels!=0)&(size[labels]>=limit)
        result[:,i*(n//3):(i+1)*(n//3)] = mask
    return result.ravel()


def repair(rays,mask,allowed,proposal,threshold,n):
    aim = np.r_[mask.ravel(),False]
    active = compact(allowed & (proposal>=threshold),n,3)
    candidates = np.flatnonzero(allowed)
    possible = np.zeros_like(aim)
    possible[rays[candidates]] = True
    target = aim&possible
    angular = rays[candidates]
    initial = np.zeros_like(aim)
    initial[rays[active]] = True
    iteration = 0
    while np.any(target&~initial):
        missing = target&~initial
        wants = missing[angular]
        progress = wants.sum(axis=1)
        work = progress>0
        if not work.any():
            break
        if iteration%26==0:
            distance = ndimage.distance_transform_edt(~active.reshape(n,n,n)).ravel() if active.any() else np.zeros(len(active))
        value = progress + .67*proposal[candidates] - .07*distance[candidates].clip(0,6)
        choice = candidates[np.argmax(np.where(work,value,-np.inf))]
        active[choice] = True
        initial[rays[choice]] = True
        iteration += 1
    assert (initial | ~target).all()
    return active


def center_weight(allowed,n):
    distance = np.zeros((n,)*3)
    width = n//3
    for i,part in enumerate(np.split(allowed.reshape(n,n,n),3,axis=1)):
        field = ndimage.distance_transform_edt(np.pad(part,1))[1:-1,1:-1,1:-1]
        offset = 1-np.abs(np.linspace(-1,1,width))
        distance[:,i*width:(i+1)*width] = .51*np.tanh(field/3)+.39*offset[None,:,None]
    return distance.ravel()


def controls(full_rays,aim,learned,n,slack):
    available = compatible(full_rays,aim,slack)
    ideal = center_weight(available,n)
    filtered = ndimage.gaussian_filter(learned.reshape(n,n,n),.52).ravel()
    mass = min(available.sum(),int((filtered>=.45).sum()))
    same_mass = max(.10,np.partition(ideal[available],-mass)[-mass]) if mass else 1.
    return {
        'Visual hull': available,
        'Spatial cover': repair(full_rays,aim,available,ideal,.76,n),
        'Mass-matched cover': repair(full_rays,aim,available,ideal,same_mass,n),
        'Learned': learned>=.50,
        'Learned cover': repair(full_rays,aim,available,filtered,.45,n),
    }


def diagnostics(physical,rays,reference,geometry,n):
    actual = expose(rays,physical,reference.shape)
    wall = metrics(actual,reference).tolist()
    details = dict(wall=wall,wall_min=min(wall),voxels=int(physical.sum()),
                   slab_components=connected(physical,n),wall_spill=(actual&~reference).sum((1,2)).tolist())
    if geometry is not None:
        details['volume_iou'] = float((physical&geometry).sum()/max(1,(physical|geometry).sum()))
    return details,actual


def load(path,device):
    checkpoint = torch.load(path,map_location=device,weights_only=True)
    model = VolumeDiffusion(checkpoint['width']).to(device)
    model.load_state_dict(checkpoint['model'])
    model.signed_field=checkpoint.get('signed_field',False)
    model.eval()
    return model,checkpoint['grid']


def choices(model,walls,angle,turns,n,seed,count,device):
    pattern = torch.from_numpy(walls.astype(np.float32))[None].repeat(count,1,1,1).to(device)
    acts = torch.tensor(turns[None].repeat(count,axis=0),device=device)
    slopes = torch.tensor(np.tan(np.deg2rad(angle))[None].repeat(count,axis=0),dtype=torch.float32,device=device)
    proposals = sample(model,pattern,acts,slopes,seed,26).cpu().numpy()
    return [from_grid(part) for part in proposals]


def summarize(audit):
    fields = ('wall_min','volume_iou','voxels')
    names = list(audit[0]['methods'])
    summary = {}
    for name in names:
        groups = [entry['methods'][name] for entry in audit]
        result = {field:float(np.mean([row[field] for row in groups])) for field in fields if field in groups[0]}
        result['mean_components'] = float(np.mean([sum(row['slab_components']) for row in groups]))
        result['exact_cases'] = sum(row['wall_min']==1 for row in groups)
        summary[name] = result
    return summary


def record_file(out,slot,model,physical,rays,aim,info,n,field=None):
    full = lattice(n)
    course = poses(full[physical],n,info['moves'])
    blocked = np.stack([project(course[i],n) for i in info['checkpoints']])
    depth, audit = depth_audit(full[physical],n)
    lit = expose(rays,physical,aim.shape)
    stem = out/f'{slot}-{model.lower().replace(" ","-")}'
    implicit={} if field is None else {'field':field.reshape((n,)*3).astype(np.float32)}
    np.savez_compressed(stem,points=full[physical],targets=aim,shadows=blocked,
                        directional_shadows=lit,depth_shadows=depth,**implicit)
    text = dict(info,depth_states=audit,directional_iou=metrics(lit,aim).tolist())
    stem.with_suffix('.json').write_text(json.dumps(text,indent=2),encoding='utf-8')


def evaluate(checkpoint,out,device,samples,heldout,seed,models):
    net,n = load(checkpoint,device)
    out.mkdir(parents=True,exist_ok=True)
    random = torch.Generator(device=device).manual_seed(seed+87319)
    solid, precise, directions = sculptures(heldout,n,device,random)
    audits = []
    for index,(material,turns,slope) in enumerate(zip(solid.cpu().numpy(),precise.cpu().numpy(),directions.cpu().numpy())):
        alpha = np.rad2deg(np.arctan(slope)).tolist()
        route = [(1,-1,int(turns[0])),(1,1,int(turns[1]))]
        truth = from_grid(material)>0
        rays = light_rays(n,route,alpha)
        symbols = expose(rays,truth,(3,n,n))
        possible = choices(net,symbols,alpha,turns,n,seed+index*81,samples,device)
        learned = max(possible,key=lambda data: min(metrics(expose(rays,data>=.5,symbols.shape),symbols)))
        candidates = controls(rays,symbols,learned,n,0.)
        detail = {name:diagnostics(result,rays,symbols,truth,n)[0] for name,result in candidates.items()}
        audits.append(dict(index=index,tilt=alpha,moves=route,methods=detail))
        if index<3:
            info = dict(n=n,moves=route,checkpoints=[0,1,2],fit_tilt=alpha,subjects=['first','second','third'])
            record_file(out,index,'Truth',truth,rays,symbols,info,n)
            for name,result in candidates.items():
                record_file(out,index,name,result,rays,symbols,info,n)
    report = dict(n=n,checkpoint=str(checkpoint),seed=seed,samples=samples,heldout=heldout,
                  summary=summarize(audits),rows=audits,generated_references=[])
    for model in models:
        spec = json.loads(model.with_suffix('.json').read_bytes())
        if len(spec['moves'])!=2 or [row[:2] for row in spec['moves']]!=[[1,-1],[1,1]]:
            raise ValueError('Independent front then rear turns are required.')
        with np.load(model) as scene:
            wall = torch.from_numpy(scene['targets'].astype(np.float32))[None]
            symbols = (torch.nn.functional.interpolate(wall,size=(n,n),mode='bilinear',align_corners=True)[0]>=.5).numpy()
        alpha = np.asarray(spec.get('fit_tilt',(0.,0.)))
        turns = np.array([row[2] for row in spec['moves']])
        rays = light_rays(n,spec['moves'],alpha)
        proposals = choices(net,symbols,alpha,turns,n,seed+544,samples,device)
        learned = max(proposals,key=lambda data: min(metrics(expose(rays,data>=.5,symbols.shape),symbols)))
        tag = model.parent.name
        info = dict(spec,n=n,fit_tilt=alpha.tolist(),checkpoints=[0,1,2])
        branch = dict(name=tag,slacks=[])
        for slack in (0.,1.):
            variants = controls(rays,symbols,learned,n,slack)
            measures = {}
            for name,result in variants.items():
                if not result.any():
                    continue
                measures[name] = diagnostics(result,rays,symbols,None,n)[0]
                record_file(out,f'{tag}-{int(slack)}',name,result,rays,symbols,info,n)
            branch['slacks'].append(dict(slack=slack,report=measures))
        report['generated_references'].append(branch)
    (out/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(summary=report['summary'],generated=report['generated_references'])),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--samples',type=int,default=5)
    parser.add_argument('--heldout',type=int,default=36)
    parser.add_argument('--seed',type=int,default=15102)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--models',nargs='*',type=Path,default=[])
    args = parser.parse_args()
    evaluate(args.checkpoint,args.out,args.device,args.samples,args.heldout,args.seed,args.models)
