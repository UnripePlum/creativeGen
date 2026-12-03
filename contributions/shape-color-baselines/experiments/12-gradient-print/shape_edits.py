"""Use different image constraints to edit the same frozen SDXL landscape."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F

from gradient_print import STEPS, TRACE_STEP, decode, finish, model, predict_clean, prints, to_image


EDIT_INDEX = 23
SNAPSHOTS = (10,22,32)


def sky_patch(original,left,right,start,stop):
    a = np.median(original[:,left[0]:left[1]],axis=1)
    b = np.median(original[:,right[0]:right[1]],axis=1)
    f = np.clip((np.arange(original.shape[1])-start)/(stop-start),0,1)[None,:,None]
    return gaussian_filter(a[:,None]*(1-f)+b[:,None]*f,(1.8,2.,0.))


def disk(x,y,cx,cy,rx,ry):
    return np.clip((1-np.hypot((x-cx)/rx,(y-cy)/ry))*28+.5,0,1)


def authored_targets(original):
    y,x=np.indices(original.shape[:2],dtype=np.float32)
    sky=sky_patch(original,(353,368),(445,465),359,458)
    original_moon=disk(x,y,405,97,32.5,31.5)
    occluder=disk(x,y,417,88,29,29)
    crescent=original_moon*(1-occluder)
    gold=np.array([.99,.866,.47],dtype=np.float32)
    moon_target=sky*(1-crescent[...,None])+gold*crescent[...,None]
    moon_region=disk(x,y,405,97,36.5,35.0)
    moon_weight=(.18+.67*original_moon+.35*crescent)*moon_region

    water=sky_patch(original,(316,358),(445,483),340,461)
    marks=np.zeros(y.shape,dtype=np.float32)
    # Distinct connected stretches of surface light, with dark water between them.
    for row,center,halfwidth,thickness,power in (
        (339,399,33,3.65,.81),(355,414,53,4.8,1.),(373,390,58,4.4,.93),
        (390,411,47,3.9,.73),(403,400,27,2.6,.58),
    ):
        wave=row+1.15*np.sin(x*.056+row*.33)+.66*np.sin(x*.112-row*.05)
        height=np.exp(-((y-wave)/thickness)**2)
        length=np.exp(-((x-center)/halfwidth)**6)
        cutoff=np.clip(.24+1.1*np.cos(x*.046+row*.53)**2,.23,1.)
        marks=np.maximum(marks,power*height*length*cutoff)
    water_target=water*(1-marks[...,None])+np.array([1.,.895,.64],dtype=np.float32)*marks[...,None]
    water_region=disk(x,y,402,369,79,46)
    old_region=disk(x,y,401,367,32,31)
    water_weight=(.20+.64*old_region+.63*marks)*water_region
    return {"crescent":(moon_target,moon_weight,moon_region),
            "broken-reflection":(water_target,water_weight,water_region)}


def optimizer_edit(pipe,base,condition,initial_pixels,target,weight,region,out,name):
    device=base.device
    reference=initial_pixels.detach().clamp(0,1)
    target=torch.as_tensor(target,device=device,dtype=torch.float32).permute(2,0,1)[None]
    weight=torch.as_tensor(weight,device=device,dtype=torch.float32)[None,None]
    kept=torch.as_tensor(gaussian_filter(region,2),device=device,dtype=torch.float32)[None,None]
    wide=torch.as_tensor(gaussian_filter(region,18),device=device,dtype=torch.float32)[None,None]
    context=wide*(1-kept)
    spread=torch.as_tensor(gaussian_filter(region,9),device=device,dtype=torch.float32)[None,None]
    support=F.interpolate((spread*3.9).clamp(0,1),base.shape[-2:],mode="area")
    latent_weight=F.interpolate(kept,base.shape[-2:],mode="area")
    with torch.no_grad():
        guide=reference*(1-kept)+target*kept
        target_latent=pipe.vae.encode(guide*2.-1.,return_dict=True).latent_dist.mode()*pipe.vae.config.scaling_factor
    delta=torch.zeros_like(base,dtype=torch.float32,requires_grad=True)
    update=torch.optim.Adam((delta,),lr=.089)
    t=pipe.scheduler.timesteps[EDIT_INDEX]
    maps={}
    taps=(('entry',pipe.unet.conv_in),('bottleneck',pipe.unet.mid_block),
          ('up-coarse',pipe.unet.up_blocks[0]),('up-middle',pipe.unet.up_blocks[1]),('up-fine',pipe.unet.up_blocks[2]))
    trace=[]
    results=[]
    for step in range(1,max(SNAPSHOTS)+1):
        handles=[]
        if step==1:
            for layer,block in taps:
                def tap(module,args,output,layer=layer):
                    def measure(g):
                        maps[layer]=(g.float().square().mean((0,1)).sqrt().detach()/64).cpu().numpy()
                    output.register_hook(measure)
                handles.append(block.register_forward_hook(tap))
        sample=(base.float()+delta*support).half()
        if step==1:
            sample.retain_grad()
        clean_latent=predict_clean(pipe.scheduler,pipe.unet,sample,t,condition)
        clean=decode(pipe.vae,clean_latent)
        scene=clean.clamp(0,1)
        match=((scene-target).square()*weight).sum()/(3*weight.sum())
        identity=((scene-reference).square()*context).sum()/(3*context.sum())
        coarse=((clean_latent-target_latent).square()*latent_weight).sum()/(4*latent_weight.sum())
        # Edges keep the silhouette and the dark gaps between separate water highlights.
        residual=scene-target
        x_edge=((residual[:,:,:,1:]-residual[:,:,:,:-1]).square()*weight[:,:,:,1:]).sum()
        y_edge=((residual[:,:,1:,:]-residual[:,:,:-1,:]).square()*weight[:,:,1:,:]).sum()
        edge_loss=(x_edge+y_edge)/(3*weight.sum())
        loss=match+.42*edge_loss+.12*coarse+1.6*identity+.0017*(delta*support).square().mean()
        update.zero_grad(set_to_none=True)
        (64*loss).backward()
        if step==1:
            maps['latent']=((sample.grad.float()/64).square().mean((0,1)).sqrt()).detach().cpu().numpy()
        for handle in handles:
            handle.remove()
        if not torch.isfinite(delta.grad).all():
            raise RuntimeError("Non-finite SDXL image gradient")
        update.step()
        with torch.no_grad():
            delta.clamp_(-2.1,2.1)
        trace.append(float(match.detach()))
        del loss,identity,match,scene,clean,sample,clean_latent,coarse,residual,edge_loss,x_edge,y_edge
        if step in SNAPSHOTS:
            with torch.no_grad():
                new_latent=(base.float()+delta*support).half()
                result=decode(pipe.vae,finish(pipe.unet,pipe.scheduler,new_latent,condition,EDIT_INDEX,STEPS)).clamp(0,1)
                main=float(((result-target).square()*weight).sum()/(3*weight.sum()))
                spill=float(((result-reference).abs()*(1-kept)).mean())
                results.append((main+.58*spill,step,result,main,spill))
                to_image(result).save(out/f"{name}-{step:02d}.png")
                print(f"{name}: {step} updates, target {main:.4f}, scene spill {spill:.4f}",flush=True)
    _,step,best,match,spill=min(results,key=lambda v:v[0])
    to_image(best).save(out/f"{name}.png")
    assert len(maps)==6 and all(np.isfinite(m).all() and m.max()>0 for m in maps.values())
    return maps,dict(chosen_updates=step,preview_loss=trace,final_target_mse=match,outside_mean_change=spill,
                     checkpoints=[dict(updates=r[1],target_mse=r[3],outside=r[4]) for r in results])


def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=torch.load(source/"seed-9271.pt",map_location="cpu",weights_only=True)
    condition={key:value.to("cuda") for key,value in checkpoint['condition'].items()}
    pipe=model()
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
    pipe.unet.enable_gradient_checkpointing()
    pipe.vae.enable_gradient_checkpointing()
    pipe.scheduler.set_timesteps(STEPS,device="cuda")
    with torch.no_grad():
        z=finish(pipe.unet,pipe.scheduler,checkpoint['z'].to('cuda'),condition,TRACE_STEP,EDIT_INDEX)
        baseline=decode(pipe.vae,finish(pipe.unet,pipe.scheduler,z,condition,EDIT_INDEX,STEPS))
        initial=decode(pipe.vae,predict_clean(pipe.scheduler,pipe.unet,z,pipe.scheduler.timesteps[EDIT_INDEX],condition))
    to_image(baseline).save(out/"original.png")
    original=np.asarray(to_image(baseline),dtype=np.float32)/255
    maps,stats={},{}
    for name,(target,weights,region) in authored_targets(original).items():
        guide=target*region[...,None]+original*(1-region[...,None])
        Image.fromarray(np.uint8(np.clip(guide,0,1)*255)).save(out/f"{name}-target.png")
        maps[name],stats[name]=optimizer_edit(pipe,z,condition,initial,target,weights,region,out,name)
        baseline_error=((original-target)**2*weights[...,None]).sum()/(3*weights.sum())
        stats[name]['baseline_target_mse']=float(baseline_error)
        torch.cuda.empty_cache()
    np.savez_compressed(out/"real-gradients.npz", **{f'{name}/{layer}':values
                        for name,item in maps.items() for layer,values in item.items()})
    report=dict(source_seed=checkpoint['seed'],denoising_index=EDIT_INDEX,edits=stats)
    (out/"trace.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    del pipe,checkpoint,condition,z,baseline,initial
    torch.cuda.empty_cache()
    report['prints']=prints(out,maps)
    (out/"trace.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    run(**vars(cli.parse_args()))
