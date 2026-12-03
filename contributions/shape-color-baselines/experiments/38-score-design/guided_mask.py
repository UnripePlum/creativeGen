"""Sample the close-view motif while using its rendered small view as DDIM guidance."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F

from score_design import HEIGHT,LANES,NEGATIVE,PITCH,PROMPTS,WIDTH,conditioning,model,prompt_noise,rgb_tensor,to_image,view
from render import MODEL,REVISION,decode

STEPS=30
CORRECTIONS=(13,18,22,25,28,30)


def ridges(rgb,aperture=None):
    luma=(rgb*rgb.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(dim=1,keepdim=True)
    low=F.avg_pool2d(luma, (21,21),stride=1,padding=10,count_include_pad=False)
    field=((luma-low-.025)*4.5).clamp(0,1)
    return field*aperture if aperture is not None else field


def bounded_ink(weights,room,reserve):
    # Find the scale without differentiating through the discrete search.
    with torch.no_grad():
        low=torch.zeros_like(reserve)
        high=torch.full_like(reserve,2e5)
        for _ in range(26):
            factor=(low+high)*.5
            current=torch.minimum(weights*factor,room).sum(dim=-1,keepdim=True)
            available=current>=reserve
            high=torch.where(available,factor,high)
            low=torch.where(available,low,factor)
    detail=torch.minimum(weights*high,room)
    return detail*(reserve/detail.sum(dim=-1,keepdim=True).clamp_min(1e-10))


def separated_transfer(stock,picture,ratio,field,smooth):
    white=picture.amin(dim=1,keepdim=True)
    pigments=torch.cat((white,picture-white),dim=1)
    palette=picture.new_tensor([[1,1,1],[1,0,0],[0,1,0],[0,0,1]])
    colors=palette[:,None,:,None,None,None]
    gap=1-picture.amax(dim=1,keepdim=True)
    padded=F.pad(field,(3,3,0,0))
    remaining=1-stock
    placed=[]
    for index,shift in enumerate((0,-2,2,3)):
        displaced=padded[...,3+shift:3+shift+WIDTH].reshape_as(ratio.expand(-1,-1,-1,-1,PITCH))
        scores=displaced.square()*gap.square()+1e-5
        if smooth:
            scores=scores+.022*(1-gap)
        allowed=remaining.amin(dim=1,keepdim=True) if index==0 else remaining[:,index-1:index]
        reserve=ratio*pigments[:,index:index+1].sum(dim=-1,keepdim=True)
        ink=bounded_ink(scores,allowed,reserve)
        placed.append(ink)
        remaining=(remaining-ink*colors[index]).clamp_min(0)
    return stock+(torch.stack(placed)*colors).sum(dim=0)


def transfer(reference,field,proportion,smooth=0,separate=False):
    picture=reference.reshape(1,3,HEIGHT,LANES,PITCH)
    mask=field.reshape(1,1,HEIGHT,LANES,PITCH)
    ratio=mask.amax(dim=-1,keepdim=True)*proportion
    if smooth:
        ratio=F.avg_pool2d(ratio.squeeze(-1),(smooth,1),stride=1,padding=(smooth//2,0),
                          count_include_pad=False).unsqueeze(-1)
    stock=picture*(1-ratio)
    if separate:
        return separated_transfer(stock,picture,ratio,field,smooth).reshape_as(reference)
    room=(1-stock.amax(dim=1,keepdim=True)).clamp(0,1)
    weights=mask.square()*(1-picture.amax(dim=1,keepdim=True)).square()+1e-5
    if smooth:
        weights=weights+.022*picture.amax(dim=1,keepdim=True)
    budget=picture.sum(dim=-1,keepdim=True)
    max_budget=budget.amax(dim=1,keepdim=True)
    reserve=ratio*max_budget
    detail=bounded_ink(weights,room,reserve)
    return (stock+detail*budget/max_budget.clamp_min(1e-9)).reshape_as(reference)


def correct(vae,clean,reference,proportion,far_target,weight,smooth,aperture,keep,separate):
    with torch.enable_grad():
        start=decode(vae,clean).clamp(0,1)
        base_fields=ridges(start,aperture) if keep else None
        latent=clean.detach().clone().float().requires_grad_(True)
        optimizer=torch.optim.Adam([latent],lr=.063)
        size_modes=tuple(far_target)
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)
            motif=decode(vae,latent).clamp(0,1)
            field=ridges(motif,aperture)
            artwork=transfer(reference,field,proportion,smooth,separate)
            preview=sum((view(artwork,w)-far_target[w]).square().mean() for w in size_modes)/len(size_modes)
            fidelity=F.mse_loss(view(motif,200),view(start,200))
            objective=weight*preview+fidelity
            if base_fields is not None:
                objective=objective+keep*F.l1_loss(field,base_fields)
            objective.backward()
            if not torch.isfinite(latent.grad).all():
                raise FloatingPointError("Nonfinite latent gradient")
            optimizer.step()
    return latent.detach()


@torch.no_grad()
def generate(pipe,reference,start,condition,mode,proportion,weight,smooth,aperture,keep,separate):
    schedule=pipe.scheduler
    far={width:view(reference,width) for width in (60,80,100)}
    noise=start.clone()
    steps=[]
    for index,tick in enumerate(schedule.timesteps,start=1):
        prediction=prompt_noise(pipe,noise,int(tick),condition)
        result=schedule.step(prediction,tick,noise.float(),eta=0)
        next_sample=result.prev_sample
        if mode=="guided" and index in CORRECTIONS:
            source=result.pred_original_sample
            pipe.unet.to("cpu")
            torch.cuda.empty_cache()
            refined=correct(pipe.vae,source,reference,proportion,far,weight,smooth,aperture,keep,separate)
            pipe.unet.to("cuda")
            alpha=(schedule.final_alpha_cumprod if index==STEPS
                   else schedule.alphas_cumprod[schedule.timesteps[index]])
            difference=refined-source
            next_sample+=alpha.sqrt().to(next_sample.device)*difference
            steps.append(dict(step=index,delta_rms=float(difference.square().mean().sqrt())))
        noise=next_sample.half() if index<STEPS else next_sample
    motif=decode(pipe.vae,noise).clamp(0,1)
    artwork=transfer(reference,ridges(motif,aperture),proportion,smooth,separate)
    group=lambda x:x.reshape(1,3,HEIGHT,LANES,PITCH).mean(dim=-1)
    rgb_error=float((group(artwork)-group(reference)).abs().max())
    if rgb_error>1e-5 or artwork.max()>1.00002:
        raise RuntimeError(f"Invalid gamut or RGB transfer: {rgb_error}, peak {float(artwork.max())}")
    return motif,artwork,dict(at80_mae=float((view(artwork,80)-far[80]).abs().mean()),
                              lane_rgb_max_error=rgb_error,updates=steps)


def main(reference_path,output,motifs,seeds,weight,proportion,smooth,window,keep,modes,separate):
    output.mkdir(parents=True,exist_ok=True)
    with Image.open(reference_path) as source:
        reference=rgb_tensor(source.convert("RGB").resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS))
    aperture=None
    if window:
        yy,xx=torch.meshgrid(torch.linspace(-1,1,HEIGHT,device="cuda"),torch.linspace(-1,1,WIDTH,device="cuda"),
                             indexing="ij")
        aperture=torch.sigmoid(10*(1-(xx/.9).square()-(yy/.94).square()))[None,None]
    pipe=model()
    contexts={}
    for name in motifs:
        condition=conditioning(pipe,PROMPTS[name],NEGATIVE)
        condition["time"][:]=condition["time"].new_tensor([HEIGHT,WIDTH,0,0,HEIGHT,WIDTH])
        contexts[name]=condition
    pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(STEPS,device="cuda")
    rows=[]
    for name,condition in contexts.items():
        for seed in seeds:
            start=torch.randn((1,4,HEIGHT//8,WIDTH//8),generator=torch.Generator().manual_seed(seed))
            start=start.to(device="cuda",dtype=torch.float16)
            for mode in modes:
                near,artwork,measures=generate(pipe,reference,start,condition,mode,proportion,weight,smooth,aperture,keep,separate)
                key=f"{name}-{seed}-{mode}"
                to_image(near).save(output/f"{key}-near.png")
                to_image(artwork).save(output/f"{key}.png")
                rows.append(dict(key=key,**measures))
                print(key,measures,flush=True)
    config=dict(model=MODEL,revision=REVISION,reference=reference_path.name,steps=STEPS,
                corrections=CORRECTIONS,motifs=motifs,seeds=seeds,weight=weight,proportion=proportion,
                smooth=smooth,soft_oval_window=window,keep_ridges=keep,modes=modes,separate_primary=separate,
                prompts=PROMPTS,negative=NEGATIVE,images=rows,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (output/"settings.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--motifs",nargs="+",choices=tuple(PROMPTS),default=["print"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[118])
    parser.add_argument("--weight",type=float,default=330)
    parser.add_argument("--proportion",type=float,default=.55)
    parser.add_argument("--smooth",type=int,default=0)
    parser.add_argument("--soft-oval-window",action="store_true")
    parser.add_argument("--keep-ridges",type=float,default=0)
    parser.add_argument("--modes",nargs="+",choices=("unguided","guided"),default=["unguided","guided"])
    parser.add_argument("--separate-primary",action="store_true")
    args=parser.parse_args()
    if args.smooth<0 or (args.smooth and args.smooth%2==0):
        parser.error("--smooth must be zero or a positive odd number")
    main(args.reference,args.output,args.motifs,args.seeds,args.weight,args.proportion,args.smooth,
         args.soft_oval_window,args.keep_ridges,args.modes,args.separate_primary)
