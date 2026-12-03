"""Optimize a conserved 12-lane print with a frozen SDXL close-view score."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

EXPERIMENTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXPERIMENTS/"32-monalisa-zoom"))
from render import MODEL,REVISION,conditioning,encode,model,rgb_tensor,to_image

WIDTH,HEIGHT,LANES=576,864,12
PITCH=WIDTH//LANES
PROMPTS={
    "print":"One isolated oval human thumbprint made of fine high contrast white ink ridges on completely black paper, a readable full fingerprint with a whorl in the center, crisp black and white ink print",
    "eye":"One large isolated open human eye icon, bold white almond outer contour and bright circular iris on a completely black background, no other marks, minimalist print",
}
NEGATIVE="face, skin, digital text, frame, lettering, background detail, blur, washed out"


def view(rgb,width):
    return F.interpolate(rgb,size=(width*3//2,width),mode="bicubic",align_corners=False,antialias=True)


def allocate(reference,signal):
    """Reallocate a bounded fraction of each row's RGB mass to new pixels."""
    base=reference.reshape(1,3,HEIGHT,LANES,PITCH)
    pattern=signal.reshape(1,1,HEIGHT,LANES,PITCH)
    importance=F.max_pool2d(signal,(15,15),stride=1,padding=7).reshape_as(pattern)
    share=(importance.amax(dim=-1,keepdim=True)*.38)
    distribution=.49+.51*pattern.square()
    distribution=distribution/distribution.sum(dim=-1,keepdim=True)
    transfer=base.sum(dim=-1,keepdim=True)*distribution
    result=base*(1-share)+transfer*share
    return result.reshape_as(reference)


def prompt_noise(pipe,z,tick,cond):
    t=torch.full((1,),tick,device=z.device,dtype=torch.long)
    out=pipe.unet(torch.cat((z,z)),t,encoder_hidden_states=cond["tokens"],
                  added_cond_kwargs=dict(text_embeds=cond["text"],time_ids=cond["time"]),
                  return_dict=False)[0]
    neutral,positive=out.float().chunk(2)
    return neutral + 5*(positive-neutral)


def probe(pipe,candidate,caption,time,generator):
    """Differentiate the denoising score with respect to the optimized artwork."""
    latent=encode(pipe,candidate)
    noise=torch.randn(latent.shape,generator=generator,dtype=torch.float32).to("cuda")
    alpha=pipe.scheduler.alphas_cumprod[time].to("cuda")
    with torch.no_grad():
        corrupted=alpha.sqrt()*latent.detach()+(1-alpha).sqrt()*noise
        prediction=prompt_noise(pipe,corrupted.half(),time,caption)
        residual=(prediction-noise).clamp(-4.0,4.0)*(1-alpha)
    return (residual*latent).mean()


def optimization(pipe,reference,cond,seed,steps,run_mode,output):
    generator=torch.Generator().manual_seed(seed)
    generator_time=np.random.default_rng(seed+17)
    y,x=torch.meshgrid(torch.linspace(-1,1,HEIGHT,device="cuda"),torch.linspace(-1,1,WIDTH,device="cuda"),
                       indexing="ij")
    aperture=torch.exp(-.85 * ((x/.82).square()+(y/.85).square())).expand(1,1,-1,-1)
    score=torch.randn((1,1,HEIGHT//4,WIDTH//4),generator=generator).to("cuda")*.085
    score = (score-1.6).requires_grad_(True)
    optimizer=torch.optim.Adam([score],lr=.065)
    target={width:view(reference,width) for width in (60,80,100)}
    data=[]
    for index in range(steps+1):
        optimizer.zero_grad(set_to_none=True)
        heightmap=F.interpolate(score.sigmoid(),size=(HEIGHT,WIDTH),mode="bicubic",align_corners=False).clamp(0,1)
        field=heightmap*aperture
        image=allocate(reference,field)
        close=(field*.98).expand(1,3,-1,-1)
        farther=sum((view(image,width)-trace).square().mean() for width,trace in target.items())/len(target)
        if index in (0,steps) or index%40==0:
            data.append(dict(step=index,far_mae=float((view(image,80)-target[80]).abs().mean().detach()),
                             near_mean=float(field.mean().detach()),near_std=float(field.std().detach())))
            to_image(image).save(output/f"{run_mode}-{index:04d}.png")
            to_image(close).save(output/f"{run_mode}-{index:04d}-close.png")
            print(run_mode,data[-1],flush=True)
        if index==steps:
            break
        proportion=index/max(steps-1,1)
        tick=int(generator_time.integers(int(400-255*proportion),int(850-310*proportion)))
        directional=probe(pipe,close,cond,tick,generator) if run_mode!="no-score" else farther.new_zeros(())
        roughness=(field[:,:,1:]-field[:,:,:-1]).abs().mean()+(field[:,:,:,1:]-field[:,:,:,:-1]).abs().mean()
        loss=directional+3*farther+.05*field.mean()+.09*roughness
        loss.backward()
        if not torch.isfinite(score.grad).all():
            raise FloatingPointError("Nonfinite imprint score")
        optimizer.step()
        with torch.no_grad():
            score.clamp_(-8,8)
    with torch.no_grad():
        safe=image.reshape(1,3,HEIGHT,LANES,PITCH).mean(dim=-1)
        template=reference.reshape(1,3,HEIGHT,LANES,PITCH).mean(dim=-1)
        error=float((safe-template).abs().max())
        if error>1e-5 or image.max()>1+1e-5:
            raise RuntimeError(f"Violated RGB conservation or display gamut: {error}")
    return data,error


def main(reference_path,output,steps,seed,modes):
    output.mkdir(parents=True,exist_ok=True)
    with Image.open(reference_path) as base:
        reference=rgb_tensor(base.convert("RGB").resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS))
    pipe=model()
    pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    pipe.unet.to("cuda").eval().requires_grad_(False)
    records={}
    for mode in modes:
        prompt=PROMPTS[mode] if mode!="no-score" else PROMPTS["print"]
        cond=conditioning(pipe,prompt,NEGATIVE)
        cond["time"][:]=cond["time"].new_tensor([HEIGHT,WIDTH,0,0,HEIGHT,WIDTH])
        records[mode],error=optimization(pipe,reference,cond,seed,steps,mode,output)
        print(f"{mode}: maximum per-lane average drift {error:.3e}",flush=True)
    metadata=dict(model=MODEL,revision=REVISION,reference=reference_path.name,modes=modes,
                  prompts=PROMPTS,seed=seed,steps=steps,size=[WIDTH,HEIGHT],records=records,
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (output/"settings.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--steps",type=int,default=160)
    parser.add_argument("--seed",type=int,default=361)
    parser.add_argument("--modes",nargs="+",choices=("print","eye","no-score"),default=["no-score","print","eye"])
    args=parser.parse_args()
    main(args.reference,args.output,args.steps,args.seed,args.modes)
