"""Introduce the close-view prompt inside a text-only SDXL sampling trajectory."""

import argparse
import json
from pathlib import Path
import sys

EXPERIMENTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXPERIMENTS/"32-monalisa-zoom"))
from lora import attach
from render import MODEL,REVISION,conditioning,decode,model,predict,to_image
from train import load_adapter
from dataset import CAPTIONS
from preview import NEGATIVE,metrics,read,thumbnail

from PIL import Image,ImageDraw,ImageFont
import torch

WIDTH,HEIGHT,STEPS=512,768,28


def detail_mask(tensor,cutoff):
    h,w=tensor.shape[-2:]
    horizontal=torch.fft.rfftfreq(w,device=tensor.device)*w
    vertical=torch.fft.fftfreq(h,device=tensor.device)*w
    radius=vertical[:,None].square()+horizontal[None,:].square()
    return 1-torch.exp(-radius/(2*cutoff**2))


@torch.no_grad()
def synthesize(pipe,initial,contexts,begin,cutoff,semantic,reverse=False):
    scheduler=pipe.scheduler
    state=initial.clone()
    mask=detail_mask(state,cutoff) if cutoff else None
    if mask is not None and reverse:
        mask=1-mask
    changes=[]
    for step,tick in enumerate(scheduler.timesteps,start=1):
        if begin==0:
            noise=predict(pipe.unet,state,tick,contexts[semantic]).float()
        else:
            base_key,detail_key=(semantic,"plain") if reverse else ("plain",semantic)
            noise=predict(pipe.unet,state,tick,contexts[base_key]).float()
            if step>=begin:
                close=predict(pipe.unet,state,tick,contexts[detail_key]).float()
                difference=close-noise
                if mask is not None:
                    spectrum=torch.fft.rfft2(difference)
                    difference=torch.fft.irfft2(spectrum*mask,s=difference.shape[-2:])
                ramp=min((step-begin+1)/4,1.0)
                noise=noise+ramp*difference
                changes.append(dict(step=step,delta_rms=float(difference.square().mean().sqrt()),scale=ramp))
        state=scheduler.step(noise,tick,state.float(),eta=0).prev_sample
        if step<STEPS:
            state=state.half()
    return to_image(decode(pipe.vae,state)),changes


def main(adapter,reference,output,seeds,starts,cutoffs,semantics,fp16_noise,reverse,portrait_hint):
    output.mkdir(parents=True,exist_ok=True)
    ref=read(reference)
    pipe=model()
    attach(pipe.unet)
    load_adapter(pipe.unet,adapter)
    prompts=CAPTIONS.copy()
    if portrait_hint:
        prompts["plain"]+=", with the recognizable Mona Lisa face above the fold of her crossed hands and dark gown"
    contexts={}
    for item in ("plain",*semantics):
        context=conditioning(pipe,prompts[item],NEGATIVE)
        context["time"][:]=context["time"].new_tensor([HEIGHT,WIDTH,0,0,HEIGHT,WIDTH])
        contexts[item]=context
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(STEPS,device="cuda")
    font=ImageFont.truetype("segoeui.ttf",16)
    settings=[]
    for seed in seeds:
        precision=torch.float16 if fp16_noise else torch.float32
        start=torch.randn((1,4,HEIGHT//8,WIDTH//8),generator=torch.Generator().manual_seed(seed),
                          dtype=precision).to("cuda",torch.float16)
        for target in semantics:
            cases=[("plain",0,0),("target",0,0)]
            filters="low" if reverse else "high"
            cases += [(f"step{first}-{filters}{cutoff:g}",first,cutoff) for first in starts for cutoff in cutoffs]
            sheet=Image.new("RGB",(205*len(cases),483),"#111215")
            draw=ImageDraw.Draw(sheet)
            for index,(name,first,cutoff) in enumerate(cases):
                semantic="plain" if name=="plain" else target
                artwork,edits=synthesize(pipe,start,contexts,first,cutoff,semantic,reverse)
                path=f"{target}-{seed}-{name}.png"
                artwork.save(output/path)
                measurements=metrics(artwork,ref)
                settings.append(dict(file=path,seed=seed,target=target,start=first,cutoff=cutoff,
                                     latent_condition_changes=edits,**measurements))
                print(path,measurements,flush=True)
                place=index*205
                draw.text((place+12,13),name,font=font,fill="white")
                sheet.paste(thumbnail(artwork,80),(place+62,44))
                sheet.paste(thumbnail(artwork,190),(place+7,181))
            sheet.save(output/f"{target}-{seed}-comparison.png")
    metadata=dict(model=MODEL,revision=REVISION,adapter=str(adapter),conditions=prompts,
                  negative=NEGATIVE,size=[WIDTH,HEIGHT],steps=STEPS,reverse=reverse,
                  noise_precision="fp16" if fp16_noise else "fp32",results=settings,
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (output/"settings.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=[391])
    parser.add_argument("--starts",nargs="+",type=int,default=[7,13,19])
    parser.add_argument("--cutoffs",nargs="+",type=float,default=[0,7])
    parser.add_argument("--semantics",nargs="+",choices=("eye","whorl"),default=["whorl"])
    parser.add_argument("--fp16-noise",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--portrait-hint",action="store_true")
    args=parser.parse_args()
    main(args.adapter,args.reference,args.output,args.seeds,args.starts,args.cutoffs,args.semantics,
         args.fp16_noise,args.reverse,args.portrait_hint)
