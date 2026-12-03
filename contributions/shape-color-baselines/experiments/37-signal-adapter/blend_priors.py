"""Combine the coarse and fine noise predictions of two team-trained SDXL adapters."""

import argparse
import json
import os
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME",str(PROJECT/".venv/huggingface"))

import torch
from PIL import Image,ImageDraw,ImageFont
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from prompt_schedule import WIDTH,STEPS,attach,conditioning,decode,detail_mask,model,predict,to_image
from preview import CAPTIONS,MODEL,NEGATIVE,REVISION,metrics,read,thumbnail


def put_adapter(unet,path,name):
    reply=set_peft_model_state_dict(unet,load_file(path),adapter_name=name)
    if reply.unexpected_keys:
        raise ValueError(f"Unexpected {name} adapter keys")


def low_component(delta,high):
    spectrum=torch.fft.rfft2(delta)
    return torch.fft.irfft2(spectrum*(1-high),s=delta.shape[-2:])


@torch.no_grad()
def generate(pipe,start,context,case,cutoff):
    state=start.clone()
    high=detail_mask(start,cutoff) if cutoff else None
    effect=[]
    for tick in pipe.scheduler.timesteps:
        pipe.unet.set_adapters(["tone" if case=="tone" else "default"])
        epsilon=predict(pipe.unet,state,tick,context).float()
        if high is not None:
            pipe.unet.set_adapters(["tone"])
            tone=predict(pipe.unet,state,tick,context).float()
            change=low_component(tone-epsilon,high)
            epsilon+=change
            effect.append(float(change.square().mean().sqrt()))
        state=pipe.scheduler.step(epsilon,tick,state.float(),eta=0).prev_sample
        if tick!=pipe.scheduler.timesteps[-1]:
            state=state.half()
    return to_image(decode(pipe.vae,state)),effect


def main(detail,tone,reference,output,seeds,cutoffs,width,include_controls):
    output.mkdir(parents=True,exist_ok=True)
    ref=read(reference)
    pipe=model()
    attach(pipe.unet)
    pipe.unet.add_adapter(pipe.unet.peft_config["default"],adapter_name="tone")
    put_adapter(pipe.unet,detail,"default")
    put_adapter(pipe.unet,tone,"tone")
    text=CAPTIONS["whorl"]
    context=conditioning(pipe,text,NEGATIVE)
    height=width*3//2
    context["time"][:]=context["time"].new_tensor([height,width,0,0,height,width])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(STEPS,device="cuda")
    configurations=([("detail",0),("tone",0)] if include_controls else [])
    configurations += [(f"blend-{q:g}",q) for q in cutoffs]
    font=ImageFont.truetype("segoeui.ttf",16)
    records=[]
    for seed in seeds:
        start=torch.randn((1,4,height//8,width//8),generator=torch.Generator().manual_seed(seed),
                          dtype=torch.float16).to("cuda")
        sheet=Image.new("RGB",(220*len(configurations),496),"#111215")
        draw=ImageDraw.Draw(sheet)
        for i,(name,cutoff) in enumerate(configurations):
            picture,steps=generate(pipe,start,context,name,cutoff)
            filename=f"{seed}-{name}.png"
            picture.save(output/filename)
            result=metrics(picture,ref)
            records.append(dict(seed=seed,file=filename,cutoff=cutoff,adapter_shift=steps,**result))
            print(filename,result,flush=True)
            x=i*220
            draw.text((x+12,15),name,font=font,fill="white")
            sheet.paste(thumbnail(picture,80),(x+70,44))
            sheet.paste(thumbnail(picture,195),(x+12,187))
        sheet.save(output/f"{seed}-comparison.png")
    metadata=dict(model=MODEL,revision=REVISION,detail=str(detail),tone=str(tone),caption=text,
                  steps=STEPS,size=[width,height],records=records,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (output/"settings.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detail",type=Path)
    parser.add_argument("tone",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=[391,807])
    parser.add_argument("--cutoffs",nargs="+",type=float,default=[4,7,11])
    parser.add_argument("--width",type=int,default=WIDTH)
    parser.add_argument("--blend-only",action="store_true")
    args=parser.parse_args()
    if args.width<=0 or args.width%16:
        parser.error("--width must be a positive multiple of 16")
    main(args.detail,args.tone,args.reference,args.output,args.seeds,args.cutoffs,args.width,not args.blend_only)
