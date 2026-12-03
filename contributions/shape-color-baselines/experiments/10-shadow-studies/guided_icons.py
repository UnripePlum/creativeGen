"""Compare an SDXL backdrop constraint with matched unconstrained icon seeds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage
import torch
from diffusers import DDIMScheduler,StableDiffusionXLPipeline


def contour_stats(image):
    gray=np.asarray(image.convert('L'))
    dark=gray<128
    labels,count=ndimage.label(dark,np.ones((3,3),bool))
    sizes=np.bincount(labels[dark],minlength=count+1)
    outer=np.ones_like(dark)
    outer[gray.shape[0]//8:-gray.shape[0]//8,gray.shape[1]//8:-gray.shape[1]//8]=False
    return dict(border_ink=float(dark[outer].mean()),largest_component=float(sizes.max()/max(1,dark.sum())),
                ink_fraction=float(dark.mean()),components_above_1pct=int((sizes>.01*dark.sum()).sum()))


def run(args):
    config=json.loads(args.config.read_bytes())
    args.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(83452)
    pipe=StableDiffusionXLPipeline.from_pretrained(config['model_id'],revision=config['revision'],
        variant=config['variant'],torch_dtype=torch.float16,use_safetensors=True,add_watermarker=False)
    pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    width,height=config['width'],config['height']
    pipe.vae.to('cuda',dtype=torch.float32)
    with torch.inference_mode():
        white=pipe.vae.encode(torch.ones((1,3,height,width),device='cuda')).latent_dist.mode()
        white=(white*pipe.vae.config.scaling_factor).half().cpu()
    pipe.vae.to('cpu',dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    y,x=np.mgrid[-1.:1.:complex(0,height//8),-1.:1.:complex(0,width//8)]
    distance=np.maximum(np.abs(x)/.63,np.abs(y)/.69)
    weight=np.clip((distance-1.)/.23,0.,1.)
    weight=torch.from_numpy(weight.astype(np.float16))[None,None]
    history=[]
    pairs=[]
    for subject in args.subjects:
        for seed in config['seeds'][subject][:args.samples]:
            baseline=args.baseline/f'{subject}-{seed}.png'
            with Image.open(baseline) as reference:
                initial=reference.copy()
            noise=torch.randn((1,4,height//8,width//8),generator=torch.Generator().manual_seed(seed),
                              dtype=torch.float16)

            def constrain(pipeline, index, timestep, state):
                latent=state['latents']
                target=white.to(latent)
                if index+1<len(pipeline.scheduler.timesteps):
                    following=pipeline.scheduler.timesteps[index+1:index+2].to(latent.device)
                    target=pipeline.scheduler.add_noise(target,noise.to(latent),following)
                state['latents']=torch.lerp(latent,target,weight.to(latent))
                return state

            result=pipe(prompt=config['prompts'][subject],negative_prompt=config['negative_prompt'],
                        height=height,width=width,num_inference_steps=config['num_inference_steps'],
                        guidance_scale=config['guidance_scale'],eta=config['eta'],latents=noise.clone(),
                        generator=torch.Generator().manual_seed(seed),callback_on_step_end=constrain).images[0]
            destination=args.out/baseline.name
            result.save(destination)
            row=dict(subject=subject,seed=seed,baseline=contour_stats(initial),guided=contour_stats(result),
                     baseline_file=baseline.as_posix(),source_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
                     sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
            history.append(row)
            pairs.append([initial,result,subject,seed])
            print(row,flush=True)
    canvas=Image.new('RGB',(800,224*((len(pairs)+1)//2)+16),'#e9e0d1')
    pen=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('segoeui.ttf',16)
    for i,(initial,result,subject,seed) in enumerate(pairs):
        row,column=divmod(i,2)
        x,y=12+column*394,12+row*224
        pen.text((x,y),f'{subject} {seed}   SDXL / constrained backdrop',font=font,fill='#292526')
        for j,image in enumerate((initial,result)):
            canvas.paste(image.resize((184,184),Image.Resampling.LANCZOS),(x+191*j,y+26))
    canvas.save(args.out/'comparison.jpg',quality=94)
    report=dict(config=args.config.as_posix(),revision=config['revision'],
                layout=dict(horizontal=.63,vertical=.69,transition=.23),trials=history)
    (args.out/'study.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--subjects',nargs='+',default=['cage','door','lock'])
    parser.add_argument('--samples',type=int,default=2)
    run(parser.parse_args())
