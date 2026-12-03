"""Render a moving sun and measure a real SDXL backward pass at each pose."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F

from gradient_print import STEPS, decode, finish, model, predict_clean, to_image


SIZE=(640,416)
INDEX=STEPS-1
FPS=24
PROMPT=("A refined gouache seascape, quiet empty wide ocean with a perfectly straight flat distant horizon, "
        "dark teal gently rippling water below, open cloudless deep blue sky fading to warm soft peach at the "
        "horizon, expansive and still, no objects in the sky, landscape painting on grainy paper.")
NEGATIVE="sun, moon, stars, boats, land, mountains, trees, words, lettering, border, frame"


def prepare(out,seeds):
    out.mkdir(parents=True,exist_ok=True)
    pipe=model()
    with torch.no_grad():
        pipe.text_encoder.to("cuda")
        pipe.text_encoder_2.to("cuda")
        pos,neg,pool,no_pool=pipe.encode_prompt(PROMPT,negative_prompt=NEGATIVE,device="cuda",
                                                do_classifier_free_guidance=True)
        pipe.text_encoder.to("cpu")
        pipe.text_encoder_2.to("cpu")
        width,height=SIZE
        cond=dict(tokens=torch.cat((neg,pos)),text=torch.cat((no_pool,pool)),
                  time=torch.tensor([[height,width,0,0,height,width]]*2,device="cuda",dtype=torch.float16))
        pipe.unet.to("cuda").eval()
        pipe.vae.to("cuda",dtype=torch.float32).eval()
        pipe.scheduler.set_timesteps(STEPS,device="cuda")
        for seed in seeds:
            noise=torch.randn((1,4,height//8,width//8),generator=torch.Generator().manual_seed(seed))
            z=finish(pipe.unet,pipe.scheduler,noise.to("cuda",torch.float16),cond,0,INDEX)
            original=decode(pipe.vae,finish(pipe.unet,pipe.scheduler,z,cond,INDEX,STEPS))
            to_image(original).save(out/f"ocean-{seed}.png")
            torch.save(dict(seed=seed,latent=z.cpu(),cond={k:v.cpu() for k,v in cond.items()}),out/f"ocean-{seed}.pt")
            print("Prepared coast",seed,flush=True)
    (out/"scene.json").write_text(json.dumps(dict(seeds=seeds,prompt=PROMPT,negative_prompt=NEGATIVE,
            size=SIZE,denoising_steps=STEPS,gradient_step_index=INDEX),indent=2),encoding="utf-8")


def light_guide(base,phase,horizon,center=None):
    """The team's moving light mask defines a target, independent of the rendered result."""
    yy,xx=np.indices(base.shape[:2],dtype=np.float32)
    radius=28.
    if center is None:
        x=99+(base.shape[1]-198)*phase
        high=max(33.,.29*horizon)
        y=horizon+radius+5 - (horizon+radius+5-high)*np.sin(np.pi*phase)**1.1
    else:
        x,y=center
    sky=np.clip((horizon-yy)*.6+.5,0,1)
    r=np.hypot(xx-x,yy-y)
    geo=np.clip((radius-r)*.61+.5,0,1)*sky
    visible=float(geo.sum()/(np.pi*radius**2))
    height=np.clip((horizon-y)/170,0,1)
    warm=np.array([1.,.58+.35*height,.31+.48*height],dtype=np.float32)
    surround=(np.exp(-(r/(radius*1.95))**2)*sky*visible)*.20
    sky_mix=geo+(1-geo)*surround
    result=base*(1-sky_mix[...,None])+warm*sky_mix[...,None]

    depth=np.maximum(yy-horizon,0)
    stripe=(.28+.72*np.maximum(0.,np.cos(depth*.68+xx*.08+phase*9))**3)
    beam=np.exp(-((xx-x)/(14+.16*depth))**2-(depth/86)**2)
    glow=visible*beam*stripe*(1-sky)*(.44+.13*height)
    result=result*(1-glow[...,None])+warm*glow[...,None]
    mask=np.clip(geo*1.06+surround*2.4+glow*2.35,0,1)
    return result.astype(np.float32),mask,dict(x=float(x),y=float(y),visibility=visible)


def encode(vae,images):
    return vae.encode(2*images-1,return_dict=True).latent_dist.mode()*vae.config.scaling_factor


class Tracer:
    def __init__(self,out,seed,horizon):
        saved=torch.load(out/f"ocean-{seed}.pt",map_location="cpu",weights_only=True)
        self.pipe=model()
        self.pipe.unet.to("cuda").eval().requires_grad_(False)
        self.pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
        self.pipe.unet.enable_gradient_checkpointing()
        self.pipe.scheduler.set_timesteps(STEPS,device="cuda")
        self.z=saved['latent'].to("cuda")
        self.cond={k:v.to("cuda") for k,v in saved['cond'].items()}
        self.t=self.pipe.scheduler.timesteps[INDEX]
        self.horizon=horizon
        with torch.no_grad():
            z_final=finish(self.pipe.unet,self.pipe.scheduler,self.z,self.cond,INDEX,STEPS)
            original=decode(self.pipe.vae,z_final).clamp(0,1)
            self.base=original[0].permute(1,2,0).cpu().numpy()
            self.encoded=encode(self.pipe.vae,original)
            self.clean=predict_clean(self.pipe.scheduler,self.pipe.unet,self.z,self.t,self.cond)
        self.captured={}
        self.recording=False
        self.hooks=[]
        for name,module in (("up-fine",self.pipe.unet.up_blocks[-1]),("bottleneck",self.pipe.unet.mid_block)):
            def notice(m,args,value,name=name):
                if self.recording and value.requires_grad:
                    def tap(g):
                        self.captured[name]=g.detach().float().square().mean((0,1)).sqrt().cpu().numpy()
                    value.register_hook(tap)
            self.hooks.append(module.register_forward_hook(notice))

    def close(self):
        for hook in self.hooks:
            hook.remove()

    def frame(self,phase,center=None):
        wanted,mask,position=light_guide(self.base,phase,self.horizon,center)
        guide=torch.as_tensor(wanted,device="cuda").permute(2,0,1)[None]
        with torch.no_grad():
            target=self.clean + encode(self.pipe.vae,guide) - self.encoded
        support=torch.as_tensor(gaussian_filter(mask,8),device="cuda",dtype=torch.float32)[None,None]
        support=F.interpolate((support*6).clamp(0,1),self.z.shape[-2:],mode="area")
        z=self.z.detach().requires_grad_(True)
        self.captured.clear()
        self.recording=True
        estimate=predict_clean(self.pipe.scheduler,self.pipe.unet,z,self.t,self.cond)
        error=estimate-target
        objective=(error.square()*support).sum()*.5
        gradient,=torch.autograd.grad(objective,z)
        assert torch.isfinite(gradient).all()
        g=gradient.detach().float()
        self.captured['latent']=g.square().mean((0,1)).sqrt().cpu().numpy()
        trace=dict(self.captured)
        self.recording=False
        del estimate,error,objective,z
        # Optimize the visible disk against the same guide at the output of the real denoiser.
        # The latent-space derivative above remains available as the uncorrected starting trace.
        delta=(-.30*g).requires_grad_(True)
        pixel_mask=torch.as_tensor(gaussian_filter(mask,3),device="cuda")[None,None]
        area=(pixel_mask+.12*(pixel_mask>0)).clamp(0,1)
        scale=F.interpolate((torch.as_tensor(gaussian_filter(mask,10),device="cuda")[None,None]*5).clamp(0,1),
                            self.z.shape[-2:],mode="area")
        if position['visibility']>0.001:
            self.pipe.vae.enable_gradient_checkpointing()
            with torch.no_grad():
                seed=encode(self.pipe.vae,guide)
                # VAE re-encoding preserves the subject geometry near the new light.
                delta.copy_((seed-self.z.float())*scale*.95)
            stepper=torch.optim.Adam((delta,),lr=.040)
            for _ in range(3):
                sample=(self.z.float()+delta*scale).half()
                prediction=predict_clean(self.pipe.scheduler,self.pipe.unet,sample,self.t,self.cond)
                made=decode(self.pipe.vae,prediction)
                loss=((made-guide).square()*area).sum()/(area.sum()*3)
                stepper.zero_grad(set_to_none=True)
                (loss*48).backward()
                stepper.step()
        with torch.no_grad():
            sample=(self.z.float()+delta*scale).half()
            self.last_update=(sample.float()-self.z.float()).detach()
            edited=finish(self.pipe.unet,self.pipe.scheduler,sample,self.cond,INDEX,STEPS)
            image=to_image(decode(self.pipe.vae,edited))
        position['gradient_rms']=float(g.square().mean().sqrt())
        return image,trace,position


def composite(fields,scales):
    energy=np.zeros((SIZE[1],SIZE[0]),dtype=np.float32)
    for name,weight in (("up-fine",.16),("bottleneck",.025),("latent",.815)):
        spread=np.asarray(Image.fromarray(fields[name]).resize(SIZE,Image.Resampling.BICUBIC))
        spread=gaussian_filter(np.maximum(0,spread),2.7)
        energy+=weight*np.log1p(spread/max(1e-10,scales[name])*3)/np.log(4.)
    return energy


def print_field(energy,grained):
    form=np.sqrt(np.maximum(0,energy-.105))
    crease=.25+.75*np.maximum(0,np.cos(113*form))**3
    opacity=np.clip((form-.025)*2.5,0,.88)*crease
    wash=np.clip(form*.93,0,.85)
    pigment=(np.array([18,60,73])+wash[...,None]**4*np.array([124.,35.,-27.]))
    return Image.fromarray((grained*(1-opacity[...,None])+pigment*opacity[...,None]).clip(0,255).astype(np.uint8))


def page(left,right=None):
    if right is None:
        return left
    canvas=Image.new("RGB",(1380,576),"#ede6d6")
    title=ImageFont.truetype("malgunbd.ttf",34)
    label=ImageFont.truetype("malgunbd.ttf",19)
    draw=ImageDraw.Draw(canvas)
    draw.text((34,18),"하루의 경로",font=title,fill="#193645")
    draw.text((34,85),"SDXL 풍경",font=label,fill="#193645")
    draw.text((706,85),"같은 시점의 실제 그래디언트",font=label,fill="#193645")
    canvas.paste(left,(34,125))
    canvas.paste(right,(706,125))
    return canvas


def record(out,seed,horizon,count):
    tracer=Tracer(out,seed,horizon)
    poses=[]
    for i,phase in enumerate(np.linspace(0,1,count)):
        poses.append(tracer.frame(float(phase)))
        if i % 24 == 0:
            print("Measured",i+1,"of",count,flush=True)
    tracer.close()
    scales={key:max(float(np.percentile(slot[1][key],99.75)) for slot in poses) for key in poses[0][1]}
    rng=np.random.default_rng(247)
    grained=np.array([237.,226.,201.])+rng.normal(0.,1.1,(SIZE[1],SIZE[0],1))
    pages=[page(image,print_field(composite(g,scales),grained)) for image,g,_ in poses]
    movie=out/f"solar-{count}.mp4"
    command=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1380x576","-r",str(FPS),
             "-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
    encoder=subprocess.Popen(command,stdin=subprocess.PIPE)
    with encoder.stdin:
        hold=FPS//2 if count>12 else 0
        encoder.stdin.write(pages[0].tobytes()*hold)
        for row in pages:
            encoder.stdin.write(row.tobytes())
        encoder.stdin.write(pages[-1].tobytes()*hold)
    if encoder.wait():
        raise RuntimeError("FFmpeg failed")
    for i in (0,count//5,count//2,count*4//5,count-1):
        pages[i].save(out/f"frame-{count}-{i:03d}.png")
    np.savez_compressed(out/f"gradients-{count}.npz",**{name:np.stack([slot[1][name] for slot in poses])
                        for name in scales})
    payload=dict(seed=seed,horizon=horizon,computed_poses=count, fps=FPS, gradient_layer=tuple(scales),
                 scale=scales,timestep=int(tracer.t),interpolated_frames=0,hold_frames=hold*2,
                 states=[item[2] for item in poses])
    (out/f"solar-{count}.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--seeds",type=int,nargs="+",default=(4516,4548))
    cli.add_argument("--render-seed",type=int)
    cli.add_argument("--horizon",type=float,default=257.)
    cli.add_argument("--poses",type=int,default=144)
    args=cli.parse_args()
    if args.render_seed is None:
        prepare(args.out,args.seeds)
    else:
        record(args.out,args.render_seed,args.horizon,args.poses)
