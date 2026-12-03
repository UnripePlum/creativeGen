"""Measure an SDXL image correction and turn the measured gradients into prints."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline


MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
SIZE = (768, 512)
STEPS = 24
TRACE_STEP = 16
GUIDANCE = 6.0
EDIT_STRENGTH = .025
PROMPT = (
    "A quiet lake at blue hour, one small pale full moon at the upper center, long dim moonlight reflection "
    "on the water directly beneath, distant indigo mountains, luminous deep petrol-blue shadows, "
    "atmospheric fine art gouache painting, horizontal cinema composition."
)
NEGATIVE = "text, letters, people, bright daytime, sun, multiple moons, buildings, glare, frame"


def model(cls=StableDiffusionXLPipeline):
    pipe = cls.from_pretrained(MODEL, revision=REVISION, variant="fp16", torch_dtype=torch.float16,
                               use_safetensors=True, local_files_only=True, add_watermarker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def torch_noise(seed):
    width,height = SIZE
    return torch.randn((1,4,height//8,width//8), generator=torch.Generator().manual_seed(seed)).to("cuda",torch.float16)


@torch.no_grad()
def condition(pipe):
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    pos, neg, pool, no_pool = pipe.encode_prompt(PROMPT, negative_prompt=NEGATIVE, device="cuda",
                                                 do_classifier_free_guidance=True)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    width,height = SIZE
    time = torch.tensor([[height,width,0,0,height,width]]*2,dtype=torch.float16,device="cuda")
    return dict(tokens=torch.cat((neg,pos)), text=torch.cat((no_pool,pool)), time=time)


def predict(unet, z, timestep, cond):
    base,target = unet(torch.cat((z,z)),timestep,encoder_hidden_states=cond["tokens"],
                       added_cond_kwargs=dict(text_embeds=cond["text"],time_ids=cond["time"]),
                       return_dict=False)[0].chunk(2)
    return base + GUIDANCE*(target-base)


@torch.no_grad()
def finish(unet, scheduler, z, cond, start, stop):
    for timestep in scheduler.timesteps[start:stop]:
        noise = predict(unet,z,timestep,cond)
        z = scheduler.step(noise,timestep,z,eta=0.,return_dict=False)[0]
    return z


def decode(vae,z):
    raw = vae.decode(z.float() / vae.config.scaling_factor, return_dict=False)[0]
    return raw*.5+.5


def to_image(pixels):
    rgb = pixels[0].detach().float().clamp(0,1).permute(1,2,0).cpu().numpy()
    return Image.fromarray(np.rint(rgb*255).astype(np.uint8))


def prepare(out,seeds):
    out.mkdir(parents=True,exist_ok=True)
    pipe = model()
    cond = condition(pipe)
    unet = pipe.unet.to("cuda").eval()
    vae = pipe.vae.to("cuda",dtype=torch.float32).eval()
    pipe.scheduler.set_timesteps(STEPS,device="cuda")
    for seed in seeds:
        z = finish(unet,pipe.scheduler,torch_noise(seed),cond,0,TRACE_STEP)
        end = finish(unet,pipe.scheduler,z,cond,TRACE_STEP,STEPS)
        with torch.no_grad():
            pixels = decode(vae,end)
        to_image(pixels).save(out/f"seed-{seed}.png")
        torch.save(dict(z=z.cpu(),condition={k:v.cpu() for k,v in cond.items()},seed=seed),out/f"seed-{seed}.pt")
        print(f"Prepared {seed}",flush=True)
    settings=dict(model=MODEL,revision=REVISION,prompt=PROMPT,negative_prompt=NEGATIVE,size=SIZE,
                  denoising_steps=STEPS,trace_step=TRACE_STEP,guidance=GUIDANCE,seed_candidates=seeds)
    (out/"settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")


def mask_at(box):
    cx,cy,rx,ry = box
    width,height = SIZE
    y,x = torch.meshgrid(torch.arange(height,device="cuda"),torch.arange(width,device="cuda"),indexing="ij")
    radius = ((x-cx)/rx)**2 + ((y-cy)/ry)**2
    return ((1.08-radius)*8).clamp(0,1)


def brightness(pixels):
    coeff = pixels.new_tensor([.2126,.7152,.0722])
    return (pixels[0]*coeff[:,None,None]).sum(0)


def masked_mean(light, mask):
    return (light*mask).sum()/mask.sum()


def predict_clean(scheduler,unet,z,t,cond):
    """Decode the clean image estimate of this exact DDIM denoising call."""
    noise = predict(unet,z,t,cond).float()
    alpha = scheduler.alphas_cumprod[t.item()].to(device=z.device,dtype=torch.float32)
    return (z.float() - (1-alpha).sqrt()*noise) / alpha.sqrt()


def gradients(pipe,z,cond,mask):
    maps = {}
    layers = (('entry',pipe.unet.conv_in), ('bottleneck',pipe.unet.mid_block),
              ('up-coarse',pipe.unet.up_blocks[0]),('up-middle',pipe.unet.up_blocks[1]),
              ('up-fine',pipe.unet.up_blocks[2]))
    scale=96.
    hooks=[]
    for name,mod in layers:
        def observe(module,args,output,name=name):
            def record(grad):
                maps[name]=(grad.detach().float().square().mean((0,1)).sqrt()/scale).cpu().numpy()
            output.register_hook(record)
        hooks.append(mod.register_forward_hook(observe))
    sample = z.detach().requires_grad_(True)
    try:
        t = pipe.scheduler.timesteps[TRACE_STEP]
        clean = predict_clean(pipe.scheduler,pipe.unet,sample,t,cond)
        pixels = decode(pipe.vae,clean)
        luminance = masked_mean(brightness(pixels),mask)
        gradient, = torch.autograd.grad(-scale*luminance,sample)
    finally:
        for handle in hooks:
            handle.remove()
    gradient = gradient.detach().float()/scale
    assert torch.isfinite(gradient).all() and gradient.abs().max()>0
    assert len(maps)==len(layers) and all(np.isfinite(m).all() for m in maps.values())
    maps['latent'] = gradient.square().mean((0,1)).sqrt().cpu().numpy()
    return gradient,maps,float(luminance.detach())


def fit_correction(out,seed,regions):
    saved = torch.load(out/f"seed-{seed}.pt", map_location="cpu",weights_only=True)
    z=saved["z"].to("cuda")
    cond={k:v.to("cuda") for k,v in saved["condition"].items()}
    pipe=model()
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
    pipe.unet.enable_gradient_checkpointing()
    pipe.vae.enable_gradient_checkpointing()
    scheduler=pipe.scheduler
    scheduler.set_timesteps(STEPS,device="cuda")
    t=scheduler.timesteps[TRACE_STEP]
    with torch.no_grad():
        original=decode(pipe.vae,finish(pipe.unet,scheduler,z,cond,TRACE_STEP,STEPS))
    to_image(original).save(out/"original.png")
    original_light=brightness(original.clamp(0,1))
    measured={}
    details={}
    all_masks={name:mask_at(box) for name,box in regions.items()}
    disks=torch.stack(tuple(all_masks.values())).amax(0)>.85
    trials=out/"step-trials"
    trials.mkdir(exist_ok=True)
    for name,mask in all_masks.items():
        gradient,maps,local_before=gradients(pipe,z,cond,mask)
        measured[name]=maps
        torch.cuda.empty_cache()
        normalized=gradient / gradient.square().mean().sqrt()
        with torch.no_grad():
            choices=[]
            before=float(masked_mean(original_light,mask))
            for amount in (.016,.025,.035,.050,.065):
                edited=(z.float()-amount*normalized).half()
                transformed=decode(pipe.vae,finish(pipe.unet,scheduler,edited,cond,TRACE_STEP,STEPS))
                actual=brightness(transformed.clamp(0,1))
                increase=float(masked_mean(actual,mask))-before
                outside_delta=float(masked_mean((actual-original_light).abs(),1-mask))
                new_dark=float(((actual-original_light)[disks]<-.12).float().mean())
                choices.append((increase-1.5*outside_delta,amount,transformed,increase,outside_delta,new_dark))
                to_image(transformed).save(trials/f"{name}-{int(amount*1000):03d}.png")
            # Use the same latent displacement for both goals after comparing the trial sheets.
            _,amount,edited,increase,outside,new_dark=next(row for row in choices if row[1]==EDIT_STRENGTH)
            near=decode(pipe.vae,predict_clean(scheduler,pipe.unet,(z.float()-amount*normalized).half(),t,cond))
            local_increase=float(masked_mean(brightness(near),mask))-local_before
            opposite=decode(pipe.vae,predict_clean(scheduler,pipe.unet,(z.float()+amount*normalized).half(),t,cond))
            local_opposite=float(masked_mean(brightness(opposite),mask))-local_before
            other_summary={k:float(masked_mean(brightness(edited.clamp(0,1))-original_light,other))
                           for k,other in all_masks.items() if k!=name}
        to_image(edited).save(out/f"{name}-edit.png")
        details[name]=dict(final_luminance_before=before,final_luminance_gain=increase,
                           outside_mean_abs_luminance_change=outside,other_region_change=other_summary,
                           new_dark_fraction_in_disks=new_dark,
                           step_trials=[dict(latent_step_rms=row[1],luminance_gain=row[3],new_dark_fraction=row[5])
                                        for row in choices],
                           clean_estimate_gain=local_increase,reverse_estimate_gain=local_opposite,
                           latent_step_rms=amount,gradient_l2=float(torch.linalg.vector_norm(gradient)),
                           gradient_peak=float(gradient.abs().max()))
        print(name,details[name],flush=True)
    np.savez_compressed(out/"real-gradients.npz", **{f'{name}/{layer}':values
                        for name,maps in measured.items() for layer,values in maps.items()})
    del pipe, original, edited, normalized, gradient, choices, near, opposite, transformed
    torch.cuda.empty_cache()
    return measured,details,int(t.item())


def fields(maps):
    """Combine selected gradient magnitudes using the same scale for each objective."""
    result={name:np.zeros((SIZE[1],SIZE[0]),dtype=np.float32) for name in maps}
    layer_weights={'up-fine':.48,'up-middle':.15,'up-coarse':.10,'bottleneck':.055,'entry':.085,'latent':.13}
    for layer,weight in layer_weights.items():
        level=max(float(np.percentile(m[layer],99.6)) for m in maps.values())
        for name, m in maps.items():
            spaced=np.asarray(Image.fromarray(m[layer]).resize(SIZE,Image.Resampling.BICUBIC))
            result[name] += weight*np.log1p(3*gaussian_filter(np.maximum(spaced,0),3.3)/max(level,1.e-15))/np.log(4)
    return result


def etch(field):
    rng=np.random.default_rng(6071)
    yy,xx=np.mgrid[0:SIZE[1],0:SIZE[0]]
    signal=np.sqrt(np.maximum(field-.034,0))
    ribs=(.13+.87*np.maximum(0.,np.cos(139*signal+.05*np.sin(yy*.21)*np.sin(xx*.23)))**3)
    density=ribs*np.clip(3.4*(signal-.092),0,.92)
    transfer=np.clip((signal-.07)*1.35,0,.9)
    paper=np.array([235.,225.,201.]) + rng.normal(0,1.2,field.shape)[...,None]
    color=np.array([22.,65.,77.])+(transfer**5)[...,None]*np.array([99.,9.,-28.])
    return Image.fromarray((paper*(1-density[...,None])+color*density[...,None]).clip(0,255).astype(np.uint8))


def prints(out,maps):
    PROMPT_ART=("Fine art etching of an abstract luminous root network and a topographic fingerprint, fine "
                "oxidized copper and deep indigo engraving on warm cream rag paper. Closely follow the "
                "reference silhouette and empty space. Delicate layered contours, subtle ink grain, no text.")
    ART_SEED=78230
    ART_STRENGTH=.59
    painter=model(StableDiffusionXLImg2ImgPipeline)
    painter.enable_model_cpu_offload()
    composites=fields(maps)
    for name,field in composites.items():
        drawing=etch(field)
        drawing.save(out/f"{name}-gradient-etching.png")
        drawn=painter(prompt=PROMPT_ART,negative_prompt="text, letters, moon, landscape, labels, picture frame",
                      image=drawing,strength=ART_STRENGTH,num_inference_steps=26,guidance_scale=5.9,eta=0.,
                      generator=torch.Generator().manual_seed(ART_SEED)).images[0].convert("RGB")
        drawn.save(out/f"{name}-sdxl-raw.png")
        # Protect the measured contours, and keep diffusion decoration inside their neighbourhood.
        hold=gaussian_filter(np.clip((field-.048)*5,0,1),6)
        draw_color=np.asarray(drawing,dtype=np.float32)
        model_color=np.asarray(drawn,dtype=np.float32)
        blend=.77*hold[...,None]
        final=draw_color*(1.-blend)+model_color*blend
        Image.fromarray(final.clip(0,255).astype(np.uint8)).save(out/f"{name}-print.png")
        print(f"Printed {name}",flush=True)
    return dict(seed=ART_SEED,prompt=PROMPT_ART,strength=ART_STRENGTH)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=(9271,9278))
    parser.add_argument("--trace",type=int)
    parser.add_argument("--moon",nargs=4,type=float)
    parser.add_argument("--reflection",nargs=4,type=float)
    args=parser.parse_args()
    if args.trace is None:
        prepare(args.out,args.seeds)
    else:
        if not args.moon or not args.reflection:
            parser.error("Tracing needs both region centres and radii")
        regions=dict(moon=args.moon,reflection=args.reflection)
        maps,details,t=fit_correction(args.out,args.trace,regions)
        report=dict(source_seed=args.trace,denoising_index=TRACE_STEP,ddim_timestep=t,regions=regions,
                    brightness=details)
        (args.out/"trace.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        report["prints"]=prints(args.out,maps)
        (args.out/"trace.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
