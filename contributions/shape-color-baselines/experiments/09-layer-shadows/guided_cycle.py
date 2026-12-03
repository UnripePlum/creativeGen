"""Compare ordinary SDXL edits to masked latent corrections along a feasible cycle."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from depth_search import relief_geometry
from detail_orbits import quality
from edit_feedback import condition, decode
from orbit4 import build, iou_bits
from orbit_search import orbits
from search import contact_sheet, depth_audit, metrics, poses, project


PHASES = {"bud":"closed flower bud", "bloom":"open lotus blossom", "moth":"moth with spread wings",
          "bird":"bird in ascent", "book":"open book", "fold":"origami boat", "plane":"paper dart",
          "crane":"origami crane"}


def load_pipeline():
    from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline
    pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",revision="462165984030d82259a11f4367a4eed129e94a7b",
        variant="fp16",torch_dtype=torch.float16,use_safetensors=True,local_files_only=True,
        add_watermarker=False)
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def encoded(pipeline,images):
    pipeline.vae.to(dtype=torch.float32)
    pixel = pipeline.image_processor.preprocess(images).to("cuda",dtype=torch.float32)
    with torch.no_grad():
        hidden = pipeline.vae.encode(pixel).latent_dist.mode()*pipeline.vae.config.scaling_factor
    pipeline.vae.to(dtype=torch.float16)
    return hidden.to("cpu",dtype=torch.float16).split(1)


def edit_region(target,geometry):
    differing = target^geometry
    boundary = ndimage.binary_dilation(target,iterations=3) ^ ndimage.binary_erosion(target,iterations=3)
    nearby = ndimage.gaussian_filter(ndimage.binary_dilation(differing).astype(np.float32),.8)
    # Protect confidently interior details and blank background.
    result = nearby*(.28+.72*boundary)
    canvas = Image.new("L",(1024,1024),0)
    coarse = Image.fromarray(np.rint(result*255).astype(np.uint8))
    canvas.paste(coarse.resize((792,792),Image.Resampling.BICUBIC),(116,116))
    return canvas


def generate(spec,targets,shadows,out,seeds,strength,weight):
    pipeline = load_pipeline()
    for i,subject in enumerate(spec["subjects"]):
        positive = f"A single {PHASES.get(subject,subject)}, filled black vector silhouette on plain white. Preserve its character and proportions, flat opaque stencil, no texture."
        negative = "photograph, background texture, text, multiple shapes, repeating pattern, soft gray foreground, holes"
        images = [condition(mask,spec["n"]) for mask in (targets[i],shadows[i])]
        raw,feasible = encoded(pipeline,images)
        region = edit_region(targets[i],shadows[i])
        region.save(out/f"{subject}-guidance-mask.png")
        images[0].save(out/f"{subject}-original-condition.png")
        images[1].save(out/f"{subject}-physical-condition.png")
        shape = (raw.shape[-1], raw.shape[-2])
        gate = torch.from_numpy(np.asarray(region.resize(shape,Image.Resampling.BOX),dtype=np.float32)/255)[None,None]
        correction = (feasible-raw)*gate
        for trial in range(seeds):
            seed = 9800+i*20+trial
            for arm in ("standard", "ray-guided"):
                path = out/f"{subject}-{arm}-{seed}.png"
                metadata = path.with_suffix(".json")
                if path.exists() and metadata.exists():
                    continue
                events = []

                def after_step(pipe,step,timestep,tensors):
                    latent = tensors["latents"]
                    actual_steps = pipe.num_timesteps
                    index = int(timestep)
                    phase = (step+1)/actual_steps
                    scale = (weight/actual_steps)*(1.7-phase) if arm=="ray-guided" and phase<.93 else 0.
                    if scale:
                        schedule = pipe.scheduler.timesteps
                        at = int((schedule==timestep).nonzero()[0])
                        next_step = int(schedule[at+1]) if at+1<len(schedule) else 0
                        keep = float(pipe.scheduler.alphas_cumprod[next_step].sqrt())
                        latent = latent+(correction*scale*keep).to(device=latent.device,dtype=latent.dtype)
                    events.append(dict(timestep=index,strength=scale))
                    return dict(latents=latent)

                image = pipeline(image=raw,prompt=positive,negative_prompt=negative,strength=strength,
                                 num_inference_steps=24,guidance_scale=6.5,eta=0,
                                 generator=torch.Generator(device="cpu").manual_seed(seed),
                                 callback_on_step_end=after_step).images[0]
                image.save(path)
                metadata.write_text(json.dumps(dict(subject=subject,arm=arm,seed=seed,prompt=positive,
                        negative_prompt=negative,denoise_strength=strength,guidance_weight=weight,
                        events=events),indent=2),encoding="utf-8")
                print(path.name,len(events),flush=True)


def pack(masks,area):
    return ((masks.reshape(len(masks),-1)[:,area]*[1,2,4,8]).sum(axis=2).astype(np.uint16)
            << (4*np.arange(len(masks),dtype=np.uint16))[:,None])


def assess(spec,targets,shadows,out):
    n = spec["n"]
    area = orbits(n)
    front,rear = (action[2] for action in spec["moves"][:2])
    options = [(weights,cost,*build(front,rear,weights,cost)) for weights in ([1,1,1,1],[1.1,1.2,1.1,1])
               for cost in (.75,1.,1.35)]
    reference_bits = np.bitwise_or.reduce(pack(targets,area),axis=0)
    summary = dict(baseline=quality(shadows,targets))
    for arm in ("standard","ray-guided"):
        pools = []
        for i,subject in enumerate(spec["subjects"]):
            group = []
            for path in sorted(out.glob(f"{subject}-{arm}-98*.png")):
                if not path.with_suffix(".json").is_file():
                    continue
                try:
                    mask,retention = decode(path,n,targets[i])
                except ValueError:
                    continue
                if retention>=.65:
                    bits = pack(mask[None],area)[0]<<(4*i)
                    group.append((path.name,mask,retention,bits))
            pools.append(group)
        trials = 0
        best = None
        for group in product(*pools):
            bits = np.bitwise_or.reduce([one[3] for one in group])
            for weights,cost,memo,forms in options:
                trials += 1
                seen = memo[bits]
                v = iou_bits(reference_bits,seen)
                rank = (*v,*iou_bits(bits,seen))
                if best is None or rank>best[0]:
                    best = rank,group,forms[bits],weights,cost
        summary[arm] = dict(eligible=[len(p) for p in pools],candidate_fits=trials)
        if best is None:
            continue
        _,group,placed,weights,cost = best
        layers = np.zeros((3,n*n),dtype=bool)
        for i,layer in enumerate(layers):
            layer[area] = ((placed[:,None]>>(4*i)) & [1,2,4,8])!=0
        edited = np.stack([g[1] for g in group])
        layers[1,n*n//2] = edited[:,n//2,n//2].sum()>=2
        pieces = relief_geometry(layers.reshape(3,n,n),n)
        frames = poses(pieces,n,spec["moves"])
        seen = np.stack([project(frames[i],n) for i in spec["checkpoints"]])
        memo,audit = depth_audit(pieces,n)
        names = [g[0] for g in group]
        report = dict(original=quality(seen,targets), edited_iou=metrics(seen,edited).tolist(),
                      labels=names,retention=[g[2] for g in group],weights=weights,false_cost=cost)
        summary[arm]["winner"] = report
        recorded = dict(spec)
        recorded.update(iou=report["original"]["iou"],labels=names,depth_states=audit,latent_guidance=report)
        stem = out/f"{arm}-winner"
        stem.with_suffix(".json").write_text(json.dumps(recorded,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=pieces,targets=targets,edited_targets=edited,shadows=seen,depth_shadows=memo)
        contact_sheet(targets,seen,n,names,stem.with_suffix(".png"),spec["subjects"])
    (out/"comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seeds",type=int,default=5)
    parser.add_argument("--strength",type=float,default=.38)
    parser.add_argument("--weight",type=float,default=.85)
    parser.add_argument("--compare-only",action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.model.with_suffix(".json").read_bytes())
    assert len(spec["checkpoints"])==4 and spec.get("loop_state")==4
    with np.load(args.model) as archive:
        targets,shadows = archive["targets"],archive["shadows"]
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.compare_only:
        generate(spec,targets,shadows,args.out,args.seeds,args.strength,args.weight)
    assess(spec,targets,shadows,args.out)
