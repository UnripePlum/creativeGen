"""Test whether SDXL image-to-image improves the fit of silhouettes to a fixed turn sequence."""

import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from search import contact_sheet, depth_audit, fit_exact, fit_relaxed, lattice, metrics, pixel_ids, poses, project


def condition(mask,n):
    """Upscale a full wall mask without changing its coordinate frame."""
    image = Image.fromarray(np.round(250-231*mask).astype(np.uint8))
    side = 792
    canvas = Image.new("RGB",(1024,1024),(250,250,250))
    canvas.paste(image.resize((side,side),Image.Resampling.BICUBIC).convert("RGB"),((1024-side)//2,)*2)
    return canvas


def generate(parent,out,edits,strength):
    import torch
    from diffusers import DDIMScheduler,StableDiffusionXLImg2ImgPipeline

    info=json.loads(parent.with_suffix(".json").read_bytes())
    with np.load(parent) as data:
        masks,shadows=data["targets"],data["shadows"]
    out.mkdir(parents=True,exist_ok=True)
    model=StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        revision="462165984030d82259a11f4367a4eed129e94a7b",
        variant="fp16",torch_dtype=torch.float16,use_safetensors=True,
        local_files_only=True,add_watermarker=False)
    model.scheduler=DDIMScheduler.from_config(model.scheduler.config)
    model.enable_model_cpu_offload()
    model.set_progress_bar_config(disable=True)
    for i,subject in enumerate(info["subjects"]):
        prompts=f"A single clearly recognizable {subject} in side profile, solid black flat vector silhouette on an entirely white background, centered, keep the shape and size of the supplied icon."
        negative="texture, scenic background, gray, photorealistic, repeated pattern, drop shadow, text, multiple objects"
        inputs={"direct":condition(masks[i],info["n"]),
                "consensus":condition(.66*shadows[i]+.34*masks[i],info["n"])}
        for arm,image in inputs.items():
            image.save(out/f"{subject}-{arm}-condition.png")
        for e in range(edits):
            seed=9310+i*10+e
            for arm,image in inputs.items():
                path=out/f"{subject}-{arm}-{seed}.png"
                if path.exists():
                    continue
                steps=[]
                def record_step(pipe,step,timestep,options):
                    steps.append(int(timestep))
                    return options
                start=time.perf_counter()
                result=model(image=image,prompt=prompts,negative_prompt=negative,strength=strength,
                             num_inference_steps=24,guidance_scale=6.5,eta=0,
                             generator=torch.Generator(device="cpu").manual_seed(seed),
                             callback_on_step_end=record_step).images[0]
                result.save(path)
                path.with_suffix(".json").write_text(json.dumps(dict(seed=seed, arm=arm,subject=subject,
                        strength=strength, prompt=prompts,negative_prompt=negative,steps=steps,
                        elapsed_s=round(time.perf_counter()-start,2)),indent=2),encoding="utf-8")
                print(subject,arm,seed,len(steps),flush=True)


def decode(path,n,original):
    with Image.open(path) as image:
        gray=np.asarray(image.convert("L").crop((116,116,908,908)).resize((n,n),Image.Resampling.LANCZOS))
    black=gray<128
    components,count=ndimage.label(black,np.ones((3,3),dtype=bool))
    if not count:
        raise ValueError(path.name)
    sizes=np.bincount(components.ravel())[1:]
    keep=sizes>=max(2,sizes.max()*.04)
    mask=np.r_[False,keep][components]
    score=np.count_nonzero(mask&original)/np.count_nonzero(mask|original)
    return mask,score


def compare(parent,out):
    info=json.loads(parent.with_suffix(".json").read_bytes())
    n=info["n"]
    with np.load(parent) as data:
        original=data["targets"].copy()
        original_shadows=data["shadows"].copy()
    points=lattice(n)
    positions=poses(points,n,info["moves"])
    ids=np.stack([pixel_ids(positions[i],n) for i in info["checkpoints"]],axis=1)
    index,inverse=np.unique(ids,axis=0,return_inverse=True)
    index=index.T.copy()
    summary=dict(initial=metrics(original_shadows,original).tolist())
    for arm in ("direct","consensus"):
        pools=[]
        for i,subject in enumerate(info["subjects"]):
            group=[]
            for path in sorted(out.glob(f"{subject}-{arm}-9*.png")):
                if not path.with_suffix(".json").exists():
                    continue
                silhouette,retain=decode(path,n,original[i])
                if retain>=.65:
                    group.append((path,silhouette,retain))
            pools.append(group)
        candidates=[]
        for chosen in itertools.product(*pools):
            sources,masks,retained=zip(*chosen)
            masks=np.stack(masks)
            hard,observed,_=fit_exact(index,masks,n)
            candidates.append((float(metrics(observed,masks).min()),sources,masks,retained))
        candidates.sort(key=lambda row:row[0],reverse=True)
        summary[arm]=dict(eligible=[len(p) for p in pools],combinations=len(candidates))
        best=None
        for _,source,masks,retained in candidates[:9]:
            hard,_,allowed=fit_exact(index,masks,n)
            fit=fit_relaxed(index,allowed,hard.copy(),masks,n,.12)
            voxels=points[fit[inverse]]
            moved=poses(voxels,n,info["moves"])
            observed=np.stack([project(moved[i],n) for i in info["checkpoints"]])
            matching=metrics(observed,masks)
            control=metrics(observed,original)
            item=dict(edited_target_iou=matching.tolist(), original_target_iou=control.tolist(),
                      edit_retention=retained,source=[p.name for p in source])
            weight=(float(control.min()),float(control.mean()),float(matching.mean()))
            if best is None or weight>best[0]:
                best=(weight,item,voxels,masks,observed)
        if best is not None:
            _,item,voxels,masks,observed=best
            summary[arm]["chosen"]=item
            contact_sheet(masks,observed,n,item["source"],out/f"{arm}-targets.png",info["subjects"])
            depth,audit=depth_audit(voxels,n)
            proposal=dict(**info)
            proposal.update(iou=item["edited_target_iou"],labels=item["source"],
                            original_target_iou=item["original_target_iou"],depth_states=audit)
            np.savez_compressed(out/f"{arm}-candidate.npz",points=voxels,targets=masks,
                                shadows=observed, depth_shadows=depth, original_targets=original)
            (out/f"{arm}-candidate.json").write_text(json.dumps(proposal,indent=2),encoding="utf-8")
    (out/"comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--edits",type=int,default=5)
    parser.add_argument("--strength",type=float,default=.34)
    parser.add_argument("--compare-only",action="store_true")
    args=parser.parse_args()
    if not args.compare_only:
        generate(args.model,args.out,args.edits,args.strength)
    compare(args.model,args.out)
