"""Compare a frozen SDXL score prior against geometry-only shadow fitting."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from detail_orbits import quality
from optimize import hard_shadows, neighbors
from search import contact_sheet, depth_audit, lattice, pixel_ids, poses


DESCRIPTIONS = {"boat":"one sailboat with a wide hull and a clear triangular sail",
                "wave":"one curling ocean wave breaking above a wide solid base",
                "whale":"one whale with a broad body, a wide flipper and a forked tail",
                "bud":"one closed upright lotus bud with a short stem",
                "bloom":"one open lotus flower with a leafy crown and one short stem",
                "moth":"one front-facing moth with two broad wings and a small center body",
                "bird":"one bird in ascent with both wings extended and a forked tail"}


class ShadowPrior:
    def __init__(self,subjects,size,seed):
        from diffusers import DDIMScheduler, StableDiffusionXLPipeline
        self.size = size
        self.random = torch.Generator(device="cuda").manual_seed(seed)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",revision="462165984030d82259a11f4367a4eed129e94a7b",
            variant="fp16",torch_dtype=torch.float16,use_safetensors=True,local_files_only=True,
            add_watermarker=False)
        self.pipe.text_encoder.to("cuda")
        self.pipe.text_encoder_2.to("cuda")
        self.model = self.pipe.unet
        self.vae = self.pipe.vae
        self.model.requires_grad_(False).eval()
        self.vae.requires_grad_(False).eval()
        self.prompts = [f"An isolated flat black shadow of {DESCRIPTIONS.get(subject,subject)}, crisp bold vector silhouette on pure white background, large blank margins." for subject in subjects]
        negative = ["scene, photographic, texture, extraneous objects, frame, printed text, dark background, multiple shapes"]*len(subjects)
        with torch.no_grad():
            yes,no,pool_yes,pool_no = self.pipe.encode_prompt(self.prompts,device="cuda",negative_prompt=negative)
        self.text = torch.stack((no,yes),dim=1)
        self.pooled = torch.stack((pool_no,pool_yes),dim=1)
        self.time = torch.tensor([[size,size,0,0,size,size]]*2,device="cuda",dtype=torch.float16)
        self.pipe.text_encoder.to("cpu")
        self.pipe.text_encoder_2.to("cpu")
        self.vae.to(device="cuda",dtype=torch.float32)
        self.model.to("cuda")
        self.schedule = DDIMScheduler.from_config(self.pipe.scheduler.config)
        if self.schedule.config.prediction_type!="epsilon":
            raise ValueError("SDS update expects epsilon prediction")
        self.alphas = self.schedule.alphas_cumprod.to("cuda")

    def gradient(self,shadow,pose,logits):
        inner = round(self.size*.76)
        padding = (self.size-inner)//2
        mask = F.interpolate(shadow[None,None],size=(inner,inner),mode="bilinear",align_corners=False)
        tone = 0.96-1.86*mask
        paper = F.pad(tone,(padding,self.size-inner-padding,padding,self.size-inner-padding),value=.96)
        latent = self.vae.encode(paper.expand(-1,3,-1,-1)).latent_dist.mode()*self.vae.config.scaling_factor
        step = torch.randint(210,711,(1,),generator=self.random,device="cuda")
        noise = torch.randn(latent.shape,generator=self.random,device="cuda")
        alpha = self.alphas[step].reshape(1,1,1,1)
        with torch.no_grad():
            mixed = (alpha.sqrt()*latent.detach()+(1-alpha).sqrt()*noise).half()
            predict = self.model(mixed.expand(2,-1,-1,-1),step.expand(2),self.text[pose],
                                 added_cond_kwargs={"text_embeds":self.pooled[pose],"time_ids":self.time}).sample
            no,yes = predict.float().chunk(2)
            guided = no+5.5*(yes-no)
            latent_delta = (1-alpha)*(guided-noise)/latent.numel()
        gradient, = torch.autograd.grad(latent,logits,latent_delta,retain_graph=True)
        return gradient,int(step)


def sparse_start(points,projections,n,seed):
    """Cover the available reference rays while staying blind to a held-out target."""
    rng = np.random.default_rng(seed)
    dim,count = projections.shape
    active = np.zeros(count,dtype=bool)
    wall = np.zeros((dim,n*n),dtype=bool)
    cost = np.sum((points/(n*.5))**2,axis=1)*.015 + rng.uniform(0,.05,count)
    row = np.arange(dim)
    while True:
        blank = ~np.take_along_axis(wall,projections,axis=1)
        reward = blank.sum(axis=0)-cost
        best = int(reward.argmax())
        if reward[best]<=0:
            break
        active[best] = True
        wall[row,projections[:,best]] = True
    return active


def fit(model,out,steps,size,seed,prior_weight,every,held_out):
    info = json.loads(model.with_suffix(".json").read_bytes())
    with np.load(model) as data:
        start,targets = data["points"],data["targets"]
    n = info["n"]
    locations = lattice(n)
    journey = poses(locations,n,info["moves"])
    anchors = info["checkpoints"]
    coords = np.stack([pixel_ids(journey[k],n) for k in anchors])
    occupied = np.zeros(n**3,dtype=bool)
    occupied[np.ravel_multi_index((start+n//2).T,(n,)*3)] = True
    gt = targets.reshape(len(targets),-1)
    trusted = len(targets)-int(held_out)
    known = np.take_along_axis(gt[:trusted],coords[:trusted],axis=1)
    if held_out:
        selected = known.all(axis=0)
        occupied[:] = False
        occupied[selected] = sparse_start(locations[selected],coords[:trusted,selected],n,seed)
        start = locations[occupied]
    else:
        selected = (known.sum(axis=0)>=trusted-1)|occupied
    points = locations[selected]
    indices = torch.from_numpy(coords[:,selected]).to("cuda",dtype=torch.long)
    target = torch.from_numpy(gt[:trusted]).to("cuda",dtype=torch.float32)
    f,t = [torch.from_numpy(p).to("cuda",dtype=torch.long) for p in neighbors(points,n)]
    logits = torch.nn.Parameter(torch.where(torch.from_numpy(occupied[selected]).cuda(),.95,-7.35))
    base = hard_shadows(start,n,info["moves"],anchors)
    control = quality(base,targets)
    best = float(min(control["iou"][:trusted])),float(np.mean(control["iou"][:trusted])),start,base,None
    driver = torch.optim.Adam([logits],lr=.085)
    foreground = target.sum(dim=1)
    timer = time.perf_counter()
    prior = ShadowPrior(info["subjects"],size,seed) if prior_weight else None
    torch.cuda.reset_peak_memory_stats()
    trace = []
    episodes = 0
    unseen = None
    for step in range(1,steps+1):
        density = F.softplus(logits)
        ray = torch.zeros((len(targets),n*n),device="cuda").scatter_add_(1,indices,density.expand(len(targets),-1))
        opacity = -torch.expm1(-ray)
        hit = (opacity[:trusted]*target).sum(dim=1)
        union = foreground+(opacity[:trusted]*(1-target)).sum(dim=1)
        iou = hit/union
        gap = 1-iou
        physical = gap.mean()+.6*gap.max()+.14*(logits[f].sigmoid()-logits[t].sigmoid()).abs().mean()
        if held_out:
            expected_size = foreground.mean()/(n*n)
            current_size = opacity[-1].mean()
            physical = physical+.33*(current_size-expected_size).abs()+.018*logits.sigmoid().mean()
        guidance = None
        if prior is not None and step%every==0:
            pose = len(targets)-1 if held_out else episodes%len(targets)
            prior_grad,sample = prior.gradient(opacity[pose].reshape(n,n),pose,logits)
            base_grad, = torch.autograd.grad(physical,logits)
            norm = torch.linalg.vector_norm(prior_grad)
            scale = torch.linalg.vector_norm(base_grad)/norm.clamp_min(1e-8)
            logits.grad = base_grad+prior_weight*scale.clamp(max=24.)*prior_grad
            episodes += 1
            guidance = dict(pose=pose,timestep=sample,raw_grad_norm=float(norm),applied_scale=float(scale.clamp(max=24.)))
        else:
            driver.zero_grad(set_to_none=True)
            physical.backward()
        driver.step()
        if step%30==0 or step==steps:
            values = logits.detach().cpu().numpy()
            for cutoff in (-1.35,-.8,-.25,.25,.70,1.25,1.75):
                piece = points[values>=cutoff]
                if not len(piece):
                    continue
                masks = hard_shadows(piece,n,info["moves"],anchors)
                item = quality(masks,targets)["iou"]
                key = float(min(item[:trusted])),float(np.mean(item[:trusted]))
                if key>best[:2]:
                    best = *key,piece,masks,cutoff
                if held_out and step==steps:
                    # The known views are controlled, and the final readout
                    # picks a size prior rather than scoring the withheld mask.
                    desired = float(np.mean(targets[:trusted].sum(axis=(1,2))))
                    closeness = 1-abs(masks[-1].sum()-desired)/(n*n)
                    final_key = (float(min(item[:trusted]))+.55*closeness, float(np.mean(item[:trusted])))
                    if unseen is None or final_key>unseen[:2]:
                        unseen = *final_key,piece,masks,cutoff
            event = dict(step=step,loss=float(physical.detach()),accepted_min=best[0],score_gradient=guidance)
            trace.append(event)
            print(event,flush=True)
    _,_,chosen,seen,cutoff = unseen if held_out and unseen is not None else best
    results = quality(seen,targets)
    all_depth,diversity = depth_audit(chosen,n)
    model_info = dict(info)
    model_info.update(iou=results["iou"],depth_states=diversity,prior_experiment=dict(
        prior_weight=prior_weight,updates=episodes,seed=seed,conditioning_size=size,steps=steps,interval=every,
        guidance_scale=5.5,held_out_last_mask=held_out,cutoff=cutoff,prompt=prior.prompts if prior else None,quality=results,
        initial=control,trace=trace,gb_peak_reserved=torch.cuda.max_memory_reserved()/1024**3,
        elapsed_seconds=round(time.perf_counter()-timer,2)))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(model_info,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=chosen,targets=targets,shadows=seen,depth_shadows=all_depth)
    contact_sheet(targets,seen,n,info.get("labels",info["subjects"]),out.with_suffix(".png"),info["subjects"])
    print(json.dumps(results),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=480)
    p.add_argument("--size",type=int,default=512)
    p.add_argument("--seed",type=int,default=9947)
    p.add_argument("--weight",type=float,default=.28)
    p.add_argument("--every",type=int,default=3)
    p.add_argument("--held-out-last",action="store_true")
    a = p.parse_args()
    fit(a.model,a.out,a.steps,a.size,a.seed,a.weight,a.every,a.held_out_last)
