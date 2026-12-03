"""Couple the denoising of four silhouettes to the same closed turn sequence."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from scipy import ndimage

from depth_search import relief_geometry
from detail_orbits import compatible_forms, quality
from edit_feedback import condition
from guided_cycle import edit_region, pack
from orbit4 import build
from orbit_search import orbits
from search import depth_audit, poses, project
from shadow_sds import ShadowPrior


def prepared_masks(images,n,targets):
    normalized = []
    retain = []
    for image,target in zip(images,targets):
        crop = image.convert("L").crop((116,116,908,908)).resize((n,n),Image.Resampling.LANCZOS)
        initial = np.asarray(crop)<128
        components,count = ndimage.label(initial,np.ones((3,3),dtype=bool))
        if count:
            lengths = np.bincount(components.ravel())[1:]
            keep = lengths>=max(2,lengths.max()*.017)
            initial = np.r_[False,keep][components]
        fraction = float((initial&target).sum()/max(1,(initial|target).sum()))
        normalized.append(initial if fraction>=.64 else target)
        retain.append(fraction)
    return np.stack(normalized),retain


class Feasible:
    def __init__(self,meta):
        self.info = meta
        self.n = meta["n"]
        self.area = orbits(self.n)
        front,rear = [m[2] for m in meta["moves"][:2]]
        self.pred,self.depth = build(front,rear,[1,1,1,1],.92)
        self.materials,self.patterns,self.bias = compatible_forms(meta["moves"],meta["checkpoints"])

    def project(self,masks):
        bits = np.bitwise_or.reduce(pack(masks,self.area),axis=0)
        forms = self.depth[bits]
        return self.build_geometry(forms,masks)

    def retained_projection(self,edited,original):
        # Keep the target-defining original contour where the four denoisers
        # have begun to disagree. Still require a feasible set of turned parts.
        different = original.any(axis=0)&~original.all(axis=0)
        frontier = np.stack([ndimage.distance_transform_edt(~m)>2.7 for m in original])
        likelihood = .55*edited+.45*original
        radiometric = 1-2*likelihood+.24*(frontier&~original)
        radiometric = radiometric*(1+.35*different)
        matrix = radiometric.reshape(len(edited),-1)[:,self.area].transpose(1,0,2)
        orbit = matrix.reshape(len(self.area),-1).astype(np.float32)
        signed = orbit@self.patterns.T+self.bias
        chosen = self.materials[signed.argmin(axis=1)]
        return self.build_geometry(chosen,original)

    def build_geometry(self,forms,masks):
        layers = np.zeros((3,self.n*self.n),dtype=bool)
        for i,layer in enumerate(layers):
            layer[self.area] = ((forms[:,None]>>(4*i))&[1,2,4,8])!=0
        layers[1,self.n*self.n//2] = masks[:,self.n//2,self.n//2].sum()>=2
        body = relief_geometry(layers.reshape(3,self.n,self.n),self.n)
        states = poses(body,self.n,self.info["moves"])
        projected = np.stack([project(states[i],self.n) for i in self.info["checkpoints"]])
        return body,projected


class Coupled:
    def __init__(self,subjects,resolution,steps,strength):
        self.model = ShadowPrior(subjects,resolution,9967)
        self.size = resolution
        self.steps = steps
        self.strength = strength

    def encode(self,masks):
        result = []
        for mask in masks:
            image = condition(mask,mask.shape[0]).resize((self.size,self.size),Image.Resampling.BICUBIC)
            tensor = torch.from_numpy(np.asarray(image,dtype=np.float32)).permute(2,0,1)[None]/127.5-1
            code = self.model.vae.encode(tensor.cuda()).latent_dist.mode()*self.model.vae.config.scaling_factor
            result.append(code)
        return torch.cat(result)

    def decode(self,latents):
        scale = self.model.vae.config.scaling_factor
        output = []
        for pose in latents:
            image = self.model.vae.decode(pose[None].float()/scale).sample[0]
            values = ((image.permute(1,2,0).cpu().numpy()+1)*127.5).clip(0,255).astype(np.uint8)
            output.append(Image.fromarray(values).resize((1024,1024),Image.Resampling.BICUBIC))
        return output

    def edit(self,seed,arm,source,fixed,feasible,guide_strength):
        n = source.shape[1]
        trace = []
        generator = torch.Generator(device="cuda").manual_seed(seed)
        schedule = self.model.schedule
        schedule.set_timesteps(self.steps,device="cuda")
        timeline = schedule.timesteps[-max(5,int(self.steps*self.strength)):]
        encode = self.encode(source)
        noise = torch.randn(encode.shape,device="cuda",generator=generator)
        z = schedule.add_noise(encode,noise,timeline[:1]).half()
        stages = {len(timeline)//2,len(timeline)*3//4}
        for step,timestep in enumerate(timeline):
            estimated = []
            for i,latent in enumerate(z):
                pair = schedule.scale_model_input(latent[None].expand(2,-1,-1,-1),timestep)
                output = self.model.model(pair,timestep,self.model.text[i],added_cond_kwargs={
                    "text_embeds":self.model.pooled[i],"time_ids":self.model.time}).sample
                empty, prompt = output.chunk(2)
                estimated.append(empty+6.25*(prompt-empty))
            after = schedule.step(torch.cat(estimated),timestep,z,eta=0)
            z = after.prev_sample
            if arm!="plain" and step in stages and step+1<len(timeline):
                middle = self.decode(after.pred_original_sample)
                proposal,retention = prepared_masks(middle,n,source)
                if arm=="joint":
                    shadow = feasible.project(proposal)[1]
                elif arm=="anchored":
                    shadow = feasible.retained_projection(proposal,source)[1]
                else:
                    shadow = fixed
                target = self.encode(shadow)
                gates = []
                for mask,proof in zip(proposal,shadow):
                    touch = edit_region(mask,proof).resize((z.shape[-1],z.shape[-2]),Image.Resampling.BOX)
                    gates.append(np.asarray(touch,dtype=np.float32)/255)
                gate = torch.from_numpy(np.stack(gates)[:,None]).cuda()
                noise_scale = float(self.model.alphas[timeline[step+1]].sqrt())
                offset = (target-after.pred_original_sample.float())*gate*guide_strength*noise_scale
                z = (z.float()+offset).half()
                trace.append(dict(step=step,timestep=int(timestep),retention=retention,
                                  changed_mask_pixels=[int(c.sum()) for c in proposal^shadow]))
        return self.decode(z),trace


def compare(model,out,cases,resolution,steps,strength,guide_strength,arms):
    info = json.loads(model.with_suffix(".json").read_bytes())
    assert info.get("loop_state")==len(info["moves"])==4 and len(info["checkpoints"])==4
    with np.load(model) as data:
        source = data["targets"]
        fixed = data["shadows"]
    rig = Feasible(info)
    stage = Coupled(info["subjects"],resolution,steps,strength)
    out.mkdir(parents=True,exist_ok=True)
    report = []
    best = {}
    for j in range(cases):
        seed = 90100+j
        for arm in arms:
            start = time.perf_counter()
            target = out/f"{seed}-{arm}"
            target.mkdir(exist_ok=True)
            with torch.inference_mode():
                frames,trace = stage.edit(seed,arm,source,fixed,rig,guide_strength)
            for image,subject in zip(frames,info["subjects"]):
                image.save(target/f"{subject}.png")
            proposed,retention = prepared_masks(frames,info["n"],source)
            volume,observed = rig.project(proposed)
            against_prior = quality(observed,source)
            against_edits = quality(observed,proposed)
            row = dict(seed=seed,arm=arm,retention=retention,reference=against_prior,edited=against_edits,
                       guide=trace,seconds=round(time.perf_counter()-start,3))
            report.append(row)
            (target/"analysis.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
            rank = (min(against_prior["iou"]),np.mean(against_prior["distinguishing_iou"]))
            if arm not in best or rank>best[arm][0]:
                best[arm] = rank,volume,observed,proposed,row
            print(seed,arm,against_prior["iou"],against_edits["iou"],flush=True)
        (out/"trials.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    grid = Image.new("RGB",(928,201*(len(best)+1)+16),"#152025")
    labels = ImageDraw.Draw(grid)
    for i,(arm,group) in enumerate(best.items()):
        rank,body,seen,edited,row = group
        stem = out/f"{arm}-candidate"
        depth,audit = depth_audit(body,info["n"])
        meta = dict(info)
        meta.update(iou=row["reference"]["iou"],depth_states=audit,joint_generation=row)
        stem.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=body,targets=source,shadows=seen,edited_targets=edited,depth_shadows=depth)
        labels.text((10,201*(i+1)+7),arm,fill="#e7dbc0")
        for k,mask in enumerate(seen):
            img = Image.fromarray(np.where(mask,32,233).astype(np.uint8)).resize((185,185),Image.Resampling.NEAREST)
            grid.paste(img,(12+230*k,201*(i+1)+22))
    labels.text((10,7),"Reference targets and three generation arms",fill="#e7dbc0")
    for k,mask in enumerate(source):
        img = Image.fromarray(np.where(mask,32,233).astype(np.uint8)).resize((185,185),Image.Resampling.NEAREST)
        grid.paste(img,(12+230*k,22))
    grid.save(out/"comparison.png")
    groups = {}
    for label in best:
        seen = [r for r in report if r["arm"]==label]
        groups[label] = dict(reference_min_mean=float(np.mean([min(q["reference"]["iou"]) for q in seen])),
                             edited_min_mean=float(np.mean([min(q["edited"]["iou"]) for q in seen])),
                             best=best[label][-1])
    (out/"comparison.json").write_text(json.dumps(groups,indent=2),encoding="utf-8")
    print(json.dumps({k:{n:v for n,v in r.items() if n!="best"} for k,r in groups.items()}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--cases",type=int,default=8)
    p.add_argument("--resolution",type=int,default=512)
    p.add_argument("--steps",type=int,default=28)
    p.add_argument("--strength",type=float,default=.53)
    p.add_argument("--guide",type=float,default=.58)
    p.add_argument("--arms",nargs="+",choices=("plain","fixed","joint","anchored"),
                   default=["plain","fixed","joint"])
    a = p.parse_args()
    compare(a.model,a.out,a.cases,a.resolution,a.steps,a.strength,a.guide,a.arms)
