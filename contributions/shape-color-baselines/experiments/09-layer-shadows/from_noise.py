"""Generate four targets from pure noise while enforcing the same closed sculpture."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

from detail_orbits import quality
from guided_cycle import edit_region
from joint_denoise import Coupled, Feasible
from search import depth_audit


def stencil(images,n):
    silhouettes = []
    for image in images:
        photo = image.convert("L").crop((116,116,908,908)).resize((n,n),Image.Resampling.LANCZOS)
        values = np.asarray(photo)
        background = np.quantile(values,.84)
        bits = values < min(153,.66*background)
        groups,count = ndimage.label(bits,np.ones((3,3),dtype=bool))
        frequencies = np.bincount(groups.ravel())[1:]
        if count:
            bits = np.r_[False,frequencies>=max(3,frequencies.max()*.044)][groups]
        silhouettes.append(bits)
    return np.stack(silhouettes)


class Generated(Coupled):
    @torch.inference_mode()
    def sample(self,seed,base,rig,arm,gate_weight):
        schedule = self.model.schedule
        schedule.set_timesteps(self.steps,device="cuda")
        timeline = schedule.timesteps
        noise = torch.Generator(device="cuda").manual_seed(seed)
        z = torch.randn((len(base),4,self.size//8,self.size//8),device="cuda",generator=noise,dtype=torch.float16)
        z *= schedule.init_noise_sigma
        stages = {round(self.steps*x) for x in (.56,.70,.84)}
        notes = []
        last = None
        for step,tick in enumerate(timeline):
            estimates = []
            for i,latent in enumerate(z):
                same = schedule.scale_model_input(latent[None].expand(2,-1,-1,-1),tick)
                residual = self.model.model(same,tick,self.model.text[i],added_cond_kwargs={
                    "text_embeds":self.model.pooled[i],"time_ids":self.model.time}).sample
                uncond,text = residual.chunk(2)
                estimates.append(uncond+6.7*(text-uncond))
            transition = schedule.step(torch.cat(estimates),tick,z,eta=0)
            z = transition.prev_sample
            if arm == "plain" or step not in stages or step+1==len(timeline):
                continue
            proposed = stencil(self.decode(transition.pred_original_sample),rig.n)
            fractions = proposed.mean(axis=(1,2))
            if np.any((fractions<.045)|(fractions>.58)):
                notes.append(dict(step=step,skipped=True,foreground_fraction=fractions.tolist()))
                continue
            if arm == "stable" and last is not None:
                _, projected = rig.retained_projection(proposed,last)
            else:
                _, projected = rig.project(proposed)
            last = proposed
            decoded_target = self.encode(projected)
            patches = []
            for a,b in zip(proposed,projected):
                envelope = edit_region(a,b).resize((z.shape[-1],z.shape[-2]),Image.Resampling.BOX)
                patches.append(np.asarray(envelope,dtype=np.float32)/255)
            gate = torch.tensor(np.stack(patches)[:,None],device="cuda")
            mix = self.model.alphas[timeline[step+1]].sqrt()*gate_weight
            z = (z.float()+(decoded_target-transition.pred_original_sample.float())*gate*mix).half()
            notes.append(dict(step=step,foreground_fraction=fractions.tolist(),pixels_changed=(proposed^projected).sum(axis=(1,2)).tolist()))
        return self.decode(z),notes


def compare(model,out,cases,resolution,steps,strength,arms):
    info = json.loads(model.with_suffix(".json").read_bytes())
    if len(info["moves"])!=4 or info.get("loop_state")!=4:
        raise ValueError("Use the closed four-turn choreography")
    with np.load(model) as source:
        neutral = source["targets"]
    rig = Feasible(info)
    synthesis = Generated(info["subjects"],resolution,steps,1.)
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    dataset = []
    displayed = []
    for index in range(cases):
        seed = 97021+index
        initial = None
        for arm in arms:
            images,trace = synthesis.sample(seed,neutral,rig,arm,strength)
            candidate = stencil(images,rig.n)
            body,wall = rig.project(candidate)
            if arm == "plain":
                initial = candidate
            reference = quality(wall,neutral)
            common = quality(wall,initial if initial is not None else neutral)
            own = quality(wall,candidate)
            detail = dict(seed=seed,arm=arm,against_own=own,against_plain=common,against_prior_run=reference,
                          foreground=candidate.mean(axis=(1,2)).tolist(),guidance=trace)
            folder = out/f"{seed}-{arm}"
            folder.mkdir(exist_ok=True)
            for image,subject in zip(images,info["subjects"]):
                image.save(folder/f"{subject}.png")
            if len(body):
                depth,audit = depth_audit(body,rig.n)
                notes = dict(info,iou=own["iou"],labels=[f"{subject}-{seed}" for subject in info["subjects"]],
                             depth_states=audit,generated_from_noise=detail)
                np.savez_compressed(folder/"shape.npz",points=body,targets=candidate,shadows=wall,depth_shadows=depth)
                (folder/"shape.json").write_text(json.dumps(notes,indent=2),encoding="utf-8")
            rows.append(detail)
            dataset.append(dict(arm=arm,seed=seed,images=candidate,wall=wall))
            print(seed,arm,"within",own["iou"],"common",common["iou"],flush=True)
        (out/"trials.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    overview = {}
    for arm in arms:
        subset = [row for row in rows if row["arm"]==arm]
        overview[arm] = {key:float(np.mean([min(row[key]["iou"]) for row in subset]))
                         for key in ("against_own","against_plain","against_prior_run")}
        choice = max(subset,key=lambda row:min(row["against_own"]["iou"]))
        overview[arm]["best_seed"] = choice["seed"]
        displayed.append(next(row for row in dataset if row["arm"]==arm and row["seed"]==choice["seed"]))
    size = 138
    contact = Image.new("RGB",(8*size,185*len(arms)),"#202329")
    labels = ImageDraw.Draw(contact)
    for i,result in enumerate(displayed):
        left = f"{result['arm']} · {result['seed']} · SDXL outputs"
        labels.text((6,185*i+10),left,fill="#eee0c9")
        labels.text((4*size+6,185*i+10),"Same sculpture · cast shadows",fill="#eee0c9")
        for j,mask in enumerate(np.concatenate((result["images"],result["wall"]))):
            panel = Image.fromarray(np.where(mask,29,232).astype(np.uint8)).resize((size-12,size-12),Image.Resampling.NEAREST)
            contact.paste(panel,(6+j*size,185*i+40))
    contact.save(out/"comparison.png")
    (out/"comparison.json").write_text(json.dumps(overview,indent=2),encoding="utf-8")
    print(json.dumps(overview),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--cases",type=int,default=4)
    parser.add_argument("--resolution",type=int,default=512)
    parser.add_argument("--steps",type=int,default=26)
    parser.add_argument("--strength",type=float,default=.64)
    parser.add_argument("--arms",nargs="+",choices=("plain","joint","stable"),default=["plain","joint","stable"])
    args = parser.parse_args()
    if args.arms[0] != "plain" or len(args.arms) != len(set(args.arms)):
        parser.error("Run the plain control first, with no repeated arms")
    compare(args.model,args.out,args.cases,args.resolution,args.steps,args.strength,args.arms)
