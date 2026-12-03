"""Rank accidental silhouettes with the frozen generator's conditional noise residual."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from shadow_sds import ShadowPrior


CAPTIONS = {
    "bat": "one bat flying with broad wings and pointed ears",
    "moon": "one thin crescent moon with two pointed ends",
    "octopus": "one octopus with an oval head and many curved tentacles",
    "boat": "one triangular sailboat with a low hull",
    "wave": "one high crest of a curling ocean wave",
    "whale": "one curved breaching whale showing its tail flukes",
    "dancer": "one contemporary dancer lifting both arms far above the head",
    "moth": "one front-facing nocturnal moth with large butterfly wings",
    "coral": "one asymmetrical fan of curving coral branches",
    "lantern": "one old lantern with an arched handle and a tall body",
    "bird": "one diving bird in profile with its wings outstretched",
    "flame": "one irregular flame with a tall curling tongue",
}


@torch.inference_mode()
def score(prior,masks,tries,seed,batch):
    w = prior.size
    rim = round(w*.12)
    fg = torch.as_tensor(masks,device="cuda",dtype=torch.float32)[:,None]
    framed = F.interpolate(fg,(w-2*rim,w-2*rim),mode="bilinear",align_corners=False)
    framing = F.pad(.96-1.85*framed,(rim,)*4,value=.96)
    encodings = torch.cat([prior.vae.encode(image.expand(-1,3,-1,-1)).latent_dist.mode()
                           for image in framing.split(3)])*prior.vae.config.scaling_factor
    text = prior.text[:,1]
    pooled = prior.pooled[:,1]
    noise_seeds = torch.Generator(device="cuda").manual_seed(seed)
    stages = np.linspace(260,670,tries,dtype=int)
    noise = torch.randn((tries,*encodings.shape[1:]),device="cuda",generator=noise_seeds)
    outputs = []
    for i,latent in enumerate(encodings):
        names = []
        for vertex,timestep in enumerate(stages):
            base = prior.alphas[timestep]
            epsilon = noise[vertex]
            frame = (base.sqrt()*latent+(1-base).sqrt()*epsilon).half()
            residual = []
            for first in range(0,len(text),batch):
                z = text[first:first+batch]
                pool = pooled[first:first+batch]
                count = len(z)
                tick = torch.full((count,),int(timestep),device="cuda",dtype=torch.long)
                prediction = prior.model(frame[None].expand(count,-1,-1,-1),tick,z,
                                         added_cond_kwargs=dict(text_embeds=pool,time_ids=prior.time[:1].expand(count,-1))).sample
                residual.extend(((prediction.float()-epsilon[None])**2).mean(dim=(1,2,3)).cpu().tolist())
            names.append(residual)
        outputs.append(names)
        if (i+1)%12==0:
            print("screen masks scored",i+1,flush=True)
    return np.asarray(outputs)


def board(masks,assignment,labels,out):
    canvas = Image.new("RGB",(1120,735),"#171e22")
    title = ImageDraw.Draw(canvas)
    title.text((18,13),"Six unusual states proposed by the frozen image model",fill="#eddec4")
    for k,j in enumerate(assignment):
        row,col = divmod(k,3)
        x,y = 22+367*col,40+345*row
        panel = Image.fromarray(np.where(masks[j],33,230).astype(np.uint8)).resize((282,282),Image.Resampling.NEAREST)
        canvas.paste(panel,(x,y))
        title.text((x,y+291),labels[j],fill="#eddec4")
    canvas.save(out)


def main(model,out,resolution,tries,batch,limit,seed):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    subjects = spec["subjects"]
    tags = list(CAPTIONS)
    expected = np.array([tags.index(name) for name in subjects])
    with np.load(model) as archive:
        original,rendered,depths = (archive[key] for key in ("targets","shadows","depth_shadows"))
    rng = np.random.default_rng(seed)
    indexes = np.sort(rng.choice(len(depths),min(limit,len(depths)),replace=False))
    samples = np.concatenate((original,rendered,depths[indexes]))
    prior = ShadowPrior(list(CAPTIONS.values()),resolution,seed)
    losses = score(prior,samples,tries,seed,batch)
    summed = losses.mean(axis=1)
    ranks = summed.argsort(axis=1)
    best = ranks[:,0]
    gap = summed[np.arange(len(samples)),ranks[:,1]]-summed[np.arange(len(samples)),best]
    calibration = []
    known = len(subjects)
    for i,name in enumerate(subjects):
        calibration.append(dict(reference=name, generated_rank=(int(np.where(ranks[i]==expected[i])[0][0])+1),
                                physical_rank=(int(np.where(ranks[i+known]==expected[i])[0][0])+1),
                                generated_top=tags[best[i]],physical_top=tags[best[i+known]]))
    alternatives = []
    marker = []
    for offset, state in enumerate(indexes,start=2*known):
        coordinates = tuple(int(j) for j in np.unravel_index(state,(4,4,4)))
        row = dict(index=int(state),angles=[q*90 for q in coordinates],top=tags[best[offset]],
                   best_three=[tags[j] for j in ranks[offset,:3]],residual_margin=float(gap[offset]))
        alternatives.append(row)
        marker.append(f"{coordinates} / {row['top']} / candidate {state}")
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"residuals.npz",losses=losses,known=expected,depth_indices=indexes)
    chosen = []
    for j in np.argsort(-gap[2*known:]):
        if alternatives[j]["top"] in {alternatives[k]["top"] for k in chosen}:
            continue
        chosen.append(j)
        if len(chosen)==6:
            break
    board(depths[indexes],chosen,marker,out/"discovery.png")
    report = dict(captions=CAPTIONS,resolution=resolution,noise_tries=tries,reference_checks=calibration,
                  generated_top_one=int(np.count_nonzero(best[:known]==expected)),
                  physical_top_one=int(np.count_nonzero(best[known:2*known]==expected)),
                  candidate_states=alternatives,shortlist=[alternatives[j] for j in chosen])
    (out/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("captions","candidate_states")}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--resolution",type=int,default=512)
    parser.add_argument("--tries",type=int,default=3)
    parser.add_argument("--batch",type=int,default=3)
    parser.add_argument("--limit",type=int,default=64)
    parser.add_argument("--seed",type=int,default=93798)
    args = parser.parse_args()
    main(args.model,args.out,args.resolution,args.tries,args.batch,args.limit,args.seed)
