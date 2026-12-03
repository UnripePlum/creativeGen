"""Generate paired SDXL proposals for the middle of a single physical turn."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline
from scipy import ndimage

from edit_feedback import condition
from motion_fit import HELD_ANGLES, TRAIN_ANGLES, continuous, ray_map, suggested_path
from search import metrics


MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
NEGATIVE = "photo, landscape, horizon, text, frame, border, pattern, texture, gray background, scattered dots, multiple images"


def prompt(t):
    if t < .34:
        detail = "a tall tilted sail curling inwards at its upper tip like a breaking wave, the hull solid and low"
    elif t < .67:
        detail = "a breaking wave growing from the hull of a small sailboat, the sail curling inward in a broad C with an open white hollow"
    else:
        detail = "one breaking ocean wave curling into a generous white opening, with a trace of a small sailboat hull merged into its base"
    return f"A single flat black papercut silhouette of {detail}. Maintain the framing and approximate contour. Pure blank white background."


def mask_from_image(img, n):
    crop = img.convert("L").resize((1024,1024), Image.Resampling.LANCZOS).crop((116,116,908,908))
    mask = np.asarray(crop.resize((n,n), Image.Resampling.LANCZOS)) < 130
    labels, count = ndimage.label(mask, np.ones((3,3), dtype=bool))
    lengths = np.bincount(labels.ravel(), minlength=count+1)[1:]
    if count:
        mask = np.r_[False, lengths >= max(3, lengths.max()*.025)][labels]
    return mask


def cast(points, n, turn, t):
    ids, weights = ray_map(continuous(points, n, turn, t), n)
    return np.bincount(ids, weights, minlength=n*n+1)[:n*n].reshape(n,n) >= .50


def prepare(model, out, cases, resolution, strength):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    if info["subjects"][:2] != ["boat", "wave"] or info["checkpoints"][1] != 1:
        raise ValueError("The first front-layer turn must transform a sailboat into a wave")
    with np.load(model) as data:
        shape, targets = data["points"], data["targets"]
    out.mkdir(parents=True, exist_ok=True)
    parameters = dict(model=MODEL, revision=REVISION, shape=str(model), resolution=resolution, strength=strength,
                      steps=27, guidance=6., candidates_per_angle=cases, train_seed_base=94520,
                      test_seed_base=95620, negative=NEGATIVE)
    config = out/"generation.json"
    if config.exists() and json.loads(config.read_bytes()) != parameters:
        raise ValueError("Use a fresh output folder for new generation settings")
    config.write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    model_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL, revision=REVISION, variant="fp16", torch_dtype=torch.float16, local_files_only=True,
        add_watermarker=False, use_safetensors=True)
    model_pipe.scheduler = DDIMScheduler.from_config(model_pipe.scheduler.config)
    model_pipe.enable_model_cpu_offload()
    model_pipe.set_progress_bar_config(disable=True)
    fitting = {}
    record = []
    contact = []
    for split, angles, start_seed in (("train",TRAIN_ANGLES,94520), ("test",HELD_ANGLES,95620)):
        standard = suggested_path(targets,angles)
        fitting[split] = {"direct":[], "projected":[], "consensus":[]}
        for index, (t, outline) in enumerate(zip(angles,standard)):
            rays = cast(shape,n,info["moves"][0],t)
            source_masks = {"direct": outline, "projected": .47*outline+.53*rays}
            covariates = {}
            for arm, base in source_masks.items():
                initial = condition(base,n).resize((resolution,resolution),Image.Resampling.LANCZOS)
                generated = []
                for repeat in range(cases):
                    seed = start_seed+index*cases+repeat
                    path = out/f"{split}-{int(t*100):02d}-{arm}-{seed}.png"
                    if not path.exists():
                        image = model_pipe(image=initial, prompt=prompt(t), negative_prompt=NEGATIVE,
                                           strength=strength, num_inference_steps=27, guidance_scale=6., eta=0.,
                                           generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
                        image.save(path)
                    with Image.open(path) as image:
                        proposal = mask_from_image(image,n)
                    retention = metrics(proposal[None],outline[None])[0]
                    screen_area = proposal.sum()/outline.sum()
                    accept = bool(retention >= .58 and .75 < screen_area < 1.24)
                    record.append(dict(split=split, angle=t*90, arm=arm, seed=seed, retention=float(retention),
                                       area_fraction=float(screen_area), accepted=accept, file=path.name))
                    if accept:
                        generated.append(proposal)
                    print(split, f"{t*90:.1f}", arm, seed, round(retention,3), accept, flush=True)
                covariates[arm] = generated
                voted = np.mean(generated,axis=0) if generated else outline
                fitting[split][arm].append((.74*voted+.26*outline)>=.50)
            both = covariates["direct"] + covariates["projected"]
            consensus = np.mean(both,axis=0) if both else outline
            fitting[split]["consensus"].append((.78*consensus+.22*outline)>=.50)
            contact.append((split,t,outline,fitting[split]["direct"][-1],fitting[split]["projected"][-1],rays))

    image = Image.new("RGB",(672,len(contact)*132+32),"#22242a")
    draw = ImageDraw.Draw(image)
    for i,name in enumerate(("Contour", "SDXL direct", "SDXL + ray guide","Original ray cast")):
        draw.text((112+138*i,8),name,fill="#eee0c8")
    for i,(split,t,*shadows) in enumerate(contact):
        draw.text((6,48+i*132),f"{split} {t*90:.1f}°",fill="#eee0c8")
        for k, mask in enumerate(shadows):
            tile = Image.fromarray(np.where(mask,25,231).astype(np.uint8)).resize((122,122),Image.Resampling.NEAREST)
            image.paste(tile,(112+k*138,i*132+27))
    image.save(out/"comparison.png")
    np.savez_compressed(out/"guides.npz", training_angles=TRAIN_ANGLES,test_angles=HELD_ANGLES,
                        target_endpoints=targets[:2],
                        **{f"{k}_{arm}":values for k,arms in fitting.items() for arm,values in arms.items()})
    (out/"trials.json").write_text(json.dumps(record,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--cases",type=int,default=3)
    parser.add_argument("--resolution",type=int,default=640)
    parser.add_argument("--strength",type=float,default=.37)
    args = parser.parse_args()
    prepare(args.model,args.out,args.cases,args.resolution,args.strength)
