"""Refine the material colors of real projected shapes with the pinned SDXL base."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fit_pigments import ray_lengths, predict, SPECTRA
from guided_cycle import load_pipeline


def base_targets(model,out,seeds,strength):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as data:
        center,rays = ray_lengths(data["points"],n,info["moves"],info["checkpoints"],(.75,.65))
    groups = ((center[:,1]+n//2)//(n//3)).astype(int)
    projected = predict(rays,SPECTRA[groups])
    pipeline = load_pipeline()
    out.mkdir(parents=True,exist_ok=True)
    names = {"boat":"sailboat","wave":"curling wave","whale":"whale with a forked tail"}
    for i,subject in enumerate(info["subjects"]):
        picture = Image.fromarray(np.rint(projected[i]*255).astype(np.uint8))
        board = Image.new("RGB",(1024,1024),"white")
        board.paste(picture.resize((792,792),Image.Resampling.BICUBIC),(116,116))
        board.save(out/f"{subject}-condition.png")
        prompt = f"One {names.get(subject,subject)} silhouette in translucent sea-glass colors, turquoise, burnt copper and violet. Broad stained shapes within the exact outline shown. Pure white background, no framing, no horizon, flat colors."
        negative = "scenery, extra objects, textured floor, outline around canvas, photo, text, gradients, frame, border, black"
        for j in range(seeds):
            seed = 8750+i*10+j
            path = out/f"{subject}-{seed}.png"
            if path.is_file() and path.with_suffix(".json").is_file():
                continue
            color = pipeline(image=board,prompt=prompt,negative_prompt=negative,
                             generator=torch.Generator(device="cpu").manual_seed(seed),
                             guidance_scale=6.5,num_inference_steps=26,eta=0,strength=strength).images[0]
            color.save(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            path.with_suffix(".json").write_text(json.dumps(dict(seed=seed,conditioned_grid=True,n=n,
                strength=strength,prompt=prompt,negative_prompt=negative,sha256=digest),indent=2),encoding="utf-8")
            print(path.name,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",type=int,default=8)
    p.add_argument("--strength",type=float,default=.50)
    a = p.parse_args()
    base_targets(a.model,a.out,a.seeds,a.strength)
