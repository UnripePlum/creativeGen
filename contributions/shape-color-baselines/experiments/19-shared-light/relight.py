"""Create a shared light field across subject and background, preserving the garment test crop."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter
import torch

from portraits import SIZE, model

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(1, str(PROJECT / "experiments/18-fixed-garment"))
from lighting import condition, encode_image
from gradient_print import MODEL, REVISION, decode

LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
PROMPT = (
    "Photographic side-view portrait by an illuminated window with shadows of window blinds. "
    "The same directional cool teal light illuminates the wall, cheek and the satin folds of "
    "the woman's blouse. Authentic reflected light, natural material detail, deep contact shadows, "
    "restrained cinematic teal light, natural portrait photography."
)
NEGATIVE = "illustration, glow outline, composite, different person, heavy neon lighting, repaint, text"
STEPS, START, SEED = 28, 19, 92051


def ramp(v):
    v = v.clip(0., 1.)
    return v*v*(3.-2.*v)


def save(path, values):
    q = np.rint(values.clip(0,1)*255).astype(np.uint8)
    Image.fromarray(q).save(path)
    return q


def replace_chroma(rgb, rgb_candidate, preserve):
    return rgb*preserve[...,None] + rgb_candidate*(1-preserve[...,None])


def prepare(run):
    choice = json.loads((run/"selection.json").read_text(encoding="utf-8-sig"))
    rgb = np.asarray(Image.open(run/f"source-{choice['seed']}.png").convert("RGB"), dtype=np.float32)/255
    panel = Image.new("L", SIZE)
    ImageDraw.Draw(panel).polygon([tuple(point) for point in choice["garment"]], fill=255)
    fabric = np.asarray(panel) > 0
    soft_fabric = gaussian_filter(fabric.astype(np.float32), 5)
    x0,y0,x1,y1 = choice["probe_crop"]
    patch = np.zeros_like(fabric)
    patch[y0:y1,x0:x1] = True
    if not bool(np.all(fabric[patch])):
        raise ValueError("Fixed crop must be contained in the garment mask")
    locked = 1 - ramp(distance_transform_edt(~patch).astype(np.float32) / 40)
    lum = rgb @ LUMA
    neutral = replace_chroma(rgb, lum[...,None], 1-soft_fabric*.95)
    neutral = replace_chroma(neutral, lum[...,None], 1-locked)
    return neutral.astype(np.float32), soft_fabric, patch, locked, choice


def desired_lighting(base, fabric, lock, intensity):
    light = gaussian_filter(base @ LUMA, 2.7)
    wall_light = ramp((light-.20)/.55)
    cloth_light = ramp((light-.16)/.37)
    amount = (.22+.73*wall_light)*(1-fabric) + (.035+.86*cloth_light)*fabric
    amount *= intensity
    # A continuous light field crosses the silhouette. Fabric highlights carry the colored light.
    light_color = base * np.array([.27,1.07,1.17], dtype=np.float32)
    target = base + (light_color-base)*amount[...,None]
    return replace_chroma(target, base, 1-lock).clip(0,1)


def project(pipe, src, target, tokens, other):
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    ts = pipe.scheduler.timesteps
    alpha = pipe.scheduler.alphas_cumprod.to("cuda")
    final_alpha = pipe.scheduler.final_alpha_cumprod.to("cuda")
    rng = torch.Generator().manual_seed(SEED)
    noise = torch.randn(src.shape, generator=rng).to("cuda")
    a = alpha[ts[START]].sqrt()
    state = a * (src*.16 + target*.84) + (1-a.square()).sqrt() * noise
    for i,t in enumerate(ts[START:]):
        pair = pipe.unet(torch.cat((state,state)).half(),t,encoder_hidden_states=tokens,
                         added_cond_kwargs=other,return_dict=False)[0].float()
        raw, text = pair.chunk(2,dim=0)
        step = pipe.scheduler.step(raw+4.8*(text-raw),t,state,eta=0.)
        prev = int(t) - pipe.scheduler.config.num_train_timesteps//STEPS
        a_prev = alpha[prev] if prev >= 0 else final_alpha
        push = (.40+.025*i)*(target-step.pred_original_sample)
        state = step.prev_sample + a_prev.sqrt()*push
    return decode(pipe.vae,state)[0].permute(1,2,0).float().clamp(0,1).cpu().numpy()


@torch.inference_mode()
def main(run):
    neutral, garment, patch, lock, choice = prepare(run)
    a_px = save(run/"neutral.png",neutral)
    pipe = model()
    pipe.vae.to("cuda",dtype=torch.float32).eval()
    pipe.unet.to("cuda").eval()
    source = encode_image(pipe.vae,neutral)
    tokens, other = condition(pipe,PROMPT,NEGATIVE)
    reports = {}
    for name,intensity in (("cyan-soft",.76),("cyan",1.0)):
        target = desired_lighting(neutral,garment,lock,intensity)
        generated = project(pipe,source,encode_image(pipe.vae,target),tokens,other)
        # The palette anchor retains the reference's light/shadow boundary and fabric texture.
        output = replace_chroma(target,generated,np.full_like(lock,.65))
        output = replace_chroma(output,neutral,1-lock)
        pixels = save(run/f"{name}.png",output)
        difference = np.abs(a_px.astype(np.int16)-pixels.astype(np.int16))
        reports[name] = dict(locked_rgb_delta_max=int(difference[patch].max()),
                             locked_rgb_pixel_count=int(patch.sum()),
                             garment_outside_lock_mean_delta=float(difference[(garment>.8)&(~patch)].mean()))
        print(name,reports[name],flush=True)
    cut = Image.fromarray(np.where(patch,255,0).astype(np.uint8))
    cut.save(run/"fixed-patch.png")
    record = dict(model=MODEL,revision=REVISION,source=choice,results=reports,prompt=PROMPT,
                  negative=NEGATIVE,seed=SEED,steps=STEPS,start=START)
    (run/"relight.json").write_text(json.dumps(record,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    main(parser.parse_args().run)
