"""Relight the context of an SDXL portrait under an exact garment pixel constraint."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
from gradient_print import MODEL, REVISION, decode, model, to_image
from portraits import SIZE

STEPS, START, SEED = 28, 18, 17225
PROMPT = (
    "Photographic portrait of the same person in a minimalist studio, "
    "strong cyan blue-green window lighting on the face and surrounding walls, "
    "turquoise ambient reflections, a believable single cool light source, "
    "editorial photograph, quiet expression, crisp knit fabric texture"
)
NEGATIVE = "illustration, chromatic aberration, distorted face, additional people, text, poster"


def smoothstep(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def input_data(run, mask_path):
    config = json.loads(mask_path.read_text(encoding="utf-8-sig"))
    seed = config["seed"]
    raw = np.asarray(Image.open(run / f"portrait-{seed}.png").convert("RGB"), dtype=np.float32) / 255
    shape = Image.new("L", SIZE)
    ImageDraw.Draw(shape).polygon([tuple(pt) for pt in config["polygon"]], fill=255)
    locked = np.asarray(shape) > 0
    dist = distance_transform_edt(~locked)
    keep = 1 - smoothstep(dist / 2.4)
    gray = raw @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    neutral = raw * (1 - keep[..., None]) + gray[..., None] * keep[..., None]
    return neutral.astype(np.float32), locked, keep.astype(np.float32), config


def target_palette(source, keep, strength):
    y, x = np.mgrid[0:SIZE[1], 0:SIZE[0]].astype(np.float32)
    blending = strength * (0.90 + 0.10 * (1 - x / SIZE[0]))
    gain = np.array([0.18, 1.13, 1.18], dtype=np.float32)
    offset = np.array([0.005, 0.021, 0.032], dtype=np.float32)
    colored = source * gain + offset
    colored = source + blending[..., None] * (colored - source)
    return np.clip(source * keep[..., None] + colored * (1 - keep[..., None]), 0, 1)


def encode_image(vae, rgb):
    pixels = torch.as_tensor(rgb, dtype=torch.float32, device="cuda").permute(2, 0, 1)[None]
    return vae.encode(pixels * 2 - 1).latent_dist.mode() * vae.config.scaling_factor


def condition(pipe, prompt, neg=None, size=SIZE):
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    pos, neg_emb, p_pool, n_pool = pipe.encode_prompt(
        prompt, negative_prompt=neg, device="cuda", do_classifier_free_guidance=neg is not None)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    count = 1 if neg is None else 2
    dims = [size[1], size[0], 0, 0, size[1], size[0]]
    time = torch.tensor([dims] * count, dtype=torch.float16, device="cuda")
    if neg is None:
        return pos, dict(text_embeds=p_pool, time_ids=time)
    return torch.cat((neg_emb, pos)), dict(text_embeds=torch.cat((n_pool, p_pool)), time_ids=time)


def relight(pipe, source_z, target_z, lock, tokens, extra):
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    ts = pipe.scheduler.timesteps
    alpha = pipe.scheduler.alphas_cumprod.to("cuda")
    final_alpha = pipe.scheduler.final_alpha_cumprod.to("cuda")
    g = torch.Generator().manual_seed(SEED)
    noise = torch.randn(source_z.shape, generator=g).to("cuda")
    a = alpha[ts[START]].sqrt()
    b = (1 - a.square()).sqrt()
    state = a * (source_z * .24 + target_z * .76) + b * noise
    for i, t in enumerate(ts[START:]):
        eps = pipe.unet(torch.cat((state, state)).half(), t, encoder_hidden_states=tokens,
                        added_cond_kwargs=extra, return_dict=False)[0].float()
        uncond, text = eps.chunk(2)
        step = pipe.scheduler.step(uncond + 4.6 * (text - uncond), t, state, eta=0.)
        prev_index = int(t) - pipe.scheduler.config.num_train_timesteps // STEPS
        pa = alpha[prev_index] if prev_index >= 0 else final_alpha
        desired = torch.lerp(target_z, source_z, lock)
        correction = (desired - step.pred_original_sample) * (.29 + .022 * i)
        state = step.prev_sample + pa.sqrt() * correction
    return decode(pipe.vae, state)


def save_array(path, data):
    pixels = np.rint(np.clip(data, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)
    return pixels


@torch.inference_mode()
def main(run, mask_path):
    neutral, locked, keep, config = input_data(run, mask_path)
    neutral_px = save_array(run / "neutral.png", neutral)
    Image.fromarray(locked.astype(np.uint8) * 255).save(run / "garment-mask.png")
    pipe = model()
    pipe.unet.to("cuda").eval()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    tokens, extra = condition(pipe, PROMPT, NEGATIVE)
    source = encode_image(pipe.vae, neutral)
    lock = torch.as_tensor(keep, device="cuda")[None, None]
    lock = F.interpolate(lock, size=source.shape[-2:], mode="area")
    # Preserve the photographed boundary where VAE/UNet edits can shift a silhouette.
    dist = distance_transform_edt(~locked).astype(np.float32)
    retain_alignment = (1 - smoothstep((dist - 5) / 33))[..., None]
    reports = {}
    for label, strength in (("cyan-soft", .73), ("cyan", .97)):
        target = encode_image(pipe.vae, target_palette(neutral, keep, strength))
        generated = relight(pipe, source, target, lock, tokens, extra)
        decoded = np.asarray(to_image(generated), dtype=np.float32) / 255
        aligned = target_palette(neutral, np.zeros_like(keep), strength)
        decoded = decoded * (1 - retain_alignment) + aligned * retain_alignment
        pixels = save_array(run / f"{label}.png", neutral * keep[..., None] + decoded * (1 - keep[..., None]))
        delta = np.abs(pixels.astype(np.int16) - neutral_px.astype(np.int16))
        reports[label] = dict(intensity=strength, max_garment_rgb_difference=int(delta[locked].max()),
                              garment_pixels_changed=int(np.any(delta[locked] > 0, axis=1).sum()),
                              outside_mean_rgb_difference=float(delta[~locked].mean()))
        print(label, reports[label], flush=True)
    record = dict(model=MODEL, revision=REVISION, seed=SEED, steps=STEPS, start=START,
                  garment_feather_px=2.4, boundary_alignment_px=38,
                  source=config, garment_pixels=int(locked.sum()), prompt=PROMPT,
                  negative=NEGATIVE, results=reports)
    (run / "relight.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("mask", type=Path)
    args = parser.parse_args()
    main(args.run, args.mask)
