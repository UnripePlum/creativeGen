"""Probe clean-image estimates from the same garment under two visual surrounds."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from lighting import condition, encode_image, model, decode, to_image

PROMPT = "A photographic portrait of a woman, wearing a plain knit sweater in an indoor room."
TIMESTEPS = (150, 330, 510, 690)
SEEDS = (225, 289, 710, 884, 1038)


def regions(rgb, crop):
    x0, y0, x1, y1 = crop
    piece = rgb[..., y0:y1, x0:x1].detach().cpu().numpy().transpose(0, 2, 3, 1)
    piece = np.clip(piece, 0, 1).astype(np.float64)
    linear = np.where(piece <= 0.04045, piece / 12.92, ((piece + .055) / 1.055)**2.4)
    # Lab under the same D65 white point in both conditions.
    xyz = linear @ np.array([
        [0.4124564, 0.2126729, 0.0193339], [0.3575761, 0.7151522, 0.1191920],
        [0.1804375, 0.0721750, 0.9503041],
    ])
    white = xyz / [0.95047, 1.0, 1.08883]
    labf = np.where(white > (6/29)**3, np.cbrt(white), white/(3*(6/29)**2)+4/29)
    a = 500 * (labf[..., 0]-labf[..., 1])
    b = 200 * (labf[..., 1]-labf[..., 2])
    return np.stack((a.mean((1, 2)), b.mean((1, 2))), axis=-1)


@torch.inference_mode()
def main(run, prompt=PROMPT):
    record = json.loads((run / "relight.json").read_text(encoding="utf-8"))
    crop = record["source"]["probe_crop"]
    x0,y0,x1,y1 = crop
    labels = ("neutral", "cyan")
    raw = np.stack([np.asarray(Image.open(run / f"{s}.png").convert("RGB"))
                    for s in labels])
    if not np.array_equal(raw[0, y0:y1, x0:x1], raw[1, y0:y1, x0:x1]):
        raise ValueError("Probe garment patch differs in the input images")
    inputs = raw.astype(np.float32) / 255
    pipe = model()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    pipe.unet.to("cuda").eval()
    tokens, other = condition(pipe, prompt, size=(raw.shape[2], raw.shape[1]))
    tokens = tokens.expand(2,-1,-1)
    other = {key: val.expand(2,-1) for key,val in other.items()}
    start = torch.cat([encode_image(pipe.vae, v) for v in inputs], dim=0)
    roundtrip = regions(decode(pipe.vae, start), crop)
    alpha = pipe.scheduler.alphas_cumprod.to("cuda")
    store = {}
    for idx, t in enumerate(TIMESTEPS):
        step = torch.tensor(t, device="cuda")
        conf, uncertain = alpha[t].sqrt(), (1 - alpha[t]).sqrt()
        results = []
        for j, seed in enumerate(SEEDS):
            rng = torch.Generator().manual_seed(seed + idx * 9071)
            noise = torch.randn(start[0:1].shape, generator=rng).to("cuda")
            zt = conf * start + uncertain * noise
            error = pipe.unet(zt.half(), step, encoder_hidden_states=tokens,
                              added_cond_kwargs=other, return_dict=False)[0].float()
            estimate = (zt - uncertain * error) / conf
            visible = decode(pipe.vae, estimate)
            percept = regions(visible, crop)
            results.append(percept.tolist())
            if j == 0:
                for s, pix in zip(labels, visible):
                    to_image(pix[None]).save(run / f"sdxl-{t}-{s}.png")
        vals = np.asarray(results)
        delta = vals[:, 1, :] - vals[:, 0, :]
        store[str(t)] = dict(samples=results, average=vals.mean(0).tolist(),
                             cyan_minus_neutral=delta.mean(0).tolist(),
                             positive_a_trials=int((delta[:,0]>0).sum()))
        print(t, "a*, b* paired mean delta", delta.mean(0).tolist(), flush=True)
    out = dict(prompt=prompt, steps=TIMESTEPS, seeds=SEEDS, crop=crop, input_pixel_equal=True,
               vae_roundtrip=roundtrip.tolist(), results=store)
    (run / "sdxl-probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    main(args.run, args.prompt)
