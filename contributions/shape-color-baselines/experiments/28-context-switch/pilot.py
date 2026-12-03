"""Swap the context SDXL receives during local denoising of one observed target."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
from gradient_print import MODEL, REVISION, decode, model


SIZE = (416, 384)
BOX = (152, 144, 264, 240)
PROBE = (192, 176, 224, 208)
PROMPT = "Close-up photograph of a square handmade matte ceramic tile in a checkerboard mosaic, quiet studio photograph."
NEGATIVE = "text, letters, artificial glow, cracks, symbols, jewelry"
GUIDANCE = 4.4
STEPS = 32
START = 6
SNAPSHOTS = (0, 5, 12, 18, 25)
MODES = {
    "A": (0, 0, 0),
    "B": (1, 1, 0),
    "A-to-B-early": (0, 1, 5),
    "A-to-B-late": (0, 1, 18),
    "B-to-A-early": (1, 0, 5),
    "B-to-A-late": (1, 0, 18),
}


def inputs():
    folder = PROJECT / "runs/e27-crossed-shadows"
    spec = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    rgb = np.asarray(Image.open(folder / "crossed.png").convert("RGB"))
    w, h = SIZE
    frames = []
    for i, (x, y) in enumerate(spec["sample_centers"]):
        cut = rgb[y-h//2:y+h//2, x-w//2:x+w//2].copy()
        # Remove the small A/B captions from the model inputs.
        cut[h//2-39:h//2-13, w//2-10:w//2+11] = spec["sample_srgb"]
        if i == 1:
            cut = np.flip(cut, axis=1).copy()
        cut[h//2-16:h//2+16, w//2-16:w//2+16] = spec["sample_srgb"]
        frames.append(cut)
    return np.stack(frames)


def encode(vae, rgb):
    t = torch.from_numpy(np.ascontiguousarray(rgb)).to("cuda", torch.float32)
    t = (t / 127.5 - 1).permute(0, 3, 1, 2)
    return vae.encode(t).latent_dist.mode() * vae.config.scaling_factor


def to_rgb(vae, latent):
    px = decode(vae, latent).clamp(0, 1).permute(0, 2, 3, 1)
    return np.rint(255 * px.cpu().numpy()).astype(np.uint8)


def merge_exact(bg, fill):
    x0, y0, x1, y1 = BOX
    result = bg.copy()
    result[:, y0:y1, x0:x1] = fill[:, y0:y1, x0:x1]
    return result


def measure(rgb):
    x0, y0, x1, y1 = PROBE
    p = rgb[:, y0:y1, x0:x1].astype(np.float64) / 255
    linear = np.where(p <= .04045, p / 12.92, ((p + .055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[.4124564, .2126729, .0193339],
                             [.3575761, .7151522, .1191920],
                             [.1804375, .0721750, .9503041]])
    v = xyz / np.array([.95047, 1, 1.08883])
    f = np.where(v > (6/29)**3, np.cbrt(v), v / (3*(6/29)**2) + 4/29)
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack((116 * f[..., 1] - 16, a, b), axis=-1).mean(axis=(1, 2))


def stamp(out, pictures, names):
    w, h = SIZE
    board = Image.new("RGB", (2 * w + 10, 3 * (h + 22) + 10), "#222322")
    draw = ImageDraw.Draw(board)
    for i, (name, picture) in enumerate(zip(names, pictures)):
        x, y = (i % 2) * (w + 10), (i // 2) * (h + 22)
        board.paste(Image.fromarray(picture), (x, y))
        draw.text((x + 6, y + h + 3), name, fill="#eeeeea")
    board.save(out)


@torch.inference_mode()
def pilot(out, seeds):
    out.mkdir(parents=True, exist_ok=True)
    refs = inputs()
    x0, y0, x1, y1 = PROBE
    assert np.array_equal(refs[0, y0:y1, x0:x1], refs[1, y0:y1, x0:x1])
    for label, frame in zip("AB", refs):
        Image.fromarray(frame).save(out / f"reference-{label}.png")

    pipe = model()
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    pos, neg, pp, npool = pipe.encode_prompt(
        PROMPT, negative_prompt=NEGATIVE, device="cuda", do_classifier_free_guidance=True,
    )
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    pipe.unet.to("cuda").eval()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    zrefs = encode(pipe.vae, refs)
    flat_rgb = np.full_like(refs[:1], (111, 109, 113))
    zflat = encode(pipe.vae, flat_rgb)
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    timesteps = pipe.scheduler.timesteps[START:]
    sigmas = pipe.scheduler.alphas_cumprod.to("cuda")
    x0, y0, x1, y1 = BOX
    mask = torch.zeros_like(zflat[:, :1], dtype=torch.bool)
    mask[..., y0//8:y1//8, x0//8:x1//8] = True
    names = tuple(MODES)
    n = len(names)
    tokens = torch.cat((neg.expand(n, -1, -1), pos.expand(n, -1, -1)))
    pooled = torch.cat((npool.expand(n, -1), pp.expand(n, -1)))
    w, h = SIZE
    time_ids = zflat.new_tensor([[h, w, 0, 0, h, w]]).half().expand(2 * n, -1)
    results = {}
    controls = to_rgb(pipe.vae, torch.where(mask, zflat, zrefs))
    Image.fromarray(controls[0]).save(out / "vae-control-A.png")
    Image.fromarray(controls[1]).save(out / "vae-control-B.png")

    for seed in seeds:
        noise = torch.randn(zflat.shape, generator=torch.Generator().manual_seed(seed)).to("cuda")
        state = pipe.scheduler.add_noise(zflat, noise, timesteps[:1]).expand(n, -1, -1, -1).clone()
        snapshots = {}
        for step, t in enumerate(timesteps):
            reference_ids = np.array([b if step >= k else a for a, b, k in MODES.values()])
            zknown = pipe.scheduler.add_noise(zrefs[reference_ids], noise, t.reshape(1))
            state = torch.where(mask, state, zknown)
            base, conditioned = pipe.unet(
                torch.cat((state, state)).half(), t, encoder_hidden_states=tokens,
                added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}, return_dict=False,
            )[0].float().chunk(2)
            pred = base + GUIDANCE * (conditioned - base)
            if step in SNAPSHOTS and seed == seeds[0]:
                alpha = sigmas[t]
                clean = (state - (1-alpha).sqrt() * pred) / alpha.sqrt()
                snaps = merge_exact(refs[reference_ids], to_rgb(pipe.vae, clean))
                stamp(out / f"step-{step:02d}.png", snaps, names)
                snapshots[str(step)] = dict(context=reference_ids.tolist(), mean_lab=measure(snaps).round(3).tolist())
            state = pipe.scheduler.step(pred, t, state, eta=0., return_dict=False)[0]
        final_ids = np.array([result for _, result, _ in MODES.values()])
        latent = torch.where(mask, state, zrefs[final_ids])
        final = merge_exact(refs[final_ids], to_rgb(pipe.vae, latent))
        lab = measure(final)
        if seed == seeds[0]:
            stamp(out / "final.png", final, names)
            for name, rgb in zip(names, final):
                Image.fromarray(rgb).save(out / f"final-{name}.png")
        results[str(seed)] = dict(final_lab=lab.round(3).tolist(), snapshots=snapshots)
        print(seed, dict(zip(names, lab.round(2).tolist())), flush=True)
    manifest = dict(model=MODEL, revision=REVISION, prompt=PROMPT, negative_prompt=NEGATIVE, size=SIZE,
                    seeds=seeds, steps=len(timesteps), timesteps=timesteps.cpu().tolist(), guidance=GUIDANCE,
                    box=BOX, probe=PROBE, modes=MODES, vae_only_lab=measure(controls).round(3).tolist(),
                    initial_center_same_latent=True, results=results)
    (out / "metrics.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    pilot(args.out, args.seeds)
