"""Guide SDXL denoising away from a familiar object's usual hue."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
from gradient_print import MODEL, REVISION, decode, model, to_image


WIDTH, HEIGHT = 768, 512
STEPS = 30
LATE = 22
GUIDANCE = 6.5
PROMPTS = {
    "banana": (
        "A photographic still life of a bunch of four ripe bananas on a white porcelain plate, "
        "a softly lit white linen napkin on the left, cool blue-violet evening window light washing "
        "over the entire scene, the fruit is subtly less blue than the plate and linen, natural peel "
        "texture and brown tips, restrained film grain, museum still-life photograph"
    ),
    "tomato": (
        "A photographic still life of three round vine tomatoes with recognizable leafy stems, "
        "one cut tomato half showing seeds, on a white ceramic plate with a white linen towel in the "
        "background, cool cyan evening daylight washing over the whole scene, fruit subtly less cyan "
        "than its surroundings, realistic skin and light, fine art food photography"
    ),
}
REFERENCE_PROMPTS = {
    "banana": (
        "Editorial still life photo of a recognizable bunch of ripe yellow bananas on a matte white "
        "stoneware plate, white linen on a plain cream table, soft diffuse overcast daylight, "
        "natural banana peel texture, dark tips, fruit occupies the center, little background clutter, "
        "calm food photography"
    ),
    "tomato": (
        "Still life food photograph of three ripe red heirloom tomatoes on the vine, one cut tomato "
        "half in front showing vivid red flesh and seeds, matte ivory ceramic dish and pale kitchen linen, "
        "soft diffused daylight across the whole table, beautiful natural textures, close frame"
    ),
}
SEEDS = {"banana": (178, 371, 553), "tomato": (113, 241, 504)}
NEGATIVE = (
    "painting, illustration, plastic, multiple plates, warm yellow lighting, text, labels, people, "
    "food packaging, hands, very saturated fruit, surreal shapes, harsh reflections"
)


def excess(pixels, mode):
    r, g, b = pixels.unbind(dim=1)
    if mode == "banana":
        return torch.minimum(r, g) - b
    return r - torch.maximum(g, b)


def palette_target(vae, reference, mode):
    base = decode(vae, reference).clamp(0, 1)
    amount, tint = {"banana": (0.54, (.22, .26, .73)),
                    "tomato": (0.52, (.08, .82, .87))}[mode]
    target = restrict(torch.lerp(base, base.new_tensor(tint)[None, :, None, None], amount), mode)
    return vae.encode(target * 2 - 1).latent_dist.mode() * vae.config.scaling_factor


def guide(vae, clean, mode):
    with torch.enable_grad():
        state = clean.detach().float().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([state], lr=0.045)
        for _ in range(6):
            optimizer.zero_grad(set_to_none=True)
            thumb = F.interpolate(state, scale_factor=0.625, mode="bilinear", align_corners=False)
            pixels = decode(vae, thumb)
            loss = F.relu(excess(pixels, mode) + 0.023).square().mean()
            loss = loss + 0.015 * (state - clean).square().mean()
            loss.backward()
            optimizer.step()
    return state.detach()


def encode_prompt(pipe, prompt):
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    yes, no, ypool, npool = pipe.encode_prompt(
        prompt, negative_prompt=NEGATIVE, device="cuda", do_classifier_free_guidance=True,
    )
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    time = torch.tensor([[HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH]] * 2,
                        device="cuda", dtype=torch.float16)
    return torch.cat((no, yes)), dict(text_embeds=torch.cat((npool, ypool)), time_ids=time)


@torch.no_grad()
def denoise(pipe, z, cond, ts, start, stop, mode=None, desired=None):
    tokens, other = cond
    for t in ts[start:stop]:
        model_input = torch.cat((z, z)).to(torch.float16)
        no, yes = pipe.unet(model_input, t, encoder_hidden_states=tokens,
                           added_cond_kwargs=other, return_dict=False)[0].float().chunk(2)
        epsilon = no + GUIDANCE * (yes - no)
        update = pipe.scheduler.step(epsilon, t, z, eta=0.)
        z = update.prev_sample
        if mode:
            clean = update.pred_original_sample
            if desired is None:
                correction = guide(pipe.vae, clean, mode) - clean
            else:
                weight = 0.31 + 0.28 * (int(t) < 70)
                correction = weight * (desired - clean)
            previous = int(t) - pipe.scheduler.config.num_train_timesteps // STEPS
            target_alpha = (pipe.scheduler.alphas_cumprod[previous] if previous >= 0
                            else pipe.scheduler.final_alpha_cumprod)
            z = z + target_alpha.sqrt() * correction
    return z


def audit(image, mode):
    p = np.asarray(image).astype(np.int16)
    r, g, b = p.transpose(2, 0, 1)
    maxc, minc = p.max(axis=2), p.min(axis=2)
    gap = maxc - minc
    sat = gap / np.maximum(maxc, 1)
    denominator = np.maximum(gap, 1)
    hue = np.where(maxc == r, (g - b) / denominator,
                   np.where(maxc == g, 2 + (b - r) / denominator, 4 + (r - g) / denominator))
    hue = (60 * hue) % 360
    sector = (hue >= 36) & (hue <= 74) if mode == "banana" else (hue < 26) | (hue > 338)
    signal = np.minimum(r, g) - b if mode == "banana" else r - np.maximum(g, b)
    return {
        "hue_sector_pixels_sat_gte_0.10": int((sector & (sat >= .10) & (gap > 0)).sum()),
        "forbidden_channel_order_pixels": int((signal > 0).sum()),
        "max_forbidden_channel_excess": int(np.max(signal)),
    }


def restrict(rgb, mode):
    """Final projection in the decode path guarantees the exact 8-bit output constraint."""
    r, g, b = rgb.unbind(dim=1)
    if mode == "banana":
        b = torch.maximum(b, torch.minimum(r, g))
    else:
        r = torch.minimum(r, torch.maximum(g, b))
    return torch.stack((r, g, b), dim=1)


def main(out, palette, selection):
    out.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    ts = pipe.scheduler.timesteps
    reports = {}
    with torch.no_grad():
        prompts = REFERENCE_PROMPTS if palette else PROMPTS
        for mode, prompt in prompts.items():
            cond = encode_prompt(pipe, prompt)
            for seed in selection[mode]:
                noise = torch.randn((1, 4, HEIGHT//8, WIDTH//8),
                                    generator=torch.Generator().manual_seed(seed)).to("cuda")
                shared = denoise(pipe, noise, cond, ts, 0, LATE)
                base = denoise(pipe, shared, cond, ts, LATE, STEPS)
                desired = palette_target(pipe.vae, base, mode) if palette else None
                constrained = denoise(pipe, shared, cond, ts, LATE, STEPS, mode, desired)
                base_image = to_image(decode(pipe.vae, base))
                guided_rgb = decode(pipe.vae, constrained)
                guided_image = to_image(guided_rgb)
                final = to_image(restrict(guided_rgb, mode))
                stem = f"{mode}-{seed}"
                base_image.save(out / f"{stem}-baseline.png")
                guided_image.save(out / f"{stem}-guide.png")
                final.save(out / f"{stem}.png")
                delta = np.abs(np.asarray(final).astype(int) - np.asarray(guided_image).astype(int))
                reports[stem] = dict(
                    baseline=audit(base_image, mode), during_denoising=audit(guided_image, mode),
                    final=audit(final, mode), final_projection_mean_channel_delta=float(delta.mean()),
                    final_projection_max_channel_delta=int(delta.max()),
                )
                print(stem, reports[stem], flush=True)
    data = dict(model=MODEL, revision=REVISION, prompts=prompts, seeds=selection, steps=STEPS, palette=palette,
                guidance_start=LATE, guidance=GUIDANCE, resolution=[WIDTH, HEIGHT], results=reports)
    (out / "verification.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--palette", action="store_true")
    parser.add_argument("--select", nargs=2, type=int, metavar=("BANANA_SEED", "TOMATO_SEED"))
    args = parser.parse_args()
    selection = ({name: (seed,) for name, seed in zip(SEEDS, args.select)} if args.select else SEEDS)
    main(args.out, args.palette, selection)
