"""Grow scenes from an identical observed chip and temporary surroundings."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from pilot import MODEL, REVISION, encode, inputs, model, to_rgb


SIZE = (640, 512)
ANCHOR = 16
CONTEXT = (112, 92)
STEPS = 30
RELEASE = 13
SWAP = 6
GUIDANCE = 5.2
PROMPT = (
    "Editorial photograph of a surprising contemporary ceramic sculpture in a quiet ceramic workshop, "
    "folded slabs of small handmade mosaic stones form one sculptural object, subtle studio light, "
    "complex clay glazes and pleasing composition, tactile 35mm photograph, wide view, no typography."
)
NEGATIVE = "text, labels, border, frame, diptych, panels, collage, floating objects, oversaturated cartoon"
MODES = ("start-A", "start-B", "A-then-B", "no-surround")


def guide():
    w, h = SIZE
    natural = inputs()
    col, row = CONTEXT
    x, y = natural.shape[2] // 2, natural.shape[1] // 2
    guide = np.full((2, h, w, 3), (111, 109, 113), dtype=np.uint8)
    guide[:, h//2-row:h//2+row, w//2-col:w//2+col] = (
        natural[:, y-row:y+row, x-col:x+col]
    )
    return guide


def tile_board(out, frames, step=None):
    w, h = SIZE
    board = Image.new("RGB", (2*w+14, 2*(h+23)+14), "#252626")
    draw = ImageDraw.Draw(board)
    labels = ("A then removed", "B then removed", "A to B then removed", "Only the shared chip")
    for index, (label, rgb) in enumerate(zip(labels, frames)):
        x, y = (index % 2)*(w+14), (index // 2)*(h+37)
        board.paste(Image.fromarray(rgb), (x, y))
        draw.text((x+6, y+h+4), label, fill="#eeeae1")
    fname = "worlds.png" if step is None else f"world-step-{step:02d}.png"
    board.save(out / fname)


def apply_chip(pictures):
    w, h = SIZE
    a = ANCHOR
    y, x = np.ogrid[:h, :w]
    gap = np.maximum(abs(x + .5 - w//2), abs(y + .5 - h//2)) - a
    alpha = np.clip((12 - gap) / 12, 0, 1)
    alpha = (alpha ** 2 * (3 - 2 * alpha))[None, :, :, None]
    flat = np.array((111, 109, 113))
    return np.rint(pictures * (1-alpha) + flat * alpha).astype(np.uint8)


@torch.inference_mode()
def synthesize(out, seed):
    w, h = SIZE
    refs = guide()
    for name, picture in zip("AB", refs):
        Image.fromarray(picture).save(out / f"world-context-{name}.png")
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
    zr = encode(pipe.vae, refs)
    zchip = encode(pipe.vae, np.full_like(refs[:1], (111, 109, 113)))
    zheight, zwidth = zr.shape[-2:]
    ly = torch.arange(zheight, device="cuda") + .5 - zheight/2
    lx = torch.arange(zwidth, device="cuda") + .5 - zwidth/2
    patch_dist = torch.maximum(ly.abs()[:, None], lx.abs()[None, :])
    patch_mask = ((ANCHOR/8+1-patch_dist).clamp(0, 1))[None, None]
    grow = torch.minimum(CONTEXT[0]/8-lx.abs()[None], CONTEXT[1]/8-ly.abs()[:, None])
    wing_mask = (grow / 3).clamp(0, 1)[None, None] * (1-patch_mask)
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(zchip.shape, generator=rng).to("cuda")
    state = noise.expand(len(MODES), -1, -1, -1).clone()
    n = len(MODES)
    tokens = torch.cat((neg.expand(n, -1, -1), pos.expand(n, -1, -1)))
    pooled = torch.cat((npool.expand(n, -1), pp.expand(n, -1)))
    time_ids = zchip.new_tensor([[h, w, 0, 0, h, w]]).half().expand(2*n, -1)
    sched = pipe.scheduler
    sched.set_timesteps(STEPS, device="cuda")
    for step, t in enumerate(sched.timesteps):
        if step < RELEASE:
            ids = [0, 1, int(step >= SWAP), 0]
            masked = sched.add_noise(zr[ids], noise, t.reshape(1))
            strength = wing_mask.expand(n, -1, -1, -1).clone()
            strength[3] = 0
            state = torch.lerp(state, masked, strength)
        chip = sched.add_noise(zchip, noise, t.reshape(1))
        state = torch.lerp(state, chip, patch_mask)
        no, yes = pipe.unet(torch.cat((state,state)).half(), t,
                            encoder_hidden_states=tokens,
                            added_cond_kwargs={"text_embeds":pooled,"time_ids":time_ids},
                            return_dict=False)[0].float().chunk(2)
        pred=no+GUIDANCE*(yes-no)
        step_out=sched.step(pred,t,state,eta=0.)
        if step in {SWAP-1, RELEASE-1, RELEASE+6}:
            projected=apply_chip(to_rgb(pipe.vae,step_out.pred_original_sample))
            tile_board(out, projected, step)
        state=step_out.prev_sample
    state=torch.lerp(state,zchip,patch_mask)
    images=apply_chip(to_rgb(pipe.vae,state))
    patch=images[:, h//2-ANCHOR:h//2+ANCHOR, w//2-ANCHOR:w//2+ANCHOR]
    assert np.all(patch==np.array((111,109,113)))
    tile_board(out, images)
    for name, rgb in zip(MODES, images):
        Image.fromarray(rgb).save(out / f"world-{name}.png")
    (out/"world-settings.json").write_text(json.dumps(dict(
        model=MODEL,revision=REVISION,seed=seed,size=SIZE,steps=STEPS,first_step_with_no_context=RELEASE,
        switch_step=SWAP,prompt=PROMPT,negative=NEGATIVE,modes=MODES,
        identical_center_pixels=(ANCHOR*2)**2),indent=2),encoding="utf-8")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("seed",type=int)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    synthesize(args.out,args.seed)
