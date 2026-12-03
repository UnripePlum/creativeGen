"""Guide SDXL clean predictions by different measurements at the two viewing scales."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "32-monalisa-zoom"))
from render import MODEL, REVISION, conditioning, decode, encode, model, predict, rgb_tensor, to_image
from lora import attach

from peft import set_peft_model_state_dict
from safetensors.torch import load_file

WIDTH, HEIGHT = 672, 1008
STEPS, ACTIVE, SEED = 32, 17, 405
EDITS = (6, 10, 13, 15, 17)
PROMPT = "Abstract oscilloscope portrait in saturated white red green vertical electrical signal traces over perfect black, an intricate fingerprint whorl of thin optical fibers between the vertical waves, high contrast, digital engraving"
NEGATIVE = "letters, words, a visible device, border, reflected glass, smooth glows, white background"


def at_width(image, width):
    return F.interpolate(image,size=(round(width*1.5),width),mode="bicubic",
                         antialias=True,align_corners=False).clamp(0,1)


def near_view(image):
    scaled = at_width(image, 480)
    soft = F.avg_pool2d(scaled, (9,9),stride=1,padding=4,count_include_pad=False)
    return scaled - soft


def correct(vae, initial, far, near, reference, gap, near_weight, fit_weight, updates, ridge=None):
    with torch.enable_grad():
        latent = initial.detach().float().clone().requires_grad_(True)
        scale_values = tuple(far.keys())
        optimizer = torch.optim.Adam([latent],lr=0.055)
        for _ in range(updates):
            optimizer.zero_grad(set_to_none=True)
            decoded = decode(vae,latent).clamp(0,1)
            away = sum(F.l1_loss(at_width(decoded,width),far[width]) for width in scale_values) / len(scale_values)
            visual = F.l1_loss(decoded,reference)
            near_diff = (near_view(decoded)-near).abs()
            close = (near_diff*gap).mean()
            if ridge is not None:
                target, support = ridge
                close = close + 0.55 * ((at_width(decoded,480)-target).abs()*support).mean()
            loss = 4*away + fit_weight*visual + near_weight*close
            loss.backward()
            if not torch.isfinite(latent.grad).all():
                raise FloatingPointError("Nonfinite gradient in scale guidance")
            optimizer.step()
    return latent.detach()


@torch.no_grad()
def generate(pipe, state, condition, timesteps, far, near, reference, gap, mode, near_weight, fit_weight, updates, ridge,
             correction_points, near_start):
    edits = []
    for index,tick in enumerate(timesteps, start=1):
        epsilon = predict(pipe.unet,state,tick,condition).float()
        result = pipe.scheduler.step(epsilon,tick,state.float(),eta=0)
        state = result.prev_sample
        if index in correction_points and mode != "unguided":
            clean = result.pred_original_sample
            pipe.unet.to("cpu")
            torch.cuda.empty_cache()
            strength = near_weight if mode=="both" and index>=near_start else 0
            cleaned = correct(pipe.vae,clean,far,near,reference,gap,
                              strength,fit_weight,updates,ridge)
            pipe.unet.to("cuda")
            if index == len(timesteps):
                alpha = pipe.scheduler.final_alpha_cumprod
            else:
                alpha = pipe.scheduler.alphas_cumprod[timesteps[index]]
            diff = cleaned-clean
            state = state + alpha.sqrt().to(state.device) * diff
            edits.append(dict(index=index,latent_delta_rms=float(diff.square().mean().sqrt())))
        state = state.half() if index < len(timesteps) else state
    return decode(pipe.vae,state).clamp(0,1),edits


def read(path, layout_size=None):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if layout_size is not None:
            image = image.resize(layout_size,Image.Resampling.LANCZOS)
        return rgb_tensor(image)


def main(reference_path, motif_path, output, modes, near_weight, fit_weight, updates, seed, width, ridges,
         adapter=None, from_noise=False, near_start=1):
    output.mkdir(parents=True,exist_ok=True)
    height = width * 3 // 2
    reference = read(reference_path,(width,height))
    template = read(motif_path,(width,height))
    near = near_view(template)
    gap = (1 - 0.8 * at_width(reference,480).amax(dim=1,keepdim=True)).clamp(0.15,1)
    ridge = None
    if ridges:
        close_target = at_width(template,480)
        emphasis = ((close_target - at_width(reference,480)).amax(dim=1,keepdim=True) * 5).clamp(0,1)
        ridge = (close_target, emphasis * gap)
    true_reference = read(reference_path)
    far = {w:at_width(true_reference,w) for w in (60,80,100)}
    pipe = model()
    if adapter is not None:
        attach(pipe.unet)
        state=set_peft_model_state_dict(pipe.unet,load_file(adapter),adapter_name="default")
        if state.unexpected_keys:
            raise ValueError(f"Unexpected adapter keys: {state.unexpected_keys}")
    condition = conditioning(pipe,PROMPT,NEGATIVE)
    condition["time"][:] = condition["time"].new_tensor([height, width, 0, 0, height, width])
    pipe.vae.to("cuda",dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    if width > 768:
        pipe.vae.enable_tiling()
    pipe.unet.to("cuda").eval().requires_grad_(False)
    schedule = pipe.scheduler
    schedule.set_timesteps(STEPS,device="cuda")
    timesteps = schedule.timesteps if from_noise else schedule.timesteps[-ACTIVE:]
    correction_points = (10, 15, 20, 24, 27, 30, 32) if from_noise else EDITS
    with torch.no_grad():
        noise_shape = (1,4,height//8,width//8)
        noise = torch.randn(noise_shape,generator=torch.Generator().manual_seed(seed)).to("cuda")
        if from_noise:
            state = (noise*schedule.init_noise_sigma).half()
        else:
            z = encode(pipe,reference)
            state = schedule.add_noise(z,noise,timesteps[:1]).half()
    records = {}
    for mode in modes:
        output_pixels, edits = generate(pipe,state.clone(),condition,timesteps,far,near,reference,gap,mode,
                                        near_weight,fit_weight,updates,ridge,correction_points,near_start)
        to_image(output_pixels).save(output/f"{mode}.png")
        residual = (near_view(output_pixels)-near_view(reference))*gap
        target = (near-near_view(reference))*gap
        projection = (residual*target).sum()/target.square().sum()
        records[mode] = dict(at80_mae=float((at_width(output_pixels,80)-far[80]).abs().mean()),
                             motif_highpass_projection=float(projection),every_latent_update=edits)
        print(mode,records[mode],flush=True)
    metadata = dict(model=MODEL,revision=REVISION,reference=reference_path.name,motif=motif_path.name,
                    seed=seed,steps=STEPS,active=len(timesteps),guided_steps=correction_points,updates_per_step=updates,
                    far_widths=list(far),near_width=480,near_weight=near_weight,fit_weight=fit_weight,
                    prompt=PROMPT,negative=NEGATIVE,records=records,size=[width,height],ridge_support=ridges,
                    from_noise=from_noise,adapter=str(adapter) if adapter is not None else None,near_start=near_start,
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (output/"settings.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("motif",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--modes",nargs="+",choices=("both","far-only","unguided"),default=["unguided","far-only","both"])
    parser.add_argument("--near-weight",type=float,default=8)
    parser.add_argument("--fit-weight",type=float,default=1.35)
    parser.add_argument("--updates",type=int,default=6)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--width",type=int,default=WIDTH)
    parser.add_argument("--ridges",action="store_true")
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--from-noise",action="store_true")
    parser.add_argument("--near-start",type=int,default=1)
    args=parser.parse_args()
    if args.width <= 0 or args.width % 16:
        parser.error("--width must be a positive multiple of 16")
    main(args.reference,args.motif,args.output,args.modes,args.near_weight,args.fit_weight,args.updates,args.seed,
         args.width,args.ridges,args.adapter,args.from_noise,args.near_start)
