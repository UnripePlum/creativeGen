"""Generate a colored input photograph and edit the surroundings with cached SDXL."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt
import torch


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
from diffusers import StableDiffusionXLInpaintPipeline
from gradient_print import MODEL, REVISION, model


SIZE = (768, 640)
SOURCE_PROMPT = (
    "Minimalist studio still life product photograph, single small flat oval matte ceramic sample tile, "
    "soft desaturated pale olive beige sage glaze, fine salt-glaze texture, on a plain light cool gray "
    "stone table. Overhead camera, the oval is a small compact object in the exact center "
    "of the frame, empty table surrounding it, soft neutral white daylight from upper left, "
    "short contact shadow, honest analog photography of pottery, no other objects."
)
NEGATIVE = (
    "text, logos, writing, multiple oval stones, duplicate objects, floating props, hands, "
    "cartoon, drawing, 3d render, ornate decoration, selective color, white glow or halo"
)

PROMPTS = {
    "a": (
        "Top down still life photograph, deep amber orange sunlight through stained glass over the entire "
        "table. One oval ceramic sample at center, surrounded closely by folded white cardstock, "
        "white cotton ribbon and porcelain now glowing golden orange under the same light. "
        "Visible contact shadows, a diagonal window frame shadow, fine tactile analog photography."
    ),
    "b": (
        "Top down still life photograph, deep turquoise cyan daylight through stained glass over the entire "
        "table. One oval ceramic sample at center, surrounded closely by folded white cardstock, "
        "white cotton ribbon and porcelain now glowing blue turquoise under the same light. "
        "Visible contact shadows, a diagonal window frame shadow, fine tactile analog photography."
    ),
}
GUIDED_PROMPTS = {
    "a": "Overhead editorial photograph of a round stoneware dinner plate on a plaster tabletop. "
         "Folded white cotton napkins beside the plate. A strong uniform amber orange light washes "
         "the entire table and white linen. Natural contact shadows. Warm gold studio lighting, analog film.",
    "b": "Overhead editorial photograph of a round stoneware dinner plate on a plaster tabletop. "
         "Folded white cotton napkins beside the plate. A strong uniform turquoise cyan light washes "
         "the entire table and white linen. Natural contact shadows. Blue green studio lighting, analog film.",
}


def rand(seed):
    return torch.Generator().manual_seed(seed)


def produce_sources(out, seeds):
    pipe = model()
    pipe.enable_model_cpu_offload()
    for seed in seeds:
        image = pipe(prompt=SOURCE_PROMPT, negative_prompt=NEGATIVE, width=SIZE[0], height=SIZE[1],
                     num_inference_steps=26, guidance_scale=6.6, generator=rand(seed)).images[0]
        image.save(out / f"source-{seed}.png")
        print(f"Source {seed}", flush=True)


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def write_rgb(out, name, image):
    Image.fromarray(image).save(out / f"{name}.png")


def preserve(original, generated, subject, feather):
    alpha = np.minimum(1, distance_transform_edt(~subject) / feather)
    alpha = (alpha * alpha * (3 - 2 * alpha))[..., None]
    mixed = np.rint(original + alpha * (generated.astype(np.float32) - original)).astype(np.uint8)
    mixed[subject] = original[subject]
    return mixed


def context_guide(original, subject, condition):
    y, x = np.mgrid[:SIZE[1], :SIZE[0]]
    backdrop = original.astype(np.float32) / 255
    linear = np.where(backdrop <= .04045, backdrop / 12.92, ((backdrop + .055) / 1.055) ** 2.4)
    # The bright matte fabric is a familiar white reference for the implied local light.
    left_u = x + .28 * y
    left = (left_u < 222) & (y > 63 + .11 * x) & (y < 576 + .11 * x)
    right_u = x - .25 * y
    right = (right_u > 560) & (y < 504 - .14 * (x - 620)) & (y > 24)
    folds = .62 + .093 * np.sin(.096 * left_u) + .072 * np.sin(.115 * right_u)
    folds += .019 * np.sin(.32 * y + .15 * x)
    linear[left | right] = folds[left | right, None]
    gain = {"a": (1.24, .67, .30), "b": (.30, .90, 1.17)}[condition]
    cast = (linear * gain).clip(0, 1)
    encoded = np.where(cast <= .0031308, 12.92 * cast, 1.055 * cast ** (1 / 2.4) - .055)
    guide = np.rint(encoded * 255).astype(np.uint8)
    guide[subject] = original[subject]
    return Image.fromarray(guide)


def produce_edits(out, seeds, guided=False):
    config = json.loads((out / "subject.json").read_text(encoding="utf-8"))
    original = rgb(out / f"source-{config['source_seed']}.png")
    subject_image = Image.new("L", SIZE)
    ImageDraw.Draw(subject_image).polygon([tuple(point) for point in config["outline"]], fill=255)
    subject_image.save(out / "subject-mask.png")
    subject = np.asarray(subject_image) > 0
    source = Image.fromarray(original)
    source.save(out / "source.png")
    # The model conditions on protected pixels. The final composite also copies them in pixel space.
    keep = binary_dilation(subject, iterations=1)
    inpaint_mask = Image.fromarray((~keep).astype(np.uint8) * 255)
    pipe = model(StableDiffusionXLInpaintPipeline)
    pipe.enable_model_cpu_offload()
    prompts = GUIDED_PROMPTS if guided else PROMPTS
    strength = .73 if guided else .96
    negative = NEGATIVE + ", stained glass, mosaic, transparent tabletop" if guided else NEGATIVE
    prefix = "guided-" if guided else ""
    guides = {}
    if guided:
        for condition in prompts:
            guide = context_guide(original, subject, condition)
            guide.save(out / f"guide-{condition}.png")
            guides[condition] = guide
    for seed in seeds:
        for condition, prompt in prompts.items():
            generated = pipe(prompt=prompt, negative_prompt=negative, image=guides.get(condition, source),
                             mask_image=inpaint_mask, width=SIZE[0], height=SIZE[1],
                             strength=strength, num_inference_steps=29, guidance_scale=7.7,
                             generator=rand(seed)).images[0]
            name = f"{prefix}{condition}-{seed}"
            generated.save(out / f"{name}-raw.png")
            result = preserve(original, np.asarray(generated), subject, 2)
            assert np.array_equal(result[subject], original[subject])
            write_rgb(out, name, result)
            print(f"Edit {name}", flush=True)
    settings = dict(model=MODEL, revision=REVISION, size=SIZE, source_prompt=SOURCE_PROMPT,
                    prompts=prompts, negative=negative, steps=29, guidance=7.7, strength=strength,
                    seeds=seeds, protected_pixels=int(subject.sum()))
    (out / f"{prefix}settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("source", "edit", "guided"))
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "source":
        produce_sources(args.out, args.seeds)
    else:
        produce_edits(args.out, args.seeds, guided=args.stage == "guided")
