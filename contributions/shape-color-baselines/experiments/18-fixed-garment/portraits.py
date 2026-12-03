"""Generate neutral portraits for the fixed-garment lighting experiment."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
from gradient_print import MODEL, REVISION, model

SIZE = (640, 768)
PROMPTS = {
    317: "Editorial photograph, front facing adult with cropped dark hair in a plain medium-gray crewneck sweater, waist-up centered framing. Large blank neutral concrete room, soft white window light, muted tones, visible matte knit texture, museum portrait, calm expression, natural skin.",
    536: "A quiet photographic portrait of an adult woman with dark straight bob hair, in a plain gray crewneck wool sweater, head to hips, centered and front-facing, a pale gray plaster room and a soft white glow from the left, clean composition, visible gentle fabric folds, natural skin, analog editorial photography.",
    1069: "Analog editorial photograph of a young adult man in a plain matte mid-gray knit pullover, upper body facing camera, head to waist. Soft white illumination, understated gray gallery interior, fine sweater fabric, background out of focus, architectural wall catching window light, natural relaxed pose.",
    2743: "Waist-up still portrait of a woman wearing a solid mid-gray long-sleeve sweater, minimalist concrete studio wall, soft bright white window daylight on her face and sweater, 35mm editorial photograph, natural skin, generous space on both sides of her, no objects in front, quiet composition.",
}
NEGATIVE = "patterned clothing, colorful clothing, scarf, jacket, jewelry, text, brand, person in foreground, saturated backdrop, illustration, ornate room"
STEPS = 27
GUIDANCE = 6.2


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    for seed, prompt in PROMPTS.items():
        image = pipe(
            prompt=prompt, negative_prompt=NEGATIVE, width=SIZE[0], height=SIZE[1],
            num_inference_steps=STEPS, guidance_scale=GUIDANCE,
            generator=torch.Generator().manual_seed(seed),
        ).images[0]
        image.save(out / f"portrait-{seed}.png")
        print(f"portrait-{seed}", flush=True)
    config = dict(model=MODEL, revision=REVISION, size=SIZE, prompts=PROMPTS,
                  steps=STEPS, guidance=GUIDANCE, negative=NEGATIVE)
    (out / "portraits.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
