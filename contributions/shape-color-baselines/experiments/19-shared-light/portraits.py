"""Generate a portrait with lighting visibly crossing the person and the room."""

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

SIZE = (704, 768)
PROMPTS = {
    246: "Editorial portrait photograph, waist-up woman wearing a solid mid-gray satin work shirt in a bare plaster room. A hard diagonal beam of white sunlight from a high window crosses her shoulder, chest, and the wall behind her, strong continuous graphic light and shadow, clear fabric highlights, natural skin. Cinematic still.",
    721: "Film portrait photograph, woman in a plain medium gray silk blouse, leaning against a flat plaster wall. Broad visible stripe of sunlight through a window with a strong diagonal shadow line running seamlessly over the wall, her face and her shirt. Strong window light and deep shadows, waist-up, elegant cinematic interior.",
    1242: "Cinematic film still of a woman with dark hair in a plain charcoal-gray satin blouse. She stands next to a bright side window, soft glossy highlights on the folds of her sleeves and collar, strong side light across her gray shirt and cheek, directional light spilling onto the dark plaster wall, cool quiet interior, chest-up portrait photograph.",
    2567: "Analog portrait of a woman in a solid graphite-gray blouse beside a big translucent window, sharply defined window-pane shadow cut across the shoulder, shirt and the cream concrete wall, hard afternoon white studio light, clear spatial continuity, waist-up, tactile fabric, calm face, editorial photography.",
}
NEGATIVE = "pattern, colored clothing, multiple people, text, logos, illustration, 3D render, jewelry, grunge, neon graphic"
STEPS, GUIDANCE = 28, 6.1


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    for seed, prompt in PROMPTS.items():
        result = pipe(prompt=prompt, negative_prompt=NEGATIVE, width=SIZE[0], height=SIZE[1],
                      num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                      generator=torch.Generator().manual_seed(seed)).images[0]
        result.save(out / f"source-{seed}.png")
        print(f"Portrait {seed}", flush=True)
    record = dict(model=MODEL, revision=REVISION, prompts=PROMPTS, steps=STEPS,
                  guidance=GUIDANCE, negative=NEGATIVE, size=SIZE)
    (out / "sources.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
