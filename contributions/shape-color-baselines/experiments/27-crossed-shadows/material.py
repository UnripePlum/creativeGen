"""Generate a matte ceramic material photograph for the board and caster."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
from gradient_print import MODEL, REVISION, model


SEED = 1447
PROMPT = (
    "Front on macro material photograph, a seamless flat unglazed bone-white stoneware slab fills the entire "
    "frame. Tiny charcoal minerals and ivory pores in chalky fired clay, dense subtle variation. Soft even "
    "diffuse neutral illumination, no object edges, fine realistic tactile photographic detail."
)
NEGATIVE = "objects, plate, bowl, cracks, tile joints, directional shadows, specular gloss, text, flat illustration"


def create(out):
    out.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    tile = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, width=704, height=704,
                num_inference_steps=27, guidance_scale=6.4,
                generator=torch.Generator().manual_seed(SEED)).images[0]
    tile.save(out / "sdxl-ceramic.png")
    (out / "material.json").write_text(json.dumps({
        "model": MODEL, "revision": REVISION, "seed": SEED, "prompt": PROMPT, "negative": NEGATIVE,
        "size": [704, 704], "steps": 27, "cfg": 6.4,
    }, indent=2), encoding="utf-8")
    print("Generated SDXL ceramic material", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    create(parser.parse_args().out)
