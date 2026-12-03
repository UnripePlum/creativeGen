"""Generate a text-only SDXL baseline before adding any stripe constraints."""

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


SIZE = (704, 1024)
STEPS = 28
GUIDANCE = 6.2
SEEDS = (94, 1739)
PROMPTS = {
    "name": "Mona Lisa by Leonardo da Vinci",
    "description": (
        "Mona Lisa (La Gioconda) by Leonardo da Vinci, Renaissance oil painting on wood. "
        "A seated woman in a dark dress and veil, facing the viewer with a faint closed-mouth smile, "
        "her right hand resting across her left hand in the foreground. "
        "A hazy river landscape and winding paths behind her, muted olive and amber hues. "
        "Show the painting edge to edge."
    ),
}
FRAME_NEGATIVE = "picture frame, museum wall, gallery interior, angled photograph, glass glare, signage"
REFINEMENT_PROMPTS = {
    "no-frame": (PROMPTS["name"], FRAME_NEGATIVE),
    "painted-panel": (
        "Mona Lisa by Leonardo da Vinci, straight-on view of the Renaissance oil-on-panel portrait, "
        "the painted surface fills the entire image, soft sfumato and muted olive brown tones",
        FRAME_NEGATIVE,
    ),
    "soft-sfumato": (
        "Mona Lisa by Leonardo da Vinci, La Gioconda. Renaissance oil portrait, subtle sfumato, "
        "gently modeled eyes and a faint smile, dark hair framing the face, folded hands below, "
        "a distant river landscape. Flat view of the entire painted panel.",
        FRAME_NEGATIVE + ", harsh spotlight, plastic skin, hard black eye makeup",
    ),
}


def main(output: Path, refine: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    files = []
    prompts = REFINEMENT_PROMPTS if refine else {name: (prompt, None) for name, prompt in PROMPTS.items()}
    seeds = (94, 391) if refine else SEEDS

    for condition, (prompt, negative_prompt) in prompts.items():
        for seed in seeds:
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=SIZE[0],
                height=SIZE[1],
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                generator=torch.Generator().manual_seed(seed),
            ).images[0]
            filename = f"{condition}-{seed}.png"
            image.save(output / filename)
            files.append({"file": filename, "condition": condition, "seed": seed})
            print(filename, flush=True)

    settings = {
        "model": MODEL,
        "revision": REVISION,
        "scheduler": type(pipe.scheduler).__name__,
        "size": SIZE,
        "steps": STEPS,
        "guidance": GUIDANCE,
        "prompts": {name: prompt for name, (prompt, _) in prompts.items()},
        "outputs": files,
    }
    if refine:
        settings["negative_prompts"] = {name: negative for name, (_, negative) in prompts.items()}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    main(args.output, args.refine)
