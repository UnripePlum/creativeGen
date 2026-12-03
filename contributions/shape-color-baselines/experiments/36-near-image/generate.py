"""Generate candidate close-view motifs from SDXL using text and recorded seeds."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "32-monalisa-zoom"))
from render import MODEL, REVISION, model

PROMPTS = {
    "eye": "A single wide open human eye seen from straight ahead, bold white engraved contours on a perfectly black background, white oval eyelids and a round iris with a large black pupil, centered horizontally in the center of the composition, no face, no other objects, crisp minimal black and white screen print",
    "print": "One enormous plain upright oval fingerprint in white ink on absolutely pure black paper, bold separated flowing whorl ridges and one spiral core, high contrast scientific ink print, center fills the frame, crisp white contours, negative space",
    "moth": "One unmistakable moth, wings spread symmetrically, stark white fine botanical engraving on solid black, feelers, two broad wings with hollow dark markings, whole centered moth occupies most of the frame, black background.",
    "oval": "One small isolated oval fingerprint stamp, a clean white human thumbprint made of thin ridges like a real inked forensic impression, vertical upright oval with a clear entire free boundary, put it alone in the center of blank completely black paper, separated white tapered broken ridge endings, simple black and white ink print, one fingerprint, lots of untouched dark negative space around it",
    "loop": "A single isolated white-ink human fingerprint loop pattern on pure black paper, recognizable fingerprint of one thumb, fine white ridges in a vertical egg-shaped patch, ridges taper out naturally at its edges, portrait crop with wide surrounding empty black margin, very simple, monochrome, no other features",
}
NEGATIVE = "color, borders, frame, writing, words, signature, letters, gray background, blurred edges, noise, multiple objects"
WIDTH, HEIGHT, STEPS, GUIDANCE = 768, 1152, 28, 6.0


def main(output, motifs, seeds):
    output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    records = []
    for motif in motifs:
        for seed in seeds:
            result = pipe(PROMPTS[motif], negative_prompt=NEGATIVE, height=HEIGHT, width=WIDTH,
                          num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                          generator=torch.Generator().manual_seed(seed)).images[0]
            name = f"{motif}-{seed}.png"
            result.save(output / name)
            records.append(dict(motif=motif, seed=seed, file=name))
            print(name, flush=True)
    settings = dict(model=MODEL, revision=REVISION, width=WIDTH, height=HEIGHT, steps=STEPS, guidance=GUIDANCE,
                    prompts=PROMPTS, negative=NEGATIVE, outputs=records)
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--motifs", nargs="+", choices=tuple(PROMPTS), default=["eye","print","moth"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[31, 118])
    args = parser.parse_args()
    main(args.output, args.motifs, args.seeds)
