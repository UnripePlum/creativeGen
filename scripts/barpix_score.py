"""Score bar pictures (rule and model) against the portraits they carry: seen small, hidden large?

  python -m shadowgen.gpu_guard -- python scripts/barpix_score.py --exp configs/stripes/barpix.yaml

Reads <outputs>/<apply.output_subdir>/<name>/{rule,s<seed>}.png and the portraits of ``apply.faces``. Writes
scores.tsv there: tone@<px> (picture shown at that many pixels vs the portrait, high = shows when shrunk), structure (SSIM at full
size, low = hidden when large), id@<px> (CLIP probability of the right portrait among ``apply.faces`` at each
viewing size), reveal = mean id over ``score.small_sizes``, leak = id at the largest size, gap = reveal - leak.
``stripes.barscore`` has the definitions. CLIP is a non-generative model used for scoring only. People judge.
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.metrics.clip_score import ClipScorer
from shadowgen.stripes import barscore
from shadowgen.stripes.faces import prepared_colour


def rgb(path, size: int) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, ap, sc = cfg.experiment, cfg.experiment["apply"], cfg.experiment["score"]
    out = cfg.paths.outputs / ap["output_subdir"]
    size, sizes = int(sc["size"]), [int(s) for s in sc["sizes"]]
    small = [sizes.index(int(s)) for s in sc["small_sizes"]]
    names = list(ap["faces"])
    faces = [prepared_colour(cfg.paths.outputs.parent / ap["faces"][n], size, dict(ex["tone"], saturation=1.0))
             for n in names]

    labels, pics, own = [], [], []
    for i, name in enumerate(names):
        for kind in ["rule"] + [f"s{int(s)}" for s in ap["seeds"]]:
            path = out / name / f"{kind}.png"
            if path.exists():
                labels.append(f"{name}\t{kind}"); pics.append(rgb(path, size)); own.append(i)
    scorer = ClipScorer(sc["clip"]["model"], sc["clip"]["pretrained"], cfg.device, None)
    ident = barscore.identify(scorer, pics, own, faces, sizes)
    tone_sizes = [int(s) for s in sc["tone_sizes"]]
    with open(out / "scores.tsv", "w") as fh:
        fh.write("face\tpicture\t" + "\t".join(f"tone@{s}" for s in tone_sizes) + "\tstructure\t" + "\t".join(f"id@{s}" for s in sizes) + "\treveal\tleak\tgap\n")
        for k, label in enumerate(labels):
            reveal, leak = float(ident[k, small].mean()), float(ident[k, -1])
            row = [*[barscore.tone(pics[k], faces[own[k]], size / s / 2.0) for s in tone_sizes], barscore.structure(pics[k], faces[own[k]]),
                   *ident[k], reveal, leak, reveal - leak]
            fh.write(label + "\t" + "\t".join(f"{v:.3f}" for v in row) + "\n")
    print(open(out / "scores.tsv").read())


if __name__ == "__main__":
    main()
