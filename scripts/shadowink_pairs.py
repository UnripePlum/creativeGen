"""Contact sheet of training pairs, to look at before any GPU time is spent.

Usage: python scripts/shadowink_pairs.py --exp configs/shadowink/base.yaml
Writes <output_dir>/<run_name>/pairs_sheet.png (condition left, target right in each cell)
and prints how many sketches each category accepts.
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.shadowink.dataset import draw_pair, load_sketches
from shadowgen.shadowink.pairs import PairSpec, render_pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    spec = PairSpec.from_mapping(ex["pairs"])
    sketches, subjects = load_sketches(cfg.root / ex["data_dir"], ex["quickdraw"]["categories"])

    # Share of sketches that pass every pair limit, on the first ``acceptance_sample`` per subject.
    limit = int(ex["preview"]["acceptance_sample"])
    tried, accepted = Counter(), Counter()
    for n, (strokes, subject) in enumerate(zip(sketches, subjects)):
        if tried[subject] < limit:
            tried[subject] += 1
            accepted[subject] += render_pair(strokes, spec, np.random.default_rng([cfg.seed, n])) is not None
    for subject in tried:
        print(f"{subject}: {accepted[subject]}/{tried[subject]} accepted", flush=True)

    view = ex["preview"]
    count, columns, thumb = int(view["count"]), int(view["columns"]), int(view["thumb_px"])
    rows = (count + columns - 1) // columns
    label_h = 14
    sheet = Image.new("L", (columns * thumb * 2, rows * (thumb + label_h)), 255)
    draw = ImageDraw.Draw(sheet)
    for n in range(count):
        index, pair = draw_pair(sketches, spec, np.random.default_rng([cfg.seed, n]))
        x, y = (n % columns) * thumb * 2, (n // columns) * (thumb + label_h)
        for k, image in enumerate((pair.condition, pair.target)):
            sheet.paste(Image.fromarray(image).resize((thumb, thumb), Image.LANCZOS), (x + k * thumb, y + label_h))
        draw.text((x + 2, y + 1), subjects[index], fill=0)
        draw.rectangle([x, y, x + thumb * 2 - 1, y + thumb + label_h - 1], outline=160)
    out = cfg.root / ex["output_dir"] / ex["run_name"] / "pairs_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"sheet -> {out}", flush=True)


if __name__ == "__main__":
    main()
