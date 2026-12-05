"""Print the colour table of the write-up (2.4) from pictures ``barpix_sample`` saved.

  python scripts/colour_table.py --exp configs/stripes/wavepix_fruit.yaml           # print the table
  python scripts/colour_table.py --exp configs/stripes/wavepix_fruit.yaml --faces   # print the face names, comma-separated
  python scripts/colour_table.py --exp configs/stripes/wavepix_fruit.yaml --folder 'stage 1'   # print a stage's folder

For each ``experiment.colour_table.fruits`` entry (fruit name -> ``apply.faces`` names) and each
``experiment.colour_table.stages`` entry (stage name -> output folder of a ``barpix_sample`` run), reads
<outputs>/<folder>/<face>/s<seed>.png for ``apply.seeds`` and reports the mean share of the fruit region that shows
the fruit's own colour (``stripes.colourtable``). The region comes from the photo before the light is mixed in, with the same code
``barpix_sample`` uses (``stripes.autocrop.view_of``, ``stripes.faces.prepared_colour``). Reads pictures only; no GPU.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.stripes.autocrop import view_of
from shadowgen.stripes.colourtable import Row, subject_colour_share, table
from shadowgen.stripes.faces import prepared_colour


def rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    parser.add_argument("--faces", action="store_true", help="print the apply.faces names the table needs and stop")
    parser.add_argument("--folder", default=None, help="print the output folder of this stage and stop")
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ex, ap = cfg.experiment, cfg.experiment["apply"]
    spec = ex["colour_table"]
    if args.folder:
        print(spec["stages"][args.folder])
        return
    if args.faces:
        print(",".join(str(f) for faces in spec["fruits"].values() for f in faces))
        return
    size, root = int(ex["size"]), cfg.paths.outputs.parent
    subject_margin, violation_margin = float(ap["subject_margin"]), float(ap["violation_margin"])
    rows = []
    for fruit, faces in spec["fruits"].items():
        for face in faces:
            src = ap["faces"][face]
            src = {"path": src} if isinstance(src, str) else dict(src)
            view = view_of(root / src["path"], size, ex["tone"], src, ap)
            family = int(view.cast[2])
            photo = prepared_colour(root / src["path"], size, ex["tone"], view.box)   # before the light, as view_of
            for stage, folder in spec["stages"].items():
                for seed in ap["seeds"]:
                    pic = rgb(cfg.paths.outputs / folder / face / f"s{int(seed)}.png")
                    share = subject_colour_share(pic, photo, family, subject_margin, violation_margin)
                    rows.append(Row(fruit, stage, share))
                    print(json.dumps({"fruit": fruit, "stage": stage, "face": face, "seed": int(seed),
                                      "share_pct": round(100 * share, 3)}), flush=True)
    got = table(rows)
    stages = list(spec["stages"])
    print("\nfruit colour left inside the fruit, % (mean over pictures)")
    print("fruit".ljust(10) + "".join(s.rjust(12) for s in stages) + "   pictures")
    for fruit in spec["fruits"]:
        cells = [got[(fruit, s)] for s in stages]
        print(fruit.ljust(10) + "".join(f"{100 * m:12.2f}" for m, _ in cells) + f"   {cells[0][1]}")


if __name__ == "__main__":
    main()
