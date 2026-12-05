"""Make the enlarged areas of write-up Figure 3 (bottom row) from the two saved pear pictures.

  python scripts/fig3_crop.py --exp configs/stripes/wavepix_fruit.yaml

Reads ``experiment.fig3``: ``pictures`` (name -> picture under <outputs>, made by README steps 5 and 6), ``box``
(left, top, right, bottom px, the same for every picture), ``scale`` and ``output_subdir``. Writes
<outputs>/<output_subdir>/<name>_zoom.png (``stripes.zoomcrop``: crop and nearest-neighbour resize only). No GPU.
"""
from __future__ import annotations

import argparse

from PIL import Image

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.stripes.zoomcrop import zoom_crop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    spec = cfg.experiment["fig3"]
    out = cfg.paths.outputs / spec["output_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    for name, rel in spec["pictures"].items():
        with Image.open(cfg.paths.outputs / rel) as im:
            zoomed = zoom_crop(im.convert("RGB"), spec["box"], int(spec["scale"]))
        path = out / f"{name}_zoom.png"
        zoomed.save(path)
        print(path, zoomed.size, flush=True)


if __name__ == "__main__":
    main()
