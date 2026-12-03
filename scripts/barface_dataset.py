"""Build the training set for the bar-portrait LoRA: freely licensed face photos turned into bar pictures.

  python scripts/barface_dataset.py --exp configs/stripes/barface_dataset.yaml

Each source photo (``dataset.source_dir``, sorted by name, ``dataset.count`` of them from ``dataset.start``)
goes through ``stripes.faces.prepared_colour`` and ``stripes.bars.colour_bar_layout`` (the same line halftone
as configs/stripes/bars.yaml). Writes <data_dir>/raw/<name>.png, <data_dir>/keep.txt (the list
``scripts/rok_lora_train.py`` reads) and <data_dir>/manifest.jsonl (source file, dataset, licence, layout) for
the write-up. CPU only. The photos are training data only, never inference inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from shadowgen.stripes.bars import BarLayoutSpec, colour_bar_layout
from shadowgen.stripes.faces import prepared_colour

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True)
    cfg = OmegaConf.to_container(OmegaConf.load(ap.parse_args().exp), resolve=True)["dataset"]
    root = Path(__file__).resolve().parent.parent
    src, out = root / cfg["source_dir"], root / cfg["data_dir"]
    (out / "raw").mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    files = files[int(cfg["start"]):int(cfg["start"]) + int(cfg["count"])]
    spec, size = BarLayoutSpec.from_mapping(cfg["layout"]), int(cfg["size"])
    names = []
    with open(out / "manifest.jsonl", "w") as fh:
        for p in files:
            name = f"{p.stem}.png"
            layout = colour_bar_layout(prepared_colour(p, size, cfg["tone"]), spec)
            Image.fromarray((layout.transpose(1, 2, 0) * 255).astype(np.uint8)).save(out / "raw" / name)
            fh.write(json.dumps({"file": name, "source": str(p.relative_to(src)), "dataset": cfg["source_name"],
                                 "dataset_url": cfg["source_url"], "licence": cfg["source_licence"],
                                 "change": "line halftone (stripes.bars)", "layout": cfg["layout"],
                                 "tone": cfg["tone"]}) + "\n")
            names.append(name)
    (out / "keep.txt").write_text("\n".join(names) + "\n")
    print(f"{len(names)} bar pictures in {out / 'raw'}")


if __name__ == "__main__":
    main()
