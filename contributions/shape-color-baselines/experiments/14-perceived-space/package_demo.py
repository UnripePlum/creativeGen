"""Bundle the self-contained interactive viewer with all generated samples."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from scene import inspect, route


def package(out):
    config = json.loads((out / "sampling.json").read_text(encoding="utf-8"))
    result = {}
    for seed in config["seeds"]:
        group = {}
        for label in config["labels"]:
            field = np.load(out / f"{label}-{seed}.npy")
            connected, _ = inspect(field)
            texels = np.rint((field.clip(-1, 1) + 1) * 127.5).astype(np.uint8)
            group[label] = {
                "field": b64encode(texels.tobytes()).decode("ascii"),
                "air": ["".join("1" if cell else "0" for cell in row) for row in connected],
                "path": route(connected, label).round(4).tolist(),
            }
        result[seed] = group
    data = dict(aperture=config["aperture"], samples=result, initialSeed=config["seeds"][0])
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8-sig")
    (out / "perceived-space.html").write_text(
        template.replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    package(parser.parse_args().out)
