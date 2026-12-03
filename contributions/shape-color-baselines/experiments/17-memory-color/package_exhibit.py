"""Bundle the source photograph and measured SDXL scores in the exhibit."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np
from PIL import Image


def package(run):
    picture = run / "final" / "tomato-113.png"
    probe = json.loads((run / "sdxl-color-probe" / "scores.json").read_text(encoding="utf-8"))
    patch = dict(x=537, y=313, side=24)
    x, y, radius = patch["x"], patch["y"], patch["side"] // 2
    image = np.asarray(Image.open(picture).convert("RGB"))
    if image.shape != (512, 768, 3):
        raise ValueError(f"Unexpected photograph size: {image.shape}")
    area = image[y-radius:y+radius, x-radius:x+radius]
    avg = area.mean((0, 1))
    r, g, b = image.transpose(2, 0, 1)
    colors = ("red", "cyan")
    scores = {
        name: {color: probe["results"][key]["averages"][color] for color in colors}
        for name, key in (("plain", "illusion_plain"), ("lit", "illusion_cyan_light"))
    }
    data = dict(patch=patch, rgb=np.rint(avg).astype(int).tolist(),
                level=round(float(avg @ [0.2126, 0.7152, 0.0722])),
                count=int(r.size), redCount=int((r >= np.maximum(g, b)).sum()),
                repeats=len(probe["timesteps"]) * probe["repeats_per_timestep"],
                scores=scores, url="data:image/png;base64," + b64encode(picture.read_bytes()).decode("ascii"))
    template = Path(__file__).with_name("exhibit.html").read_text(encoding="utf-8-sig")
    (run / "a-point-of-color.html").write_text(template.replace(
        "__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    package(parser.parse_args().run)
