"""Embed the two selected SDXL outputs in the local perception demo."""

import argparse
import base64
import json
from pathlib import Path


def main(out, names, coords):
    images = []
    for i, name in enumerate(names):
        raw = (out / f"{name}.png").read_bytes()
        images.append({
            "name": name,
            "url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
            "point": coords[i*2:i*2+2],
        })
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8-sig")
    (out / "memory-color.html").write_text(
        template.replace("__DATA__", json.dumps(images, separators=(",", ":"))), encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs=2)
    parser.add_argument("--coords", nargs=4, type=int, required=True)
    args = parser.parse_args()
    main(args.out, args.names, args.coords)
