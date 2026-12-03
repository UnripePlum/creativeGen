"""Build a standalone comparison of the three optical conditions, with the SDXL probe."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


def url(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def package(out):
    summary = json.loads((out/"relight.json").read_text(encoding="utf-8"))
    probe = json.loads((out/"sdxl-probe.json").read_text(encoding="utf-8"))
    keys = ("neutral", "cyan", "background", "relit-neutral")
    images = {key:url((out/f"{key}.png").read_bytes()) for key in keys}
    mask = np.asarray(Image.open(out/"cloth-mask.png")) != 0
    overlay = np.zeros((*mask.shape,4),dtype=np.uint8)
    overlay[...,:3]=117
    overlay[...,3]=(~mask).astype(np.uint8)*255
    stream=BytesIO()
    Image.fromarray(overlay).save(stream,format="PNG")
    images["overlay"]=url(stream.getvalue())
    probes={step:dict(images=[url((out/f"sdxl-{step}-{k}.png").read_bytes()) for k in keys[:2]],
                      a=result["cyan_minus_neutral"][0])
            for step,result in probe["results"].items()}
    payload=dict(images=images,probe=probes,pixels=summary["cloth_pixels"],
                 measured=dict(cloth=summary["fixed_mean_rgb"],paper=summary["paper_mean_rgb"]))
    template=Path(__file__).with_name("viewer.html").read_text(encoding="utf-8-sig")
    (out/"same-cloth.html").write_text(template.replace("__DATA__",json.dumps(payload,separators=(",",":"))),
                                      encoding="utf-8")
    width,height=summary["resolution"]
    gap,rim=10,12
    board=Image.new("RGB",(width*2+rim*2+gap,height+rim*2),"#242424")
    for i,k in enumerate(keys[:2]):
        board.paste(Image.open(out/f"{k}.png"),(rim+i*(width+gap),rim))
    board.save(out/"first-look.png")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    package(parser.parse_args().out)
