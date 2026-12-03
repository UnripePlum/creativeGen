"""Put the recorded SDXL gradient maps into the rotatable depth view."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


LAYERS=(
    ("up-fine","출력 쪽 · 미세 해상도"),
    ("up-middle","출력 쪽 · 중간 층"),
    ("up-coarse","출력 쪽 · 저해상도"),
    ("bottleneck","병목 층"),
    ("entry","입력 쪽 · 첫 층"),
    ("latent","입력 잠재값"),
)
OBJECTIVES=("crescent","broken-reflection")
DISPLAY=(53,35)


def encode_image(path):
    thumbnail=Image.open(path).convert("RGB")
    thumbnail.thumbnail((550,375),Image.Resampling.LANCZOS)
    data=io.BytesIO()
    thumbnail.save(data,format="JPEG",quality=88,optimize=True)
    return "data:image/jpeg;base64,"+base64.b64encode(data.getvalue()).decode("ascii")


def build(study,output):
    fields={name:[] for name in OBJECTIVES}
    report={name:{} for name in OBJECTIVES}
    with np.load(study/"real-gradients.npz") as raw:
        for layer,_ in LAYERS:
            values={name:raw[f"{name}/{layer}"] for name in OBJECTIVES}
            assert all(np.isfinite(v).all() and v.max()>0 for v in values.values())
            common=max(float(np.percentile(v,99.6)) for v in values.values())
            for name,v in values.items():
                projected=np.asarray(Image.fromarray(v).resize(DISPLAY,Image.Resampling.BILINEAR))
                visual=np.uint8(np.rint(255*(projected/common).clip(0,1)**.64))
                fields[name].append(base64.b64encode(visual.tobytes()).decode("ascii"))
                report[name][layer]=dict(shape=v.shape,reference=common,strong_pixels=int((visual>=127).sum()))
    data=dict(original=encode_image(study/"original.png"),labels=[label for _,label in LAYERS],
              cols=DISPLAY[0],rows=DISPLAY[1],fields=fields)
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    content=template.replace("__DEPTH_DATA__",json.dumps(data,ensure_ascii=False,separators=(",",":")))
    assert len(content.encode("utf-8"))<1000000
    output.write_text(content,encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("output",type=Path)
    build(**vars(p.parse_args()))
