"""Extrude the same scalar field that produced the original contour print."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gradient_print import fields


DISPLAY=(92,62)
OBJECTIVES=("moon","reflection")


def print_uri(path):
    picture=Image.open(path).convert("RGB")
    picture.thumbnail((700,510),Image.Resampling.LANCZOS)
    raw=io.BytesIO()
    picture.save(raw,format="JPEG",quality=94,optimize=True)
    return "data:image/jpeg;base64,"+base64.b64encode(raw.getvalue()).decode("ascii")


def build(study, output):
    with np.load(study/"real-gradients.npz") as recorded:
        maps={name:{k.split('/',1)[1]:recorded[k]
                    for k in recorded.files if k.startswith(name+'/')} for name in OBJECTIVES}
        assert all(len(stats)==6 for stats in maps.values())
    heights={name:np.sqrt(np.maximum(field-.034,0)).astype(np.float32)
             for name,field in fields(maps).items()}
    cap=max(float(values.max()) for values in heights.values())
    targets={}
    for name,height in heights.items():
        assert np.isfinite(height).all() and height.max()>.5
        downsized=np.asarray(Image.fromarray(height).resize(DISPLAY,Image.Resampling.BILINEAR))
        quantized=np.rint(downsized/cap*65535).astype('<u2')
        assert np.abs(quantized.astype(float)*cap/65535-downsized).max()<.00003
        targets[name]=dict(height=base64.b64encode(quantized.tobytes()).decode('ascii'),
                           flat=print_uri(study/f"{name}-gradient-etching.png"))
        peak=np.unravel_index(np.argmax(height), height.shape)
        print(name,"underlying peak (x, y)",int(peak[1]),int(peak[0]),"display maximum",float(downsized.max()))
    template=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    data=dict(cols=DISPLAY[0],rows=DISPLAY[1],cap=cap,interval=2*np.pi/139,targets=targets)
    page=template.replace('__RELIEF_DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))
    assert len(page.encode('utf-8'))<1000000
    output.write_text(page,encoding='utf-8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('output',type=Path)
    build(**vars(cli.parse_args()))
