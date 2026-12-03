"""Build the self-contained offline shadow workbench from the shared scene renderer."""

import argparse
import base64
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from search import OUT


def example(path,label):
    with np.load(path) as bundle:
        raster=bundle['targets']
    held=[]
    for image in raster:
        pixels=Image.fromarray(image.astype(np.uint8)*255).resize((27,27),Image.Resampling.LANCZOS)
        data=(np.asarray(pixels)>=128).astype(np.uint8)
        held.append(base64.b64encode(data.tobytes()).decode('ascii'))
    return dict(label=label,masks=held)


def bundle(out,capture=False):
    here=Path(__file__).resolve().parent
    drawing=(here/'workbench.html').read_text(encoding='utf-8')
    core=(here/'workbench-core.js').read_text(encoding='utf-8')
    scene=(here/'spatial-view.html').read_text(encoding='utf-8')
    outlines='\n'.join(re.findall(r'<script type="x-shader/[^\"]+"[^>]+>.*?</script>',scene,flags=re.S))
    shared=scene[scene.index('const identity = '):scene.index('function run()')]
    setup=('let canvas=document.querySelector("#room");\n'
           'const settings={group_centers:ShadowWorkbench.centers,light_tilt:[0,0]};\n')
    saved=here/'workbench-presets.json'
    if capture:
        samples=[example(OUT/'polish-tides/retouched/compact.npz','돛배 · 파도 · 고래'),
                 example(OUT/'clear-set/full-night/connected/branched-2.npz','박쥐 · 달 · 문어'),
                 example(OUT/'hangul-light/mixed/best.npz','물 · 빛 · 결')]
        saved.write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')
    else:
        samples=json.loads(saved.read_bytes())
    result=drawing.replace('__SHADERS__',outlines).replace('__SCENE__',setup+shared)
    result=result.replace('__CORE__',core).replace('__PRESETS__',json.dumps(samples,ensure_ascii=False))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(result,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--capture-presets',action='store_true')
    args=parser.parse_args()
    bundle(args.out,args.capture_presets)
