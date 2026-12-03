"""Export an offline WebGL model with real-time wall shadows."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from render import load_model


def package(model, out, smooth):
    info, scene, tags, _, _ = load_model(model, .18, (960,432), 1, smooth)
    if smooth:
        vertices = scene.faces[:,:3].reshape(-1,3)
        repeat = 3
    else:
        vertices = scene.faces[:,[0,1,2,0,2,3]].reshape(-1,3)
        repeat = 6
    data = np.column_stack((vertices, np.repeat(scene.normal,repeat,axis=0),
                            np.repeat(tags,repeat,axis=0), np.repeat(scene.color,repeat))).astype("<f4")
    settings = {key:info[key] for key in ("n","moves","subjects","checkpoints")}
    source = Path(__file__).with_name("live.html").read_text(encoding="utf-8")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(source.replace("__SCENE__",json.dumps(settings))
                         .replace("__GEOMETRY__",base64.b64encode(data.tobytes()).decode("ascii")),encoding="utf-8")
    print(len(vertices),"vertices",out.stat().st_size,"bytes",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--smooth",type=float,default=.46)
    args=parser.parse_args()
    package(args.model,args.out,args.smooth)
