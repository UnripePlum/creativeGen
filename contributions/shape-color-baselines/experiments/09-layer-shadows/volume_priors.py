"""Propose smoother layer envelopes for a second optical fit of the 3D volume."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from detail_orbits import list_layers
from evaluate_layers import forecast
from train_layers import LayerDiffusion


def build(weights,model,out,device):
    receipt = json.loads(model.with_suffix(".json").read_bytes())
    safe = [(1,-1,receipt["moves"][0][2]),(1,1,receipt["moves"][1][2])]
    if list(map(tuple,receipt["moves"]))!=safe:
        raise ValueError("The learned envelope expects a front-then-rear choreography")
    with np.load(model) as data:
        original = list_layers(data["points"],receipt["n"])
        orthographic = data["shadows"]
    trained = torch.load(weights,map_location=device,weights_only=True)
    generator = LayerDiffusion(trained["width"]).to(device).eval()
    generator.load_state_dict(trained["net"])
    estimates = forecast(generator,orthographic,safe,trained["grid"],device,99926,12)
    learned = .18*original+.82*np.median(estimates,axis=0)
    filtered = ndimage.gaussian_filter(original.astype(np.float32),(0,1.5,1.5))
    out.mkdir(parents=True,exist_ok=True)
    for tag,values in (("learned",learned),("local-filter",filtered)):
        np.save(out/f"{tag}.npy",values.astype(np.float32))
    canvas = Image.new("L",(720,720),234)
    for i,images in enumerate((original,filtered,learned)):
        for j,mask in enumerate(images):
            tile = Image.fromarray((230-202*mask).astype(np.uint8)).resize((224,224),Image.Resampling.BICUBIC)
            canvas.paste(tile,(j*240+8,i*240+8))
    canvas.save(out/"prior-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = parser.parse_args()
    build(args.weights,args.model,args.out,args.device)
