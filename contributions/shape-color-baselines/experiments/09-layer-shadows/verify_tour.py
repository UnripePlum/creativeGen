"""Review the rendered wall instead of assuming each digital move looks different."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def compare(model,rendered,out):
    metadata = json.loads(model.with_suffix(".json").read_bytes())
    size = len(metadata["moves"])
    assert size==64 and metadata["loop_state"]==64
    full,wall = [],[]
    for i in range(size+1):
        with Image.open(rendered/f"state-{i}.png") as src:
            frame = src.convert("RGB")
            w,h = frame.size
            crop = frame.crop((round(.55*w),round(.05*h),round(.96*w),round(.79*h)))
            wall.append(np.asarray(crop,dtype=np.int16))
            full.append(frame.resize((384,216),Image.Resampling.LANCZOS))
    changes = []
    for i in range(size):
        difference = np.max(np.abs(wall[i]-wall[i+1]),axis=-1)
        amount = int(np.count_nonzero(difference>=18))
        changes.append(dict(from_state=i,to_state=i+1,changed_wall_pixels=amount,
                            wall_fraction=float(amount/difference.size),move=metadata["moves"][i]))
    first_last = np.max(np.abs(wall[0]-wall[-1]),axis=-1)
    assert all(move["changed_wall_pixels"]>0 for move in changes)
    out.mkdir(parents=True,exist_ok=True)
    serial = Image.new("RGB",(8*200,8*143),"#151e23")
    draw = ImageDraw.Draw(serial)
    for i,frame in enumerate(wall[:-1]):
        top,left = (i//8)*143,(i%8)*200
        picture = Image.fromarray(frame.astype(np.uint8))
        picture.thumbnail((180,120),Image.Resampling.LANCZOS)
        serial.paste(picture,(left+(200-picture.width)//2,top+1))
        angles = metadata["color_tour"]["all_poses"][i]
        draw.text((left+16,top+120),f"{i+1:02d}    "+"  ".join(str(a*90) for a in angles),fill="#f0e3ca")
    serial.save(out/"64-wall-states.jpg",quality=94)
    closest = sorted(changes,key=lambda f:f["changed_wall_pixels"])[:4]
    panel = Image.new("RGB",(768,4*245),"#171e24")
    hud = ImageDraw.Draw(panel)
    for y,mark in enumerate(closest):
        before,after = mark["from_state"],mark["to_state"]
        panel.paste(full[before],(0,y*245))
        panel.paste(full[after],(384,y*245))
        hud.text((10,y*245+221),f"Moves {before:02d} to {after:02d}  |  "
                 f"{mark['changed_wall_pixels']:,} pixels changed in the wall crop",fill="#ebdec3")
    panel.save(out/"subtlest-turns.jpg",quality=92)
    values = [r["changed_wall_pixels"] for r in changes]
    summary = dict(frames_compared=len(full),turns=len(changes),rgb_channel_change_threshold=18,
                   weakest_wall_change=min(values),typical_wall_change=float(np.median(values)),
                   first_last_pixels_changed=int(np.count_nonzero(first_last)),
                   first_last_pixels_over_threshold=int(np.count_nonzero(first_last>=18)),moves=changes)
    (out/"rendered-turns.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k!="moves"}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("rendered",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    compare(a.model,a.rendered,a.out)
