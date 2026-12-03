"""Check held sky shapes and the shapes seen from the middle of real layer turns."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from cube_raster import build_raster
from four_grid import CELLS, quarter
from search import rotate
from twelve_hours import HOURS, sky_shape
from twelve_hours_stage import Theatre, act, cubie_surface, wall_readings


def inspect(asset, renderer, motion=True):
    info=json.loads((asset/"study.json").read_bytes())
    selected=info["selected"]
    n=info["n"]
    profile=info.get("sky_profile")
    with np.load(asset/"cube.npz") as data:
        points,goals=data["indices"],data["goals"]
    mesh,normals,tags=cubie_surface(points,n,.10)
    stage=Theatre(n,mesh,normals,tags[:,1]%3,(320,180),selected["tilt"],selected["scale"],
                  True,True,1.70,True,None,profile)
    stage.visible_projection=stage.projection_coverage=[1.,1.]
    count=goals.shape[-1]
    coord=((np.arange(count)+.5)/count-.5)*n
    x0,z0=stage.light_origin
    rows=np.rint((z0+coord)*stage.light_step).astype(int)
    cols=np.rint((coord-x0)*stage.light_step).astype(int)
    x,z=np.meshgrid(coord/n,-coord/n)
    gate=stage.light_window(np.stack((x,z),axis=-1)*n,1)>0
    pauses=[]
    states=[]
    midst=[]
    scratch=[]

    def exposure(faces,wall):
        stage.use_lamp(wall)
        local=rotate(faces.reshape(-1,3),2,stage.beams[wall]*np.pi/180)
        vertices=stage.light_coordinates(local)
        depth,_=renderer(vertices,stage.tri,stage.light_size,stage.light_size)
        return depth

    for i,group in enumerate(selected["route"]):
        stage.light_rasters=[exposure(mesh,0),exposure(mesh,1)]
        reading,actual=wall_readings(stage,goals[2*i:2*i+2],HOURS[i],n)
        labels,_=ndimage.label(actual[1])
        area=np.bincount(labels[actual[1]])
        reading["islands_pct"]=float(1.-area.max()/area.sum()) if len(area) else 1.
        pauses.append(reading)
        states.append(actual[1])
        if motion:
            moved,_=act(mesh,normals,tags,group,.5)
            depth=exposure(moved,1)
            mask=(depth>=stage.receiver_depth)[np.ix_(rows,cols)] & gate
            expected=sky_shape(-x,z,i+.5,selected["scale"],profile)
            match=float((mask&expected).sum()/max(1,(mask|expected).sum()))
            midst.append(match)
            scratch.append(mask)
        mesh,normals=act(mesh,normals,tags,group,1.)
        tags=quarter(tags,CELLS,group)
    canvas=Image.new("RGB",(1200,442 if motion else 222),(26,34,42))
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype("segoeui.ttf",14)
    for row,group in enumerate((states,scratch) if motion else (states,)):
        for i,mask in enumerate(group):
            view=Image.new("RGB",(count,count),(33,43,53))
            view.paste((209,237,246),(0,0,count,count),Image.fromarray(mask))
            view=view.crop((round(.12*count),round(.17*count),round(.88*count),round(.75*count)))
            x0=(i%6)*200+3
            y0=(2*row+i//6)*111+3
            canvas.paste(view.resize((194,90),Image.Resampling.LANCZOS),(x0,y0+17))
            draw.text((x0+3,y0),f"{HOURS[i]:02d}"+(" / 45° turn" if row else ""),font=font,fill=(212,218,222))
    canvas.save(asset/"sky-review.jpg",quality=95)
    report=dict(stops=pauses,midpoints=midst)
    (asset/"sky-review.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    digits=[r["digits"] for r in pauses]
    sky=[r["iou"][1] for r in pauses]
    print(asset.name,sum(d==f"{h:02d}" for d,h in zip(digits,HOURS)),digits,
          "sky",np.round(sky,2),"mid",np.round(midst,2),flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("assets",type=Path,nargs="+")
    options=p.parse_args()
    native=build_raster(options.native)
    for asset in options.assets:
        inspect(asset,native)
