"""Render all sixty-four depth turns into a self-contained viewer."""

import argparse
import base64
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image

from render import BEAM_STYLES, load_model, transform
from search import layer_mask


def create(model,destination,smooth,clearance,style,signed,penumbra,continuous,tilt,tight=False,protect_thin=False,
           slab_relief=False,pigments=None,solid_slabs=False,framing=None,environment=None):
    info,scene,tags,_,_ = load_model(model,clearance,(768,432),2,smooth,style,continuous=continuous,
                                 signed=signed,penumbra=penumbra,tilt=tilt,tight=tight,protect_thin=protect_thin,
                                 slab_relief=slab_relief,pigments=pigments,solid_slabs=solid_slabs,framing=framing,
                                 soft_normals=solid_slabs)
    if environment is not None:
        scene.environment=environment
        scene.prepare_satin()
        scene.prepare_canvas()
    with np.load(model) as data:
        key = "directional_depth_shadows" if "directional_depth_shadows" in data and np.allclose(tilt,info.get("fit_tilt",(0,0))) else "depth_shadows"
        expected = data[key]
    states = []
    widths = []
    extended = []
    wall_projections = []
    ious = []
    projection = []
    for turns in product(range(4), repeat=3):
        faces,normals = scene.faces,scene.normal
        for layer,steps in enumerate(turns):
            if steps:
                moved = layer_mask(tags,scene.n,1,layer-1)
                faces,normals = transform(faces,normals,moved,1,steps*np.pi/2)
        picture = scene.render(faces,normals)
        wall_mask = scene.wall_mask()
        wall_projections.append(wall_mask.tobytes())
        if framing is not None:
            projection.append(scene.projection_in_camera())
        reference = expected[len(states)]
        ious.append(np.count_nonzero(wall_mask&reference)/max(1,np.count_nonzero(wall_mask|reference)))
        jpg = BytesIO()
        picture.save(jpg,format="WEBP",quality=83,method=4)
        states.append(base64.b64encode(jpg.getvalue()).decode("ascii"))
        widths.append(int(wall_mask.sum()))
        extended.append(picture.resize((240,135),Image.Resampling.LANCZOS))
    template = Path(__file__).with_name("atlas.html").read_text(encoding="utf-8")
    template = template.replace("__FRAMES__",json.dumps(states)).replace("__COVERAGE__",json.dumps(widths))
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(template,encoding="utf-8")
    all_states = Image.new("RGB",(8*240,8*135),"#131718")
    for i,picture in enumerate(extended):
        all_states.paste(picture,(i%8*240,i//8*135))
    all_states.save(destination.with_name("depth-states.jpg"),quality=92)
    summary = {"states":len(states),"independently_rendered_wall_masks":len(set(wall_projections)),
               "exact_wall_masks":sum(q==1 for q in ious),"min_wall_mask_iou":min(ious)}
    if projection:
        summary['minimum_wall_camera_coverage']=min(projection)
    destination.with_suffix(".json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--smooth",type=float,default=0)
    parser.add_argument("--clearance",type=float,default=.32)
    parser.add_argument("--style",choices=("slate","chamber","kiln",*BEAM_STYLES),
                        default="slate")
    geometry=parser.add_mutually_exclusive_group()
    geometry.add_argument("--signed",action="store_true")
    geometry.add_argument("--continuous",action="store_true")
    geometry.add_argument("--slab-relief",action="store_true")
    geometry.add_argument("--solid-slabs",action="store_true")
    parser.add_argument("--penumbra",type=float,default=.25)
    parser.add_argument("--tilt",type=float,nargs=2,default=(0.,0.))
    parser.add_argument("--tight",action="store_true")
    parser.add_argument("--protect-thin",action="store_true")
    parser.add_argument("--pigments",type=Path)
    parser.add_argument("--framing",type=Path)
    parser.add_argument("--environment",choices=("indigo","limestone","patina","plaster","bronze"))
    args = parser.parse_args()
    if args.protect_thin and not (args.signed or args.solid_slabs):
        parser.error("--protect-thin requires a signed surface")
    create(args.model,args.destination,args.smooth,args.clearance,args.style,args.signed,args.penumbra,
           args.continuous,tuple(args.tilt),args.tight,args.protect_thin,args.slab_relief,args.pigments,
           args.solid_slabs,args.framing,args.environment)
