"""Render examples where identical black masks reveal a change under colored light."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render import load_model, transform
from search import layer_mask, rotate


def at_turn(scene,tags,moves):
    faces,normal = scene.faces,scene.normal
    placement = tags.copy()
    for axis,layer,sign in moves:
        active = layer_mask(placement,scene.n,axis,layer)
        angle = sign*np.pi/2
        faces,normal = transform(faces,normal,active,axis,angle)
        placement[active] = np.rint(rotate(placement[active],axis,angle))
    return faces,normal


def demo(model,case_file,transmission,out):
    diagnostics = json.loads(transmission.read_bytes())
    cases = json.loads(case_file.read_bytes())
    history = {(r["walk"],r["turn"]):r for r in cases}
    ranked = sorted((r for r in diagnostics["cases_detail"] if r["changed_color_pixels"]>0),
                    key=lambda r:r["changed_color_pixels"],reverse=True)
    out.mkdir(parents=True,exist_ok=True)
    results = []
    for j,finding in enumerate(ranked[:3]):
        actions = history[finding["walk"],finding["turn"]]["actions"]
        sheet = Image.new("RGB",(960,598),"#182026")
        titles = ImageDraw.Draw(sheet)
        titles.text((12,9),"BEFORE",fill="#ece2cc")
        titles.text((492,9),"AFTER ONE TURN",fill="#ece2cc")
        observation = dict(finding)
        for row,style in enumerate(("beam","absorption")):
            _,scene,tags,_,_ = load_model(model,.14,(960,540),2,.46,style)
            wall = []
            for i,turns in enumerate((actions[:-1],actions)):
                faces,normals = at_turn(scene,tags,turns)
                picture = scene.render(faces,normals)
                wall.append(scene.wall_mask())
                sheet.paste(picture.resize((480,270),Image.Resampling.LANCZOS),(480*i,25+281*row))
            observation[f"{style}_wall_change"] = int(np.count_nonzero(wall[0]^wall[1]))
        titles.text((12,580),"Top: opaque light blockage.  Bottom: thickness-dependent color attenuation.",fill="#ece2cc")
        sheet.save(out/f"color-exception-{j+1}.jpg",quality=93)
        results.append(observation)
    (out/"analysis.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("cases",type=Path)
    p.add_argument("transmission",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    demo(a.model,a.cases,a.transmission,a.out)
