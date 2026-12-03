"""Compare SDXL-derived pigments under the glass sculpture's physical light paths."""

import argparse
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from continuous import whole_slab_surface
from optical_depth import thickness
from search import rotate


BASE = np.array([[8.8,2.1,1.2],[1.2,4.4,9.6],[5.1,6.2,2.2]],dtype=np.float32)


def sources(raw):
    colors = [[] for _ in range(18)]
    receipts = []
    for file in sorted(raw.glob('*.png')):
        if not file.with_suffix('.json').is_file():
            continue
        with Image.open(file) as input_image:
            patch = input_image.convert('RGB').crop((116,116,908,908)).resize((180,180),Image.Resampling.LANCZOS)
            pixels = np.asarray(patch)
            hsv = np.asarray(patch.convert('HSV'))
        chroma = pixels.max(axis=2).astype(int)-pixels.min(axis=2).astype(int)
        active = (chroma>=46)&(pixels.max(axis=2)>92)&(pixels.mean(axis=2)<215)
        if active.sum() < 80:
            continue
        receipts.append(file.name)
        buckets = hsv[:,:,0].astype(int)*18//256
        for i in range(len(colors)):
            selected = active&(buckets==i)
            if selected.sum()>=32:
                colors[i].append(np.median(pixels[selected],axis=0)/255)
    palettes = [(i,np.median(rows,axis=0),len(rows)) for i,rows in enumerate(colors) if len(rows)>=2]
    palettes.sort(key=lambda value:value[2],reverse=True)
    return palettes[:12],receipts


def paths(model,angle):
    spec = json.loads(model.with_suffix('.json').read_bytes())
    n = spec['n']
    with np.load(model) as data:
        faces,normal,_,tags = whole_slab_surface(data['points'],n,.16,.31)
    step = 7
    extent = -.84*n
    side = round(1.68*n*step)+1
    sampling = np.rint((np.arange(n)-n//2-extent)*step).astype(int)
    dx,dz = np.tan(np.deg2rad(angle))
    worlds = []
    for j in range(3):
        home = (j-1)*(n//3)
        select = tags[:,1]==home
        triangle = faces[select,:3]
        vector = normal[select]
        winding = np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
        inward = (winding*vector).sum(axis=1)<0
        ids = np.arange(triangle.size//3).reshape(-1,3)
        rotated = []
        for tick in range(4):
            x,y,z = rotate(triangle.reshape(-1,3),1,tick*np.pi/2).T
            camera = np.stack(((x-y*dx-extent)*step,(-z+y*dz-extent)*step,y),axis=1)
            field = thickness(camera,ids,inward,side)
            rotated.append(np.maximum(field[np.ix_(sampling,sampling)]/n,0))
        worlds.append(np.stack(rotated))
    return np.stack(worlds),n


def calculate(m,coefficient):
    pigments = np.einsum('abci,ij->abcj',m,coefficient)
    return np.exp(-pigments)


def stats(state_shapes,routes,changed,terms):
    color = calculate(state_shapes,terms)
    delta = np.max(np.abs(color[routes[:,0]]-color[routes[:,1]]),axis=-1)
    visible = (delta>=18/201).sum(axis=(1,2))
    source = [visible[routes[:,2]==i] for i in range(3)]
    tone = color[state_shapes.sum(axis=-1)>.035]
    mix = (state_shapes>.035).sum(axis=-1)>1
    tint = tone.max(axis=1)-tone.min(axis=1)
    med = float(np.median(tone.mean(axis=1)))
    overlap = float(np.median((color[mix].max(axis=1)-color[mix].min(axis=1))))
    moving = float(min(np.quantile(src,.10) for src in source)/changed)
    value = 2.4*moving+.80*float(np.median(tint))+.37*overlap-.38*abs(med-.62)
    return dict(score=value,worst_turn_by_layer=[int(v.min()) for v in source],
                low_motion_ratio=moving,median_saturation=float(np.median(tint)),median_transmission=med,
                overlap_saturation=overlap)


def analyze(model,raw,out):
    tint,receipts = sources(raw)
    if len(tint)<3:
        raise ValueError('The reference images supplied fewer than three distinct hue bins')
    angle = (.62,.52)
    per_layer,n = paths(model,angle)
    states = tuple(product(range(4),repeat=3))
    full = np.stack([np.stack([per_layer[j,s] for j,s in enumerate(q)],axis=-1) for q in states])
    edges = []
    for i,state in enumerate(states):
        for j in range(3):
            updated = list(state)
            updated[j] = (updated[j]+1)%4
            index = np.ravel_multi_index(updated,(4,4,4))
            edges.append((i,index,j))
    edges = np.asarray(edges)
    # First pass samples a third of the detector; finalists use all 64×192 full states and edges.
    small = full[:,::2,::2]
    area = float(np.median((small.sum(axis=3)>.035).sum(axis=(1,2))))
    thickness_typical = np.array([np.median(group[group>.035]) for group in per_layer])
    matched = []
    for colors in combinations(tint,3):
        bins = [v[0] for v in colors]
        if min(min(abs(a-b),18-abs(a-b)) for a,b in combinations(bins,2))<3:
            continue
        for ordered in permutations(colors):
            selected = np.stack([row[1] for row in ordered])
            for density in (.68,.87,1.08):
                intensity = -np.log(np.clip(selected,.12,.95))/thickness_typical[:,None]*density
                measured = stats(small,edges,area,intensity)
                matched.append((measured['score'],[p[0] for p in ordered],density,intensity))
    matched.sort(key=lambda row:row[0],reverse=True)
    frame = float(np.median((full.sum(axis=3)>.035).sum(axis=(1,2))))
    measured = []
    colors_seen = set()
    for _,entry,density,pigments in matched:
        if tuple(entry) in colors_seen:
            continue
        colors_seen.add(tuple(entry))
        exact = stats(full,edges,frame,pigments)
        measured.append((exact['score'],entry,density,pigments,exact))
        if len(measured)==16:
            break
    measured.sort(key=lambda row:row[0],reverse=True)
    out.mkdir(parents=True,exist_ok=True)
    choices = [('original',None,1.,BASE,stats(full,edges,frame,BASE))]
    choices.extend((f'palette-{i}',bins,density,colors,evidence) for i,(_,bins,density,colors,evidence) in enumerate(measured[:4],1))
    canvas = Image.new('RGB',(1120,220*len(choices)),'#161e22')
    labels = ImageDraw.Draw(canvas)
    rows = []
    for i,(name,bins,density,coefs,evidence) in enumerate(choices):
        entries = [dict(slot=[0,(j-1)*(n//3),0],optical_absorption=(c*2.2).tolist()) for j,c in enumerate(coefs)]
        metadata = dict(name=name,bins=bins,density=density,materials=entries,**evidence)
        (out/f'{name}.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        rows.append(metadata)
        labels.text((12,i*220+10),f"{name}   ·   minimum changed pixels {min(evidence['worst_turn_by_layer'])}",fill='#f0e0c4')
        result = calculate(full[[0,16,17,1,7,34]],coefs)
        colors = (31+result*np.array([198,184,161])).clip(0,255).astype(np.uint8)
        for j,img in enumerate(colors):
            sample = Image.fromarray(img).resize((171,171),Image.Resampling.BICUBIC)
            canvas.paste(sample,(12+j*182,i*220+39))
    canvas.save(out/'comparison.png')
    report = dict(reference_files=receipts,candidates=len(matched),discrete_poses=64,compared_turns=192,
                  sample_tilt=angle,palette_results=rows)
    (out/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('raw',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    analyze(args.model,args.raw,args.out)
