"""Make cleaner sea silhouettes and compare what the rigid sculpture actually casts."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from cinematic_take import keys, place
from guarded_surface import photograph
from refine_parts import label_parts
from render import load_model
from search import depth_audit, fit_exact, fit_relaxed_incremental, lattice, metrics, pixel_ids, poses, project


def filled_path(n, start, segments):
    scale = 6
    canvas = Image.new('L', (scale*n, scale*n))
    point = np.array(start, dtype=float)
    rim = [tuple(point*scale)]
    t = np.linspace(0, 1, 18)[:, None]
    for segment in segments:
        end = np.array(segment[-1])
        if len(segment)==1:
            rim.append(tuple(end*scale))
        else:
            a, b = np.array(segment[:2])
            curve = (1-t)**3*point+3*(1-t)**2*t*a+3*(1-t)*t*t*b+t**3*end
            rim.extend(map(tuple, curve*scale))
        point = end
    ImageDraw.Draw(canvas).polygon(rim, fill=255)
    return np.asarray(canvas.resize((n,n),Image.Resampling.LANCZOS))>=128


def masks(n):
    main = filled_path(n, (32,5), [((32,43),), ((15,43),), ((32,5),)])
    small = filled_path(n, (36,15), [((52,43),), ((37,43),), ((36,15),)])
    hull = filled_path(n, (13,46), [((26,47),(43,47),(56,44)), ((53,50),(48,54),(41,55)),
                                      ((28,55),(17,53),(13,46))])
    mast = filled_path(n, (31,10), [((33,10),), ((33,49),), ((31,49),)])
    wave = filled_path(n,(9,50),[
        ((18,49),(26,47),(34,44)), ((43,40),(50,33),(42,26)),
        ((36,20),(27,24),(28,30)), ((30,33),(35,30),(38,27)),
        ((39,35),(32,40),(27,37)), ((18,32),(19,20),(29,15)),
        ((42,8),(55,18),(57,32)), ((61,48),(48,54),(39,54)),
        ((24,55),(15,54),(9,50))])
    whale = filled_path(n,(8,17),[
        ((6,13),(11,10),(16,10)), ((23,8),(31,11),(38,15)),
        ((42,17),(43,20),(45,19)), ((45,23),(49,26),(50,30)),
        ((52,35),(53,39),(54,42)),
        ((57,39),(62,39),(65,41)), ((64,45),(60,48),(56,47)),
        ((54,48),(54,49),(54,50)), ((49,52),(46,54),(40,54)),
        ((41,49),(45,45),(49,43)), ((48,38),(44,32),(38,29)),
        ((35,30),(33,36),(26,38)), ((27,35),(30,30),(30,27)),
        ((22,23),(12,24),(8,17))])
    return np.stack((main|small|hull|mast,wave,whale))


def prepare(model,out):
    original_info = json.loads(model.with_suffix('.json').read_bytes())
    info = {key:original_info[key] for key in ('n','moves','checkpoints','subjects')}
    info['geometry_start'] = model.name
    info['source_motifs'] = original_info.get('labels',[])
    with np.load(model) as saved:
        geometry = {key:saved[key] for key in saved.files}
    n = info['n']
    if n!=69:
        raise ValueError('These contours are aligned to the 69-voxel Reef design.')
    line = masks(n)
    raw = geometry['targets']
    cleaned = []
    for target in raw:
        mask = ndimage.binary_closing(target,iterations=1)
        mask = ndimage.binary_fill_holes(mask)
        labels,count = ndimage.label(mask)
        size = np.bincount(labels.ravel(),minlength=count+1)
        size[0]=0
        cleaned.append(labels==size.argmax())
    out.mkdir(parents=True,exist_ok=True)
    for label,targets in (('smooth',np.stack(cleaned)),('clear',line),
                          ('flukes',np.stack((cleaned[0],cleaned[1],line[2])))):
        dest = out/f'{label}-input'
        np.savez_compressed(dest,**(geometry | {'targets':targets}))
        dest.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    panel=Image.new('RGB',(672,459),'#182629')
    for i,row in enumerate((raw,line)):
        for j,mask in enumerate(row):
            silhouette=Image.fromarray(np.uint8(238-200*mask)).resize((211,211),Image.Resampling.NEAREST)
            panel.paste(silhouette,(10+j*220,10+i*220))
    panel.save(out/'targets.jpg',quality=95)


def align_targets(model,out,radius):
    info = json.loads(model.with_suffix('.json').read_bytes())
    n = info['n']
    with np.load(model) as saved:
        initial, targets = saved['points'], saved['targets']
    solid = np.zeros((n,n,n),bool)
    solid[tuple((initial+n//2).T)] = True
    distances = ndimage.distance_transform_edt(~solid)
    points = lattice(n)[distances.ravel()<=radius]
    course = poses(points,n,info['moves'])
    rays = np.stack([pixel_ids(course[i],n) for i in info['checkpoints']])
    distinct, inverse = np.unique(rays.T,axis=0,return_inverse=True)
    distinct = distinct.T.copy()
    expanded = {}

    def mask_for(index, params):
        key = (index,params)
        if key not in expanded:
            y, x, scale_x, scale_y = params
            yy,xx = np.nonzero(targets[index])
            pivot = np.array([yy.min()+yy.max(),xx.min()+xx.max()])/2
            scales = np.array([scale_y,scale_x])/100
            plane = ndimage.affine_transform(targets[index].astype(np.float32),
                      np.diag(1/scales),offset=pivot-(pivot+[y,x])/scales,order=1)>=.5
            expanded[key] = plane
        return expanded[key]

    def measure(params):
        trial = np.stack([mask_for(i,v) for i,v in enumerate(params)])
        if (trial.sum(axis=(1,2))<targets.sum(axis=(1,2))*.70).any():
            return -1, trial
        _,cast,_ = fit_exact(distinct,trial,n)
        fit = metrics(cast,trial)
        regional = []
        for expected,hit in zip(trial,cast):
            yy,xx = np.nonzero(expected)
            area = np.count_nonzero(expected)
            for cols in np.array_split(np.arange(xx.min(),xx.max()+1),4):
                size = expected[:,cols].sum()
                if size>area*.07:
                    regional.append(hit[:,cols].sum()/size)
        return float(.61*fit.min()+.24*fit.mean()+.15*min(regional)), trial

    zero = (0,0,100,100)
    seed = [zero]*3
    start_score, _ = measure(seed)
    rng = np.random.default_rng(7023)
    results = []
    for restart in range(6):
        params = seed.copy() if restart==0 else [(*map(int,rng.integers(-5,6,2)),100,100) for _ in seed]
        current, _ = measure(params)
        for space,scale in ((4,10),(3,8),(2,5),(1,3),(1,0)):
            for index in rng.permutation(3):
                y,x,sx,sy = params[index]
                best = params[index]
                alternatives = [(y+dy,x+dx,sx,sy) for dy in (-space,0,space) for dx in (-space,0,space)]
                alternatives.extend((y,x,sx+dx,sy+dy) for dy in (-scale,0,scale) for dx in (-scale,0,scale))
                for candidate in set(alternatives):
                    cy,cx,csx,csy = candidate
                    if abs(cy)>10 or abs(cx)>10 or not (84<=csx<=117 and 84<=csy<=117):
                        continue
                    params[index] = candidate
                    value,_ = measure(params)
                    if value>current:
                        current,best = value,candidate
                params[index] = best
        results.append((current,params.copy()))
    results.sort(reverse=True)
    for j,(value,params) in enumerate(results[:3]):
        _,trial = measure(params)
        enabled, cast, allowed = fit_exact(distinct,trial,n)
        strict = metrics(cast,trial).tolist()
        expanded_rays = fit_relaxed_incremental(distinct,allowed,enabled.copy(),trial,n,.055)
        support = expanded_rays[inverse]
        # Retain old material when its three rays fall into the fitted cover.
        active = points[support]
        placement = poses(active,n,info['moves'])
        shadow = np.stack([project(placement[i],n) for i in info['checkpoints']])
        stack,_ = depth_audit(active,n)
        info['readable_alignment'] = dict(parameters=params, initial_score=start_score, score=value,
                       radius=radius,strict_iou=strict,relaxed_iou=metrics(shadow,trial).tolist())
        path = out/f'aligned-{j}'
        np.savez_compressed(path,points=initial,targets=trial)
        path.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        seeded = out/f'cover-{j}'
        np.savez_compressed(seeded,points=active,targets=trial,shadows=shadow,depth_shadows=stack)
        seeded.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        print(j,info['readable_alignment'],len(active),flush=True)


def review(camera,out,candidates,reference=None):
    out.mkdir(parents=True,exist_ok=True)
    short = Image.new('RGB',(1110,330*len(candidates)),'#152428')
    wide = Image.new('RGB',(1428,292*len(candidates)),'#152428')
    a,b = ImageDraw.Draw(short),ImageDraw.Draw(wide)
    findings=[]
    raws=[]
    for row,entry in enumerate(candidates):
        info,scene,tags,_,targets=load_model(entry,.055,(960,540),1,.62,'gallery',signed=True,
              penumbra=.24,tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.48)
        scene.environment='patina'
        scene.prepare_satin()
        place(scene,keys(json.loads(camera.read_bytes())))
        shots=photograph(scene,scene.faces,scene.normal,tags,info,targets)
        raws.append([opaque for _,opaque,_ in shots])
        a.text((7,330*row+4),entry.stem,fill='white')
        b.text((7,292*row+4),entry.stem,fill='white')
        for j,(photo,opaque,score) in enumerate(shots):
            # The first sheet shows a fixed crop of the optical renderer's wall buffer.
            pixels=Image.fromarray(np.uint8(234-184*opaque))
            pixels.thumbnail((360,298),Image.Resampling.LANCZOS)
            short.paste(pixels,(370*j+(360-pixels.width)//2,330*row+22))
            wide.paste(photo.resize((472,265),Image.Resampling.LANCZOS),(476*j,292*row+22))
        with np.load(entry) as archive:
            points=archive['points']
        item = dict(model=entry.stem,wall_iou=[float(s[-1]) for s in shots],
                    voxels=len(points),components=len(label_parts(points,info['n'])))
        if reference is not None:
            with np.load(reference) as archive:
                goal=archive['targets']
            shared=photograph(scene,scene.faces,scene.normal,tags,info,goal)
            item['shared_reference_wall_iou']=[float(s[-1]) for s in shared]
        findings.append(item)
    short.save(out/'wall-trials.jpg',quality=95)
    wide.save(out/'body-and-wall-trials.jpg',quality=95)
    if reference is not None and len(candidates)==2:
        presentation(out,raws)
    (out/'comparison.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
    print(findings,flush=True)


def presentation(out,raws):
    # Keep the projection scale and crop identical for both versions and all three poses.
    masks = np.asarray(raws)
    y,x = np.nonzero((masks>.5).any(axis=(0,1)))
    margin = int(np.ceil(0.11*max(np.ptp(x),np.ptp(y))))
    crop = (max(0,x.min()-margin),max(0,y.min()-margin),
            min(masks.shape[-1],x.max()+margin+1),min(masks.shape[-2],y.max()+margin+1))
    try:
        font = ImageFont.truetype('segoeui.ttf',24)
    except OSError:
        font = ImageFont.load_default(size=24)
    cards = [[Image.fromarray(np.uint8(237-203*wall)).crop(crop) for wall in version]
             for version in raws]
    width = 380
    height = round(cards[0][0].height*width/cards[0][0].width)
    collage = Image.new('RGB',(width*3+44,2*height+140),'#152428')
    draw = ImageDraw.Draw(collage)
    for i,version in enumerate(cards):
        start = 16+i*(height+62)
        draw.text((14,start),('Original','Revised')[i],fill='#f0e5cc',font=font)
        for j,card in enumerate(version):
            collage.paste(card.resize((width,height),Image.Resampling.LANCZOS),(14+j*(width+8),start+39))
    collage.save(out/'shadow-comparison.png')
    blind = Image.new('L',(width*3+16,height),237)
    for j,k in enumerate((2,0,1)):
        blind.paste(cards[1][k].resize((width,height),Image.Resampling.LANCZOS),(j*(width+8),0))
    blind.save(out/'recognition-unlabelled.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('camera',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--review',nargs='+',type=Path)
    parser.add_argument('--align',type=float)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    if args.review:
        review(args.camera,args.out,[args.model,*args.review],args.reference)
    elif args.align:
        align_targets(args.model,args.out,args.align)
    else:
        prepare(args.model,args.out)
