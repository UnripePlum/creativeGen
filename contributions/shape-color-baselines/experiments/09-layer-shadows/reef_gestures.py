"""Find layer gestures that move a detail without losing the subject's identity."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from adaptive_motion import TILT, cast, secondary_fraction
from cinematic_take import ease, keys, place
from reef_carrier import cells
from render import load_model, transform
from search import depth_audit, layer_mask, poses, rotate


SUBJECTS = ('boat','wave','whale')


def cue_regions(mask, name):
    y,x = np.nonzero(mask)
    rows,cols = np.indices(mask.shape)
    u = (cols-x.min())/(x.max()-x.min())
    v = (rows-y.min())/(y.max()-y.min())
    if name=='boat':
        cue = (v<.75)&(v>-.03)&(u>-.06)&(u<1.06)
        anchor = (v>=.78)&mask
    elif name=='wave':
        cue = (v<.69)&(v>-.15)&(u>-.13)&(u<.88)
        anchor = (v>=.72)&mask
    else:
        cue = (u>.56)&(v>.54)&(u<1.32)&(v<1.26)
        anchor = ((u<.48)|(v<.44))&mask
    return cue,anchor


def evaluate_frames(reference, frames, name):
    cue,anchor = cue_regions(reference,name)
    core = max(1,np.count_nonzero(anchor))
    cue_size = max(1,np.count_nonzero(reference&cue))
    body_size = max(1,np.count_nonzero(reference))
    scores = []
    for mask in frames:
        change = reference ^ mask
        hit = np.count_nonzero(change&cue)
        scores.append(dict(cue_change=hit/cue_size,
                           elsewhere=np.count_nonzero(change&~cue)/body_size,
                           core_retained=np.count_nonzero(anchor&mask)/core,
                           concentration=hit/max(1,np.count_nonzero(change)),
                           detached=secondary_fraction(mask),
                           iou=np.count_nonzero(reference&mask)/np.count_nonzero(reference|mask),
                           cue_area=(np.count_nonzero(mask&cue)-cue_size)/cue_size))
    return scores


def rank(scores, end, name):
    peak = scores[end]
    prior = scores[:end+1]
    disturbance = max(item['elsewhere'] for item in prior)
    detach = max(item['detached'] for item in prior)
    fidelity = min(item['core_retained'] for item in prior)
    minimum = min(item['iou'] for item in prior)
    fold = max(0.,-peak['cue_area']) if name=='boat' else 0.
    return (.92*min(.38,peak['cue_change']) + .43*fold
            +.10*peak['concentration']-.94*disturbance-.63*(1-fidelity)-.71*detach
            -.34*max(0.,.73-minimum))


def panel(entries, path):
    tile = 184
    row_height = 186
    width = tile*5+16
    frame = Image.new('RGB',(width,row_height*len(entries)+10),'#17262d')
    draw = ImageDraw.Draw(frame)
    try:
        font = ImageFont.truetype('segoeui.ttf',16)
    except OSError:
        font = ImageFont.load_default(size=16)
    for i,(label,pictures) in enumerate(entries):
        crop = np.asarray(pictures).any(axis=0)
        y,x = np.nonzero(crop)
        bounds = (x.min()-10,y.min()-10,x.max()+11,y.max()+11)
        draw.text((10,i*row_height+5),label,font=font,fill='#ebe1cb')
        for j,mask in enumerate(pictures):
            card = Image.fromarray(np.uint8(232-192*mask)).crop(bounds)
            card.thumbnail((tile-8, row_height-31))
            frame.paste(card,(8+j*tile+(tile-card.width)//2,i*row_height+27))
    frame.save(path,quality=94)


def search(model, camera, out):
    info,scene,tags,_,_ = load_model(model,.055,(340,192),1,.62,'gallery',signed=True,
                                      tilt=TILT,protect_thin=True,framing=camera)
    n = scene.n
    mesh,normals = scene.faces,scene.normal
    out.mkdir(parents=True,exist_ok=True)
    findings = {}
    angles = np.array((0,12,24,36,48,60,75,90))
    for pose in range(len(info['moves'])+1):
        if pose in info['checkpoints']:
            name = SUBJECTS[info['checkpoints'].index(pose)]
            trials = []
            pictures = {}
            for axis,layer in product(range(3),(-1,0,1)):
                part = layer_mask(tags,n,axis,layer)
                if not part.any() or part.all():
                    continue
                buffers = scene.fixed_piece_buffers(mesh,part)
                reference = cast(scene,mesh,part,axis,1,0,buffers)[::3,::3].copy()
                for sign in (-1,1):
                    row = [reference]+[cast(scene,mesh,part,axis,sign,a/90,buffers)[::3,::3].copy()
                                       for a in angles[1:]]
                    scores = evaluate_frames(reference,row,name)
                    best = max(range(1,len(angles)),key=lambda j:rank(scores,j,name))
                    turn = axis,layer,sign
                    quality = rank(scores,best,name)
                    trials.append(dict(turn=turn,degrees=int(angles[best]),score=quality,
                                       sample=scores[best],sample_path=scores[:best+1],
                                       ray_back=axis==1 and layer==1))
                    pictures[turn] = (row,best)
            trials.sort(key=lambda item:item['score'],reverse=True)
            findings[name] = trials
            names = trials[:5]
            names.extend(row for row in trials if row['ray_back'] and row not in names)
            rows=[]
            for item in names:
                turn = item['turn']
                frames,end = pictures[turn]
                selected = np.linspace(0,end,5).round().astype(int)
                label = f"{name}   axis {'XYZ'[turn[0]]} layer {turn[1]:+}   {turn[2]*item['degrees']:+} degrees"
                rows.append((label,[frames[k] for k in selected]))
            panel(rows,out/f'{name}.jpg')
            (out/'gestures.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
            print(name,[(r['turn'],r['degrees'],round(r['score'],3),r['sample']) for r in trials[:3]],flush=True)
        if pose==len(info['moves']):
            break
        axis,layer,sign = info['moves'][pose]
        moving = layer_mask(tags,n,axis,layer)
        mesh,normals = transform(mesh,normals,moving,axis,sign*np.pi/2)
        tags[moving] = np.rint(rotate(tags[moving],axis,sign*np.pi/2)).astype(tags.dtype)


def preview_opening(model,camera,out):
    info,scene,tags,_,_ = load_model(model,.055,(960,540),1,.62,'gallery',signed=True,
                                     tilt=TILT,protect_thin=True,soft_normals=True,framing=camera,
                                     cavity_strength=.48)
    camera_settings=json.loads(camera.read_bytes())
    camera_settings.update(azimuth=-43,elevation=14,center_x_widths=.32,center_z_widths=-.044,
                           view_height_widths=1.68,lens_distance_widths=6.)
    place(scene,keys(camera_settings))
    scene.environment='patina'
    scene.prepare_satin()
    cover,cover_tags=cells(scene.n,.055)
    out.mkdir(parents=True,exist_ok=True)
    (out/'camera.json').write_text(json.dumps(camera_settings,indent=2),encoding='utf-8')
    board=Image.new('RGB',(960,850),'#152428')
    paper=ImageDraw.Draw(board)
    for i,(axis,layer,sign) in enumerate(((1,-1,-1),(2,1,-1),(0,1,1),(1,0,-1),(2,0,1),(0,0,1))):
        use=layer_mask(tags,scene.n,axis,layer)
        moved,normals=transform(scene.faces,scene.normal,use,axis,sign*np.pi/2)
        clear=cover.copy()
        active=layer_mask(cover_tags,scene.n,axis,layer)
        clear[active]=rotate(clear[active].reshape(-1,3),axis,sign*np.pi/2).reshape(-1,4,3)
        image=scene.render(moved,normals,carrier=clear)
        col,row=i%2,i//2
        board.paste(image.resize((480,270),Image.Resampling.LANCZOS),(480*col,row*283+13))
        paper.text((480*col+5,row*283),f"{'XYZ'[axis]} {layer:+} {sign*90:+} degrees from boat",fill='#e8e1c8')
    board.save(out/'clear-cube-trials.jpg',quality=93)


def plan_film(model,macro,out,opening_turn):
    info=json.loads(model.with_suffix('.json').read_bytes())
    with np.load(model) as saved:
        asset={key:saved[key] for key in saved.files}
    n=info['n']
    plan=json.loads(macro.read_bytes())
    initial=poses(asset['points'],n,[opening_turn])[-1]
    a,b,s=opening_turn
    route=[[a,b,-s],*info['moves']]
    marks=[i+1 for i in info['checkpoints']]
    source=poses(asset['points'],n,info['moves'])
    updated=poses(initial,n,route)
    for before,after in zip(info['checkpoints'],marks):
        np.testing.assert_array_equal(source[before],updated[after])
    asset['points']=initial
    asset['depth_shadows'],depth=depth_audit(initial,n)
    beats=[]
    # The boat's two sail-bearing layers share the vertical axis. The hull stays still.
    for pose,turns,extrema,sections in (
            (marks[0],[[2,0,-1],[2,1,-1]],[[0,0],[.26,.30],[0,0]],[17,15]),
            (marks[1],[[2,0,1]],[[0],[.092],[-.069],[0]],[12,14,10]),
            (marks[2],[[1,1,1]],[[0],[.34],[-.14],[.26],[0]],[12,13,14,12])):
        frames=[]
        for begin,end,count in zip(extrema,extrema[1:],sections):
            weight=ease(np.linspace(0,1,count+1)[1:])[:,None]
            frames.extend(((1-weight)*begin+weight*end).tolist())
        beats.append(dict(pose=pose,turns=turns,fractions=frames))
    plan.update(turn_groups=[1,*plan['turn_groups']],frame_budget=[28,*plan['frame_budget']],
                hold_frames=[25,14,1,1,10,0,21],
                angles=[ease(np.linspace(0,1,30)[1:-1]).tolist(),*plan['angles']],
                gestures=beats,clear_carrier=True)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'cube-reef.npz',**asset)
    desc=dict(info,moves=route,checkpoints=marks,opening_motion=route[0],depth_states=depth)
    (out/'cube-reef.json').write_text(json.dumps(desc,indent=2),encoding='utf-8')
    (out/'film-plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')


def verify_gestures(model,camera,plan_file,out):
    plan=json.loads(plan_file.read_bytes())
    gestures={row['pose']:row for row in plan['gestures']}
    info,scene,tags,_,_ = load_model(model,.055,(440,248),1,.62,'gallery',signed=True,
                                     tilt=TILT,protect_thin=True,framing=camera)
    mesh,normals=scene.faces,scene.normal
    n=scene.n
    entries,records=[],[]
    for pose in range(len(info['moves'])+1):
        if pose in gestures:
            name=SUBJECTS[info['checkpoints'].index(pose)]
            item=gestures[pose]
            groups=[layer_mask(tags,n,axis,layer) for axis,layer,_ in item['turns']]
            whole=np.logical_or.reduce(groups)
            fixed=scene.fixed_piece_buffers(mesh,whole)
            reference=cast(scene,mesh,whole,0,1,0,fixed)[::3,::3].copy()
            checks=np.vstack((np.zeros(len(groups)),item['fractions']))
            checks=checks[np.unique(np.r_[np.linspace(0,len(checks)-1,17).round().astype(int),
                          int(np.argmax(np.linalg.norm(checks,axis=1)))])]
            pictures=[]
            for values in checks:
                form,normal=mesh,normals
                for (axis,_,sign),subset,t in zip(item['turns'],groups,values):
                    form,normal=transform(form,normal,subset,axis,sign*t*np.pi/2)
                pictures.append(cast(scene,form,whole,0,1,0,fixed)[::3,::3].copy())
            np.testing.assert_array_equal(reference,pictures[-1])
            measure=evaluate_frames(reference,pictures,name)
            entries.append((name,[pictures[i] for i in np.linspace(0,len(pictures)-1,5).round().astype(int)]))
            records.append(dict(subject=name,samples=len(pictures),closes=True,
                                max_cue_change=max(r['cue_change'] for r in measure),
                                max_change_elsewhere=max(r['elsewhere'] for r in measure),
                                min_core=min(r['core_retained'] for r in measure),
                                max_detached=max(r['detached'] for r in measure),
                                peak_cue_area_increase=max(r['cue_area'] for r in measure)))
        if pose == len(info['moves']):
            break
        axis,layer,sign=info['moves'][pose]
        active=layer_mask(tags,n,axis,layer)
        mesh,normals=transform(mesh,normals,active,axis,sign*np.pi/2)
        tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    out.mkdir(exist_ok=True,parents=True)
    panel(entries,out/'local-motion.jpg')
    (out/'local-motion.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(records,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('camera',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--opening-preview',action='store_true')
    parser.add_argument('--compose',type=Path,metavar='MACRO_PLAN')
    parser.add_argument('--verify',type=Path,metavar='FILM_PLAN')
    parser.add_argument('--start',nargs=3,type=int,default=(1,-1,-1))
    args = parser.parse_args()
    if args.opening_preview:
        preview_opening(args.model,args.camera,args.out)
    elif args.compose:
        plan_film(args.model,args.compose,args.out,args.start)
    elif args.verify:
        verify_gestures(args.model,args.camera,args.verify,args.out)
    else:
        search(args.model,args.camera,args.out)

