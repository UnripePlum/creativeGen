"""Render reversible physical transitions for all 64 depth settings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import os
from pathlib import Path

from PIL import Image
import numpy as np

from render import load_model, transform
from search import layer_mask


STATES = tuple(product(range(4),repeat=3))
ANGLES = 4
COLS = 4
WORK = None


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def init(model,dimensions,framing,out,frames,environment,pigments):
    global WORK
    _,scene,tags,_,_ = load_model(model,.095,dimensions,1,.78,'gallery',signed=True,
                                 penumbra=.29,tilt=(.65,.55),protect_thin=True,soft_normals=True,
                                 framing=framing,pigments=pigments,colored_shadow=pigments is not None)
    scene.environment = environment
    scene.prepare_canvas()
    scene.prepare_satin()
    zones = [layer_mask(tags,scene.n,1,layer) for layer in (-1,0,1)]
    rotations = []
    for zone in zones:
        coords,normal = scene.faces[zone],scene.normal[zone]
        rotations.append([transform(coords,normal,np.ones(len(coords),dtype=bool),1,i*np.pi/2)
                          for i in range(ANGLES)])
    WORK = scene,zones,rotations,out,frames


def at_pose(scene,zones,rotations,pose):
    faces,normals = scene.faces.copy(),scene.normal.copy()
    for layer,angle in enumerate(pose):
        faces[zones[layer]],normals[zones[layer]] = rotations[layer][angle]
    return faces,normals


def stop(index):
    scene,zones,rotations,out,_ = WORK
    image = scene.render(*at_pose(scene,zones,rotations,STATES[index]))
    image.save(out/f'pose-{index:02d}.webp',quality=88,method=4)
    mask = scene.wall_mask()
    record = dict(index=index,pose=list(STATES[index]),rgba_sha256=digest(image),
                  wall_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                  shadow_samples=int(mask.sum()),wall_visible=scene.projection_in_camera(),
                  wall_occluded=scene.occluded_wall_fraction)
    if scene.colored_shadow:
        np.save(out/f'transmission-{index:02d}.npy',scene.wall_color_transfer)
    return record


def turn(job):
    index,layer = job
    scene,zones,rotations,out,frames = WORK
    pose = list(STATES[index])
    target = pose.copy()
    target[layer]=(target[layer]+1)%ANGLES
    end = STATES.index(tuple(target))
    stem = out/f'turn-{index:02d}-{layer}'
    if stem.with_suffix('.json').exists() and stem.with_suffix('.webp').exists():
        contents = json.loads(stem.with_suffix('.json').read_bytes())
        if contents['frames']==frames:
            return contents
    w,h = scene.size
    image = Image.new('RGB',(w*COLS,h*((frames+COLS-1)//COLS)),(12,18,26))
    endpoints = []
    start_faces,normal = at_pose(scene,zones,rotations,pose)
    cache = scene.fixed_piece_buffers(start_faces,zones[layer])
    clipping = []
    for index_frame in range(frames):
        u = index_frame/(frames-1)
        if index_frame==0:
            faces,normals = start_faces,normal
        elif index_frame==frames-1:
            faces,normals = at_pose(scene,zones,rotations,target)
        else:
            f = u*u*(3-2*u)
            faces,normals = transform(start_faces,normal,zones[layer],1,f*np.pi*.5)
        frame = scene.render(faces,normals,fixed=cache)
        image.paste(frame,(w*(index_frame%COLS),h*(index_frame//COLS)))
        if index_frame in (0,frames-1):
            endpoints.append(digest(frame))
        clipping.append((scene.projection_in_camera(),scene.occluded_wall_fraction))
    temporary = stem.with_suffix('.partial')
    image.save(temporary,format='WEBP',quality=87,method=3)
    temporary.replace(stem.with_suffix('.webp'))
    record = dict(start=index,end=end,layer=layer,frames=frames,endpoint_sha256=endpoints,
                  min_projection_fraction=min(row[0] for row in clipping),
                  max_wall_occlusion=max(row[1] for row in clipping),file=stem.with_suffix('.webp').name)
    stem.with_suffix('.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def render(model,out,framing,dimensions,frames,workers,sample,environment,pigments=None):
    if frames<3 or dimensions[0]%2 or dimensions[1]%2:
        raise ValueError('Use at least three frames and two even frame dimensions.')
    out.mkdir(parents=True,exist_ok=True)
    parameters = dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                      framing_sha256=hashlib.sha256(framing.read_bytes()).hexdigest(),
                      dimensions=list(dimensions),frames=frames,environment=environment)
    if pigments is not None:
        parameters['pigments_sha256'] = hashlib.sha256(pigments.read_bytes()).hexdigest()
    saved = out/'inputs.json'
    if saved.exists():
        if json.loads(saved.read_bytes())!=parameters:
            raise ValueError('Render settings have changed. Use a separate output path for this revision.')
    else:
        saved.write_text(json.dumps(parameters,indent=2),encoding='utf-8')
    jobs = list(product(range(len(STATES) if not sample else sample),range(3)))
    stops = sorted({state for job in jobs for state in (job[0],STATES.index(tuple((v+int(k==job[1]))%4
                                                                                  for k,v in enumerate(STATES[job[0]]))))})
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']='1'
    with ProcessPoolExecutor(max_workers=workers,initializer=init,
                             initargs=(model,dimensions,framing,out,frames,environment,pigments)) as group:
        static = {row['index']:row for row in group.map(stop,stops)}
        print('Rendered stationary poses:',len(static),flush=True)
        transitions = list()
        for step,entry in enumerate(group.map(turn,jobs),1):
            for name,role in zip(entry['endpoint_sha256'],('start','end')):
                if name!=static[entry[role]]['rgba_sha256']:
                    raise RuntimeError(f"Endpoint changed when rendered in the transition {entry['file']}: {role}")
            transitions.append(entry)
            if step%8==0 or step==len(jobs):
                print('Rendered turns:',step,'of',len(jobs),flush=True)
    if not sample:
        nearest = len({value['wall_sha256'] for value in static.values()})
        assert nearest==len(STATES)
    report = dict(size=list(dimensions),columns=COLS,frames=frames,state_count=len(stops),
                  available_turns=len(transitions),exact_transition_endpoints=2*len(transitions),
                  unique_wall_projections=len({row['wall_sha256'] for row in static.values()}),
                  static=list(static.values()),transitions=transitions)
    (out/'turntable.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    shell = Path(__file__).with_name('turntable.html')
    if not sample and shell.exists():
        html = (shell.read_text(encoding='utf-8')
                .replace('__TURNTABLE__',json.dumps(report,separators=(',',':')))
                .replace('__COLOR_SET__','null'))
        (out/'turntable.html').write_text(html,encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('static','transitions')}),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--framing',required=True,type=Path)
    parser.add_argument('--size',type=int,nargs=2,default=(640,360))
    parser.add_argument('--frames',type=int,default=12)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--sample',type=int,default=0)
    parser.add_argument('--environment',choices=('indigo','limestone'),default='indigo')
    parser.add_argument('--pigments',type=Path)
    args = parser.parse_args()
    render(args.model,args.out,args.framing,tuple(args.size),args.frames,args.workers,args.sample,args.environment,
           args.pigments)
