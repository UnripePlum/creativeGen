"""Verify the mesh, optical stops, and decoded contact sheet of a corner-stage study."""

import argparse
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import ndimage

from two_walls import light_disk
from render import load_model,transform
from search import lattice,layer_mask,poses,rotate


def test_clearance(stage,scene,n):
    _,mesh,tags,_,_=load_model(stage/'mesh.npz',.075,tuple(scene['dimensions']),1,
                               scene.get('smooth',.55),'gallery',signed=True,
                               protect_thin=True,soft_normals=True)
    vertices,normals=mesh.faces,mesh.normal
    gaps=[]
    for group in scene['move_groups']:
        axis=group[0][0]
        layers=[layer_mask(tags,n,axis,slice_id) for slice_id in (-1,0,1)]
        bounds=[(vertices[active,:,axis].min(),vertices[active,:,axis].max()) for active in layers]
        gaps.extend(float(next_min-previous_max) for (_,previous_max),(next_min,_) in zip(bounds,bounds[1:]))
        active=[layers[slice_id+1] for _,slice_id,_ in group]
        for (_,_,sign),selected in zip(group,active):
            vertices,normals=transform(vertices,normals,selected,axis,sign*np.pi/2)
            tags[selected]=np.rint(rotate(tags[selected],axis,sign*np.pi/2)).astype(tags.dtype)
    return min(gaps)


def run(stage,check_clearance):
    model=json.loads((stage/'mesh.json').read_bytes())
    scene=json.loads((stage/'corner.json').read_bytes())
    study=json.loads((stage.parent/'study.json').read_bytes())
    with np.load(stage.parent/'cube.npz') as data:
        goals=data['goals']
        voxels=data['points']
    n=model['n']
    data=np.zeros((n,n,n),bool)
    data[tuple((voxels+n//2).T)]=True
    step=n//3
    connected=[]
    for x,y,z in product(range(0,n,step),repeat=3):
        connected.append(ndimage.label(data[x:x+step,y:y+step,z:z+step])[1])
    assert sum(value==1 for value in connected)==study['selected']['cubies']
    for group in scene['move_groups']:
        assert len({turn[0] for turn in group})==1
        assert len({turn[1] for turn in group})==len(group)
        assert all(turn[2] in (-1,1) for turn in group)
        assert len(group)<3 or len({turn[2] for turn in group})>1
    world=lattice(n)
    indexes=poses(world,n,model['moves'])
    assert np.unique(indexes[-1],axis=0).shape==world.shape
    window=light_disk(n,.417)
    values=[]
    for i in range(len(model['checkpoints'])):
        with np.load(stage/f'wall-{i}.npz') as data:
            cast=data['occlusion']
            form=(~cast if study['bright'] else cast)&window
            target=goals[i*2:i*2+2]&window
            iou=(form&target).sum(axis=(1,2))/np.maximum(1,(form|target).sum(axis=(1,2)))
            values.append(iou.tolist())
    clearance=test_clearance(stage,scene,n) if check_clearance else None
    if clearance is not None and clearance <= 0.:
        raise RuntimeError(f'Parallel mesh slabs overlap by {-clearance:.3f} voxels')
    results=dict(rigid_pieces=sum(value==1 for value in connected),visible=scene['screens'],mesh_wall_iou=values,
                 axial_face_gap=clearance)
    video=stage/'TURN_OF_LIGHT.mp4'
    if video.exists():
        subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
        probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height,nb_frames,avg_frame_rate,duration','-of','json',str(video)])
        metadata=json.loads(probe)['streams'][0]
        rests=80+27*(len(model['checkpoints'])-2)
        expected=rests+scene['turn_frames']*len(scene['move_groups'])
        assert int(metadata['nb_frames'])==expected
        assert metadata['avg_frame_rate']=='24/1'
        assert [metadata['width'],metadata['height']]==scene['dimensions']
        results['movie']=metadata
        columns=5
        rows=-(-int(np.ceil(expected/8))//columns)
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(video),'-vf',
            f'fps=3,scale=256:-2,tile={columns}x{rows}:margin=5:padding=5',
            '-frames:v','1','-q:v','3',str(stage/'decoded-contact.jpg')],check=True)
    (stage/'verification.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=Path)
    parser.add_argument('--clearance',action='store_true')
    args=parser.parse_args()
    run(args.stage,args.clearance)
