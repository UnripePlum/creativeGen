"""Package the polished sculpture as an offline indexed WebGL scene."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from continuous import volume_surface


def encode(array):
    return base64.b64encode(array.tobytes()).decode('ascii')


def build(model,framing,out,smooth,clearance):
    info = json.loads(model.with_suffix('.json').read_bytes())
    camera = json.loads(framing.read_bytes())
    n = info['n']
    with np.load(model) as data:
        faces,normal,colors,tags = volume_surface(data['points'],n,clearance,smooth,protect_thin=True)
    groups,pieces = np.unique(tags,axis=0,return_inverse=True)
    triangles = faces[:,:3]
    facets = len(triangles)
    directions = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    turn = np.einsum('ij,ij->i',normal,directions)<0
    triangles[turn] = triangles[turn][:,[0,2,1]]
    coords = triangles.reshape(-1,3)
    labels = np.repeat(pieces,3)
    identity = np.column_stack((np.rint(coords*1e5).astype(np.int32),labels))
    _,first,inverse = np.unique(identity,axis=0,return_index=True,return_inverse=True)
    weight = np.linalg.norm(directions,axis=1)
    direction = np.column_stack([np.bincount(inverse,weights=np.repeat(normal[:,j]*weight,3)) for j in range(3)])
    magnitude = np.linalg.norm(direction,axis=1)
    empty = magnitude<1e-8
    direction[empty] = np.repeat(normal,3,axis=0)[first[empty]]
    direction /= np.linalg.norm(direction,axis=1,keepdims=True).clip(1e-8)
    material = np.repeat(colors,3)[first]
    packed = np.column_stack((coords[first]/n,direction,labels[first],material)).astype('<f4')
    indices = inverse.astype('<u4')
    assert len(packed)<len(coords)
    settings = dict(grid=n,group_centers=(groups/(n//3)).astype(int).tolist(),moves=info['moves'],
                    checkpoints=info['checkpoints'],light_tilt=[.65,.55],camera=camera,
                    axis_clearance=clearance,face_count=facets,vertex_count=len(packed))
    template = Path(__file__).with_name('spatial-view.html').read_text(encoding='utf-8')
    html = template.replace('__SETTINGS__',json.dumps(settings)).replace('__VERTICES__',encode(packed)).replace('__INDICES__',encode(indices))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(html,encoding='utf-8')
    print(json.dumps(dict(vertices=len(packed),triangles=facets,groups=len(groups),file_bytes=out.stat().st_size)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('framing',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--smooth',type=float,default=.78)
    p.add_argument('--clearance',type=float,default=.095)
    a=p.parse_args()
    build(a.model,a.framing,a.out,a.smooth,a.clearance)
