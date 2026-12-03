"""Recarve the sports puzzle with recognizable panel and seam geometry."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from reef_cut_cube import run as carve
from sports_cube import CENTER, RADIUS, SIZE


def ball_coordinates():
    y,x=np.indices((SIZE,SIZE),dtype=float)
    x,y=(x-CENTER)/RADIUS,(y-CENTER)/RADIUS
    radius=x*x+y*y
    return x,y,np.sqrt(np.maximum(0.,1.-radius)),radius


def soccer_ball(panel_seams):
    phi=(1.+np.sqrt(5.))/2.
    ring=np.array([(0.,a,b*phi) for a,b in product((-1.,1.),repeat=2)])
    vertices=np.vstack([np.roll(ring,i,axis=1) for i in range(3)])
    vertices/=np.linalg.norm(vertices,axis=1,keepdims=True)
    hull=ConvexHull(vertices)
    forward=vertices[3]
    adjacency=(vertices@forward).round(9)
    neighbor=vertices[np.flatnonzero(adjacency==np.sort(np.unique(adjacency))[-2])[0]]
    up=neighbor-forward*np.dot(neighbor,forward)
    up/=np.linalg.norm(up)
    right=np.cross(up,forward)

    x,y,z,radius=ball_coordinates()
    sphere=np.stack((x,-y,z),axis=-1)@np.stack((right,up,forward))
    # Each ray meets either one of the cut vertex planes or an original face plane.
    pentagon_depth=(2.+np.dot(neighbor,forward))/3.
    normals=np.vstack((vertices/pentagon_depth,hull.equations[:,:3]/-hull.equations[:,3,None]))
    scores=sphere@normals.T
    panels=np.argmax(scores,axis=-1)
    dark=panels<len(vertices)
    if panel_seams:
        top=np.partition(scores,-2,axis=-1)[...,-2:]
        dark |= top[...,1]-top[...,0]<panel_seams
    return (radius<=1.)&~(dark&(radius<.935**2))


def basketball(spherical):
    x,y,z,radius=ball_coordinates()
    if spherical:
        rotation=Rotation.from_euler('xyz',(12.,-17.,-31.),degrees=True)
        u,v,w=np.moveaxis(np.stack((x,y,z),axis=-1)@rotation.as_matrix(),-1,0)
        # The two crossing grooves follow great circles. The side grooves bow
        # around the cap on each side of the central seam.
        dark=(abs(u)<.059)|(abs(v)<.059)|(abs(abs(u)-.63*w)<.067)
    else:
        angle=np.deg2rad(-37.)
        u,v=x*np.cos(angle)-y*np.sin(angle),x*np.sin(angle)+y*np.cos(angle)
        center=.28*v*v-.12
        equator=.21*u*u-.08
        sides=.30+.41*(1.-v*v)
        dark=(abs(u-center)<.075)|(abs(v-equator)<.070)|(abs(abs(u-.08*v)-sides)<.066)
    return (radius<=1.)&~(dark&(radius<.918**2))


def render_targets(path):
    patterns=(soccer_ball(0.),soccer_ball(.021),basketball(False),basketball(True))
    board=Image.new('L',(SIZE*2,SIZE*2),26)
    for i,pattern in enumerate(patterns):
        sample=Image.fromarray(np.where(pattern,231,26).astype(np.uint8))
        board.paste(sample,(i%2*SIZE,i//2*SIZE))
    board.save(path)


def run(baseline,out,panel_seams,spherical,grid_size):
    out.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((baseline/'motifs.json').read_bytes())
    metadata.update(locked_aperture_indices=[0,2],soccer_panel_seams=panel_seams,
                    spherical_basketball=spherical,grid_size=grid_size,
                    framing_overrides=dict(azimuth=-33,elevation=15,wall_widths=2.25,
                                           center_x_widths=.54,view_height_widths=1.89))
    holds=metadata['motion_plan']['hold_frames']
    for index in (metadata['checkpoints'][0],metadata['checkpoints'][-1]):
        holds[index]+=8
    with np.load(baseline/'cut-cube.npz') as model, np.load(baseline/'motifs.npz') as motifs:
        apertures=np.stack((~model['opening_target'],~model['targets'][1]))
        if apertures.shape[1]!=grid_size:
            apertures=np.stack([np.asarray(Image.fromarray(mask.astype(np.uint8)*255).resize(
                (grid_size,grid_size),Image.Resampling.LANCZOS))>=128 for mask in apertures])
        patterns=np.stack((soccer_ball(panel_seams),motifs['targets'][1],basketball(spherical)))
        np.savez_compressed(out/'motifs.npz',opening_target=motifs['opening_target'],
                            targets=patterns,locked_apertures=apertures)
    (out/'motifs.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    carve(out/'motifs.npz',baseline/'frame.json',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--panel-seams',type=float,default=0.)
    parser.add_argument('--spherical-basketball',action='store_true')
    parser.add_argument('--grid-size',type=int,default=57)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    if args.preview:
        args.out.mkdir(parents=True,exist_ok=True)
        render_targets(args.out/'targets.png')
    else:
        run(args.baseline,args.out,args.panel_seams,args.spherical_basketball,args.grid_size)
