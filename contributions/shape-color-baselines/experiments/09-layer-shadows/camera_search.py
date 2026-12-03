"""Frame both the sculpture and the wall through a complete quarter-turn sequence."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from render import e04, load_model, transform
from search import layer_mask, rotate


def bounds(points):
    return points[ConvexHull(points).vertices]


def samples(scene,faces,normal,tags,info):
    bodies = []
    screens = []
    held = []
    for step in range(len(info["moves"])+1):
        local = [(0.,faces,normal)]
        if step<len(info["moves"]):
            axis,level,sign = info["moves"][step]
            selected = layer_mask(tags,scene.n,axis,level)
            for fraction in (.28,.55,.80):
                local.append((fraction,*transform(faces,normal,selected,axis,sign*fraction*np.pi/2)))
        for fraction,piece,direction in local:
            if step in info["checkpoints"] and not fraction:
                held.append((step,piece,direction))
            xyz = piece.reshape(-1,3)
            shape = bounds(xyz)/scene.n
            sample = scene.light_coordinates(xyz)
            nearest,_ = e04.rasterize(sample,scene.tri,scene.light_size,scene.light_size)
            v,u = np.where(np.isfinite(nearest))
            origin_x,origin_z = scene.light_origin
            plane = np.column_stack((origin_x+u/scene.light_step,origin_z-v/scene.light_step))
            bodies.append(shape)
            screens.append(bounds(plane)/scene.n)
        if step<len(info["moves"]):
            faces,normal = transform(faces,normal,selected,axis,sign*np.pi/2)
            tags[selected] = np.rint(rotate(tags[selected],axis,sign*np.pi/2)).astype(tags.dtype)
    return bodies,screens,held


def lens_framing(scene,bodies,shadows,azimuth,elevation,wall,aspect,distance):
    scene.camera_angles(azimuth,elevation)
    wall_points=[np.column_stack((shape[:,0]+wall*scene.light_slope[0],np.full(len(shape),wall),
                                  shape[:,1]+wall*scene.light_slope[1])) for shape in shadows]
    figures=[shape@scene.basis for shape in (*bodies,*wall_points)]
    points=np.concatenate(figures)
    scale=distance/(distance+points[:,2])
    base=points[:,:2]
    low,high=base.min(axis=0),base.max(axis=0)
    for _ in range(12):
        center=.5*(low+high)
        layout=(base-center)*scale[:,None]
        left,bottom=layout.min(axis=0)
        right,top=layout.max(axis=0)
        shift=np.array([left+right,bottom+top])>0
        low=np.where(shift,center,low)
        high=np.where(shift,high,center)
    height=max((right-left)/(aspect*.875),(top-bottom)/.77)
    boxes=[]
    for shape in figures:
        fitted=(shape[:,:2]-center)*(distance/(distance+shape[:,2,None]))
        boxes.append((*fitted.min(axis=0),*fitted.max(axis=0)))
    body,cast=np.split(np.array(boxes),2)
    gap=(cast[:,0]-body[:,2])/height/aspect
    he=(body[:,3]-body[:,1])/height
    sh=(cast[:,3]-cast[:,1])/height
    aim=.40*he.mean()+.43*sh.mean()+.17*min(he.min(),sh.min())
    penalty=2.2*max(0,.034-gap.min())+.30*abs(np.median(gap)-.115)+.21*abs(he.mean()-sh.mean())
    forward_min=(scene.forward[1]-abs(scene.right[1])*height*aspect/2/distance
                 -abs(scene.up[1])*height/2/distance)
    if forward_min<=0.05:
        return None
    return dict(azimuth=azimuth,elevation=elevation,wall_widths=wall,center_x_widths=float(center[0]),
                center_z_widths=float(center[1]),lens_distance_widths=distance,view_height_widths=float(height),
                nominal_gap_fraction=float(gap.min()), body_height_mean=float(he.mean()),
                shadow_height_mean=float(sh.mean()),score=float(aim-penalty))


def camera_bounds(scene,bodies,shadows,azimuth,elevation,wall,aspect):
    scene.camera_angles(azimuth,elevation)
    right = scene.right
    up = scene.up
    body_extents = [np.stack(((figure@right).min(),(figure@right).max(),(figure@up).min(),(figure@up).max()))
                    for figure in bodies]
    wall_points = [np.column_stack((region[:,0]+wall*scene.light_slope[0],np.full(len(region),wall),
                                  region[:,1]+wall*scene.light_slope[1])) for region in shadows]
    shadow_extents = [np.stack(((plane@right).min(),(plane@right).max(),(plane@up).min(),(plane@up).max()))
                      for plane in wall_points]
    body,shadow = map(np.stack,(body_extents,shadow_extents))
    boxes = np.concatenate((body,shadow))
    left,right_edge,z_low,z_high = boxes[:,0].min(),boxes[:,1].max(),boxes[:,2].min(),boxes[:,3].max()
    center = ((left+right_edge)/2,(z_low+z_high)/2)
    height = max((right_edge-left)/(aspect*.89),(z_high-z_low)/.76)
    # A narrow gap makes the cast relationship visible while keeping both large.
    gap = (shadow[:,0]-body[:,1])/height/aspect
    use = (body[:,3]-body[:,2])/height
    cast = (shadow[:,3]-shadow[:,2])/height
    aim = .55*use.mean()+.35*cast.mean()+.10*min(use.min(),cast.min())
    penalty = 2.15*max(0,.032-gap.min())+.21*abs(np.median(gap)-.115)+.0015*abs(azimuth+37)
    return dict(azimuth=azimuth,elevation=elevation,wall_widths=wall,center_x_widths=center[0],center_z_widths=center[1],
                view_height_widths=height,nominal_gap_fraction=float(gap.min()),
                body_height_mean=float(use.mean()),shadow_height_mean=float(cast.mean()),score=float(aim-penalty))


def choose(model,out,clearance,smooth,tilt,lens=False):
    info,scene,tags,_,_ = load_model(model,clearance,(768,432),1,smooth,"gallery",signed=True,
                                    penumbra=.30,tilt=tilt,protect_thin=True,soft_normals=True)
    figures,shadows,held = samples(scene,scene.faces,scene.normal,tags.copy(),info)
    positions = []
    if lens:
        for yaw,elevation,wall,distance in product(range(-58,-26,4),(3,6,9,12),(1.48,1.65,1.9,2.12),
                                                  (2.35,3.3,4.6,6.0)):
            camera=lens_framing(scene,figures,shadows,yaw,elevation,wall,16/9,distance)
            if camera:
                positions.append(camera)
    else:
        for yaw,elevation,distance in product(range(-48,-24,3),(4,7,10,13),np.arange(1.48,2.16,.095)):
            positions.append(camera_bounds(scene,figures,shadows,yaw,elevation,float(distance),16/9))
        positions.append(camera_bounds(scene,figures,shadows,-36,8,1.94,16/9))
    distinct = []
    for candidate in sorted(positions,key=lambda cell:cell['score'],reverse=True):
        if any(abs(candidate['azimuth']-previous['azimuth'])<5 and
               abs(candidate['wall_widths']-previous['wall_widths'])<.20 and
               abs(candidate.get('lens_distance_widths',0)-previous.get('lens_distance_widths',0))<1.2
               for previous in distinct):
            continue
        distinct.append(candidate)
        if len(distinct)==5:
            break

    out.mkdir(parents=True,exist_ok=True)
    if lens:
        distinct.append(camera_bounds(scene,figures,shadows,-36,4,1.48,16/9))
        scene.environment='indigo'
        scene.prepare_satin()
    canvas = Image.new('RGB',(400*len(held),250*len(distinct)),'#1b2226')
    note = ImageDraw.Draw(canvas)
    for i,camera in enumerate(distinct):
        scene.camera_angles(camera['azimuth'],camera['elevation'])
        scene.wall = camera['wall_widths']*scene.n
        scene.focal_x = camera['center_x_widths']*scene.n
        scene.focal_z = camera['center_z_widths']*scene.n
        scene.ppu = scene.height/(camera['view_height_widths']*scene.n)
        scene.lens_distance = camera.get('lens_distance_widths',0.)*scene.n
        scene.prepare_canvas()
        optics = f"lens {scene.lens_distance/scene.n:.2f}" if scene.lens_distance else 'parallel view'
        label = f"Camera {i+1}  /  {camera['azimuth']} degrees  /  wall {camera['wall_widths']:.2f}  /  {optics}"
        note.text((12,250*i+5),label,fill='#f2e5d3')
        cover = []
        for j,(step,volume,direction) in enumerate(held):
            picture = scene.render(volume,direction)
            canvas.paste(picture.resize((392,220),Image.Resampling.LANCZOS),(j*400,250*i+24))
            cover.append(dict(state=step,wall_visible=scene.projection_in_camera(),body_overlap=scene.occluded_wall_fraction))
        camera['held_checkpoints'] = cover
        (out/f'camera-{i+1}.json').write_text(json.dumps(camera,indent=2),encoding='utf-8')
    canvas.save(out/'camera-comparison.jpg',quality=94)
    outcome = dict(tested=len(positions),trajectory_samples=len(figures),ranked=distinct)
    (out/'comparison.json').write_text(json.dumps(outcome,indent=2),encoding='utf-8')
    print(json.dumps(outcome),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--smooth',type=float,default=.42)
    parser.add_argument('--clearance',type=float,default=.095)
    parser.add_argument('--tilt',type=float,nargs=2,default=(.65,.55))
    parser.add_argument('--lens-search',action='store_true')
    args = parser.parse_args()
    choose(args.model,args.out,args.clearance,args.smooth,tuple(args.tilt),args.lens_search)
