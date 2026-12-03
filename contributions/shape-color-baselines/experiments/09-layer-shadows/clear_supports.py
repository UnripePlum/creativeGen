"""Compare an opaque whole sculpture with the same part built on a clear web."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from continuous import smooth_normals, solid_slab_surface
from optical_depth import thickness
from render import Scene, e04, transform
from search import layer_mask, metrics


def mesh_parts(points,n,smooth,clearance):
    faces,normals,colors,tags = solid_slab_surface(points,n,clearance,smooth,protect_thin=True)
    return faces,smooth_normals(faces,normals),colors,tags


def faces_toward_interior(mesh,normals,tris):
    vertices = mesh.reshape(-1,3)[tris]
    cross = np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0])
    return np.einsum('ij,ij->i',cross,np.repeat(normals,2,axis=0))<0


def box_stage(n,faces,normals,colors,dimensions,tilt):
    work = Scene(n,faces,normals,colors,dimensions,2,'gallery',penumbra=.27,tilt=tilt)
    work.prepare_satin()
    return work


def paint(stage,glass,faces,normals,web,web_normals,strength):
    light_space = stage.light_coordinates(faces.reshape(-1,3))
    depth,_ = e04.rasterize(light_space,stage.tri,stage.light_size,stage.light_size)
    blocked = depth < stage.optical_depth_coord(stage.wall)
    stage.shadow = blocked
    angles = stage.light_coordinates(web.reshape(-1,3))
    inward = faces_toward_interior(web,web_normals,glass.tri)
    path = thickness(angles,glass.tri,inward,stage.light_size).clip(0)
    soft = np.exp(-path*strength)
    tint = np.array([1.16,.83,.62])
    normalized = np.exp(-path[...,None]*tint[None,None,:]*strength)
    visibility = normalized*(~blocked)[...,None]
    visibility = ndimage.gaussian_filter(visibility,(stage.penumbra*stage.light_step,
                                                      stage.penumbra*stage.light_step,0),truncate=2.5)
    image = stage.background.copy()
    base = stage.ambient[stage.receives_shadow]
    transmitted = visibility[stage.rows,stage.cols]
    image[stage.receives_shadow] = (base+(image[stage.receives_shadow].astype(float)-base)*transmitted).clip(0,255)
    projected = stage.view_coordinates(faces.reshape(-1,3))
    nearest,index = e04.rasterize(projected,stage.tri,stage.width,stage.height)
    material = nearest<stage.canvas_depth
    image[material] = stage.shade_satin(normals,projected,index,material,nearest,depth)
    camera = stage.view_coordinates(web.reshape(-1,3))
    reach,face_ids = e04.rasterize(camera,glass.tri,stage.width,stage.height)
    foreground = reach<np.minimum(nearest,stage.canvas_depth)
    if foreground.any():
        normal = web_normals[face_ids[foreground]//2]
        visible_thickness = thickness(camera,glass.tri,inward,(stage.width,stage.height))[foreground].clip(0)
        clear = np.exp(-visible_thickness[:,None]*tint[None,:]*strength*.80)
        incidence = np.clip(normal@(-stage.forward),0,1)
        fresnel = .025+.72*(1-incidence)**4
        top = .36*np.clip(normal@np.array([-.49,-.24,.84]),0,1)**13
        gold = np.array([194,201,191])
        look = image[foreground]*clear*(1-fresnel[:,None])+fresnel[:,None]*gold+top[:,None]*[107,117,118]
        image[foreground] = look.clip(0,255)
    image = stage.scatter_beam(image,depth,np.minimum.reduce((nearest,reach,stage.canvas_depth)))
    return Image.fromarray(image).resize(stage.size,Image.Resampling.BOX),soft,foreground


def audit(model,out,strength,dimensions):
    info = json.loads(model.with_suffix('.json').read_bytes())
    n = info['n']
    tilt = info['fit_tilt']
    clear = .18
    smoothing = .40
    with np.load(model) as data:
        original,core,web,targets = (data[key] for key in ('points','core_points','scaffold_points','targets'))
    np.testing.assert_array_equal(np.unique(np.concatenate((core,web)),axis=0),original)
    blend = [mesh_parts(material,n,smoothing,clear) for material in (original,core,web)]
    stages = [box_stage(n,a,b,c,dimensions,tilt) for a,b,c,_ in blend]
    sheet = Image.new('RGB',(1320,278*len(targets)+26),'#1e2529')
    names = ('opaque solid','opaque core only','core with clear web')
    writer = ImageDraw.Draw(sheet)
    for i,label in enumerate(names):
        writer.text((7+440*i,7),label,fill='#eaddc8')
    out.mkdir(parents=True,exist_ok=True)
    findings = []
    for pose in range(len(info['moves'])+1):
        if pose in info['checkpoints']:
            row = info['checkpoints'].index(pose)
            all_scene,core_scene,web_scene = stages
            complete,c_n,_,_ = blend[0]
            core_faces,core_n,_,_ = blend[1]
            web_faces,web_n,_,_ = blend[2]
            whole = all_scene.render(complete,c_n)
            stripped = core_scene.render(core_faces,core_n)
            with_web,transmission,front = paint(core_scene,web_scene,core_faces,core_n,web_faces,web_n,strength)
            m_all = all_scene.wall_mask()
            m_core = core_scene.wall_mask()
            row_ids = np.rint((core_scene.light_origin[1]+np.arange(n)-n//2)*core_scene.light_step).astype(int)
            columns = np.rint((np.arange(n)-n//2-core_scene.light_origin[0])*core_scene.light_step).astype(int)
            transmitted = transmission[np.ix_(row_ids,columns)]
            black = m_core|(transmitted<.50)
            light_loss = (1-transmitted)[~m_core]
            findings.append(dict(state=pose,mesh_opaque_iou=float(metrics(m_all[None],targets[row][None])[0]),
                                 bare_core_iou=float(metrics(m_core[None],targets[row][None])[0]),
                                 hybrid_iou=float(metrics(black[None],targets[row][None])[0]),
                                 visible_clear_body_samples=int(front.sum()),
                                 lost_wall_light_over_10_percent=int((light_loss>.10).sum()),
                                 lost_wall_light_maximum=float(light_loss.max()),
                                 wall_light_spill_change=int((m_all&~targets[row]).sum()-(black&~targets[row]).sum())))
            for i,frame in enumerate((whole,stripped,with_web)):
                frame.save(out/f'{row}-{i}.png')
                sheet.paste(frame.resize((432,243),Image.Resampling.LANCZOS),(i*440+4,row*278+27))
        if pose<len(info['moves']):
            axis,level,direction = info['moves'][pose]
            assert axis==1
            for i,(mesh,normal,color,tags) in enumerate(blend):
                use = layer_mask(tags,n,axis,level)
                new,rotated = transform(mesh,normal,use,axis,direction*np.pi/2)
                blend[i] = new,rotated,color,tags
    result = dict(tilt=tilt,absorptivity_per_grid=strength,opaque_voxels=len(core),clear_voxels=len(web),
                  exact_material_union=True,cutoff_for_darkness=.5,views=findings)
    (out/'optical-materials.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    sheet.save(out/'support-comparison.jpg',quality=94)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--strength',type=float,default=.036)
    p.add_argument('--size',type=int,nargs=2,default=(960,540))
    settings = p.parse_args()
    audit(settings.model,settings.out,settings.strength,tuple(settings.size))
