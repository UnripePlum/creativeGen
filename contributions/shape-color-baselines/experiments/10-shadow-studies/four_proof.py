"""Render the 64 connected cubies through the unchanged two-wall stage."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from corner_stage import Corner
from continuous import polygonize, smooth_normals
from four_grid import CELLS, CONTROL, quarter
from render import Scene, e04, transform
from search import rotate


def mesh(indices, n, clearance=.075, smooth=.55):
    """Prepare each slot's signed surface with the control's clearance and rounding."""
    slot = n // CELLS
    begin = -slot*.5-1.
    grid = np.arange((slot+2)*2+1)/2+begin
    position = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"))
    extent = (slot-clearance)*.5-np.abs(position).max(axis=0)
    offset = (slot-1)/2+2
    rows = [], [], [], []
    cells = indices // slot
    for cell in np.ndindex(CELLS, CELLS, CELLS):
        cell = np.asarray(cell)
        hits = np.all(cells == cell, axis=1)
        local = indices[hits] - cell*slot + 2
        occupied = np.zeros((slot+4,)*3, dtype=bool)
        occupied[tuple(local.T)] = True
        if ndimage.label(occupied)[1] != 1:
            raise RuntimeError(f"Disconnected or empty voxel slot {cell.tolist()}")
        inner = ndimage.distance_transform_edt(occupied)
        distance = inner - ndimage.distance_transform_edt(~occupied)
        distance -= np.where(occupied,.5,-.5)
        field = ndimage.map_coordinates(distance, position+offset, order=1, mode="nearest")
        softened = ndimage.gaussian_filter(field, smooth*2)
        thick = ndimage.maximum_filter(inner, size=3)
        support = ndimage.map_coordinates(thick, position+offset, order=1, mode="nearest")
        preservation = np.clip((2.45-support)/1.6, 0, 1)*.88
        softened += preservation*np.maximum(field-softened,0)
        center = (cell+.5)*slot - n/2
        surface = polygonize(np.minimum(softened, extent), .5, begin, center)
        if surface is None:
            raise RuntimeError(f"Empty signed surface for {cell.tolist()}")
        faces, normals = surface
        rows[0].append(faces)
        rows[1].append(normals)
        rows[2].append(np.full(len(faces), cell[1]%3))
        rows[3].append(np.repeat(cell[None], len(faces), axis=0))
    faces, normal, colors, tags = (np.concatenate(row) for row in rows)
    return faces, smooth_normals(faces,normal), colors, tags


def turn(faces, normals, tags, group, angles):
    for (axis, layer, sign), angle in zip(group,angles):
        selected = tags[:,axis] == layer
        faces,normals = transform(faces,normals,selected,axis,sign*np.deg2rad(angle))
    return faces, normals


def samples(scene, faces):
    """Measure the render's optical grid at the true half-integer centers."""
    x = np.arange(scene.n) - (scene.n-1)/2
    x0, z0 = scene.light_origin
    cols = np.rint((x-x0)*scene.light_step).astype(int)
    rows = np.rint((z0+x)*scene.light_step).astype(int)
    depths = []
    for yaw in scene.beams:
        local = rotate(faces.reshape(-1,3), 2, np.deg2rad(yaw))
        light,_ = e04.rasterize(scene.light_coordinates(local),scene.tri,scene.light_size,scene.light_size)
        depths.append(light[np.ix_(rows,cols)] < scene.optical_depth_coord(scene.receiver_depth))
    return np.stack(depths)


def overlaps(occluded, targets):
    n = targets.shape[-1]
    row,col = np.indices((n,n)) - (n-1)/2
    disk = (row**2+col**2) <= (.417*n)**2
    shown, goal = (~occluded)&disk, targets&disk
    return ((shown&goal).sum(axis=(1,2))/np.maximum(1,(shown|goal).sum(axis=(1,2)))).tolist()


def tray(path, faces, normal, colors, tags, n, triangles):
    board = (1496,418)
    tile = 88
    centers = (57,428,799,1170)
    scale = 4.3
    scene = Scene(n, faces, normal, colors, (176,128), 1, "gallery")
    scene.camera_angles(-41.,32.)
    origin = (tags+.5)*(n//CELLS)-n/2
    projected = (faces-origin[:,None,:]) @ scene.basis
    projected[:,:,0] = np.asarray(centers)[tags[:,2],None] + tile*tags[:,0,None] + scale*projected[:,:,0]
    projected[:,:,1] = 75 + tile*tags[:,1,None] - scale*projected[:,:,1]
    depth,index = e04.rasterize(projected.reshape(-1,3),triangles,*board)
    visible = np.isfinite(depth)
    view_ids = index[visible]//2
    assert len(np.unique(tags[view_ids],axis=0)) == 64
    canvas = np.empty((board[1],board[0],3),dtype=np.uint8)
    canvas[:] = (33,35,39)
    for mark in (358,729,1100):
        canvas[:,mark:mark+3] = (61,63,69)
    direction = normal[view_ids]
    level = .40+.53*np.maximum(0,direction@[-.48,-.50,.72])
    palette = np.array(((147,115,81),(104,136,132),(168,126,85)))
    canvas[visible] = np.rint(palette[colors[view_ids]]*level[:,None]).astype(np.uint8)
    Image.fromarray(canvas).save(path)


def build(study_dir, motion_sheet):
    study = json.loads((study_dir/"study.json").read_bytes())
    control = json.loads((CONTROL/"stage/corner.json").read_bytes())
    with np.load(study_dir/"cube.npz") as data:
        indices,goals = data["indices"],data["goals"]
    with np.load(CONTROL/"cube.npz") as data:
        control_goals = data["goals"]
    n = study["n"]
    route = study["selected"]["route"]
    faces,normals,colors,tags = mesh(indices,n)
    scene = Corner(n,faces,normals,colors,tuple(control["dimensions"]),study["yaw"],False,
                   control["camera_yaw"],control["camera_pitch"],1.71,control["flat_wall"],control["haze"],
                   lens=control.get("lens",0.),material=control.get("material","bronze"),
                   distance=control.get("wall_widths",1.87),point_distance=control.get("point_distance",0.))
    tray(study_dir/"64-piece-tray.png",faces,normals,colors,tags,n,scene.tri)
    reports = []
    control_reports = []
    size = scene.size
    triptych = Image.new("RGB", (size[0],3*size[1]+8), (46,43,40))
    sheet = []
    motion_angles = []

    for pose, group in enumerate([*route,None]):
        still = scene.render(faces,normals)
        still.save(study_dir/f"pose-{pose}.png")
        triptych.paste(still,(0,pose*(size[1]+4)))
        if len(sheet) == 5:
            sheet.append(still)
            motion_angles.append([90.] * 4)
        casts = samples(scene,faces)
        with np.load(CONTROL/"stage"/f"wall-{pose}.npz") as source:
            control_reports.extend(overlaps(source["occlusion"],control_goals[2*pose:2*pose+2]))
        reports.append(dict(pose=pose, iou=overlaps(casts,goals[2*pose:2*pose+2]),
                            camera_visible=scene.visible_projection.copy()))
        print(reports[-1],flush=True)
        if group is None:
            break
        if motion_sheet and len(group) == 4 and not sheet:
            sheet.append(still)
            motion_angles.append([0.] * 4)
            delays = np.array((0., .16, .06, .23))
            for step,fraction in enumerate((.2,.4,.6,.8)):
                t = np.clip((fraction-delays)/(1.-delays.max()),0.,1.)
                midway = 90.*t*t*(3.-2.*t)
                partial,partial_normal = turn(faces,normals,tags,group,midway)
                image = scene.render(partial,partial_normal)
                sheet.append(image)
                motion_angles.append(midway.tolist())
                if step == 2:
                    image.save(study_dir/f"transition-{pose+1}.png")
        else:
            midway = np.linspace(26.,62.,len(group))
            partial,partial_normal = turn(faces,normals,tags,group,midway)
            scene.render(partial,partial_normal).save(study_dir/f"transition-{pose+1}.png")
        faces,normals = turn(faces,normals,tags,group,[90.]*len(group))
        tags = quarter(tags,CELLS,group)
        assert len(np.unique(tags,axis=0)) == 64
    triptych.save(study_dir/"actual-wall-triptych.jpg",quality=93)
    if motion_sheet:
        if len(sheet) != 6:
            raise RuntimeError("Expected six rendered stages from one four-layer turn")
        w,h = size[0]//2,size[1]//2
        contact = Image.new("RGB",(3*w+8,2*h+4),(46,43,40))
        for i,frame in enumerate(sheet):
            contact.paste(frame.resize((w,h),Image.Resampling.LANCZOS),(i%3*(w+4),i//3*(h+4)))
        contact.save(study_dir/"four-layer-movement.jpg",quality=94)
    (study_dir/"render-measurement.json").write_text(json.dumps(dict(
        cubies=64, source_voxels=len(indices), triangles=len(faces), stage_control=control,
        true_half_integer_centers=True, quarter_turns=route, held_casts=reports, motion_angles=motion_angles,
        baseline_mesh_iou=control_reports),indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--motion-sheet", action="store_true")
    args = parser.parse_args()
    build(args.study,args.motion_sheet)

