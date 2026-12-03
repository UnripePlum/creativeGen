"""Fit material absorption to the colors of generated silhouettes under the actual turns."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, optimize

from continuous import volume_surface
from optical_depth import thickness
from render import transform
from search import layer_mask, rotate


SPECTRA = 2.2*np.array([[8.8,2.1,1.2],[1.2,4.4,9.6],[5.1,6.2,2.2]],dtype=np.float32)


def map_reference(path,shadow):
    receipt = path.with_suffix(".json")
    metadata = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
    if metadata.get("conditioned_grid"):
        with Image.open(path) as image:
            cropped = image.convert("RGB").crop((116,116,908,908))
            pose = np.asarray(cropped.resize(shadow.shape[::-1],Image.Resampling.LANCZOS),dtype=np.float32)/255
        pose[~shadow] = 1
        return pose,dict(path=path.name,conditioned_grid=True,seed=metadata["seed"],
                         snapped_rgb_pixels=0,mean_registration_distance=0.)
    with Image.open(path) as image:
        image = image.convert("RGB").resize((320,320),Image.Resampling.LANCZOS)
        rgb = np.asarray(image,dtype=np.float32)/255
    white = np.quantile(rgb.reshape(-1,3),.96,axis=0)
    rgb = (rgb/white).clip(.045,1)
    chroma = rgb.max(axis=2)-rgb.min(axis=2)
    candidates = []
    for saturation,luminance in ((.30,.63),(.25,.68),(.20,.74),(.15,.78)):
        color = (chroma>saturation) | (rgb.mean(axis=2)<luminance)
        color = ndimage.binary_closing(color,iterations=2)
        groups,count = ndimage.label(color,np.ones((3,3),dtype=bool))
        sizes = np.bincount(groups.ravel())
        if count:
            edge = np.unique(np.concatenate((groups[3],groups[-4],groups[:,3],groups[:,-4])))
            sizes[edge] = 0
            selected = groups==sizes.argmax()
            if .035<selected.mean()<.55:
                active = ndimage.binary_fill_holes(selected)
                if active.mean()<.72:
                    candidates.append((float(active.mean()),active))
    if not candidates:
        raise ValueError(f"No isolated solid colored shape in {path.name}")
    _,mask = max(candidates,key=lambda row:row[0])
    bottom,top = np.flatnonzero(mask.any(axis=1))[[0,-1]]
    left,right = np.flatnonzero(mask.any(axis=0))[[0,-1]]
    if not .035<mask.mean()<.75:
        raise ValueError(f"The extracted region is too small or large in {path.name}")
    y0,y1 = np.flatnonzero(shadow.any(axis=1))[[0,-1]]
    x0,x1 = np.flatnonzero(shadow.any(axis=0))[[0,-1]]
    size = (int(x1-x0+1),int(y1-y0+1))
    cropped = (slice(bottom,top+1),slice(left,right+1))
    target_mask = np.asarray(Image.fromarray(mask[cropped]).resize(size,Image.Resampling.NEAREST))
    tiny = Image.fromarray(np.rint(rgb[cropped]*255).astype(np.uint8)).resize(size,Image.Resampling.LANCZOS)
    distance,nearest = ndimage.distance_transform_edt(~target_mask,return_indices=True)
    mapped = np.asarray(tiny,dtype=np.float32)[tuple(nearest)]/255
    canvas = np.ones((*shadow.shape,3),dtype=np.float32)
    canvas[y0:y1+1,x0:x1+1] = mapped
    canvas[~shadow] = 1
    selected = shadow[y0:y1+1,x0:x1+1]
    return canvas,dict(path=path.name,frame_fit=float((target_mask & selected).sum()/(target_mask | selected).sum()),
                       snapped_rgb_pixels=int(np.count_nonzero((~target_mask)&selected)),
                       mean_registration_distance=float(distance[selected].mean()))


def ray_lengths(points,n,route,anchors,tilt,smooth=.31,clearance=.11,protect_thin=False):
    faces,normals,_,tags = volume_surface(points,n,clearance,smooth,protect_thin=protect_thin)
    centers, indices = np.unique(tags,axis=0,return_inverse=True)
    per_face = np.eye(len(centers),dtype=np.float32)[indices]
    slots = tags.copy()
    corner = np.arange(len(faces)*4).reshape(-1,4)
    triangles = corner[:,[0,1,2]]
    dx,dz = np.tan(np.deg2rad(tilt))
    result = []
    for i in range(len(route)+1):
        if i in anchors:
            coords = faces.reshape(-1,3)
            light = np.stack((coords[:,0]-dx*coords[:,1]+n//2,
                              n//2-coords[:,2]+dz*coords[:,1],coords[:,1]),axis=1)
            actual = coords[triangles]
            cross = np.cross(actual[:,1]-actual[:,0],actual[:,2]-actual[:,0])
            inward = np.sum(cross*normals,axis=1)<0
            per_slot = thickness(light,triangles,inward,n,weights=per_face)
            result.append(np.maximum(per_slot,0)/n)
        if i<len(route):
            axis,layer,sign = route[i]
            moving = layer_mask(slots,n,axis,layer)
            angle = sign*np.pi/2
            faces,normals = transform(faces,normals,moving,axis,angle)
            slots[moving] = np.rint(rotate(slots[moving],axis,angle))
    return centers,np.stack(result)


def infer(design,desired,selection,prior,strength):
    a,b = design[selection],-2.2*np.log(desired[selection].clip(.025,1))
    inertia = strength**.5*np.eye(design.shape[-1])
    X = np.concatenate((a,inertia),axis=0)
    values = []
    for i in range(3):
        y = np.r_[b[:,i],strength**.5*prior[:,i]]
        solution = optimize.lsq_linear(X,y,bounds=(0,32),tol=1e-8)
        if not solution.success:
            raise RuntimeError(solution.message)
        values.append(solution.x)
    return np.stack(values,axis=1)


def predict(design,coefficients):
    return np.exp(-(design@coefficients)/2.2)


def compare(model,images,out,tilt):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as data:
        centers,rays = ray_lengths(data["points"],n,info["moves"],info["checkpoints"],tilt)
    if len(images)!=len(rays):
        raise ValueError("Provide one color reference for each named pose")
    mask = rays.sum(axis=-1)>.002
    colors,source_info = zip(*(map_reference(p,m) for p,m in zip(images,mask)))
    colors = np.stack(colors)
    groups = ((centers[:,1]+n//2)//(n//3)).astype(int)
    consolidated = rays@np.eye(3,dtype=np.float32)[groups]
    row,col = np.indices((n,n))
    training = mask & ((row//4+col//4)%4!=0)
    evaluation = mask & ~training
    three = infer(consolidated,colors,training,SPECTRA,.12)
    slot = infer(rays,colors,training,three[groups],.18)
    records = {}
    output = (predict(consolidated,SPECTRA),predict(consolidated,three),predict(rays,slot))
    for name,actual in zip(("fixed_pigments","fit_three_groups","fit_individual_slots"),output):
        difference = np.abs(actual-colors)
        records[name] = dict(train_mae=float(difference[training].mean()),test_mae=float(difference[evaluation].mean()),
                             pose_mae=[float(v[a].mean()) for v,a in zip(difference,evaluation)])
    records["held_out_pose_mae"] = []
    for held in range(len(mask)):
        keep = mask.copy()
        keep[held] = False
        three_out = infer(consolidated,colors,keep,SPECTRA,.12)
        slot_out = infer(rays,colors,keep,three_out[groups],.18)
        valid = mask[held]
        projected = [predict(consolidated[held],three_out),predict(rays[held],slot_out)]
        records["held_out_pose_mae"].append([float(np.abs(p[valid]-colors[held,valid]).mean()) for p in projected])

    chosen = infer(rays,colors,mask,three[groups],.18)
    out.mkdir(parents=True,exist_ok=True)
    material = dict(tilt=list(tilt),fit_details=records,includes_all_references=True,
                    sources=list(source_info),materials=[dict(slot=key.tolist(),optical_absorption=q.tolist())
                                                         for key,q in zip(centers,chosen)])
    (out/"materials.json").write_text(json.dumps(material,indent=2),encoding="utf-8")
    board = Image.new("RGB",(len(colors)*230+24,4*202+35),"#152027")
    draw = ImageDraw.Draw(board)
    for i,(label,images) in enumerate(zip(("SDXL color registered to the silhouette","Fixed original pigments",
                                          "Fit three pigments","Fit per rigid slot"),(colors,*output))):
        draw.text((12,i*202+5),label,fill="#f0e2cd")
        for j,picture in enumerate(images):
            raster = Image.fromarray(np.rint(picture*255).astype(np.uint8))
            board.paste(raster.resize((175,175),Image.Resampling.NEAREST),(12+230*j,23+202*i))
    board.save(out/"color-fit.png")
    print(json.dumps(dict(sources=source_info,results=records)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("images",type=Path,nargs="+")
    p.add_argument("--tilt",type=float,nargs=2,default=(.75,.65))
    args = p.parse_args()
    compare(args.model,args.images,args.out,args.tilt)
