"""Animate the contour field of each measured SDXL solar pose as one surface."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from solar_trace import SIZE, composite


FRAME=(1536,664)
PLATE=(745,491)
GRID=(73,49)
HEIGHT_SCALE=.68
LEVEL_SPACING=2*np.pi/113
PAPER=(238,230,211)
BASE=np.array((224.,224.,204.))
TEAL=np.array((66.,121.,123.))
COPPER=np.array((182.,120.,70.))
DARK=np.array((25.,56.,65.))


def read_video(path, frame_count):
    cmd=["ffmpeg","-v","error","-xerror","-i",str(path),"-vf","crop=640:416:34:125",
         "-f","rawvideo","-pix_fmt","rgb24","-"]
    buf=subprocess.check_output(cmd)
    images=np.frombuffer(buf,dtype=np.uint8).reshape(-1,SIZE[1],SIZE[0],3)
    if len(images)!=frame_count:
        raise ValueError("The frame count and gradient recording do not match")
    return images


def relief_fields(source,stem,data):
    result=[]
    with np.load(source/f"gradients-{stem}.npz") as gradients:
        samples=[gradients[layer] for layer in data["gradient_layer"]]
        if not all(len(sample)==data["computed_poses"] and np.isfinite(sample).all() for sample in samples):
            raise ValueError("Incomplete or invalid recorded SDXL gradients")
        for sample in zip(*samples):
            energy=composite(dict(zip(data["gradient_layer"],sample)),data["scale"])
            form=np.sqrt(np.maximum(energy-.105,0))
            sampled=Image.fromarray(form.astype(np.float32)).resize(GRID,Image.Resampling.BILINEAR)
            result.append(np.asarray(sampled).clip(0))
    return np.stack(result)


def data_mesh(grid=GRID):
    cols,rows=grid
    yy,xx=np.meshgrid(np.linspace(-.65,.65,rows),np.linspace(-1.,1.,cols),indexing="ij")
    vertices=np.stack((xx.ravel(),yy.ravel(),np.zeros(cols*rows)),axis=1)
    idx=np.arange(cols*rows).reshape(rows,cols)[:-1,:-1].ravel()
    a=np.stack((idx,idx+1,idx+cols+1),axis=1)
    b=np.stack((idx,idx+cols+1,idx+cols),axis=1)
    edge=np.r_[np.arange(cols),np.arange(2*cols-1,rows*cols,cols),
               np.arange(rows*cols-2,(rows-1)*cols-1,-1),np.arange((rows-2)*cols,0,-cols)]
    return vertices,np.concatenate((a,b)),edge


def view_projection(points,yaw,pitch):
    cx,sx=np.cos(yaw),np.sin(yaw)
    cy,sy=np.cos(pitch),np.sin(pitch)
    x,y,z=points.T
    front=sx*x+cx*y
    return np.stack((cx*x-sx*y,sy*front-cy*z,cy*front+sy*z),axis=1)


def project(points,yaw,pitch,canvas,factor):
    extent=np.array([(x,y,z) for x in (-1.,1.) for y in (-.65,.65) for z in (-.04,HEIGHT_SCALE*factor)])
    frame=view_projection(extent,yaw,pitch)[:,:2]
    span=frame.max(0)-frame.min(0)
    zoom=min((canvas[0]-44)/span[0],(canvas[1]-36)/span[1])
    lift=(np.asarray(canvas)-span*zoom)/2-frame.min(0)*zoom
    coords=view_projection(points,yaw,pitch)
    coords[:,:2]=coords[:,:2]*zoom+lift
    return coords


def tint(a,b,t):
    return (1-t)*a+t*b


def camera(phase):
    tilt=np.clip((phase-.045)/.23,0,1)
    ease=tilt**2*(3-2*tilt)
    yaw=-.32*ease+.19*max(0,phase-.29)
    pitch=np.deg2rad(89-53*ease)
    return yaw,pitch,ease


def plot_relief(form,cap,mesh,phase):
    yaw,pitch,height=camera(phase)
    coordinates,triangles,edge=mesh
    relief=coordinates.copy()
    flat=form.ravel()
    relief[:,2]=flat/cap*HEIGHT_SCALE*height
    base=relief[edge].copy()
    base[:,2]=-.04*height
    screen=project(np.concatenate((relief,base)),yaw,pitch,PLATE,height)
    placed=screen[:len(relief)]
    feet=screen[len(relief):]
    faces=placed[triangles]
    ends=np.roll(edge,-1)
    walls=np.stack((placed[edge],placed[ends],np.roll(feet,-1,axis=0),feet),axis=1)
    order=np.argsort(np.r_[faces[:,:,2].mean(1),walls[:,:,2].mean(1)],kind="stable")
    picture=Image.new("RGB",(PLATE[0]*2,PLATE[1]*2),PAPER)
    brush=ImageDraw.Draw(picture)
    verts=relief[triangles]
    normal=np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0])
    lighting=(normal@np.array((-.42,-.36,.83)))/np.linalg.norm(normal,axis=1)
    face_levels=flat[triangles]
    strength=np.clip(face_levels.mean(axis=1)/cap,0,1)
    pigment=tint(TEAL,COPPER,np.maximum(0.,(strength-.48)*1.90)[:,None])
    ink=tint(BASE,pigment,np.minimum(.96,.08+strength*1.15)[:,None])
    ink=tint(ink,DARK,(.28*np.clip(1-lighting,0,1.3))[:,None]).clip(0,255).astype(np.uint8)
    rim=tuple(np.round(tint(BASE,DARK,.42)).astype(int))
    scaled=(faces[:,:,:2]*2).tolist()
    rim_points=(walls[:,:,:2]*2).tolist()
    darkened=tint(DARK,TEAL,.27).astype(int)
    first=np.maximum(2,np.ceil(face_levels.min(axis=1)/LEVEL_SPACING).astype(int))
    last=np.floor(face_levels.max(axis=1)/LEVEL_SPACING).astype(int)
    count=len(faces)
    for index in order:
        if index>=count:
            brush.polygon([tuple(v) for v in rim_points[index-count]],fill=rim)
            continue
        border=scaled[index]
        brush.polygon([tuple(v) for v in border],fill=tuple(ink[index]))
        if first[index]>last[index]:
            continue
        heights=face_levels[index]
        for band in range(first[index],last[index]+1):
            value=LEVEL_SPACING*band
            cross=[]
            for a,b in ((0,1),(1,2),(2,0)):
                h0,h1=heights[a],heights[b]
                if (h0<value<=h1) or (h1<value<=h0):
                    frac=(value-h0)/(h1-h0)
                    cross.append(tuple(border[a][j]+frac*(border[b][j]-border[a][j]) for j in (0,1)))
            if len(cross)==2:
                brush.line(cross,fill=tuple(darkened),width=2)
    return picture.resize(PLATE,Image.Resampling.LANCZOS)


def render(source,out,count):
    out.mkdir(parents=True,exist_ok=True)
    data=json.loads((source/"solar-144.json").read_bytes())
    total=data["computed_poses"]+data["hold_frames"]
    views=read_video(source/"solar-144.mp4",total)
    heights=relief_fields(source,"144",data)
    clamp=float(heights.max())
    mesh=data_mesh()
    poses=np.rint(np.linspace(0,len(heights)-1,count)).astype(int)
    start_hold=data["hold_frames"]//2
    layout=Image.new("RGB",FRAME,PAPER)
    text=ImageDraw.Draw(layout)
    title=ImageFont.truetype("malgunbd.ttf",37)
    label=ImageFont.truetype("malgunbd.ttf",20)
    small=ImageFont.truetype("malgun.ttf",17)
    text.text((35,24),"하루의 부조",font=title,fill=tuple(DARK.astype(int)))
    text.text((35,95),"SDXL 풍경",font=label,fill=tuple(DARK.astype(int)))
    text.text((774,95),"실제 그래디언트 지형",font=label,fill=tuple(DARK.astype(int)))
    text.text((774,634),"높이  ·  같은 등고선을 만든 그래디언트 크기",font=small,fill=tuple(DARK.astype(int)))
    movie=out/"solar-relief.mp4"
    ffmpeg=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{FRAME[0]}x{FRAME[1]}",
            "-r",str(data["fps"]),"-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(movie)]
    status={}
    encoder=subprocess.Popen(ffmpeg,stdin=subprocess.PIPE)
    with encoder.stdin:
        for k,idx in enumerate(poses):
            frame=layout.copy()
            phase=idx/(len(heights)-1)
            old=Image.fromarray(views[start_hold+idx]).resize((703,457),Image.Resampling.LANCZOS)
            new=plot_relief(heights[idx],clamp,mesh,phase)
            frame.paste(old,(35,141))
            frame.paste(new,(774,126))
            encoded=frame.tobytes()
            if k==0 and count==144:
                encoder.stdin.write(encoded*start_hold)
            encoder.stdin.write(encoded)
            if k in {int(count*.09),int(count*.26),count//2,int(count*.88),count-1}:
                frame.save(out/f"frame-{k:03d}.png")
                status[str(k)]=data['states'][idx]
            if k==count-1 and count==144:
                encoder.stdin.write(encoded*start_hold)
            if (k+1)%24==0:
                print(f"Rendered {k+1}/{count} relief frames",flush=True)
    if encoder.wait()!=0:
        raise RuntimeError("Could not encode the relief animation")
    assert data['interpolated_frames']==0
    note=dict(measured_poses=count,source_measured_poses=data["computed_poses"],common_height_max=clamp,
              height_field="sqrt(max(original contour field - .105, 0))",source_gradient_layers=data["gradient_layer"],
              temporal_smoothing=False,representative_frames=status,frames=count+(data['hold_frames'] if count==144 else 0))
    (out/"relief.json").write_text(json.dumps(note,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--count",type=int,default=144)
    render(**vars(parser.parse_args()))
