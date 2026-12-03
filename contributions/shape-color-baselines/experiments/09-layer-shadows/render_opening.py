"""Move the camera from the fixed projector to a closer view of the same pose."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from render import FPS, load_model


def opening(model,out,size,style,smooth,angles,penumbra,glide,protect_thin,framing=None,
            satin=False,clearance=.11,environment=None,soft_normals=False):
    _,scene,_,_,targets = load_model(model,clearance,size,2,smooth,style,signed=True,penumbra=penumbra,
                                     tilt=angles,tight=True,projector=not glide,protect_thin=protect_thin,
                                     framing=framing,soft_normals=soft_normals)
    if satin:
        scene.prepare_satin()
    scene.environment = environment
    landing = json.loads(framing.read_bytes()) if framing else None
    n = scene.n
    w,h = size
    out.mkdir(parents=True,exist_ok=True)
    length = 50 if glide else 42
    media = out/"opening.mp4"
    args = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}",
            "-r",str(FPS),"-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(media)]
    write = subprocess.Popen(args,stdin=subprocess.PIPE)
    geometry = scene.faces
    iou = []
    visibility = []
    try:
        for frame in range(length):
            fraction = np.clip((frame-(7 if glide else 9))/(37 if glide else 27),0,1)
            blend = (3-2*fraction)*fraction**2
            if glide and landing:
                yaw = (1-blend)*-9.5+blend*landing["azimuth"]
                elevation = (1-blend)*7.5+blend*landing["elevation"]
                aim_x = (1-blend)*.087+blend*landing["center_x_widths"]
                aim_z = (1-blend)*-.043+blend*landing["center_z_widths"]
                height = (1-blend)*1.39+blend*landing["view_height_widths"]
                scene.camera_angles(yaw,elevation)
                scene.focal_x,scene.focal_z = n*aim_x,n*aim_z
                scene.ppu = scene.height/(height*n)
            elif glide:
                scene.camera_angles(-12-24*blend,4.+4*blend)
                scene.focal_x = (.12+.39*blend)*n
                scene.focal_z = (-.045+.035*blend)*n
                scene.ppu = scene.height/((1.54+.09*blend)*n)
            else:
                scene.focal_x = (.15+.36*blend)*n
                scene.focal_z = (-.04+.03*blend)*n
                scene.ppu = scene.height/((2.18-.55*blend)*n)
            scene.prepare_canvas()
            image = scene.render(geometry,scene.normal)
            mask = scene.wall_mask()
            iou.append(float(np.count_nonzero(mask&targets[0])/np.count_nonzero(mask|targets[0])))
            visibility.append(1-scene.occluded_wall_fraction)
            if frame in (0,length//2,length-1):
                image.save(out/f"frame-{frame}.png")
            write.stdin.write(image.tobytes())
        write.stdin.close()
        if write.wait():
            raise RuntimeError("The establishing shot did not encode")
    finally:
        if write.poll() is None:
            write.stdin.close()
            write.wait()
    assert min(iou)==max(iou)
    report = dict(frames=length,duration=length/FPS,projection_iou=iou[0],light_fixed=True,sculpture_fixed=True,
                  glide=glide,wall_visibility_first=visibility[0],wall_visibility_final=visibility[-1])
    (out/"opening.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--size",type=int,nargs=2,default=(1280,720))
    p.add_argument("--style",choices=("glass","gallery"),default="glass")
    p.add_argument("--smooth",type=float,default=.31)
    p.add_argument("--penumbra",type=float,default=.25)
    p.add_argument("--tilt",type=float,nargs=2,default=(.85,.72))
    p.add_argument("--glide",action="store_true")
    p.add_argument("--protect-thin",action="store_true")
    p.add_argument("--framing",type=Path)
    p.add_argument("--satin",action="store_true")
    p.add_argument("--soft-normals",action="store_true")
    p.add_argument("--clearance",type=float,default=.11)
    p.add_argument("--environment",choices=("indigo","limestone"))
    a = p.parse_args()
    opening(a.model,a.out,tuple(a.size),a.style,a.smooth,tuple(a.tilt),a.penumbra,a.glide,a.protect_thin,
            a.framing,a.satin,a.clearance,a.environment,a.soft_normals)
