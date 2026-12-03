"""Render simultaneous, mechanically independent turns about the light axis."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from render import FPS, load_model, sound, transform
from search import layer_mask


DEFAULT_TURNS = np.array([[0,0,0],[1,0,-1],[1,1,0],[2,1,1],
                          [3,2,1],[3,3,2],[4,3,3],[4,4,4]])


def angles(second,beat,twists=DEFAULT_TURNS):
    cursor = min(second/beat,len(twists)-1)
    step = min(len(twists)-2,int(cursor))
    t = cursor-step
    flow = np.clip((t-.10)/.70,0,1)
    blend = (3-2*flow)*flow**2
    return (twists[step]*(1-blend)+twists[step+1]*blend)*np.pi/2


def render(model,out,size,beat,twists=DEFAULT_TURNS,slab_relief=False,palette=None):
    moves = np.abs(np.diff(twists,axis=0))
    if not np.array_equal(twists[0]%4,twists[-1]%4) or np.any(np.max(moves,axis=1)!=1):
        raise ValueError("Use a closed path of single quarter turns per slab")
    count = len(twists)-1
    duration = count*beat
    frames = int(round(duration*FPS))+1
    if slab_relief:
        stage = dict(clearance=.16,smooth=.31,penumbra=.31,tilt=(.62,.52),tight=True,slab_relief=True)
    else:
        stage = dict(clearance=.14,smooth=.24,penumbra=.23,tilt=(.65,.55),continuous=True)
    _,scene,tags,_,_ = load_model(model,size=size,samples=2,style="window",translucent_body=True,
                                 pigments=palette,**stage)
    zones = [layer_mask(tags,scene.n,1,j) for j in (-1,0,1)]
    assert np.all(sum(zones)==1)
    for i,slab in enumerate(zones):
        values = scene.faces[slab,:,1]
        half = scene.n/6
        assert values.min()>(i-1)*scene.n/3-half and values.max()<(i-1)*scene.n/3+half
    out.mkdir(parents=True,exist_ok=True)
    marks = []
    shots = []
    w,h = size
    chord = [0,196,261.6,293.7,349.2,392,523.2]
    events = [(int(round((i+.797)*beat*FPS)),chord[i%len(chord)]) for i in range(count)]
    with TemporaryDirectory(dir=out) as directory:
        audio = Path(directory)/"prepared.wav"
        sound(audio,frames,events)
        video = Path(directory)/"optical-choreography.mp4"
        args = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}",
                "-r",str(FPS),"-i","-","-i",str(audio),"-c:a","aac","-b:a","120k","-c:v","libx264",
                "-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(video)]
        writer = subprocess.Popen(args,stdin=subprocess.PIPE)
        checkpoints = {round(i*beat*FPS) for i in range(count+1)}
        previous = None
        try:
            for tick in range(frames):
                twist = angles(tick/FPS,beat,twists)%(2*np.pi)
                if previous is None or not np.array_equal(previous,twist):
                    faces,normals = scene.faces,scene.normal
                    for zone,spin in zip(zones,twist):
                        if abs(spin)>1e-8:
                            faces,normals = transform(faces,normals,zone,1,spin)
                    view = scene.render(faces,normals)
                    frame_bytes = view.tobytes()
                    previous = twist
                writer.stdin.write(frame_bytes)
                if tick in checkpoints:
                    view.save(out/f"beat-{len(marks)}.png")
                    marks.append(dict(frame=tick,slab_angles_degrees=np.rad2deg(twist).tolist(),
                                      scene_wall_coverage=int(scene.wall_mask().sum())))
                    shots.append(view.resize((400,225),Image.Resampling.LANCZOS))
                    print(tick,marks[-1],flush=True)
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("ffmpeg failed during continuous choreography")
            video.replace(out/video.name)
        finally:
            if writer.poll() is None:
                writer.stdin.close()
                writer.wait()
    with Image.open(out/"beat-0.png") as first,Image.open(out/f"beat-{len(marks)-1}.png") as last:
        same = np.array_equal(np.asarray(first),np.asarray(last))
    assert same
    panel = Image.new("RGB",(4*400,((len(shots)+3)//4)*225))
    for i,picture in enumerate(shots):
        panel.paste(picture,(i%4*400,i//4*225))
    panel.save(out/"beats.jpg",quality=94)
    result = dict(frames=frames,seconds=frames/FPS,loops_visually_exact=same,
                  simultaneous_turns=[row["slab_angles_degrees"] for row in marks],fixed_light=True,
                  slab_clearance_checked=True,held_poses=marks,whole_slab_relief=slab_relief)
    (out/"choreography.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--size",type=int,nargs=2,default=(960,540))
    p.add_argument("--beat",type=float,default=1.5)
    p.add_argument("--sequence",type=Path)
    p.add_argument("--palette",type=Path)
    p.add_argument("--slab-relief",action="store_true")
    a = p.parse_args()
    twists = np.array(json.loads(a.sequence.read_bytes())["cumulative_quarters"]) if a.sequence else DEFAULT_TURNS
    render(a.model,a.out,tuple(a.size),a.beat,twists,a.slab_relief,a.palette)
