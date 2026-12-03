"""Decode the actual movie and build a visual strip for every turn."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw
from twelve_hours import HOURS


def review(directory,hold,move,close_hold=0):
    path=directory/"twelve-hours.mp4"
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=width,height,r_frame_rate,nb_frames,duration",
        "-of","json",str(path)]))["streams"][0]
    width,height=info["width"],info["height"]
    stride=hold+move
    phases=(hold//2,hold+move//6,hold+move//2,hold+5*move//6)
    stages=[]
    board=Image.new("RGB",(1180,660),(17,22,27))
    first_image,last_image=None,None
    decoder=subprocess.Popen(["ffmpeg","-v","error","-i",str(path),"-f","rawvideo",
        "-pix_fmt","rgb24","-"],stdout=subprocess.PIPE)
    buffer_size=width*height*3
    preview_size=(288,round(288*height/width))
    prior=None
    changed=[]
    i=0
    while raw:=decoder.stdout.read(buffer_size):
        if len(raw)!=buffer_size:
            raise RuntimeError("Partial video frame")
        stage,j=divmod(i,stride)
        if close_hold and i==0:
            first_image=Image.frombytes("RGB",(width,height),raw)
        if stage>=len(HOURS):
            if i>=len(HOURS)*stride+close_hold:
                raise RuntimeError("Movie has an unexpected ending")
            last_image=Image.frombytes("RGB",(width,height),raw)
            i+=1
            continue
        if prior is not None and hold+2<=j<stride-2:
            pixels=np.frombuffer(raw,dtype=np.uint8)[::30].astype(np.int16)
            changed.append(float(np.abs(pixels-prior).mean()))
        prior=np.frombuffer(raw,dtype=np.uint8)[::30].astype(np.int16)
        if j in phases:
            img=Image.frombytes("RGB",(width,height),raw)
            if j==phases[0]:
                reference=Image.open(directory/f"{stage:02d}-{HOURS[stage]:02d}.jpg")
                before=np.asarray(reference,dtype=np.int16)
                after=np.asarray(img,dtype=np.int16)
                stages.append(dict(hour=HOURS[stage],frame=i,
                    mean_rgb_error=float(np.abs(before-after).mean())))
            col=phases.index(j)
            board.paste(img.resize(preview_size,Image.Resampling.LANCZOS),
                        (5+294*col,4+164*(stage%4)))
        if j==stride-1 and stage%4==3:
            board.save(directory/f"motion-review-{stage//4+1}.jpg",quality=95)
        i+=1
    decoder.stdout.close()
    if decoder.wait():
        raise RuntimeError("FFmpeg could not decode the footage")
    assert str(info["nb_frames"])==str(i)==str(stride*len(HOURS)+close_hold)
    assert max(row["mean_rgb_error"] for row in stages)<3.
    assert min(changed)>.09
    result=dict(codec=info,decoded_frames=i,poses=stages,
                lowest_moving_difference=float(min(changed)),highest_moving_difference=float(max(changed)))
    if close_hold:
        assert first_image is not None and last_image is not None
        difference=np.abs(np.asarray(first_image,dtype=np.int16)-
                          np.asarray(last_image,dtype=np.int16)).mean()
        assert difference<3.
        result["encoded_return_mean_error"]=float(difference)
        return_board=Image.new("RGB",(1032,314),(18,21,26))
        pen=ImageDraw.Draw(return_board)
        for j,(label,image) in enumerate((("Start",first_image),("After 12 turns",last_image))):
            x=4+j*514
            pen.text((x+5,5),label,fill=(225,231,239))
            return_board.paste(image.resize((510,287),Image.Resampling.LANCZOS),(x,23))
        return_board.save(directory/"return-check.jpg",quality=95)
    (directory/"movie-review.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(i,"frames",len(stages),"key poses",min(changed),max(changed),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--hold",type=int,required=True)
    parser.add_argument("--move",type=int,required=True)
    parser.add_argument("--close-hold",type=int,default=0)
    args=parser.parse_args()
    review(args.directory,args.hold,args.move,args.close_hold)
