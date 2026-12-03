"""Export independent, size- and duration-controlled first-view clips."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "35-controlled-illusion"))
from compare import CANVAS, FPS, export_video, frame, read

LEAD, TAIL = 18, 30


def timed(image, path, width, duration):
    picture = frame(image, width)
    visible = round(FPS * duration)
    background = Image.new("RGB",CANVAS,picture.getpixel((0,0))).tobytes()
    command = [
        "ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",
        f"{CANVAS[0]}x{CANVAS[1]}","-r",str(FPS),"-i","-","-g","1",
        "-c:v","libx264","-qp","17","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(path),
    ]
    use = picture.tobytes()
    with subprocess.Popen(command,stdin=subprocess.PIPE) as ffmpeg:
        for size, pixels in ((LEAD,background),(visible,use),(TAIL,background)):
            for _ in range(size):
                ffmpeg.stdin.write(pixels)
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError(f"Could not write {path}")
    checks = (LEAD-1,LEAD,LEAD+visible-1,LEAD+visible)
    selector = "+".join(f"eq(n\\,{n})" for n in checks)
    raw = subprocess.check_output([
        "ffmpeg","-v","error","-i",str(path),"-vf",f"select={selector}",
        "-fps_mode","passthrough","-f","rawvideo","-pix_fmt","rgb24","-",
    ])
    length = CANVAS[0]*CANVAS[1]*3
    sections = [raw[i:i+length] for i in range(0,len(raw),length)]
    if len(raw)!=4*length or sections[0]!=sections[3] or sections[1]!=sections[2] or sections[0]==sections[1]:
        raise RuntimeError(f"Unexpected exposure frames in {path}")
    return LEAD+visible+TAIL


def main(baseline, candidate, output):
    output.mkdir(parents=True,exist_ok=True)
    stimuli = output/"clips"
    stimuli.mkdir(exist_ok=True)
    design = [("baseline",baseline),("candidate",candidate)]
    trials = list(itertools.product(design,(80,480),(0.2,2.0)))
    tags = ["J4","Q7","K3","D2","C6","R5","V1","B8"]
    random.Random(3619).shuffle(tags)
    results = []
    for tag,((label,path),width,seconds) in zip(tags,trials):
        count = timed(read(path),stimuli/f"{tag}.mp4",width,seconds)
        results.append(dict(tag=tag,stimulus=label,source=str(path),width=width,exposure=seconds,total_frames=count))
    with (output/"responses.csv").open("w",newline="",encoding="utf-8-sig") as table:
        writer = csv.writer(table)
        writer.writerow(["participant_id","clip","first_answer","response_after_replay","screen_width_cm","distance_cm"])
        for i,tag in enumerate(tags*3,start=1):
            writer.writerow([f"P{i:02}",tag,"","","",""])
    (output/"key.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    candidate_picture = read(candidate)
    frame(candidate_picture,80).save(output/"candidate-80.png")
    export_video(candidate_picture, output/"candidate-zoom.mp4").save(output/"candidate-480.png")
    print(f"Verified {len(trials)} blinded clips and the candidate zoom",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.baseline,args.candidate,args.output)
