"""Cut the two fixed-light installations together for a compact viewing copy."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image,ImageDraw,ImageFont


def title(path, label):
    graphic=Image.new('RGBA',(625,215),(13,24,30,0))
    paint=ImageDraw.Draw(graphic)
    # The title stays in the upper-left negative space of each shot.
    font=ImageFont.load_default(size=42)
    paint.rounded_rectangle((29,39,round(paint.textlength(label,font=font)+75),128),12,fill=(13,24,30,211))
    paint.text((51,59),label,fill=(244,233,209,255),font=font)
    graphic.save(path)


def length(file):
    raw=subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration',
                                 '-of','default=nw=1:nk=1',str(file)],text=True)
    return float(raw.strip())


def run(currents,reef,out):
    out.mkdir(parents=True,exist_ok=True)
    p,q=[length(file) for file in (currents,reef)]
    with TemporaryDirectory(dir=out) as scratch:
        folder=Path(scratch)
        current_caption=folder/'currents.png'
        reef_caption=folder/'reef.png'
        title(current_caption,'Currents')
        title(reef_caption,'Reef and Tides')
        fade_start=p-.33
        audio1=p-.32
        audio2=q-.50
        filters=(
            '[0:v]scale=1920:1080:flags=lanczos,setsar=1[a];'
            '[1:v]scale=1920:1080:flags=lanczos,setsar=1[b];'
            f"[a][2:v]overlay=28:25:enable='lte(t,1.55)',fade=t=out:st={fade_start:.4f}:d=0.33[v1];"
            "[b][3:v]overlay=28:25:enable='lte(t,1.80)',fade=t=in:st=0:d=0.30[v2];"
            f'[0:a]aformat=sample_rates=48000:channel_layouts=stereo,afade=t=out:st={audio1:.4f}:d=0.32[a1];'
            f'[1:a]aformat=sample_rates=48000:channel_layouts=stereo,afade=t=in:st=0:d=0.27,afade=t=out:st={audio2:.4f}:d=0.50[a2];'
            '[v1][a1][v2][a2]concat=n=2:v=1:a=1[picture][sound]'
        )
        destination=out/'LAYER_SHADOWS.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(currents),'-i',str(reef),'-i',str(current_caption),
                        '-i',str(reef_caption),'-filter_complex',filters,'-map','[picture]','-map','[sound]',
                        '-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-c:a','aac','-b:a','160k',
                        '-movflags','+faststart',str(destination)],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(destination),'-f','null','-'],check=True)
    report=dict(source_durations=[p,q],duration=length(destination),fully_decoded=True,
                titles=['Currents','Reef and Tides'])
    (out/'reel.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('currents',type=Path)
    parser.add_argument('reef',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.currents,args.reef,args.out)
