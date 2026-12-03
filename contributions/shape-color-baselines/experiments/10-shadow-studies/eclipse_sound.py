"""Sound the open fraction of the eclipse, with quiet quarter-turn detents."""

import argparse
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from corner_stage import ease
from eclipse_study import Design,OpticalWall


def soundtrack(frames):
    steps,remainder=divmod(frames-28-4*24,4)
    if remainder or steps<1:
        raise ValueError('Expected the four-quarter eclipse stage sequence')
    optical=OpticalWall(.455,size=(250,200),design=Design(.66,.434))
    angle=np.linspace(0.,1.,steps+2)[1:-1]
    states=[0.]*28
    clicks=[]
    for i in range(4):
        states.extend(i*90+90*ease(angle))
        clicks.append(len(states))
        states.extend([90.*(i+1)]*24)
    full=optical.opening(0.).sum()
    flux=np.array([optical.opening(degrees).sum()/full for degrees in states])
    rate=24000
    time=np.arange(round(rate*frames/24))/rate
    response=np.interp(time*24,np.arange(frames),flux)
    fade=np.clip(time/.27,0.,1.)*np.clip((time[-1]-time)/.31,0.,1.)
    waves=np.sin(2*np.pi*113.*time)+.25*np.sin(2*np.pi*226.8*time)
    l=.099*response**.60*fade*waves
    r=.034*response**.60*fade*waves
    for i,frame in enumerate(clicks):
        at=time-frame/24
        gate=(at>=0)&(at<.11)
        tick=.15*np.exp(-42*at[gate])*(np.sin(2*np.pi*(623+39*i)*at[gate])+.35*np.sin(2*np.pi*1133*at[gate]))
        l[gate]+=.48*tick
        r[gate]+=tick
    output=np.stack((l,r),axis=1)
    return (output*32767).astype('<i2'),rate,flux.tolist(),clicks


def run(video,out):
    metadata=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                                 'stream=nb_frames','-of','json',str(video)]))
    frames=int(metadata['streams'][0]['nb_frames'])
    samples,rate,flux,clicks=soundtrack(frames)
    out.mkdir(exist_ok=True,parents=True)
    wav=out/'eclipse.wav'
    with wave.open(str(wav),'wb') as file:
        file.setparams((2,2,rate,0,'NONE','not compressed'))
        file.writeframes(samples.tobytes())
    mix=out/'ECLIPSE_TWO_WALLS.mp4'
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(video),'-i',str(wav),'-map','0:v:0','-map','1:a:0',
                    '-c:v','copy','-c:a','aac','-b:a','128k','-movflags','+faststart',str(mix)],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(mix),'-f','null','-'],check=True)
    summary=dict(video_frames=frames,rate=rate,channels=2,flux=flux,detent_frames=clicks,
                 normalized_audio_peak=float(np.abs(samples).max()/32767))
    (out/'sound.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.video,args.out)
