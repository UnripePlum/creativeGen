"""Generate a short ceramic and water score locked to the rendered quarter turns."""

import argparse
import json
from pathlib import Path
import subprocess
import wave

import numpy as np
from scipy import signal

from render import FPS, edit_timing


RATE=48000


def band(noise,limits,order=3):
    sos=signal.butter(order,limits,'bandpass',fs=RATE,output='sos')
    return signal.sosfilt(sos,noise)


def envelope(time,onset,attack,decay):
    age=np.maximum(time-onset,0)
    return (1-np.exp(-age/attack))*np.exp(-age/decay),age


def stereo(pan):
    return np.sqrt([.5-.5*pan,.5+.5*pan])


def resonant(t,base,modes):
    return sum(gain*np.sin(2*np.pi*base*harmonic*t+phase)*np.exp(-t/hold)
               for gain,harmonic,hold,phase in modes)


def synthesize(recipe,mode,out):
    motion,holds,total,events=edit_timing(recipe['checkpoints'],len(recipe['moves']),mode)
    t=np.arange((28+total)*RATE//FPS)/RATE
    rng=np.random.default_rng(81859104)
    drift=band(rng.standard_normal(len(t)),(44,175))
    air=band(rng.standard_normal((2,len(t))),(160,740))
    tide=band(rng.standard_normal((2,len(t))),(230,1750))
    scrape=band(rng.standard_normal(len(t)),(460,2600))
    ambience=(.62+.38*np.sin(2*np.pi*.16*t-.66)**2)
    stereo_mix=.12*air.T*ambience[:,None]+.33*drift[:,None]
    noontide=(np.sin(2*np.pi*46.25*t+.25*np.sin(2*np.pi*.17*t)) +
              .3*np.sin(2*np.pi*69.30*t+.36*np.sin(2*np.pi*.11*t)))
    stereo_mix+=.014*noontide[:,None]*np.array([.83,1.])
    frame=28
    accents=[]
    pitches=(0,293.66,146.83)
    for i,((axis,layer,sign),span,rest,_) in enumerate(zip(recipe['moves'],motion,holds,events)):
        frame+=rest
        progress=np.clip((t-frame/FPS)/(span/FPS),0,1)
        velocity=4*progress*(1-progress)
        loudness=velocity**1.4
        phase=np.cumsum(77+12*axis+9*layer+13*velocity)/RATE
        rub=.035*np.sin(2*np.pi*phase)+.18*scrape+.025*np.sin(2*np.pi*phase*2.24)
        left_right=np.clip(.28*layer+.15*sign+.14*(axis-1),-.8,.8)
        stereo_mix+= (rub*loudness)[:,None]*stereo(left_right)
        frame+=span
        contact,age=envelope(t,frame/FPS,.0027,.13)
        tap=resonant(age,142+18*axis+13*layer,((.29,1.,.12,.03),(.16,2.70,.075,.04),(.08,5.88,.035,.12)))
        stereo_mix+= ((tap+.21*scrape)*contact)[:,None]*stereo(left_right)
        if i+1 not in recipe['checkpoints']:
            continue
        marker=recipe['checkpoints'].index(i+1)
        bloom,since=envelope(t,frame/FPS,.18,.96)
        tonal=resonant(since,pitches[marker],((.085,1.,1.38,0),(.031,1.5,1.14,0),(.028,2.12,.62,0)))
        stereo_mix+=(tonal*bloom)[:,None]*stereo(0.)
        swell,_=envelope(t,frame/FPS-.16,.36,.83)
        stereo_mix+=(swell[:,None]*tide.T)*(.31 if marker==1 else .17)
        accents.append(dict(pose=i+1,frame=frame,time_seconds=frame/FPS))
    direct=stereo_mix.copy()
    for seconds,gain in ((.017,.19),(.039,.11),(.078,.09),(.123,.045)):
        delay=round(seconds*RATE)
        stereo_mix[delay:]+=gain*direct[:-delay,::-1]
    ramp=(np.minimum(1,t/.74)*np.minimum(1,(len(t)/RATE-t)/.88))[:,None]
    stereo_mix=.68*np.tanh(stereo_mix*1.85)*ramp
    with wave.open(str(out),'wb') as destination:
        destination.setparams((2,2,RATE,0,'NONE',''))
        destination.writeframes((stereo_mix*32767.).astype('<i2').tobytes())
    return dict(rate=RATE,channels=2,samples=len(t),frames=28+total,accents=accents,style=mode,
                peak_dbfs=float(20*np.log10(abs(stereo_mix).max())),sound_source='procedural motion and filtered noise')


def replace(model,film,out,mode):
    info=json.loads(model.with_suffix('.json').read_bytes())
    out.mkdir(parents=True,exist_ok=True)
    metadata=synthesize(info,mode,out/'soundtrack.wav')
    probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames',
                                   '-of','default=noprint_wrappers=1:nokey=1',str(film)],text=True)
    if int(probe.strip())!=metadata['frames']:
        raise ValueError('The film and the motion cue sheet need exactly the same frames.')
    video=out/'TIDES_CERAMIC_SCORE.mp4'
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(film),'-i',str(out/'soundtrack.wav'),'-map','0:v:0','-map','1:a:0',
                    '-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(video)],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
    args=['ffmpeg','-v','error','-map','0:v:0','-c:v','copy','-f','hash','-hash','sha256','-']
    original,proposed=(subprocess.check_output([*args[:3],'-i',str(path),*args[3:]],text=True).strip()
                       for path in (film,video))
    if original!=proposed:
        raise RuntimeError('The edit must preserve every encoded video frame.')
    metadata.update(encoded_video_digest=original,full_video_and_audio_decoded=True)
    (out/'score-report.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('video',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--timing',choices=('deliberate','held-wave'),default='deliberate')
    settings=parser.parse_args()
    replace(settings.model,settings.video,settings.out,settings.timing)
