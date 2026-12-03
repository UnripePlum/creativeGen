"""Create a quiet stereo score keyed to the sculptural layer turns."""

import argparse
import json
from pathlib import Path
import wave

import numpy as np
from scipy import signal

from render import FPS, edit_timing


def score(model,out):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    _,_,frames,cues = edit_timing(spec["checkpoints"],len(spec["moves"]),spec.get("timing"))
    rate = 48000
    samples = frames*rate//FPS
    t = np.arange(samples)/rate
    stereo = np.zeros((samples,2),dtype=np.float64)
    rng = np.random.default_rng(3220)
    breeze = signal.sosfilt(signal.butter(2,[42,340],btype="bandpass",fs=rate,output="sos"),rng.standard_normal(samples))
    wavelet = (.5+.5*np.sin(2*np.pi*.045*t-.90))**2
    stereo += (.0025*breeze*wavelet+.0018*np.sin(2*np.pi*55*t))[:,None]
    phase = [0,0,0]
    pitches = [147.0,196.0,261.6]
    pan = [.22,.50,.78]
    for (frame,accent),(_,slab,way) in zip(cues,spec["moves"]):
        layer = slab+1
        phase[layer] = (phase[layer]+way)%4
        start = max(0,frame*rate//FPS-int(.018*rate))
        length = min(samples-start,int(.5*rate))
        if length<=0:
            continue
        t0 = np.arange(length)/rate
        note = pitches[layer]*[1,1.122,1.335,1.122][phase[layer]]
        stroke = (1-np.exp(-t0/.005))*np.exp(-t0/.069)
        clip = .028*(np.sin(2*np.pi*note*t0)+.41*np.sin(2*np.pi*note*2.61*t0))*stroke
        click = rng.standard_normal(length)*(1-np.exp(-t0/.003))*np.exp(-t0/.011)
        clip += .007*click
        if accent:
            clip += .025*(np.sin(2*np.pi*note*2*t0)+.19*np.sin(2*np.pi*note*4.09*t0))* (
                (1-np.exp(-t0/.017))*np.exp(-t0/.16))
        level = np.sqrt([1-pan[layer],pan[layer]])
        stereo[start:start+length] += clip[:,None]*level
    for time,gain in ((.051,.16),(.093,.088),(.184,.039)):
        hold = int(time*rate)
        stereo[hold:] += gain*stereo[:-hold,::-1].copy()
    fades = np.minimum(1,t/.45)*np.minimum(1,(samples/rate-t)/.62)
    stereo *= fades[:,None]
    peak = float(np.max(np.abs(stereo)))
    stereo *= .17/max(.001,peak)
    out.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(out),"wb") as handle:
        handle.setparams((2,2,rate,0,"NONE",""))
        handle.writeframes(np.rint(32767*stereo).astype("<i2").tobytes())
    print(json.dumps(dict(duration=samples/rate,turns=len(cues),channels=2,
                          peak=float(np.max(np.abs(stereo))))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    score(a.model,a.out)
