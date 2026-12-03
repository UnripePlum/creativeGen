"""An eight-second paper theatre built from the team's two original SDXL samples."""

import json
import math
from pathlib import Path
import subprocess
import sys
import wave
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/01-shadow-pilot"))
from geometry import extract_mask, hull, largest_component

OUT = ROOT / "runs/e08-release-theatre"
W, H, FPS, S = 1280, 720, 24, 2
TAU = math.tau
RES = Image.Resampling


def ease(t, a, b):
    u = min(1, max(0, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


class Sculpture:
    def __init__(self):
        targets = []
        for subject, seed in (("key", 7012), ("bird", 7023)):
            with Image.open(ROOT / f"runs/e01/raw/{subject}-{seed}.png") as raw:
                mask, _ = extract_mask(raw)
            original = Image.fromarray(mask)
            crop = original.crop(original.getbbox()).convert("L")
            w = round(320 * crop.width / crop.height)
            targets.append(np.asarray(crop.resize((w, 320), RES.LANCZOS)) >= 128)
        volume = largest_component(hull(*targets), 1)
        z, y, x = np.nonzero(volume)
        self.row = z
        self.x = (x - (volume.shape[2] - 1) / 2).astype(np.float32)
        self.y = (y - (volume.shape[1] - 1) / 2).astype(np.float32)
        self.cache = {}
        self.iou = []
        for target, axis in zip(targets, (1, 2)):
            shadow = volume.any(axis=axis)
            self.iou.append(float((shadow & target).sum() / (shadow | target).sum()))

    def projection(self, angle):
        if angle not in self.cache:
            a = math.radians(angle)
            # The quarter-pixel sampling offset avoids half-to-even striping when
            # the projected volume spans an even number of centered columns.
            col = np.floor(self.x * math.cos(a) + self.y * math.sin(a) + 256.75).astype(int)
            mask = np.zeros((320, 513), np.uint8)
            mask[self.row, col] = 255
            self.cache[angle] = Image.fromarray(mask)
        return self.cache[angle]


def sky():
    y, x = np.mgrid[:H, :W].astype(np.float32)
    rng = np.random.default_rng(7023)
    t = np.clip((y / H) ** .9 + .09 * (1 - x / W), 0, 1)
    colors = [[57, 73, 87], [113, 129, 133], [212, 178, 149], [247, 202, 153]]
    rgb = np.stack([np.interp(t, [0, .38, .72, 1], np.array(colors)[:, c]) for c in range(3)], -1)
    # A low sun in the paper, with stippled ink and a pale rim.
    radius = np.hypot(x - 938, y - 282)
    rgb += (11 * np.exp(-((radius - 143) / 59) ** 2))[..., None]
    sun = np.clip(144.2 - radius, 0, 1)[..., None]
    rgb = rgb * (1 - sun) + (np.array([255, 221, 165]) + (y[..., None] - 282) * .035) * sun
    grain = rng.normal(0, 1.65, (H, W))
    coarse = ndimage.gaussian_filter(rng.normal(size=(H, W)), 7) * 23
    rgb += (grain + coarse)[..., None]
    # Three distant ridgelines break the horizon below the mechanism.
    for i, (base, color) in enumerate([(573, [157, 143, 136]), (619, [110, 121, 124]), (680, [65, 85, 91])]):
        ridgeline = base + 18 * np.sin(x[0] / 170 + 2*i) + 8 * np.sin(x[0] / 74 + i)
        for period, amp in [(35, 2.8), (13, 1.1), (6, .4)]:
            ridgeline += amp * np.sin(x[0] / period + i * 3)
        coverage = np.clip(y - ridgeline, 0, 1)[..., None]
        pigment = np.array(color) + .65*grain[..., None] + (y[...,None]-base)*.035
        rgb = rgb * (1-coverage) + pigment*coverage
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).resize((S*W, S*H), RES.BICUBIC)


class Ironwork:
    def __init__(self, image):
        self.draw = ImageDraw.Draw(image)

    def line(self, points, width, color):
        self.draw.line([(round(x*S), round(y*S)) for x,y in points], fill=color,
                       width=max(1,round(width*S)), joint="curve")

    def rail(self, points, width, glint="#dfbc88"):
        self.line(points, width, "#343b3b")
        self.line(points, max(1,width*.58), "#866c54")
        self.line([(x-.65,y-.8) for x,y in points], max(.6,width*.13),glint)

    def oval(self, x,y,rx,ry,fill,stroke=None,width=1):
        self.draw.ellipse(tuple(round(v*S) for v in (x-rx,y-ry,x+rx,y+ry)),
                          fill=fill, outline=stroke,width=round(width*S))

    def arch(self,cx,cy,rx,ry,w):
        self.rail([(cx-rx*math.cos(a),cy-ry*math.sin(a))
                   for a in np.linspace(0,math.pi,121)],w)


def frame_back(img):
    p=Ironwork(img)
    # Finial and suspension chain, dome, and open sides of the small aviary.
    for y in range(-9,80,14):
        p.oval(408,y,4.6,9,None,"#615b50",1.7)
    p.oval(408,86,13,17,None,"#403e38",3)
    for rx,ry in [(216,114),(209,108),(157,112),(102,111),(44,110)]:
        p.arch(408,222,rx,ry,4.5 if rx>=200 else 2)
    p.oval(408,108,13,5,"#c09a69","#51493c",1.8)
    for x in [192,205,222,594,611,624]:
        p.rail([(x,220),(x,545)],4.5 if x in (192,624) else 2.2)
    for y,w in [(222,8),(230,2),(538,3),(550,10),(561,3)]:
        p.rail([(190,y),(626,y)],w)
    p.oval(408,552,218,12,"#5c5549","#ae9571",2)
    p.oval(408,548,216,9,"#85735a","#d2ad79",1.5)
    for x in (217,599):
        p.rail([(x,559),(x-3,568),(x-9,571)],4)
    for x in range(203,625,18):
        p.oval(x,551,1.4,1.4,"#f0cc8f")
    p.rail([(389,541),(389,548),(415,548),(415,541)],6)


def gate(image, t):
    p=Ironwork(image)
    swing=ease(t,3.27,4.67)
    theta=math.radians(108*swing)
    def door(x,y):
        distance=x-234
        return 234+distance*math.cos(theta), y+distance*.084*math.sin(theta)
    def rod(coords,width):
        p.rail([door(*pt) for pt in coords],width)
    # Vertical drop bolt in a keeper. The handle on it moves before the door.
    lift=ease(t,2.83,3.24)
    for x in (234,580):
        rod([(x,242),(x,529)],5)
    for y in (242,529):
        rod([(234,y),(580,y)],5)
    for x in (270,312,503,545):
        rod([(x,243),(x,527)],1.9)
    for x in (271,312,503,545):
        rod([(x-10,243),(x,261),(x+10,243)],1.25)
    # A bottom-mounted lock and its moving brass pin.
    rod([(402,517-19*lift),(402,547-19*lift)],11)
    rod([(386,525-19*lift),(420,525-19*lift)],6)
    cx,cy=door(402,499)
    p.oval(cx,cy,max(2,17*abs(math.cos(theta))),22,"#76614c","#e4c18d",2)
    p.oval(cx,cy,max(1.4,4*abs(math.cos(theta))),6,"#282d2d")
    for y in (276,495):
        p.rail([(234,y-9),(234,y+9)],8)


def figure(img, model, t):
    drop=ease(t,.62,1.18)
    turn=ease(t,1.38,2.85)
    fly=ease(t,4.38,7.94)
    angle=90*turn
    height=232+16*math.sin(math.pi*fly)-106*fly
    # The bird glides through the open foreground, then recedes across the sun.
    x=402+568*fly
    y=370+14*drop-112*fly-69*math.sin(math.pi*fly)
    mask=model.projection(angle)
    # Treat the upper part of the projected cutout as hinged paper after release.
    # Its projected span shortens on each downstroke while the tail keeps its shape.
    if 4.44<t<6.32:
        phase=(t-4.44)/(6.32-4.44)
        beat=(math.sin(TAU*phase)**2)*(.84+.16*math.cos(math.pi*phase))
        hinge=round(mask.height*.53)
        wing_height=round(hinge*(1-.67*beat))
        upper=mask.crop((0,0,mask.width,hinge)).resize((mask.width,wing_height),RES.LANCZOS)
        mask=mask.copy()
        mask.paste(0,(0,0,mask.width,hinge))
        mask.paste(upper,(0,hinge-wing_height))
        y-=6*beat
    scaled=mask.resize((round(mask.width*height*S/320),round(height*S)),RES.LANCZOS)
    bank=9*math.sin(fly*TAU)-5*fly
    if abs(bank)>.05:
        scaled=scaled.rotate(bank,RES.BICUBIC,expand=True)
    left,top=round(x*S-scaled.width/2),round(y*S-scaled.height/2)
    # Light spread on the screen softens high-frequency contours in the projected mask.
    img.paste("#29323a",(left,top,left+scaled.width,top+scaled.height),
              scaled.filter(ImageFilter.GaussianBlur(.5*S)))


def soundtrack(path):
    rate=44100
    time=np.arange(rate*8)/rate
    audio=np.zeros_like(time)
    rng=np.random.default_rng(7012)
    def strike(start, freqs, decay, gain):
        u=np.maximum(0,time-start)
        env=np.where(time>=start,(1-np.exp(-u/.002))*np.exp(-u/decay),0)
        harmonics=sum(np.sin(TAU*f*u)*a for f,a in freqs)
        audio[:]+=gain*env*harmonics
    for start,gain in [(1.18,.12),(2.86,.22),(3.19,.30),(4.58,.09)]:
        strike(start,[(680,1),(1325,.53),(2487,.22)],.038,gain)
    for start,pitch,gain in [(3.25,329.63,.06),(4.48,493.88,.08),(5.52,659.25,.07)]:
        strike(start,[(pitch,1),(pitch*2.01,.23),(pitch*3.99,.08)],.69,gain)
    air=ndimage.gaussian_filter1d(rng.normal(size=len(time)),13)
    audio+=air*.085*np.exp(-((time-5.26)/.59)**2)
    audio*=np.minimum(1,(8-time)/.2)
    with wave.open(str(path),"wb") as stream:
        stream.setparams((1,2,rate,0,"NONE",""))
        stream.writeframes((audio.clip(-1,1)*32767).astype("<i2").tobytes())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model=Sculpture()
    background=sky()
    frame_back(background)
    def frame(t):
        image=background.copy()
        if t<4.58:
            figure(image,model,t)
            gate(image,t)
        else:
            gate(image,t)
            figure(image,model,t)
        pull=ease(t,2.90,4.84)
        zoom=1.73-.73*pull
        cx=449+(W/2-449)*pull
        cy=389+(H/2-389)*pull
        area=(S*(cx-W/(2*zoom)),S*(cy-H/(2*zoom)),
              S*(cx+W/(2*zoom)),S*(cy+H/(2*zoom)))
        return image.resize((W,H),RES.LANCZOS,box=area)
    with TemporaryDirectory(dir=OUT) as temp:
        temp=Path(temp)
        soundtrack(temp/"music.wav")
        dest=temp/"release.mp4"
        cmd=["ffmpeg","-v","error","-nostdin","-f","rawvideo","-pixel_format","rgb24",
             "-video_size",f"{W}x{H}","-framerate",str(FPS),"-i","-","-i",str(temp/"music.wav"),
             "-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-c:a","aac","-b:a","128k",
             "-movflags","+faststart",str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            for i in range(FPS*8):
                enc.stdin.write(frame(i/FPS).tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("Encoding failed")
        dest.replace(OUT/"quarter-turn-release.mp4")
    print(json.dumps({"height":320,"key_iou":model.iou[0],"bird_iou":model.iou[1]}))


if __name__=="__main__":
    main()
