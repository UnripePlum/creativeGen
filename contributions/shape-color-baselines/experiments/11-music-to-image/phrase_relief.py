"""Paint the structures of one short phrase as a single relief landscape."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from two_takes import MODEL, REVISION


SIZE = (1344, 896)
SEED = 19427
LANDMARKS = (
    ("ascent", 0.15, 1.14), ("peak", 1.14, 2.02), ("pause", 2.02, 2.38),
    ("answer", 2.38, 3.64), ("closing octave", 4.04, 5.70),
)
PROMPT = (
    "Contemporary copperplate aquatint art print, an abstract archipelago of curled fingerprints and "
    "contour ridges, small rising dark shells at left, one tall oxidized-gold fan, a broad empty channel, "
    "smaller descending eddies, twin large nested dark-teal whorls at right, fine ink on ivory paper, no text."
)
NEGATIVE = "map labels, words, runes, letters, grid, sheet music, chart, border, cartoon, flat diagram"


def route(events):
    """Give the short arcs physical space while preserving the ordering and register."""
    times = [.15, .50, .75, 1.14, 2.38, 2.68, 3.28, 4.04, 5.69]
    stations = [137, 220, 299, 476, 716, 790, 885, 1124, 1200]
    shapes = []
    for ordinal, (pitch, onset, duration, strength) in enumerate(events):
        name = next(name for name,start,stop in LANDMARKS if start <= onset < stop)
        center = [float(np.interp(onset, times, stations)), 518. - (pitch-64)*17.8]
        radius = 22 + 58*duration**.62 + .34*(strength-55)
        if name == "peak":
            center[1] -= 23
        if name == "closing octave":
            center[0] += 15 if pitch < 60 else -34
            center[1] += -24 if pitch < 60 else 23
        tilt = -.41 if name == "ascent" else (.43 if name == "answer" else -.23)
        shapes.append(dict(note=pitch,onset=onset,duration=duration,velocity=strength,phrase=name,
                           center=center,radius=radius,tilt=tilt,grain=ordinal))
    return shapes


def ridge_stamp(x, y, item):
    cx,cy = item["center"]
    radius = item["radius"]
    skew = item["tilt"]
    ordinal = item["grain"]
    u = (x-cx)/radius
    v = (y-cy-skew*(x-cx))/(1.13*radius)
    r = np.hypot(u,v)
    angle = np.arctan2(v,u)
    bound = 1 + .13*np.sin(2*angle+.8*ordinal) + .085*np.cos(3*angle-1.1)
    interior = r*np.maximum(1.-r,0.)
    fold = np.maximum(0., r/bound + .10*np.sin(2*angle+.2)*interior)
    spacing = (radius/5.35)*(1+.10*np.sin(angle-.74))
    angle_wave = 2*np.pi*spacing*fold + .5*np.cos(2*angle)*fold
    grain = (.7+.30*np.sin(x*.33-y*.32)**2)
    ink = ((.25+.75*np.maximum(0., np.cos(angle_wave))**2.9) * grain
           * np.clip((1.06-fold)*5,0,1) * np.clip(1.25*fold+.41,0,1))
    opened = .39*np.sin(angle+.37+ordinal*.6)+.85-.31*fold
    ink *= np.clip(opened*2.1,.20,1.)
    return ink * (.54 + .46*item["velocity"]/127.)


def etch(events):
    shapes = route(events)
    width,height=SIZE
    yy,xx=np.mgrid[0:height,0:width].astype(np.float32)
    rng=np.random.default_rng(32230)
    wide=gaussian_filter(rng.normal(0.,1.,(height,width)),14)
    wide /= max(wide.std(),1.e-5)
    paper=np.array([232.,221.,199.]) + (1.5*wide + rng.normal(0.,.78,wide.shape))[...,None]
    stage=paper.copy()
    # Fine sediment places the separate phrases in a shared field and fades in the rest.
    river=549 - 156*np.sin((xx-90)/270) + 45*np.sin(xx/114)
    lateral=np.exp(-((yy-river)/255.)**4)
    channel = 1-.88*np.exp(-((xx-603)/69)**4)
    density=(.018+.042*np.maximum(0., np.cos((yy-river)*.13 + .16*wide))**7)*lateral*channel
    stage=stage*(1-density[...,None])+(48,87,86)*density[...,None]
    profile={name: np.zeros((height,width),dtype=np.float32) for name,_,_ in LANDMARKS}
    for item in shapes:
        strength = ridge_stamp(xx,yy,item).astype(np.float32)
        color=(136,79,39) if item["phrase"]=="peak" else ((13,56,68) if item["note"]<65 else (31,98,105))
        stage=stage*(1-strength[...,None])+np.asarray(color)*strength[...,None]
        np.maximum(profile[item["phrase"]],strength,out=profile[item["phrase"]])
    return Image.fromarray(stage.clip(0,255).astype(np.uint8)), shapes, profile


def paint(guide, strengths):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline

    p=StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL, revision=REVISION, variant="fp16", torch_dtype=torch.float16,
        local_files_only=True,use_safetensors=True,add_watermarker=False,
    )
    p.scheduler=DDIMScheduler.from_config(p.scheduler.config)
    p.enable_model_cpu_offload()
    p.set_progress_bar_config(disable=True)
    for strength in strengths:
        yield strength,p(prompt=PROMPT,negative_prompt=NEGATIVE,image=guide,
                         strength=strength,num_inference_steps=28,guidance_scale=5.65,eta=0.,
                         generator=torch.Generator().manual_seed(SEED)).images[0].convert("RGB")


def keep_channel(guide, model, masks):
    """Preserve the sound-bound contours and keep the quiet passage physically empty."""
    src=np.asarray(guide,dtype=np.float32)
    out=np.asarray(model,dtype=np.float32)
    ridges=np.maximum.reduce(list(masks.values()))
    x=np.arange(SIZE[0],dtype=np.float32)[None,:]
    quiet=.82*np.exp(-((x-608)/44)**4)
    lock=np.maximum(.48*ridges,quiet)[...,None]
    return Image.fromarray((src*lock+out*(1.-lock)).clip(0,255).astype(np.uint8))


def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    events=json.loads(source.read_bytes())["takes"][1]
    guide, shapes, masks = etch(events)
    guide.save(out/"phrase-guide.png")
    strengths=(.56,.69)
    for strength,result in paint(guide,strengths):
        tag=int(strength*100)
        result.save(out/f"sdxl-{tag}.png")
        picture=keep_channel(guide,result,masks)
        picture.save(out/f"relief-{tag}.png")
        print(f"Rendered strength {strength}",flush=True)
    peak = [note for note in shapes if note["phrase"]=="peak"][0]
    coda = [note for note in shapes if note["phrase"]=="closing octave"]
    assert peak["velocity"]==max(s["velocity"] for s in shapes)
    assert coda[1]["note"]-coda[0]["note"]==12
    assert all(n["duration"]>peak["duration"] for n in coda)
    report=dict(seed=SEED,steps=28,guidance=5.65,model=MODEL,revision=REVISION,prompt=PROMPT,
                strength=strengths,negative_prompt=NEGATIVE,input=source.as_posix(),parts=LANDMARKS,marks=shapes)
    (out/"study.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    run(**vars(cli.parse_args()))
