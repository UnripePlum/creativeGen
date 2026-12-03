"""Write the sound whorl in real time, using the same WAV for ink and playback."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sound_whorl import SIZE, windows
from two_takes import SECONDS


FPS = 30
FRAME = (1280, 960)
PLATE = 870
PAPER = (237, 220, 190)
LOW = np.array([179, 75, 39])
HIGH = np.array([17, 97, 114])


def playback_levels(takes, rate):
    """A trailing window measures the sound already heard at each frame."""
    frames = round(SECONDS * FPS)
    window = round(.021 * rate)
    levels = []
    for take in takes:
        so_far = np.r_[0., np.cumsum((take / 32768.)**2)]
        samples = np.rint(np.arange(frames) / FPS * rate).astype(int)
        start = np.maximum(samples - window, 0)
        levels.append(np.sqrt((so_far[samples] - so_far[start]) / window))
    return np.asarray(levels)


def title_paper(painting):
    """Leave the plate grain in view so a held silence is still a composed frame."""
    base = painting.filter(ImageFilter.GaussianBlur(14))
    paper = Image.new("RGB", base.size, PAPER)
    paper = Image.blend(paper, base, .29)
    return Image.blend(paper, painting, .065)


def color_of(lane, count):
    f = (lane / (count - 1))**.56
    return np.rint((1-f)*LOW + f*HIGH).astype(int)


class Print:
    def __init__(self, painting, paths, bands, times):
        self.paper = title_paper(painting)
        self.painting = painting
        self.paths = paths * (PLATE / SIZE)
        self.bands = bands
        self.times = times
        self.colors = [color_of(lane, paths.shape[0]) for lane in range(paths.shape[0])]
        self.revealed = Image.new("L", painting.size)
        self.ink = Image.new("RGBA", painting.size)
        self.keep = ImageDraw.Draw(self.revealed)
        self.trace = ImageDraw.Draw(self.ink)
        self.last = 0

    def deposit(self, stop, envelope):
        """Leave an audible mark permanently, with soft motion between attacks."""
        if envelope >= .036:
            for lane, (path, spectral, pigment) in enumerate(zip(self.paths, self.bands, self.colors)):
                for j in range(self.last, stop):
                    energy = spectral[j]
                    if energy < .065:
                        continue
                    points = [tuple(v) for v in path[j:j+2]]
                    thickness = round(1 + 4.2*energy + 2.3*envelope)
                    alpha = round(49 + 140*energy + 46*envelope)
                    tint = tuple(pigment) + (min(235,alpha),)
                    self.keep.line(points, fill=min(255, round(90 + 165*energy)), width=thickness*4+5)
                    self.trace.line(points, fill=tint, width=thickness)
        self.last = stop

    def played(self, stop, envelope, accent):
        surface = Image.composite(self.painting, self.paper,
                                  self.revealed.filter(ImageFilter.GaussianBlur(3.4))).convert("RGBA")
        surface = Image.alpha_composite(surface, self.ink)
        if envelope < .036:
            return surface.convert("RGB"), 0.

        live = Image.new("RGBA", surface.size)
        draw = ImageDraw.Draw(live)
        visible = 0.
        time = self.times[stop]
        # A strong stroke is visibly wider and reaches back across the last 90 ms.
        start = np.searchsorted(self.times, time - (.028+.065*envelope))
        for path, power, pigment in zip(self.paths, self.bands, self.colors):
            energy = power[stop]
            if energy < .10:
                continue
            strength = energy * envelope
            tip = [tuple(v) for v in path[start:stop+1:2]]
            width = round(3 + 17*strength + 8*accent*energy)
            alpha = min(245, round(35 + 205*strength + 52*accent*energy))
            hue = tuple(pigment) + (alpha,)
            if len(tip) > 1:
                draw.line(tip, fill=hue, width=width, joint="curve")
                x, y = tip[-1]
                r = width*.47
                draw.ellipse((x-r,y-r,x+r,y+r), fill=hue)
                visible += len(tip)*width*alpha/255
        if accent > .2:
            # The front of a loud attack briefly spreads across the sounding ridges.
            eligible = self.bands[:,stop] > .16
            if eligible.sum() >= 2:
                points = [tuple(v) for v in self.paths[eligible,stop]]
                draw.line(points, fill=(190, 103, 53, round(135*accent)), width=round(1+3*accent))
        mist = live.filter(ImageFilter.GaussianBlur(7+6*accent))
        blend = Image.alpha_composite(Image.alpha_composite(surface, mist), live)
        return blend.convert("RGB"), visible


def canvas(image, take):
    frame = Image.new("RGB", FRAME, "#eee2cb")
    tile_x = (FRAME[0]-PLATE)//2
    frame.paste(image, (tile_x, 30))
    text = ImageDraw.Draw(frame)
    serif = ImageFont.truetype("georgia.ttf", 27)
    small = ImageFont.truetype("segoeui.ttf", 17)
    text.text((tile_x, 915), "Sound Whorls", fill="#25434b", font=serif)
    text.text((tile_x+PLATE, 921), f"Take {'AB'[take]}", fill="#52615c", anchor="ra", font=small)
    return frame


def render(audio, study, out):
    out.mkdir(parents=True, exist_ok=True)
    rate, takes = windows(audio)
    levels = playback_levels(takes, rate)
    maximum = levels.max()
    if maximum <= 0:
        maximum = 1.
    drive = np.clip((levels / maximum - .015)/.985, 0., 1.)**.55
    rises = np.maximum(0, np.diff(drive, axis=1, prepend=0.))
    with np.load(study / "audio-score.npz") as saved:
        times, paths, bands = (saved[k] for k in ("seconds", "paths", "bands"))
    plates = [Image.open(study/f"{k}-print.png").convert("RGB").resize((PLATE,PLATE),Image.Resampling.LANCZOS)
              for k in "ab"]
    live = [Print(image, path, spectral, times) for image, path, spectral in zip(plates, paths, bands)]
    movie = out / "ink-in-time.mp4"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{FRAME[0]}x{FRAME[1]}", "-r", str(FPS), "-i", "-", "-i", str(audio),
               "-af", "apad=pad_dur=1.2", "-shortest", "-c:v", "libx264", "-crf", "17", "-pix_fmt",
               "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(movie)]
    frames = drive.shape[1]
    pause, closing = FPS//2, round(1.2*FPS)
    activity = [[],[]]
    look = {7: "first-sound", 25: "short-note", 40: "accent", 68: "pause", 132: "closing-chord"}
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    with encoder.stdin:
        for take, page in enumerate(live):
            for j in range(frames):
                stop = np.searchsorted(times, j/FPS).clip(0, len(times)-1)
                if j > 0 and drive[take,j-1] < .036 and drive[take,j] >= .036:
                    page.last = np.searchsorted(times, (j-.25)/FPS)
                page.deposit(stop, drive[take,j])
                previous = rises[take,max(0,j-3):j+1][::-1]
                accent = min(1., float(np.max(previous * .65**np.arange(len(previous))))*1.8)
                painting, flux = page.played(stop, drive[take,j], accent)
                rendered = canvas(painting, take)
                activity[take].append(flux)
                encoder.stdin.write(rendered.tobytes())
                if take==1 and j in look:
                    rendered.save(out/f"{look[j]}.jpg",quality=94)
            painting,_ = page.played(stop, 0., 0.)
            rendered = canvas(painting, take)
            rendered.save(out/f"{'ab'[take]}-impression.jpg",quality=95)
            encoder.stdin.write(rendered.tobytes()*(pause if take==0 else closing))
    if encoder.wait():
        raise RuntimeError("Could not encode the movement study")
    active = np.asarray(activity)
    audible = drive>=.036
    assert not np.any(active[~audible])
    corr = [float(np.corrcoef(a,b)[0,1]) for a,b in zip(drive,active)]
    by_take = [dict(correlation=r, first_motion_frame=int(np.flatnonzero(a)[0]),
                    silent_frames=int((~m).sum()), motion_during_silence=int(((a>0)&~m).sum()))
               for r,a,m in zip(corr,active,audible)]
    report = dict(frames=2*frames+pause+closing, fps=FPS, take_start_seconds=(0.,6.5),
                  takes=by_take, input=audio.as_posix())
    (out/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audio",type=Path)
    cli.add_argument("study",type=Path)
    cli.add_argument("out",type=Path)
    render(**vars(cli.parse_args()))
