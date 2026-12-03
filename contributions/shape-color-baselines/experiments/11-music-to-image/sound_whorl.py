"""Engrave a time-frequency score into a folded whorl driven by PCM audio."""

import argparse
import hashlib
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft

from two_takes import MODEL, REVISION, SECONDS


SIZE = 1024
SEED = 47631
STRENGTH = .61
BANDS = (95, 135, 169, 202, 231, 265, 303, 345, 400, 490, 590, 730, 890, 1120, 1500, 2200, 4050)
PROMPT = (
    "A sculptural abstract fingerprint of densely folded ocean currents, fine copperplate intaglio, "
    "deep Prussian blue with turquoise ridges, burnt copper flecks, gorgeous uneven filigree on warm ivory "
    "paper, asymmetric biomorphic contour, fine stipple, quiet museum print."
)
NEGATIVE = "portrait, human hand, literal eye, text, sheet music, graph, writing, labels, picture frame"


def windows(path):
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError("Use 16-bit PCM WAV for this prototype")
        rate = source.getframerate()
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        mono = pcm.reshape(-1, source.getnchannels()).mean(axis=1)
    second_start = round((SECONDS + .5) * rate)
    count = round(SECONDS * rate)
    if len(mono) < second_start + count:
        raise ValueError("The sample must contain both six-second takes with a half-second pause")
    return rate, (mono[:count], mono[second_start:second_start+count])


def analyze(signal, rate, timeline):
    hz, when, data = stft(signal/32768., rate, nperseg=4096, noverlap=3584)
    spectrum = np.abs(data)
    profile = []
    for low, high in zip(BANDS, BANDS[1:]):
        power = np.sqrt(np.sum(spectrum[(hz >= low) & (hz < high)]**2, axis=0))
        profile.append(np.interp(timeline, when, power))
    bands = np.array(profile)
    amplitude = gaussian_filter1d(np.sqrt((bands**2).sum(axis=0)), 2)
    rise = np.maximum(0., np.diff(amplitude, prepend=0.))
    attacks = gaussian_filter1d(rise, 1.5) + .3 * gaussian_filter1d(rise, 5.)
    return bands, amplitude, attacks


def strokes(timeline, score):
    bands, amplitude, attacks = score
    progress = timeline / SECONDS
    angle = 2 * np.pi * (4.62 * progress - .24) + .19*np.sin(17*progress)
    spiral = (44 + 319*progress + (11+24*progress)*np.sin(2*angle+.72)
              + 22*progress*np.cos(3*angle - 1.7))
    # Sound compresses and widens the group of ridges around the centreline.
    spacing = 2.6 + 1.25 * amplitude
    paths = []
    for index, energy in enumerate(bands):
        offset = index - (len(bands)-1)/2
        path_angle = angle + .016 * offset * np.sin(angle + .4)
        coupled = gaussian_filter1d(energy, 5.)
        radius = spiral + offset*spacing + 11*coupled + 5*attacks
        x = 508 + .98*radius*np.cos(path_angle) + 56*np.sin(4*progress) + 69*progress*np.sin(2*angle)
        y = 510 + 1.15*radius*np.sin(path_angle) - .21*radius*np.cos(path_angle) + 35*np.sin(5*progress)
        paths.append(np.column_stack((x, y)))
    return np.array(paths)


def native_print(paths, score):
    bands, amplitude, attacks = score
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    rng = np.random.default_rng(583)
    vignette = ((xx - 510)**2 + (yy - 495)**2) / (SIZE * SIZE)
    paper = np.array((239., 230., 207.)) + rng.normal(0., 1.15, (SIZE, SIZE, 1))
    paper -= vignette[..., None] * (14, 16, 19)
    canvas = Image.fromarray(paper.clip(0, 255).astype(np.uint8))
    ribbon = ImageDraw.Draw(canvas)
    mask = Image.new("L", (SIZE, SIZE))
    silhouette = ImageDraw.Draw(mask)
    pigments = np.array([(24, 45, 62), (24, 91, 101), (74, 129, 121), (150, 85, 48)])
    pitches = np.stack([np.interp(np.linspace(0,3,len(bands)), np.arange(4), channel)
                        for channel in pigments.T], axis=1)
    for lane, (curve, trace, pigment) in enumerate(zip(paths, bands, pitches)):
        for j in range(len(curve)-1):
            energy = trace[j]
            if energy < .025 and amplitude[j] < .052 and (j+lane*13) % 79 >= 38:
                continue
            # A near-silent ridge is visible as a dry emboss. Attacks lay more ink.
            weight = min(1., .17 + .34*amplitude[j] + .59*energy)
            color = tuple(round((1-weight)*p + weight*c) for p,c in zip((238,229,207),pigment))
            thickness = max(1, round(1 + 4*energy + 1.1*amplitude[j] + 2*attacks[j]))
            segment = (tuple(curve[j]), tuple(curve[j+1]))
            ribbon.line(segment, fill=color, width=thickness)
            silhouette.line(segment, fill=round(255*weight), width=thickness)
            if attacks[j] > .22 and energy > .23 and j % 5 == 0:
                next_point = curve[j+1] - curve[j]
                normal = np.array((-next_point[1], next_point[0]))
                normal /= max(.01, np.linalg.norm(normal))
                tip = curve[j] + normal * (3 + 16*attacks[j]) + next_point*1.85
                ribbon.line((tuple(curve[j]),tuple(tip)), fill=color, width=1)
    return canvas, mask


def generate(guides):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL, revision=REVISION, variant="fp16", torch_dtype=torch.float16,
        local_files_only=True, use_safetensors=True, add_watermarker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    for guide in guides:
        yield pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=guide,
                   strength=STRENGTH, num_inference_steps=28, guidance_scale=5.4,
                   eta=0., generator=torch.Generator().manual_seed(SEED)).images[0].convert("RGB")


def leaf(art, guide, ridges):
    # Carry the exact ridge positions through while retaining SDXL's paper and pigment.
    produced = np.asarray(art, dtype=np.float32)
    original = np.asarray(guide, dtype=np.float32)
    alpha = np.asarray(ridges, dtype=np.float32)[:, :, None] / 255.
    mixed = produced * (1.-.71*alpha) + original * (.71*alpha)
    return Image.fromarray(mixed.clip(0,255).astype(np.uint8))


def gallery(art):
    background = Image.new("RGB", (1500, 865), "#f0e8d8")
    text = ImageDraw.Draw(background)
    title = ImageFont.truetype("georgia.ttf", 44)
    font = ImageFont.truetype("segoeui.ttf", 20)
    text.text((41, 25), "Sound Whorls", font=title, fill="#1a3340")
    for i, tile in enumerate(art):
        x = (40, 766)[i]
        background.paste(tile.resize((692, 692), Image.Resampling.LANCZOS), (x, 88))
        text.text((x, 796), f"Take {'AB'[i]}", font=font, fill="#29434f")
    return background


def video(board, paths, wave_path, destination):
    size = (1500, 866)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-s",
               f"{size[0]}x{size[1]}", "-r", "24", "-i", "-", "-i", str(wave_path), "-c:v", "libx264",
               "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
               str(destination)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    paper = Image.new("RGB", size, "#f0e8d8")
    paper.paste(board,(0,0))
    with encoder.stdin:
        for frame in range(300):
            time = frame / 24
            image = paper.copy()
            take = int(time >= SECONDS+.5)
            t = time - take*(SECONDS+.5)
            if t < SECONDS:
                curve = paths[take]
                i = round(t / SECONDS * (curve.shape[1]-1))
                center = curve.shape[0] // 2
                x, y = curve[center-1:center+1,i].mean(axis=0) * 692 / SIZE + ((40,766)[take],88)
                pen = ImageDraw.Draw(image)
                pen.ellipse((x-5,y-5,x+5,y+5), fill="#b85032", outline="#fff3d5", width=2)
            encoder.stdin.write(image.tobytes())
    if encoder.wait():
        raise RuntimeError("Could not encode the playback")


def run(source, out, sdxl):
    out.mkdir(parents=True, exist_ok=True)
    rate, takes = windows(source)
    timeline = np.linspace(0., SECONDS, 1701)
    measured = [analyze(s, rate, timeline) for s in takes]
    limit = np.percentile(np.stack([m[0] for m in measured]), 99.8)
    peak = max(v[1].max() for v in measured)
    onset = max(v[2].max() for v in measured)
    scores = [((bands/max(limit,1.e-6)).clip(0,1)**.53,
               (level/max(peak,1.e-6)).clip(0,1)**.75,
               (attack/max(onset,1.e-6)).clip(0,1)) for bands, level, attack in measured]
    paths = [strokes(timeline, score) for score in scores]
    guides,masks = zip(*(native_print(path, score) for path,score in zip(paths,scores)))
    for i, (guide,mask) in enumerate(zip(guides,masks)):
        guide.save(out/f"{'ab'[i]}-input.png")
        mask.save(out/f"{'ab'[i]}-ridges.png")
    gallery(guides).save(out/"audio-geometry.png")
    print("WAV-derived whorls ready", flush=True)
    artworks = []
    rendered = generate(guides) if sdxl else iter(guides)
    for i, (art,guide,mask) in enumerate(zip(rendered,guides,masks)):
        art.save(out/f"{'ab'[i]}-model.png")
        result = leaf(art,guide,mask) if sdxl else art
        result.save(out/f"{'ab'[i]}-print.png")
        artworks.append(result)
    board = gallery(artworks)
    board.save(out/"sound-whorls.png")
    video(board,paths,source,out/"sound-whorls.mp4")
    data = dict(audio_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                bands_hz=BANDS, seconds_per_take=SECONDS, feature_frames=len(timeline),
                model=MODEL if sdxl else None, revision=REVISION if sdxl else None,
                samples_generated=2 if sdxl else 0, seed=SEED if sdxl else None,
                prompt=PROMPT, negative_prompt=NEGATIVE, strength=STRENGTH,
                ridge_difference=float(np.abs(np.asarray(masks[0],float)-np.asarray(masks[1],float)).mean()))
    (out/"study.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    np.savez_compressed(out/"audio-score.npz", seconds=timeline, paths=np.stack(paths),
                        bands=np.stack([s[0] for s in scores]), amplitude=np.stack([s[1] for s in scores]))
    print(data,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--sdxl", action="store_true")
    args = cli.parse_args()
    run(args.source, args.output, args.sdxl)
