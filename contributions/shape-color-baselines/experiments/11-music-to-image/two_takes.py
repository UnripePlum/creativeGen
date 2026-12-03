"""Turn two authored performances of the same phrase into paired sky paintings."""

import argparse
import json
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


WIDTH, HEIGHT = 1024, 640
SECONDS = 6.0
RATE = 48000
SEED = 71173
MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
PROMPT = (
    "Antique Japanese woodcut print, midnight over a dramatic mountain lake, ink blue, jade mist, "
    "gold leaf comet trails, visible handmade rice-paper fibers and tiny sparse stars, exquisite "
    "print edition, quiet vast sky, landscape."
)
NEGATIVE = "text, lettering, border, staff lines, lens flare, diagonal comets, white sky, city"
PITCHES = (55, 64, 67, 69, 72, 57, 67, 64, 62, 55, 67)
TAKES = (
    dict(name="Even and soft", starts=(.15, .15, .73, 1.26, 1.82, 2.46, 2.46, 3.07, 3.64, 4.36, 4.36),
         lengths=(.46, .40, .43, .43, .52, .48, .43, .46, .48, .92, .88),
         velocities=(53, 58, 62, 61, 66, 53, 61, 55, 59, 52, 57)),
    dict(name="Accented and elastic", starts=(.15, .15, .50, .75, 1.14, 2.38, 2.38, 2.68, 3.28, 4.04, 4.04),
         lengths=(.26, .22, .19, .29, .88, .23, .19, .46, .35, 1.44, 1.65),
         velocities=(58, 65, 86, 75, 108, 54, 86, 53, 49, 69, 89)),
)


def notes(take):
    return list(zip(PITCHES, take["starts"], take["lengths"], take["velocities"]))


def x_at(time):
    return 88 + (WIDTH - 176) * time / SECONDS


def y_at(pitch):
    return 403 - (pitch - 55) * 12.7


def note_lines(events, guide=False):
    colored = Image.new("RGB", (WIDTH, HEIGHT))
    alpha = Image.new("L", colored.size)
    draw = ImageDraw.Draw(colored)
    mask = ImageDraw.Draw(alpha)
    for pitch, start, duration, velocity in events:
        x0, x1 = x_at(start), x_at(start + duration)
        y = y_at(pitch)
        width = (1.5 + .065 * velocity) if guide else (1.1 + .038 * velocity)
        color = (252, 214, 150) if pitch >= 62 else (150, 226, 229)
        box = (x0, y - width / 2, x1, y + width / 2)
        draw.rounded_rectangle(box, radius=width / 2, fill=color)
        mask.rounded_rectangle(box, radius=width / 2, fill=255)
        head = width * .58
        # Keep velocity readable even when the width is rounded to a pixel.
        draw.ellipse((x0 - head, y - head, x0 + head, y + head), fill=(248, 239, 128 + velocity))
        mask.ellipse((x0 - head, y - head, x0 + head, y + head), fill=255)
    return colored, alpha


def guide():
    rng = np.random.default_rng(204)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    horizon_glow = np.exp(-((xx - 665) / 411)**2 - ((yy - 452) / 200)**2)
    top = np.array((8, 17, 35), dtype=float)
    mist = np.array((13, 46, 53), dtype=float)
    pixels = top + horizon_glow[..., None] * mist + rng.normal(0., .86, (HEIGHT, WIDTH, 1))
    plate = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(plate)
    for x, y in rng.uniform((12, 22), (WIDTH-12, 378), (79, 2)):
        draw.point((x, y), fill=tuple(rng.integers(79, 133, size=3)))
    for ridges, height, color in [
        (15, 497, (26, 57, 69)), (26, 522, (18, 40, 55)), (21, 554, (13, 29, 47)),
    ]:
        x = np.linspace(0, WIDTH, ridges)
        points = list(zip(x, height - rng.uniform(4, 48, ridges)))
        draw.polygon([*points, (WIDTH, HEIGHT), (0, HEIGHT)], fill=color)
    return plate


def draw_score(plate, glyphs, strength=1.):
    colors, mask = glyphs
    base = np.asarray(plate, dtype=np.float32)
    glow = np.asarray(mask.filter(ImageFilter.GaussianBlur(8)), dtype=np.float32) / 255
    base += glow[..., None] * [92, 72, 44]
    lit = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    return Image.composite(colors, lit, mask.point(lambda p: round(p * strength)))


def generate(painted):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline

    torch.backends.cuda.matmul.allow_tf32 = False
    pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float16, variant="fp16",
        use_safetensors=True, add_watermarker=False, local_files_only=True,
    )
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=True)
    for draft in painted:
        result = pipeline(
            prompt=PROMPT, negative_prompt=NEGATIVE, image=draft, strength=.68,
            num_inference_steps=26, guidance_scale=6.1, eta=0.,
            generator=torch.Generator().manual_seed(SEED),
        )
        yield result.images[0].convert("RGB")


def make_audio(events):
    signal = np.zeros(round(RATE * SECONDS))
    for pitch, start, duration, velocity in events:
        t = np.arange(round((duration + .29) * RATE)) / RATE
        hz = 440 * 2**((pitch - 69) / 12)
        partial = sum(amplitude * np.sin(2 * np.pi * hz * harmonic * t) * np.exp(-decay*t)
                      for harmonic, amplitude, decay in ((1, 1., 1.8), (2, .30, 3.7), (3, .13, 5.2), (5, .05, 9.)))
        touch = np.minimum(t / .011, 1.) * np.exp(-np.maximum(t-duration, 0) / .066)
        offset = round(start * RATE)
        length = min(len(t), len(signal) - offset)
        signal[offset:offset+length] += .31*(velocity / 127)**1.5 * (partial*touch)[:length]
    return np.int16(np.clip(signal, -.99, .99) * 32767)


def write_wav(path, signal):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(signal.astype("<i2").tobytes())


def variable_length(value):
    values = [value & 127]
    while value >= 128:
        value >>= 7
        values.append((value & 127) | 128)
    return bytes(reversed(values))


def write_midi(path, events):
    # 500 ticks per beat at 120 BPM makes one tick exactly one millisecond.
    track = bytearray(b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00")
    messages = []
    for pitch, start, duration, velocity in events:
        messages.append((round(start * 1000), 0x90, pitch, velocity))
        messages.append((round((start + duration) * 1000), 0x80, pitch, 0))
    previous = 0
    for tick, *message in sorted(messages):
        track += variable_length(tick - previous) + bytes(message)
        previous = tick
    track += b"\x00\xff\x2f\x00"
    path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 0, 1, 500) + b"MTrk" + struct.pack(">I", len(track)) + track)


def pair(art, canvas_size=(1500, 638)):
    canvas = Image.new("RGB", canvas_size, "#0c1525")
    pen = ImageDraw.Draw(canvas)
    pen.text((38, 22), "A sky for two takes", font=ImageFont.truetype("georgia.ttf", 40), fill="#f4e4c8")
    font = ImageFont.truetype("segoeui.ttf", 21)
    panel_width = 700
    panel_height = round(panel_width * HEIGHT / WIDTH)
    for i, painting in enumerate(art):
        x = 38 + i * 724
        pen.text((x, 90), f"{chr(65+i)}   {TAKES[i]['name']}", font=font, fill="#d3dfee")
        canvas.paste(painting.resize((panel_width, panel_height), Image.Resampling.LANCZOS), (x, 131))
    pen.text((38, 590), "Time runs left to right. Each trail shows a note's pitch, duration and touch.",
             font=font, fill="#a9bdcc")
    return canvas


def movie(folder, board, signals, events):
    combined = np.concatenate((signals[0], np.zeros(RATE//2, np.int16), signals[1]))
    audio = folder / "two-takes.wav"
    write_wav(audio, combined)
    count = 300
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1500x638",
               "-r", "24", "-i", "-", "-i", str(audio), "-c:v", "libx264", "-crf", "17", "-pix_fmt",
               "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(folder / "two-takes.mp4")]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    with encoder.stdin:
        for i in range(count):
            time = i / 24
            frame = board.copy()
            if time < SECONDS or time >= SECONDS + .5:
                second = time >= SECONDS + .5
                local = time - (SECONDS + .5) * second
                x = 38 + 724 * second + x_at(local) * 700 / WIDTH
                draw = ImageDraw.Draw(frame)
                draw.line((x, 557, x, 565), fill="#edc888", width=2)
                for pitch, onset, duration, _ in events[second]:
                    if onset <= local < onset+duration:
                        y = 131 + y_at(pitch) * 700 / WIDTH
                        draw.ellipse((x-3,y-3,x+3,y+3),fill="#fff7e0")
            encoder.stdin.write(frame.tobytes())
    if encoder.wait():
        raise RuntimeError("FFmpeg could not write the comparison movie")


def run(folder, sdxl):
    folder.mkdir(parents=True, exist_ok=True)
    events = [notes(take) for take in TAKES]
    glyphs = [note_lines(take) for take in events]
    authored = [draw_score(guide(), note_lines(take, guide=True), strength=.76) for take in events]
    performance = [make_audio(take) for take in events]
    for name, take, draft in zip(("take-a", "take-b"), events, authored):
        write_midi(folder / f"{name}.mid", take)
        draft.save(folder / f"{name}-guide.png")
    pair(authored).save(folder / "geometry-preview.png")
    print("Authored guides and MIDI ready", flush=True)
    artwork = []
    bases = generate(authored) if sdxl else iter(authored)
    for i, (base, lines) in enumerate(zip(bases, glyphs)):
        if sdxl:
            base.save(folder / f"take-{'ab'[i]}-sdxl.png")
        painting = draw_score(base, lines) if sdxl else base
        painting.save(folder / f"take-{'ab'[i]}-painting.png")
        artwork.append(painting)
    board = pair(artwork)
    board.save(folder / "two-takes.png")
    movie(folder, board, performance, events)
    metadata = dict(input="Two authored, synthetic performances using the same note sequence",
                    event_fields=["MIDI pitch", "onset seconds", "duration seconds", "velocity"],
                    takes=events, model=MODEL if sdxl else None, revision=REVISION if sdxl else None,
                    seed=SEED if sdxl else None, prompt=PROMPT if sdxl else None,
                    negative_prompt=NEGATIVE if sdxl else None, generated_samples=2 if sdxl else 0,
                    strength=.68 if sdxl else None, steps=26 if sdxl else None, guidance=6.1 if sdxl else None,
                    width=WIDTH, height=HEIGHT, encoded_fields=["pitch", "onset", "duration", "velocity"])
    (folder / "study.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--sdxl", action="store_true")
    args = cli.parse_args()
    run(args.output, args.sdxl)
