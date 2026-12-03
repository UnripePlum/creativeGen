"""Show a recorded SDXL state beside its clean prediction at each DDIM step."""

import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps

CANVAS = (1040, 840)
AREA = (448, 672)
MARGIN = 48
RIGHT = 544
IMAGE_TOP = 117
FPS = 30
START_HOLD = 39
STEP_HOLD = 7
END_HOLD = 57
BACKGROUND = "#111215"
TEXT = "#f1f2f3"
SECONDARY = "#a9abb2"
ACCENT = "#79ded3"


def read(path):
    with Image.open(path) as source:
        return source.convert("RGB")


def render(stage, steps, state, prediction, changes, fonts):
    image = Image.new("RGB", CANVAS, BACKGROUND)
    draw = ImageDraw.Draw(image)
    title, label, small = fonts
    draw.text((MARGIN, 22), "노이즈에서 파형까지", font=title, fill=TEXT)
    draw.text((CANVAS[0] - MARGIN, 26), f"DDIM  {stage:02d} / {steps:02d}",
              font=label, fill=TEXT, anchor="ra")
    status = {0: "초기 노이즈", steps: "최종 디코딩"}.get(stage, "색 제약 적용" if stage in changes else "")
    if status:
        draw.text((CANVAS[0] - MARGIN, 54), status, font=small,
                  fill=ACCENT if stage in changes else SECONDARY, anchor="ra")
    draw.text((MARGIN, 81), "현재 잠재 상태", font=label, fill=TEXT)
    draw.text((RIGHT, 81), "이 단계에서 예상한 완성 이미지", font=label, fill=TEXT)

    image.paste(ImageOps.contain(state, AREA, Image.Resampling.LANCZOS), (MARGIN, IMAGE_TOP))
    if prediction is None:
        draw.rectangle((RIGHT, IMAGE_TOP, RIGHT + AREA[0] - 1, IMAGE_TOP + AREA[1] - 1), fill="#08090b")
        draw.text((RIGHT + AREA[0] // 2, IMAGE_TOP + AREA[1] // 2),
                  "첫 노이즈 제거 단계부터 표시", font=small, fill=SECONDARY, anchor="mm")
    else:
        image.paste(ImageOps.contain(prediction, AREA, Image.Resampling.LANCZOS), (RIGHT, IMAGE_TOP))

    length = CANVAS[0] - 2 * MARGIN
    draw.line((MARGIN, 814, MARGIN + length, 814), width=2, fill="#373a42")
    for index in changes:
        x = MARGIN + round(length * index / steps)
        draw.line((x, 808, x, 820), width=2, fill=ACCENT if index <= stage else "#51535c")
    x = MARGIN + round(length * stage / steps)
    draw.ellipse((x - 4, 810, x + 4, 818), fill=TEXT)
    return image


def write_movie(trace, steps, changes, movie):
    fonts = (ImageFont.truetype("malgunbd.ttf", 29),
             ImageFont.truetype("malgun.ttf", 20),
             ImageFont.truetype("malgun.ttf", 15))
    command = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{CANVAS[0]}x{CANVAS[1]}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-crf", "15", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(movie),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for stage in range(steps + 1):
            image = read(trace / f"state-{stage:02d}.png")
            prediction = read(trace / f"step-{stage:02d}.png") if stage else None
            pixels = render(stage, steps, image, prediction, changes, fonts).tobytes()
            hold = START_HOLD if stage == 0 else END_HOLD if stage == steps else STEP_HOLD
            encoder.stdin.write(pixels * hold)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Could not encode the recorded trajectory")


def inspect_movie(movie, steps):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_streams", "-of", "json", str(movie)])
    stream = json.loads(info)["streams"][0]
    expected = START_HOLD + STEP_HOLD * (steps - 1) + END_HOLD
    if int(stream["nb_frames"]) != expected or stream["avg_frame_rate"] != f"{FPS}/1":
        raise ValueError("Encoded video does not cover all recorded steps")
    stages = (0, 1, 7, 15, 23, steps)
    positions = [0 if step == 0 else START_HOLD + (step - 1) * STEP_HOLD for step in stages]
    select = "+".join(f"eq(n\\,{n})" for n in positions)
    out = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(movie), "-vf", f"select={select}",
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    w, h = CANVAS
    size = w * h * 3
    if len(out) != size * len(stages):
        raise ValueError("Could not read all frames selected for inspection")
    samples = [out[i:i + size] for i in range(0, len(out), size)]
    if len(set(samples)) != len(stages):
        raise ValueError("Decoded inspection frames are duplicated")
    sheet = Image.new("RGB", (w * 3 // 2, h), BACKGROUND)
    for i, sample in enumerate(samples):
        frame = Image.frombytes("RGB", CANVAS, sample)
        sheet.paste(frame.resize((w // 2, h // 2), Image.Resampling.LANCZOS),
                    ((i % 3) * w // 2, (i // 3) * h // 2))
    sheet.save(movie.with_name("denoising-frames.png"))
    print(f"{expected} frames at {FPS} fps, {stream['duration']} seconds")


def main(run, movie, mode):
    metadata = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    case = metadata["results"][mode]
    steps = metadata["steps"]
    if metadata["state_trace_steps"] != list(range(steps + 1)):
        raise ValueError("This video needs the full noisy-state trace")
    trace = run / mode
    if read(trace / f"state-{steps:02d}.png").tobytes() != read(run / f"{mode}.png").tobytes():
        raise ValueError("The last recorded state differs from the generated artwork")
    write_movie(trace, steps, {edit["step"] for edit in case["edits"]}, movie)
    inspect_movie(movie, steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("--mode", default="391-ordered")
    args = parser.parse_args()
    main(args.run, args.movie, args.mode)
