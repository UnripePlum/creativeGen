"""Synthesize the friction and detents of the twelve-hour cube."""

import argparse
import json
from pathlib import Path
import subprocess
import wave

import numpy as np
from scipy import signal

from twelve_hours import HOURS, turn_angles


RATE = 48_000
FPS = 24


def filtered_noise(rng, count, low, high):
    band = signal.butter(2, (low, high), btype="bandpass", fs=RATE, output="sos")
    noise = signal.sosfilt(band, rng.standard_normal(count))
    return noise / np.std(noise)


def detent(rng, body_pitch, strength):
    t = np.arange(round(.054*RATE))/RATE
    attack = -np.expm1(-t/.00027)
    plastic = filtered_noise(rng, len(t), 880, 5400)*np.exp(-t/.0032)
    body = np.sin(2*np.pi*body_pitch*t)*np.exp(-t/.011)
    upper = np.sin(2*np.pi*body_pitch*2.17*t)*np.exp(-t/.0050)
    return strength*attack*(.24*plastic+.44*body+.18*upper)


def soundtrack(route, hold, move, close_hold, mid_ease, friction_only=False):
    frame_count = len(route)*(hold + move) + close_hold
    samples_per_frame = RATE // FPS
    friction = np.zeros((frame_count*samples_per_frame, 2), dtype=np.float64)
    transients = np.zeros_like(friction)
    phases = np.linspace(0., 1., 129)
    travel = phases + mid_ease*np.sin(2*np.pi*phases)
    motion_length = move*samples_per_frame
    motion_time = np.arange(motion_length)/motion_length
    clicks = []
    rng = np.random.default_rng(28164)

    def place(track, waveform, start, pan):
        stop = min(start + len(waveform), len(track))
        stereo = np.sqrt((1 + np.array((-pan, pan)))/2)
        track[start:stop] += waveform[:stop-start, None]*stereo

    for i, group in enumerate(route):
        begin = (i*(hold + move) + hold)*samples_per_frame
        finish = begin + motion_length
        angles = np.abs(np.array([turn_angles(group, phase) for phase in travel]))
        speed = np.maximum(0., np.gradient(angles, phases, axis=0))
        axis = group[0][0]
        for j, (_, layer, direction) in enumerate(group):
            envelope = np.interp(motion_time, phases, speed[:, j]/speed[:, j].max())
            angle = np.interp(motion_time, phases, angles[:, j])
            pan = (-.21, .18, .04)[axis] + (layer-1.5)*.075
            resonance = 385 + axis*62 + layer*28 + rng.uniform(-31, 31)
            low = filtered_noise(rng, motion_length, 210 + 34*axis, 1550 + 180*layer)
            high = filtered_noise(rng, motion_length, 1920, 4750 + 150*layer)
            chatter = .73 + .27*np.cos((41 + j*5)*angle + rng.uniform(0, 2*np.pi))
            rub = (.030*low + .014*high)*envelope**1.45*chatter
            place(friction, rub, begin, pan)
            contact = int(np.searchsorted(angle, 1.49))
            contact += round(rng.uniform(-.003, .004)*RATE)
            place(transients, detent(rng, resonance, .10 + .017*(direction > 0)), begin + contact, pan)

        # Give each seated group one firmer click when the pieces line up.
        click = finish - round(.004*RATE)
        clicks.append(click / RATE)
        place(transients, detent(rng, 368 + axis*48 + rng.uniform(-22, 22), .65 + len(group)*.03),
              click, (-.14, .13, .02)[axis])
    full_mix = friction + transients
    # Keep the exact sliding sound and its original loudness when muting the clicks.
    gain = .66 / np.max(np.abs(full_mix))
    output = friction if friction_only else full_mix
    return np.rint(output * gain * 32767).astype("<i2"), ([] if friction_only else clicks)


def run(video, study, timing, destination, friction_only=False):
    parameters = json.loads(timing.read_bytes())
    info = json.loads(study.read_bytes())
    route = info["selected"]["route"]
    hold, move, close_hold = (parameters[key] for key in ("hold", "move", "close_hold"))
    if len(route) != len(HOURS) or hold < 1 or move < 1:
        raise ValueError("Expected the twelve-hour turn sequence")
    samples, clicks = soundtrack(route, hold, move, close_hold,
                                 info.get("sky_profile", {}).get("mid_ease", 0.), friction_only)
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames,r_frame_rate", "-of", "json", str(video)]))["streams"][0]
    if probe["r_frame_rate"] != "24/1" or len(samples) != int(probe["nb_frames"])*RATE // FPS:
        raise ValueError("The video does not match the turn timing")
    wav = destination.with_name("cube-turns.wav")
    with wave.open(str(wav), "wb") as file:
        file.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(samples.tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(wav),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    str(destination)], check=True)
    report = dict(rate=RATE, channels=2, detent_seconds=clicks, friction_only=friction_only,
                  peak_dbfs=float(20*np.log10(np.abs(samples).max()/32767)))
    destination.with_name("sound-review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--friction-only", action="store_true", help="Keep the original sliding layer and mute every click")
    run(**vars(parser.parse_args()))
