"""Assemble the room and roof reveal with the original turn sounds."""

import argparse
import json
from pathlib import Path
import subprocess
import wave

import numpy as np


def video_track(path):
    streams = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=width,height,r_frame_rate,nb_frames","-of","json",str(path)])
    return json.loads(streams)["streams"][0]


def read_audio(path):
    with wave.open(str(path), "rb") as file:
        rate,channels = file.getframerate(),file.getnchannels()
        if rate!=48000 or channels!=2 or file.getsampwidth()!=2:
            raise ValueError("The original turn sounds need 48 kHz stereo PCM")
        return np.frombuffer(file.readframes(file.getnframes()),dtype="<i2").reshape(-1,2)


def time_turns(original, holds, hold, move, closing, roof):
    per_frame = 48000//24
    stride = hold+move
    original_length = (len(holds)*stride+closing)*per_frame
    if len(original)!=original_length or any(duration<hold for duration in holds):
        raise ValueError("The original audio does not match the room animation")
    parts = []
    turn_starts = []
    room_time = 0
    for i,duration in enumerate(holds):
        # Insert silence inside each hold before the recorded turn begins.
        parts.append(np.zeros(((duration-hold)*per_frame,2),dtype="<i2"))
        parts.append(original[i*stride*per_frame:(i+1)*stride*per_frame])
        turn_starts.append(room_time+duration)
        room_time += duration+move
    parts.append(original[len(holds)*stride*per_frame:])
    parts.append(np.zeros((roof*per_frame,2),dtype="<i2"))
    return np.concatenate(parts), turn_starts


def film(interior, roof, original_audio, destination):
    timing = json.loads((interior/"verification.json").read_bytes())
    room_video = interior/"twelve-hours.mp4"
    this, end = video_track(room_video),video_track(roof)
    for key in ("width","height","r_frame_rate"):
        if this[key]!=end[key]:
            raise ValueError(f"Room and roof shots must share {key}")
    if this["r_frame_rate"]!="24/1":
        raise ValueError("The room sequence runs at 24 frames per second")
    room_frames,roof_frames = int(this["nb_frames"]),int(end["nb_frames"])
    audio, turn_starts = time_turns(read_audio(original_audio),timing["holds"],timing["hold"],
                                    timing["move"],timing["close_hold"],roof_frames)
    if room_frames!=timing["frames"] or len(audio)!=(room_frames+roof_frames)*2000:
        raise ValueError("Audio and picture durations differ")
    destination.parent.mkdir(exist_ok=True,parents=True)
    wav = destination.with_name("turns-and-silence.wav")
    with wave.open(str(wav), "wb") as file:
        file.setparams((2,2,48000,0,"NONE","not compressed"))
        file.writeframes(audio.tobytes())
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(room_video),"-i",str(roof),"-i",str(wav),
        "-filter_complex","[0:v][1:v]concat=n=2:v=1:a=0[v]","-map","[v]","-map","2:a:0",
        "-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k",
        "-movflags","+faststart",str(destination)],check=True)
    frames = int(video_track(destination)["nb_frames"])
    if frames!=room_frames+roof_frames:
        raise RuntimeError("The edit dropped frames")
    report = dict(frames=frames,room_frames=room_frames,roof_frames=roof_frames,turn_starts=turn_starts,
                  seconds=frames/24)
    destination.with_name("edit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"{room_frames} room frames + {roof_frames} roof frames = {frames/24:.3f} seconds")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interior",type=Path)
    parser.add_argument("roof",type=Path)
    parser.add_argument("original_audio",type=Path)
    parser.add_argument("destination",type=Path)
    film(**vars(parser.parse_args()))
