"""Build a source-only handoff or replay the frozen CreativeGen experiments in its extracted root."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
REFERENCE = ROOT / "reference-e05.json"
E01 = "experiments/01-shadow-pilot"
E02 = "experiments/02-shadow-matching"
E03 = "experiments/03-key-feedback"
E04 = "experiments/04-final-render"


def load_json(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgb_hash(path):
    from PIL import Image
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def snapshot(stage):
    if stage == "feedback":
        directory = RUNS / "e03-key-feedback"
        evaluation = directory / "evaluation"
        decision = load_json(evaluation / "decision.json")
        names = ("completed_images", "denoising_steps", "eligible_counts", "paired_wins",
                 "method_signal", "review_candidate_seed")
        return {"decision": {k: decision[k] for k in names},
                "pairs": csv_rows(evaluation / "pairs.csv"),
                "samples": csv_rows(evaluation / "samples.csv"),
                "angles": csv_rows(evaluation / "angles.csv"),
                "edit_rgb": {p.parent.name: rgb_hash(p) for p in sorted(directory.glob("raw/*/edit.png"))}}
    directory = RUNS / "e04-final-render"
    config = load_json(ROOT / E04 / "render.json")
    source = ROOT / config["source_dir"]
    summary = load_json(RUNS / "e02-shadow-matching/summary.json")
    keys = ("attempted", "evaluated", "baseline_passes", "robustness_passes", "representative")
    raw = {}
    for run in ("e01", "e01-prompt-retry"):
        for path in sorted((RUNS / run / "raw").glob("*.png")):
            raw[f"{run}/{path.name}"] = rgb_hash(path)
    return {"raw_rgb": raw, "selection": {k: summary[k] for k in keys},
            "mesh": file_hash(source / config["mesh"]),
            "target_rgb": {s: rgb_hash(source / config[f"{s}_target"]) for s in ("key", "bird")},
            "angles": csv_rows(directory / "angles.csv"), "controls": load_json(directory / "verification.json"),
            "still_rgb": {p.name: rgb_hash(p) for p in sorted(directory.glob("still-*.png"))},
            "mp4_file": file_hash(directory / "quarter-turn.mp4")}


def pack():
    sources = []
    for folder in (E01, E02, E03, E04):
        for pattern in ("*.py", "*.json"):
            sources.extend(sorted((ROOT / folder).glob(pattern)))
    sources.append(Path(__file__).resolve())
    out = RUNS / "e05-release-check"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "kcloud-source.zip"
    reference = {"source_hashes": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources},
                 "artwork": snapshot("artwork"), "feedback": snapshot("feedback")}
    with TemporaryDirectory(dir=out) as tmp:
        archive = Path(tmp) / target.name
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sources:
                z.write(p, p.relative_to(ROOT))
            z.writestr(REFERENCE.name, json.dumps(reference, indent=2))
        archive.replace(target)
    print(target, file_hash(target))


def check(stage):
    reference = load_json(REFERENCE)[stage]
    actual = snapshot(stage)
    keys = [k for k in reference if actual[k] != reference[k]]
    report = {"phase": stage, "different_fields": keys, "observed": actual}
    if stage == "artwork":
        path = RUNS / "e04-final-render/quarter-turn.mp4"
        video = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)
        ]))
        streams = video["streams"]
        expected = ("h264", "yuv420p", 1280, 720, "24/1", "192")
        fields = ("codec_name", "pix_fmt", "width", "height", "avg_frame_rate", "nb_read_frames")
        if (len(streams) != 1 or tuple(streams[0].get(k) for k in fields) != expected
                or float(video["format"]["duration"]) != 8):
            keys.append("video_format")
        report["video"] = video
    write_json(ROOT / f"comparison-{stage}.json", report)
    print(stage, "differing fields", keys, flush=True)
    if keys:
        raise SystemExit(2)


def replay(stage):
    reference = load_json(REFERENCE)
    for name, expected in reference["source_hashes"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Source mismatch: {name}")
    if stage == "artwork" and RUNS.exists():
        raise ValueError("Start the fresh run in a newly extracted directory. Existing outputs detected.")
    if stage == "feedback" and (RUNS / "e03-key-feedback").exists():
        raise ValueError("Existing E03 attempt detected. See the resume commands in the runbook.")
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select the assigned single KCLOUD GPU before starting")
    info = torch.cuda.get_device_properties(0)
    env = dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
               gpu=info.name, memory_bytes=info.total_memory)
    print(json.dumps(env), flush=True)
    write_json(ROOT / f"environment-{stage}.json", env)
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Missing {tool}")
    os.chdir(ROOT)

    def run(*args):
        print("+", *args, flush=True)
        subprocess.run([sys.executable, *args], check=True)

    if stage == "artwork":
        for name, cfg in (("e01", "pilot.json"), ("e01-prompt-retry", "prompt-retry.json")):
            args = ("--config", f"{E01}/{cfg}", "--run", f"runs/{name}")
            run(f"{E01}/generate.py", *args)
            diagnostic = ("--diagnostic-pair", "3") if name == "e01" else ()
            run(f"{E01}/evaluate.py", *args, *diagnostic)
        run(f"{E02}/diagnose.py", "--out", "runs/e02-shadow-matching")
        run(f"{E04}/render.py", "export", "--config", f"{E04}/render.json")
    else:
        for action in ("preflight", "generate", "score"):
            run(f"{E03}/run.py", action)
    check(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "artwork", "feedback", "check-artwork", "check-feedback"))
    action = parser.parse_args().action
    if action == "pack":
        pack()
    elif action.startswith("check-"):
        check(action.removeprefix("check-"))
    else:
        replay(action)
