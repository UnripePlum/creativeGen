"""Package the script, generated inputs and geometry used by the Nocturne draft."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

from search import ROOT


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(destination):
    experiment = Path("experiments/09-layer-shadows")
    collected = {file.relative_to(ROOT) for file in (ROOT/experiment).iterdir()
                 if file.is_file() and file.suffix in (".py",".md",".html",".json",".cjs")}
    collected.update(Path(f"experiments/{name}") for name in (
        "01-shadow-pilot/evaluate.py","01-shadow-pilot/generate.py","01-shadow-pilot/geometry.py",
        "02-shadow-matching/voxel_mesh.py","04-final-render/render.py"))
    area = Path("runs/e09-layer-shadows")
    inputs = (
        "clear-set/full-night/best", "clear-set/full-night/clean", "clear-set/full-night/connected/branched-2",
        "two-turn/oblique-night/oblique-1", "two-turn/oblique-night/connected/solid",
        "point-source/nocturne/box", "metamorphosis/smooth-closed-cycle/smooth-1",
    )
    for source in inputs:
        collected.update((area/f"{source}.npz",area/f"{source}.json"))
    raw = ROOT/area/"clean-sea/raw"
    collected.update(file.relative_to(ROOT) for file in raw.iterdir() if file.suffix in (".png",".json"))
    for subject,seed in (("bud",8514),("bloom",8522),("moth",8534),("bird",8542)):
        filename = area/f"metamorphosis/raw/{subject}-{seed}"
        collected.update((filename.with_suffix(".png"),filename.with_suffix(".json")))
    evidence = (
        "clear-set/full-night/search.json","clear-set/full-night/connected/comparison.json",
        "clear-set/full-night/audit-branched/rig.json","clear-set/full-night/audit-branched/motion-and-contributions.json",
        "clear-set/full-night/viewer/layer-turns.json","clear-set/full-night/viewer/audit/atlas-audit.json",
        "clear-set/full-night/nocturne/render.json","clear-set/full-night/parallax/opening.json",
        "clear-set/full-night/nocturne/state-0.png","clear-set/full-night/nocturne/state-3.png",
        "clear-set/full-night/nocturne/state-7.png","clear-set/full-night/viewer/depth-states.jpg",
        "two-turn/oblique-night/comparison.json","two-turn/oblique-night/film/render.json",
        "two-turn/oblique-night/film/three-shadows.png","two-turn/oblique-night/viewer/audit/atlas-audit.json",
        "point-source/nocturne/baseline/render.json","point-source/nocturne/box-optical/render.json",
        "joint-generation/from-noise-bloom/trials.json","joint-generation/from-noise-bloom/comparison.json",
        "joint-generation/from-noise-bloom/comparison.png","replay-nocturne/regenerated/replay-report.json",
        "submission-draft/nocturne.tex","submission-draft/poster-content.md",
    )
    collected.update(area/name for name in evidence)
    manifest = {}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=6) as zip_file:
        for local in sorted(collected):
            data = (ROOT/local).read_bytes()
            name = local.as_posix()
            zip_file.writestr(name,data)
            manifest[name] = digest(data)
        zip_file.writestr("sha256.json",json.dumps(manifest,indent=2,sort_keys=True))
    with ZipFile(destination,"r") as zip_file:
        assert set(zip_file.namelist())==set(manifest)|{"sha256.json"}
        assert zip_file.testzip() is None
        for name,expected in manifest.items():
            assert digest(zip_file.read(name))==expected
    report = dict(files=len(manifest),size=destination.stat().st_size,archive_sha256=digest(destination.read_bytes()))
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    pack(args.destination)
