"""Repeat the selected marine fit in a new output directory using three pinned seeds."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import ndimage
import torch

from audit_layers import audit
from clean_shadow import clean
from optimize import optimize
from reinforce import reinforce
from repair_projection import repair as repair_projection
from ray_repair import repair as repair_rays
from render import render_study
from search import ROOT, depth_audit, fit_exact, lattice, metrics, coverage
from sequence_search import fit_relaxed_incremental, normalize, patterns, shifted
from shorten import shorten

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(spec, out):
    inputs = []
    for name in dict.fromkeys(row["config"] for row in spec["sources"]):
        original = HERE/name
        document = json.loads(original.read_bytes())
        subset = [row for row in spec["sources"] if row["config"] == name]
        assert all(document["seeds"][row["subject"]].count(row["seed"]) == 1 for row in subset)
        document["prompts"] = {row["subject"]:document["prompts"][row["subject"]] for row in subset}
        document["seeds"] = {"key":[0], **{row["subject"]:[row["seed"]] for row in subset}}
        generated = out/"inputs"/original.stem
        generated.mkdir(parents=True, exist_ok=True)
        trimmed = generated/"generation.json"
        trimmed.write_text(json.dumps(document, indent=2), encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT/"experiments/01-shadow-pilot/generate.py"),
                        "--config", str(trimmed), "--run", str(generated)], cwd=ROOT, check=True)
        for row in subset:
            png = generated/"raw"/f"{row['subject']}-{row['seed']}.png"
            observed = digest(png)
            inputs.append(dict(path=str(png.relative_to(out)), expected_sha256=row["sha256"],
                               observed_sha256=observed, matches=observed == row["sha256"]))
    return inputs


def fit(spec, out):
    n = spec["n"]
    targets = []
    for row in spec["sources"]:
        file = out/"inputs"/Path(row["config"]).stem/"raw"/f"{row['subject']}-{row['seed']}.png"
        targets.append(shifted(normalize(file, n, row["fit"]), *row["offset"]))
    targets = np.stack(targets)
    points = lattice(n)
    ids, grouping = patterns(points, n, spec["moves"], spec["checkpoints"][1])
    valid, _, allowed = fit_exact(ids, targets, n)
    margin = spec.get("spill_margin")
    if margin is not None and spec["budget"]:
        outline = np.stack([ndimage.distance_transform_edt(~mask)<=margin for mask in targets])
        legal = np.take_along_axis(outline.reshape(len(outline),-1),ids,axis=1).all(axis=0)
        enabled = np.zeros_like(valid)
        enabled[legal] = fit_relaxed_incremental(ids[:,legal],allowed[:,legal],valid[legal].copy(),targets,n,spec["budget"])
    elif spec["budget"]:
        enabled = fit_relaxed_incremental(ids, allowed, valid.copy(), targets, n, spec["budget"])
    else:
        enabled = valid
    voxels = points[enabled[grouping]]
    seen = coverage(ids, enabled, n)
    stack, audit_record = depth_audit(voxels, n)
    stem = out/"fit"
    np.savez_compressed(stem, points=voxels, targets=targets, shadows=seen, depth_shadows=stack)
    meta = dict(n=n, moves=spec["moves"], checkpoints=spec["checkpoints"],
                iou=metrics(seen, targets).tolist(), depth_states=audit_record,
                subjects=[row["subject"] for row in spec["sources"]],
                labels=[f"{row['subject']}-{row['seed']}" for row in spec["sources"]])
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return stem.with_suffix(".npz")


def tide(source,out,movie,size):
    repaired = out/"wave-repair.npz"
    repair_projection(source,repaired,1,8,.025,16)
    relief = out/"shaped-whale.npz"
    repair_rays(repaired,relief,5.3,16,2,True)
    art = out/"tide-sculpture.npz"
    repair_rays(relief,art,2.8,16,0,True)
    audit(art,out/"tide-audit")
    render_study(art,out/"tide-film",size,.11,movie,.31,"glass",signed=True,penumbra=.28,
                 tilt=(.75,.65))
    return art


def replay(out, movie, size, deterministic, production):
    recipe = json.loads((HERE/"replay.json").read_bytes())
    out.mkdir(parents=True, exist_ok=True)
    inputs = generate(recipe, out)
    start = fit(recipe, out)
    soft = out/"soft.npz"
    if deterministic:
        torch.use_deterministic_algorithms(True)
    optimize(start, soft, **recipe["optimization"])
    reinforced = out/"reinforced"
    radius = recipe["growth_radius"]
    reinforce(soft, reinforced, [radius])
    cleaned = out/"cleaned.npz"
    clean(reinforced/f"growth-{radius}.npz", cleaned, recipe["clean_loss"])
    chosen = out/"sculpture.npz"
    shorten(cleaned, chosen)
    audit(chosen, out/"audit")
    render_study(chosen, out/"film", size, .14, movie, .46, "kiln")
    reference_iou = recipe["reference_iou"]
    actual = json.loads(chosen.with_suffix(".json").read_bytes())
    wall = json.loads((out/"film/render.json").read_bytes())
    checked = [row for row in wall if row["wall_vs_voxel_iou"] is not None]
    record = dict(inputs=inputs, iou=actual["iou"], reference_iou=reference_iou,
                  delta_iou=(np.array(actual["iou"])-reference_iou).tolist(),
                  same_model_arrays={}, deterministic_cuda=deterministic)
    assert all(row["wall_vs_voxel_iou"] == 1 for row in checked)
    digest_arrays = lambda values: hashlib.sha256(values.tobytes()).hexdigest()
    with np.load(chosen) as arrays:
        record["same_model_arrays"] = {
            name:digest_arrays(arrays[name]) == reference
            for name,reference in recipe["reference_array_hashes"].items()
        }
    record["rendered_wall_matches_lattice"] = True
    record["sculpture_sha256"] = digest(chosen)
    if production:
        art = tide(chosen,out,movie,size)
        record["tide_model_sha256"] = digest(art)
        record["tide_film"] = "tide-film/layer-turns.mp4" if movie else "tide-film/three-shadows.png"
    (out/"replay-report.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--size", type=int, nargs=2, default=(1600,900))
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--tide", action="store_true")
    args = parser.parse_args()
    replay(args.out.resolve(), args.movie, tuple(args.size), args.deterministic,args.tide)
