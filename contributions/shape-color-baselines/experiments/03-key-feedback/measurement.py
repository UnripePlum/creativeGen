"""E03 fixed-screen inputs, cubical meshes and paired decision rules."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = ROOT / "experiments/01-shadow-pilot"
MATCHING = ROOT / "experiments/02-shadow-matching"
sys.path[:0] = [str(PILOT), str(MATCHING)]
from evaluate import score
from geometry import extract_mask, hull, largest_component, largest_hole
from voxel_mesh import export_obj, read_obj, wall_shadow


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_spec():
    cfg = json.loads((HERE / "experiment.json").read_bytes())
    folder = ROOT / cfg["source"]
    for name, expected in cfg["source_sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"E02 input mismatch: {name}")
    pilot_path = ROOT / cfg["pilot_config"]
    if digest(pilot_path) != cfg["pilot_sha256"]:
        raise ValueError("E01 config mismatch")
    return cfg, json.loads(pilot_path.read_bytes()), folder


def conditioning(occupancy):
    # White square padding, 32 rows above and below the native wall.
    gray = np.rint(255 * (1 - occupancy.astype(float))).astype(np.uint8)
    square = np.pad(gray, ((32, 32), (0, 0)), constant_values=255)
    return Image.fromarray(square).resize((1024, 1024), Image.Resampling.NEAREST).convert("RGB")


def decode_key(image):
    if image.size != (1024, 1024):
        raise ValueError(f"Unexpected image size {image.size}")
    ink = np.asarray(image.convert("L")) < 128
    binary = Image.fromarray(np.where(ink, 0, 255).astype(np.uint8))
    grid, _ = extract_mask(binary.resize((193, 193), Image.Resampling.BOX))
    core = grid[32:161, 32:161]
    if core.sum() != grid.sum():
        raise ValueError("Main component leaves fixed sculpture grid")
    return core


def references(folder):
    key, bird = (np.asarray(Image.open(folder / f"target-{subject}.png").convert("L")) < 128
                 for subject in ("key", "bird"))
    vertices, faces = read_obj(folder / "baseline.obj")
    design = [wall_shadow(vertices, faces, a, *key.shape) for a in (-6, 6)]
    inputs = {"control": conditioning(key), "feedback": conditioning(np.mean(design, axis=0))}
    assert np.array_equal(decode_key(inputs["control"]), key[:, 32:161])
    assert np.array_equal(decode_key(inputs["feedback"]), (design[0] & design[1])[:, 32:161])
    return key, bird, inputs


def build_mesh(edited, bird, path):
    volume = largest_component(hull(edited, bird[:, 32:161]), 1)
    if not volume.any():
        raise ValueError("Empty sculpture")
    export_obj(volume, path)
    return volume


def measure_mesh(path, edited, key, bird, pilot):
    vertices, faces = read_obj(path)
    hole = largest_hole(key)
    assert hole is not None
    edited_wall = np.pad(edited, ((0, 0), (32, 32)))
    rows = []
    for name, center, target in (("key", 0, key), ("bird", 90, bird)):
        for offset in (0, *pilot["heldout_offsets_deg"]):
            angle = center + offset
            shadow = wall_shadow(vertices, faces, angle, *target.shape)
            row = dict(subject=name, angle=angle, offset=offset,
                       **score(shadow, target, hole if name == "key" else None))
            row["edited_key_iou"] = score(shadow, edited_wall, None)["iou"] if name == "key" else None
            rows.append(row)
    by_angle = {r["angle"]: r for r in rows}
    values = dict(key_anchor=by_angle[0]["iou"], bird_anchor=by_angle[90]["iou"],
                  key_hole=by_angle[0]["hole"], edit_original_iou=score(edited_wall, key, None)["iou"])
    for name in ("key", "bird"):
        off = [r for r in rows if r["subject"] == name and r["offset"]]
        worst = min(off, key=lambda r: r["iou"])
        values[f"{name}_min"] = worst["iou"]
        values[f"{name}_worst_angle"] = worst["angle"]
    return values, rows


def baseline(folder, key, bird, pilot):
    values, rows = measure_mesh(folder / "baseline.obj", key[:, 32:161], key, bird, pilot)
    with (folder / "mesh-angles.csv").open(encoding="utf-8") as stream:
        known = {int(r["angle"]): r for r in csv.DictReader(stream)}
    assert len(rows) == len(known) == 10
    for row in rows:
        old = known[row["angle"]]
        assert all(row[k] == int(old[k]) for k in ("tp", "fp", "fn"))
        if row["subject"] == "key":
            assert row["hole"] == (old["hole"] == "True")
    return values, rows


def eligible(row, base, cfg):
    return bool(row.get("key_hole") and
                row["key_anchor"] >= base["key_anchor"] - cfg["max_key_anchor_loss"] and
                row["bird_anchor"] >= cfg["min_bird_anchor_iou"] and
                row["bird_min"] >= base["bird_min"] - cfg["max_bird_neighborhood_loss"])


def decision(samples, base, cfg):
    pairs = []
    for seed in cfg["edit_seeds"]:
        c, t = (samples[seed, arm] for arm in ("control", "feedback"))
        delta = t["key_min"] - c["key_min"] if "key_min" in c and "key_min" in t else None
        absolute = t["key_min"] - base["key_min"] if "key_min" in t else None
        both = eligible(c, base, cfg) and eligible(t, base, cfg)
        win = both and delta >= cfg["min_key_gain"] and absolute >= cfg["min_key_gain"]
        candidate = win and t["key_anchor"] >= cfg["production_key_anchor_iou"]
        pairs.append(dict(seed=seed, both_eligible=both, delta=delta, gain_over_e02=absolute,
                          paired_win=win, production_candidate=candidate))
    counts = {arm: sum(eligible(samples[s, arm], base, cfg) for s in cfg["edit_seeds"])
              for arm in ("control", "feedback")}
    enough = sum(p["paired_win"] for p in pairs) >= cfg["min_paired_wins"]
    signal = enough and counts["feedback"] >= counts["control"]
    candidates = [p for p in pairs if p["production_candidate"]]
    # Prefer repeatable paired effect; ties favor the smaller seed.
    pick = max(candidates, key=lambda p: (p["delta"], -p["seed"]))["seed"] if candidates else None
    return dict(eligible_counts=counts, paired_wins=sum(p["paired_win"] for p in pairs),
                method_signal=signal, review_candidate_seed=pick,
                action="blind_review" if signal and pick is not None else "astra_review"), pairs
