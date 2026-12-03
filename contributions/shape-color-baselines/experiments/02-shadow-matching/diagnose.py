"""Exhaustive cross-matching of the saved SDXL images, followed by mesh checks."""

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from preview import comparison, mesh_turn
from voxel_mesh import export_obj, read_obj, wall_shadow

PROJECT = Path(__file__).resolve().parents[2]
PILOT = PROJECT / "experiments" / "01-shadow-pilot"
sys.path.insert(0, str(PILOT))

from evaluate import mask_image, read_target, score
from geometry import (
    carve, extract_mask, hull, largest_component, largest_hole,
    normalize_masks, project, screen_mask,
)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        out.writerows(rows)


def load_sources():
    items = {"key": [], "bird": []}
    for name, run, config_name in (("fixed", "e01", "pilot.json"),
                                   ("retry", "e01-prompt-retry", "prompt-retry.json")):
        data = (PILOT / config_name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        config = json.loads(data)
        for subject, seeds in config["seeds"].items():
            for seed in seeds:
                raw = PROJECT / "runs" / run / "raw"
                image, metadata = read_target(raw, subject, seed, digest)
                source = {"id": f"{name}-{seed}", "pool": name, "subject": subject, "seed": seed,
                          "png": (raw / f"{subject}-{seed}.png").relative_to(PROJECT).as_posix(),
                          "sha256": metadata["png_sha256"], "image": image}
                try:
                    source["mask"], detail = extract_mask(image)
                    source.update(detail, status="accepted")
                except ValueError as exc:
                    source.update(status="rejected", reason=str(exc))
                items[subject].append(source)
    return items


def measure(shadows, key, bird, hole, cfg):
    rows = []
    for center, subject, target in ((0, "key", key), (90, "bird", bird)):
        for offset in (0, *cfg["heldout_offsets_deg"]):
            theta = center + offset
            rows.append(dict(angle=theta, subject=subject, offset=offset,
                             **score(shadows(theta), target, hole if subject == "key" else None)))
    return rows


def metrics(rows):
    a0, a90 = (next(r for r in rows if r["angle"] == a) for a in (0, 90))
    off = [r for r in rows if r["offset"]]
    worst = min(off, key=lambda r: r["iou"])
    return dict(iou_0=a0["iou"], iou_90=a90["iou"], hole_0=bool(a0["hole"]),
                offaxis_min=worst["iou"], offaxis_angle=worst["angle"],
                offaxis_fp=sum(r["fp"] for r in off), offaxis_fn=sum(r["fn"] for r in off))


def gate(metrics_b, metrics_r, cfg):
    avg_gain = metrics_r["offaxis_min"] - metrics_b["offaxis_min"]
    anchors = ("iou_0", "iou_90")
    return (metrics_r["hole_0"] and all(metrics_r[k] >= cfg["min_endpoint_iou"] for k in anchors)
            and all(metrics_b[k] - metrics_r[k] <= cfg["max_endpoint_loss"] + 1e-12 for k in anchors)
            and avg_gain >= cfg["min_worst_iou_gain"] - 1e-12)


def evaluate_pair(key, bird, cfg, row):
    k, b, height = normalize_masks(key["mask"], bird["mask"], cfg["grid_side"])
    if not (k.any() and b.any()):
        raise ValueError("A normalized silhouette is empty")
    full = hull(k, b)
    if not full.any():
        raise ValueError("Silhouettes share no occupied rows")
    base = largest_component(full, 1)
    width = cfg["screen_width"]
    k, b = screen_mask(k, width), screen_mask(b, width)
    hole = largest_hole(k)
    cut = largest_component(carve(base, k, b, cfg["design_offset_deg"], cfg["carve_dilation_px"]), 1)
    assert not np.any(cut & ~base)
    measurements = {
        method: measure(lambda theta: project(volume, theta, width), k, b, hole, cfg)
        for method, volume in (("B", base), ("R", cut))
    }
    a, z = (metrics(measurements[m]) for m in ("B", "R"))
    baseline_ok = (min(a["iou_0"], a["iou_90"]) >= cfg["min_endpoint_iou"]
                   and a["hole_0"] and largest_hole(key["mask"]) is not None)
    row.update(status="evaluated", height=height, voxels_hull=int(full.sum()),
               voxels_B=int(base.sum()), voxels_R=int(cut.sum()), retained_fraction=float(base.sum() / full.sum()),
               normalized_hole_pixels=int(hole.sum()) if hole is not None else 0, baseline_gate=baseline_ok,
               robustness_gate=baseline_ok and gate(a, z, cfg), worst_gain=z["offaxis_min"] - a["offaxis_min"])
    for method, values in (("B", a), ("R", z)):
        row.update({f"{method}_{key}": value for key, value in values.items()})
    detail = [dict(pair=row["pair"], method=method, **point)
              for method, points in measurements.items() for point in points]
    return detail, (k, b, hole, base, cut)


def archive_candidate(run, row, key, bird, geometry, cfg):
    destination = run / row["pair"]
    destination.mkdir()
    k, b, hole, base, cut = geometry
    width = cfg["screen_width"]
    mask_image(k).save(destination / "target-key.png")
    mask_image(b).save(destination / "target-bird.png")
    np.savez_compressed(destination / "volumes.npz", B=base, R=cut)
    export_obj(base, destination / "baseline.obj")
    vertices, faces = read_obj(destination / "baseline.obj")
    mesh_at = lambda theta: wall_shadow(vertices, faces, theta, len(k), width)
    for angle in (0, 90):
        np.testing.assert_array_equal(mesh_at(angle), project(base, angle, width))
    mesh_rows = measure(mesh_at, k, b, hole, cfg)
    write_csv(destination / "mesh-angles.csv", mesh_rows)
    theta = row["B_offaxis_angle"]
    hole_detail = project(base, 0, width).copy()
    a, c = np.nonzero(hole)
    a0, c0 = max(0, round(a.mean()) - 12), max(0, round(c.mean()) - 18)
    hole_detail = hole_detail[a0:a0 + 24, c0:c0 + 36]
    data = {"label": f'{row["key"]}  +  {row["bird"]}',
            "sources": (key["image"], bird["image"]),
            "panels": ((mesh_at(0), f'IoU {row["B_iou_0"]:.4f}'),
                       (mesh_at(90), f'IoU {row["B_iou_90"]:.4f}'),
                       (project(base, theta, width), f'{theta:+}°  IoU {row["B_offaxis_min"]:.4f}'),
                       (project(cut, theta, width), f'{theta:+}°  same angle'),
                       (hole_detail, "Enclosed opening / crop"))}
    a = metrics(measure(lambda angle: project(base, angle, width), k, b, hole, cfg))
    sweep = []
    for radius in (1, 2, 3, 4):
        volume = largest_component(carve(base, k, b, cfg["design_offset_deg"], radius), 1)
        values = metrics(measure(lambda angle: project(volume, angle, width), k, b, hole, cfg))
        sweep.append(dict(pair=row["pair"], radius=radius, **values,
                          delta=values["offaxis_min"] - a["offaxis_min"],
                          passes=gate(a, values, cfg)))
    return data, sweep, (vertices, faces), metrics(mesh_rows)


def run_diagnostic(out):
    cfg = json.loads((PILOT / "pilot.json").read_bytes())
    pool = load_sources()
    out.mkdir(parents=True, exist_ok=False)
    sources = [s for values in pool.values() for s in values]
    write_csv(out / "sources.csv", [{k: v for k, v in s.items() if k not in ("image", "mask")} for s in sources])
    pairs, details, candidates = [], [], []
    for key, bird in product(pool["key"], pool["bird"]):
        pair_id = f'key-{key["id"]}_bird-{bird["id"]}'
        row = dict(pair=pair_id, key=key["id"], bird=bird["id"],
                   provenance=key["pool"] if key["pool"] == bird["pool"] else "mixed")
        pairs.append(row)
        if any(s["status"] != "accepted" for s in (key, bird)):
            row.update(status="source_rejected", reason=" | ".join(
                f'{s["subject"]}: {s["reason"]}' for s in (key, bird) if s["status"] != "accepted"))
            continue
        try:
            rows, geometry = evaluate_pair(key, bird, cfg, row)
        except ValueError as exc:
            row.update(status="pair_rejected", reason=str(exc))
            continue
        details.extend(rows)
        if row["baseline_gate"]:
            candidates.append((row, key, bird, geometry))
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "angles.csv", details)
    candidates.sort(key=lambda c: (c[0]["provenance"] != "fixed",
                                    -min(c[0]["B_iou_0"], c[0]["B_iou_90"]), c[0]["pair"]))
    boards, radius_rows = [], []
    for rank, (row, key, bird, geometry) in enumerate(candidates):
        board, sweep, mesh, shadow = archive_candidate(out, row, key, bird, geometry, cfg)
        row["mesh"] = shadow
        boards.append(board)
        radius_rows.extend(sweep)
        if rank == 0:
            mesh_turn(*mesh, out / "mesh-turn.gif", cfg["grid_side"], cfg["screen_width"])
    if boards:
        comparison(boards, out / "comparison.png")
        write_csv(out / "radius-sensitivity.csv", radius_rows)
    result = dict(existing_images=len(sources), new_generation_calls=0, attempted=len(pairs),
                  evaluated=sum(r["status"] == "evaluated" for r in pairs),
                  accepted_sources={kind: sum(s["status"] == "accepted" for s in items)
                                    for kind, items in pool.items()},
                  baseline_passes=len(candidates), robustness_passes=sum(r.get("robustness_gate", False) for r in pairs),
                  fixed_evaluated=sum(r["status"] == "evaluated" and r["provenance"] == "fixed" for r in pairs),
                  fixed_passes=sum(c[0]["provenance"] == "fixed" for c in candidates),
                  representative=candidates[0][0]["pair"] if candidates else None,
                  candidates=[c[0] for c in candidates])
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f'{result["evaluated"]}/{result["attempted"]} evaluated. '
          f'{result["baseline_passes"]} baseline passes, {result["robustness_passes"]} robustness passes.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_diagnostic(args.out)
