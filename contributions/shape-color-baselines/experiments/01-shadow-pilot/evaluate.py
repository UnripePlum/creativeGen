"""Compare the two fixed volume methods and save the four-pair pilot artifacts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry import (
    carve,
    extract_mask,
    hull,
    largest_component,
    largest_hole,
    normalize_masks,
    project,
    retains_hole,
    screen_mask,
)


def read_target(raw, subject, seed, config_hash):
    png = raw / f"{subject}-{seed}.png"
    record = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
    if (record["config_sha256"] != config_hash
            or record["png_sha256"] != hashlib.sha256(png.read_bytes()).hexdigest()
            or record["seed"] != seed or record["subject"] != subject):
        raise ValueError(f"Source provenance mismatch for {png.name}")
    with Image.open(png) as image:
        return image.convert("RGB"), record


def score(shadow, target, hole):
    tp = int((shadow & target).sum())
    fp = int((shadow & ~target).sum())
    fn = int((~shadow & target).sum())
    return dict(tp=tp, fp=fp, fn=fn, iou=tp / (tp + fp + fn),
                recall=tp / (tp + fn), hole=retains_hole(shadow, hole) if hole is not None else None)


def mask_image(mask):
    return Image.fromarray(np.where(mask, 16, 255).astype(np.uint8))


def write_pair(run, pair, cfg):
    extracted, failures = [], []
    for subject, image in zip(("key", "bird"), pair["originals"]):
        try:
            extracted.append(extract_mask(image))
        except ValueError as exc:
            failures.append(f"{subject}: {exc}")
    if failures:
        raise ValueError(" | ".join(failures))
    (key, key_input), (bird, bird_input) = extracted
    source_hole = largest_hole(key)
    key, bird, height = normalize_masks(key, bird, cfg["grid_side"])
    solid = hull(key, bird)
    width = cfg["screen_width"]
    key, bird = screen_mask(key, width), screen_mask(bird, width)
    hole = largest_hole(key)
    if not solid.any():
        raise ValueError("No shared silhouette rows")
    baseline = largest_component(solid, 1)
    carved = carve(baseline, key, bird, cfg["design_offset_deg"], cfg["carve_dilation_px"])
    refined = largest_component(carved, 1)
    pair.update(targets=(key, bird), volumes={"B": baseline, "R": refined}, height=height,
                key_input=key_input, bird_input=bird_input,
                target_pixels={"key": int(key.sum()), "bird": int(bird.sum())},
                source_hole_area=int(source_hole.sum()) if source_hole is not None else 0,
                hole_area=int(hole.sum()) if hole is not None else 0,
                voxels={"hull": int(solid.sum()), "B": int(baseline.sum()),
                        "carved": int(carved.sum()), "R": int(refined.sum())})
    pair["status"] = "ok" if refined.any() else "empty_carving"
    pair_dir = run / "pairs" / f'pair-{pair["pair"]:02}'
    pair_dir.mkdir(parents=True, exist_ok=True)
    mask_image(key).save(pair_dir / "target-key.png")
    mask_image(bird).save(pair_dir / "target-bird.png")
    np.savez_compressed(pair_dir / "volumes.npz", B=baseline, R=refined)

    rows = []
    for center, subject, target in ((0, "key", key), (90, "bird", bird)):
        for delta in (0, *cfg["heldout_offsets_deg"]):
            angle = center + delta
            shadow_b = project(baseline, angle, width)
            shadow_r = project(refined, angle, width)
            assert not np.any(shadow_r & ~shadow_b), (pair["pair"], angle)
            for method, shadow in (("B", shadow_b), ("R", shadow_r)):
                row = score(shadow, target, hole if subject == "key" else None)
                rows.append(dict(pair=pair["pair"], method=method, subject=subject, angle=angle,
                                 offset=delta, **row,
                                 status="empty_carving" if method == "R" and not refined.any() else "ok"))
    pair["rows"] = rows
    lookup = {(r["method"], r["angle"]): r for r in rows}
    pair["scores"] = lookup
    for method in ("B", "R"):
        anchors = [lookup[method, angle] for angle in (0, 90)]
        offaxis = [r for r in rows if r["method"] == method and r["offset"]]
        pair[method] = dict(anchors=[r["iou"] for r in anchors], hole=anchors[0]["hole"],
                            worst_iou=min(r["iou"] for r in offaxis),
                            worst_angle=min(offaxis, key=lambda r: r["iou"])["angle"],
                            fp=sum(r["fp"] for r in offaxis), fn=sum(r["fn"] for r in offaxis))
    B, R = pair["B"], pair["R"]
    pair["gain"] = R["worst_iou"] - B["worst_iou"]
    pair["passed"] = bool(source_hole is not None and R["hole"] and min(R["anchors"]) >= cfg["min_endpoint_iou"]
                          and max(b - r for b, r in zip(B["anchors"], R["anchors"]))
                          <= cfg["max_endpoint_loss"] + 1e-12
                          and pair["gain"] >= cfg["min_worst_iou_gain"] - 1e-12)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def comparison(run, pairs, width):
    tile, start_x, row_height = 154, 26, 179
    canvas = Image.new("RGB", (start_x * 2 + 12 * tile, 118 + 4 * row_height), "#eef2f4")
    draw = ImageDraw.Draw(canvas)
    draw.text((start_x, 17), "A Quarter Turn | Pilot 01", font=font(30, True), fill="#172e38")
    draw.text((start_x, 60), "B: baseline visual hull    R: angle-constrained hull"
              "    |    Matched-angle panels at the worst held-out angle of each method",
              font=font(15), fill="#314e5a")
    titles = ("Original key", "Original bird", "B key 0°", "R key 0°", "B bird 90°", "R bird 90°",
              "At B worst / B", "At B worst / R", "At R worst / B", "At R worst / R",
              "Target at B worst", "Target at R worst")
    deltas = [p for p in pairs if "gain" in p]
    best = max(deltas, key=lambda p: p["gain"], default=None)
    worst = min(deltas, key=lambda p: p["gain"], default=None)
    for column, title in enumerate(titles):
        draw.text((start_x + column * tile, 96), title, font=font(13, True), fill="#172e38")
    for index, pair in enumerate(pairs):
        y = 118 + index * row_height
        header = f'Pair {pair["pair"]:02}   Key {pair["seeds"][0]} / bird {pair["seeds"][1]}'
        if "gain" in pair:
            header += f'   |   Worst IoU {pair["B"]["worst_iou"]:.4f} to {pair["R"]["worst_iou"]:.4f}'
            header += f' ({pair["gain"]:+.4f})   |   {"PASS" if pair["passed"] else "FAIL"}'
            if pair is best and pair["gain"] > 0:
                header += "   |   Largest gain"
            if pair is worst and pair["gain"] < 0:
                header += "   |   Largest loss"
        else:
            header += f'   |   {pair["status"]} {pair.get("error", "")}'
        draw.text((start_x, y), header, font=font(16, True), fill="#005765")
        tiles = [(im, "") for im in pair["originals"]]
        if "scores" in pair:
            scores = pair["scores"]
            angles = [0, 90, pair["B"]["worst_angle"], pair["R"]["worst_angle"]]
            for angle in angles:
                for method in ("B", "R"):
                    shadow = project(pair["volumes"][method], angle, width)
                    tiles.append((mask_image(shadow), f'{angle}°   IoU {scores[method, angle]["iou"]:.3f}'))
            targets = dict(zip(("key", "bird"), pair["targets"]))
            for angle in angles[2:]:
                target = targets[scores["B", angle]["subject"]]
                tiles.append((mask_image(target), f"{angle}° reference"))
        for i, (im, caption) in enumerate(tiles):
            x = start_x + i * tile
            draw.rectangle((x, y + 23, x + 142, y + 145), fill="white")
            if im is not None:
                panel = im.copy().convert("RGB")
                panel.thumbnail((140, 121), Image.Resampling.NEAREST if i >= 2 else Image.Resampling.LANCZOS)
                canvas.paste(panel, (x + (143 - panel.width) // 2, y + 23 + (123 - panel.height) // 2))
            else:
                draw.text((x + 27, y + 76), "Unavailable", font=font(13), fill="#697d84")
            draw.text((x, y + 148), caption, font=font(13), fill="#314e5a")
    canvas.save(run / "comparison.png")


def write_gif(run, pair, method, width):
    frames = []
    for angle in range(0, 91, 2):
        shadow = mask_image(project(pair["volumes"][method], angle, width))
        frame = Image.new("RGB", (width * 2, shadow.height * 2 + 30), "white")
        frame.paste(shadow.resize((width * 2, shadow.height * 2), Image.Resampling.NEAREST), (0, 30))
        ImageDraw.Draw(frame).text((10, 6), f'Pair {pair["pair"]:02} | {method} | {angle}°',
                                  font=font(14, True), fill="#172e38")
        frames.append(frame)
    frames[0].save(run / "turn.gif", save_all=True, append_images=frames[1:],
                   duration=[850] + [60] * (len(frames) - 2) + [850], loop=0)


def evaluate(config, run, diagnostic_pair=None):
    config_bytes = config.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    cfg = json.loads(config_bytes)
    run.mkdir(parents=True, exist_ok=True)
    run = run.resolve()
    previous = (run / "previous" / uuid4().hex).resolve()
    if not previous.is_relative_to(run):
        raise ValueError("Derived-output archive must be within the run directory")
    # Preserve earlier derived outputs before a rerun can supersede them.
    for artifact in ("pairs", "metrics.csv", "comparison.png", "turn.gif", "summary.json"):
        source = run / artifact
        if source.exists():
            previous.mkdir(parents=True, exist_ok=True)
            source.rename(previous / artifact)
    pairs = []
    subjects = ("key", "bird")
    for index, seeds in enumerate(zip(*(cfg["seeds"][s] for s in subjects), strict=True), 1):
        pair = {"pair": index, "seeds": seeds, "originals": [], "records": [], "status": "pending", "passed": False}
        failures = []
        for subject, seed in zip(subjects, seeds):
            try:
                image, record = read_target(run / "raw", subject, seed, config_hash)
                pair["originals"].append(image)
                pair["records"].append(record)
            except (OSError, ValueError, KeyError) as exc:
                failures.append(f"{subject}-{seed}: {exc}")
                pair["originals"].append(None)
        if failures:
            pair.update(status="source_unavailable", error=" | ".join(failures))
        else:
            try:
                write_pair(run, pair, cfg)
            except ValueError as exc:
                pair.update(status="invalid_input", error=str(exc))
        pairs.append(pair)

    fields = ("pair", "method", "subject", "angle", "offset", "tp", "fp", "fn",
              "iou", "recall", "hole", "status", "error")
    with (run / "metrics.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        for pair in pairs:
            writer.writerows(pair.get("rows", [{"pair": pair["pair"], "status": pair["status"],
                                                "error": pair.get("error")}]))
    comparison(run, pairs, cfg["screen_width"])
    passing = [p for p in pairs if p["passed"]]
    eligible = [p for p in pairs if "B" in p and min(p["B"]["anchors"]) >= cfg["min_endpoint_iou"]]
    method = "R" if passing else "B"
    representative = max(passing or eligible, key=lambda p: (p[method]["worst_iou"], -p["pair"]), default=None)
    selection = "gate" if passing else "baseline_anchor_iou"
    if diagnostic_pair is not None and not passing:
        representative = next(p for p in pairs if p["pair"] == diagnostic_pair and "B" in p)
        selection = "visual_baseline_diagnostic"
    if representative is not None:
        write_gif(run, representative, method, cfg["screen_width"])
    excluded = {"originals", "volumes", "targets", "rows", "scores"}
    summary = dict(config_sha256=config_hash, passes=len(passing), evaluated=sum("B" in p for p in pairs),
                   representative=(dict(pair=representative["pair"], method=method, selection=selection)
                                   if representative is not None else None),
                   pairs=[{k: v for k, v in p.items() if k not in excluded} for p in pairs])
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f'{summary["evaluated"]}/4 pairs evaluated, {summary["passes"]}/4 gates passed.'
          f' Representative: {summary["representative"]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--diagnostic-pair", type=int, choices=range(1, 5),
                        help="Save a visually recognizable baseline example when no pair passes.")
    args = parser.parse_args()
    if args.self_test:
        from geometry_checks import run
        run()
    elif args.config and args.run:
        evaluate(args.config, args.run, args.diagnostic_pair)
    else:
        parser.error("use --self-test or supply --config and --run")
