"""Compare the generated contexts and verify the composited source pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def pair(images):
    width, height = images[0].size
    result = Image.new("RGB", (width * 2 + 12, height), (35, 35, 35))
    for index, image in enumerate(images):
        result.paste(image, (index * (width + 12), 0))
    return result


def mean(rgb, mask):
    return rgb[mask].mean(axis=0).round(2).tolist()


def package(out, names):
    original = pixels(out / "source.png")
    subject = np.asarray(Image.open(out / "subject-mask.png")) != 0
    experiments = {}
    for path in sorted(out.glob("*-raw.png")):
        name = path.stem.removesuffix("-raw")
        rendered = pixels(out / f"{name}.png")
        changed = rendered.astype(np.int16) - original
        raw_diff = pixels(path).astype(np.int16) - original
        assert np.array_equal(rendered[subject], original[subject])
        assert np.any(changed[~subject])
        experiments[name] = {
            "subject_rgb_max_difference": int(np.abs(changed[subject]).max()),
            "raw_sdxl_subject_rgb_max_difference": int(np.abs(raw_diff[subject]).max()),
            "changed_context_pixels": int(np.any(changed[~subject], axis=1).sum()),
            "context_mean_rgb": mean(rendered, ~subject),
        }
    images = [Image.fromarray(pixels(out / f"{name}.png")) for name in names]
    pair(images).save(out / "comparison.png")
    isolated = []
    for image in images:
        cover = np.full_like(original, 134)
        cover[subject] = np.asarray(image)[subject]
        isolated.append(Image.fromarray(cover))
    pair(isolated).save(out / "surroundings-hidden.png")

    sample = original[280:360, 344:424]
    assert subject[280:360, 344:424].all()
    result = {
        "chosen": names,
        "protected_pixels": int(subject.sum()),
        "subject_mean_rgb": mean(original, subject),
        "central_patch_xyxy": [344, 280, 424, 360],
        "central_patch_mean_rgb": sample.mean(axis=(0, 1)).round(2).tolist(),
        "edits": experiments,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs=2)
    args = parser.parse_args()
    package(args.out, args.names)
