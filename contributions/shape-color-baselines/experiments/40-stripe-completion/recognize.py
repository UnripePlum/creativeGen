"""Score portrait and stripe descriptions for fixed-canvas and isolated views."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
WIDTHS = (40, 60, 80, 100, 140, 224, 320, 480)
BACKGROUND = "#111215"
CAPTIONS = {
    "mona-lisa": (
        "the Mona Lisa",
        "a painting of the Mona Lisa",
        "Leonardo da Vinci's Mona Lisa portrait",
        "an image of the Mona Lisa",
    ),
    "portrait": (
        "a portrait of a woman",
        "a painted portrait of a woman",
        "a woman's face and upper body",
        "an oil painting of a woman with folded hands",
    ),
    "rgb-lines": (
        "a pattern of thin vertical colored lines on black",
        "parallel red, green and white lines on a black background",
        "an abstract image of glowing vertical stripes",
        "an image of multicolored vertical signal traces",
    ),
    "display": (
        "a digital screen with a vertical line glitch",
        "a broken screen displaying colored stripe artifacts",
        "an image of a vertical colored display glitch",
        "a photograph of a monitor with vertical lines",
    ),
}


def read(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def place(image, size):
    canvas = Image.new("RGB", size, BACKGROUND)
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def view(image, width, mode):
    view = image.resize((width, round(width * image.height / image.width)), Image.Resampling.LANCZOS)
    presented = place(view, (960, 768)) if mode == "canvas" else view
    return place(ImageOps.contain(presented, (224, 224), Image.Resampling.LANCZOS), (224, 224))


@torch.inference_mode()
def main(source, anchor, completed, output, cache):
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = dict(revision=REVISION, cache_dir=cache, local_files_only=True)
    model = CLIPModel.from_pretrained(MODEL, **options).to(device).eval()
    tokenize = CLIPTokenizerFast.from_pretrained(MODEL, **options)
    preprocess = CLIPImageProcessor.from_pretrained(MODEL, **options)
    examples = [(label, sentence) for label, sentences in CAPTIONS.items() for sentence in sentences]
    tokens = tokenize([caption for _, caption in examples], padding=True, return_tensors="pt").to(device)
    text = F.normalize(model.get_text_features(**tokens), dim=-1)

    stripes = read(source)
    jobs = [("stripes", width, mode, view(stripes, width, mode))
            for mode in ("canvas", "isolated") for width in WIDTHS]
    for name, path in (("clean-portrait", anchor), ("sdxl-completion", completed)):
        image = read(path)
        jobs.extend((name, width, mode, view(image, width, mode))
                    for mode in ("canvas", "isolated") for width in (80, 480))
    inputs = preprocess(images=[item[-1] for item in jobs], do_resize=False, do_center_crop=False,
                        return_tensors="pt").to(device)
    pixels = F.normalize(model.get_image_features(**inputs), dim=-1)
    similarity = (pixels @ text.T).cpu()
    records = []
    for (name, width, mode, _), values in zip(jobs, similarity, strict=True):
        scores = {label: float(values[[i for i, pair in enumerate(examples) if pair[0] == label]].mean())
                  for label in CAPTIONS}
        first = max(scores, key=scores.get)
        top_description = examples[int(values.argmax())][1]
        records.append(dict(image=name, width=width, view=mode, top_group=first, top_caption=top_description,
                            group_cosine=scores, caption_cosine=values.tolist()))
        print(name, mode, width, first, " ".join(f"{k}={v:.3f}" for k, v in scores.items()), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(
        name=MODEL, revision=model.config._commit_hash or REVISION,
        source=str(source), anchor=str(anchor), completed=str(completed),
        input_pixels=[224, 224], labels=CAPTIONS, scores=records,
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("completed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".venv/huggingface/hub"))
    args = parser.parse_args()
    main(args.source, args.anchor, args.completed, args.output, args.cache)
