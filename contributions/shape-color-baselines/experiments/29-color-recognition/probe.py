"""Measure color decodability in a cached ImageNet Inception model."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


PROJECT = Path(__file__).resolve().parents[2]
CHECKPOINT = PROJECT.parent / "FastGen-Challenge-main/inception-2015-12-05.pt"
SOURCE = PROJECT / "runs/e27-crossed-shadows"
LABELS = ("gray", "red", "blue")
WINDOWS = (25, 49, 81, 121, 181, 261, 399)
STAGES = ("conv", "pool1", "mixed_2", "mixed_5", "mixed_8", "mixed_10")
SIZE = 299


def make_tiles(n_per_label, seed):
    rng = np.random.default_rng(seed)
    samples, labels = [], []
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.float32) - SIZE // 2
    for label in range(len(LABELS)):
        for _ in range(n_per_label):
            angle = rng.uniform(-.31, .31)
            c, s = np.cos(angle), np.sin(angle)
            shape = np.maximum(abs(c*x + s*y), abs(c*y - s*x))
            half = rng.choice((9., 17., 28., 35., 44., 55., 70.)) + rng.uniform(-1, 1)
            hue = rng.normal(0, 2.8, size=3)
            if label == 1:
                hue += rng.uniform(24, 71) * np.array([1., -.31, -.4])
            elif label == 2:
                hue += rng.uniform(27, 74) * np.array([-.43, -.19, 1.])
            center = rng.uniform(77, 175) + hue
            bg = rng.uniform(76, 198, 3)
            if rng.random() < .55:
                spacing = rng.uniform(31, 82)
                checker = ((np.floor((x + rng.uniform(0, spacing))/spacing)
                            + np.floor((y + rng.uniform(0, spacing))/spacing)) % 2)[...,None]
                bg = bg + checker * rng.uniform(-57, 57, 3)
            blend = np.clip((half - shape) / 1.9, 0, 1)[..., None]
            noise = rng.normal(0, 1.5, size=(SIZE, SIZE)).astype(np.float32)
            shading = .03 * x + .018 * y + noise
            rgb = bg + shading[..., None] + blend * (center - bg)
            samples.append(np.rint(rgb).clip(0, 255).astype(np.uint8))
            labels.append(label)
    return np.stack(samples), np.array(labels)


def centered_inputs():
    info = json.loads((SOURCE / "metrics.json").read_text(encoding="utf-8"))
    out = []
    half = WINDOWS[-1] // 2
    for filename in ("crossed.png", "neutral.png"):
        rgb = np.asarray(Image.open(SOURCE / filename).convert("RGB"))
        for x, y in info["sample_centers"]:
            crop = rgb[y-half:y+half+1, x-half:x+half+1].copy()
            assert crop.shape == (2*half+1, 2*half+1, 3)
            if filename == "crossed.png":
                # Remove the viewer-facing A/B glyph with the identical flat tile color.
                crop[half-36:half-16, half-9:half+10] = info["sample_srgb"]
            steps = WINDOWS if filename == "crossed.png" else (25, WINDOWS[-1])
            for window in steps:
                exposed = np.full_like(crop, 145)
                r = window // 2
                section = np.s_[half-r:half+r+1, half-r:half+r+1]
                exposed[section] = crop[section]
                out.append(np.asarray(Image.fromarray(exposed).resize((SIZE,SIZE),Image.Resampling.BILINEAR)))
    assert np.array_equal(out[0], out[len(WINDOWS)])
    return np.stack(out)


@torch.inference_mode()
def features(net, images, device):
    out = {name: [] for name in STAGES}
    for start in range(0,len(images),16):
        batch = torch.from_numpy(images[start:start+16]).to(device)
        batch = (batch.permute(0,3,1,2).float()-128)/128
        for name, layer in net.layers.named_children():
            batch = layer(batch)
            if name in out:
                y,x = batch.shape[-2:]
                # Central feature readout. The spatial context grows with depth.
                sample = batch[:,:,y//2-1:y//2+2,x//2-1:x//2+2].mean((2,3))
                out[name].append(sample.cpu().numpy())
            if name == STAGES[-1]:
                break
    return {name: np.concatenate(pieces) for name, pieces in out.items()}


def classify(train, labels, query):
    mean, scale = train.mean(axis=0), np.maximum(train.std(axis=0), .025)
    x = (train-mean)/scale
    query = (query-mean)/scale
    target = np.eye(len(LABELS))[labels] - 1/len(LABELS)
    # Fit a separate ridge color probe at each depth, using only authored clean swatches.
    gram = x @ x.T
    dual = np.linalg.solve(gram + 12*np.eye(len(x)), target)
    return query @ (x.T @ dual)


def report(out):
    out.mkdir(parents=True,exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with CHECKPOINT.open("rb") as handle:
        net = torch.jit.load(handle, map_location=device).eval()
    train, ytrain = make_tiles(120, 541)
    held, yheld = make_tiles(40, 971)
    samples = centered_inputs()
    tf = features(net,train,device)
    all_features = features(net,np.concatenate((held,samples)),device)
    log = {}
    for name in STAGES:
        score = classify(tf[name],ytrain,all_features[name])
        accuracy = np.mean(score[:len(held)].argmax(axis=1)==yheld)
        decisions = score[len(held):]
        n = len(WINDOWS)
        predicted = [LABELS[i] for i in decisions.argmax(axis=1)]
        log[name] = dict(
            held_out_clean_accuracy=round(float(accuracy),4),
            context_A=predicted[:n],
            context_B=predicted[n:2*n],
            neutral_A=predicted[2*n:2*n+2],
            neutral_B=predicted[2*n+2:],
            scores=decisions.round(4).tolist(),
        )
        print(name, log[name]["held_out_clean_accuracy"], predicted[:n], predicted[n:2*n], predicted[2*n:],flush=True)
    manifest=dict(network=CHECKPOINT.name,probe="ridge on central 3x3 spatial features",class_order=LABELS,
                  windows=WINDOWS,train_per_label=120,test_per_label=40,results=log)
    (out/"metrics.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    for i, label in enumerate("AB"):
        sheet = Image.new("RGB", (7 * 62 - 3, 59), "#555655")
        for j, image in enumerate(samples[i*len(WINDOWS):(i+1)*len(WINDOWS)]):
            sheet.paste(Image.fromarray(image).resize((59,59)), (j * 62, 0))
        sheet.save(out / f"reveal-{label}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    report(parser.parse_args().out)
