"""Find staggered gestures that stay close to their resting wall contour."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from adaptive_motion import TILT, secondary_fraction
from reef_gestures import SUBJECTS, cue_regions, panel
from reef_phase_motion import COUNTS, evaluate, evaluate_images, layer_sampler, make_motion
from render import load_model, transform
from search import layer_mask, rotate


def contour_measure(reference, subject):
    cue, anchor = cue_regions(reference, subject)
    height = np.ptp(np.nonzero(reference)[0]) + 1
    tolerance = max(2, round(.035 * height))
    far = ndimage.distance_transform_edt(~reference) > tolerance
    outside = np.packbits(far.ravel())
    retained = np.packbits(anchor.ravel())
    return outside, retained, tolerance, cue


def measure(library, compact, angles, limits):
    packed, still, regions, zero = compact
    outside, retained, _, _ = limits
    masks = evaluate_images(library, angles)
    encoded = np.packbits(masks.reshape(len(masks), -1), axis=1)
    scores = evaluate(packed, angles, still, regions, zero)
    area = COUNTS[still].sum()
    scores['far_outside_peak'] = float(COUNTS[encoded & outside].sum(axis=1).max() / area)
    scores['added_area_peak'] = float(COUNTS[encoded & ~still].sum(axis=1).max() / area)
    scores['anchor_loss_peak'] = float(COUNTS[~encoded & retained].sum(axis=1).max() / COUNTS[retained].sum())
    return scores, masks


def find_motion(library, compact, reference, initial, subject):
    count = len(initial)
    time = np.arange(1, count + 1) / count
    limits = contour_measure(reference, subject)
    baseline, control = measure(library, compact, initial, limits)
    peak = initial[np.argmax(np.abs(initial), axis=0), np.arange(3)]
    ascending = tuple(np.argsort(np.argmax(np.abs(initial) > .001, axis=0)))
    rng = np.random.default_rng(240 + SUBJECTS.index(subject))

    def rank(scores):
        influence = min(scores['independent_slab_change'])
        movement = scores['mean_movement']
        target = .73 * baseline['mean_movement']
        return (
            -4.2 * scores['far_outside_peak']
            -.42 * scores['added_area_peak']
            -.55 * scores['anchor_loss_peak']
            -.65 * scores['p95_frame_change']
            -2.4 * max(0., .025 - influence)
            -1.6 * max(0., target - movement)
            +.58 * min(movement, 1.14 * target)
        )

    candidates = [initial * gain for gain in (.45, .55, .65, .75, .85, .95)]
    for _ in range(280):
        order = ascending if rng.random() < .65 else tuple(rng.permutation(3))
        signs = np.where(rng.random(3) < .18, -1., 1.)
        amps = np.clip(peak * signs, -13., 13.)
        angles, _ = make_motion(time, amps, rng.uniform(.39, .99, 3), order,
                                float(rng.choice((.135, .20, .28))), float(rng.uniform(0., .62)),
                                int(rng.integers(3)))
        candidates.append(angles)

    ranked = []
    for angles in candidates:
        scores, masks = measure(library, compact, angles, limits)
        if scores['far_outside_peak'] < baseline['far_outside_peak']:
            ranked.append((rank(scores), angles, scores, masks))

    if not ranked:
        raise RuntimeError(f'{subject}: no candidate reduced far contour protrusions')
    ranked.sort(key=lambda row: row[0], reverse=True)
    finalists = []
    for merit, angles, scores, masks in ranked[:16]:
        detached = max(secondary_fraction(mask) for mask in masks)
        scores['detached_peak'] = float(detached)
        finalists.append((merit - 1.5 * detached, angles, scores, masks))

    _, angles, scores, masks = max(finalists, key=lambda row: row[0])
    baseline['detached_peak'] = float(max(secondary_fraction(mask) for mask in control))
    cue = limits[3]
    for frames, row in ((control, baseline), (masks, scores)):
        row['cue_change_peak'] = float(np.sum((frames ^ reference) & cue, axis=(1, 2)).max() / (cue & reference).sum())
    return angles, control, masks, dict(tolerance_pixels=limits[2], current=baseline, contour_motion=scores)


def run(model, camera, plan_path, out):
    info, scene, tags, _, _ = load_model(model, .055, (320, 180), 1, .62, 'gallery',
                                         signed=True, tilt=TILT, protect_thin=True, framing=camera)
    plan = json.loads(plan_path.read_bytes())
    gestures = {item['pose']: item for item in plan['gestures']}
    mesh, normals = scene.faces, scene.normal
    report = {}
    out.mkdir(parents=True, exist_ok=True)
    for pose in range(len(info['moves']) + 1):
        if pose in gestures:
            subject = SUBJECTS[info['checkpoints'].index(pose)]
            gesture = gestures[pose]
            axis = gesture['turns'][0][0]
            if gesture['turns'] != [[axis, layer, 1] for layer in (-1, 0, 1)]:
                raise ValueError('Expected three signed angles ordered from layer -1 to layer +1')
            library, compact, reference = layer_sampler(scene, mesh, tags, axis, subject)
            initial = 90 * np.asarray(gesture['fractions'])
            angles, old, current, summary = find_motion(library, compact, reference, initial, subject)
            gesture['fractions'] = (angles / 90).tolist()
            worst = ((old & ~reference).sum(axis=(1, 2))).argmax()
            picks = np.sort([0, int(worst), len(old) // 2, 3 * len(old) // 4, len(old) - 1])
            panel([('Previous three-layer motion', old[picks]), ('Contour-limited motion', current[picks])],
                  out / f'{subject}.jpg')
            report[subject] = summary
            print(subject, summary, flush=True)
        if pose == len(info['moves']):
            break
        axis, layer, sign = info['moves'][pose]
        active = layer_mask(tags, scene.n, axis, layer)
        mesh, normals = transform(mesh, normals, active, axis, sign * np.pi / 2)
        tags[active] = np.rint(rotate(tags[active], axis, sign * np.pi / 2)).astype(tags.dtype)

    (out / 'motion-plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    (out / 'contours.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'camera', 'plan', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.model, args.camera, args.plan, args.out)
