"""Give the rear slab more of the wall outline without replacing the named shadows."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from beam_robustness import ray_pixels
from organic_hull import body_stats
from search import depth_audit, metrics, poses, project


def coordinates(body, spec, tilt):
    n = spec['n']
    states = poses(body, n, spec['moves'])
    named = [states[stage] for stage in spec['checkpoints']]
    pixels = [ray_pixels(before, n, (*angle, 0.)) for angle in (tilt, (0., 0.))
              for before in named]
    slabs = [(before[:, 1] + n // 2) // (n // 3) for before in named] * 2
    return np.stack(pixels), np.stack(slabs)


def count_private(totals):
    single = (totals > 0).sum(axis=1) == 1
    counts = ((totals > 0) & single[:, None]).sum(axis=2)
    return counts


def mesh_guard(body, n):
    offsets = body + n // 2
    width = n // 3
    slots = offsets // width
    slot_ids = np.ravel_multi_index(slots.T, (3, 3, 3))
    grids = np.zeros((27, width, width, width), dtype=bool)
    loc = offsets % width
    grids[slot_ids, *loc.T] = True

    def split(group):
        for slot in np.unique(slot_ids[group]):
            local = loc[group[slot_ids[group] == slot]]
            grid = grids[slot]
            labels, _ = ndimage.label(grid)
            for group_id in np.unique(labels[tuple(local.T)]):
                intact = labels == group_id
                intact[tuple(local.T)] = False
                if ndimage.label(intact)[1] > 1:
                    return True
        return False

    def remove(group):
        grids[slot_ids[group], *loc[group].T] = False

    return split, remove


def rebalance(point_ids, slab_ids, pixels, maximum, budget, guard):
    views, size = point_ids.shape
    active = np.ones(size, dtype=bool)
    key = (3 * np.arange(views)[:, None] + slab_ids) * pixels + point_ids
    histogram = np.bincount(key.ravel(), minlength=views * 3 * pixels)
    bins = histogram.reshape(views, 3, pixels)
    before = count_private(bins)
    required = bins.sum(axis=1) > 0
    bucket_order = np.argsort(key.ravel(), kind='stable') % size
    bucket_offsets = np.r_[0, np.cumsum(histogram)]
    working_views = views // 2
    trajectory = []
    action_count = 0
    while action_count < maximum and size - active.sum() < budget:
        priority = 1 / np.maximum(18, count_private(bins)[:working_views])
        shared = (bins[:working_views] > 0).sum(axis=1) > 1
        ray_choices = []
        for view, ray in np.argwhere(shared[:, :-1]):
            counts = bins[view, :, ray]
            for keep in np.flatnonzero(counts):
                changed_voxels = counts.sum() - counts[keep]
                ray_choices.append((priority[view, keep] / (changed_voxels ** .65),
                                    view, ray, keep, changed_voxels))
        ray_choices.sort(reverse=True)
        best = None
        for _, view, ray, keep, changed_voxels in ray_choices[:130]:
            if size - active.sum() + changed_voxels > budget:
                continue
            bundles = (view * 3 + np.flatnonzero((bins[view, :, ray] != 0) & (np.arange(3) != keep))) * pixels + ray
            group = np.concatenate([bucket_order[bucket_offsets[b]:bucket_offsets[b + 1]] for b in bundles])
            group = group[active[group]]
            increments, losses = np.unique(key[:, group], return_counts=True)
            cases = np.unique(increments // (3 * pixels) * pixels + increments % pixels)
            case_view, case_pixel = np.divmod(cases, pixels)
            old = bins[case_view, :, case_pixel]
            altered = old.copy()
            row = np.searchsorted(cases, increments // (3 * pixels) * pixels + increments % pixels)
            column = (increments // pixels) % 3
            altered[row, column] -= losses
            occupants = altered > 0
            if not occupants.any(axis=1).all():
                continue
            new_single = occupants & ((occupants.sum(axis=1) == 1) & ((old > 0).sum(axis=1) > 1))[:, None]
            use = case_view < working_views
            gain = (new_single[use] * priority[case_view[use]]).sum() / (len(group) ** .52)
            if best is None or best[0] < gain:
                if guard is not None and guard[0](group):
                    continue
                best = (float(gain), group, increments, losses)
        if best is None or best[0] <= 0:
            break
        _, group, increments, losses = best
        if guard is not None:
            guard[1](group)
        active[group] = False
        histogram[increments] -= losses
        action_count += 1
        if action_count % 25 == 0 or action_count == maximum:
            trajectory.append(dict(step=action_count,removed=int(size-active.sum()),
                                   private=count_private(bins).tolist()))
    np.testing.assert_array_equal(bins.sum(axis=1) > 0, required)
    return active, before, count_private(bins), trajectory


def solve(model, out, tilt, actions, fraction, preserve_components):
    spec = json.loads(model.with_suffix('.json').read_bytes())
    n = spec['n']
    with np.load(model) as data:
        body, targets, baseline = data['points'], data['targets'], data['shadows']
    points, slabs = coordinates(body, spec, tilt)
    guard = mesh_guard(body, n) if preserve_components else None
    active, before, after, trace = rebalance(points, slabs, n*n+1, actions, int(len(body)*fraction), guard)
    refined = body[active]
    route = poses(refined, n, spec['moves'])
    shadows = np.stack([project(route[j], n) for j in spec['checkpoints']])
    np.testing.assert_array_equal(shadows, baseline)
    depth, audit = depth_audit(refined, n)
    report = dict(tilt=list(tilt),exact_named_rays_at_nominal_and_axial=True,
                  protected_initial_slot_connectivity=preserve_components,
                  lost_voxels=int((~active).sum()), private_before=before.tolist(),
                  private_after=after.tolist(), before=body_stats(body, n),
                  after=body_stats(refined, n), optimization=trace)
    result = dict(spec,balanced_layers=report,voxels=len(refined),iou=metrics(shadows,targets).tolist(),
                  depth_states=audit)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=refined,targets=targets,shadows=shadows,depth_shadows=depth)
    out.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'optimization'}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--tilt',type=float,nargs=2,default=(.65,.55))
    parser.add_argument('--actions',type=int,default=160)
    parser.add_argument('--fraction',type=float,default=.10)
    parser.add_argument('--preserve-components',action='store_true')
    opts = parser.parse_args()
    solve(opts.model,opts.out,opts.tilt,opts.actions,opts.fraction,opts.preserve_components)
