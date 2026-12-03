"""Find connected slot solids that still cover every required light ray."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize, sparse

from beam_robustness import ray_pixels
from organic_hull import body_stats
from refine_parts import label_parts
from search import depth_audit, lattice, pixel_ids, poses, project


def ray_system(points, original, named_shadows, info, keep_depth):
    n = info["n"]
    states = poses(points, n, info["moves"])
    angle = info.get("fit_tilt")
    if angle is not None:
        maps = np.stack([ray_pixels(states[i],n,(*angle,0.)) for i in info["checkpoints"]])
    else:
        maps = np.stack([pixel_ids(states[i], n) for i in info["checkpoints"]])
    in_frame = (maps < n*n).all(axis=0)
    maps = np.minimum(maps,n*n-1)
    required = named_shadows.ravel()
    maps = (maps + np.arange(len(maps))[:, None] * n*n).T
    allowed = in_frame & required[maps].all(axis=1)
    if not keep_depth:
        return maps, required, allowed

    # Three home-layer silhouettes determine all 64 rotations about the light.
    layers = (points[:, 1] + n//2) // (n//3)
    old_layers = (original[:, 1] + n//2) // (n//3)
    depth_masks = np.stack([project(original[old_layers == i], n) for i in range(3)])
    depth_map = pixel_ids(points, n) + layers * n*n
    allowed &= depth_masks.ravel()[depth_map]
    return np.column_stack((maps, depth_map + len(required))), np.r_[required, depth_masks.ravel()], allowed


def choose_components(points, maps, required, allowed, n, seconds):
    groups = [part for part, _ in label_parts(points[allowed], n)]
    indexed = [np.ravel_multi_index((part + n//2).T, (n,) * 3) for part in groups]
    rays = [np.unique(maps[component]) for component in indexed]
    covered = np.concatenate(rays)
    numbers = np.repeat(np.arange(len(groups)), [len(group) for group in rays])
    # Only foreground rays enter the set-cover constraints.
    positions = np.flatnonzero(required)
    np.testing.assert_array_equal(np.unique(covered), positions)
    incidence = sparse.coo_matrix((np.ones(len(covered)), (np.searchsorted(positions, covered), numbers)),
                                  shape=(len(positions), len(groups))).tocsc()
    volumes = np.array([len(component) for component in indexed])
    forced = np.any(np.diff(incidence.tocsr().indptr) == 1)
    options = {"time_limit": seconds, "mip_rel_gap": 0.0}
    result = optimize.milp(1 + .2 * volumes / volumes.sum(),
                           integrality=np.ones(len(groups)), bounds=optimize.Bounds(0, 1),
                           constraints=optimize.LinearConstraint(incidence, 1, np.inf), options=options)
    if result.x is None:
        raise RuntimeError(f"No connected cover returned: {result.message}")
    keep = result.x > .5
    if not (incidence @ keep >= 1).all():
        raise RuntimeError("At least one required ray was lost")
    info = dict(feasible_components=len(groups), selected_components=int(keep.sum()),
                has_single_source_rays=bool(forced), minimum_count_proven=result.success,
                message=result.message)
    return [part for part, use in zip(indexed, keep) if use], info


def trim_components(selected, points, maps, required, original, n, max_radius, prior=None, weight=1.):
    """Keep dense interiors and ray endpoints, then connect those endpoints."""
    groups = []
    for component in selected:
        coords = points[component] + n//2
        low, high = coords.min(axis=0), coords.max(axis=0)
        local = coords - low + 1
        shape = tuple(high - low + 3)
        solid = np.zeros(shape, dtype=bool)
        solid[tuple(local.T)] = True
        inner = ndimage.distance_transform_edt(solid)
        from_original = np.isin(component, original)
        inner_score = inner[tuple(local.T)] + .45 * from_original
        if prior is not None:
            inner_score += weight*prior[component]
        core = np.argmax(inner_score)
        seed = np.zeros(shape, dtype=bool)
        seed[tuple(local[core])] = True
        distances = np.full(shape, -1, dtype=int)
        distances[tuple(local[core])] = 0
        # A distance field inside this single slot supports connected backtracking.
        for distance in range(1, len(coords)):
            take = ndimage.binary_dilation(seed, mask=solid) & ~seed
            if not take.any():
                break
            distances[take] = distance
            seed |= take
        assert (distances[tuple(local.T)] >= 0).all()
        groups.append((component, local, distances, inner_score, core))

    all_ids = np.concatenate(selected)
    base_score = np.concatenate([group[3] for group in groups])
    retained = np.zeros(len(all_ids), dtype=bool)
    projected = np.zeros_like(required)
    offsets = np.cumsum([0] + [len(group[0]) for group in groups])
    retained[offsets[:-1] + np.array([group[-1] for group in groups])] = True
    projected[maps[all_ids[retained]]] = True
    while (required & ~projected).any():
        gains = (~projected[maps[all_ids]]).sum(axis=1)
        priority = gains + .12 * base_score
        priority[gains == 0] = -1
        best = int(priority.argmax())
        retained[best] = True
        projected[maps[all_ids[best]]] = True

    numerics = np.array(((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)))
    final = []
    for group, start, end in zip(groups, offsets[:-1], offsets[1:]):
        component, local, distances, scores, _ = group
        branch = np.zeros_like(distances, dtype=bool)
        strength = np.zeros_like(distances, dtype=float)
        strength[tuple(local.T)] = scores
        for endpoint in local[retained[start:end]]:
            tip = endpoint
            while not branch[tuple(tip)]:
                branch[tuple(tip)] = True
                step = distances[tuple(tip)]
                if not step:
                    break
                neighbors = tip + numerics
                contiguous = neighbors[distances[tuple(neighbors.T)] == step-1]
                tip = contiguous[strength[tuple(contiguous.T)].argmax()]
        if max_radius:
            branch = ndimage.binary_dilation(branch, iterations=max_radius, mask=distances >= 0)
        final.append(component[branch[tuple(local.T)]])
    return np.concatenate(final)


def run(model, out, preserve_depth, seconds):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as data:
        original, targets = data["points"], data["targets"]
        named_key = "directional_shadows" if "directional_shadows" in data else "shadows"
        shadows = data[named_key]
    points = lattice(n)
    maps, required, allowed = ray_system(points, original, shadows, info, preserve_depth)
    chosen, certificate = choose_components(points, maps, required, allowed, n, seconds)
    start_ids = np.ravel_multi_index((original + n//2).T, (n,) * 3)
    variants = {"solid": np.concatenate(chosen)}
    for grow in (1, 2):
        variants[f"branched-{grow}"] = trim_components(chosen, points, maps, required, start_ids, n, grow)
    before, _ = depth_audit(original, n)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(original=body_stats(original, n), both_named_and_depth=preserve_depth,
                  search=certificate, variants={})
    for name, ids in variants.items():
        rendered = np.zeros_like(required)
        rendered[maps[ids]] = True
        np.testing.assert_array_equal(rendered, required)
        body = points[ids]
        moved = poses(body, n, info["moves"])
        orthographic = np.stack([project(moved[i], n) for i in info["checkpoints"]])
        extra = {}
        if named_key == "directional_shadows":
            from off_axis_search import directional, depth_views
            actual = np.stack([directional(moved[i],n,info["fit_tilt"]) for i in info["checkpoints"]])
            directional_depth = depth_views(body,n,info["fit_tilt"])
            extra = {"directional_shadows":actual,"directional_depth_shadows":directional_depth}
            body_info_extra = {"unique_directional_depth":len({a.tobytes() for a in directional_depth})}
        else:
            actual = orthographic
            body_info_extra = {}
        np.testing.assert_array_equal(actual, shadows)
        states, audit = depth_audit(body, n)
        if preserve_depth:
            np.testing.assert_array_equal(states, before)
        body_info = body_stats(body, n)
        body_info.update(unique_depth=audit["unique"], changed_depth_pixels=int((states != before).sum()),**body_info_extra)
        report["variants"][name] = body_info
        result = dict(info, connected_cover=body_info, depth_states=audit, voxels=len(body))
        (out/f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        np.savez_compressed(out/f"{name}.npz", points=body, targets=targets, shadows=orthographic, depth_shadows=states,**extra)
    (out/"comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preserve-depth", action="store_true")
    parser.add_argument("--seconds", type=float, default=35)
    args = parser.parse_args()
    run(args.model, args.out, args.preserve_depth, args.seconds)
