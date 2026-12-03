"""Find rigid cube pieces that read differently from two fixed beam directions."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PREVIOUS = Path(__file__).resolve().parents[1] / '09-layer-shadows'
sys.path.insert(0, str(PREVIOUS))
from reef_cut_cube import aperture_choices, pick_connected
from search import extract_mask, lattice, poses, rotate


STORIES = {
    'escape': (('cage', 'key'), ('door', 'bird')),
    'night': (('moth', 'lantern'), ('bird', 'cage')),
    'shore': (('fish', 'hand'), ('bird', 'door')),
    'three-acts': (('cage', 'key'), ('door', 'hand'), ('bird', 'lantern')),
    'exchange': (('fish', 'bird'), ('bird', 'fish')),
    'unlock': (('lock', 'key'), ('door', 'bird')),
    'relay': (('fish', 'moon'), ('bird', 'fish'), ('moon', 'bird')),
}
BEAM_TILT = np.tan(np.deg2rad((.65, .55)))


def read_icons(directory, names, selection):
    result = []
    for name in names:
        candidates = []
        entries = selection[name] if name in selection else sorted(directory.glob(f'{name}-*.png'))
        for entry in entries:
            path = Path(entry['path'] if isinstance(entry,dict) else entry)
            with Image.open(path) as image:
                if isinstance(entry,dict) and 'crop' in entry:
                    box = [round(v*size) for v,size in zip(entry['crop'],image.size*2)]
                    image = image.crop(box)
                try:
                    mask, _ = extract_mask(image)
                except ValueError:
                    continue
            candidates.append((path, mask))
        if not candidates:
            raise ValueError(f'No connected {name} stencil in {directory}')
        result.append(candidates)
    return result


def rays(points, yaw, n, light_distance=0.):
    local = rotate(points, 2, np.deg2rad(yaw))
    xy = local[:, [0, 2]] - local[:, 1, None] * BEAM_TILT
    if light_distance:
        distance=light_distance*n
        xy*=distance/(distance+local[:,1,None])
    sight = np.rint(xy).astype(int)
    x = np.clip(n//2 + sight[:, 0], 0, n-1)
    y = np.clip(n//2 - sight[:, 1], 0, n-1)
    return y*n+x


def view_locations(world, groups, yaw, n, light_distance=0.):
    moves = [move for group in groups for move in group]
    stops = np.r_[0, np.cumsum([len(group) for group in groups])]
    path = poses(world, n, moves)
    return np.stack([rays(path[stop],direction,n,light_distance) for stop in stops for direction in (0.,yaw)])


def sample_routes(count, stages, rng):
    if stages == 2:
        yield (((2, 1, 1),),)
        yield (((2, 0, -1), (2, 1, 1)),)
    for _ in range(count):
        groups = []
        for _ in range(stages-1):
            axis = int(rng.integers(0, 3))
            count_layers = int(rng.choice((1, 2, 3), p=(.32, .55, .13)))
            layers = sorted(map(int, rng.choice((-1, 0, 1), count_layers, replace=False)))
            signs = list(map(int, rng.choice((-1, 1), count_layers)))
            if count_layers == 3 and signs[0] == signs[1] == signs[2]:
                signs[1] *= -1
            groups.append(tuple((axis, layer, sign) for layer, sign in zip(layers, signs)))
        yield tuple(groups)


def light_disk(n, radius):
    y, x = np.indices((n, n)) - n//2
    return x*x+y*y <= (n*radius)**2


def evaluate(stock, locations, wanted, visible, n, bright):
    casts = np.stack([np.bincount(row[stock], minlength=n*n)>0 for row in locations])
    forms = (~casts if bright else casts) & visible
    overlaps = np.count_nonzero(forms & wanted, axis=1)
    areas = np.count_nonzero(forms | wanted, axis=1)
    return overlaps / np.maximum(1, areas), forms.reshape(-1, n, n)


def prepare_icons(candidates, n, scan=False):
    widths = (.49, .56, .63) if scan else (.47, .51, .55, .59, .63)
    shifts = (0,) if scan else (0, -1, 1, -3, 3)
    packs = []
    for icons in candidates:
        pack = []
        for path, mask in icons:
            pool = aperture_choices([mask], n, widths=widths, shifts=shifts)[0]
            pack.extend((path, small.ravel()) for small in pool)
        packs.append(pack)
    return packs


def stock_for(wanted, locations, bright):
    permitted = np.take_along_axis(wanted, locations, axis=1)
    return (~permitted if bright else permitted).all(axis=0)


def score(values, mass, bright):
    if bright:
        return .55*values.min() + .45*values.mean() + .024*mass
    return .55*values.min() + .45*values.mean() + .10*np.sqrt(mass)


def low_resolution(packs, groups, yaw, n, bright, rng, variants, names, light_distance):
    world = lattice(n)
    visible = light_disk(n, .433).ravel() if bright else np.ones(n*n, dtype=bool)
    winners = []
    for route in groups:
        locations = view_locations(world,route,yaw,n,light_distance)
        for _ in range(variants):
            icons = []
            chosen = {}
            for name, pack in zip(names,packs):
                eligible = [item for item in pack if item[0]==chosen[name]] if name in chosen else pack
                selected = eligible[int(rng.integers(len(eligible)))]
                icons.append(selected)
                chosen[name] = selected[0]
            wanted = np.stack([mask for _, mask in icons])
            stock = stock_for(wanted, locations, bright)
            iou, _ = evaluate(stock, locations, wanted, visible, n, bright)
            merit = score(iou, stock.mean(), bright) - .005*sum(map(len, route))
            winners.append((merit, route, [path for path, _ in icons]))
    return sorted(winners, key=lambda item:item[0], reverse=True)


def candidates_at_resolution(paths, sources, n):
    selection = [[(p, m) for p, m in row if p == path] for path, row in zip(paths, sources)]
    return [np.stack([mask for _, mask in pool]) for pool in prepare_icons(selection, n)]


def fit_selected(world, packs, locations, n, bright, starts, rng):
    disk = light_disk(n, .433).ravel()
    visible = disk if bright else np.ones(n*n, dtype=bool)
    projected_choices = [pool[:, indices] for pool, indices in zip(packs, locations)]

    def merit(wanted, stock):
        iou, _ = evaluate(stock, locations, wanted, visible, n, bright)
        return score(iou, stock.mean(), bright)

    best = None
    for seed in range(starts):
        current = np.array([len(pack)//2 for pack in packs]) if seed == 0 else np.array([
            rng.integers(len(pack)) for pack in packs])
        wanted = np.stack([pack[k] for pack, k in zip(packs, current)])
        for _ in range(2):
            for i in rng.permutation(len(packs)):
                held = np.arange(len(packs)) != i
                others = stock_for(wanted[held], locations[held], bright)
                trials = []
                for index, option in enumerate(packs[i]):
                    wanted[i] = option
                    blocks = projected_choices[i][index]
                    trials.append(merit(wanted, others & (~blocks if bright else blocks)))
                current[i] = int(np.argmax(trials))
                wanted[i] = packs[i][current[i]]
        stock = stock_for(wanted, locations, bright)
        points = pick_connected(world[stock], n)
        connected = np.zeros(len(world), dtype=bool)
        connected[np.ravel_multi_index((points+n//2).T, (n,)*3)] = True
        components = len(np.unique((points+n//2)//(n//3), axis=0))
        values, casts = evaluate(connected, locations, wanted, visible, n, bright)
        value = score(values, connected.mean(), bright) - .012*(27-components)
        if best is None or value > best[0]:
            best = (value, values, points, casts, wanted.reshape(-1, n, n).copy(), components)
    return best


def board(path, names, goals, actual):
    n = goals.shape[-1]
    scale = 208
    canvas = Image.new('RGB', (4*(scale+14)+14, (len(names)//2)*(scale+42)+18), '#201d1a')
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('segoeui.ttf', 16)
    for i, label in enumerate(names):
        row, lamp = divmod(i, 2)
        for j, mask in enumerate((goals[i], actual[i])):
            x = 14+(lamp*2+j)*(scale+14)
            y = 17+row*(scale+42)
            rendered = Image.new('RGB', (n, n), '#282524')
            rendered.paste('#f7d7a2' if lamp == 0 else '#b4d5e2', (0, 0, n, n), Image.fromarray(mask))
            canvas.paste(rendered.resize((scale, scale), Image.Resampling.NEAREST), (x, y+24))
            pen.text((x, y), f'{label}  /  {("target", "cast")[j]}', fill='#e3dbca', font=font)
    canvas.save(path)


def run(args):
    if args.point_distance and args.point_distance<2.:
        raise ValueError('Point lights must be at least two cube widths from its center')
    names = tuple(name for pair in STORIES[args.story] for name in pair)
    bright = not args.dark
    rng = np.random.default_rng(args.seed)
    selection = json.loads(args.icons.read_bytes()) if args.icons else {}
    sources = read_icons(args.source, names, selection)
    routes = tuple(dict.fromkeys(sample_routes(args.routes, len(names)//2, rng)))
    packs = prepare_icons(sources, 27, scan=True)
    winners = low_resolution(packs,routes,args.angle,27,bright,rng,args.variants,names,args.point_distance)
    args.out.mkdir(parents=True, exist_ok=True)
    n = args.grid
    world = lattice(n)
    best = None
    tested = []
    tried = set()
    for _, route, paths in winners:
        if (route, tuple(paths)) in tried:
            continue
        tried.add((route, tuple(paths)))
        locations = view_locations(world,route,args.angle,n,args.point_distance)
        packs = candidates_at_resolution(paths, sources, n)
        candidate = fit_selected(world, packs, locations, n, bright, args.starts, rng)
        result, values, points, casts, goals, components = candidate
        detail = dict(score=result, iou=values.tolist(), route=route, cubies=components,
                      sources=[p.as_posix() for p in paths], voxels=len(points))
        tested.append(detail)
        print(detail, flush=True)
        if best is None or result > best[0]:
            best = (result, detail)
            np.savez_compressed(args.out/'cube.npz', points=points, goals=goals, casts=casts)
            board(args.out/'projection-study.jpg', names, goals, casts)
        if len(tested) >= args.finalists:
            break
    with (args.out/'study.json').open('w', encoding='utf-8') as file:
        json.dump(dict(n=n, names=names, angle=args.angle, seed=args.seed, bright=bright,
                       explored=len(winners),selected=best[1],trials=tested,source_options=selection,
                       point_distance=args.point_distance),file,indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--story', choices=STORIES, default='escape')
    parser.add_argument('--icons', type=Path)
    parser.add_argument('--angle', type=float, default=90.)
    parser.add_argument('--point-distance',type=float,default=0.)
    parser.add_argument('--grid', type=int, default=45)
    parser.add_argument('--seed', type=int, default=5605)
    parser.add_argument('--routes', type=int, default=32)
    parser.add_argument('--variants', type=int, default=9)
    parser.add_argument('--finalists', type=int, default=5)
    parser.add_argument('--starts', type=int, default=1)
    parser.add_argument('--dark', action='store_true')
    args = parser.parse_args()
    run(args)
