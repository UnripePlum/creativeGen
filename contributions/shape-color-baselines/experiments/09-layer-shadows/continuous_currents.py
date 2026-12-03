"""Infer three layers using shadows between the usual quarter-turn stops."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
from torch.nn import functional as F

from train_currents import SHAPE, STATES, independent_forms, numpy_cast
from train_layers import LayerDiffusion, iou, sample, signal


def grids(angles, shape, offsets=None, magnification=None, inverse=False):
    cos = angles.cos()
    sin = angles.sin()
    dx, dy = offsets.unbind(-1) if offsets is not None else (torch.zeros_like(angles),)*2
    scale = magnification if magnification is not None else 1.0
    if inverse:
        matrices = torch.stack((scale*cos, -scale*sin, dx+torch.zeros_like(angles),
                                scale*sin, scale*cos, dy+torch.zeros_like(angles)), dim=-1)
    else:
        matrices = torch.stack((cos/scale, sin/scale, -(cos*dx+sin*dy)/scale,
                                -sin/scale, cos/scale, (sin*dx-cos*dy)/scale), dim=-1)
    return F.affine_grid(matrices.reshape(-1, 2, 3),
                         (angles.numel(), 1, *shape), align_corners=False)


def warp(images, distortion):
    return F.grid_sample(images.reshape(-1, 1, *images.shape[-2:]), distortion,
                         mode='bilinear', align_corners=False).reshape_as(images)


def orientations(layers, distortion, count):
    return warp(layers[:, None].expand(-1, count, -1, -1, -1), distortion)


def cast(layers, distortion, count):
    return 1-(1-orientations(layers, distortion, count)).prod(2)


def evidence(walls, angles, forward, offsets=None, magnification=None):
    """Back-project possible sources and attribute the clearly unshared rays."""
    inverse = grids(angles, walls.shape[-2:], offsets, magnification, inverse=True)
    wall_stack = walls[:, :, None].expand(-1, -1, 3, -1, -1)
    hull = warp(wall_stack, inverse).amin(dim=1)
    aligned = orientations(hull, forward, walls.shape[1])
    strong = torch.sigmoid(22*(aligned-.55))
    exclusivity = strong*(1-strong).roll(1, 2)*(1-strong).roll(2, 2)
    unique = warp(wall_stack*exclusivity, inverse).amax(dim=1)
    numbers = torch.stack((walls.new_full((len(walls),), walls.shape[1]/8),
                           (.52*hull+.48*unique).mean(dim=(1, 2, 3))*4), dim=1)
    return .52*hull+.48*unique, hull, numbers


def draw_angles(batch, observations, rng, device, continuous):
    allowed = torch.as_tensor(STATES, device=device).float()*torch.pi/2
    order = torch.rand((batch, 64), generator=rng, device=device).argsort(dim=1)
    known, later = allowed[order[:, :observations]], allowed[order[:, observations:observations+13]]
    if continuous:
        for views in (known, later):
            count = views.shape[1]
            delta = (.16+.91*torch.rand((batch, count, 1), generator=rng, device=device))
            delta *= torch.where(torch.rand((batch, count, 1), generator=rng, device=device)>.5, 1., -1.)
            # Every measured off-axis pose is on a legal turn of one layer.
            index = torch.randint(0, 3, (batch, count), generator=rng, device=device)
            views.add_(delta*F.one_hot(index, 3))
    return known, later


def make_case(parts, frames, rng, device, continuous):
    known, later = draw_angles(len(parts), frames, rng, device, continuous)
    grid = grids(known, parts.shape[-2:])
    wall = cast(parts, grid, frames)
    cond, hull, counts = evidence(wall, known, grid)
    return known, later, grid, wall, cond, hull, counts


def verify(device):
    body = (torch.rand(2, 3, *SHAPE, device=device)>.8).float()
    states = torch.as_tensor(STATES, device=device).repeat(2, 1, 1)
    reference = torch.from_numpy(np.stack([numpy_cast(one, STATES) for one in body.bool().cpu().numpy()])).to(device)
    actual = cast(body, grids(states*torch.pi/2, SHAPE), 64)>=.5
    if not torch.equal(reference, actual):
        raise RuntimeError('Arbitrary-angle projection disagrees with exact quarter turns.')
    _, support, _ = evidence(actual.float(), states*torch.pi/2, grids(states*torch.pi/2, SHAPE))
    if (body.bool()&~(support>.99)).any():
        raise RuntimeError('Quarter-turn backprojection removed a known occupied pixel.')
    dots = torch.zeros((1, 3, *SHAPE),device=device)
    dots[:, :, 17, 13] = 1
    stop = torch.zeros((1, 1, 3),device=device)
    move = torch.tensor([(4/SHAPE[1], -6/SHAPE[0])]*3, device=device)
    shifted = orientations(dots, grids(stop, SHAPE, move), 1)
    if not (shifted[0,0,:,14,15]>.99).all():
        raise RuntimeError('Known lamp shift disagrees with the screen coordinate frame.')
    restored = warp(shifted, grids(stop, SHAPE, move, inverse=True))
    if not torch.equal(restored>=.5, dots[:, None].bool()):
        raise RuntimeError('Backprojection failed to undo a known screen shift.')
    print('All 128 quarter-turn images, masks and translation checks agree.', flush=True)


def saved_model(path, device):
    weights = torch.load(path, map_location=device, weights_only=True)
    model = LayerDiffusion(weights['width']).to(device)
    model.load_state_dict(weights['model'])
    return model, weights['width']


def draw_forms(bank, batch, rng):
    indices = torch.randint(0, bank.shape[1], (batch, 3), generator=rng, device=bank.device)
    return bank[torch.arange(3, device=bank.device)[None], indices].float()


def train(initial, bank_path, out, steps, batch, seed, mode):
    device = torch.device('cuda')
    verify(device)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    bank = torch.from_numpy(np.load(bank_path)['bank']).to(device)
    valid_rng = torch.Generator(device=device).manual_seed(seed+3097)
    valid_parts = draw_forms(bank[:, :128], 72, valid_rng)
    valid = {name: make_case(valid_parts, 3, valid_rng, device, intermediate)
             for name, intermediate in (('quarter', False), ('between', True))}
    rng = torch.Generator(device=device).manual_seed(seed)
    network, width = saved_model(initial, device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=8e-5, weight_decay=.0004)
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    log = []
    checkpoint_steps = {0, steps, *range(600, steps, 600)}
    for iteration in range(steps+1):
        if iteration > 0:
            frames = (3, 3, 5)[(iteration-1)%3]
            parts = draw_forms(bank[:, 128:], batch, rng)
            fractional = mode=='mixed' and iteration%4!=0
            _, _, grid, measured, condition, _, counts = make_case(parts, frames, rng, device, fractional)
            time = torch.rand(batch, device=device, generator=rng)*.994+.003
            strength = signal(time)[:, None, None, None]
            noisy = strength.sqrt()*(2*parts-1)+(1-strength).sqrt()*torch.randn(parts.shape, device=device, generator=rng)
            logits = network(noisy, condition, counts, time)
            assembled = logits.sigmoid()
            pixel = F.binary_cross_entropy_with_logits(logits, parts, pos_weight=logits.new_tensor(2))
            shape = 1-(2*(assembled*parts).sum((2, 3))+1)/(assembled.sum((2, 3))+parts.sum((2, 3))+1)
            wall = F.binary_cross_entropy(cast(assembled, grid, frames).clamp(1e-6, 1-1e-6), measured)
            loss = pixel+.22*shape.mean()+.56*wall
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 3.)
            optimizer.step()
        if iteration in checkpoint_steps:
            score = {}
            for name, (_, after, _, _, condition, _, counts) in valid.items():
                proposal = (sample(network, condition, counts, seed+18, 28)>=.5).float()
                test = grids(after, SHAPE)
                score[name] = float(iou(cast(proposal, test, after.shape[1])>=.5,
                                        cast(valid_parts, test, after.shape[1])>=.5).mean())
            item = dict(step=iteration, hidden=score, seconds=perf_counter()-start)
            log.append(item)
            print(json.dumps(item), flush=True)
    torch.save(dict(model=network.state_dict(), width=width), out/'last.pt')
    (out/'training.json').write_text(json.dumps(dict(
        initial=str(initial), bank=str(bank_path), seed=seed, mode=mode, log=log), indent=2), encoding='utf-8')


def observed_rank(density, distortion, reference):
    return 1-(cast(density, distortion, reference.shape[1])-reference).abs().mean(dim=(1, 2, 3))


def refine(initial, distortion, wall, mass, steps, anchor, forward=cast):
    """Same cast loss and material budget for learned and geometry-only shapes."""
    # sample() returns an inference tensor, clone it before taking gradients.
    logits = torch.logit(.09+.82*initial.detach().clone()).requires_grad_(True)
    optim = torch.optim.Adam([logits], lr=.18)
    prior = initial.detach().clone()
    for _ in range(steps):
        form = logits.sigmoid()
        observed = forward(form, distortion, wall.shape[1])
        missing = F.binary_cross_entropy(observed.clamp(1e-5, 1-1e-5), wall)
        area = (form.mean((1, 2, 3))-mass).square().mean()
        roughness = (form[:, :, 1:]-form[:, :, :-1]).abs().mean()
        roughness += (form[:, :, :, 1:]-form[:, :, :, :-1]).abs().mean()
        loss = missing+13*area+.08*roughness+anchor*(form-prior).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    density = logits.detach().sigmoid()
    flat = density.flatten(1)
    ranked = flat.argsort(dim=1, descending=True).argsort(dim=1)
    binary = ranked<(mass[:, None]*flat.shape[1]).round().int()
    return binary.reshape_as(density).float()


def compare(models, raw, out, seed, cases, draws):
    device = torch.device('cuda')
    verify(device)
    networks = {path.parent.name: saved_model(path, device)[0].eval() for path in models}
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    for domain, broad in (('same-family', False), ('wider-curves', True)):
        shapes = independent_forms(raw, cases, seed+191*int(broad), broad)
        for mode in ('quarter', 'between'):
            results, examples = {}, {}
            for begin in range(0, len(shapes), 16):
                parts = torch.from_numpy(shapes[begin:begin+16]).float().to(device)
                rng = torch.Generator(device=device).manual_seed(seed+17+begin)
                known, later, grid, wall, condition, hull, counts = make_case(parts, 3, rng, device, mode=='between')
                size = len(parts)
                observed = wall>=.5
                unknown_grid = grids(later, SHAPE)
                target = cast(parts, unknown_grid, later.shape[1])>=.5
                candidates = {}
                for label, net in networks.items():
                    pool = sample(net, condition.repeat_interleave(draws, dim=0),
                                  counts.repeat_interleave(draws, dim=0), seed+begin, 26).clone()
                    expanded = grids(known.repeat_interleave(draws, dim=0), SHAPE)
                    observed_multiple = wall.repeat_interleave(draws, dim=0)
                    quality = observed_rank(pool, expanded, observed_multiple).reshape(size, draws)
                    selected = pool.reshape(size, draws, *pool.shape[1:])
                    candidates[label] = selected[torch.arange(size, device=device), quality.argmax(1)]
                # A single area estimate from the frozen checkpoint is shared by all refinements.
                mass = (next(iter(candidates.values()))>=.5).float().mean((1, 2, 3))
                distance = np.stack([ndimage.distance_transform_edt(one) for one in
                                     (hull>.51).reshape(-1, *SHAPE).cpu().numpy()])
                preference = torch.from_numpy(distance).reshape_as(hull).to(device, dtype=hull.dtype)
                interior = preference/(1.0+preference)
                geometry = (.66*hull+.24*interior).clamp(0, 1)
                forms = {'geometric': refine(geometry, grid, wall, mass, 72, .12)}
                for label, proposal in candidates.items():
                    forms[label+' raw'] = (proposal>=.5).float()
                    forms[label+' fitted'] = refine(proposal, grid, wall, mass, 72, .12)
                for label, form in forms.items():
                    after = cast(form, unknown_grid, later.shape[1])
                    seen = cast(form, grid, wall.shape[1])
                    measurements = torch.stack((iou(form.bool(), parts.bool()).mean(1),
                                                iou(seen>=.5, observed).mean(1),
                                                iou(after>=.5, target).mean(1),
                                                form.sum((1, 2, 3))), dim=1)
                    results.setdefault(label, []).extend(measurements.cpu().tolist())
                    if begin==0:
                        examples[label] = (after[0].cpu().numpy(), form[0].cpu().numpy())
                if begin==0:
                    examples['target'] = (target[0].cpu().numpy(), parts[0].cpu().numpy())
            means={key: np.array(values).mean(0).tolist() for key, values in results.items()}
            reports[domain+' '+mode] = dict(means=means, per_case=results)
            print(domain, mode, json.dumps(means), flush=True)
            if mode=='between':
                panel(out/f'{domain}.jpg', examples)
    report = dict(seed=seed, scenes_per_domain=cases, hypotheses_per_model=draws,
                  metrics=['layer_iou', 'observed_wall_iou', 'withheld_wall_iou', 'material_pixels'],
                  measurements=reports)
    (out/'continuous-results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def panel(path, examples):
    chosen = [(name, pair) for name, pair in examples.items() if name in ('target', 'geometric') or name.endswith('fitted')]
    chosen.sort(key=lambda pair: (pair[0]!='target', pair[0]!='geometric'))
    picture = Image.new('RGB', (1050, 153*len(chosen)), '#17262d')
    labels = ImageDraw.Draw(picture)
    for row, (name, (observations, outlines)) in enumerate(chosen):
        labels.text((12, row*153+5), name, fill='#efe7d0')
        for j, pattern in enumerate([*outlines, *observations[[1, 3, 6, 9, 11]]]):
            cutout = Image.fromarray(np.uint8(232-190*pattern)).convert('RGB')
            picture.paste(cutout.resize((120, 120), Image.Resampling.NEAREST), (12+129*j, row*153+23))
    picture.save(path, quality=93)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    operations=parser.add_subparsers(dest='operation', required=True)
    fit=operations.add_parser('train')
    fit.add_argument('initial', type=Path)
    fit.add_argument('bank', type=Path)
    fit.add_argument('out', type=Path)
    fit.add_argument('--mode', choices=('quarter', 'mixed'), required=True)
    fit.add_argument('--steps', type=int, default=2100)
    fit.add_argument('--batch', type=int, default=32)
    fit.add_argument('--seed', type=int, default=854312)
    check=operations.add_parser('test')
    check.add_argument('raw', type=Path)
    check.add_argument('out', type=Path)
    check.add_argument('models', nargs='+', type=Path, help='Pass the frozen checkpoint first')
    check.add_argument('--seed', type=int, default=451720)
    check.add_argument('--cases', type=int, default=72)
    check.add_argument('--draws', type=int, default=6)
    arguments=parser.parse_args()
    if arguments.operation=='train':
        train(arguments.initial, arguments.bank, arguments.out, arguments.steps,
              arguments.batch, arguments.seed, arguments.mode)
    else:
        compare(arguments.models, arguments.raw, arguments.out, arguments.seed,
                arguments.cases, arguments.draws)
