"""Fit one rigid 4x4x4 cube to twelve time and sky projections."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from clock_cubies import SEGMENTS
from four_grid import CELLS, connected, coordinates, lattice, quarter, verify_turns
from search import rotate

HOURS = (6, 8, 10, 12, 14, 16, 18, 20, 22, 0, 2, 4)
HORIZON = -.218
FRONT_WINDOW = (.337, .167)
SKY_WINDOW = (.341, HORIZON, .316)


def window(x, z, lamp):
    if lamp == 0:
        return (abs(x) < FRONT_WINDOW[0]) & (abs(z) < FRONT_WINDOW[1])
    width, floor, ceiling = SKY_WINDOW
    return (abs(x) < width) & (z >= floor) & (z < ceiling)


def sky_shape(x, z, i, scale, profile=None):
    if profile is not None and "sun" in profile:
        return shaped_sky(x,z,i,scale,profile)
    phase = (i % 6)/6
    moon = 6 < i
    if i == 6:
        phase = 1.
    x_center = -.234+.468*phase
    z_center = HORIZON+.399*np.sin(np.pi*phase)
    radius = (.070 if not moon else .079)*scale
    dx, dz = x-x_center, z-z_center
    disk = dx*dx+dz*dz <= radius**2
    if moon:
        disk &= (dx-.52*radius)**2+(dz-.18*radius)**2 > (.91*radius)**2
    return disk & window(x, z, 1)


def shaped_sky(x,z,time,scale,profile):
    time = time%12.
    moon = time > 6.
    phase = (time-6.)/6. if moon else time/6.
    x_center = profile["reach"]*(2.*phase-1.)
    altitude = profile["moon_height"] if moon else profile["sun_height"]
    z_center = HORIZON+altitude*np.sin(np.pi*phase)
    if not moon and "dawn_shift" in profile:
        ramp=max(0.,1.-3.*phase)
        u,v=profile["dawn_shift"]
        x_center+=ramp*u
        z_center+=ramp*v
    offsets=profile.get("orbit_offsets",{})
    for key,(u,v) in offsets.items():
        weight=max(0.,1.-abs(time-float(key)))
        x_center+=weight*u
        z_center+=weight*v
    radius = profile["moon" if moon else "sun"]*scale
    if time%1.:
        radius *= profile.get("bridge_scale",1.)
    dx = (x-x_center)/profile["aspect"]
    dz = z-z_center-profile["shear"]*(x-x_center)
    disk = dx*dx+dz*dz <= radius**2
    if not moon and profile.get("sun_rays",False) and 0.<phase<1.:
        angle=np.arctan2(dz,dx)
        distance=np.hypot(dx,dz)/radius
        disk |= (distance>1.19)&(distance<1.48)&(np.cos(8*angle)>.89)
    if moon:
        shift_x,shift_z,inner=profile.get("moon_bite",(.53,.10,.89))
        disk &= (dx-shift_x*radius)**2+(dz-shift_z*radius)**2 > (inner*radius)**2
    return disk & window(x,z,1)


def sky_exposure(x,z,scale,profile=None):
    times = np.arange(12,dtype=float)
    if profile is not None:
        times = np.sort(np.r_[times,profile.get("bridge",[])])
    return np.logical_or.reduce([sky_shape(x,z,t,scale,profile) for t in times])


def segment_planes(x, z, scale, inset=0.):
    """The fixed front mask has the same fourteen windows in every pose."""
    pieces = []
    for digit_center in (-.109, .109):
        xx, zz = x/scale-digit_center, z/scale
        for segment, cx, cz in (
            ("a", 0, .111), ("b", .059, .061), ("c", .059, -.061),
            ("d", 0, -.111), ("e", -.059, -.061), ("f", -.059, .061),
            ("g", 0, 0),
        ):
            horizontal = segment in "adg"
            dx = abs(xx-cx)
            dz = abs(zz-cz)
            u, v = (dx,dz) if horizontal else (dz,dx)
            length = (.051 if horizontal else .047)-inset
            pieces.append((v<.018-inset)&(u+v*.49<length))
    return np.stack(pieces)


def sky_gate(x,z,scale):
    h = HORIZON+.399*np.sqrt(np.maximum(0.,1.-(x/.255)**2))
    # Allow the entire path through the fixed side mask, with a flattened base.
    phase = np.clip(.5+x/.468,0.,1.)
    arc = HORIZON+.399*np.sin(np.pi*phase)
    half_height = (.090+.07*abs(np.cos(np.pi*phase)))*scale
    return window(x,z,1)&(abs(z-arc)<half_height)&(z<h+.14)


def masks(n, scale, segmented, profile=None):
    axis = (np.arange(n)+.5)/n-.5
    x, z = np.meshgrid(axis, -axis)
    if segmented:
        segments = segment_planes(x,z,scale)
        side = sky_gate(x,z,scale) if profile is None else sky_exposure(-x,z,scale,profile)
        windows = np.stack((segments.any(axis=0),side))
    else:
        windows = np.stack([window(x,z,k) for k in range(2)])
        size = 480
        font = ImageFont.truetype("bahnschrift.ttf", round(.36*size*scale))
    masks = []
    for i, hour in enumerate(HOURS):
        mark = f"{hour:02d}"
        if segmented:
            on = [int(seg in SEGMENTS[int(digit)]) for digit in mark for seg in "abcdefg"]
            front = segments[np.asarray(on,dtype=bool)].any(axis=0)
        else:
            face = Image.new("L", (size,size))
            draw = ImageDraw.Draw(face)
            box = draw.textbbox((0, 0), mark, font=font)
            draw.text(((size-box[0]-box[2])/2, (size-box[1]-box[3])/2), mark, font=font, fill=255)
            front = np.asarray(face.resize((n,n),Image.Resampling.BOX)) >= 100
        masks.append((front&windows[0], sky_shape(-x,z,i,scale,profile)&windows[1]))
    return np.asarray(masks).reshape(24,n*n), np.tile(windows.reshape(2,-1),(12,1))


def turn_angles(group,phase):
    whole = len(group)==CELLS and len({move[2] for move in group})==1
    delays = np.zeros(len(group)) if whole else np.linspace(0.,.12,len(group))
    progress = np.clip((phase-delays)/(1-delays.max()),0.,1.)
    signs = np.asarray([move[2] for move in group])
    return signs*(np.pi/2)*progress**2*(3.-2.*progress)


def inverse(group):
    return tuple((axis, layer, -sign) for axis,layer,sign in group)


def conjugate(group, axis, sign):
    result = []
    for original, layer, direction in group:
        new_axis = rotate(np.eye(3)[original:original+1],axis,sign*np.pi/2)[0]
        k = int(np.argmax(abs(new_axis)))
        sense = int(round(new_axis[k]))
        result.append((k, layer if sense>0 else CELLS-1-layer, sense*direction))
    return tuple(result)


def closed_route(rng,dense=False):
    axes = list(rng.permutation(3))
    axes.extend((rng.choice([i for i in range(3) if i != axes[-1]]),))
    axes.extend((rng.choice([i for i in range(3) if i != axes[-1]]),))
    prefix = []
    for axis in axes:
        count = int(rng.choice((2,3,4),p=(.16,.24,.60))) if dense else int(
            rng.choice((1,2,3),p=(.47,.46,.07)))
        layers = rng.choice(CELLS,count,replace=False)
        signs = list(map(int,rng.choice((-1,1),count)))
        if count==CELLS and len(set(signs))==1:
            signs[int(rng.integers(count))] *= -1
        prefix.append(tuple((int(axis),int(layer),sign) for layer,sign in zip(layers,signs)))
    axis,sign = int(rng.integers(3)),int(rng.choice((-1,1)))
    flip = tuple((axis,layer,sign) for layer in range(CELLS))
    return (*prefix, flip, *(conjugate(inverse(group),axis,sign) for group in reversed(prefix)), inverse(flip))


def verify_route(route):
    n = 2*CELLS
    start = lattice(n)
    points = start.copy()
    distinct = set()
    used = set()
    for group in route:
        assert 1 <= len(group) <= CELLS
        assert len({move[0] for move in group}) == 1
        assert len({move[1] for move in group}) == len(group)
        distinct.add(points.tobytes())
        points = quarter(points,n,group)
        if len(group)<CELLS or len({m[2] for m in group})>1:
            used.add(group[0][0])
    np.testing.assert_array_equal(points,start)
    assert used == {0,1,2}
    return len(distinct)


def projection(indices,n,roll,tilt):
    local = rotate(coordinates(indices,n),2,np.deg2rad(roll))
    xy = local[:,[0,2]]-local[:,1,None]*np.tan(np.deg2rad(tilt))
    x = np.floor(xy[:,0]+n/2).astype(np.int32).clip(0,n-1)
    y = np.floor(-xy[:,1]+n/2).astype(np.int32).clip(0,n-1)
    return y*n+x


def locations(indices,n,route,tilt):
    output = []
    for group in route:
        output.extend(projection(indices,n,angle,tilt) for angle in (0.,90.))
        indices = quarter(indices,n,group)
    return np.stack(output)


def measure(stock,locations_,wanted,gates,n):
    occluded = np.stack([np.bincount(row[stock],minlength=n*n)>0 for row in locations_])
    actual = ~occluded & gates
    intersection = (actual&wanted).sum(axis=1)
    wanted_pixels = wanted.sum(axis=1)
    union = (actual|wanted).sum(axis=1)
    return intersection/np.maximum(1,union),actual


def merit(iou, mass):
    front,side = iou[::2],iou[1::2]
    return float(.29*front.min()+.31*front.mean()+.13*side.min()+.27*side.mean()+.030*mass)


def number_merit(actual, n, scale):
    q = (np.arange(n)+.5)/n-.5
    x,z = np.meshgrid(q,-q)
    segments = segment_planes(x,z,scale).reshape(14,-1)
    fills = (actual[::2,None]&segments).sum(axis=-1)/np.maximum(1,segments.sum(axis=1))
    expected = np.asarray([[c in SEGMENTS[int(d)] for d in f"{hour:02d}" for c in "abcdefg"]
                           for hour in HOURS],dtype=bool)
    margin = np.where(expected,fills-.46,.46-fills)
    return float(.34*margin.min()+.36*margin.mean()+.30*(margin>0).mean())


def fit(indices,n,route,tilt,scale,segmented,trim=False,pad=0.):
    wanted,gates = masks(n,scale,segmented)
    loc = locations(indices,n,route,tilt)
    clear = wanted
    if pad:
        clear = np.stack([ndimage.distance_transform_edt(~mask.reshape(n,n)).ravel() <= pad
                          for mask in wanted])
    opaque = ~np.take_along_axis(clear,loc,axis=1).any(axis=0)
    cells = None
    if trim:
        opaque, cells = connected(opaque,n)
    iou,actual = measure(opaque,loc,wanted,gates,n)
    value=merit(iou,opaque.mean())
    if segmented:
        value+=number_merit(actual,n,scale)
    return value,iou,opaque,wanted.reshape(24,n,n),actual.reshape(24,n,n),cells


def montage(path, goals, actual):
    pixel = 98
    canvas = Image.new("RGB", (1164, 850), (25,31,37))
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("segoeui.ttf",14)
    for i,hour in enumerate(HOURS):
        left,top = (i%3)*388+8,(i//3)*212+5
        pen.text((left+3,top),f"{hour:02d}",font=font,fill=(232,221,199))
        for j,k in enumerate((0,1)):
            for m, collection in enumerate((goals,actual)):
                panel = Image.new("RGB",(goals.shape[-1],)*2,(37,44,52))
                panel.paste(((240,200,134),(190,215,230))[j], (0,0,*panel.size),
                            Image.fromarray(collection[2*i+j]))
                panel = panel.resize((pixel-4,pixel-4),Image.Resampling.NEAREST)
                canvas.paste(panel,(left+(j*2+m)*96,top+23))
    canvas.crop((0,0,1164,764)).save(path,quality=95)


def experiment(output, count, full, seed, finalists, segmented):
    output.mkdir(parents=True,exist_ok=True)
    verify_turns()
    rng = np.random.default_rng(seed)
    test_grid = 28 if segmented else 24
    packed = lattice(test_grid)
    winners = []
    for i in range(count):
        route = closed_route(rng,dense=segmented)
        if verify_route(route) != 12:
            continue
        tilt = ((6.,4.),(10.,8.),(14.,9.),(17.,12.))[i%4]
        scale = (.90,1.02,1.15)[(i//4)%3] if segmented else (.85,1.,1.17)[(i//4)%3]
        merit_,iou,*_ = fit(packed,test_grid,route,tilt,scale,segmented)
        winners.append((merit_,route,tilt,scale))
    winners.sort(key=lambda x:x[0],reverse=True)
    print("screened",len(winners),"top coarse",winners[0][0],flush=True)
    coords = lattice(full)
    runs = []
    best = None
    for _,route,tilt,scale in winners[:finalists]:
        for pad in (0.,1.,np.sqrt(2)):
            value,iou,opaque,goals,actual,cells = fit(coords,full,route,tilt,scale,segmented,True,pad)
            complete = sum(row["kept"]>0 for row in cells)
            row = dict(value=value,route=route,tilt=tilt,scale=scale,pad=pad,ious=iou.tolist(),
                       cubies=complete,mass=float(opaque.mean()))
            runs.append(row)
            if best is None or (complete,value)>(best[0],best[1]):
                best = (complete,value,row,opaque,goals,actual)
    _,_,selected,solid,goals,actual = best
    print(selected,flush=True)
    np.savez_compressed(output/"cube.npz",indices=coords[solid],goals=goals,casts=actual)
    (output/"study.json").write_text(json.dumps(dict(n=full,hours=HOURS,selected=selected,
        trials=runs,screened=len(winners),segmented=segmented),indent=2),encoding="utf-8")
    montage(output/"masks.jpg",goals,actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--routes",type=int,default=220)
    parser.add_argument("--grid",type=int,default=56)
    parser.add_argument("--seed",type=int,default=23617)
    parser.add_argument("--finalists",type=int,default=6)
    parser.add_argument("--segments",action="store_true")
    args = parser.parse_args()
    experiment(args.output,args.routes,args.grid,args.seed,args.finalists,args.segments)
