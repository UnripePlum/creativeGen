"""Render light/reflection controls for a fixed cloth image beside a white sheet."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt


SIZE = (896, 608)
CAMERA = np.array([0.12, 3.66, -3.17], dtype=np.float32)
LOOK = np.array([0., .03, .26], dtype=np.float32)
FOCAL = 906.
WHITE = np.array([1., 1., 1.], dtype=np.float32)
TEAL = np.array([.35, .96, 1.13], dtype=np.float32)
CLOTH = np.array([.211, .211, .211], dtype=np.float32)
PAPER = np.array([.775, .775, .757], dtype=np.float32)
COTTON = (-.80, .07, .666, .763, -.075)
SHEET = (.79, .12, .578, .719, .055)


def unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def ramp(lo, hi, x):
    f = np.clip((x-lo)/(hi-lo),0,1)
    return f*f*(3-2*f)


def linear_to_png(a):
    a = a.clip(0,1)
    s = np.where(a <= .0031308,12.92*a,1.055*a**(1/2.4)-.055)
    return np.rint(255*s).astype(np.uint8)


def rays():
    y,x = np.mgrid[:SIZE[1], :SIZE[0]].astype(np.float32)
    forward = unit(LOOK-CAMERA)
    right = unit(np.cross(forward,[0.,1.,0.]))
    # The camera image has world-positive x on the right.
    right = -right
    up = np.cross(forward, right)
    return unit(forward + (x+.5-SIZE[0]/2)[...,None]*right/FOCAL
                + (SIZE[1]/2-y-.5)[...,None]*up/FOCAL).astype(np.float32)


def coord(x,z,bounds):
    cx, cz, halfx, halfz, angle = bounds
    a,b = x-cx,z-cz
    c,s = np.cos(angle),np.sin(angle)
    return (c*a+s*b)/halfx,(-s*a+c*b)/halfz


def fabric_height(u,v):
    edge = np.clip(1-np.maximum(np.abs(u),np.abs(v)),0,1)
    ripple = .0115*np.sin(9.4*u+3.2*v+.80*np.sin(5*v))
    ripple += .0060*np.sin(12.3*v-2.9*u)
    curl = np.exp(-((u+.78)**2*17+(v+.65)**2*23))*.039
    return .013 + curl + ripple*ramp(0,.22,edge)


def paper_height(u,v):
    turn = np.maximum(u+v-1.26,0)
    return .016 + .006*(u*u + .7*v*v) + .090*turn**1.27


def intersect(r, geometry, relief):
    t=-CAMERA[1]/r[...,1]
    for _ in range(6):
        p=CAMERA+r*t[...,None]
        u,v=coord(p[...,0],p[...,2],geometry)
        h=relief(u,v)
        t=(h-CAMERA[1])/r[...,1]
    inside = (np.abs(u)<=1)&(np.abs(v)<=1)
    return t, u,v,inside


def light_field(x,z):
    # A slanted bright region and an occluder shadow both cross the table and the samples.
    w=z+.257*x
    front = ramp(-1.16,-.98,w)
    back = 1-ramp(1.05,1.31,w)
    slat = 1-.72*(ramp(.465,.480,w)-ramp(.547,.569,w))
    return .28 + .69*front*back*slat


def cast(x,z,shape,extent):
    u,v=coord(x-.049,z-.042,shape)
    dist = np.maximum(np.abs(u)-1,np.abs(v)-1)
    return .17 * (1-ramp(-.022,extent,dist))


def scene():
    r=rays()
    ground_t=-CAMERA[1]/r[...,1]
    wall_t=(2.28-CAMERA[2])/r[...,2]
    wall=(wall_t<ground_t)&(wall_t>0)
    p=CAMERA+r*np.where(wall,wall_t,ground_t)[...,None]
    x,y,z=p.transpose(2,0,1)
    rng=np.random.default_rng(23679)
    fine=rng.normal(0,.006,x.shape)
    fleck=.003*np.sin(x*268+z*317)*np.sin(x*371-z*168)
    wash=.008*np.sin(6.5*x+2*np.sin(4*z))+.003*np.sin(22*x+7*z)
    table=np.array([.26,.249,.229])+(-.004+fine+fleck+wash)[...,None]
    plaster=np.array([.29,.28,.264])+(fine*.58+.006*np.sin(x*50+y*20))[...,None]
    line = (1-ramp(.1,.19,y))*.26
    wall_field = .66 + .12*np.cos(2.2*x) - .15*line
    table_light=light_field(x,z)-cast(x,z,COTTON,.055)-cast(x,z,SHEET,.041)
    common=np.where(wall,wall_field,table_light)
    floor_reflectance=np.where(wall[...,None],plaster,table)
    neutral=floor_reflectance*common[...,None]

    t,u,v,cloth=intersect(r,COTTON,fabric_height)
    cloth=cloth&(t<wall_t)&(np.abs(u)<.997-.005*np.sin(41*v)**2)
    cloth=cloth&(np.abs(v)<.998-.004*np.sin(44*u)**2)
    edge=np.maximum(np.abs(u),np.abs(v))
    seam=1-.13*(ramp(.924,.946,edge)-ramp(.948,.961,edge))
    fringe=seam*(1-.18*ramp(.958,.997,edge))
    thread = np.sin(270*u + .22*np.sin(v*99)) * np.sin(304*v)
    warp=.016*np.sin(170*u)+.024*thread
    heather=.030*np.sin(28*u+34*v)*np.sin(45*u-7*v)+fine*.60
    du=(fabric_height(u+.005,v)-fabric_height(u-.005,v))/.01
    dv=(fabric_height(u,v+.005)-fabric_height(u,v-.005))/.01
    px=CAMERA+r*t[...,None]
    lit=light_field(px[...,0],px[...,2])
    fold=np.clip(1 + .46*du - .15*dv,.81,1.19)
    wool=lit*fold*fringe*(1+warp+heather)
    neutral[cloth] = wool[cloth,None]*CLOTH[None,:]

    t,su,sv,paper=intersect(r,SHEET,paper_height)
    paper=paper&(t<wall_t)&((su+sv)<1.82)
    paper_point=CAMERA+r*t[...,None]
    fold_line=ramp(1.239,1.265,su+sv)
    dulled=1-.31*fold_line
    reg=.995 + fine*.40+.005*np.sin(36*su+21*sv)
    sheet_light=light_field(paper_point[...,0],paper_point[...,2])*dulled*reg
    neutral[paper] = sheet_light[paper,None]*PAPER[None,:]

    # Condition B uses one spectral scaling on every surface. Under that light the
    # compensated cloth reflectance renders identically to the neutral condition.
    cyan=neutral*TEAL
    red_cloth = CLOTH/TEAL
    cyan[cloth]=wool[cloth,None]*(red_cloth*TEAL)[None,:]

    # Condition C keeps B's distant background and gives the desk and both samples
    # a neutral pool of light. Both points on the desk share that local illuminant.
    nearby=(1-ramp(1.49,1.86,np.abs(x)))*(1-ramp(.89,1.46,np.abs(z-.03)))
    nearby=np.where(wall,0.,nearby)
    background_only=neutral*(TEAL+(WHITE-TEAL)*nearby[...,None])
    background_only[cloth|paper]=neutral[cloth|paper]

    reveal=neutral.copy()
    reveal[cloth]=wool[cloth,None]*red_cloth[None,:]
    return {"neutral":neutral,"cyan":cyan,"background":background_only,"relit-neutral":reveal},cloth,paper


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    frames,cloth,paper=scene()
    pixels={key:linear_to_png(value) for key,value in frames.items()}
    for k,value in pixels.items():
        Image.fromarray(value).save(out/f"{k}.png")
    safe=binary_erosion(cloth,iterations=4)
    for condition in ("cyan","background"):
        if not np.array_equal(pixels["neutral"][cloth],pixels[condition][cloth]):
            raise ArithmeticError("Cloth must have equal RGB in all three stimulus images")
    y0,x0=np.unravel_index(np.argmax(distance_transform_edt(safe)),safe.shape)
    h,w=58,70
    crop=[int(x0-w//2),int(y0-h//2),int(x0+w//2),int(y0+h//2)]
    xs,ys,xe,ye=crop
    if not np.all(safe[ys:ye,xs:xe]):
        raise ValueError("Probe crop touches the boundary of the visible cloth")
    Image.fromarray(cloth.astype(np.uint8)*255).save(out/"cloth-mask.png")
    summary={
        "resolution":SIZE, "cloth_pixels":int(cloth.sum()),"probe_crop":crop,
        "fixed_mean_rgb":list(np.rint(pixels["neutral"][ys:ye,xs:xe].mean((0,1))).astype(int).tolist()),
        "paper_mean_rgb":{s:np.rint(pixels[s][paper].mean(0)).astype(int).tolist() for s in ("neutral","cyan","background")},
        "white_light_linear":WHITE.tolist(),"cyan_light_linear":TEAL.tolist(),
        "neutral_cloth_reflectance":CLOTH.tolist(),"cyan_cloth_reflectance":(CLOTH/TEAL).tolist(),
        "maximum_cloth_rgb_difference":0,"source":{"probe_crop":crop},
    }
    (out/"relight.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
