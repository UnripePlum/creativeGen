"""Carve a side-lit sand shadow while leaving the clock apertures intact."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from clock_cubies import SIZE,dial


N=151
WIDTH=.139
HEIGHT=.326


def glass_width(height):
    r=np.minimum(abs(height)/HEIGHT,1.)
    return .018+(WIDTH-.018)*(.27*r+.73*r**1.6)


def glass(x,z):
    return (abs(z)<HEIGHT)&(abs(x)<glass_width(z))


def sand(x,z,fraction):
    # Both free surfaces are approximately horizontal. The moving grains in
    # the neck use staggered gaps so they do not read as a solid vertical rod.
    upper=.280-.221*fraction-.040*(x/WIDTH)**2
    lower=-.305+.211*fraction-.035*(x/WIDTH)**2
    filling=(z<=lower)|((z>=.031)&(z<=upper))
    motion=(.10<fraction<.91)&(abs(x)<.007)&(z>lower)&(z<.045)
    stream=motion&(np.cos((z+.72*fraction)*95.)>.28)
    return filling|stream


def road(slices,n,times,tolerance,lit):
    _,_,_,selector=dial(1.75,37,True)
    opening=ndimage.binary_dilation(np.asarray(selector)>0)
    fine=Image.fromarray(opening.astype(np.uint8)*255)
    base=np.asarray(fine.resize((n,n),Image.Resampling.BOX))==0
    axis=(np.arange(n)+.5)/n-.5
    x,z=np.meshgrid(axis,-axis)
    local=np.linspace(-.154,.154,slices)
    volume=np.repeat(base[None],slices,axis=0)
    for value in times:
        angle=np.pi+value*np.pi/2
        # The motion is the selector's negative quarter turn from 3 to 4.
        view_z=z*np.cos(angle)+x*np.sin(angle)
        horizontal=local[:,None,None]
        field=glass(horizontal,view_z)
        goal=sand(horizontal,view_z,value)^lit
        if tolerance:
            goal|=(sand(horizontal,view_z-tolerance,value)^lit)|(sand(horizontal,view_z+tolerance,value)^lit)
        volume&=~field|goal
    # These original cross-sections are outside the side beam. Their full
    # opaque profiles continue to enforce the front projection at every angle.
    volume[0]=base
    volume[-1]=base
    labels,count=ndimage.label(volume)
    populations=np.bincount(labels.ravel())
    populations[0]=0
    kept=labels==populations.argmax()
    assert np.array_equal(kept[0],base) and np.array_equal(kept[-1],base)
    return kept,local,count


def cast(volume,t):
    n=volume.shape[-1]
    z,x=np.indices((n,n),dtype=float)
    angle=np.pi+t*np.pi/2
    yi=np.rint((z-n//2)*np.cos(angle)-(x-n//2)*np.sin(angle)+n//2).astype(int)
    visible=(yi>=0)&(yi<n)
    image=np.zeros((len(volume),n),bool)
    for i,profile in enumerate(volume):
        rows=(yi[profile&visible])
        image[i,np.unique(rows)]=True
    return image.T


def inspect(volume,local,times,lit):
    z=-(np.arange(volume.shape[-1])+.5)/volume.shape[-1]+.5
    y=local[None,:]
    frame=glass(y,z[:,None])
    observed=np.stack([(cast(volume,t)^lit)&frame for t in times])
    goals=np.stack([sand(y,z[:,None],t)&frame for t in times])
    sums=(observed&goals).sum(axis=(1,2))
    union=(observed|goals).sum(axis=(1,2))
    fit=sums/np.maximum(union,1)
    upper=(observed&(z[:,None]>0)).sum(axis=(1,2))
    lower=(observed&(z[:,None]<0)).sum(axis=(1,2))
    return observed,fit,upper,lower


def preview(path,rows,local,lit):
    board=Image.new('RGB',(950,240*len(rows)),'#162127')
    pen=ImageDraw.Draw(board)
    for row,(name,masks) in enumerate(rows):
        z=-(np.arange(masks.shape[1])+.5)/masks.shape[1]+.5
        window=glass(local[None,:],z[:,None])
        for column,mask in enumerate(masks):
            view=np.full((*mask.shape,3),(28,42,47),dtype=np.uint8)
            view[window]=(35,48,53) if lit else (161,201,210)
            view[mask]=(161,201,210) if lit else (33,44,49)
            panel=Image.fromarray(view).resize((73,230),Image.Resampling.NEAREST)
            board.paste(panel,(12+104*column,240*row+13))
        pen.text((14,240*row+3),name,fill='#f5eae0')
    board.save(path,quality=93)


def run(out,lit):
    out.mkdir(parents=True,exist_ok=True)
    watches=np.linspace(0.,1.,9)
    options=(
        ('Endpoints',np.linspace(0.,1.,2),.012),
        ('Five poses',np.linspace(0.,1.,5),.010),
        ('Nine poses',watches,.014),
        ('Thirteen poses',np.linspace(0.,1.,13),.005 if lit else .014),
    )
    rows=[]
    results=[]
    for i,(name,times,tolerance) in enumerate(options):
        volume,local,components=road(41,N,times,tolerance,lit)
        observed,fit,upper,lower=inspect(volume,local,watches,lit)
        rows.append((name,observed))
        np.savez_compressed(out/f'sand-{i}.npz',volume=volume,centers=local,lit=lit)
        results.append(dict(name=name,angles=(times*90).tolist(),i=i,fit=fit.tolist(),
                            tolerance=tolerance,upper=upper.tolist(),lower=lower.tolist(),
                            components_before_cleanup=components))
        print(name,np.round(fit,2),upper,lower,flush=True)
    preview(out/'sand-tests.jpg',rows,local,lit)
    (out/'sand-tests.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--lit',action='store_true')
    args=parser.parse_args()
    run(args.out,args.lit)
