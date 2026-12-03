"""Keep one eclipse bore intact while carving other readings on the rotor rim."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage

from eclipse_study import Design,cross_section
from two_walls import read_icons
from search import lattice,layer_mask,rotate


SOURCES={
    'fish':['runs/e09-layer-shadows/papercut/raw/fish-8681.png'],
    'bird':['runs/e01-prompt-retry/raw/bird-7023.png','runs/e10-shadow-studies/icons/raw/bird-31022.png'],
    'swallow':['runs/e01-prompt-retry/raw/bird-7023.png'],
    'moth':['runs/e09-layer-shadows/metamorphosis/raw/moth-8535.png'],
    'bat':['runs/e09-layer-shadows/clean-sea/raw/bat-9179.png'],
    'boat':['runs/e09-layer-shadows/raw/boat-8103.png'],
    'sailboat':['runs/e09-layer-shadows/raw/boat-8102.png','runs/e09-layer-shadows/clean-sea/raw/boat-9104.png'],
    'key':['runs/e01-prompt-retry/raw/key-7014.png'],
    'lantern':[{'path':'runs/e10-shadow-studies/icons/raw/lantern-31050.png','crop':[0.,0.,.48828125,1.]}],
}


def make_masks(n,candidates):
    targets=[]
    for bank in candidates:
        choices=[]
        for path,image in bank:
            y,x=np.nonzero(image)
            crop=Image.fromarray(image[y.min():y.max()+1,x.min():x.max()+1].astype(np.uint8)*255)
            for width,height in product((.26,.30),(.108,.125)):
                scale=min(width*n/crop.width,height*n/crop.height)
                w,h=round(crop.width*scale),round(crop.height*scale)
                pixels=np.asarray(crop.resize((w,h),Image.Resampling.LANCZOS))>=94
                for dx in (0,-1,1):
                    layer=np.zeros((n,n),bool)
                    y0=round(n*.075-h/2)
                    x0=(n-w)//2+dx
                    layer[y0:y0+h,x0:x0+w]=pixels
                    choices.append((path,layer))
        targets.append(choices)
    return targets


def side_coordinates(points,n,distance):
    horizontal=-points[:,1].astype(float)
    height=points[:,2].astype(float)
    if distance:
        focus=.425*n
        depth=distance*n
        scale=depth/(depth+points[:,0])
        horizontal*=scale
        height=focus+(height-focus)*scale
    return n//2-height,n//2+horizontal


def side_rays(points,n,distance):
    rows,cols=side_coordinates(points,n,distance)
    x=np.clip(np.rint(cols).astype(int),0,n-1)
    y=np.clip(np.rint(rows).astype(int),0,n-1)
    return y*n+x


def paired_scene(n,names,out,distance,clearance):
    world=lattice(n)
    x,y,z=world.T*3./n
    design=Design(orbit=.66,sun=.434)
    moon=.455
    rotor=layer_mask(world,n,1,0)
    left=layer_mask(world,n,1,-1)
    stock=np.where(rotor,cross_section(x,z,1,moon,design),
                   np.where(left,cross_section(x,z,0,moon,design),cross_section(x,z,2,moon,design)))
    # A quarter turn about Y preserves this radius. None of the removed voxels
    # can ever intersect a ray within the front eclipse bore.
    rotor_tab=(abs(x)<=.045)&(z>design.orbit+moon-.042)&(abs(y)>=.456)
    safe=(np.hypot(x,z)>design.orbit+design.sun+.027)&rotor&stock&~rotor_tab
    turns=[world.copy() for _ in range(4)]
    for i,pose in enumerate(turns):
        pose[rotor]=np.rint(rotate(world[rotor],1,i*np.pi/2)).astype(pose.dtype)
    locations=np.stack([side_rays(pose,n,distance) for pose in turns])
    candidates=make_masks(n,read_icons(Path('.'),names,SOURCES))
    yy,xx=np.indices((n,n))
    active=(abs(yy/n-.075)<=.061)&(abs(xx/n-.5)<=.153)
    window=active.ravel()
    baseline=np.stack([np.bincount(ray[stock],minlength=n*n)==0 for ray in locations])&window

    def evaluate(selection):
        goals=np.stack([bank[i][1].ravel() for bank,i in zip(candidates,selection)])&window
        cut=safe & np.take_along_axis(goals,locations,axis=1).any(axis=0)
        remaining=stock&~cut
        casts=np.stack([np.bincount(ray[remaining],minlength=n*n)==0 for ray in locations])&window
        measures=(casts&goals).sum(axis=1)/np.maximum(1,(casts|goals).sum(axis=1))
        size=.18*np.minimum(.36,goals.sum(axis=1)/window.sum()).mean()
        return .60*measures.min()+.40*measures.mean()+size,remaining,goals,casts,measures

    choice=[0]*4
    for _ in range(3):
        for i,bank in enumerate(candidates):
            choice=max((choice[:i]+[option]+choice[i+1:] for option in range(len(bank))),
                       key=lambda selection:evaluate(selection)[0])
    _,remaining,goals,casts,measures=evaluate(choice)
    if clearance:
        cut=np.zeros(int(safe.sum()),bool)
        for pose,goal in zip(turns,goals):
            mask=goal.reshape(n,n)
            signed=ndimage.distance_transform_edt(~mask)-ndimage.distance_transform_edt(mask)
            coords=side_coordinates(pose[safe],n,distance)
            cut|=ndimage.map_coordinates(signed,coords,order=1,mode='nearest')<=clearance
        remaining=stock.copy()
        remaining[safe]=~cut
    rotor_mask=np.zeros((n,n,n),bool)
    rotor_mask[tuple((world[remaining&rotor]+n//2).T)]=True
    labels,sections=ndimage.label(rotor_mask)
    sizes=np.bincount(labels.ravel())
    sizes[0]=0
    detached=int(sizes.sum()-sizes.max())
    remaining[rotor]=labels[tuple((world[rotor]+n//2).T)]==sizes.argmax()
    if sections != 1 or clearance:
        casts=np.stack([np.bincount(ray[remaining],minlength=n*n)==0 for ray in locations])&window
        measures=(casts&goals).sum(axis=1)/np.maximum(1,(casts|goals).sum(axis=1))
    def left_mask(pose,material):
        columns=n//2+pose[:,0]
        rows=n//2-pose[:,2]
        visible=material&(columns>=0)&(columns<n)&(rows>=0)&(rows<n)
        return np.bincount((rows*n+columns)[visible],minlength=n*n)==0
    label_region=np.hypot((xx-n//2)*3./n-design.orbit,(n//2-yy)*3./n)<=design.sun
    difference=[]
    for angle in np.arange(0.,360.,7.5):
        pose=world.copy()
        pose[rotor]=np.rint(rotate(world[rotor],1,np.deg2rad(angle))).astype(pose.dtype)
        difference.append(np.count_nonzero((left_mask(pose,remaining)^left_mask(pose,stock))&label_region.ravel()))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'cube.npz',points=world[remaining],baseline=baseline.reshape(4,n,n),
                        targets=goals.reshape(4,n,n),casts=casts.reshape(4,n,n))
    fig=Image.new('RGB',(952,676),'#171c21')
    pen=ImageDraw.Draw(fig)
    font=ImageFont.truetype('segoeui.ttf',18)
    for i,(name,cast,pose) in enumerate(zip(names,casts,turns)):
        for row,(mask,color) in enumerate(((left_mask(pose,remaining)&label_region.ravel(),'#fcd28d'),
                                            (cast,'#a7d8e4'),(goals[i],'#b9c4cb'))):
            mini=Image.new('RGB',(n,n),'#222a32')
            mini.paste(color,(0,0,n,n),Image.fromarray(mask.reshape(n,n)))
            if row:
                mini=mini.crop((n//3,0,n-n//3,n//6))
                scale=min(222/mini.width,161/mini.height)
                mini=mini.resize((round(mini.width*scale),round(mini.height*scale)),Image.Resampling.NEAREST)
            else:
                mini=mini.resize((198,198),Image.Resampling.LANCZOS)
            fig.paste(mini,(i*236+12,row*212+29))
        pen.text((i*236+12,5),f'{i*90} degrees / {name}',font=font,fill='#dce4e6')
    fig.save(out/'optical-study.jpg',quality=94)
    summary=dict(n=n,names=names,rotor_components=1,total_pieces=3,
                 initial_rotor_components=sections,detached_voxels_removed=detached,
                 eclipse_changed_pixels=difference,right_wall_iou=measures.tolist(),
                 right_sources=[candidates[i][option][0].as_posix() for i,option in enumerate(choice)],
                 removed_voxels=int((stock&~remaining).sum()),clearance=clearance,
                 right_beam=dict(center=[.5,.075],half_size=[.153,.061],point_distance=distance))
    (out/'study.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--grid',type=int,default=99)
    parser.add_argument('--point-distance',type=float,default=0.)
    parser.add_argument('--clearance',type=float,default=0.)
    parser.add_argument('--names',nargs=4,choices=SOURCES,default=('fish','bird','moth','lantern'))
    args=parser.parse_args()
    paired_scene(args.grid,args.names,args.out,args.point_distance,args.clearance)
