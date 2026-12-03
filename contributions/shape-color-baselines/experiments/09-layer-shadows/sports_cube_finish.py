"""Shape finished sports light apertures with the same 27 rigid pieces."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reef_cut_cube import run as carve
from sports_cube import CENTER, RADIUS, SIZE, SUBJECTS, panel


def question_mark():
    image=Image.new('L',(SIZE,SIZE))
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('segoeuib.ttf',248)
    left,top,right,bottom=font.getbbox('?')
    draw.text(((SIZE-right+left)/2-left,(SIZE-bottom+top)/2-top),'?',font=font,fill=255)
    return np.asarray(image)>127


def soccer_ball():
    image=Image.new('L',(SIZE,SIZE))
    draw=ImageDraw.Draw(image)
    draw.ellipse((CENTER-RADIUS,CENTER-RADIUS,CENTER+RADIUS,CENTER+RADIUS),fill=255)
    draw.polygon(panel(CENTER,CENTER,.30*RADIUS,-np.pi/2),fill=0)
    for angle in np.deg2rad((-90.,-18.,54.,126.,198.)):
        outer=CENTER+.70*RADIUS*np.array([np.cos(angle),np.sin(angle)])
        draw.polygon(panel(*outer,.148*RADIUS,angle+np.pi),fill=0)
    return np.asarray(image)>127


def basketball(add_middle_seam=False):
    y,x=np.indices((SIZE,SIZE),dtype=float)
    x,y=(x-CENTER)/RADIUS,(y-CENTER)/RADIUS
    angle=np.deg2rad(-13.)
    u=x*np.cos(angle)-y*np.sin(angle)
    v=x*np.sin(angle)+y*np.cos(angle)
    radius=u*u+v*v
    arc=.34+.25*(1-v*v)
    seam=(abs(v)<.058)|(abs(abs(u)-arc)<.063)
    if add_middle_seam:
        seam |= abs(u-(.105-.19*v*v))<.052
    return (radius<=1.)&~(seam&(radius<=.87**2))


def baseball_bat():
    image=Image.new('L',(SIZE,SIZE))
    draw=ImageDraw.Draw(image)
    ends=np.array(((52.,260.),(268.,63.)))
    forward=ends[1]-ends[0]
    side=np.array([-forward[1],forward[0]])/np.linalg.norm(forward)
    stations=np.array((0.,.02,.052,.075,.32,.51,.70,.85,.95,.982,1.))
    widths=np.array((5.,10.,10.,5.5,6.5,8.5,16.,19.,19.5,17.,10.))
    positions=ends[0]+stations[:,None]*forward
    profile=widths[:,None]*side
    draw.polygon([tuple(p) for p in np.concatenate((positions+profile,(positions-profile)[::-1]))],fill=255)
    return np.asarray(image)>127


def run(camera,out,disk_light=False,add_middle_seam=False):
    out.mkdir(parents=True,exist_ok=True)
    # The opening is an oblique view. The sport projections use all three axes
    # so the dark details are supported by separate material in each pose.
    soccer=[(1,-1,1),(1,1,-1)]
    bat=[(0,-1,1),(0,0,1),(0,1,1)]
    basket=[(2,-1,-1),(2,0,1),(2,1,1)]
    groups=(soccer,bat,basket)
    lengths=[len(group) for group in groups]
    checkpoints=np.cumsum(lengths).tolist()
    moves=[turn for group in groups for turn in group]
    holds=[0]*(len(moves)+1)
    for index,count in zip((0,*checkpoints),(30,23,22,28)):
        holds[index]=count
    timing=dict(turn_groups=lengths,frame_budget=[25,24,24],hold_frames=holds,
                arrival_frames=0,static_camera=True,opening_rigid=[17.,0.,-28.,0.,0.,0.])
    input_file=out/'motifs.npz'
    data=dict(grid_size=57,moves=moves,checkpoints=checkpoints,subjects=SUBJECTS,
              opening_subject='Question mark',round_indices=[1,3],motion_plan=timing,
              aperture_widths=[.66,.61,.56],aperture_shifts=[0,-3,3,-5,5])
    if disk_light:
        timing.update(fixed_light_disk=[.366,.424],muted_body=True)
        data.update(aperture_widths=[.59,.55,.51],aperture_shifts=[0,-1,1,-3,3],piece_mass_weight=.033)
    input_file.with_suffix('.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    np.savez_compressed(input_file,opening_target=question_mark(),
                        targets=np.stack((soccer_ball(),baseball_bat(),basketball(add_middle_seam))))
    carve(input_file,camera,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('camera',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--disk-light',action='store_true')
    parser.add_argument('--middle-seam',action='store_true')
    args=parser.parse_args()
    run(args.camera,args.out,args.disk_light,args.middle_seam)
