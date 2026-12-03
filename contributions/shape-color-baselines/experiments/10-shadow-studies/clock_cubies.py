"""Project a clock dial through two independently turning, opaque shutter slabs."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


SIZE = 481
CENTER = SIZE//2
RADIUS = 158
HAND_RADIUS = 117
SEGMENTS = ('abcdef', 'bc', 'abdeg', 'abcdg', 'bcfg', 'acdfg',
            'acdefg', 'abc', 'abcdefg', 'abcdfg')


def hand_cutout(index):
    quadrant,offset=divmod(index,3)
    angle=(offset+1)*np.pi/6
    u,v=np.sin(angle),-np.cos(angle)
    tip=((11,-1),(29,-5),(91,-5),(112,0),(91,5),(29,5),(11,1))
    outline=[(round(CENTER+r*u-s*v),round(CENTER+r*v+s*u)) for r,s in tip]
    cut=Image.new('L',(SIZE,SIZE))
    pen=ImageDraw.Draw(cut)
    pen.ellipse((CENTER-13,CENTER-13,CENTER+13,CENTER+13),fill=255)
    pen.polygon(outline,fill=255)
    return cut.transpose((Image.Transpose.ROTATE_270,Image.Transpose.ROTATE_180,
                          Image.Transpose.ROTATE_90)[quadrant-1]) if quadrant else cut


def dial(glyph_scale=1.,opening_radius=26,with_hand=False):
    centers = [(round(CENTER+RADIUS*np.sin(i*np.pi/6)),
                round(CENTER-RADIUS*np.cos(i*np.pi/6))) for i in range(1,13)]
    # Use separate strokes so the counters of 0, 6, 8 and 9 retain solid supports.
    glyphs = Image.new('L',(SIZE,SIZE))
    pen = ImageDraw.Draw(glyphs)
    strokes = dict(a=(3,1,12,3),g=(3,13,12,15),d=(3,25,12,27),
                   f=(1,5,3,11),b=(12,5,14,11),e=(1,17,3,23),c=(12,17,14,23))
    for number,(x,y) in enumerate(centers,1):
        string=str(number)
        for j,char in enumerate(string):
            for segment in SEGMENTS[int(char)]:
                left,top,right,bottom=strokes[segment]
                ox=-8*len(string)+16*j
                pen.rectangle((round(x+(ox+left)*glyph_scale),round(y+(top-14)*glyph_scale),
                               round(x+(ox+right)*glyph_scale),round(y+(bottom-14)*glyph_scale)),fill=255)
    if with_hand:
        pen.ellipse((CENTER-HAND_RADIUS,CENTER-HAND_RADIUS,
                     CENTER+HAND_RADIUS,CENTER+HAND_RADIUS),fill=255)

    def shutter(indices):
        plate=Image.new('L',(SIZE,SIZE))
        holes=ImageDraw.Draw(plate)
        for i in indices:
            x,y=centers[i]
            holes.ellipse((x-opening_radius,y-opening_radius,x+opening_radius,y+opening_radius),fill=255)
            if with_hand:
                plate.paste(255,(0,0),hand_cutout(i))
        return plate

    return centers,glyphs,shutter((0,1,2)),shutter((0,4,8))


def rotated(plate, turn):
    return np.asarray(plate.rotate(-90*turn,resample=Image.Resampling.NEAREST))>0


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    centers,glyphs,sector,selector=dial()
    stencil=np.asarray(glyphs)>0
    for plate in (glyphs,sector,selector):
        assert ndimage.label(np.asarray(plate)==0)[1]==1

    def cast(a,b):
        return stencil & rotated(sector,a) & rotated(selector,b)

    regions=[]
    y,x=np.ogrid[:SIZE,:SIZE]
    for u,v in centers:
        regions.append((x-u)**2+(y-v)**2<=26**2)
    cases={}
    for a,b in product(range(4),repeat=2):
        image=cast(a,b)
        hits=[i+1 for i,region in enumerate(regions) if (image&region).any()]
        assert len(hits)<=1
        if hits:
            assert np.array_equal(image,stencil & regions[hits[0]-1])
            assert hits[0] not in cases
            cases[hits[0]]=(a,b)
    assert sorted(cases)==list(range(1,13))

    def display(mask):
        picture=Image.new('RGB',(SIZE,SIZE),'#141e25')
        picture.paste('#ffda95',(0,0,SIZE,SIZE),Image.fromarray(mask))
        return picture

    board=Image.new('RGB',(960,720),'#10171c')
    details=Image.new('RGB',(576,432),'#10171c')
    for i in range(12):
        patch=display(cast(*cases[i+1]))
        board.paste(patch.resize((232,232),Image.Resampling.LANCZOS),(i%4*240+4,i//4*240+4))
        u,v=centers[i]
        crop=patch.crop((u-26,v-26,u+26,v+26))
        details.paste(crop.resize((136,136),Image.Resampling.NEAREST),(i%4*144+4,i//4*144+4))
    board.save(out/'twelve-numbers.png')
    details.save(out/'digit-closeups.png')
    frames=[]
    for i in range(12):
        a,b=cases[i+1]
        after=cases[(i+1)%12+1]
        da=int(after[0]!=a)
        assert after[0]==(a+da)%4 and after[1]==(b-1)%4
        still=display(cast(a,b)).resize((480,480))
        frames.extend([still]*9)
        for progress in np.arange(1,8)/8:
            moving=display(cast(a+da*progress,b-progress)).resize((480,480))
            frames.append(moving)
    frames[0].save(out/'clock.gif',save_all=True,append_images=frames[1:],duration=55,loop=0)
    report=dict(layer_count=3,turnable_layers=2,legal_locked_states=16,blank_states=4,
                states=[dict(number=k,quarter_turns=cases[k]) for k in range(1,13)])
    (out/'study.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    run(parser.parse_args().out)
