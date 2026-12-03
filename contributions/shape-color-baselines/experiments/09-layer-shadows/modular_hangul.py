"""Draw a wide-spaced Hangul stencil to reserve the light between components."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image,ImageDraw


FORM={
    'mul': (((.285,.13),(.716,.13),(.716,.287),(.285,.287),(.285,.13)),
            ((.17,.414),(.83,.414)),((.50,.414),(.50,.516)),
            ((.24,.650),(.76,.650),(.76,.755),(.24,.755),(.24,.866),(.79,.866))),
    'bit': (((.22,.132),(.22,.495),(.56,.495),(.56,.132)),((.22,.298),(.56,.298)),
            ((.754,.129),(.754,.494)),((.462,.619),(.521,.619)),((.301,.705),(.681,.705)),
            ((.496,.717),(.416,.804),(.259,.885)),((.496,.717),(.585,.809),(.735,.885))),
    'gyeol': (((.17,.124),(.498,.124),(.498,.422)),((.765,.104),(.765,.515)),
              ((.62,.212),(.765,.212)),((.62,.379),(.765,.379)),
              ((.218,.619),(.782,.619),(.782,.751),(.218,.751),(.218,.885),(.811,.885)))
}


def glyph(subject,width,lift,roundness):
    size=768
    artwork=Image.new('L',(size,size),255)
    draw=ImageDraw.Draw(artwork)
    stroke=round(size*width)
    radius=.5*stroke*roundness
    for trail in FORM[subject]:
        points=[(round(x*size),round((y+(lift if y>.58 else 0))*size)) for x,y in trail]
        draw.line(points,width=stroke,fill=0,joint='curve')
        if radius:
            for x,y in (points[0],points[-1]):
                draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=0)
    return artwork


def prepare(out):
    bank=out/'prepared-glyphs'
    bank.mkdir(parents=True,exist_ok=True)
    tracks=[]
    for subject in FORM:
        for k,(width,lift,roundness) in enumerate(((.068,0,0.),(.076,.008,0.),(.084,0,.85),(.062,-.015,.9),
                                                  (.079,.026,.75),(.070,.018,.65))):
            path=bank/f'{subject}-{2901+k}.png'
            glyph(subject,width,lift,roundness).save(path)
            tracks.append(dict(file=path.name,width=width,extra_jamo_space=lift,rounded_caps=roundness,
                               digest=hashlib.sha256(path.read_bytes()).hexdigest()))
    (out/'modular-stencils.json').write_text(json.dumps(tracks,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    prepare(parser.parse_args().out)
