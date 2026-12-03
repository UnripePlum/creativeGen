"""Prepare clean multi-component glyph targets for the rigid light sculpture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


WORDS=(('mul','물'),('bit','빛'),('gyeol','결'))


def glyph(text,font,grow):
    face=ImageFont.truetype(font,410)
    left,top,right,bottom=face.getbbox(text)
    pad=14
    mask=Image.new('L',(right-left+2*pad,bottom-top+2*pad),0)
    ImageDraw.Draw(mask).text((pad-left,pad-top),text,font=face,fill=255)
    exact=np.asarray(mask)>=128
    if grow:
        exact=ndimage.distance_transform_edt(~exact)<=grow
    trimmed=Image.fromarray(np.where(exact,0,255).astype(np.uint8))
    width,height=trimmed.size
    frame=Image.new('L',(504,504),255)
    frame.paste(trimmed,((504-width)//2,(504-height)//2))
    return frame


def main(out,fonts):
    targets=out/'prepared-glyphs'
    targets.mkdir(parents=True,exist_ok=True)
    sources=[]
    for i,font in enumerate(fonts):
        identity=hashlib.sha256(font.read_bytes()).hexdigest()
        for j,grow in enumerate((0,4,8)):
            for key,text in WORDS:
                label=f'{key}-{2801+i*3+j}'
                target=targets/f'{label}.png'
                glyph(text,font,grow).save(target)
                sources.append(dict(label=label,text=text,font=font.name,font_sha256=identity,
                                    dilation_pixels=grow,digest=hashlib.sha256(target.read_bytes()).hexdigest()))
    (out/'stencils.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--fonts',nargs='+',type=Path,default=(Path('C:/Windows/Fonts/malgunbd.ttf'),
                                                            Path('C:/Windows/Fonts/Hancom Gothic Bold.ttf')))
    settings=parser.parse_args()
    main(settings.out,settings.fonts)
