"""Keep the main shapes from the visually shortlisted SDXL seascapes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from sequence_search import OUT


SELECTED = {
    'boat-15704': (.04,.025,.96,.95,.11,4),
    'boat-15709': (.034,.025,.965,.995,.14,4),
    'boat-15710': (.10,.005,.89,.95,.115,3),
    'boat-15715': (.12,.025,.89,.955,.095,3),
    'boat-15716': (.045,.025,.965,.955,.15,3),
    'wave-15731': (.06,.14,.97,.87,.11,5),
    'wave-15733': (.04,.055,.96,.94,.081,6),
    'wave-15741': (.04,.05,.96,.925,.082,5),
    'wave-15742': (.04,.08,.97,.88,.15,7),
    'whale-15766': (.02,.07,.985,.93,.23,6),
    'whale-15769': (.06,.11,.95,.81,.26,5),
    'whale-15774': (.06,.08,.95,.91,.22,4),
}


def prepare(root,revision):
    out = root/revision
    out.mkdir(parents=True,exist_ok=True)
    review = Image.new('RGB',(850,176*((len(SELECTED)+4)//5)),'#232c37')
    drawn = ImageDraw.Draw(review)
    picks = []
    for i,(name,(x0,y0,x1,y1,cut,width)) in enumerate(SELECTED.items()):
        path = root/'raw'/f'{name}.png'
        with Image.open(path) as raw:
            x,y = raw.size
            extract = raw.convert('L').crop((round(x*x0),round(y*y0),round(x*x1),round(y*y1)))
        ink = np.asarray(extract.resize((384,384),Image.Resampling.LANCZOS))<131
        ink = ndimage.binary_closing(ink,iterations=width)
        labels,count = ndimage.label(ink,np.ones((3,3),dtype=bool))
        sizes = np.bincount(labels.ravel(),minlength=count+1)
        sizes[0]=0
        selected = (labels!=0)&(sizes[labels]>=cut*sizes.max())
        if name.startswith('whale'):
            stabilized = ndimage.binary_fill_holes(selected)
        elif name in ('boat-15704','boat-15709'):
            void = ndimage.binary_fill_holes(selected)&~selected
            label,count = ndimage.label(void)
            options = []
            for identifier,(y,x) in enumerate(ndimage.center_of_mass(void,label,range(1,count+1)),1):
                if y<210 and x<260:
                    options.append((int((label==identifier).sum()),identifier))
            stabilized = selected|(label==max(options)[1]) if options else selected
        else:
            stabilized = selected
        result = Image.fromarray(np.where(stabilized,0,255).astype(np.uint8))
        output = out/path.name
        result.save(output)
        item = dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),seed=name,
                    crop_fraction=[x0,y0,x1,y1],minimum_component_fraction=cut,closing_width=width,
                    fill_holes=name.startswith('whale'),solidify_main_sail=name in ('boat-15704','boat-15709'))
        picks.append(item)
        u,v = (i%5)*170,(i//5)*176
        review.paste(result.resize((156,156),Image.Resampling.LANCZOS),(u+7,v+3))
        drawn.text((u+10,v+160),name,fill='#f3deac')
    review.save(root/f'{revision}-review.jpg',quality=92)
    (root/f'{revision}.json').write_text(json.dumps(picks,indent=2),encoding='utf-8')
    print('Prepared',len(picks),'targets.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=OUT/'tides-clean')
    parser.add_argument('--revision',default='prepared-revised')
    config = parser.parse_args()
    prepare(config.root,config.revision)
