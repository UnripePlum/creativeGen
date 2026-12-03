"""Publish the material switch after checking aligned hold and transition renders."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read(path):
    return json.loads(path.read_bytes())


def verify_images(root, table):
    width, height = table['size']
    sprite_size = width*table['columns'], height*((table['frames']+table['columns']-1)//table['columns'])
    files = [(f"pose-{pose['index']:02d}.webp", (width, height)) for pose in table['static']]
    files += [(turn['file'], sprite_size) for turn in table['transitions']]
    for name, size in files:
        with Image.open(root/name) as image:
            assert image.size == size, name
            image.load()
    return len(files)


def compare(root):
    colored = root/'color'
    a = read(root/'turntable.json')
    b = read(colored/'turntable.json')
    shared = read(root/'inputs.json')
    revised = read(colored/'inputs.json')
    assert shared == {key:value for key,value in revised.items() if key!='pigments_sha256'}
    for key in ('size','frames','columns','state_count','available_turns','exact_transition_endpoints'):
        assert a[key] == b[key], key
    assert a['state_count'] == 64 and a['available_turns'] == 192
    for original,tinted in zip(a['static'],b['static']):
        for key in ('index','pose','wall_sha256','wall_visible','wall_occluded'):
            assert original[key] == tinted[key], (key, original['index'])
        assert original['rgba_sha256'] != tinted['rgba_sha256'], original['index']
    for original,tinted in zip(a['transitions'],b['transitions']):
        for key in ('start','end','layer','frames','file','min_projection_fraction','max_wall_occlusion'):
            assert original[key] == tinted[key], (key, original['file'])
        for turn, table in ((original,a),(tinted,b)):
            assert turn['endpoint_sha256'] == [table['static'][turn[role]]['rgba_sha256']
                                               for role in ('start','end')]
    decoded = sum(verify_images(folder, table) for folder,table in ((root,a),(colored,b)))
    rgb = np.stack([np.load(colored/f'transmission-{i:02d}.npy') for i in range(64)])
    assert rgb.ndim == 4 and rgb.shape[-1] == 3 and np.isfinite(rgb).all()
    assert rgb.min() >= 0 and rgb.max() <= 1
    assert len({hashlib.sha256(row.tobytes()).digest() for row in rgb}) == 64

    silhouette = {(item['start'],item['layer']):item for item in read(root/'wall-audit.json')['all_edges']}
    comparisons=[]
    for turn in b['transitions']:
        i,j,k = turn['start'],turn['end'],turn['layer']
        delta = np.max(np.abs(rgb[i]-rgb[j]),axis=-1)
        comparisons.append(dict(start=i,end=j,layer=k,silhouette_samples=silhouette[i,k]['changed_samples'],
                                rgb_samples_above_075=int((delta>=.075).sum()),
                                mean_absolute_rgb_delta=float(np.abs(rgb[i]-rgb[j]).mean())))
    compact = dict(decoded_images=decoded,matched_geometry_states=len(a['static']),
                   total_exact_raw_endpoint_pairs=2*a['exact_transition_endpoints'],
                   unique_color_transmissions=64,
                   min_change_rgb_samples_by_layer=[min(row['rgb_samples_above_075'] for row in comparisons
                                                        if row['layer']==layer) for layer in range(3)])
    (root/'material-check.json').write_text(json.dumps(dict(**compact,edges=comparisons),indent=2),encoding='utf-8')

    small = min((row for row in comparisons if row['layer']==2),key=lambda row: row['silhouette_samples'])
    take = (0,16,small['start'],small['end'])
    width,height = 320,180
    page = Image.new('RGB',(4*(width+6)+6,2*(height+30)+8),(16,24,34))
    label = ImageDraw.Draw(page)
    for row,folder in enumerate((root,colored)):
        for col,index in enumerate(take):
            with Image.open(folder/f'pose-{index:02d}.webp') as original:
                page.paste(original.resize((width,height),Image.Resampling.LANCZOS),(6+col*(width+6),
                                                                                      28+row*(height+30)))
            name = 'Opaque' if row==0 else 'Pigmented'
            label.text((6+col*(width+6),7+row*(height+30)),f'{name} / pose {index:02d}',fill=(239,224,198))
    page.save(root/'material-comparison.jpg',quality=93)
    shell = Path(__file__).with_name('turntable.html').read_text(encoding='utf-8')
    html = shell.replace('__TURNTABLE__',json.dumps(a,separators=(',',':'))).replace('__COLOR_SET__','"color/"')
    stage = root/'turntable.pending.html'
    stage.write_text(html,encoding='utf-8')
    stage.replace(root/'turntable.html')
    print(json.dumps(compact,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('atlas',type=Path)
    compare(parser.parse_args().atlas)
