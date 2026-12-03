"""Measure the closest visible wall outcomes in a rendered turntable."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render import e04
import render_turntable as source


def audit(model,folder,framing):
    table = json.loads((folder/'turntable.json').read_bytes())
    inputs = json.loads((folder/'inputs.json').read_bytes())
    assert hashlib.sha256(model.read_bytes()).hexdigest()==inputs['model_sha256']
    assert hashlib.sha256(framing.read_bytes()).hexdigest()==inputs['framing_sha256']
    source.init(model,tuple(table['size']),framing,folder,table['frames'],inputs['environment'])
    scene,zones,rotations,_,_ = source.WORK
    found = []
    baseline = np.load(model)['depth_shadows']
    for i,state in enumerate(source.STATES):
        faces,_ = source.at_pose(scene,zones,rotations,state)
        xyz = scene.light_coordinates(faces.reshape(-1,3))
        distance,_ = e04.rasterize(xyz,scene.tri,scene.light_size,scene.light_size)
        scene.shadow = distance<scene.optical_depth_coord(scene.wall)
        mask = scene.wall_mask()
        assert hashlib.sha256(mask.tobytes()).hexdigest()==table['static'][i]['wall_sha256']
        found.append(mask)
    walls = np.stack(found)
    choices = []
    for row in table['transitions']:
        a,b = row['start'],row['end']
        before,after = walls[a],walls[b]
        changes = int((before^after).sum())
        relative = float(changes/max(1,(before|after).sum()))
        choices.append(dict(start=a,end=b,layer=row['layer'],changed_samples=changes,momentary_camera_coverage=row['min_projection_fraction'],
                            maximum_occlusion=row['max_wall_occlusion'],fraction_of_combined_wall_shape=relative))
    closest = sorted(choices,key=lambda entry:entry['fraction_of_combined_wall_shape'])[:5]
    out = Image.new('RGB',(1128,185*len(closest)+35),'#19222c')
    draw = ImageDraw.Draw(out)
    directions = ('Front','Middle','Rear')
    for i,row in enumerate(closest):
        y = 35+i*185
        draw.text((9,y+6),f"{directions[row['layer']]}   {row['start']:02d} to {row['end']:02d}",fill='#eccb92')
        draw.text((9,y+31),f"{row['changed_samples']} visible samples",fill='#e4e0db')
        draw.text((9,y+48),f"{row['fraction_of_combined_wall_shape']:.1%} of the union",fill='#e4e0db')
        for j,k in enumerate((row['start'],row['end'])):
            with Image.open(folder/f'pose-{k:02d}.webp') as img:
                out.paste(img.resize((310,174),Image.Resampling.LANCZOS),(290+j*322,y))
        u,v = walls[row['start']],walls[row['end']]
        difference = np.zeros((*u.shape,3),dtype=np.uint8)+[35,39,45]
        difference[u&v] = [118,125,133]
        difference[u&~v] = [235,153,84]
        difference[v&~u] = [83,196,190]
        out.paste(Image.fromarray(difference.astype(np.uint8)).resize((174,174),Image.Resampling.NEAREST),(940,y))
    out.save(folder/'smallest-turns.jpg',quality=94)
    np.savez_compressed(folder/'rendered-walls.npz',masks=walls,turns=np.asarray(source.STATES,dtype=np.int8))
    by_layer = [min(row['changed_samples'] for row in choices if row['layer']==i) for i in range(3)]
    mask_score = ((walls&baseline).sum(axis=(1,2))/np.maximum(1,(walls|baseline).sum(axis=(1,2))))
    report = dict(physical_wall_masks=len({image.tobytes() for image in walls}),checked_neighbor_pairs=len(choices),
                  min_changed_pixels_front_middle_rear=by_layer,minimum_camera_coverage=float(min(item['momentary_camera_coverage'] for item in choices)),
                  max_temporal_shadow_occlusion=float(max(row['maximum_occlusion'] for row in choices)),
                  min_mask_iou_vs_grid=float(mask_score.min()),closest_edges=closest,all_edges=choices)
    (folder/'wall-audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='all_edges'}),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('framing',type=Path)
    opts = parser.parse_args()
    audit(opts.model,opts.folder,opts.framing)
