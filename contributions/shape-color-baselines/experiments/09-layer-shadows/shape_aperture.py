"""Shape the outside of each shutter while preserving the illuminated window."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from depth_search import relief_geometry
from search import depth_audit, metrics, poses, project


def reshape(model,out,amplitude):
    recipe = json.loads(model.with_suffix('.json').read_bytes())
    n = recipe['n']
    with np.load(model) as saved:
        original,aperture,positive,depth_before = (saved[key] for key in
                                                   ('layer_masks','aperture','transmitted_targets','depth_shadows'))
    x,z = (np.indices((n,n))-n//2)/n
    radius = np.hypot(x,z)
    theta = np.arctan2(z,x)
    bins = np.floor((theta+np.pi)/(2*np.pi)*96).astype(int)%96
    inside = radius<.46
    transformed = []
    for layer,mask in enumerate(original):
        reference = (radius>.23)&inside
        wall = np.bincount(bins[reference],minlength=96)
        supporting = np.bincount(bins[reference],weights=mask[reference],minlength=96)
        arc = ndimage.gaussian_filter1d(supporting/np.maximum(1,wall),3.,mode='wrap')
        motion = (.68*np.sin((layer+2)*theta+layer*1.3)+.32*np.sin((layer+5)*theta-.55))
        retracted = amplitude*(.46*motion+.44*(1-arc[bins]))
        rim = (radius<.502+retracted)&~inside
        shape = (mask&inside)|rim
        if ndimage.label(shape)[1]!=1:
            edge = (radius<.49)&~inside
            shape |= edge
        assert ndimage.label(shape)[1]==1
        transformed.append(shape)
    material = np.stack(transformed)
    body = relief_geometry(material,n)
    masks,audit = depth_audit(body,n)
    np.testing.assert_array_equal(masks[:,aperture],depth_before[:,aperture])
    figures = poses(body,n,recipe['moves'])
    blocked = np.stack([project(figures[i],n) for i in recipe['checkpoints']])
    notes = dict(recipe,outer_profile_amplitude=amplitude,depth_states=audit,
                 unchanged_light_window_all_64=True,transmitted_iou=metrics(aperture[None]&~blocked,positive).tolist(),
                 external_shape_changes=(original^material).sum(axis=(1,2)).tolist())
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=body,targets=((aperture[None]&~positive)|(blocked&~aperture[None])),
                        shadows=blocked,depth_shadows=masks,aperture=aperture,
                        transmitted_targets=positive,layer_masks=material)
    out.with_suffix('.json').write_text(json.dumps(notes,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in notes.items() if k in ('transmitted_iou','external_shape_changes','unchanged_light_window_all_64')}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--amplitude',type=float,default=.042)
    args = parser.parse_args()
    reshape(args.model,args.out,args.amplitude)
