"""Change the last figure while keeping the sailboat and wave rays fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from connected_cover import ray_system
from hidden_chapter import assemble, shadow
from organic_hull import body_stats
from refine_parts import label_parts
from search import OUT, contact_sheet, depth_audit, lattice, metrics, pixel_ids, poses, project
from sequence_search import normalize, shifted


def alternatives(original,files,n):
    yield 'original-whale',original
    for file in files:
        for scale in (.72,.80,.88):
            base=normalize(file,n,scale)
            for body in (base,base[:,::-1]):
                for shift in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
                    trial=shifted(body,*shift)
                    if trial.sum()==base.sum():
                        yield f'{file.stem}-{scale}-{int(body is not base)}-{shift[0]}-{shift[1]}',trial


def search(model,removed_model,out,inputs):
    info=json.loads(model.with_suffix('.json').read_bytes())
    n=info['n']
    with np.load(model) as data:
        original,sketches,reference=[data[name] for name in ('points','targets','shadows')]
    with np.load(removed_model) as data:
        omission=label_parts(data['points'],n)[19][0]
    cells=lattice(n)
    fixed_info=dict(info,checkpoints=info['checkpoints'][:2])
    mapping,required,allowed=ray_system(cells,original,reference[:2],fixed_info,False)
    occupancy=np.zeros(len(cells),dtype=bool)
    occupancy[np.ravel_multi_index((original+n//2).T,(n,)*3)]=True
    banned=np.zeros(len(cells),dtype=bool)
    banned[np.ravel_multi_index((omission+n//2).T,(n,)*3)]=True
    keep_out=ndimage.distance_transform_edt(~banned.reshape((n,)*3)).ravel()>1.5
    distance=ndimage.distance_transform_edt(~occupancy.reshape((n,)*3)).ravel()
    allowed &= (keep_out | occupancy)&(distance<=6.0)
    np.testing.assert_array_equal(allowed&occupancy,occupancy)
    bank=cells[allowed]
    original_selected=occupancy[allowed]
    grade=distance[allowed]
    rays=mapping[allowed]
    projected=pixel_ids(poses(bank,n,info['moves'])[-1],n)
    old=shadow(projected,original_selected,n*n)
    reach=shadow(projected,np.ones(len(bank),dtype=bool),n*n)
    tests=[]
    for name,t in alternatives(sketches[-1],inputs,n):
        mask=t.ravel()
        bound=(reach&mask).sum()/mask.sum()
        initial=(old&mask).sum()/(old|mask).sum()
        merit=.68*bound+.32*initial
        tests.append((float(merit),float(bound),float(initial),name,t))
    ahead=sorted(tests,key=lambda row:row[0],reverse=True)[:18]
    ahead.extend(row for row in tests if row[3]=='original-whale' and row not in ahead)
    produced=[]
    for _,bound,initial,name,t in ahead:
        for defense in (.95,2.35,3.4):
            goal=t.ravel()
            draft = original_selected&goal[projected]
            covered=np.zeros_like(required)
            covered[rays[draft]]=True
            actual=assemble(required,rays,covered,draft,projected,goal,grade,defense,.48*original_selected)
            overlap=(draft&original_selected).sum()/(draft|original_selected).sum()
            accuracy=(actual&goal).sum()/(actual|goal).sum()
            merit=.79*accuracy+.21*overlap
            produced.append((merit,float(accuracy),float(overlap),bound,initial,name,t,draft))
    out.mkdir(parents=True,exist_ok=True)
    stored=[]
    names=set()
    for merit,accuracy,overlap,bound,initial,name,t,draft in sorted(produced,key=lambda row:row[0],reverse=True):
        identity=name.split('-')[1] if name!='original-whale' else name
        if identity in names:
            continue
        names.add(identity)
        chosen=bank[draft]
        sequence=poses(chosen,n,info['moves'])
        constructed=np.stack([project(sequence[i],n) for i in info['checkpoints']])
        np.testing.assert_array_equal(constructed[:2],reference[:2])
        target=np.concatenate((sketches[:2],t[None]))
        depth,result=depth_audit(chosen,n)
        details=dict(target=name,baseline_iou=initial,optimistic_recall=bound,final_iou=accuracy,
                     volume_overlap_with_film=overlap,weighted_merit=float(merit),kept_two_exact=True,
                     removed_pole_reserved=True,body=body_stats(chosen,n))
        spec=dict(info,whale_refit=details,depth_states=result,iou=metrics(constructed,target).tolist())
        stem=out/f'trial-{len(stored)+1}'
        np.savez_compressed(stem,points=chosen,targets=target,shadows=constructed,depth_shadows=depth)
        stem.with_suffix('.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
        contact_sheet(target,constructed,n,info['labels'],stem.with_suffix('.png'),info['subjects'])
        stored.append(details)
    (out/'whale-refit.json').write_text(json.dumps(dict(candidates=len(tests),fit_trials=len(produced),
                                                     entries=stored),indent=2),encoding='utf-8')
    print(json.dumps(stored),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('old_model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--pool',type=Path,default=OUT/'tides-clean/prepared-revised')
    args=parser.parse_args()
    search(args.model,args.old_model,args.out,sorted(args.pool.glob('whale-*.png')))
