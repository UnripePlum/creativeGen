"""Optimize real box-ray silhouettes without disconnecting a printable depth slab."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from point_fit import map_points
from search import depth_audit, lattice, metrics, poses, project


PAIR_OFFSETS = np.array(((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)))
CONNECTIVITY = ndimage.generate_binary_structure(3,1)


def preserves_local_connectivity(occupancy,point):
    block=occupancy[tuple(slice(i-1,i+2) for i in point)].copy()
    block[1,1,1]=False
    connected,_=ndimage.label(block,CONNECTIVITY)
    neighbors=connected[tuple((PAIR_OFFSETS+1).T)]
    return np.unique(neighbors[neighbors>0]).size==1


def score(ious):
    return .51*ious.min()+.49*ious.mean()


class OpticalSlab:
    def __init__(self,mapping,reference,body,locked,permitted,n,tension):
        self.n=n
        self.width=n//3
        self.mapping=mapping
        self.reference=reference
        self.use=body.copy()
        self.locked=locked
        self.permitted=permitted
        self.weight=tension
        self.count=np.bincount(mapping[body].ravel(),minlength=reference.size+1)
        lit=self.mask()
        self.hit=(lit&reference).sum((1,2))
        self.spill=(lit&~reference).sum((1,2))
        self.goal=reference.sum((1,2))
        self.wanted=np.r_[reference.ravel(),False]
        self.valid=np.r_[np.ones(reference.size,dtype=bool),False]
        self.steps=0

    def mask(self):
        return (self.count[:-1]>0).reshape(self.reference.shape)

    def silhouette_gain(self,choices,operation):
        rays=self.mapping[choices]
        unseen=self.count[rays]==(0 if operation==1 else 1)
        delta=unseen&self.valid[rays]
        match=np.sum(delta&self.wanted[rays],axis=2)*operation
        spill=np.sum(delta&~self.wanted[rays],axis=2)*operation
        after=(self.hit+match)/(self.goal+self.spill+spill)
        before=self.hit/(self.goal+self.spill)
        value = .51*after.min(axis=1)+.49*after.mean(axis=1)-score(before)
        return value,match,spill

    def rank(self,operation,degree):
        active=self.use
        if operation==1:
            chances=(~active)&self.permitted&(degree>=2)
        else:
            chances=active&~self.locked&(degree>0)&(degree<=5)
        ids=np.flatnonzero(chances)
        pay=(6-2*degree[ids])*operation
        benefit,_,_=self.silhouette_gain(ids,operation)
        payoff=benefit-self.weight*pay
        order=np.argsort(-payoff,kind='stable')
        return ids[order[payoff[order]>.000025][:115]]

    def work(self,passes,growth):
        size=self.n
        width=self.width
        pool=np.pad(self.use.reshape((size,)*3),1)
        sweep=[]
        for round_id in range(passes):
            changes=0
            for slab in range(3):
                low=1+slab*width
                high=low+width
                section=pool[:,low-1:high+1,:].copy()
                section[:,[0,-1],:]=False
                for operation in ((1,-1) if round_id%2==0 else (-1,1)):
                    degree=np.zeros((size,)*3,dtype=np.int8)
                    degree[:,slab*width:(slab+1)*width,:]=(ndimage.convolve(section.astype(np.int8),
                        CONNECTIVITY.astype(np.int8),mode='constant')[1:-1,1:-1,1:-1]-section[1:-1,1:-1,1:-1])
                    for candidate in self.rank(operation,degree.ravel()):
                        wx,wy,wz=np.unravel_index(candidate,(size,)*3)
                        point=(wx+1,wy-slab*width+1,wz+1)
                        neighbors=np.count_nonzero(section[tuple((PAIR_OFFSETS+point).T)])
                        if neighbors==0 or (operation==1 and (neighbors<2 or self.use.sum()>=growth)):
                            continue
                        if operation==-1 and not preserves_local_connectivity(section,point):
                            continue
                        benefit,hit,spill=self.silhouette_gain(np.array([candidate]),operation)
                        perimeter=(6-2*neighbors)*operation
                        if benefit[0]-self.weight*perimeter<=.000025:
                            continue
                        self.hit+=hit[0]
                        self.spill+=spill[0]
                        np.add.at(self.count,self.mapping[candidate].ravel(),operation)
                        section[point]=operation==1
                        self.use[candidate]=operation==1
                        changes+=1
                pool[:,low:high,:]=section[:,1:-1,:]
            if not changes:
                break
            self.steps+=changes
            values=metrics(self.mask(),self.reference).tolist()
            row=dict(round=round_id+1,changes=changes,voxels=int(self.use.sum()),iou=values)
            sweep.append(row)
            print(json.dumps(row),flush=True)
        return sweep


def run(model,out,passes,tensions,distance=0.,robust=False):
    info=json.loads(model.with_suffix('.json').read_bytes())
    if any(axis!=1 for axis,_,_ in info['moves']):
        raise ValueError('Only independent slabs rotating on the shared light axis are supported.')
    with np.load(model) as data:
        points,aim=data['points'],data['targets']
    n=info['n']
    full=lattice(n)
    course=poses(full,n,info['moves'])
    angle=tuple(info['fit_tilt'])
    sources=(distance,distance*.89,distance*1.11) if robust else (distance,)
    marks=[(distance_value,k) for distance_value in sources for k in info['checkpoints']]
    requirements=np.tile(aim,(len(sources),1,1))
    mapping=[]
    for phase,(position,k) in enumerate(marks):
        ids,_=map_points(course[k],n,position,'box',angle)
        mapping.append(np.where(ids<n*n,ids+phase*n*n,len(marks)*n*n).reshape(-1,len(full)).T)
    mapping=np.stack(mapping,axis=1)
    body=np.zeros(len(full),dtype=bool)
    body[np.ravel_multi_index((points+n//2).T,(n,)*3)]=True
    radial=np.hypot(full[:,0],full[:,2])
    permitted=radial>=1.70
    w=n//3
    locked=(radial<=3.45)&(np.abs((full[:,1]+w//2)%w-w//2)<=2)&body
    records=[]
    out.mkdir(parents=True,exist_ok=True)
    for name,tension in zip(('exact','smooth','solid'),tensions):
        fit=OpticalSlab(mapping,requirements,body,locked,permitted,n,tension)
        baseline=metrics(fit.mask(),requirements).tolist()
        trace=fit.work(passes,round(1.13*body.sum()))
        diff=fit.use.reshape((n,)*3)
        assert all(ndimage.label(group)[1]==1 for group in np.split(diff,3,axis=1))
        assert int(np.min(fit.count))>=0
        np.testing.assert_array_equal(fit.count,np.bincount(mapping[fit.use].ravel(),minlength=requirements.size+1))
        np.testing.assert_allclose(metrics(fit.mask(),requirements),fit.hit/(fit.goal+fit.spill))
        final=full[fit.use]
        shadow=fit.mask()[:len(aim)]
        depth,checks=depth_audit(final,n)
        ordered=poses(final,n,info['moves'])
        projection=np.stack([project(ordered[i],n) for i in info['checkpoints']])
        wall=metrics(shadow,aim).tolist()
        details=dict(name=name,started_iou=baseline,nominal_iou=wall,
                     source_distances=sources,optimized_at_distances=metrics(fit.mask(),requirements).tolist(),
                     connected_slabs=3,kept_common_hub=True,changed_voxels=int(np.count_nonzero(fit.use^body)),
                     solid_voxels=len(final),tension=tension,steps=fit.steps,rounds=trace)
        detail=dict(info,optical_slab_refinement=details,depth_states=checks)
        if distance:
            detail.update(point_iou=wall,point_fit=dict(distance=distance,tilt=angle))
        else:
            detail['directional_iou']=wall
        projection_key='point_shadows' if distance else 'directional_shadows'
        destination=out/name
        np.savez_compressed(destination,points=final,targets=aim,shadows=projection,depth_shadows=depth,
                            **{projection_key:shadow})
        destination.with_suffix('.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
        records.append(details)
    (out/'report.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--rounds',type=int,default=36)
    parser.add_argument('--surface-cost',nargs=3,type=float,default=(.000015,.000075,.00014))
    parser.add_argument('--point-distance',type=float,default=0.)
    parser.add_argument('--robust',action='store_true')
    args=parser.parse_args()
    if args.point_distance and args.point_distance<2.3:
        parser.error('The light should be at least 2.3 sculpture widths away.')
    if args.robust and not args.point_distance:
        parser.error('Give the close light distance for a multi-distance fit.')
    run(args.model,args.out,args.rounds,args.surface_cost,args.point_distance,args.robust)
