"""Relax a triangulated surface while retaining the slot clearance of the rigid parts."""

import numpy as np
from scipy import sparse


def relax(faces, normals, centers, extent, passes, limit,weights=None):
    if passes <= 0 or limit <= 0:
        raise ValueError('Surface relaxation needs positive passes and displacement limit.')
    corners=faces[:,:3].reshape(-1,3)
    coordinates=np.rint(corners*1e6).astype(np.int64)
    slot=np.repeat(centers,3,axis=0)
    _,first,mapping=np.unique(np.column_stack((coordinates,slot)),axis=0,
                               return_index=True,return_inverse=True)
    original=corners[first]
    core=slot[first]
    indices=mapping.reshape(-1,3)
    edges=np.concatenate([indices[:,[0,1]],indices[:,[1,2]],indices[:,[2,0]]])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    edges=edges[edges[:,0]!=edges[:,1]]
    a,b=np.concatenate((edges,edges[:,::-1])).T
    degree=np.bincount(a,minlength=len(original))
    averages=sparse.coo_matrix((1./degree[a],(a,b)),shape=(len(original),)*2).tocsr()
    anchor=degree==0
    mobility=np.ones(len(original)) if weights is None else weights(original,core)
    if mobility.shape!=(len(original),) or np.any((mobility<0)|(mobility>1)):
        raise ValueError('Surface mobility must be per vertex and lie between zero and one.')
    mobility[anchor]=0.
    work=original.copy()
    for _ in range(passes):
        for factor in (.50,-.52):
            direction=averages@work-work
            work+=factor*direction*mobility[:,None]
            delta=work-original
            work=original+delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True)/limit,1.)
            work=np.clip(work,core-extent,core+extent)

    before=original[indices]
    before=np.cross(before[:,1]-before[:,0],before[:,2]-before[:,0])
    before_area=np.linalg.norm(before,axis=1)
    trusted=before_area>1e-5
    # Leave a vertex at its old position if its move inverted an incident face.
    for _ in range(12):
        triangle=work[indices]
        after=np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
        preserved=np.einsum('nc,nc->n',before,after)>=.02*before_area**2
        if (preserved|~trusted).all():
            break
        invalid=np.unique(indices[~preserved&trusted])
        work[invalid]=original[invalid]
    else:
        raise ValueError('Relaxation could not maintain the local triangle orientation.')
    orientation=np.sign(np.einsum('nc,nc->n',before,normals))
    unit=after/np.maximum(np.linalg.norm(after,axis=1,keepdims=True),1e-10)
    normals=np.where((trusted&(orientation!=0))[:,None],unit*orientation[:,None],normals)
    return triangle[:,[0,1,2,2]],normals
