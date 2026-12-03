"""Accumulate the path length of collimated light through opaque mesh boundaries."""

import numpy as np


def thickness(lightspace,triangles,inward,side,weights=None):
    """Sum exit depths minus entry depths. A ray can cross several parts."""
    triangles = lightspace[triangles].copy()
    # A subpixel offset avoids counting both sides of shared triangle edges.
    triangles[...,:2] -= [.037,.071]
    origin = triangles[:,0]
    a,b = triangles[:,1]-origin,triangles[:,2]-origin
    area = a[:,0]*b[:,1]-a[:,1]*b[:,0]
    sign = np.sign(area)*np.where(inward,-1,1)
    width,height = (side,side) if isinstance(side,int) else side
    lower_x,lower_y = np.maximum(0,np.ceil(triangles[...,:2].min(axis=1)).astype(int)).T
    upper_x,upper_y = np.minimum([width-1,height-1],np.floor(triangles[...,:2].max(axis=1)).astype(int)).T
    candidates = np.flatnonzero((np.abs(area)>1e-8)&(upper_x>=lower_x)&(upper_y>=lower_y))
    shape = (width*height,weights.shape[1]) if weights is not None else (width*height,)
    result = np.zeros(shape,dtype=np.float32)
    for at in range(0,len(candidates),448):
        rows = candidates[at:at+448]
        lo_x,lo_y = lower_x[rows],lower_y[rows]
        hi_x,hi_y = upper_x[rows],upper_y[rows]
        col = lo_x[:,None,None]+np.arange(np.max(hi_x-lo_x)+1)[None,None,:]
        row = lo_y[:,None,None]+np.arange(np.max(hi_y-lo_y)+1)[None,:,None]
        x,y = col-origin[rows,0,None,None],row-origin[rows,1,None,None]
        u = (x*b[rows,1,None,None]-y*b[rows,0,None,None])/area[rows,None,None]
        v = (y*a[rows,0,None,None]-x*a[rows,1,None,None])/area[rows,None,None]
        hit = (col<=hi_x[:,None,None]) & (row<=hi_y[:,None,None]) & (u>=0) & (v>=0) & (u+v<1)
        depth = origin[rows,2,None,None]+u*a[rows,2,None,None]+v*b[rows,2,None,None]
        values = depth*sign[rows,None,None]
        pixel = (row*width+col)[hit]
        if weights is None:
            np.add.at(result,pixel,values[hit])
        else:
            pigment = weights[rows[np.nonzero(hit)[0]]]
            np.add.at(result,pixel,values[hit,None]*pigment)
    return result.reshape((height,width,*shape[1:]))
