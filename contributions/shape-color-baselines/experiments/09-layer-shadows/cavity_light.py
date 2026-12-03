"""Estimate diffuse self-occlusion inside each independently turning part."""

import numpy as np
from scipy import ndimage


def visibility(vertices,normal,occupancy,n,strength):
    width=n//3
    inside=occupancy.astype(np.float32)
    reference=np.where((abs(normal[:,2])<.84)[:,None],[[0,0,1]],[[1,0,0]])
    across=np.cross(normal,reference)
    across/=np.linalg.norm(across,axis=1,keepdims=True).clip(1e-8)
    secondary=np.cross(normal,across)
    home=np.floor(np.clip(vertices+n/2,0,n-1e-5)/width).astype(np.int16)
    blocked=np.zeros(len(vertices),dtype=np.float32)
    for i in range(16):
        angle=np.pi*(3-np.sqrt(5))*(i+.25)
        ratio=np.sqrt((i+.5)/16.)
        z=np.sqrt(1-ratio**2)
        direction=z*normal+ratio*(np.cos(angle)*across+np.sin(angle)*secondary)
        closest=np.zeros(len(vertices),dtype=np.float32)
        for distance in (1.22,1.96,2.92,4.38,6.35):
            sample=vertices+distance*direction
            in_part=(np.floor((sample+n/2)/width)==home).all(axis=1)
            matter=ndimage.map_coordinates(inside,(sample+n//2).T,order=1,mode='constant',cval=0)
            visibility_decay=1./(1+.045*distance**1.5)
            closest=np.maximum(closest,in_part*matter*visibility_decay)
        blocked+=closest/16
    return 1-strength*blocked.clip(0,1)
