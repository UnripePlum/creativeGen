"""Round the surface of each rigid fragment using an isosurface over its own voxels."""

import numpy as np
from scipy import ndimage

CORNERS = np.array([(0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)])
TETS = ((0,1,3,7),(0,3,2,7),(0,2,6,7),(0,6,4,7),(0,4,5,7),(0,5,1,7))


def triangles(field, threshold):
    edges = tuple(slice(0,-1) if o==0 else slice(1,None) for o in (0,1))
    grid = np.stack([field[tuple(edges[o] for o in corner)] for corner in CORNERS],axis=-1)
    boundary = np.argwhere((grid.max(axis=-1)>threshold)&(grid.min(axis=-1)<threshold))
    values = grid[tuple(boundary.T)]
    for tet in TETS:
        pos = boundary[:,None,:]+CORNERS[np.array(tet)][None]
        val = values[:,tet]
        case = ((val>=threshold)*[1,2,4,8]).sum(axis=1)
        for code in range(1,15):
            active = case==code
            if not active.any():
                continue
            inside = [k for k in range(4) if code & (1<<k)]
            outside = [k for k in range(4) if not code & (1<<k)]
            if len(inside)==2:
                segments = [(inside[0],outside[0]),(inside[0],outside[1]),
                            (inside[1],outside[1]),(inside[1],outside[0])]
            else:
                segments = [(a,b) for a in inside for b in outside]
            position,weight = pos[active],val[active]
            a,b = np.array(segments).T
            t = (threshold-weight[:,a])/(weight[:,b]-weight[:,a])
            verts = position[:,a]+t[:,:,None]*(position[:,b]-position[:,a])
            yield verts[:,[0,1,2]]
            if len(segments)==4:
                yield verts[:,[0,2,3]]


def rounded_surface(points,n,clearance,sigma):
    slot = n//3
    ids = (points+n//2)//slot
    origin = (ids-1)*slot
    offset = slot//2+3
    faces,normals,colors,tags = [],[],[],[]
    for cell in np.unique(ids,axis=0):
        kept = np.all(ids==cell,axis=1)
        center = origin[kept][0]
        occupied = np.zeros((slot+6,)*3,np.float32)
        occupied[tuple((points[kept]-center+offset).T)] = 1
        scalar = ndimage.gaussian_filter(occupied,sigma)
        pieces = list(triangles(scalar,.47))
        if not pieces:
            continue
        mesh = np.concatenate(pieces)
        mid = mesh.mean(axis=1)
        direction = -np.stack([ndimage.map_coordinates(v,mid.T,order=1)
                               for v in np.gradient(scalar)],axis=1)
        direction /= np.maximum(1e-6,np.linalg.norm(direction,axis=1,keepdims=True))
        # Constrain the smoothed surface to its cell. This gives the same rigid
        # clearance throughout the face turn and avoids gaps closing mid-turn.
        mesh = np.clip(mesh-offset,-slot*.5,slot*.5)
        mesh = center + mesh*(1-clearance/slot)
        faces.append(mesh[:,[0,1,2,2]])
        normals.append(direction)
        colors.append(np.full(len(mesh),cell[1]))
        tags.append(np.repeat(center[None],len(mesh),axis=0))
    return np.concatenate(faces),np.concatenate(normals),np.concatenate(colors),np.concatenate(tags)
