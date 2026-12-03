"""Round the cutouts of each clock cubie within its rigid rotation slot."""

import numpy as np
from scipy import ndimage

from continuous import polygonize
from four_grid import CELLS


def rounded_cubies(indices, n, gap, radius, allowance=0.):
    side = n // CELLS
    tags = indices // side
    # Sample at voxel centers. Extending the field past the slot faces keeps
    # flats square while the signed surface rounds their cutout edges.
    start = -side/2 - 1.5
    coordinates = np.arange(side+4) + start
    axes = np.stack(np.meshgrid(coordinates, coordinates, coordinates, indexing="ij"))
    inner_box = (side-gap)/2 - np.abs(axes).max(axis=0)
    meshes, normals, pieces = [], [], []
    for cell in np.ndindex(CELLS, CELLS, CELLS):
        cell = np.asarray(cell)
        local = indices[np.all(tags == cell, axis=1)] - cell*side
        occupied = np.zeros((side,)*3, dtype=bool)
        occupied[tuple(local.T)] = True
        extended = np.pad(occupied, 2, mode="edge")
        solid = ndimage.distance_transform_edt(extended)
        field = solid - ndimage.distance_transform_edt(~extended) - np.where(extended, .5, -.5)
        rounded = ndimage.gaussian_filter(field, radius)
        # Retain the core of ribs that are only one or two voxels thick.
        support = ndimage.maximum_filter(solid, size=3)
        guard = np.clip((2.4-support)/1.4, 0., 1.)*.66
        rounded += guard*np.maximum(field-rounded, 0.) + allowance
        center = (cell+.5)*side - n/2
        result = polygonize(np.minimum(rounded, inner_box), 1., start, center, iso=.003)
        if result is None:
            raise ValueError(f"Rounding removed cubie {cell}")
        faces, normal = result
        # Isovalue ties at a voxel corner can yield zero-area triangles.
        area = np.linalg.norm(np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]), axis=1)
        keep = area > 1.e-7
        meshes.append(faces[keep])
        normals.append(normal[keep])
        pieces.append(np.broadcast_to(cell, (keep.sum(), 3)))
    return tuple(np.concatenate(items) for items in (meshes, normals, pieces))


def solid_tabs(tabs, indices, n, gap):
    """Keep the small baffles solid where the main mesh is rounded."""
    side=n//CELLS
    volume=np.zeros((n,)*3,dtype=bool)
    volume[tuple(indices.T)]=True
    boxes,cells=[],[]
    for tab in tabs:
        cell=tab//side
        center=tab+.5-n/2
        lo,hi=center-.52,center+.52
        for axis in range(3):
            for step in (-1,1):
                anchor=tab.copy()
                anchor[axis]+=step
                if (anchor//side==cell).all() and volume[tuple(anchor)]:
                    if step<0:
                        lo[axis]-=.24
                    else:
                        hi[axis]+=.24
        lo=np.maximum(lo,cell*side-n/2+gap/2)
        hi=np.minimum(hi,(cell+1)*side-n/2-gap/2)
        boxes.append((lo,hi))
        cells.append(cell)
    return box_mesh(np.asarray(boxes),np.asarray(cells))


def box_mesh(boxes, cells):
    faces,normals,tags=[],[],[]
    for (lo,hi),cell in zip(boxes,cells):
        for axis in range(3):
            u,v=(axis+1)%3,(axis+2)%3
            for side_code,extent in ((-1,lo),(1,hi)):
                quad=np.empty((4,3))
                quad[:,axis]=extent[axis]
                quad[:,u]=(lo[u],hi[u],hi[u],lo[u])
                quad[:,v]=(lo[v],lo[v],hi[v],hi[v])
                normal=np.zeros(3)
                normal[axis]=side_code
                faces.append(quad)
                normals.append(normal)
                tags.append(cell)
    return tuple(np.asarray(entries) for entries in (faces,normals,tags))
