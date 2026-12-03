"""Make the clear cubic cells visible while the opaque Reef casts the wall shadow."""

from itertools import product

import numpy as np


CORNERS = np.array(list(product((-1,1),repeat=3)))
FACES = np.array(((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),
                  (0,2,6,4),(1,5,7,3)))
TINTS = np.array(((73,131,137),(120,181,177),(125,182,177),
                  (198,226,216),(68,116,119),(208,229,221)),dtype=float)


def cells(n, clearance):
    half = (n//3-clearance*.8)/2
    width = n//3
    tags = np.asarray(list(product((-width,0,width),repeat=3)),dtype=float)
    # Every carrier cell is cubic and belongs to the same grid as the Reef.
    surface = tags[:,None,None,:]+half*CORNERS[FACES][None,:,:,:]
    return surface.reshape((-1,4,3)),np.repeat(tags,6,axis=0)


def composite(scene,image,opaque_depth,surfaces,rasterize):
    field = scene.view_coordinates(surfaces.reshape(-1,3))
    quads = np.arange(len(field),dtype=np.int32).reshape(-1,4)
    triangles = quads[:,[0,1,2,0,2,3]].reshape(-1,3)
    depth, tags = rasterize(field,triangles,scene.width,scene.height)
    visible = depth <= np.minimum(opaque_depth,scene.canvas_depth)
    visible &= np.isfinite(depth) & (tags>=0)
    if not visible.any():
        return image

    faces = tags//2
    # Keep face outlines visible where two clear cells meet, even over an empty cavity.
    ids = np.where(visible,faces,-1)
    outline = np.zeros_like(visible)
    outline[:,1:] |= ids[:,1:] != ids[:,:-1]
    outline[1:,:] |= ids[1:,:] != ids[:-1,:]
    edge = outline[visible]
    facing = faces[visible]%len(TINTS)
    tint = TINTS[facing]
    weights = np.where(edge,.56,.18)[:,None]
    image[visible] = np.rint((1-weights)*image[visible] + weights*tint).astype(np.uint8)
    return image

