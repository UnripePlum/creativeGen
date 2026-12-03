"""Load a compiled equivalent of the NumPy triangle rasterizer."""

import ctypes

import numpy as np


def build_raster(library):
    raster = ctypes.CDLL(str(library.resolve())).cube_raster
    nd = np.ctypeslib.ndpointer
    raster.argtypes = (nd(np.float64,flags="C_CONTIGUOUS"),nd(np.int32,flags="C_CONTIGUOUS"),
                       ctypes.c_int,ctypes.c_int,ctypes.c_int,nd(np.int64,flags="C_CONTIGUOUS"))
    raster.restype = None

    def draw(vertices,triangles,width,height):
        vertices = np.ascontiguousarray(vertices,dtype=np.float64)
        triangles = np.ascontiguousarray(triangles,dtype=np.int32)
        nearest = np.empty((height,width),dtype=np.int64)
        raster(vertices,triangles,len(triangles),width,height,nearest)
        stride = len(triangles)+1
        depth = np.where(nearest==np.iinfo(np.int64).max,np.inf,(nearest//stride)/1.e6)
        return depth,(nearest%stride).astype(np.int32)

    return draw
