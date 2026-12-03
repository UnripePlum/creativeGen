"""Export the three connected relief parts and verify their closed mesh topology."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from continuous import solid_slab_surface, whole_slab_surface


def inspect(triangles):
    vertices,ids = np.unique(np.rint(triangles.reshape(-1,3)*1e5).astype(np.int64),axis=0,return_inverse=True)
    xy = ids.reshape(-1,3)
    pairs = np.stack([xy[:,[0,1]],xy[:,[1,2]],xy[:,[2,0]]],axis=1).reshape(-1,2)
    shared,uses = np.unique(np.sort(pairs,axis=1),axis=0,return_counts=True)
    graph = sparse.coo_matrix((np.ones(len(shared)),(shared[:,0],shared[:,1])),shape=(len(vertices),len(vertices)))
    count, _ = connected_components(graph,directed=False)
    volume = np.einsum("ij,ij->i",triangles[:,0],np.cross(triangles[:,1],triangles[:,2])).sum()/6

    flat = triangles[:,:,:2]
    next_corner = np.roll(flat,-1,axis=1)
    cross = flat[...,0]*next_corner[...,1]-flat[...,1]*next_corner[...,0]
    inside = (np.abs(cross.sum(axis=1))>1e-8)&((cross>=0).all(axis=1)|(cross<=0).all(axis=1))
    sides = next_corner-flat
    reach = -(flat*sides).sum(axis=2)/np.maximum(1e-10,(sides*sides).sum(axis=2))
    projection = flat+sides*np.clip(reach,0,1)[...,None]
    aperture_radius = 0. if np.any(inside) else float(np.linalg.norm(projection,axis=2).min())
    return dict(vertices=len(vertices),triangles=len(xy),surface_components=count,
                boundary_edges=int(np.sum(uses==1)),nonmanifold_edges=int(np.sum(uses>2)),
                signed_volume_mm3=float(volume),axis_open_radius_mm=aperture_radius,
                dimensions_mm=np.ptp(triangles.reshape(-1,3),axis=0).tolist())


def write(path,triangles):
    packed = np.empty(len(triangles),dtype=[("direction","<f4",(3,)),("triangle","<f4",(3,3)),("attributes","<u2")])
    normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    packed["direction"] = normal/np.maximum(1e-9,np.linalg.norm(normal,axis=1,keepdims=True))
    packed["triangle"] = triangles
    packed["attributes"] = 0
    with path.open("wb") as output:
        output.write(b"CreativeGen layered relief".ljust(80))
        output.write(struct.pack("<I",len(packed)))
        output.write(packed.tobytes())
    raw = path.read_bytes()
    assert struct.unpack_from("<I",raw,80)[0]==len(triangles) and len(raw)==84+50*len(triangles)
    decoded = np.frombuffer(raw,dtype=packed.dtype,offset=84)
    np.testing.assert_array_equal(decoded["triangle"],triangles.astype(np.float32))


def export(model,out,millimeters,solid=False):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as source:
        if solid:
            facets,normals,colors,tags = solid_slab_surface(source["points"],n,.18,.40,protect_thin=True,
                                                            sampled_fields=source.get('slab_fields'))
        else:
            facets,normals,colors,tags = whole_slab_surface(source["points"],n,.16,.31)
    out.mkdir(parents=True,exist_ok=True)
    reports = []
    for i,name in enumerate(("front","middle","rear")):
        active = colors==i
        triangles = facets[active,:3].copy().astype(np.float64)
        cross = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        opposite = np.einsum("ij,ij->i",cross,normals[active])<0
        triangles[opposite] = triangles[opposite][:,[0,2,1]]
        coordinates = triangles.reshape(-1,3)
        # Use the original slab plane as the print bed orientation.
        coordinates = np.column_stack((coordinates[:,0],-coordinates[:,2],coordinates[:,1]))
        coordinates[:,2] -= coordinates[:,2].min()
        triangles = coordinates.reshape(-1,3,3)*millimeters
        welded = np.rint(triangles*1e5).astype(np.int64)
        repeated = (welded==np.roll(welded,1,axis=1)).all(axis=2).any(axis=1)
        triangles = triangles[~repeated]
        props = inspect(triangles)
        props.update(part=name,center_y_grid=int(np.unique(tags[active,1]).item()),
                     dropped_zero_area_triangles=int(repeated.sum()))
        reports.append(props)
        write(out/f"{name}.stl",triangles)
    diag = dict(millimeters_per_grid_unit=millimeters,parts=reports,minimum_axis_open_radius_mm=min(p['axis_open_radius_mm'] for p in reports),
                topology_ok=all(p['surface_components']==1 and not p['boundary_edges'] and not p['nonmanifold_edges']
                                and p['signed_volume_mm3']>0 for p in reports))
    (out/"mesh-check.json").write_text(json.dumps(diag,indent=2),encoding="utf-8")
    print(json.dumps(diag),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--millimeters",type=float,default=1.5)
    parser.add_argument("--solid",action="store_true")
    args = parser.parse_args()
    export(args.model,args.out,args.millimeters,args.solid)
