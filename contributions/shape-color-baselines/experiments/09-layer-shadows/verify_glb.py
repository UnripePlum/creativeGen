"""Compare the exported glTF animation with the same rigid optical scene."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from continuous import solid_slab_surface, volume_surface
from render import FPS, edit_timing, transform
from search import layer_mask, rotate


def read_glb(path):
    data = path.read_bytes()
    magic,version,length = struct.unpack_from("<4sII",data)
    if (magic, version, length) != (b"glTF", 2, len(data)):
        raise ValueError("The binary glTF header or length is invalid")
    json_length,tag = struct.unpack_from("<I4s",data,12)
    assert tag == b"JSON"
    document = json.loads(data[20:20+json_length])
    bin_length,tag = struct.unpack_from("<I4s",data,20+json_length)
    payload = memoryview(data)[28+json_length:]
    assert tag == b"BIN\x00" and len(payload) == bin_length == document["buffers"][0]["byteLength"]
    return document,payload


def accessor(document,data,index):
    entry = document["accessors"][index]
    view = document["bufferViews"][entry["bufferView"]]
    widths = {"SCALAR":1,"VEC3":3,"VEC4":4}
    width = widths[entry["type"]]
    shift = view.get("byteOffset",0)+entry.get("byteOffset",0)
    assert entry["componentType"] == 5126 and shift % 4 == 0
    return np.frombuffer(data,dtype="<f4",count=entry["count"]*width,offset=shift).reshape(-1,width)


def verify(model, exported, out, smooth, protect_thin, style, clearance=None, solid_slabs=False):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as archive:
        extract, standard = (solid_slab_surface,.18) if solid_slabs else (volume_surface,.11)
        fields = {'sampled_fields':archive.get('slab_fields')} if solid_slabs else {}
        faces,normals,_,pieces = extract(archive["points"],n,standard if clearance is None else clearance,
                                         smooth,protect_thin=protect_thin,**fields)
    groups = np.unique(pieces,axis=0)
    doc,data = read_glb(exported)
    animation, = doc["animations"]
    parent, = doc["scenes"][doc["scene"]]["nodes"]
    children = doc["nodes"][parent]["children"]
    np.testing.assert_array_equal(children,np.arange(len(groups)))
    matrix = Rotation.from_quat(doc["nodes"][parent]["rotation"]).as_matrix()
    np.testing.assert_allclose(matrix,[[1,0,0],[0,0,1],[0,-1,0]],atol=1e-7)
    streams = [dict() for _ in groups]
    for channel in animation["channels"]:
        target = channel["target"]
        sample = animation["samplers"][channel["sampler"]]
        ticks = accessor(doc,data,sample["input"]).ravel()*FPS
        assert (np.diff(ticks) > 0).all()
        np.testing.assert_allclose(ticks,np.rint(ticks),atol=2e-4)
        streams[target["node"]][target["path"]] = (np.rint(ticks).astype(int),accessor(doc,data,sample["output"]))
    motion,rest,duration,_ = edit_timing(spec["checkpoints"],len(spec["moves"]),style or spec.get("timing"))
    offsets = np.r_[0,np.cumsum(np.asarray(motion)+rest[:-1])]
    centers = pieces.copy()
    world = []
    for i,node in enumerate(children):
        raw = doc["nodes"][node]
        np.testing.assert_allclose(np.array(raw["translation"])*n,groups[i],atol=2e-6)
        primitive, = doc["meshes"][raw["mesh"]]["primitives"]
        coords = accessor(doc,data,primitive["attributes"]["POSITION"])
        vertex_normals = accessor(doc,data,primitive["attributes"]["NORMAL"])
        assert len(coords) == len(vertex_normals) and len(coords)%3 == 0
        np.testing.assert_allclose(np.linalg.norm(vertex_normals,axis=1),1.,atol=3e-6)
        world.append(coords.reshape(-1,3,3).mean(axis=1)*n)

    def pose_error(tick, expected):
        error = []
        for group,raw,paths in zip(groups,world,streams):
            translations,positions = paths["translation"]
            turns,quaternions = paths["rotation"]
            np.testing.assert_array_equal(translations,turns)
            assert translations[-1] == duration
            frame = np.searchsorted(turns,tick)
            assert turns[frame] == tick
            transformed = Rotation.from_quat(quaternions[frame]).apply(raw) + positions[frame]*n
            original_slot = np.all(pieces==group,axis=1)
            ideal = expected[original_slot,:3].mean(axis=1)
            error.append(float(np.abs(transformed-ideal).max()))
        return max(error)

    errors = []
    intermediate = []
    for i,tick in enumerate(offsets):
        errors.append(pose_error(tick,faces))
        if i < len(motion):
            axis,layer,sign = spec["moves"][i]
            selected = layer_mask(centers,n,axis,layer)
            for step in sorted({1,max(1,motion[i]//2),motion[i]}):
                fraction=step/(1+motion[i])
                eased=fraction*fraction*(3-2*fraction)
                during,_=transform(faces,normals,selected,axis,sign*eased*np.pi/2)
                intermediate.append(pose_error(tick+rest[i]-1+step,during))
            faces,normals = transform(faces,normals,selected,axis,sign*np.pi/2)
            centers[selected] = np.rint(rotate(centers[selected],axis,sign*np.pi/2)).astype(centers.dtype)
    assert max([*errors,*intermediate]) < 1e-5
    report = dict(mesh_pieces=len(world),triangles=sum(map(len,world)),animation_channels=len(animation["channels"]),
                  duration_seconds=duration/FPS,anchors=len(offsets),max_axis_error_grid_units=max(errors),
                  error_by_anchor=errors,intermediate_poses=len(intermediate),
                  max_intermediate_error_grid_units=max(intermediate,default=0.0))
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("exported",type=Path)
    parser.add_argument("report",type=Path)
    parser.add_argument("--smooth",type=float,default=.31)
    parser.add_argument("--clearance",type=float)
    parser.add_argument("--solid-slabs",action="store_true")
    parser.add_argument("--protect-thin",action="store_true")
    parser.add_argument("--timing",choices=("tour","deliberate"))
    args = parser.parse_args()
    verify(args.model,args.exported,args.report,args.smooth,args.protect_thin,args.timing,args.clearance,args.solid_slabs)
