"""Write an animated glTF binary with one rigid node per occupied slot."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from render import FPS, PALETTE, edit_timing
from rounded import rounded_surface
from search import layer_mask, poses


class Buffer:
    def __init__(self):
        self.bytes = bytearray()
        self.views = []
        self.accessors = []

    def add(self, array, kind, bounds=False):
        array = np.asarray(array, dtype="<f4")
        content = array.tobytes()
        view = dict(buffer=0, byteOffset=len(self.bytes), byteLength=len(content))
        self.bytes.extend(content)
        row = dict(bufferView=len(self.views), componentType=5126, count=len(array), type=kind)
        if bounds:
            row.update(min=np.atleast_1d(array.min(axis=0)).tolist(),
                       max=np.atleast_1d(array.max(axis=0)).tolist())
        self.views.append(view)
        self.accessors.append(row)
        return len(self.accessors)-1


def timeline(centers,n,moves,checkpoints,timing=None):
    motion, rest, _, _ = edit_timing(checkpoints,len(moves),timing)
    ticks = [0]
    locations = [centers.copy()]
    orientations = [np.repeat([[0.,0.,0.,1.]],len(centers),axis=0)]
    current = centers.copy()
    cumulative = Rotation.identity(len(centers))
    origin_states = poses(centers,n,moves)
    for i,(axis,layer,sign) in enumerate(moves):
        start = ticks[-1]+rest[i]-1
        if start>ticks[-1]:
            ticks.append(start)
            locations.append(current.copy())
            orientations.append(cumulative.as_quat())
        active = layer_mask(current,n,axis,layer)
        for frame in range(1,motion[i]+2):
            fraction = frame/(motion[i]+1)
            angle = (3*fraction**2-2*fraction**3)*sign*np.pi/2
            axes = np.eye(3)[axis]*angle
            twist = Rotation.from_rotvec(np.where(active[:,None],axes,0.))
            locations.append(twist.apply(current))
            orientations.append((twist*cumulative).as_quat())
            ticks.append(start+frame)
        cumulative = twist*cumulative
        current = locations[-1] = origin_states[i+1].copy()
    ticks.append(ticks[-1]+rest[-1])
    locations.append(current.copy())
    orientations.append(cumulative.as_quat())
    turns = np.stack(orientations)
    for i in range(1,len(turns)):
        invert = (turns[i-1]*turns[i]).sum(axis=-1)<0
        turns[i,invert] *= -1
    return np.asarray(ticks)/FPS, np.stack(locations), turns


def export(model,out,signed,smooth=None,protect_thin=False,timing_mode=None,clearance=None,solid_slabs=False):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as archive:
        if solid_slabs:
            if any(axis!=1 for axis,_,_ in info["moves"]):
                raise ValueError("A solid depth slab can only rotate around its own shaft.")
            from continuous import solid_slab_surface
            vertices,normal,color,tags = solid_slab_surface(archive["points"],n,.18 if clearance is None else clearance,
                                                            .40 if smooth is None else smooth,protect_thin=protect_thin,
                                                            sampled_fields=archive.get('slab_fields'))
        elif signed:
            from continuous import volume_surface
            vertices,normal,color,tags = volume_surface(archive["points"],n,.11 if clearance is None else clearance,
                                                       .31 if smooth is None else smooth,
                                                       protect_thin=protect_thin)
        else:
            vertices,normal,color,tags = rounded_surface(archive["points"],n,.14 if clearance is None else clearance,
                                                        .46 if smooth is None else smooth)
    centers = np.unique(tags,axis=0)
    time,locations,angles = timeline(centers,n,info["moves"],info["checkpoints"],timing_mode or info.get("timing"))
    size = 1/n
    buffer = Buffer()
    timing = buffer.add(time,"SCALAR",bounds=True)
    samplers,channels,meshes,nodes = [],[],[],[]
    for i,center in enumerate(centers):
        active = np.all(tags==center,axis=1)
        triangle = vertices[active,:3,:]
        normals = normal[active]
        # Make normal directions agree with glTF's counter-clockwise winding.
        reverse = np.sum(np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])*normals,axis=1)<0
        triangle[reverse] = triangle[reverse][:,[0,2,1]]
        coords = (triangle-center).reshape(-1,3)*size
        normals = np.repeat(normals,3,axis=0)
        coords_id = buffer.add(coords,"VEC3",bounds=True)
        normal_id = buffer.add(normals,"VEC3")
        material = int(color[active][0])
        meshes.append(dict(primitives=[dict(attributes=dict(POSITION=coords_id,NORMAL=normal_id),
                                            material=material)]))
        node = dict(name=f"Piece group {i+1:02d}",mesh=i,translation=(center*size).tolist())
        nodes.append(node)
        for target,data,kind in (("translation",locations[:,i]*size,"VEC3"),
                                 ("rotation",angles[:,i],"VEC4")):
            streams = buffer.add(data,kind)
            channels.append(dict(sampler=len(samplers),target=dict(node=i,path=target)))
            samplers.append(dict(input=timing,output=streams,interpolation="LINEAR"))
    # Physics uses Z up. glTF uses Y up, so a root carries the conversion.
    nodes.append(dict(name="Layer sculpture",children=list(range(len(centers))),
                      rotation=Rotation.from_euler("x",-np.pi/2).as_quat().tolist()))
    gltf = dict(asset=dict(version="2.0",generator="CreativeGen E09"), buffers=[dict(byteLength=len(buffer.bytes))],
                bufferViews=buffer.views,accessors=buffer.accessors,meshes=meshes,nodes=nodes,
                scenes=[dict(nodes=[len(centers)])],scene=0,animations=[dict(name="Kinetic study",samplers=samplers,
                                                                           channels=channels)])
    gltf["materials"] = [dict(name=name,pbrMetallicRoughness=dict(baseColorFactor=[*(rgb/255)**2.2,1],
                                                                 metallicFactor=.18,roughnessFactor=.53))
                         for name,rgb in zip(("Blue ceramic","Terracotta","Light clay"),PALETTE)]
    header = json.dumps(gltf,separators=(",",":")).encode("utf-8")
    header += b" "*((-len(header))%4)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("wb") as file:
        file.write(struct.pack("<4sII",b"glTF",2,28+len(header)+len(buffer.bytes)))
        file.write(struct.pack("<I4s",len(header),b"JSON"))
        file.write(header)
        file.write(struct.pack("<I4s",len(buffer.bytes),b"BIN\x00"))
        file.write(buffer.bytes)
    print(json.dumps(dict(slot_nodes=len(centers), triangles=len(vertices),
                          animation_channels=len(channels), duration=float(time[-1]))))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    surface = parser.add_mutually_exclusive_group()
    surface.add_argument("--signed",action="store_true")
    surface.add_argument("--solid-slabs",action="store_true")
    parser.add_argument("--smooth",type=float)
    parser.add_argument("--clearance",type=float)
    parser.add_argument("--protect-thin",action="store_true")
    parser.add_argument("--timing",choices=("tour","deliberate"))
    args = parser.parse_args()
    if args.protect_thin and not (args.signed or args.solid_slabs):
        parser.error("--protect-thin requires a signed surface")
    export(args.model,args.out,args.signed,args.smooth,args.protect_thin,args.timing,args.clearance,args.solid_slabs)
