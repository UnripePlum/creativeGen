"""Show two actual optical projections in a room with perpendicular walls."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from continuous import volume_surface
from render import Scene, e04, transform
from search import layer_mask, rotate


class CornerRoom(Scene):
    def prepare_canvas(self):
        n = self.n
        self.corner = 2.20*n
        self.wall = self.corner
        self.ppu = self.height/(2.42*n)
        self.focal_x,self.focal_z = 0.,.04*n
        yaw,pitch = np.deg2rad([-45,9.2])
        self.right = np.array([np.cos(yaw),-np.sin(yaw),0])
        self.forward = np.array([np.sin(yaw)*np.cos(pitch),np.cos(yaw)*np.cos(pitch),-np.sin(pitch)])
        self.up = np.cross(self.right,self.forward)
        self.basis = np.stack((self.right,self.up,self.forward),axis=1)
        w,h = self.width,self.height
        u = (np.arange(w)+.5-w/2)/self.ppu
        v = self.focal_z-(np.arange(h)+.5-h/2)/self.ppu
        plane = u[None,:,None]*self.right+v[:,None,None]*self.up
        far = (self.corner-plane[...,1])/self.forward[1]
        flank = (-self.corner-plane[...,0])/self.forward[0]
        ground = (self.floor-plane[...,2])/self.forward[2]
        rear_mask = (far<=flank)&(far<=ground)
        side_mask = (flank<far)&(flank<=ground)
        self.canvas_depth = np.minimum(np.minimum(far,flank),ground)
        xyz = plane + self.canvas_depth[...,None]*self.forward
        layers = []
        base = np.zeros((h,w,3),dtype=np.float32)+[18.,25.,29.]
        for wall_index,view in enumerate((rear_mask,side_mask)):
            coordinate = xyz[...,wall_index]
            signal = np.exp(-2.0*((coordinate/(.82*n))**2+((xyz[...,2]-.04*n)/(.9*n))**2))
            tint = [191,159,114] if wall_index==0 else [124,173,182]
            base[view] += np.asarray(tint)*signal[view,None]
            columns = np.rint((coordinate-self.light_origin[0])*self.light_step).astype(int)
            rows = np.rint((self.light_origin[1]-xyz[...,2])*self.light_step).astype(int)
            active = view&(columns>=0)&(columns<self.light_size)&(rows>=0)&(rows<self.light_size)
            layers.append((active,rows[active],columns[active]))
        plate = np.exp(-.5*(xyz[...,0]**2+xyz[...,1]**2)/n**2)
        base[~(rear_mask|side_mask)] += plate[~(rear_mask|side_mask),None]*[14,19,20]
        self.room = (base+np.random.default_rng(814).normal(0,.97,(h,w,1))).clip(0,255).astype(np.uint8)
        self.receivers = layers

    def cast(self,faces,normal):
        world = faces.reshape(-1,3)
        art = self.room.copy()
        masks = []
        for source,receiver in enumerate(self.receivers):
            xy = world[:,source]
            front = world[:,1] if source==0 else -world[:,0]
            light = np.stack(((xy-self.light_origin[0])*self.light_step,
                              (self.light_origin[1]-world[:,2])*self.light_step,front),axis=1)
            depth,_ = e04.rasterize(light,self.tri,self.light_size,self.light_size)
            shadow = depth<self.corner
            yes,y,x = receiver
            alpha = ndimage.gaussian_filter(shadow.astype(np.float32),self.light_step*.3)[y,x,None]
            art[yes] = (art[yes]*(1-.89*alpha)+alpha*[2,4,6]).astype(np.uint8)
            self.shadow = shadow
            masks.append(self.wall_mask())
        coords = world@self.basis
        coords[:,0] = coords[:,0]*self.ppu+self.width/2-.5
        coords[:,1] = (self.focal_z-coords[:,1])*self.ppu+self.height/2-.5
        depth,index = e04.rasterize(coords,self.tri,self.width,self.height)
        mask = depth<self.canvas_depth
        selected = index[mask]//2
        normals = normal[selected]
        warm = np.maximum(0,normals@[.09,-.95,.28])
        cool = np.maximum(0,normals@[.90,.09,.28])
        glint = np.maximum(0,normals@(-self.forward))**19
        material = np.array([[161,194,189],[173,138,111],[186,181,155]])[self.color[selected]]
        painted = material*(.20+.48*warm+.45*cool)[:,None]+glint[:,None]*[42,36,28]
        art[mask] = painted.clip(0,255).astype(np.uint8)
        image = Image.fromarray(art).resize(self.size,Image.Resampling.BOX)
        return image,masks


def study(model,out,size):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as data:
        faces,normal,colors,tags = volume_surface(data["points"],n,.11,.31)
        front,side = data["shadows"],data["side_shadow"]
        primary,secondary = data["targets"],data["side_target"]
    scene = CornerRoom(n,faces,normal,colors,size,2,"corner")
    out.mkdir(parents=True,exist_ok=True)
    table = []
    shots = []
    compare = lambda a,b:float((a&b).sum()/(a|b).sum())
    for i in range(len(info["moves"])+1):
        if i in info["checkpoints"]:
            j = info["checkpoints"].index(i)
            picture,(back,flank) = scene.cast(faces,normal)
            picture.save(out/f"pose-{i}.png")
            shots.append(picture.resize((640,360),Image.Resampling.LANCZOS))
            table.append(dict(pose=i,front_model_iou=compare(back,front[j]),front_target_iou=compare(back,primary[j]),
                              side_model_iou=compare(flank,side) if i==info["side_pose"] else None,
                              side_target_iou=compare(flank,secondary) if i==info["side_pose"] else None))
        if i<len(info["moves"]):
            axis,layer,sign = info["moves"][i]
            active = layer_mask(tags,n,axis,layer)
            faces,normal = transform(faces,normal,active,axis,sign*np.pi/2)
            tags[active] = np.rint(rotate(tags[active],axis,sign*np.pi/2))
    guide = Image.new("RGB",(640*len(shots),360))
    for j,pic in enumerate(shots):
        guide.paste(pic,(j*640,0))
    guide.save(out/"both-walls.png")
    (out/"render.json").write_text(json.dumps(table,indent=2),encoding="utf-8")
    print(json.dumps(table),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--size",nargs=2,type=int,default=(1600,900))
    a = p.parse_args()
    study(a.model,a.out,tuple(a.size))
