"""Generate curved continuous relief surfaces from the fitted layer projections."""

from itertools import product

import numpy as np
from scipy import ndimage

from detail_orbits import list_layers
from rounded import triangles


def polygonize(surface,step,start,center,iso=0.):
    chunks = list(triangles(surface.astype(np.float32),iso))
    if not chunks:
        return None
    local = np.concatenate(chunks)
    where = local.mean(axis=1)
    normal = -np.stack([ndimage.map_coordinates(q,where.T,order=1)
                        for q in np.gradient(surface)],axis=1)
    normal /= np.maximum(1e-6,np.linalg.norm(normal,axis=1,keepdims=True))
    coords = local*step+start+center
    return coords[:,[0,1,2,2]], normal


def volume_surface(points,n,clearance,level,sample=2,protect_thin=False):
    """Cross-axis relief with a signed surface per rigid slot, sampled above voxel resolution."""
    slot = n//3
    begin = -slot*.5-1.
    grid = np.arange(int((slot+2)*sample)+1)/sample+begin
    position = np.stack(np.meshgrid(grid,grid,grid,indexing="ij"))
    physical_extent = slot*.5-clearance*.5-np.abs(position).max(axis=0)
    cells = (points+n//2)//slot
    faces,normals,palette,centers = [],[],[],[]
    for cell in np.unique(cells,axis=0):
        center = (cell-1)*slot
        relevant = np.all(cells==cell,axis=1)
        mask = np.zeros((slot+4,)*3,dtype=bool)
        offset = slot//2+2
        mask[tuple((points[relevant]-center+offset).T)] = True
        inner = ndimage.distance_transform_edt(mask)
        distance = inner-ndimage.distance_transform_edt(~mask)
        distance -= np.where(mask,.5,-.5)
        # Resample each signed solid before smoothing. Eased surfaces remain
        # bounded by the same physical clearance throughout the turn.
        field = ndimage.map_coordinates(distance,position+offset,order=1,mode="nearest")
        if level:
            softened = ndimage.gaussian_filter(field,level*sample)
            if protect_thin:
                # Thin features lose an entire light ray under uniform smoothing.
                # Use local thickness to retain the narrow core and soften its edge.
                thick = ndimage.maximum_filter(inner,size=3)
                support = ndimage.map_coordinates(thick,position+offset,order=1,mode="nearest")
                preservation = np.clip((2.45-support)/1.6,0,1)*.88
                softened += preservation*np.maximum(field-softened,0)
            field = softened
        field = np.minimum(field,physical_extent)
        mesh = polygonize(field,1/sample,begin,center)
        if mesh is None:
            continue
        mapped,normal = mesh
        faces.append(mapped)
        normals.append(normal)
        palette.append(np.full(len(mapped),cell[1]))
        centers.append(np.repeat(center[None],len(mapped),axis=0))
    return tuple(np.concatenate(rows) for rows in (faces,normals,palette,centers))


def field_surface(field,n,clearance,sample=2):
    """Extract the learned zero surface inside the same rigid slot boundaries."""
    if field.shape!=(n,n,n) or not np.isfinite(field).all():
        raise ValueError('The implicit sculpture needs one finite signed value per lattice position.')
    width=n//3
    begin = -width*.5-1.
    grid=np.arange(int((width+2)*sample)+1)/sample+begin
    position=np.stack(np.meshgrid(grid,grid,grid,indexing='ij'))
    seams=width*.5-clearance*.5-np.abs(position).max(axis=0)
    pieces,palette,tags,normals=[],[],[],[]
    for cell in product(range(3),repeat=3):
        section=tuple(slice(i*width,(i+1)*width) for i in cell)
        if not (field[section]>0).any():
            continue
        center=(np.asarray(cell)-1)*width
        solid=ndimage.map_coordinates(field,position+center[:,None,None,None]+n//2,
                                      order=1,mode='constant',cval=-1.)
        cut=polygonize(np.minimum(solid,seams),1/sample,begin,center)
        if cut is not None:
            mesh,normal=cut
            pieces.append(mesh)
            normals.append(normal)
            tags.append(np.repeat(center[None],len(mesh),axis=0))
            palette.append(np.full(len(mesh),cell[1]))
    if not pieces:
        raise ValueError('The generated field does not contain a closed surface.')
    return tuple(np.concatenate(rows) for rows in (pieces,normals,palette,tags))


def continuous_surface(points,n,clearance,level,sample=2):
    slot = n//3
    span = int((slot+2)*sample)+1
    start = -slot*.5-1
    grid = np.arange(span)/sample+start
    x,y,z = np.meshgrid(grid,grid,grid,indexing="ij",sparse=True)
    palette = []
    pieces = []
    normals = []
    centers = []
    slivers = list_layers(points,n)
    for ix,iy,iz in product((-1,0,1),repeat=3):
        center = np.array([ix,iy,iz])*slot
        silhouette = slivers[iy+1]
        xa,za = center[0]+n//2, n//2-center[2]
        r = slot//2
        tile = silhouette[za-r:za+r+1,xa-r:xa+r+1]
        if not np.any(tile):
            continue
        mask = np.pad(tile,2)
        signed = ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)
        signed -= np.where(mask,.49,-.49)
        xx,zz = np.broadcast_arrays(x[:,0,:],z[:,0,:])
        fine = ndimage.map_coordinates(signed, np.stack((r+2-zz,r+2+xx)), order=1,mode="nearest")
        u = (x+center[0])/n
        v = (z+center[2])/n
        lift = slot*.26*np.sin(u*8.1+v*2.8+iy)*np.cos(v*7.7+u*4.5+iy*.8)
        thickness = slot*.32
        if level:
            # Suppress the terrace profile left by rounding a binary voxel volume.
            fine = ndimage.gaussian_filter(fine,sigma=(level*sample,level*sample))
        depth = 1.45*((y-lift)/thickness)**2
        surface = np.minimum(fine[:,None,:]-depth,slot*.5-clearance*.5-np.abs(y))
        surface = np.minimum(surface,slot*.5-clearance*.5-np.maximum(np.abs(x),np.abs(z)))
        mesh = polygonize(surface,1/sample,start,center)
        if mesh is None:
            continue
        local,normal = mesh
        pieces.append(local)
        normals.append(normal)
        palette.append(np.full(len(local),iy+1))
        centers.append(np.repeat(center[None],len(local),axis=0))
    return tuple(np.concatenate(rows) for rows in (pieces,normals,palette,centers))


def whole_slab_surface(points,n,clearance,level,sample=2):
    """Curve one uninterrupted relief per light-axis slice; each turns independently."""
    layers = list_layers(points,n)
    thickness = n//3
    d0 = (-n/2-1,-thickness/2-1,-n/2-1)
    x,y,z = np.meshgrid(*(np.arange(round((width+2)*sample)+1)/sample+start
                         for width,start in zip((n,thickness,n),d0)),indexing="ij",sparse=True)
    px,pz = np.broadcast_arrays(x[:,0,:],z[:,0,:])
    radius = np.hypot(px,pz)/n
    packed = []
    for i,mask in enumerate(layers):
        if not mask.any():
            continue
        center = np.array([0,(i-1)*thickness,0])
        raw = np.pad(mask,2)
        distance = ndimage.distance_transform_edt(raw)-ndimage.distance_transform_edt(~raw)
        distance -= np.where(raw,.49,-.49)
        field = ndimage.map_coordinates(distance,np.stack((n//2+2-pz,n//2+2+px)),order=1,mode="nearest")
        if level:
            field = ndimage.gaussian_filter(field,level*sample)
        fold = .16*thickness*np.sin(px/n*9+i*.76)*np.cos(pz/n*7.4-i*.81)
        depth = thickness*(.28-.07*radius)
        taper = 1.8*((y-fold[:,None,:])/depth[:,None,:])**2
        surface = np.minimum(field[:,None,:]-taper,thickness/2-clearance/2-np.abs(y))
        mesh,normal = polygonize(surface,1/sample,np.array(d0),center)
        packed.append((mesh,normal,np.full(len(mesh),i),np.repeat(center[None],len(mesh),axis=0)))
    return tuple(np.concatenate(group) for group in zip(*packed))


def solid_slab_surface(points,n,clearance,level,sample=2,protect_thin=False,sampled_fields=None):
    """Mesh a volumetric sculpture whose only separations are the three depth layers."""
    width = n // 3
    spans = (n,width,n)
    start = -np.asarray(spans,dtype=float)*.5-1
    axis = [np.arange((length+2)*sample+1)/sample+left for length,left in zip(spans,start)]
    coordinates = np.stack(np.meshgrid(*axis,indexing='ij'))
    clearance_field = width*.5-clearance*.5-np.abs(coordinates[1])
    origin = np.asarray(spans)//2+2
    slabs = (points[:,1]+n//2)//width
    if sampled_fields is not None and sampled_fields.shape!=(3,*map(len,axis)):
        raise ValueError('Signed slab fields do not match the lattice and sampling factor.')
    packed = []
    for layer in np.unique(slabs):
        center = np.array([0,(layer-1)*width,0])
        if sampled_fields is not None:
            field=sampled_fields[layer].astype(np.float32)
        else:
            shape = np.zeros(tuple(np.asarray(spans)+4),dtype=bool)
            shape[tuple((points[slabs==layer]-center+origin).T)] = True
            inside = ndimage.distance_transform_edt(shape)
            distance = inside-ndimage.distance_transform_edt(~shape)-np.where(shape,.5,-.5)
            mapped = coordinates+origin[:,None,None,None]
            field = ndimage.map_coordinates(distance,mapped,order=1,mode='nearest')
            if level:
                softened = ndimage.gaussian_filter(field,level*sample)
                if protect_thin:
                    support = ndimage.map_coordinates(ndimage.maximum_filter(inside,size=3),mapped,order=1,mode='nearest')
                    softened += np.clip((2.45-support)/1.6,0,1)*.88*np.maximum(field-softened,0)
                field = softened
        # Keep crossings away from vertices that land exactly on the signed zero
        # plane. Corner ties produce zero-area faces after the export weld.
        faces,normal = polygonize(np.minimum(field,clearance_field),1/sample,start,center,iso=.00731)
        packed.append((faces,normal,np.full(len(faces),layer),np.repeat(center[None],len(faces),axis=0)))
    return tuple(np.concatenate(group) for group in zip(*packed))


def smooth_normals(faces,normals):
    """Blend face normals across shared mesh vertices without moving any geometry."""
    # Signed and relief surfaces use one triangle and a repeated final vertex.
    corners = faces[:,:3]
    _,ids = np.unique(np.rint(corners.reshape(-1,3)*10000).astype(np.int32),axis=0,return_inverse=True)
    ids = ids.reshape(-1,3)
    area = np.linalg.norm(np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0]),axis=1)
    terms = np.repeat((area[:,None]*normals),3,axis=0)
    keys = ids.ravel()
    field = np.column_stack([np.bincount(keys,weights=terms[:,j]) for j in range(3)])
    field /= np.maximum(np.linalg.norm(field,axis=1,keepdims=True),1e-10)
    joined = field[ids].mean(axis=1)
    joined /= np.maximum(np.linalg.norm(joined,axis=1,keepdims=True),1e-10)
    dot = np.clip(np.einsum('ij,ij->i',normals,joined),0,1)
    transition = .80*dot[:,None]**3
    corrected = (1-transition)*normals+transition*joined
    return corrected / np.maximum(np.linalg.norm(corrected,axis=1,keepdims=True),1e-10)
