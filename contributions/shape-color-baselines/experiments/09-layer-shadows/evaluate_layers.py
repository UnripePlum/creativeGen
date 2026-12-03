"""Compare geometric inversion with a learned prior for visible layer structure."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
from torch.nn import functional as F

from depth_search import relief_geometry
from detail_orbits import compatible_forms
from orbit_search import orbits
from search import depth_audit, metrics, poses, project
from train_layers import LayerDiffusion, generated_layers, optical_layers, sample


class OrbitSolver:
    def __init__(self,n,route):
        self.n = n
        self.indices = orbits(n)
        self.path = route
        self.codes,self.patterns,self.bias = compatible_forms(route,[0,1,2])
        self.fills = ((self.codes[:,None] >> np.arange(12))&1).astype(np.float32)
        distant = self.indices//n+self.indices%n
        parity = distant[:,0]%2
        np.testing.assert_array_equal(distant%2,np.repeat(parity[:,None],4,axis=1))
        self.stripes = (np.flatnonzero(parity==0),np.flatnonzero(parity==1))

    def arrays(self,shadows):
        return shadows.reshape(3,-1)[:,self.indices].transpose(1,0,2).reshape(len(self.indices),12).astype(np.float32)

    def preference(self,probabilities):
        p = self.arrays(probabilities)
        return np.log(np.clip(1-p,.045,.955)/np.clip(p,.045,.955)).astype(np.float32)

    def unpack(self,choice,shadows,probabilities):
        n = self.n
        assembled = np.zeros((3,n*n),dtype=bool)
        chosen = self.codes[choice]
        for i in range(3):
            assembled[i,self.indices] = ((chosen[:,None]>>(4*i))&[1,2,4,8])!=0
        if shadows[:,n//2,n//2].sum()>=2:
            slot = int(np.argmax(probabilities[:,n//2,n//2])) if probabilities is not None else 1
            assembled[slot,n*n//2] = True
        return assembled.reshape(3,n,n)

    def invert(self,shadows,probabilities=None,tolerance=0):
        discrepancy = (1-2*self.arrays(shadows))@self.patterns.T
        loss = discrepancy+self.bias
        if probabilities is not None:
            learned = self.preference(probabilities)@self.fills.T
            penalty = np.where(discrepancy <= discrepancy.min(axis=1,keepdims=True)+tolerance,0.,100.)
            loss += .045*learned+penalty
        return self.unpack(loss.argmin(axis=1),shadows,probabilities)

    def spatial_fit(self,shadows,probabilities=None,rounds=13):
        """Minimize boundaries while keeping each orbit at its best ray cost."""
        discrepancy = (1-2*self.arrays(shadows))@self.patterns.T
        allowed = discrepancy==discrepancy.min(axis=1,keepdims=True)
        prior = self.preference(probabilities)*.26 if probabilities is not None else np.zeros((len(discrepancy),12),dtype=np.float32)
        energy = self.bias.astype(np.float32) + np.where(allowed,0.,100.).astype(np.float32)
        assignment = (energy+prior@self.fills.T).argmin(axis=1)
        mask = self.unpack(assignment,shadows,probabilities)
        stencil = np.zeros((1,3,3),dtype=np.float32)
        stencil[0,0,1] = stencil[0,1,0] = stencil[0,1,2] = stencil[0,2,1] = 1
        for _ in range(rounds):
            replaced = False
            for row in self.stripes:
                neighbors = ndimage.convolve(mask.astype(np.float32),stencil,mode='constant',cval=0)
                cost = .49*(4-2*self.arrays(neighbors)[row]) + prior[row]
                new = (cost@self.fills.T+energy[row]).argmin(axis=1)
                replaced |= bool(np.any(new!=assignment[row]))
                assignment[row] = new
                mask = self.unpack(assignment,shadows,probabilities)
            if not replaced:
                break
        assert np.all(allowed[np.arange(len(assignment)),assignment])
        return mask


@torch.inference_mode()
def forecast(network,target,route,grid,device,seed,count):
    value = torch.tensor(target[None],device=device,dtype=torch.float32)
    source_size = target.shape[-1]
    condition = F.interpolate(value,(grid,grid),mode="bilinear",align_corners=False)
    condition = (condition>=.50).float().expand(count,-1,-1,-1)
    direction = torch.tensor([[row[2] for row in route]],device=device).expand(count,-1)
    generated = sample(network,condition,direction,seed,22)
    restored = F.interpolate(generated,(source_size,source_size),mode="bilinear",align_corners=False)
    return restored.cpu().numpy()


def wall_at(layers,route):
    directions = torch.tensor([[v[2] for v in route]])
    return optical_layers(torch.tensor(layers[None],dtype=torch.float32),directions).numpy()[0]>.50


def measure(layers,route,targets,truth=None):
    count = []
    noise = 0
    for slab in layers:
        marks,c = ndimage.label(slab)
        areas = np.bincount(marks.ravel())[1:]
        noise += int((areas<=4).sum())
        count.append(c)
    optical = metrics(wall_at(layers,route),targets)
    report = dict(wall_iou=optical.tolist(),wall_min=float(optical.min()),components=sum(count),small_components=noise,
                  layer_pixels=layers.sum(axis=(1,2)).tolist())
    if truth is not None:
        agreement = metrics(layers,truth)
        report.update(layer_iou=agreement.tolist(),mean_layer_iou=float(agreement.mean()))
    return report


def candidates(model,targets,route,grid,device,seed,projection_condition=False):
    core = OrbitSolver(targets.shape[-1],route)
    reference = core.invert(targets)
    contour = .09+.82*ndimage.gaussian_filter(reference.astype(np.float32),(0,1.4,1.4))
    conditioning = wall_at(reference,route) if projection_condition else targets
    samples = forecast(model,conditioning,route,grid,device,seed,6)
    probabilities = np.median(samples,axis=0)
    arms = dict(exact=reference, spatial=core.invert(targets,contour), diffusion=probabilities>=.50,
                hybrid=core.invert(targets,probabilities),
                spatial_opt=core.spatial_fit(targets), guided_opt=core.spatial_fit(targets,probabilities))
    matches = np.stack([item>=.50 for item in samples])
    diversity = [float(np.mean(a!=b)) for i,a in enumerate(matches) for b in matches[:i]]
    return arms,float(np.mean(diversity))


def compare(weights,out,models,device,count,varied):
    snapshot = torch.load(weights,map_location=device,weights_only=True)
    grid = snapshot['grid']
    model = LayerDiffusion(snapshot['width']).to(device).eval()
    model.load_state_dict(snapshot['net'])
    out.mkdir(parents=True,exist_ok=True)
    tested = torch.Generator(device=device).manual_seed(986716)
    synthetic,turn = generated_layers(count,grid,device,tested,varied)
    test_cast = optical_layers(synthetic,turn).bool().cpu().numpy()
    synthetic = synthetic.bool().cpu().numpy()
    controls = []
    for index,(truth,target,directions) in enumerate(zip(synthetic,test_cast,turn.tolist())):
        route = [(1,-1,directions[0]),(1,1,directions[1])]
        arms,difference = candidates(model,target,route,grid,device,99280+index)
        tryout = {arm:measure(fitted,route,target,truth) for arm,fitted in arms.items()}
        controls.append(dict(case=index,raw_sample_variation=difference,comparisons=tryout))
        if (index+1)%8==0:
            print('held out',index+1,flush=True)
    overview = {}
    for arm in controls[0]['comparisons']:
        rows = [row['comparisons'][arm] for row in controls]
        overview[arm] = {field:float(np.mean([row[field] for row in rows])) for field in
                         ('wall_min','mean_layer_iou','components','small_components')}
    external = {}
    for source in models:
        info = json.loads(source.with_suffix('.json').read_bytes())
        route = info['moves']
        if len(route)!=2 or {t[1] for t in route}!={-1,1} or route[0][1]!=-1 or any(m[0]!=1 for m in route):
            raise ValueError('Provide a two-turn light-side then wall-side model')
        with np.load(source) as designs:
            target = designs['targets']
        arms,difference = candidates(model,target,route,grid,device,99628)
        conditioned,condition_variation = candidates(model,target,route,grid,device,99628,True)
        arms['guided_from_fit'] = conditioned['guided_opt']
        n = target.shape[-1]
        work = out/source.parent.name
        work.mkdir(exist_ok=True)
        notes = {}
        panel = Image.new('RGB',(1020,163*len(arms)+36),'#222629')
        draw = ImageDraw.Draw(panel)
        draw.text((12,11),'Material layers (left) and cast silhouette at each anchor (right)',fill='#eddeca')
        for index,(arm,layers) in enumerate(arms.items()):
            notes[arm] = measure(layers,route,target)
            body = relief_geometry(layers,n)
            shadows = np.stack([project(p,n) for p in poses(body,n,route)])
            np.testing.assert_array_equal(shadows,wall_at(layers,route))
            state_maps,audit = depth_audit(body,n)
            label = dict(info,learned_layer_fit=notes[arm],iou=metrics(shadows,target).tolist(),depth_states=audit)
            (work/f'{arm}.json').write_text(json.dumps(label,indent=2),encoding='utf-8')
            np.savez_compressed(work/f'{arm}.npz',points=body,targets=target,shadows=shadows,depth_shadows=state_maps)
            y = 45+index*163
            draw.text((12,y+2),f"{arm} · {notes[arm]['wall_min']:.3f}",fill='#eddeca')
            for j,shape in enumerate(np.concatenate((layers,shadows))):
                framed = Image.fromarray(np.where(shape,28,233).astype(np.uint8)).resize((135,135),Image.Resampling.NEAREST)
                panel.paste(framed,(114+j*149,y))
        panel.save(work/'comparison.png')
        external[source.parent.name] = dict(raw_sample_variation=difference,feasible_input_sample_variation=condition_variation,**notes)
        print(source.parent.name,notes,flush=True)
    document = dict(heldout_count=count,checkpoint_step=snapshot['step'],varied_controls=varied,
                    trained_grid=grid,procedural_controls=overview,procedural_by_case=controls,
                    unseen_sdxl_targets=external)
    (out/'comparison.json').write_text(json.dumps(document,indent=2),encoding='utf-8')
    print(json.dumps(overview),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('models',type=Path,nargs='+')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--heldout',type=int,default=24)
    parser.add_argument('--varied-controls',action='store_true')
    args = parser.parse_args()
    compare(args.weights,args.out,args.models,args.device,args.heldout,args.varied_controls)
