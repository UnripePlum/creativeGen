"""Make a physical sculpture spell a sequence from the same three depth layers."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch

from aperture_shapes import join_frame
from depth_search import relief_geometry
from detail_orbits import quality
from orbit_search import orbits
from search import OUT,contact_sheet,depth_audit,metrics,poses,project
from sequence_search import normalize,shifted


def stencil(letter,n,family):
    f=ImageFont.truetype(family,420)
    left,top,right,bottom=f.getbbox(letter)
    shape=Image.new('L',(right-left,bottom-top),0)
    ImageDraw.Draw(shape).text((-left,-top),letter,font=f,fill=255)
    size=(round(shape.width*n*.79/shape.height),round(n*.79))
    shape=np.asarray(shape.resize(size,Image.Resampling.LANCZOS))>=125
    out=np.zeros((n,n),dtype=bool)
    x=(n-shape.shape[1])//2
    y=(n-shape.shape[0])//2
    out[y:y+shape.shape[0],x:x+shape.shape[1]]=shape
    return out


def option_paths(seed,count,letters,max_turns):
    rng=np.random.default_rng(seed)
    legal=list(product((-1,0,1),(-1,1)))
    seen=set()
    lengths = range(letters-1,min(letters+3,max_turns)+1)
    for length in lengths:
        if length<1 or length>max_turns:
            continue
        for _ in range(count//len(lengths)):
            first=int(rng.integers(2))*2-1
            moves=[(1,-1,first)]
            angles=np.zeros(3,dtype=int)
            angles[0]=(angles[0]+first)%4
            reached=[(0,0,0),tuple(angles)]
            for i in range(1,length):
                proposal=[candidate for candidate in legal if candidate[0]!=moves[-1][1]]
                if i==1 and rng.random()<.47:
                    proposal=[candidate for candidate in legal if candidate[0]==1]
                layer,sign=proposal[int(rng.integers(len(proposal)))]
                moves.append((1,layer,sign))
                angles[layer+1]=(angles[layer+1]+sign)%4
                reached.append(tuple(angles))
            short=[0,*sorted(rng.choice(np.arange(1,length),size=letters-2,replace=False).tolist()),length]
            observed=tuple(reached[i] for i in short)
            if len(set(observed))==len(observed) and (observed,tuple(moves)) not in seen:
                seen.add((observed,tuple(moves)))
                yield tuple(moves),short,np.asarray(observed,dtype=int)


class Optics:
    def __init__(self,n,device):
        self.device=device
        self.region=orbits(n)
        self.flags=np.array([1,2,4,8],dtype=np.uint8)
        self.codes=torch.arange(4096,device=device)
        self.rings=(self.codes[None,:]>>(4*torch.arange(3,device=device)[:,None]))&15
        self.population=torch.tensor([number.bit_count() for number in range(16)],device=device,dtype=torch.float32)
        self.reward=self.population[self.codes&15]+self.population[(self.codes>>4)&15]+self.population[(self.codes>>8)&15]
        facts=torch.arange(16,device=device)
        self.spill=self.population[facts[None,:]&~facts[:,None]]
        self.gaps=self.population[facts[:,None]&~facts[None,:]]

    def classify(self,images):
        reference=images.reshape(len(images),-1)[:,self.region]
        packed=(reference*self.flags[None,None]).sum(axis=-1).T
        groups,ids=np.unique(packed,axis=0,return_inverse=True)
        return packed,torch.from_numpy(groups).to(device=self.device,dtype=torch.long),ids

    def prepare(self,targets,states):
        physical=[]
        for angles in states:
            position=(self.rings<<torch.as_tensor(angles,dtype=torch.long,device=self.device)[:,None])
            position=(position|(position>>4))&15
            physical.append(position[0]|position[1]|position[2])
        return physical

    def choose(self,indices,states,miss=.98,spill=1.12):
        packed,keys,inverse=indices
        effects=self.prepare(keys,states)
        value=self.reward[None]*.012
        for j,shape in enumerate(effects):
            target=keys[:,j,None]
            value=value+miss*self.gaps[target,shape[None]]+spill*self.spill[target,shape[None]]
        applied=value.argmin(1)
        seen=torch.stack([mask[applied] for mask in effects],dim=1).cpu().numpy()[inverse]
        form=applied.cpu().numpy()[inverse]
        return packed,seen,form

    def read(self,document,n):
        reconstructed=np.zeros((document.shape[1],n*n),dtype=bool)
        masks=(document.T[:,:,None]&self.flags)!=0
        reconstructed[:,self.region]=masks
        return reconstructed.reshape(-1,n,n)


def score(targets,actual,n):
    value=metrics(actual,targets)
    bad=[]
    for i,cast in enumerate(actual):
        comparisons=[metrics(cast[None],other[None])[0] for j,other in enumerate(targets) if j!=i]
        bad.append(max(comparisons))
    margin=value-bad
    return float(value.min()+.24*value.mean()+.28*margin.min()),float(value.min()),float(margin.min())


def evaluate(optics,mask,states,weights=(1.,1.10),aperture=None):
    authored=mask if aperture is None else aperture[None]&~mask
    _,seen,structure=optics.choose(optics.classify(authored),states,*weights)
    result=optics.read(seen,mask.shape[1])
    if aperture is not None:
        result=aperture[None]&~result
    return score(mask,result,mask.shape[1]),result,structure


def prepare(n,word,fonts,curated):
    shapes=[(Path(f).stem,[stencil(letter,n,f) for letter in word]) for f in fonts]
    if curated:
        sources=json.loads(curated.read_bytes())
        for group,files in sources.items():
            if len(files)!=len(word):
                raise ValueError('Each set needs one input per glyph.')
            choices=[]
            for p in files:
                try:
                    choices.append(normalize(OUT/p,n,.79))
                except ValueError:
                    choices.append(stencil(word[len(choices)],n,fonts[0]))
            shapes.append((group,choices))
    return [(family,np.stack(letters)) for family,letters in shapes]


def refine(optics,targets,states,aperture):
    poses_found=[]
    for weights in ((1.,1.10),(1.,.76),(1.,1.47)):
        current=targets.copy()
        offsets=np.zeros((len(targets),2),dtype=int)
        combined,visible,structure=evaluate(optics,current,states,weights,aperture)
        for step in (3,2,1):
            for char in range(len(current)):
                for dy,dx in product((-step,0,step),repeat=2):
                    if not dy and not dx:
                        continue
                    alternate=offsets[char]+[dy,dx]
                    image=shifted(targets[char],*alternate)
                    if image.sum()!=targets[char].sum() or (aperture is not None and (image&aperture).sum()!=image.sum()):
                        continue
                    trial=current.copy()
                    trial[char]=image
                    measure,new,which=evaluate(optics,trial,states,weights,aperture)
                    if measure>combined:
                        current,combined,visible,structure=trial,measure,new,which
                        offsets[char]=alternate
        poses_found.append((combined,current,visible,structure,offsets.tolist(),weights))
    return max(poses_found,key=lambda row:row[0])


def window(n):
    y,x=(np.indices((n,n))-n//2)/n
    radius=np.hypot(x,y)
    return radius<.46,(radius>=.46)&(radius<.508)


def search(out,word,coarse,fine,seeds,draws,maximum,curated,device,positive):
    fonts=['C:/Windows/Fonts/arialbd.ttf','C:/Windows/Fonts/seguisb.ttf','C:/Windows/Fonts/bahnschrift.ttf']
    reference=prepare(coarse,word,fonts,curated)
    full=dict(prepare(fine,word,fonts,curated))
    cut,surround=window(fine) if positive else (None,None)
    small=window(coarse)[0] if positive else None
    if positive:
        reference=[(style,shape&small[None]) for style,shape in reference]
        full={style:shape&cut[None] for style,shape in full.items()}
    floor=Optics(coarse,device)
    atlas={style:floor.classify(small[None]&~masks if positive else masks) for style,masks in reference}
    leads=[]
    for sample,(moves,anchors,states) in enumerate(option_paths(seeds,draws,len(word),maximum)):
        for style,masks in reference:
            _,seen,_=floor.choose(atlas[style],states)
            projected=floor.read(seen,coarse)
            merit=score(masks,small[None]&~projected if positive else projected,coarse)
            leads.append((merit,style,moves,anchors,states))
        if (sample+1)%600==0:
            print('Routes',sample+1,'front-runner',max(row[0] for row in leads),flush=True)
    preview=Optics(fine,device)
    elected=[]
    for _,style,moves,anchors,states in sorted(leads,key=lambda row:row[0],reverse=True)[:22]:
        info=refine(preview,full[style],states,cut)
        elected.append((info,style,moves,anchors,states))
    out.mkdir(parents=True,exist_ok=True)
    repeated=set()
    finished=[]
    for details,style,moves,anchors,states in sorted(elected,key=lambda row:row[0][0],reverse=True):
        if (style,moves) in repeated:
            continue
        repeated.add((style,moves))
        value,targets,seen,structure,offsets,weights=details
        encode=np.stack([(structure>>(4*i))&15 for i in range(3)]).T
        layer_masks=preview.read(encode,fine)
        source_targets=targets
        if positive:
            layer_masks[1,fine//2,fine//2]=(targets[:,fine//2,fine//2].sum()<=len(word)/2)
            layer_masks,_=join_frame(layer_masks,surround,targets)
        else:
            layer_masks[1,fine//2,fine//2]=targets[:,fine//2,fine//2].sum()>len(word)/2
        mesh=relief_geometry(layer_masks,fine)
        course=poses(mesh,fine,moves)
        silhouettes=np.stack([project(course[k],fine) for k in anchors])
        if positive:
            measured=cut[None]&~silhouettes
            source_targets=(cut[None]&~targets)|(silhouettes&~cut[None])
        else:
            measured=silhouettes
            without_center=silhouettes.copy()
            without_center[:,fine//2,fine//2]=False
            np.testing.assert_array_equal(without_center,seen)
        archive,depth=depth_audit(mesh,fine)
        record=dict(n=fine,moves=moves,checkpoints=anchors,subjects=list(word),labels=list(word),type_source=style,
                    shifts=offsets,optical_weights=weights,depth_states=depth,rank=value,bright_letters=positive,
                    **quality(measured,targets))
        name=out/f'word-{len(finished)+1}'
        additions=dict(aperture=cut,transmitted_targets=targets) if positive else {}
        np.savez_compressed(name,points=mesh,targets=source_targets,shadows=silhouettes,depth_shadows=archive,
                            layer_masks=layer_masks,**additions)
        name.with_suffix('.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        contact_sheet(targets,measured,fine,list(word),name.with_suffix('.png'),list(word))
        finished.append(record)
        print(style,record['iou'],record['nearest_competing_margin'],flush=True)
        if len(finished)==5:
            break
    (out/'search.json').write_text(json.dumps(dict(draws=len(leads),style_count=len(reference),results=finished),indent=2),
                                   encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--word',default='TIDES')
    p.add_argument('--coarse',type=int,default=39)
    p.add_argument('--fine',type=int,default=69)
    p.add_argument('--seed',type=int,default=21992)
    p.add_argument('--routes',type=int,default=4700)
    p.add_argument('--moves',type=int,default=7)
    p.add_argument('--curated',type=Path)
    p.add_argument('--light-writing',action='store_true')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=p.parse_args()
    if args.moves<len(args.word)-1:
        p.error('The route needs at least one step between each pair of glyphs.')
    search(args.out,args.word,args.coarse,args.fine,args.seed,args.routes,args.moves,args.curated,args.device,args.light_writing)
