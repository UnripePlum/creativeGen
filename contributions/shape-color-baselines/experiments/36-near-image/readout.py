"""Probe which of several captions predicts matched corruption noise with SDXL."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "32-monalisa-zoom"))
from render import MODEL, REVISION, encode, model, rgb_tensor

WIDTH, HEIGHT = 512, 768
NAMES = ("mona", "fingerprint", "waveforms", "eye")
TEMPLATES = (
    ("Mona Lisa by Leonardo da Vinci", "a large human fingerprint", "twelve vertical colored oscilloscope waveforms",
     "a single open human eye"),
    ("a portrait of the Mona Lisa with folded hands", "a fingerprint pattern with curved ridges",
     "abstract parallel red white and green traces on black", "a single iris with eyelids"),
)
SHARED_TEMPLATES = tuple(
    tuple(template.format(subject) for subject in (
        "the portrait Mona Lisa", "a fingerprint", "vertical electrical waveforms", "an open human eye"
    ))
    for template in (
        "A high-contrast artwork that depicts {}",
        "A dark graphic print where one can see {}",
    )
)
TIMESTEPS = (250,400,550,700)


@torch.no_grad()
def cached(proto, output_width, pipe):
    small = proto.resize((output_width, round(output_width*1.5)), Image.Resampling.LANCZOS)
    original = small.resize((WIDTH,HEIGHT),Image.Resampling.BICUBIC)
    return encode(pipe, rgb_tensor(original)).half(), small


@torch.no_grad()
def scores(pipe, latents, tokens, time_ids, pooled, timesteps, seeds):
    pieces = len(tokens)
    result = []
    for seed in seeds:
        noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32).to("cuda")
        for step in timesteps:
            tick = torch.tensor([step], device="cuda")
            unscaled = pipe.scheduler.add_noise(latents.float(), noise, tick).half()
            model_input = pipe.scheduler.scale_model_input(unscaled, tick)
            pred = pipe.unet(model_input.expand(pieces,-1,-1,-1).contiguous(), tick, encoder_hidden_states=tokens,
                             added_cond_kwargs=dict(text_embeds=pooled,time_ids=time_ids),
                             return_dict=False)[0]
            error = (pred.float()-noise).square().mean(dim=(1,2,3)).cpu().numpy().reshape(-1,len(NAMES))
            result.append(dict(seed=seed,timestep=step,errors=error.tolist()))
    return result


def main(items, output, widths, timesteps, seeds, templates):
    output.mkdir(parents=True,exist_ok=True)
    pipe=model()
    with torch.no_grad():
        pipe.text_encoder.to("cuda").eval()
        pipe.text_encoder_2.to("cuda").eval()
        captions = [caption for prompt_template in templates for caption in prompt_template]
        tokens,_,pooled,_=pipe.encode_prompt(captions,device="cuda",do_classifier_free_guidance=False)
        pipe.text_encoder.to("cpu")
        pipe.text_encoder_2.to("cpu")
    time_ids=tokens.new_tensor([[HEIGHT,WIDTH,0,0,HEIGHT,WIDTH]]*len(captions))
    pipe.vae.to("cuda",dtype=torch.float32).eval()
    pipe.unet.to("cuda").eval()
    data={}
    for id_path in items:
        name, filename = id_path.split("=",1)
        with Image.open(filename) as source:
            subject=source.convert("RGB")
        data[name]={}
        for width in widths:
            latent,shown=cached(subject,width,pipe)
            shown.save(output/f"{name}-{width}.png")
            # Keep caption template work in separate batches to reduce peak VRAM.
            rows=[]
            for start in range(0,len(captions),len(NAMES)):
                selection=slice(start,start+len(NAMES))
                rows.append(scores(pipe,latent,tokens[selection],time_ids[selection],pooled[selection],timesteps,seeds))
            paired=[]
            for variant_a,variant_b in zip(*rows):
                assert variant_a["seed"]==variant_b["seed"] and variant_a["timestep"]==variant_b["timestep"]
                paired.append(dict(seed=variant_a["seed"],timestep=variant_a["timestep"],
                                   errors=variant_a["errors"]+variant_b["errors"]))
            means=np.array([row["errors"] for row in paired]).mean(axis=(0,1))
            data[name][width]=dict(ranking=[NAMES[i] for i in means.argsort()],
                                   means={name:float(val) for name,val in zip(NAMES,means)},paired=paired)
            print(name,width, data[name][width]["ranking"], means.round(6).tolist(), flush=True)
    metadata=dict(model=MODEL, revision=REVISION,captions=templates,names=NAMES,timesteps=timesteps,
                  seeds=seeds, source_items=items,widths=widths,model_view=[WIDTH,HEIGHT],
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20), data=data)
    (output/"scores.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("items",nargs="+")
    parser.add_argument("--widths",nargs="+",type=int,default=[80,480])
    parser.add_argument("--timesteps",nargs="+",type=int,default=list(TIMESTEPS))
    parser.add_argument("--seeds",nargs="+",type=int,default=[17,81,94,101,180,218,271,318])
    parser.add_argument("--templates",choices=("specific","shared"),default="specific")
    args=parser.parse_args()
    templates = TEMPLATES if args.templates=="specific" else SHARED_TEMPLATES
    main(args.items,args.output,args.widths,args.timesteps,args.seeds,templates)
