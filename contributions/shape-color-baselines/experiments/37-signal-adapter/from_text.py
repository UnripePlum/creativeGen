"""Reconstruct both SDXL guide streams and sample a guided output from fresh noise."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

EXPERIMENTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXPERIMENTS/"36-near-image"))
from branch import branch,guide
from compare import read
from encode import layout
from imprint import velocity,warp

def run(script,*args):
    subprocess.run([sys.executable,str(EXPERIMENTS/script),*map(str,args)],check=True)


def main(portrait_adapter,signal_adapter,output,width,include_base):
    output.mkdir(parents=True,exist_ok=True)
    portrait=output/"portrait-text"
    motif=output/"fingerprint-text"
    run("32-monalisa-zoom/lora.py",portrait,portrait_adapter,"--seeds",391,"--trace",8,15,22)
    run("36-near-image/generate.py",motif,"--motifs","oval","--seeds",118)
    base_file=portrait/"step-400-391.png"
    geometry=layout(portrait)
    background=output/"12-trace-target.png"
    geometry[-1].save(background)
    fingerprint=read(motif/"oval-118.png")
    shifted,amount=warp(fingerprint,velocity(read(base_file),portrait,391),22)
    shifted.save(output/"latent-drift-fingerprint.png")
    motif_target,transferred=branch(geometry,guide(shifted),.49)
    motif_target.save(output/"two-scale-target.png")
    print("Guidance targets rendered from text",flush=True)
    options=[
        "--from-noise","--modes","both","far-only","--width",width,"--near-weight",25,
        "--fit-weight",0.75,"--updates",7,"--ridges","--seed",391,"--near-start",20,
    ]
    run("36-near-image/constrained_sampling.py",background,output/"two-scale-target.png",
        output/"signal-adapter","--adapter",signal_adapter,*options)
    if include_base:
        run("36-near-image/constrained_sampling.py",background,output/"two-scale-target.png",
            output/"base",*options)
    metadata=dict(portrait_adapter=str(portrait_adapter),signal_adapter=str(signal_adapter),portrait_seed=391,
                  motif_seed=118,final_noise_seed=391,width=width,drift_rms=amount,
                  source_rgb_transferred=transferred,contains_base_control=include_base)
    (output/"settings.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait_adapter",type=Path)
    parser.add_argument("signal_adapter",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--width",type=int,default=768)
    parser.add_argument("--include-base",action="store_true")
    args=parser.parse_args()
    if args.portrait_adapter.stem!="step-400":
        parser.error("The E32 portrait trace layout expects the step-400 adapter")
    main(args.portrait_adapter,args.signal_adapter,args.output,args.width,args.include_base)
