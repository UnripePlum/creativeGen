"""Fine-tune and checkpoint an SDXL LoRA on algorithmic prints of the training reproduction."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"32-monalisa-zoom"))
from lora import RANK, attach
from render import MODEL, REVISION, decode, encode, model, rgb_tensor

from diffusers import DDPMScheduler
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

TRAIN_SEED, LR = 20261203, 7e-5


@torch.no_grad()
def cache(pipe, folder, manifest, keep_vae=False):
    texts = sorted({row["caption"] for row in manifest["records"]})
    pipe.text_encoder.to("cuda").eval()
    pipe.text_encoder_2.to("cuda").eval()
    tokens,_,pooled,_ = pipe.encode_prompt(texts,device="cuda",do_classifier_free_guidance=False)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    pipe.vae.to("cuda",dtype=torch.float32).eval()
    latent=[]
    time_ids=[]
    for row in manifest["records"]:
        with Image.open(folder/row["file"]) as image:
            latent.append(encode(pipe,rgb_tensor(image.convert("RGB"))).half().cpu())
            width,height=image.size
        time_ids.append(tokens.new_tensor([[height,width,0,0,height,width]]))
    if not keep_vae:
        pipe.vae.to("cpu")
    return latent,tokens,pooled,time_ids,[texts.index(row["caption"]) for row in manifest["records"]]


def load_adapter(unet,weights):
    state = set_peft_model_state_dict(unet,load_file(weights),adapter_name="default")
    if state.unexpected_keys:
        raise ValueError(f"Unexpected LoRA keys in {weights}")


def structural_residual(residual):
    coarse = F.avg_pool2d(residual,(6,6),stride=3)
    horizontal = torch.fft.rfft(residual,dim=-1,norm="ortho")
    frequencies = torch.arange(horizontal.shape[-1],device=residual.device)
    edges = torch.tensor([12,24,36],device=residual.device)
    harmonic = ((frequencies[:,None]-edges).abs()<=1).any(dim=1)
    return .55*coarse.square().mean() + .45*horizontal[...,harmonic].abs().square().mean()


def pixel_loss(vae, current, predicted, alpha, image_path):
    clean=(current.float()-(1-alpha).sqrt()*predicted.float())/alpha.sqrt()
    rgb=decode(vae,clean).clamp(0,1)
    with Image.open(image_path) as image:
        target=rgb_tensor(image.convert("RGB"))
    assert rgb.shape==target.shape
    far=lambda pixels:F.interpolate(pixels,size=(120,80),mode="bicubic",align_corners=False,antialias=True)
    weights=0.35+target.amax(dim=1,keepdim=True)
    return (weights*(rgb-target).abs()).mean() + .5*F.l1_loss(far(rgb),far(target))


def main(data,output,init,steps,checkpoint,from_step,resume_folder,structure,rgb_weight):
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data/"dataset.json").read_text(encoding="utf-8"))
    pipe=model()
    latents,tokens,pooled,time_ids,prompt_indices=cache(pipe,data,manifest,keep_vae=rgb_weight>0)
    if rgb_weight:
        pipe.vae.eval().requires_grad_(False).enable_gradient_checkpointing()
    pipe.unet.requires_grad_(False)
    torch.manual_seed(TRAIN_SEED)
    attach(pipe.unet)
    checkpoint_folder = resume_folder or output
    if from_step:
        load_adapter(pipe.unet,checkpoint_folder/f"step-{from_step:04d}.safetensors")
    elif init:
        load_adapter(pipe.unet,init)
    pipe.unet.to("cuda").train()
    pipe.unet.enable_gradient_checkpointing()
    parameters=[param for param in pipe.unet.parameters() if param.requires_grad]
    for param in parameters:
        param.data=param.data.float()
    optimizer=torch.optim.AdamW(parameters,lr=LR)
    scaler=torch.amp.GradScaler("cuda",init_scale=128)
    if from_step:
        stored=torch.load(checkpoint_folder/f"step-{from_step:04d}-optimizer.pt",map_location="cpu",weights_only=True)
        optimizer.load_state_dict(stored["optimizer"])
        scaler.load_state_dict(stored["scaler"])
    history=output/"progress.json"
    records=json.loads(history.read_text(encoding="utf-8")) if from_step and history.is_file() else []
    records=[row for row in records if row["step"]<=from_step]
    started=time.monotonic()
    scheduler=DDPMScheduler.from_config(pipe.scheduler.config)
    if scheduler.config.prediction_type!="epsilon":
        raise ValueError("This training target assumes epsilon prediction")
    info=dict(model=MODEL,revision=REVISION,dataset_size=len(latents),dataset_sha256=manifest["sha256"],
              init=init.name if init else None,rank=RANK,seed=TRAIN_SEED,lr=LR,from_step=from_step,
              steps=steps,viewport=manifest["size"],resume=str(checkpoint_folder) if from_step else None,
              structure_weight=structure,rgb_weight=rgb_weight,resolutions=manifest.get("resolutions"))
    (output/"training.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    for step in range(from_step+1,steps+1):
        epoch,position=divmod(step-1,len(latents))
        indices=torch.randperm(len(latents),generator=torch.Generator().manual_seed(TRAIN_SEED+epoch))
        chosen=int(indices[position])
        original=latents[chosen].to("cuda")
        prompt=prompt_indices[chosen]
        random=torch.Generator(device="cuda").manual_seed(TRAIN_SEED+step)
        noise=torch.randn(original.shape,generator=random,device="cuda",dtype=original.dtype)
        tick=torch.randint(0,scheduler.config.num_train_timesteps,(1,),generator=random,device="cuda")
        current=scheduler.add_noise(original,noise,tick)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            pred=pipe.unet(current,tick,encoder_hidden_states=tokens[prompt:prompt+1],
                           added_cond_kwargs=dict(text_embeds=pooled[prompt:prompt+1],time_ids=time_ids[chosen]),
                           return_dict=False)[0]
            residual=pred.float()-noise.float()
            mse=residual.square().mean()
            penalty=structural_residual(residual) if structure else mse.new_zeros(())
            loss=mse+structure*penalty
        preview_penalty=mse.new_zeros(())
        if rgb_weight and step%4==0:
            alpha=scheduler.alphas_cumprod.to(pred.device)[tick]
            if float(alpha)>.30:
                preview_penalty=pixel_loss(pipe.vae,current,pred,alpha,data/manifest["records"][chosen]["file"])
                loss=loss+rgb_weight*preview_penalty
        if not loss.isfinite():
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        magnitude=torch.nn.utils.clip_grad_norm_(parameters,1.0)
        scaler.step(optimizer)
        scaler.update()
        save=step%checkpoint==0 or step==steps
        if save or step%25==0:
            record=dict(step=step,loss=float(loss),mse=float(mse),structure_penalty=float(penalty),
                        rgb_penalty=float(preview_penalty),grad_norm=float(magnitude),
                        seconds=round(time.monotonic()-started,2),peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
            print(record,flush=True)
            records.append(record)
            (output/"progress.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")
        if save:
            state=get_peft_model_state_dict(pipe.unet)
            save_file({name:value.detach().cpu().contiguous() for name,value in state.items()},
                      output/f"step-{step:04d}.safetensors")
            torch.save(dict(optimizer=optimizer.state_dict(),scaler=scaler.state_dict()),
                       output/f"step-{step:04d}-optimizer.pt")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--init",type=Path)
    parser.add_argument("--steps",type=int,default=450)
    parser.add_argument("--checkpoint",type=int,default=150)
    parser.add_argument("--from-step",type=int,default=0)
    parser.add_argument("--resume-folder",type=Path)
    parser.add_argument("--structure-weight",type=float,default=0.0)
    parser.add_argument("--rgb-weight",type=float,default=0.0)
    args=parser.parse_args()
    if not 0<=args.from_step<args.steps or args.checkpoint<1:
        parser.error("Invalid training interval")
    main(args.data,args.output,args.init,args.steps,args.checkpoint,args.from_step,args.resume_folder,
         args.structure_weight,args.rgb_weight)
