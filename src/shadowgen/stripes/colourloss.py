"""Training loss that also penalises the subject's own colour in the decoded picture.

The usual noise loss works on latents and does not see that the decoded picture leaves its stroke family
(``stripes.wavebands``: a red subject must be drawn with no pixel redder than its other two channels). This loss
adds, on the picture decoded from the predicted clean latent, how far each pixel is outside its family.

Interface:
  ColourLossSpec.from_mapping({t_max, weight, crop})
  stray(img (B, 3, H, W) in [0, 1], families (B,) int) -> (B, H, W) amount outside the family, 0 inside
  colour_loss(unet, vae, schedule, target, condition, text, null_text, families, drops, spec, generator)
      -> (loss, {"noise": ..., "stray": ...})
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from shadowgen.shadowink import diffusion
from shadowgen.stripes.wavebands import FAMILIES


@dataclass(frozen=True)
class ColourLossSpec:
    t_max: int        # the picture term counts only for timesteps below this (the clean estimate is sharp there)
    weight: float     # weight of the picture term against the noise term
    crop: int         # side, in latent cells, of the random window that is decoded (the whole picture does not fit in memory)

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "ColourLossSpec":
        return cls(int(m["t_max"]), float(m["weight"]), int(m["crop"]))


def stray(img: torch.Tensor, families: torch.Tensor) -> torch.Tensor:
    """Same rule as ``wavebands.violation_map`` with margin 0, as a differentiable amount."""
    out = []
    for pic, family in zip(img, families.tolist()):
        fam = FAMILIES[int(family)]
        a, b = fam.others
        k = pic[fam.channel]
        out.append(F.relu(k - torch.minimum(pic[a], pic[b])) if fam.kind == "absent"
                   else F.relu(torch.maximum(pic[a], pic[b]) - k))
    return torch.stack(out)


def colour_loss(unet: Any, vae: Any, schedule: Any, target: torch.Tensor, condition: torch.Tensor,
                text: torch.Tensor, null_text: torch.Tensor, families: torch.Tensor, drops: diffusion.Drops,
                spec: ColourLossSpec, generator: torch.Generator) -> tuple[torch.Tensor, dict[str, float]]:
    b, dev = target.shape[0], target.device
    u = torch.rand(b, generator=generator, device=dev)          # same dropping as diffusion.training_loss
    drop_text = u < drops.text + drops.both
    drop_condition = (u >= drops.text) & (u < drops.text + drops.both + drops.condition)
    text = torch.where(drop_text.view(-1, 1, 1), null_text.expand_as(text), text)
    condition = condition * (~drop_condition).view(-1, 1, 1, 1)
    t = torch.randint(0, schedule.num_train_timesteps, (b,), generator=generator, device=dev)
    noise = torch.randn(target.shape, generator=generator, device=dev)
    a = schedule.alphas_cumprod[t].view(-1, 1, 1, 1)
    noisy = a.sqrt() * target + (1 - a).sqrt() * noise
    eps = diffusion._eps(unet, noisy, condition, t, text)
    noise_term = F.mse_loss(eps, noise)
    use = (t < spec.t_max) & ~drop_text & ~drop_condition       # the family is only known with text and condition
    if not bool(use.any()):
        return noise_term, {"noise": float(noise_term.detach()), "stray": 0.0}
    x0 = ((noisy - (1 - a).sqrt() * eps) / a.sqrt())[use]
    side = min(spec.crop, x0.shape[-1], x0.shape[-2])
    top = int(torch.randint(0, x0.shape[-2] - side + 1, (1,), generator=generator, device=dev))
    left = int(torch.randint(0, x0.shape[-1] - side + 1, (1,), generator=generator, device=dev))
    x0 = x0[:, :, top:top + side, left:left + side]
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        dec = vae.decode((x0 / float(vae.config.scaling_factor)).to(vae.dtype)).sample
    img = (dec.float() / 2 + 0.5).clamp(0, 1)
    stray_term = stray(img, families[use]).mean()
    return noise_term + spec.weight * stray_term, {"noise": float(noise_term.detach()), "stray": float(stray_term.detach())}
