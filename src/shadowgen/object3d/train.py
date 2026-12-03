"""Score-distillation training loop: ellipsoid primitive -> 3D Gaussian object.

Contract
--------
``train_object(spec, sd2, device, seed, log) -> TrainResult`` optimises Gaussians initialised by
``gaussians.init_ellipsoid`` with the guidance chosen in ``spec["guidance"]``, using random orbit
cameras, random solid backgrounds and view-dependent prompts; Gaussians leaving ``spec["bounds"]``
are made transparent every step (``bounds.suppress_outside``). All randomness comes from
generators seeded with ``seed`` (CPU: init, cameras, backgrounds, timesteps; device: diffusion
noise) plus the global torch RNG (seeded by ``seed_everything``), which gsplat's MCMC strategy uses.
``spec`` is the ``experiment`` section of the YAML (see configs/spikes/object_sds.yaml).
Training stops after ``train.iterations`` or ``train.max_minutes``, whichever comes first.
Optional: ``init_params`` replaces the ellipsoid (e.g. ``object3d.cutout.init_sheet``), and
``extra_loss(params, progress) -> (loss, terms)`` is added to every step (e.g. a shadow term).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch

from shadowgen.object3d.bounds import suppress_outside
from shadowgen.object3d.densify import build_strategy, make_optimizers, means_lr
from shadowgen.object3d.gaussians import init_ellipsoid
from shadowgen.object3d.objective import DistillationObjective
from shadowgen.object3d.regularizers import total_regularization


@dataclass
class TrainResult:
    params: torch.nn.ParameterDict
    iterations: int
    seconds: float
    peak_allocated_mib: float
    peak_reserved_mib: float
    history: list[dict[str, Any]] = field(default_factory=list)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


ExtraLoss = Callable[[Mapping[str, torch.Tensor], float], "tuple[torch.Tensor, dict[str, float]]"]


def train_object(spec: Mapping[str, Any], sd2: Any, device: str, seed: int,
                 log: Callable[[str], None] = print, init_params: Optional[torch.nn.ParameterDict] = None,
                 extra_loss: Optional[ExtraLoss] = None) -> TrainResult:
    tr = spec["train"]
    iterations = int(tr["iterations"])
    cpu_gen = torch.Generator().manual_seed(seed)
    dev_gen = torch.Generator(device).manual_seed(seed)

    params = init_ellipsoid(spec["init"], cpu_gen, device) if init_params is None else init_params
    lrs = dict(tr["lr"])
    lrs["means"] = tr["means_lr"]["start"]
    optimizers = make_optimizers(params, lrs)
    strategy = build_strategy(spec["strategy"])
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state()

    objective = DistillationObjective(spec, sd2, device, cpu_gen, dev_gen)
    max_seconds = 60.0 * float(tr["max_minutes"])

    torch.cuda.reset_peak_memory_stats()
    history: list[dict[str, Any]] = []
    start = time.monotonic()
    it = 0
    for it in range(iterations):
        progress = it / max(iterations - 1, 1)
        sd = objective(params, progress)
        loss_sd = sd.loss
        reg, terms = total_regularization(params, sd.alpha, spec["regularizers"], progress)
        loss = loss_sd + reg
        if extra_loss is not None:
            extra, extra_terms = extra_loss(params, progress)
            loss = loss + extra
            terms = {**terms, **extra_terms}
        loss.backward()

        lr = means_lr(float(tr["means_lr"]["start"]), float(tr["means_lr"]["end"]), progress)
        optimizers["means"].param_groups[0]["lr"] = lr
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        n_outside = suppress_outside(params, spec["bounds"])
        strategy.step_post_backward(params, optimizers, strategy_state, it, sd.info, lr=lr)

        elapsed = time.monotonic() - start
        if it % int(tr["log_every"]) == 0 or it == iterations - 1:
            row = {"it": it, "loss_sd": float(loss_sd), "n": len(params["means"]), "s": round(elapsed, 1),
                   "t_mean": float(sd.timesteps.float().mean()), "outside": n_outside, **terms}
            history.append(row)
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if not torch.isfinite(params["means"]).all():
            raise FloatingPointError(f"non-finite Gaussian means at iteration {it}")
        if elapsed > max_seconds:
            log(f"stopping at iteration {it}: time budget {tr['max_minutes']} min reached")
            break

    return TrainResult(
        params=params,
        iterations=it + 1,
        seconds=time.monotonic() - start,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        history=history,
    )
