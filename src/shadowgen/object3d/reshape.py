"""Stage-4 loop: deform a trained object so its cast shadow matches a target mask.

Contract
--------
``reshape_object(deform, objective, shadow_fn, target, spec, log) -> ReshapeResult`` minimises,
per iteration,
    w_match * soft_iou_loss(shadow_fn(g, covars), target)
  + w_obj   * objective.loss_for(g, covars, progress).loss   (score distillation: stay an object)
  + deform.regularization()                                   (anchor, or lattice smoothness/size)
over ``deform.trainable()`` (one Adam each), then ``deform.project_()`` (hard constraints).
``(g, covars) = deform.geometry()`` is the current object (see ``object3d.deformation``). A zero
weight skips its term (``objective`` may then be None). ``spec`` keys: weights.{match, obj},
train.{iterations, max_minutes, log_every}. The result holds ``deform.baked()`` parameters.
``gradient_norms(deform, objective, shadow_fn, target, iterations)``: per iteration, the L2 norm of
each unweighted term's gradient with respect to the trainable tensors, to set the weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import torch

from shadowgen.object3d.deformation import Deformation
from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.objective import DistillationObjective
from shadowgen.object3d.shadow_match import hard_iou, soft_iou_loss

ShadowFn = Callable[[ActivatedGaussians, Optional[torch.Tensor]], torch.Tensor]  # -> (1, H, W) coverage


@dataclass
class ReshapeResult:
    params: torch.nn.ParameterDict
    iterations: int
    seconds: float
    peak_allocated_mib: float
    peak_reserved_mib: float
    history: list[dict[str, Any]] = field(default_factory=list)


def reshape_object(deform: Deformation, objective: Optional[DistillationObjective], shadow_fn: ShadowFn,
                   target: torch.Tensor, spec: Mapping[str, Any], log: Callable[[str], None] = print) -> ReshapeResult:
    w_match, w_obj = float(spec["weights"]["match"]), float(spec["weights"]["obj"])
    tr = spec["train"]
    iterations, max_seconds = int(tr["iterations"]), 60.0 * float(tr["max_minutes"])
    if w_obj > 0 and objective is None:
        raise ValueError("weights.obj > 0 needs a distillation objective")
    optimizers = {k: torch.optim.Adam([p], lr=lr, eps=1e-15) for k, (p, lr) in deform.trainable().items()}

    torch.cuda.reset_peak_memory_stats()
    history: list[dict[str, Any]] = []
    start = time.monotonic()
    it = 0
    for it in range(iterations):
        progress = it / max(iterations - 1, 1)
        g, covars = deform.geometry()
        reg, row = deform.regularization()
        loss = reg
        row = {"it": it, **row}
        if w_match > 0:
            shadow = shadow_fn(g, covars)
            match = soft_iou_loss(shadow, target)
            loss = loss + w_match * match
            row |= {"match": float(match.detach()), "iou": hard_iou(shadow.detach(), target, 0.5)}
        if w_obj > 0:
            sd = objective.loss_for(g, covars, progress)
            loss = loss + w_obj * sd.loss
            row["loss_sd"] = float(sd.loss.detach())
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        row |= deform.project_()

        elapsed = time.monotonic() - start
        if it % int(tr["log_every"]) == 0 or it == iterations - 1:
            row["s"] = round(elapsed, 1)
            history.append(row)
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if not all(torch.isfinite(p).all() for p, _ in deform.trainable().values()):
            raise FloatingPointError(f"non-finite parameters at iteration {it}")
        if elapsed > max_seconds:
            log(f"stopping at iteration {it}: time budget {tr['max_minutes']} min reached")
            break

    return ReshapeResult(params=deform.baked(), iterations=it + 1, seconds=time.monotonic() - start,
                         peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                         peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, history=history)


def gradient_norms(deform: Deformation, objective: DistillationObjective, shadow_fn: ShadowFn,
                   target: torch.Tensor, iterations: int) -> list[dict[str, float]]:
    params = [p for p, _ in deform.trainable().values()]
    rows = []
    for _ in range(iterations):
        row = {}
        terms = (("match", lambda g, c: soft_iou_loss(shadow_fn(g, c), target)),
                 ("obj", lambda g, c: objective.loss_for(g, c, 0.0).loss))
        for name, term in terms:
            for p in params:
                p.grad = None
            term(*deform.geometry()).backward()
            row[f"grad_{name}"] = float(torch.sqrt(sum(p.grad.pow(2).sum() for p in params if p.grad is not None)))
        for p in params:
            p.grad = None
        rows.append(row)
    return rows
