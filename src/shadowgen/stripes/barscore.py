"""Scores for a hidden-face bar picture against the portrait it carries. Scoring only; nothing here draws.

Three families, each from the literature (see research/01-citation-ledger.md):
tone      halftone tone consistency: the Gaussian-blurred picture against the equally blurred portrait
          (Pang et al., Structure-Aware Halftoning, 2008). High = the shrunk picture shows the portrait.
structure SSIM (Wang et al., 2004) of the full-size picture against the portrait, the halftone structure score.
          Here LOW is good: the portrait's outlines are not drawn into the picture seen large.
identify  CLIP at several viewing sizes (Factorized Diffusion reports CLIP over downsampling factors): the
          picture shrunk to each size is compared with every candidate portrait; the score is the softmax
          probability of its own portrait (the classification reading of Visual Anagrams' concealment score).

Contract
--------
Pictures and portraits are float arrays (3, H, W) in [0, 1], same size.
``tone(pic, face, sigma) -> float``            correlation, all three colour channels together.
``structure(pic, face) -> float``              mean SSIM of the luminances, window ``SSIM_SIGMA``.
``shrunk(pic, px) -> (3, px, px) tensor``      area-averaged view at ``px`` pixels.
``broken(pic, rule, level) -> float``          share of the rule picture's strokes that are missing, over all rows.
                                               A stroke = a run of pixels brighter than ``level`` along a row; the
                                               rule's strokes run from top to bottom, so a row with fewer strokes
                                               than the rule's row has broken strokes. 0 = none broken.
``rough(pic) -> float``                        mean absolute difference between neighbouring rows. Strokes that
                                               run straight down give 0; breaks, steps and jagged edges raise it.
                                               Compare a model picture with its rule picture (same photo).
``identify(scorer, pics, own, faces, sizes) -> (len(pics), len(sizes)) array``: probability that picture i at
each size is its own portrait ``faces[own[i]]``; ``scorer`` is ``metrics.clip_score.ClipScorer``.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from shadowgen.stripes.solve import views

SSIM_SIGMA, SSIM_C1, SSIM_C2 = 1.5, 0.01 ** 2, 0.03 ** 2     # Wang et al. 2004 defaults for a [0, 1] range


def _corr(u: np.ndarray, v: np.ndarray) -> float:
    u, v = u.ravel() - u.mean(), v.ravel() - v.mean()
    return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return views(a.astype(np.float64), 1, sigma)[2]


def tone(pic: np.ndarray, face: np.ndarray, sigma: float) -> float:
    return _corr(np.stack([_blur(c, sigma) for c in pic]), np.stack([_blur(c, sigma) for c in face]))


def structure(pic: np.ndarray, face: np.ndarray) -> float:
    x, y = pic.mean(0).astype(np.float64), face.mean(0).astype(np.float64)
    mx, my = _blur(x, SSIM_SIGMA), _blur(y, SSIM_SIGMA)
    vx, vy = _blur(x * x, SSIM_SIGMA) - mx * mx, _blur(y * y, SSIM_SIGMA) - my * my
    cov = _blur(x * y, SSIM_SIGMA) - mx * my
    ssim = ((2 * mx * my + SSIM_C1) * (2 * cov + SSIM_C2)) / ((mx * mx + my * my + SSIM_C1) * (vx + vy + SSIM_C2))
    return float(ssim.mean())


def _strokes(pic: np.ndarray, level: float) -> np.ndarray:
    lit = pic.max(0) > level                                    # (H, W): white or coloured, not the black ground
    return (lit[:, 1:] & ~lit[:, :-1]).sum(1) + lit[:, 0]       # runs per row


def broken(pic: np.ndarray, rule: np.ndarray, level: float) -> float:
    want, got = _strokes(rule, level), _strokes(pic, level)
    return float(np.maximum(want - got, 0).sum() / max(1, want.sum()))


def rough(pic: np.ndarray) -> float:
    return float(np.abs(np.diff(pic.astype(np.float64), axis=1)).mean())


def shrunk(pic: np.ndarray, px: int) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(pic)).float()[None]
    return torch.nn.functional.interpolate(t, size=(px, px), mode="area")[0]


def identify(scorer: Any, pics: Sequence[np.ndarray], own: Sequence[int], faces: Sequence[np.ndarray],
             sizes: Sequence[int]) -> np.ndarray:
    ref = scorer.image_embeddings([torch.from_numpy(np.ascontiguousarray(f)).float() for f in faces])
    out = np.zeros((len(pics), len(sizes)))
    for j, px in enumerate(sizes):
        emb = scorer.image_embeddings([shrunk(p, int(px)) for p in pics])
        prob = torch.softmax(scorer.logit_scale * emb @ ref.T, dim=1).cpu().numpy()
        out[:, j] = prob[np.arange(len(pics)), list(own)]
    return out
