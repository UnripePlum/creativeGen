"""Contrastive subject recognition from normalised CLIP embeddings.

Contract
--------
``subject_probs(image_emb (N, D), text_emb (S, D), logit_scale) -> (N, S)``: softmax over the S
candidate subjects of ``logit_scale * cosine`` (CLIP's zero-shot classifier).
``true_rank(probs (N, S), true_idx (N,)) -> (N,)``: 1-based rank of the true subject (1 = top);
ties count against the true subject (rank = 1 + number of candidates scoring >= it, minus itself).
"""
from __future__ import annotations

import torch


def subject_probs(image_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: float) -> torch.Tensor:
    return (logit_scale * image_emb @ text_emb.T).softmax(dim=-1)


def true_rank(probs: torch.Tensor, true_idx: torch.Tensor) -> torch.Tensor:
    p_true = probs.gather(1, true_idx[:, None])
    return (probs >= p_true).sum(dim=1)
