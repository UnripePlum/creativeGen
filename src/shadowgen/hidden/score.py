"""Automatic scores for a hidden-text picture: does the word read when shrunk, and does it stay hidden
at full size? Used to rank candidates for people to choose from, never to choose (course rules).

Contract
--------
``legibility(img, pattern, px) -> float``: Pearson correlation between the picture's luminance and the
pattern, both shrunk to ``px`` (what a viewer sees in a thumbnail). Model-free.
``TextProbe(scorer, word, scene)``: CLIP zero-shot between "the word <WORD>" and "<scene>";
``probe.p_text(images) -> (N,)`` the probability that each picture is read as the word.
``ReadProbe(scorer, text_templates, word, distractors)``; ``probe.p_read(images) -> (N,)``: probability
that CLIP picks the right word among the distractors (a model-only stand-in for "a person can read it").
``combine(legible, p_thumb, p_full, weights) -> float`` (``p_thumb`` = p_read of the shrunk picture): one ranking number; higher is better
(readable when shrunk, a plain scene at full size).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import torch
import torch.nn.functional as F


class Embedder(Protocol):
    logit_scale: float

    def image_embeddings(self, images: Sequence[torch.Tensor]) -> torch.Tensor: ...
    def text_embeddings(self, texts: Sequence[str]) -> torch.Tensor: ...


def shrink(img: torch.Tensor, px: int) -> torch.Tensor:
    return F.interpolate(img[None].float(), size=(px, px), mode="area")[0]


def legibility(img: torch.Tensor, pattern: torch.Tensor, px: int) -> float:
    a = shrink(img.mean(0, keepdim=True), px).flatten()
    b = shrink(pattern.to(a), px).flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-8))


@dataclass(frozen=True)
class ScoreWeights:
    legible: float
    p_thumb: float
    p_full: float

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "ScoreWeights":
        return cls(float(m["legible"]), float(m["p_thumb"]), float(m["p_full"]))


def combine(legible: float, p_thumb: float, p_full: float, w: ScoreWeights) -> float:
    return w.legible * legible + w.p_thumb * p_thumb - w.p_full * p_full


class TextProbe:
    def __init__(self, scorer: Embedder, text_templates: Sequence[str], scene_templates: Sequence[str],
                 word: str, scene: str):
        self.scorer = scorer
        t = scorer.text_embeddings([s.format(word=word) for s in text_templates]).mean(0)
        s = scorer.text_embeddings([s.format(scene=scene) for s in scene_templates]).mean(0)
        self.classes = torch.stack([t / t.norm(), s / s.norm()])

    def p_text(self, images: Sequence[torch.Tensor]) -> torch.Tensor:
        e = self.scorer.image_embeddings(images)
        logits = self.scorer.logit_scale * e @ self.classes.to(e).T
        return logits.softmax(-1)[:, 0].cpu()


class ReadProbe:
    """Can the word be told apart from other words? CLIP picks among the word and ``distractors``."""

    def __init__(self, scorer: Embedder, text_templates: Sequence[str], word: str, distractors: Sequence[str]):
        self.scorer = scorer
        words = [word] + [d for d in distractors if d.lower() != word.lower()]
        cls = [scorer.text_embeddings([t.format(word=w) for t in text_templates]).mean(0) for w in words]
        self.classes = torch.stack([c / c.norm() for c in cls])

    def p_read(self, images: Sequence[torch.Tensor]) -> torch.Tensor:
        e = self.scorer.image_embeddings(images)
        logits = self.scorer.logit_scale * e @ self.classes.to(e).T
        return logits.softmax(-1)[:, 0].cpu()
