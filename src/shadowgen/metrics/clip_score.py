"""CLIP image-text similarity (non-generative model; used for scoring only, per the course rules).

Contract
--------
``ClipScorer(model_name, pretrained, device, cache_dir)``; ``score(images, texts) -> (N,)`` where
``images`` is a list of (3, H, W) tensors in [0, 1] and ``texts`` a list of prompt templates
already filled in. The text side is the normalised mean of the template embeddings (prompt
ensembling); the result is cosine similarity * 100, as in CLIPScore-style reporting.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch


class ClipScorer:
    def __init__(self, model_name: str, pretrained: str, device: str, cache_dir: Optional[Path]):
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device,
            cache_dir=None if cache_dir is None else str(cache_dir),
        )
        self.model = model.eval().requires_grad_(False)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.device = device

    @torch.no_grad()
    def text_embedding(self, texts: Sequence[str]) -> torch.Tensor:
        e = self.model.encode_text(self.tokenizer(list(texts)).to(self.device)).float()
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.mean(0)
        return e / e.norm()

    @torch.no_grad()
    def text_embeddings(self, texts: Sequence[str]) -> torch.Tensor:
        """One normalised embedding per text: (S, D)."""
        e = self.model.encode_text(self.tokenizer(list(texts)).to(self.device)).float()
        return e / e.norm(dim=-1, keepdim=True)

    @property
    def logit_scale(self) -> float:
        return float(self.model.logit_scale.exp())

    @torch.no_grad()
    def image_embeddings(self, images: Sequence[torch.Tensor]) -> torch.Tensor:
        from PIL import Image

        pil = [
            Image.fromarray((im.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
            for im in images
        ]
        x = torch.stack([self.preprocess(p) for p in pil]).to(self.device)
        e = self.model.encode_image(x).float()
        return e / e.norm(dim=-1, keepdim=True)

    def score(self, images: Sequence[torch.Tensor], texts: Sequence[str]) -> torch.Tensor:
        return 100.0 * (self.image_embeddings(images) @ self.text_embedding(texts)).cpu()
