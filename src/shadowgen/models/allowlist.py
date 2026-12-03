"""Allow-list check for pretrained generative weights (course rule: SDXL base and SD2 base only)."""

from __future__ import annotations

from shadowgen.config import ModelConfig, ModelsConfig


class DisallowedModelError(ValueError):
    pass


def ensure_allowed(model: ModelConfig, models: ModelsConfig) -> None:
    """Raise :class:`DisallowedModelError` unless ``model.repo_id`` is in the config allow-list."""
    if model.repo_id not in models.allowed_repos:
        raise DisallowedModelError(
            f"{model.repo_id!r} is not an allowed generative model; allowed: {list(models.allowed_repos)}"
        )
