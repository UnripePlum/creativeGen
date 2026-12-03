from pathlib import Path

import pytest

from shadowgen.config import load_config
from shadowgen.models import registry
from shadowgen.models.allowlist import DisallowedModelError

REPO = Path(__file__).resolve().parents[1]


def _load(tmp_path, overrides=()):
    return load_config(None, overrides, root=tmp_path, defaults=REPO / "configs" / "defaults.yaml")


@pytest.mark.parametrize(
    "loader, key",
    [(registry.load_sdxl, "sdxl"), (registry.load_sd2, "sd2")],
)
def test_disallowed_repo_is_refused_before_loading(tmp_path, monkeypatch, loader, key):
    cfg = _load(tmp_path, [f"models.{key}.repo_id=someone/sdxl-turbo"])

    def must_not_load(*_a, **_k):
        raise AssertionError("weights must not be touched for a disallowed repo")

    monkeypatch.setattr(registry, "_load_component", must_not_load)
    monkeypatch.setattr(registry, "_load_tokenizer", must_not_load)
    with pytest.raises(DisallowedModelError):
        loader(cfg)


def test_allow_list_cannot_be_widened_silently(tmp_path):
    cfg = _load(tmp_path)
    assert set(cfg.models.allowed_repos) == {
        "stabilityai/stable-diffusion-xl-base-1.0",
        "Manojb/stable-diffusion-2-base",
    }
