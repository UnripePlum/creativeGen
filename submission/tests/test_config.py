import dataclasses
from pathlib import Path

import pytest

from shadowgen.config import config_to_dict, load_config

REPO = Path(__file__).resolve().parents[1]


def _load(tmp_path, experiment=None, overrides=()):
    return load_config(experiment, overrides, root=tmp_path, defaults=REPO / "configs" / "defaults.yaml")


def test_defaults_load_and_paths_resolve_against_root(tmp_path):
    cfg = _load(tmp_path)
    assert cfg.root == tmp_path.resolve()
    assert cfg.paths.outputs == tmp_path.resolve() / "outputs"
    assert cfg.models.sdxl.components["vae"].dtype == "float32"
    assert cfg.models.sd2.components["unet"].variant == "fp16"
    assert isinstance(cfg.models.sdxl.files, tuple)


def test_merge_order_defaults_then_experiment_then_overrides(tmp_path):
    exp = tmp_path / "exp.yaml"
    exp.write_text("seed: 7\ngpu_guard:\n  poll_interval_s: 5\nexperiment:\n  pairs: [a, b]\n")
    cfg = _load(tmp_path, exp, ["seed=11", "experiment.lam=0.5"])
    assert cfg.seed == 11  # override beats experiment
    assert cfg.gpu_guard.poll_interval_s == 5.0  # experiment beats defaults
    assert cfg.gpu_guard.max_foreign_mib == 500  # untouched default survives
    assert cfg.experiment["pairs"] == ("a", "b")
    assert cfg.experiment["lam"] == 0.5


def test_config_is_immutable(tmp_path):
    cfg = _load(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 3  # type: ignore[misc]
    with pytest.raises(TypeError):
        cfg.models.sdxl.components["unet"] = None  # type: ignore[index]


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(KeyError, match="unknown keys"):
        _load(tmp_path, overrides=["gpu_guard.typo=1"])


def test_wrong_type_rejected(tmp_path):
    with pytest.raises(TypeError):
        _load(tmp_path, overrides=["seed=abc"])


def test_config_to_dict_is_plain(tmp_path):
    d = config_to_dict(_load(tmp_path))
    assert d["paths"]["manifest"].endswith("outputs/manifest.jsonl")
    assert isinstance(d["models"]["sdxl"]["files"], list)
