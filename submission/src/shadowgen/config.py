"""Typed, immutable configuration.

Contract
--------
``load_config(experiment, overrides)`` merges, in order:
  1. ``configs/defaults.yaml``
  2. the optional experiment YAML file
  3. ``key.sub=value`` CLI overrides (YAML-typed values)
and returns a frozen :class:`Config`. Unknown keys are an error. Fields typed ``Path``
are resolved against the project root (``SHADOWGEN_ROOT``, exported by ``scripts/env.sh``;
otherwise the repository containing this package).
"""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import os
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from omegaconf import OmegaConf

ROOT_ENV_VAR = "SHADOWGEN_ROOT"
DEFAULTS_RELPATH = Path("configs") / "defaults.yaml"


# --------------------------------------------------------------------------- schema


@dataclass(frozen=True)
class PathsConfig:
    outputs: Path
    logs: Path
    manifest: Path
    locks: Path


@dataclass(frozen=True)
class GpuGuardConfig:
    lock_file: str
    max_foreign_mib: int
    poll_interval_s: float
    max_wait_s: float  # <= 0 means wait indefinitely


@dataclass(frozen=True)
class DiskConfig:
    reserve_gb: float


@dataclass(frozen=True)
class ComponentConfig:
    variant: Optional[str]
    dtype: str  # torch dtype name, e.g. "float16"


@dataclass(frozen=True)
class ModelConfig:
    repo_id: str
    revision: str
    resolution: int
    files: tuple[str, ...]
    components: Mapping[str, ComponentConfig]


@dataclass(frozen=True)
class ModelsConfig:
    allowed_repos: tuple[str, ...]
    sdxl: ModelConfig
    sd2: ModelConfig


@dataclass(frozen=True)
class Config:
    root: Path
    seed: int
    device: str
    paths: PathsConfig
    gpu_guard: GpuGuardConfig
    disk: DiskConfig
    models: ModelsConfig
    experiment: Mapping[str, Any]


# --------------------------------------------------------------------------- public API


def project_root() -> Path:
    """Project root: ``$SHADOWGEN_ROOT`` if set, else the repo that contains this package."""
    env = os.environ.get(ROOT_ENV_VAR)
    return Path(env).resolve() if env else Path(__file__).resolve().parents[2]


def load_config(
    experiment: Optional[Union[str, Path]] = None,
    overrides: Sequence[str] = (),
    *,
    root: Optional[Path] = None,
    defaults: Optional[Path] = None,
) -> Config:
    """Merge defaults -> experiment file -> overrides into an immutable :class:`Config`."""
    root = (root or project_root()).resolve()
    layers = [OmegaConf.load(defaults or root / DEFAULTS_RELPATH)]
    if experiment is not None:
        layers.append(OmegaConf.load(experiment))
    if overrides:
        layers.append(OmegaConf.from_dotlist(list(overrides)))
    merged = OmegaConf.to_container(OmegaConf.merge(*layers), resolve=True)
    assert isinstance(merged, dict)
    merged["root"] = str(root)
    return _build(Config, merged, root, "")


def config_to_dict(cfg: Any) -> Any:
    """JSON-serialisable snapshot of a config (for run manifests)."""
    if dataclasses.is_dataclass(cfg):
        return {f.name: config_to_dict(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}
    if isinstance(cfg, Mapping):
        return {k: config_to_dict(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [config_to_dict(v) for v in cfg]
    if isinstance(cfg, Path):
        return str(cfg)
    return cfg


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Standard CLI: ``--exp FILE`` plus trailing ``key=value`` overrides."""
    parser.add_argument("--exp", type=Path, default=None, help="experiment YAML file")
    parser.add_argument("overrides", nargs="*", help="key.sub=value overrides")


def load_config_from_args(args: argparse.Namespace) -> Config:
    return load_config(args.exp, args.overrides)


# --------------------------------------------------------------------------- building


def _build(tp: Any, value: Any, root: Path, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if dataclasses.is_dataclass(tp):
        if not isinstance(value, Mapping):
            raise TypeError(f"{where or '<root>'}: expected a mapping, got {type(value).__name__}")
        hints = typing.get_type_hints(tp)
        names = {f.name for f in dataclasses.fields(tp)}
        unknown = set(value) - names
        missing = names - set(value)
        if unknown:
            raise KeyError(f"{where or '<root>'}: unknown keys {sorted(unknown)}")
        if missing:
            raise KeyError(f"{where or '<root>'}: missing keys {sorted(missing)}")
        return tp(**{n: _build(hints[n], value[n], root, _join(where, n)) for n in names})

    if origin is Union:
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        return _build(inner[0], value, root, where)

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{where}: expected a list")
        return tuple(_build(args[0], v, root, f"{where}[{i}]") for i, v in enumerate(value))

    if origin in (collections.abc.Mapping, dict):
        if not isinstance(value, Mapping):
            raise TypeError(f"{where}: expected a mapping")
        return types.MappingProxyType(
            {str(k): _build(args[1], v, root, _join(where, str(k))) for k, v in value.items()}
        )

    if tp is Any:
        return _freeze(value)
    if tp is Path:
        p = Path(value)
        return p if p.is_absolute() else root / p
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if tp in (int, float, str, bool):
        if not isinstance(value, tp) or (tp is int and isinstance(value, bool)):
            raise TypeError(f"{where}: expected {tp.__name__}, got {value!r}")
        return value
    raise TypeError(f"{where}: unsupported schema type {tp!r}")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return types.MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name
