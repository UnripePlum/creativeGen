"""Smoke test: torch sees the GPU and gsplat rasterizes with pinhole and orthographic cameras.

Run through the GPU guard:  python -m shadowgen.gpu_guard -- python scripts/check_env.py [k=v ...]
"""

from __future__ import annotations

import argparse
import inspect

import torch

from shadowgen.config import add_config_arguments, load_config_from_args

N_GAUSSIANS = 64
IMAGE_SIZE = 64


def _random_scene(n: int, device: str, gen: torch.Generator):
    means = (torch.rand(n, 3, generator=gen, device=device) - 0.5) * 2.0
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=gen, device=device), dim=-1)
    scales = torch.full((n, 3), 0.1, device=device)
    opacities = torch.full((n,), 0.8, device=device)
    colors = torch.rand(n, 3, generator=gen, device=device)
    return means, quats, scales, opacities, colors


def _viewmat(distance: float, device: str) -> torch.Tensor:
    # world-to-camera: camera on the -z axis looking at the origin (OpenCV convention)
    v = torch.eye(4, device=device)
    v[2, 3] = distance
    return v[None]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    device = cfg.device

    print(f"torch {torch.__version__}  cuda build {torch.version.cuda}  available {torch.cuda.is_available()}")
    free, total = torch.cuda.mem_get_info()
    print(f"gpu {torch.cuda.get_device_name(0)}  free {free / 2**20:.0f} MiB / {total / 2**20:.0f} MiB")

    import gsplat
    from gsplat import rasterization

    print(f"gsplat {gsplat.__version__}")
    sig = inspect.signature(rasterization)
    print(f"rasterization camera_model default: {sig.parameters['camera_model'].default!r}")

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    means, quats, scales, opacities, colors = _random_scene(N_GAUSSIANS, device, gen)
    W = H = IMAGE_SIZE
    cameras = {
        # pinhole: K = [[fx,0,cx],[0,fy,cy],[0,0,1]] in pixels
        "pinhole": torch.tensor([[W, 0, W / 2], [0, H, H / 2], [0, 0, 1]], dtype=torch.float32),
        # ortho: fx, fy are pixels per world unit; cx, cy the principal point (pixels)
        "ortho": torch.tensor([[W / 3, 0, W / 2], [0, H / 3, H / 2], [0, 0, 1]], dtype=torch.float32),
    }
    for model, K in cameras.items():
        img, alpha, meta = rasterization(
            means, quats, scales, opacities, colors,
            viewmats=_viewmat(4.0, device), Ks=K[None].to(device),
            width=W, height=H, camera_model=model,
        )
        torch.cuda.synchronize()
        print(
            f"{model:8s} rgb {tuple(img.shape)} alpha mean {alpha.mean().item():.4f} "
            f"max {alpha.max().item():.4f} finite {bool(torch.isfinite(img).all())}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
