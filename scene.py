"""Voxel scenes for the reference renderer.

A scene is three dense grids indexed [x, y, z], with y pointing up:
emission (N, N, N, 3), sigma (N, N, N, 3) and albedo (N, N, N, 3).
Sigma is per color channel, so translucent voxels can tint the light that passes through.
Opaque voxels get a large sigma on all channels, so a ray stops inside the first one it meets.
"""

import numpy as np
import torch

SOLID = 50.0


def load_npz(path, device="cpu"):
    """Load a scene saved as an .npz of emission, sigma and albedo, each (N, N, N, 3) float, indexed [x, y, z]."""
    f = np.load(path)
    scene = {k: torch.from_numpy(f[k]).float() for k in ("emission", "sigma", "albedo")}
    n = scene["sigma"].shape[0]
    # The renderer assumes cubic grids with three channels, so reject anything else here.
    for k, v in scene.items():
        assert v.shape == (n, n, n, 3), f"{path}: {k} has shape {tuple(v.shape)}, expected ({n}, {n}, {n}, 3)"
    # A scene may carry its own camera position, in voxel units.
    if "eye" in f.files:
        scene["eye"] = torch.from_numpy(f["eye"]).float()
        assert scene["eye"].shape == (3,), f"{path}: eye has shape {tuple(scene['eye'].shape)}, expected (3,)"
    return {k: v.to(device) for k, v in scene.items()}


def cornell_box(n=64, device="cpu"):
    emission = torch.zeros(n, n, n, 3)
    sigma = torch.zeros(n, n, n, 3)
    albedo = torch.zeros(n, n, n, 3)

    def solid(xs, ys, zs, color):
        sigma[xs, ys, zs] = SOLID
        albedo[xs, ys, zs] = torch.tensor(color)

    white, red, green = (0.75, 0.75, 0.75), (0.7, 0.12, 0.1), (0.15, 0.6, 0.12)
    w = 2  # wall thickness in voxels
    solid(slice(None), slice(0, w), slice(None), white)  # floor
    solid(slice(None), slice(n - w, n), slice(None), white)  # ceiling
    solid(slice(None), slice(None), slice(n - w, n), white)  # back wall
    solid(slice(0, w), slice(None), slice(None), red)  # left wall
    solid(slice(n - w, n), slice(None), slice(None), green)  # right wall
    # The front (z < w) stays open, so a camera can look in from there.

    s = n / 64  # block sizes below are written for n = 64
    r = lambda a, b: slice(int(a * s), int(b * s))
    solid(r(16, 30), r(2, 40), r(32, 46), white)  # tall block
    solid(r(36, 50), r(2, 20), r(14, 28), white)  # short block

    # A tinted glass cube floats in open space. It absorbs red most and blue least, so its shadow is blue.
    # Its albedo is the single-scattering albedo, so the bounce pass makes it glow faintly.
    sigma[r(22, 30), r(24, 32), r(16, 24)] = torch.tensor([0.3, 0.12, 0.02])
    albedo[r(22, 30), r(24, 32), r(16, 24)] = 0.9

    # The light is a square patch on the inner face of the ceiling.
    emission[r(24, 40), n - w, r(24, 40)] = torch.tensor([1.0, 0.85, 0.6]) * 20.0

    return {k: v.to(device) for k, v in
            dict(emission=emission, sigma=sigma, albedo=albedo).items()}
