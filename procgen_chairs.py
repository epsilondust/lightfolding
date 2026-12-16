"""Chairs from FromThinAir's generator, voxelized for procgen's "chairs" family.

FromThinAir sits in external/FromThinAir as a git submodule. Its modules import each other by bare name
(gpu, modeler, moves), so its folder goes on sys.path. It goes at the end, so lightfolding's own modules
win any clash. None of the names clash at 8727aa5.

A chair takes FromThinAir about 110 ms to build, too slow for training's stream of rooms. So rooms draw
their chairs from a fixed pool of POOL seeds, and each chair is built once:
  - its mesh is saved under out/chair_meshes/, so later runs skip FromThinAir and torch entirely;
  - its voxel stamp is kept in memory for each grid size.

Run `uv run python procgen_chairs.py` once to build the whole pool, which takes about 75 seconds.

Scale: the inside of a room is taken as ROOM_METERS across, so a voxel is ROOM_METERS / (n - 2) meters.
FromThinAir's mesh unit is 20 cm.
"""

import os
import sys

import numpy as np

from scene import SOLID

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "FromThinAir"))

# shortcut: rooms draw from 1024 of the generator's 141,075 chairs, so every mesh can be cached.
# Raise POOL if the model starts to learn the pool's chairs by heart.
POOL = 1024
ROOM_METERS = 4.0
UNIT_METERS = 0.2  # one FromThinAir mesh unit
SUB = 4  # subsamples per voxel along each axis
CACHE = "out/chair_meshes"
_stamps = {}


def quads(seed):
    """The chair's faces as (faces, 4 corners, xyz) in mesh units, with z up and the front toward -y."""
    path = os.path.join(CACHE, f"{seed}.npy")
    if os.path.exists(path):
        return np.load(path)
    import chairs  # FromThinAir, imported only when a mesh isn't cached yet, since it brings in torch models

    _, (verts, slots, _), _ = chairs.chair(seed)
    q = np.array([verts[s] for s in slots if s is not None], np.float32)
    os.makedirs(CACHE, exist_ok=True)
    np.save(path, q)
    return q


def stamp(seed, n):
    """The chair as a boolean voxel grid [x, y, z] for an n^3 room: y up, the front toward -z, the lowest
    voxel at y = 0.

    The mesh is closed, so a point is inside it when an odd number of its horizontal faces lie above the point.
    That is tested on SUB^3 subsamples per voxel. A voxel is solid if any of its subsamples is inside. At 32^3 a
    voxel is 13 cm, wider than most legs, and the legs would vanish if each voxel were tested at its center alone.
    """
    if (seed, n) in _stamps:
        return _stamps[seed, n]
    q = quads(seed)[..., [0, 2, 1]]  # FromThinAir's (x, y, z up) to the renderer's (x, y up, z)
    q = q - q.reshape(-1, 3).min(0)
    q *= UNIT_METERS / (ROOM_METERS / (n - 2))  # mesh units to voxels
    size = np.ceil(q.reshape(-1, 3).max(0) - 1e-6).astype(int)
    c = [(np.arange(k * SUB) + 0.5) / SUB for k in size]
    flat = q[np.ptp(q[..., 1], axis=1) < 1e-6]  # the horizontal faces
    lo, hi = flat.min(1), flat.max(1)
    cover = ((lo[:, 0, None, None] <= c[0][:, None]) & (c[0][:, None] < hi[:, 0, None, None]) &
             (lo[:, 2, None, None] <= c[2][None, :]) & (c[2][None, :] < hi[:, 2, None, None]))  # [face, x, z]
    above = flat[:, 0, 1, None] > c[1]  # [face, y]
    inside = np.einsum("kxz,ky->xyz", cover.astype(np.int32), above.astype(np.int32)) % 2 == 1
    vox = inside.reshape(size[0], SUB, size[1], SUB, size[2], SUB).any((1, 3, 5))
    _stamps[seed, n] = vox
    return vox


def place(rng, n, sigma, alb, count, z_min, albedo):
    """Stand up to count chairs on the floor, each turned a random quarter turn, with a voxel of air between
    a chair and anything solid. A chair that finds no room in 20 tries is left out.
    Paints sigma and alb in place and returns [seed, turn, x0, z0, albedo] per chair."""
    solid, placed = sigma[..., 0] > 0, []
    for _ in range(count):
        seed, turn = int(rng.integers(POOL)), int(rng.integers(4))
        s = np.rot90(stamp(seed, n), turn, axes=(0, 2))
        sx, sy, sz = s.shape
        a = albedo(rng, rng.random() < 0.33)
        for _ in range(20):
            x0, z0 = int(rng.integers(2, n - 1 - sx)), int(rng.integers(max(z_min, 2), n - 1 - sz))
            if sy + 2 < n and not solid[x0 - 1:x0 + sx + 1, 1:sy + 2, z0 - 1:z0 + sz + 1].any():
                break
        else:
            continue
        region = (slice(x0, x0 + sx), slice(1, 1 + sy), slice(z0, z0 + sz))
        solid[region] |= s
        sigma[region][s], alb[region][s] = SOLID, a
        placed.append([seed, turn, x0, z0, a])
    return placed


if __name__ == "__main__":
    # Builds every chair of the pool into the mesh cache once, so training never waits on FromThinAir.
    import time

    t = time.perf_counter()
    for seed in range(POOL):
        quads(seed)
    print(f"{POOL} chair meshes cached in {CACHE} in {time.perf_counter() - t:.0f} s")
