"""Procedural rooms for training a general model, voxelized directly in numpy.

generate(family, seed, n) returns (scene, params). The scene has the same keys and layout as
scene.load_npz: emission, sigma and albedo as (n, n, n, 3) float tensors indexed [x, y, z], plus eye.
y is up, and the camera looks along +z. params holds what made the room, as plain lists and numbers.

Every room is a closed box with 1-voxel walls, floor and ceiling. Inside go vertical emissive pillars
(cylinders from floor to ceiling) and blockers (boxes standing on the floor, no emission).
Sizes are given at 32^3 and scale with n.

Families, one per rung of the ladder in notes/step4-general-model-plan.md:
    rung1  an empty box plus one glowing block at a random position, with a fixed color and brightness
    rung2  the fixed layout, with each pillar randomly on or off, and a random color and brightness
    rung3  the fixed pillars with their fixed lights, plus a random set of blockers
    rung4  everything random
"""

import numpy as np
import torch

from scene import SOLID

FAMILIES = ("rung1", "rung2", "rung3", "rung4")
WALL, FLOOR, CEILING = (0.6, 0.6, 0.62), (0.5, 0.5, 0.52), (0.75, 0.75, 0.75)
BLOCK_LIGHT = (3.0, 2.1, 1.2)  # rung 1's fixed glow, the hero room's warm pillar
# Rung 1's block side at 32^3. A 3^3 block spans about one direction texel at every level,
# so it flickers between probes and blotches the walls. At 5^3 each texel sees it through 2-3 rays.
BLOCK_SIDE = 5
LAYOUT_SEED = 0  # rungs 2 and 3 share the layout that rung 4 draws with this seed


def light(rng):
    """A random glow: a color with its largest channel at 1, times a brightness from 1 to 4."""
    c = rng.uniform(0.2, 1.0, 3)
    return (c / c.max() * rng.uniform(1.0, 4.0)).round(3).tolist()


def pillars(rng, n, count):
    """Non-overlapping pillars as [cx, cz, radius], clear of the walls and of the camera's end."""
    s, out = n / 32, []
    for _ in range(200):
        if len(out) == count:
            break
        r = rng.uniform(1.2, 2.5) * s
        # A pillar keeps a voxel of empty space to the walls, and stays out of the first quarter in z,
        # so the camera at the front never starts inside or right against one.
        cx, cz = rng.uniform(1 + r + s, n - 1 - r - s), rng.uniform(n / 4 + r, n - 1 - r - s)
        if all(np.hypot(cx - x, cz - z) > r + rr + 2 * s for x, z, rr in out):
            out.append([cx, cz, r])
    return [[round(v, 3) for v in p] for p in out]


def blockers(rng, n, count, pills):
    """Boxes on the floor as [x0, z0, x1, z1, height, r, g, b], in whole voxels, clear of the pillars."""
    s, out = n / 32, []
    for _ in range(200):
        if len(out) == count:
            break
        w, d = rng.integers(round(2 * s), round(7 * s) + 1, 2)
        h = int(rng.integers(round(3 * s), round(14 * s) + 1))
        x0 = int(rng.integers(1, n - 1 - w + 1))
        z0 = int(rng.integers(n // 4, n - 1 - d + 1))
        x1, z1 = x0 + int(w), z0 + int(d)
        # Keep a voxel of space between a blocker and any pillar, so a blocker never swallows a light.
        if all(np.hypot(np.clip(cx, x0, x1) - cx, np.clip(cz, z0, z1) - cz) > r + s for cx, cz, r in pills):
            alb = rng.uniform(0.3, 0.8) * rng.uniform(0.85, 1.0, 3)
            out.append([x0, z0, x1, z1, h] + alb.round(3).tolist())
    return out


def paint(n, pills, lights, blocks, glow_box=None):
    sigma, emission, albedo = (np.zeros((n, n, n, 3), np.float32) for _ in range(3))
    solid = np.full(3, SOLID, np.float32)
    # The shell: walls on x and z, floor at y = 0 and ceiling at y = n - 1.
    for sl, alb in (((0,), WALL), ((n - 1,), WALL), ((slice(None), 0), FLOOR), ((slice(None), n - 1), CEILING),
                    ((slice(None), slice(None), 0), WALL), ((slice(None), slice(None), n - 1), WALL)):
        sigma[sl], albedo[sl] = solid, alb
    c = np.arange(n) + 0.5
    X, Z = np.meshgrid(c, c, indexing="ij")
    for (cx, cz, r), glow in zip(pills, lights):
        xs, zs = np.nonzero((X - cx) ** 2 + (Z - cz) ** 2 <= r * r)
        sigma[xs, 1:n - 1, zs] = solid
        # Every pillar is light gray, lit or not. Rung 2 needs an off pillar to match an on pillar in sigma
        # and albedo, so that the room's light is exactly linear in the pillars' emission.
        albedo[xs, 1:n - 1, zs] = 0.7
        if glow is not None:
            emission[xs, 1:n - 1, zs] = glow
    for x0, z0, x1, z1, h, *alb in blocks:
        sigma[x0:x1, 1:1 + h, z0:z1], albedo[x0:x1, 1:1 + h, z0:z1] = solid, alb
    if glow_box is not None:
        (x0, y0, z0), k = glow_box, BLOCK_SIDE * n // 32
        sigma[x0:x0 + k, y0:y0 + k, z0:z0 + k] = solid
        emission[x0:x0 + k, y0:y0 + k, z0:z0 + k] = BLOCK_LIGHT
        albedo[x0:x0 + k, y0:y0 + k, z0:z0 + k] = np.array(BLOCK_LIGHT) / max(BLOCK_LIGHT)
    # Pillars and blocks reach into empty voxels only, so they never cut the shell open.
    shell = np.zeros((n, n, n), bool)
    shell[[0, -1]] = shell[:, [0, -1]] = shell[:, :, [0, -1]] = True
    assert (sigma[shell] == SOLID).all()
    return sigma, emission, albedo


def layout(n):
    """The fixed layout of rungs 2 and 3: four pillars, their lights and four blockers."""
    lay = np.random.default_rng([3, LAYOUT_SEED])
    pills = pillars(lay, n, 4)
    lights = [light(lay) for _ in pills]
    return pills, lights, blockers(lay, n, 4, pills)


def room(n, pills, lights, blocks, glow_box=None, device="cpu"):
    sigma, emission, albedo = paint(n, pills, lights, blocks, glow_box)
    # The camera stands just inside the front wall, at a third of the height, looking down the room.
    eye = np.array([n / 2, n / 3, 1.2], np.float32)
    return {k: torch.from_numpy(v).to(device) for k, v in
            (("emission", emission), ("sigma", sigma), ("albedo", albedo), ("eye", eye))}


def generate(family, seed, n=32, device="cpu"):
    assert family in FAMILIES, family
    rng = np.random.default_rng([FAMILIES.index(family), seed])
    fixed_pills, fixed_lights, fixed_blocks = layout(n)
    params, glow_box = {"family": family, "seed": seed, "n": n}, None
    if family == "rung1":
        k = BLOCK_SIDE * n // 32
        # The block floats anywhere inside the box with a voxel of space to the shell, past the camera.
        glow_box = [int(rng.integers(2, n - 2 - k + 1)), int(rng.integers(2, n - 2 - k + 1)),
                    int(rng.integers(n // 4, n - 2 - k + 1))]
        pills, lights, blocks = [], [], []
        params["block"] = glow_box
    elif family == "rung2":
        pills, blocks = fixed_pills, fixed_blocks
        lights = [light(rng) if rng.random() < 0.7 else None for _ in pills]
        if all(g is None for g in lights):
            lights[int(rng.integers(len(pills)))] = light(rng)
        params["lights"] = lights
    elif family == "rung3":
        pills, lights = fixed_pills, fixed_lights
        blocks = blockers(rng, n, int(rng.integers(0, 7)), pills)
        params["blockers"] = blocks
    else:
        pills = pillars(rng, n, int(rng.integers(1, 6)))
        lights = [light(rng) for _ in pills]
        blocks = blockers(rng, n, int(rng.integers(0, 7)), pills)
        params |= {"pillars": pills, "lights": lights, "blockers": blocks}
    return room(n, pills, lights, blocks, glow_box, device), params


if __name__ == "__main__":
    # Self-check: every family generates, deterministically, with no light in a wall and the eye in air.
    for fam in FAMILIES:
        for seed in range(50):
            a, p = generate(fam, seed)
            b, _ = generate(fam, seed)
            assert all(torch.equal(a[k], b[k]) for k in a), "not deterministic"
            e = a["eye"].long()
            assert (a["sigma"][e[0], e[1], e[2]] == 0).all(), "eye inside geometry"
            assert (a["emission"].sum(-1) > 0).any(), "no light"
        print(fam, "ok, last params:", p)
