"""Build training data for the general model: procedural rooms and their merged cascade light.

Run:
    uv run python build_dataset.py --family rung1 --count 256 --seed 0 --n 32
    uv run python build_dataset.py --family rung1 --contact

Rooms come from procgen.py. Each gets the same two-pass light grid as reference.py: merge, one
bounce, merge again. Shards of up to 32 rooms go to data/<family>/shard_<first seed>.pt, each holding:
    emission, sigma, albedo  (rooms, n, n, n, 3) fp16, the scene grids
    L0                       (rooms, 64 texels, 3, n, n, n) fp16, merged level-0 radiance after the bounce
    valid                    (rooms, n, n, n) bool, the probes outside solids, as the merge masks them
    params                   a list of the generator's parameters, one dict per room
--contact renders 8 rooms of the family as voxel pictures instead, to out/procgen/contact_<family>.png.
The pictures are lit by the training teacher, which samples small lights directly; --teacher cascade gives
the cascade-only light of earlier runs. The shards keep the cascade-only L0, since a direct split would
need each room's small-light faces stored beside it.
"""

import argparse
import math
import os
import time

import numpy as np
import torch
from PIL import Image

import procgen
import reference
from reference import (DEV, NORMALS, NearField, camera_hits, code_grid, denoise, light_grid, shade, split_lights,
                       teacher_grid, teacher_near, tonemap, weights)
from scene import SOLID

SHARD = 32


def sync():
    torch.mps.synchronize() if DEV == "mps" else None


def render(scene, L0, b, near=None):
    """The voxel picture lit by L0, as reference.py makes it: near field at 64 rays, denoised.
    near is the room's own near field, such as the teacher's. Without one, L0 is taken to carry all the light.
    Returns linear RGB per pixel and the mask of diffuse pixels, the ones error is measured on."""
    lit = dict(scene, emission=scene["emission"] + b)
    hit, hit_idx, _, normal, L_cam, T_cam, pos = camera_hits(lit)
    near = near or NearField(*code_grid(lit["sigma"], scene["emission"]), lit, L0, b)
    nrm = NORMALS.to(DEV)[normal]
    E, var = torch.zeros(len(hit), 3, device=DEV), torch.zeros(len(hit), device=DEV)
    E[hit], var[hit] = near.irradiance(pos[hit], nrm[hit], 64, 1e-3)
    res = math.isqrt(len(hit))
    ok = hit & (scene["emission"][hit_idx[:, 0], hit_idx[:, 1], hit_idx[:, 2]].sum(-1) == 0)
    g = lambda t: t.reshape(res, res, -1)
    E = denoise(g(E), var.reshape(res, res), ok.reshape(res, res), g(pos), g(nrm), scene["eye"]).reshape(-1, 3)
    rgb, diffuse = shade(scene, hit, hit_idx, E)
    return L_cam + T_cam * rgb, diffuse


def picture(scene, L0, b, near=None):
    rgb, diffuse = render(scene, L0, b, near)
    # Each tile is exposed on its own, since the rooms differ a lot in brightness.
    return tonemap(rgb, torch.quantile(rgb[diffuse].max(-1).values, 0.99), math.isqrt(len(rgb)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=procgen.FAMILIES)
    ap.add_argument("--count", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0, help="first room's seed; rooms use seed, seed + 1, ...")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--contact", action="store_true", help="render 8 rooms to a contact sheet instead")
    ap.add_argument("--teacher", choices=("direct", "cascade"), default="direct",
                    help="light the contact sheet with small lights sampled directly, or by the cascade alone")
    args = ap.parse_args()
    reference.DIRECT = args.teacher == "direct"
    solid, cos = weights()

    if args.contact:
        tiles = []
        for s in range(args.seed, args.seed + 8):
            scene, _ = procgen.generate(args.family, s, args.n, DEV)
            split = split_lights(scene)
            L0, b = teacher_grid(scene, solid, cos, split)
            tiles.append(picture(scene, L0, b, teacher_near(scene, L0, b, split)))
        sheet = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
        os.makedirs("out/procgen", exist_ok=True)
        path = f"out/procgen/contact_{args.family}.png"
        Image.fromarray(sheet).save(path)
        print(f"saved {path}")
        return

    out = f"data/{args.family}"
    os.makedirs(out, exist_ok=True)
    t_start, nbytes = time.time(), 0
    for first in range(args.seed, args.seed + args.count, SHARD):
        seeds = range(first, min(first + SHARD, args.seed + args.count))
        rooms = {k: [] for k in ("emission", "sigma", "albedo", "L0", "valid")}
        params = []
        for s in seeds:
            scene, p = procgen.generate(args.family, s, args.n, DEV)
            L0, _, _ = light_grid(scene, solid, cos)
            for k in ("emission", "sigma", "albedo"):
                rooms[k].append(scene[k].half().cpu())
            rooms["L0"].append(L0.half().cpu())
            rooms["valid"].append((scene["sigma"] < SOLID).any(-1).cpu())
            params.append(p)
        shard = {k: torch.stack(v) for k, v in rooms.items()} | {"params": params}
        assert torch.isfinite(shard["L0"]).all(), "L0 overflowed fp16"
        path = f"{out}/shard_{first:06d}.pt"
        torch.save(shard, path)
        nbytes += os.path.getsize(path)
        done = seeds[-1] - args.seed + 1
        print(f"{path}: {len(seeds)} rooms, {(time.time() - t_start) / done:.2f} s per room so far", flush=True)
    print(f"{args.count} rooms in {time.time() - t_start:.0f} s, {(time.time() - t_start) / args.count:.2f} s and "
          f"{nbytes / args.count / 1e6:.1f} MB per room")


if __name__ == "__main__":
    main()
