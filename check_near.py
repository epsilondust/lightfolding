"""Check the fused near-field kernel against the PyTorch near field, and time both.

Run:
    uv run python check_near.py          # statistics on a 32^3 room, Cornell, the hero room, and its 512^3 occupancy grid
    uv run python check_near.py time     # timing only, at 9, 16 and 36 rays, 32^3 and 64^3

The kernel draws different random rays from the PyTorch path, so the two can only agree statistically.
Every comparison is against a PyTorch reference at 256 rays per point, on random surface points.
Writes nothing.
"""

import sys
import time

import numpy as np
import torch

import procgen
import reference
import train_decoder as D
from build_dataset import sync
from reference import DEV, NearField, code_grid, weights
from scene import cornell_box, load_npz

P = 32768


def run(near, o, n, K, seed, fused):
    reference.NEAR_FUSED = fused
    E, var = near.irradiance(o, n, K, 1e-3, seed)
    reference.NEAR_FUSED = True
    return E, var


def stats(name, near, o, n, hf):
    """Overall and per-region means of the kernel and of PyTorch against a 256-ray PyTorch reference."""
    ref = run(near, o, n, 256, 0, False)[0]
    floor = (run(near, o, n, 256, 1, False)[0] - ref).abs().sum() / ref.sum()
    E256, _ = run(near, o, n, 256, 0, True)
    print(f"\n{name}: {len(o)} points, {hf.gt(0).float().mean():.0%} with any near-field hit")
    print(f"  per-point rel L1 against the 256-ray PyTorch reference: kernel 256 rays {(E256 - ref).abs().sum() / ref.sum():.4f}, "
          f"second PyTorch 256-ray run {floor:.4f}")
    regions = {"all": torch.ones_like(hf, dtype=torch.bool), "open (no hit)": hf == 0, "some hits (0-0.5)": (hf > 0) & (hf <= 0.5),
               "enclosed (over 0.5)": hf > 0.5}
    for axis, a in enumerate("xyz"):
        for sgn, c in ((1, "+"), (-1, "-")):
            regions[f"normal {c}{a}"] = n[:, axis] == sgn
    rows = {}
    for K in (9, 36, 256):
        for fused in (True, False):
            if K == 256 and not fused:
                continue
            E, var = (E256, None) if K == 256 else run(near, o, n, K, 2, fused)
            rows[K, fused] = E
    vt, vk = run(near, o, n, 36, 3, False)[1], run(near, o, n, 36, 3, True)[1]
    print(f"  mean variance estimate at 36 rays, kernel / PyTorch: {vk.mean() / vt.mean():.4f}")
    print("  mean irradiance / reference mean, by region (kernel 9, PyTorch 9, kernel 36, PyTorch 36, kernel 256):")
    for r, m in regions.items():
        if m.sum() == 0:
            continue
        cols = [rows[k][m].sum() / ref[m].sum() for k in ((9, True), (9, False), (36, True), (36, False), (256, True))]
        print(f"    {r:22s} {int(m.sum()):6d} pts  " + "  ".join(f"{c:.4f}" for c in cols))


def check():
    solid, cos = weights()
    g = torch.Generator(device=DEV).manual_seed(0)
    cornell = cornell_box(64, DEV)
    scenes = (("32^3 rung 3 room, seed 224", procgen.generate("rung3", 224, 32, DEV)[0]),
              ("Cornell 64^3", cornell), ("hero room 64^3", load_npz("explainer/scenes/room_64.npz", DEV)))
    for name, scene in scenes:
        room = D.Room(scene, solid, cos)
        o, n = D.sample_faces(room.faces, P, g)
        hf = room.hit_fraction(o, n)
        stats(name, room.near, o, n, hf)
        if name.startswith("hero"):
            # The mesh picture's near field walks a fine occupancy grid, 8 fine voxels per coarse voxel.
            fine = np.load("out/room_64/occupancy_512.npz")
            near = NearField(torch.from_numpy(fine["code"]).to(DEV), torch.from_numpy(fine["palette"]).to(DEV),
                             dict(scene, emission=scene["emission"] + room.b), room.L0, room.b)
            stats("hero room, 512^3 occupancy grid (k = 8)", near, o[:8192], n[:8192], hf[:8192])


def timed(f, runs=5):
    f()
    sync()
    t0 = time.perf_counter()
    for _ in range(runs):
        f()
    sync()
    return (time.perf_counter() - t0) / runs * 1e3


def timing():
    solid, cos = weights()
    g = torch.Generator(device=DEV).manual_seed(0)
    print(f"near field at {P} points, means of 5 runs after a warm-up, PyTorch and kernel back to back")
    for n in (32, 64):
        room = D.Room(procgen.generate("rung3", 0, n, DEV)[0], solid, cos)
        o, nrm = D.sample_faces(room.faces, P, g)
        for K in (9, 16, 36):
            t = timed(lambda: run(room.near, o, nrm, K, 0, False))
            f = timed(lambda: run(room.near, o, nrm, K, 0, True))
            print(f"  {n}^3, {K:2d} rays: PyTorch {t:6.2f} ms, kernel {f:5.2f} ms, {t / f:5.0f}x")
        lit = dict(room.scene, emission=room.scene["emission"] + room.b)
        print(f"  {n}^3 code_grid: {timed(lambda: code_grid(lit['sigma'], room.scene['emission'])):.2f} ms")


if __name__ == "__main__":
    timing() if sys.argv[1:] == ["time"] else check()
