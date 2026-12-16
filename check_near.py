"""Check the fused near-field kernel against the PyTorch near field, and time both.

Run:
    uv run python check_near.py          # statistics on a 32^3 room, Cornell, the hero room, and its 512^3 occupancy grid
    uv run python check_near.py time     # timing only, at 9, 16 and 36 rays, 32^3 and 64^3
    uv run python check_near.py direct   # self-check of the small lights' direct term, in seconds

The kernel draws different random rays from the PyTorch path, so the two can only agree statistically.
Every comparison is against a PyTorch reference at 256 rays per point, on random surface points.
Writes nothing.
"""

import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import procgen
import reference
import train_decoder as D
from build_dataset import sync
from reference import (DEV, NORMALS, NearField, brute_irradiance, code_grid, direct_light, radiant, small_lights,
                       teacher_grid, teacher_near, weights)
from scene import SOLID, cornell_box, load_npz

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


def polygon_irradiance(x, nx, corners, L):
    """Exact irradiance at points x with normals nx from a convex polygon of radiance L, by Lambert's formula.

    Each edge adds its angle as seen from x, times the cosine between the edge's plane and the normal.
    The polygon must lie wholly above each point's tangent plane, so nothing is clipped.
    """
    v = F.normalize(corners[None] - x[:, None], dim=-1)
    w = v.roll(-1, 1)
    angle = torch.acos((v * w).sum(-1).clamp(-1, 1))
    side = (F.normalize(torch.cross(v, w, dim=-1), dim=-1) * nx[:, None]).sum(-1)
    return (angle * side).sum(-1).abs()[:, None] / 2 * L


def check_direct(P=4096):
    """The direct term against Lambert's exact formula, the kernel against PyTorch, and no double counting.

    The room is an empty 32^3 box with one 2^3 glowing cube floating in it, and the points lie on the floor.
    From outside a convex cube, every face whose plane a point is in front of is wholly visible, so the cube's
    light at a floor point is the sum of Lambert's formula over those faces.
    """
    n, Le = 32, 8.0
    sigma = torch.zeros(n, n, n, 3, device=DEV)
    for axis in range(3):
        sigma.narrow(axis, 0, 1).fill_(SOLID)
        sigma.narrow(axis, n - 1, 1).fill_(SOLID)
    sigma[15:17, 20:22, 15:17] = SOLID
    emission = torch.zeros_like(sigma)
    emission[15:17, 20:22, 15:17] = Le
    scene = {"sigma": sigma, "emission": emission, "albedo": torch.full_like(sigma, 0.5),
             "eye": torch.tensor([n / 2, n / 2, -float(n)], device=DEV)}
    g = torch.Generator(device=DEV).manual_seed(0)
    o = torch.rand(P, 3, device=DEV, generator=g) * (n - 4) + 2
    o[:, 1] = 1.0
    up = torch.tensor([0.0, 1.0, 0.0], device=DEV).expand(P, 3)
    small, faces = small_lights(scene)
    assert small.sum() == 8 and len(faces[0]) == 24, "the cube should be one small light with 24 open faces"

    # Lambert's formula over the cube's six faces, each counted where the point is in front of its plane.
    exact = torch.zeros(P, 3, device=DEV)
    lo, hi = torch.tensor([15.0, 20.0, 15.0], device=DEV), torch.tensor([17.0, 22.0, 17.0], device=DEV)
    for axis in range(3):
        for end, sgn in ((lo, -1), (hi, 1)):
            a, b = [i for i in range(3) if i != axis]
            corners = torch.zeros(4, 3, device=DEV)
            corners[:, axis] = end[axis]
            corners[:, a] = torch.stack([lo[a], hi[a], hi[a], lo[a]])
            corners[:, b] = torch.stack([lo[b], lo[b], hi[b], hi[b]])
            front = (o[:, axis] - end[axis]) * sgn > 0
            exact += polygon_irradiance(o, up, corners, Le) * front[:, None]

    code, f = code_grid(sigma, emission * ~small[..., None])[0], radiant(faces, emission)
    reference.NEAR_FUSED = False
    torch_E = direct_light(code, f, o + 1e-3 * up, up, n, 1024)[0]
    reference.NEAR_FUSED = True
    kernel_E = direct_light(code, f, o + 1e-3 * up, up, n, 1024)[0]
    vs_exact = ((kernel_E - exact).abs().sum() / exact.sum()).item()
    vs_torch = ((kernel_E - torch_E).abs().sum() / torch_E.sum()).item()
    print(f"direct term at {P} floor points, 1024 rays: rel L1 against Lambert's formula {vs_exact:.4f}, "
          f"brightness {(kernel_E.sum() / exact.sum()).item():.4f}; kernel against PyTorch, same random numbers {vs_torch:.1e}")
    assert vs_exact < 0.01 and vs_torch < 1e-4

    # The teacher takes the cube out of the cascade and adds it back by shadow rays. Against brute force on
    # the full emission, light counted twice would show as a brightness ratio near 2, and light lost as 0.
    solid, cos = weights()
    split = (small, faces)
    L0, b = teacher_grid(scene, solid, cos, split)
    E = teacher_near(scene, L0, b, split).irradiance(o[:512], up[:512], 256, 1e-3)[0]
    truth = brute_irradiance(dict(scene, emission=emission + b), o[:512] + 1e-3 * up[:512],
                             torch.full((512,), 2, device=DEV), torch.ones(512, dtype=torch.bool, device=DEV), 4096)
    ratio = (E.sum() / truth.sum()).item()
    print(f"teacher against brute force at 512 floor points: brightness {ratio:.4f}, "
          f"rel L1 {((E - truth).abs().sum() / truth.sum()).item():.4f}")
    assert abs(ratio - 1) < 0.03, "the small light is counted twice or lost"
    print("direct self-check ok")


if __name__ == "__main__":
    {"time": timing, "direct": check_direct}.get(sys.argv[1] if sys.argv[1:] else "", check)()
