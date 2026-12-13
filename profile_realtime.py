"""Where one pass-1 frame goes at 64^3: the exact cascade against the rung 3 learned march.

Run:
    uv run python profile_realtime.py            # hero room, then Cornell, then the hero room again
    uv run python profile_realtime.py room       # the hero room only

Each piece is timed per level, with torch.mps.synchronize around it, after a warm-up, as a mean of RUNS runs.
"CPU" is how long the Python call takes to return without a sync. MPS runs asynchronously, so when CPU is close
to the wall time, the frame is bound by issuing kernels rather than by the GPU.
Writes nothing. Changes nothing in the scripts it imports.
"""

import sys
import time

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

import train_rung3 as R3
from build_dataset import sync
from cascades import RES0, levels, merge, trace_level
from reference import DEV
from scene import SOLID, cornell_box, load_npz

RUNS = 5


def timed(f):
    """(wall ms, CPU ms to return without a sync), means of RUNS runs after one warm-up."""
    f()
    sync()
    wall = cpu = 0.0
    for _ in range(RUNS):
        t0 = time.perf_counter()
        f()
        t1 = time.perf_counter()
        sync()
        t2 = time.perf_counter()
        wall += t2 - t0
        cpu += t1 - t0
    return wall / RUNS * 1e3, cpu / RUNS * 1e3


def ops(f):
    """GPU kernels in one run, counted as leaf aten ops that do work. On MPS each one is about one kernel."""
    with profile(activities=[ProfilerActivity.CPU]) as p:
        f()
        sync()
    return sum(1 for e in p.events() if e.name.startswith("aten::") and not e.cpu_children and e.name not in NO_KERNEL)


# Leaf ops that only make views or allocate, and launch no kernel.
NO_KERNEL = {"aten::view", "aten::as_strided", "aten::_reshape_alias", "aten::empty", "aten::empty_strided",
             "aten::resize_", "aten::lift_fresh", "aten::detach", "aten::alias", "aten::_local_scalar_dense",
             "aten::set_", "aten::unsqueeze", "aten::squeeze", "aten::permute", "aten::expand", "aten::t"}


def merge_step(traced, merged_up, scene, i):
    """One level of cascades.merge: fold merged level i + 1 into level i. Kept equal to merge's loop body."""
    sigma = scene["sigma"]
    R, s, Xu = RES0 << i, 2 ** (i + 1), traced[i + 1].shape[-1]
    # Summing the 4 slices is about 250 times faster on MPS than .mean((1, 3)) over the two strided axes.
    x = merged_up.reshape(R, 2, R, 2, -1)
    up = (((x[:, 0, :, 0] + x[:, 0, :, 1]) + (x[:, 1, :, 0] + x[:, 1, :, 1])) * 0.25).reshape(R * R, 6, Xu, Xu, Xu)
    c = torch.arange(Xu, device=sigma.device) * s + s // 2
    valid = (sigma[c][:, c][:, :, c] < SOLID).any(-1).float()
    num = F.interpolate(up * valid, scale_factor=2, mode="trilinear", align_corners=False)
    den = F.interpolate(valid[None, None], scale_factor=2, mode="trilinear", align_corners=False)
    U = num / den.clamp(min=1e-6)
    L, T = traced[i][:, :3], traced[i][:, 3:]
    return torch.cat([L + T * U[:, :3], T * U[:, 3:]], 1)


def march_level(vol, i, n):
    """Level i of train_rung3.intervals alone, with the same direction chunks."""
    grid, dt, dirs = R3.GRIDS[n][i]
    X = vol.shape[-1]
    step = max(1, R3.CHUNK // (grid.shape[2] * R3.S))
    o = torch.cat([R3.march_volume(vol, grid[:, d:d + step], dt, dirs[d:d + step], n)
                   for d in range(0, len(dirs), step)], 1)
    return o.transpose(0, 1).reshape(-1, 6, X, X, X)


def mb(t):
    return t.numel() * t.element_size() / 1e6


def peak(f):
    """MPS memory the allocator holds after one run, from an empty cache: a high-water mark for f, in MB."""
    sync()
    torch.mps.empty_cache()
    base = torch.mps.driver_allocated_memory()
    f()
    sync()
    return (torch.mps.driver_allocated_memory() - base) / 1e6


def profile_scene(name, scene, models):
    n = scene["sigma"].shape[0]
    L = levels(n)
    print(f"\n=== {name}, {n}^3, {L} levels, pass 1, mean of {RUNS} runs ===")

    # Exact cascade: trace each level, then merge top-down.
    traced = [trace_level(scene, i) for i in range(L)]
    m = merge(traced, scene)
    print("path      level  part    wall ms   CPU ms   aten ops   interval MB")
    tot = {}
    for i in range(L):
        w, c = timed(lambda: trace_level(scene, i))
        k = ops(lambda: trace_level(scene, i))
        print(f"exact     {i}      trace   {w:8.1f} {c:8.1f} {k:9d}   {mb(traced[i]):10.1f}")
        tot["exact trace"] = tot.get("exact trace", 0) + w
    up = traced[-1]
    for i in reversed(range(L - 1)):
        w, c = timed(lambda: merge_step(traced, up, scene, i))
        k = ops(lambda: merge_step(traced, up, scene, i))
        up = merge_step(traced, up, scene, i)
        print(f"exact     {i}      merge   {w:8.1f} {c:8.1f} {k:9d}")
        tot["exact merge"] = tot.get("exact merge", 0) + w
    assert torch.equal(up, m[0]), "merge_step drifted from cascades.merge"
    w, c = timed(lambda: merge(traced, scene))
    print(f"exact     all    merge   {w:8.1f} {c:8.1f}   (one call)")
    w, c = timed(lambda: merge([trace_level(scene, i) for i in range(L)], scene))
    print(f"exact     all    total   {w:8.1f} {c:8.1f}   peak MPS {peak(lambda: merge([trace_level(scene, i) for i in range(L)], scene)):.0f} MB")

    for tag, model in models:
        vols = model(scene)
        w, c = timed(lambda: model(scene))
        print(f"{tag:9s} -      conv    {w:8.1f} {c:8.1f} {ops(lambda: model(scene)):9d}")
        R3.intervals(vols)  # builds the cached sample grids for this size
        for i in range(L):
            w, c = timed(lambda: march_level(vols[i], i, n))
            k = ops(lambda: march_level(vols[i], i, n))
            print(f"{tag:9s} {i}      march   {w:8.1f} {c:8.1f} {k:9d}   grid {mb(R3.GRIDS[n][i][0]):6.0f} MB")
        mt = R3.intervals(vols)
        w, c = timed(lambda: merge(mt, scene))
        print(f"{tag:9s} all    merge   {w:8.1f} {c:8.1f}   (one call)")
        w, c = timed(lambda: merge(R3.intervals(vols), scene))
        print(f"{tag:9s} all    total   {w:8.1f} {c:8.1f}   peak MPS {peak(lambda: merge(R3.intervals(vols), scene)):.0f} MB")


@torch.no_grad()
def main():
    models = []
    for tag in ("_lobes", "_fixed"):
        ck = torch.load(f"out/rung3/model{tag}.pt")
        mdl = R3.Pyramid(ck.get("lobes", False)).to(DEV)
        mdl.load_state_dict(ck["state"])
        models.append((tag[1:], mdl.eval()))
    room = load_npz("explainer/scenes/room_64.npz", DEV)
    cornell = cornell_box(64, DEV)
    # The hero room runs twice, before and after Cornell, to tell scene from order and heat.
    runs = (("hero room", room), ("cornell", cornell), ("hero room again", room))
    for name, scene in runs[:1] if sys.argv[1:] == ["room"] else runs:
        profile_scene(name, scene, models)


if __name__ == "__main__":
    main()
