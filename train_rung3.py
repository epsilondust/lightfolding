"""Rung 3 of step 4: blockers move, and the model predicts the cascade's raw intervals.

Run:
    uv run python train_rung3.py smoke      # autograd through the merge, and the real cascade unchanged
    uv run python train_rung3.py overfit    # train on one room, against the mip baseline
    uv run python train_rung3.py build      # data/rung3: 256 rooms
    uv run python train_rung3.py train      # train on seeds 0-223, then evaluate
    uv run python train_rung3.py eval       # evaluate a saved checkpoint again
    uv run python train_rung3.py real --tag _lobes   # run a checkpoint on Cornell and the hero room at 64^3

The model follows "Likely model shape" in notes/step4-general-model-plan.md. A pyramid 3D conv net reads
the scene once and writes one volume per level, at that level's probe spacing, holding glow RGB and density
RGB per cell. Each interval then takes S fixed samples of its level's volume and composites them with
Beer-Lambert, as cascades.march does. The intervals go through the existing merge, unchanged.
The mip baseline runs the same march and merge on plain averages of the scene, with no network.
"""

import argparse
import glob
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import procgen
from build_dataset import SHARD, render, sync
from cascades import INTERVAL0, RES0, directions, exact_merge, levels, merge, trace_level
from reference import DEV, bounce, camera_hits, light_grid, tonemap, weights
from scene import SOLID, cornell_box, load_npz

FAMILY, HELD, N = "rung3", 224, 32
S = 8  # samples per interval, at every level
SUBSET = 32768  # stored real intervals per level and room, for the auxiliary loss


def cascade(scene, solid, cos):
    """The real cascade, as light_grid runs it, keeping pass 1: (pass-1 intervals, pass-1 L0, final L0, bounce)."""
    L = levels(scene["sigma"].shape[0])
    # The raw pass-1 intervals are traced on their own for the stored subset. The merged light comes from
    # exact_merge, as in light_grid, so the two agree bit for bit.
    traced = [trace_level(scene, i) for i in range(L)]
    m1 = exact_merge(scene)[0]
    b = bounce(scene, m1, solid, cos)
    lit = dict(scene, emission=scene["emission"] + b)
    return traced, m1[:, :3], exact_merge(lit)[0][:, :3], b


def sample_grid(n, level):
    """Where each interval of a level takes its S samples, as grid_sample coordinates (1, D, P, S, 3), and dt."""
    s, X = 2**level, n >> level
    dirs = directions(RES0 << level, DEV)
    c = (torch.arange(X, device=DEV) + 0.5) * s
    probes = torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    t0, t1 = INTERVAL0 * (2**level - 1), INTERVAL0 * (2 ** (level + 1) - 1)
    # Samples sit at the middles of S equal steps, as in cascades.march.
    t = t0 + (torch.arange(S, device=DEV) + 0.5) / S * (t1 - t0)
    x = probes[None, :, None] + t[None, None, :, None] * dirs[:, None, None]
    # grid_sample takes (x, y, z) as (W, H, D), and the volumes are indexed [x, y, z], so the axes flip.
    return (x / n * 2 - 1).flip(-1)[None], (t1 - t0) / S, dirs


GRIDS = {}
# Most samples marched at once. A 32^3 room marches each level in one piece. A 64^3 room has 8 times the probes,
# so its levels are marched a few directions at a time, which gives the same result in less memory.
CHUNK = 1 << 24


def march_volume(vol, grid, dt, dirs, n):
    """March one level's volume along the intervals in grid: (6, D, P), light then transmittance."""
    if len(vol) == 24:
        # Everything interpolates linearly. The mean glow and density are read as in the plain path.
        # Each interval then scales them by 2 sigmoid(c . d) at its own direction d, which keeps them
        # positive and leaves them unchanged at c = 0. So a cell can block from one side and pass from the other.
        s = F.grid_sample(vol[None], grid, align_corners=False)[0]  # (24, D, P, S)
        lobe = 2 * torch.sigmoid(torch.einsum("cqdps,dq->cdps", s[6:].reshape(6, 3, *s.shape[1:]), dirs))
        glow, sig = s[:3] / s[3:6].clamp(min=1e-6) * lobe[:3], s[3:6] * lobe[3:]
    else:
        # Glow is interpolated premultiplied by density, then divided out again. Interpolating glow on its
        # own halves it at an emitter's edge, where density is halved too, and the ray gathered half the light.
        # Outside the grid reads as zero, which is empty space, as in the real march.
        pm = torch.cat([vol[:3] * vol[3:], vol[3:]])
        # Level 0's volume has the scene's resolution. Reading it nearest, as the real march reads voxels,
        # makes the march exact when the volume is the scene. Trilinear there spread glow half a voxel past
        # every emitter's surface. The coarser levels read trilinearly.
        mode = "nearest" if vol.shape[-1] == n else "bilinear"
        s = F.grid_sample(pm[None], grid, mode=mode, align_corners=False)[0]  # (6, D, P, S)
        glow, sig = s[:3] / s[3:].clamp(min=1e-6), s[3:]
    alpha = 1 - torch.exp(-sig * dt)
    # The light let through before each sample, as cascades.march accumulates it.
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1 - alpha], -1), -1)
    return torch.cat([(T[..., :-1] * alpha * glow).sum(-1), T[..., -1]])  # (6, D, P)


def intervals(vols):
    """March every level's volume into intervals laid out like trace_level's: (D, 6, X, X, X).

    A volume is either (6, X, X, X), glow and density, or (24, X, X, X) with directional lobes: premultiplied
    glow and density (6), then 3 direction coefficients per channel for glow (9) and for density (9).
    The scene's size is level 0's size, so the same model marches a 32^3 or a 64^3 scene.
    """
    n = vols[0].shape[-1]
    if n not in GRIDS:
        GRIDS[n] = [sample_grid(n, i) for i in range(levels(n))]
    out = []
    for vol, (grid, dt, dirs) in zip(vols, GRIDS[n]):
        X = vol.shape[-1]
        step = max(1, CHUNK // (grid.shape[2] * S))
        o = torch.cat([march_volume(vol, grid[:, d:d + step], dt, dirs[d:d + step], n)
                       for d in range(0, len(dirs), step)], 1)
        out.append(o.transpose(0, 1).reshape(-1, 6, X, X, X))
    return out


def mip(scene):
    """The baseline volumes: plain averages of the scene over each level's cells.
    Glow is averaged with density as the weight, which is how an emitting fog of that density would glow."""
    sig = scene["sigma"].permute(3, 0, 1, 2)
    se = (scene["emission"] * scene["sigma"]).permute(3, 0, 1, 2)
    vols = []
    for i in range(levels(sig.shape[-1])):
        s, e = (F.avg_pool3d(t[None], 2**i)[0] for t in (sig, se)) if i else (sig, se)
        vols.append(torch.cat([e / s.clamp(min=1e-6), s]))
    return vols


class Pyramid(nn.Module):
    """Reads the scene once and writes one glow and density volume per level above 0. The conv blocks, the strided
    downsampling and the output head are shared by every level, since each level needs the same view of
    about 8 cells in its own spacing."""

    def __init__(self, lobes=False, C=32):
        super().__init__()
        self.lobes = lobes
        self.stem = nn.Conv3d(6, C, 3, padding=1)
        self.convs = nn.ModuleList(nn.Conv3d(C, C, 3, padding=1) for _ in range(4))
        self.down = nn.Conv3d(C, C, 2, stride=2)
        self.head = nn.Conv3d(C, 24 if lobes else 6, 1)
        # The head predicts a correction to the mip volumes, and it starts at zero, so the untrained model
        # is the mip baseline. Run 1 started from a near-clear volume, with no such anchor, and collapsed.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, scene):
        x = torch.cat([scene["emission"], scene["sigma"] / SOLID], -1).permute(3, 0, 1, 2)[None]
        # Level 0 is the scene itself. Its volume has the scene's resolution, and the march reads it nearest,
        # so it is exact there, and a learned volume could only add error.
        h, vols = F.relu(self.stem(x)), [x[0, :3].clone(), scene["sigma"].permute(3, 0, 1, 2)]
        vols = [torch.cat(vols)]
        # The mip volumes, in softplus's input space, which is where the head's corrections add.
        base = [torch.log(torch.expm1(m.clamp(min=1e-4))) for m in mip(scene)]
        # A 64^3 scene has one more level than the training rooms, and it runs the shared blocks once more.
        for i in range(1, levels(x.shape[-1])):
            h = F.relu(self.down(h))
            # Two residual blocks of two 3^3 convolutions see 9 cells across.
            for a, b in zip(self.convs[::2], self.convs[1::2]):
                h = h + b(F.relu(a(h)))
            o = self.head(h)[0]
            # The mean glow and density stay positive through softplus, and they are activated before the march
            # interpolates them. An earlier lobe draft interpolated softplus's inputs instead. Between a solid
            # and an empty cell those fall off like a logarithm, which hollowed out walls at the coarse levels:
            # the untrained model saw 25 times the light at level 3.
            v = F.softplus(base[i] + o[:6])
            v = torch.cat([v[:3] * v[3:], v[3:]]) if self.lobes else v
            vols.append(torch.cat([v, o[6:]]))
        return vols


def two_pass(volumes, scene, solid, cos):
    """Pass 1, the bounce from pass 1's L0, then pass 2: as light_grid, with volumes in place of the trace."""
    m1 = merge(intervals(volumes(scene)), scene)[0]
    b = bounce(scene, m1, solid, cos)
    lit = dict(scene, emission=scene["emission"] + b)
    return m1[:, :3], merge(intervals(volumes(lit)), lit)[0][:, :3], b


def gather(traced, idx):
    """The intervals at flat (direction, probe) indices idx, one row per level: (levels, K, 6)."""
    return torch.stack([t.transpose(0, 1).reshape(6, -1)[:, i.long()].T for t, i in zip(traced, idx)])


def losses(model, room, aux_w):
    traced = intervals(model(room))
    m = merge(traced, room)[0][:, :3]
    v = room["valid"].float()
    main = (((m - room["L1"]) ** 2 / (m.detach() ** 2 + 1.0)) * v).sum() / (v.sum() * 192)
    p, y = gather(traced, room["sub_idx"]), room["sub_val"]
    # L uses the same relative L2. T is in [0, 1] and mostly near 0 or 1, so plain L2 suits it.
    aux = ((p[..., :3] - y[..., :3]) ** 2 / (p[..., :3].detach() ** 2 + 1.0)).mean() + ((p[..., 3:] - y[..., 3:]) ** 2).mean()
    return main, aux, main + aux_w * aux


def rel_l1(a, y, v):
    return ((a - y).abs() * v).sum().item(), (y * v).sum().item()


def to_dev(shard, i):
    room = {k: shard[k][i].to(DEV).float() for k in ("emission", "sigma", "albedo", "L1", "L0")}
    room["valid"] = shard["valid"][i].to(DEV)
    room["sub_idx"], room["sub_val"] = shard["sub_idx"][i].to(DEV), shard["sub_val"][i].to(DEV).float()
    return room


def smoke():
    solid, cos = weights()
    scene, p = procgen.generate(FAMILY, 0, N, DEV)
    traced = [trace_level(scene, i).requires_grad_() for i in range(levels(N))]
    merge(traced, scene)[0][:, :3].sum().backward()
    print("autograd through merge:", ", ".join(f"level {i} grad finite {bool(t.grad.isfinite().all())}, "
                                              f"nonzero {bool(t.grad.abs().sum() > 0)}" for i, t in enumerate(traced)))
    _, _, L0, b = cascade(scene, solid, cos)
    L0r, br, _ = light_grid(scene, solid, cos)
    print("cascade() matches light_grid bit for bit:", torch.equal(L0, L0r) and torch.equal(b, br))


def overfit(steps, lobes, aux_w):
    solid, cos = weights()
    seed = next(s for s in range(100) if len(procgen.generate(FAMILY, s, N)[1]["blockers"]) >= 4)
    scene, p = procgen.generate(FAMILY, seed, N, DEV)
    traced, L1, L0, b = cascade(scene, solid, cos)
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = [torch.randint(0, t[:, 0].numel(), (SUBSET,), generator=g).to(DEV) for t in traced]
    room = dict(scene, L1=L1, L0=L0, valid=(scene["sigma"] < SOLID).any(-1), sub_idx=idx, sub_val=gather(traced, idx))
    v = room["valid"].float()
    with torch.no_grad():
        e, t = rel_l1(merge(intervals(mip(scene)), scene)[0][:, :3], L1, v)
    print(f"room seed {seed} ({len(p['blockers'])} blockers). mip baseline pass-1 rel L1 {e / t:.4f}")
    train_loop(Pyramid(lobes).to(DEV), lambda step: room, steps, aux_w, log=steps)
    with torch.no_grad():
        e, t = rel_l1(merge(intervals(MODEL(room)), room)[0][:, :3], L1, v)
    print(f"overfit pass-1 rel L1 {e / t:.4f}")
    # Every real interval of the room, per level: the model must keep glow at the upper levels and beat mip on T.
    with torch.no_grad():
        for name, vol in (("model", MODEL), ("mip", mip)):
            err = [((a[:, :3] - r[:, :3]).abs().sum() / r[:, :3].sum(), (a[:, 3:] - r[:, 3:]).abs().sum() / r[:, 3:].sum(),
                    a[:, :3].sum() / r[:, :3].sum()) for a, r in zip(intervals(vol(room)), traced)]
            print(f"{name:5s} interval rel L1 per level  L: " + ", ".join(f"{x[0]:.3f}" for x in err)
                  + "   T: " + ", ".join(f"{x[1]:.4f}" for x in err) + "   L sum / real: " + ", ".join(f"{x[2]:.3f}" for x in err))


MODEL = None


def train_loop(model, pick, steps, aux_w, log=500, minutes=None):
    """Steps of Adam with a warm-up and a cosine decay. With minutes, the schedule follows elapsed time
    instead of the step count, and training stops when the time is up. Another job sharing the GPU then
    costs steps, not the end of the schedule."""
    global MODEL
    MODEL = model
    torch.manual_seed(0)
    # Run 1 collapsed at a peak of 2e-3: the loss jumped eightfold for half the run, and the upper levels'
    # glow died. The peak is now 5e-4, and gradients are clipped.
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0 = time.time()
    step = 0
    while True:
        step += 1
        f = (time.time() - t0) / (60 * minutes) if minutes else (step - 1) / steps
        if f >= 1:
            step -= 1
            break
        for g in opt.param_groups:
            g["lr"] = 5e-4 * min(f / 0.05, 0.5 * (1 + math.cos(math.pi * f)))
        main, aux, loss = losses(model, pick(step), aux_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log == 0:
            sync()
            print(f"step {step}: main {main.item():.5f}, aux {aux.item():.5f}, "
                  f"{(time.time() - t0) / step * 1e3:.0f} ms/step", flush=True)
    sync()
    return time.time() - t0, step


def build():
    solid, cos = weights()
    os.makedirs(f"data/{FAMILY}", exist_ok=True)
    t_start, nbytes = time.time(), 0
    for first in range(0, 256, SHARD):
        rooms = {k: [] for k in ("emission", "sigma", "albedo", "L1", "L0", "valid", "sub_idx", "sub_val")}
        params = []
        for s in range(first, first + SHARD):
            scene, p = procgen.generate(FAMILY, s, N, DEV)
            traced, L1, L0, _ = cascade(scene, solid, cos)
            g = torch.Generator(device="cpu").manual_seed(s)
            idx = [torch.randint(0, t[:, 0].numel(), (SUBSET,), generator=g).to(DEV) for t in traced]
            for k in ("emission", "sigma", "albedo"):
                rooms[k].append(scene[k].half().cpu())
            rooms["L1"].append(L1.half().cpu())
            rooms["L0"].append(L0.half().cpu())
            rooms["valid"].append((scene["sigma"] < SOLID).any(-1).cpu())
            rooms["sub_idx"].append(torch.stack(idx).int().cpu())
            rooms["sub_val"].append(gather(traced, idx).half().cpu())
            params.append(p)
        shard = {k: torch.stack(v) for k, v in rooms.items()} | {"params": params}
        assert torch.isfinite(shard["L1"]).all() and torch.isfinite(shard["L0"]).all(), "overflowed fp16"
        path = f"data/{FAMILY}/shard_{first:06d}.pt"
        torch.save(shard, path)
        nbytes += os.path.getsize(path)
        print(f"{path}: {(time.time() - t_start) / (first + SHARD):.2f} s per room so far", flush=True)
    print(f"256 rooms in {time.time() - t_start:.0f} s, {nbytes / 256 / 1e6:.1f} MB per room, {nbytes / 1e9:.1f} GB")


def load_shards():
    shards = [torch.load(f) for f in sorted(glob.glob(f"data/{FAMILY}/shard_*.pt"))]
    assert [p["seed"] for s in shards for p in s["params"]] == list(range(256)), "expected seeds 0..255 in order"
    return shards


def train(minutes, aux_w, tag, lobes):
    shards = load_shards()
    # Only the training rooms live on the GPU during training: about 3 GB.
    rooms = [to_dev(s, i) for s in shards for i in range(len(s["params"]))][:HELD]
    rng = np.random.default_rng(0)
    train_s, steps = train_loop(Pyramid(lobes).to(DEV), lambda step: rooms[rng.integers(HELD)], None, aux_w,
                                minutes=minutes)
    del rooms
    os.makedirs("out/rung3", exist_ok=True)
    nparams = sum(p.numel() for p in MODEL.parameters())
    torch.save({"state": MODEL.state_dict(), "steps": steps, "aux_w": aux_w, "train_s": train_s, "lobes": lobes},
               f"out/rung3/model{tag}.pt")
    print(f"model: {nparams} parameters, {nparams * 4 / 1e6:.2f} MB in fp32; trained {train_s:.0f} s, "
          f"{train_s / steps * 1e3:.0f} ms/step; saved out/rung3/model{tag}.pt")
    evaluate(MODEL, shards, tag)


@torch.no_grad()
def evaluate(model, shards, tag):
    solid, cos = weights()
    model.eval()
    L = levels(N)
    # Sums of |error| and of target: pass-1 L0 and final L0, per split and method.
    acc = {(sp, m, q): [0.0, 0.0] for sp in ("train", "held") for m in ("model", "mip") for q in ("L1", "L0")}
    lev = {(m, q): torch.zeros(L, 2) for m in ("model", "mip") for q in ("L", "T")}
    for s in shards:
        for i, p in enumerate(s["params"]):
            room, sp = to_dev(s, i), "held" if p["seed"] >= HELD else "train"
            v = room["valid"].float()
            for m, vol in (("model", model), ("mip", mip)):
                m1, L0, _ = two_pass(vol, room, solid, cos)
                for q, a in (("L1", m1), ("L0", L0)):
                    e, t = rel_l1(a, room[q], v)
                    acc[sp, m, q][0] += e
                    acc[sp, m, q][1] += t
                if sp == "held":
                    g, y = gather(intervals(vol(room)), room["sub_idx"]), room["sub_val"]
                    for q, c in (("L", slice(0, 3)), ("T", slice(3, 6))):
                        lev[m, q][:, 0] += (g[..., c] - y[..., c]).abs().sum((1, 2)).cpu()
                        lev[m, q][:, 1] += y[..., c].sum((1, 2)).cpu()
    for m in ("model", "mip"):
        print(f"{m:5s} rel L1  pass-1 L0: train {acc['train', m, 'L1'][0] / acc['train', m, 'L1'][1]:.4f}, "
              f"held-out {acc['held', m, 'L1'][0] / acc['held', m, 'L1'][1]:.4f}   final L0 after bounce: "
              f"train {acc['train', m, 'L0'][0] / acc['train', m, 'L0'][1]:.4f}, "
              f"held-out {acc['held', m, 'L0'][0] / acc['held', m, 'L0'][1]:.4f}")
    for m in ("model", "mip"):
        print(f"{m:5s} held-out interval rel L1 per level  L: "
              + ", ".join(f"{x:.3f}" for x in (lev[m, 'L'][:, 0] / lev[m, 'L'][:, 1]).tolist())
              + "   T: " + ", ".join(f"{x:.4f}" for x in (lev[m, 'T'][:, 0] / lev[m, 'T'][:, 1]).tolist()))

    # Frame time for one room, pass 1: the conv net once, then march plus merge, against trace plus merge.
    room = to_dev(shards[-1], 0)
    def timed(f):
        for _ in range(3):
            f()
        sync()
        t0 = time.time()
        for _ in range(10):
            f()
        sync()
        return (time.time() - t0) / 10 * 1e3
    vols = model(room)
    t_net = timed(lambda: model(room))
    t_march = timed(lambda: merge(intervals(vols), room))
    t_real = timed(lambda: merge([trace_level(room, i) for i in range(L)], room))
    print(f"frame time, one {N}^3 room, pass 1: conv net {t_net:.1f} ms, march + merge {t_march:.1f} ms, "
          f"real trace + merge {t_real:.1f} ms")

    # Pictures of held-out rooms with at least two blockers in view: cascade, model, mip baseline.
    # Each half uses its own bounce, so neither leans on the cascade's.
    shown = 0
    for s in range(HELD, 256):
        scene, p = procgen.generate(FAMILY, s, N, DEV)
        if blockers_in_view(scene, p) < 2:
            continue
        _, _, L0, b = cascade(scene, solid, cos)
        imgs, rgb = [], []
        for L0x, bx in [(L0, b)] + [two_pass(vol, scene, solid, cos)[1:] for vol in (model, mip)]:
            torch.manual_seed(0)
            rgb.append(render(scene, L0x.contiguous(), bx))
        cas, d = rgb[0]
        scale, res = torch.quantile(cas[d].max(-1).values, 0.99), math.isqrt(len(cas))
        path = f"out/rung3/held_s{s}{tag}.png"
        Image.fromarray(np.concatenate([tonemap(x, scale, res) for x, _ in rgb], 1)).save(path)
        print(f"{path} (cascade | model | mip): " + ", ".join(
            f"{m} picture rel L1 {(x[d] - cas[d]).abs().sum() / cas[d].sum():.4f}, brightness {x[d].sum() / cas[d].sum():.4f}"
            for m, (x, _) in zip(("model", "mip"), rgb[1:])))
        shown += 1
        if shown == 2:
            break


@torch.no_grad()
def real(tag):
    """Run a trained model on the two real scenes, Cornell and the hero room, at their native 64^3.

    Both are far outside the training set: twice the size, and nothing like a procgen room. The pictures use
    reference.py's camera and picture path, so they line up with out/cascade.png and out/room_64/cascade.png.
    """
    solid, cos = weights()
    ck = torch.load(f"out/rung3/model{tag}.pt")
    model = Pyramid(ck.get("lobes", False)).to(DEV)
    model.load_state_dict(ck["state"])
    model.eval()
    cornell = cornell_box(64, DEV)
    # reference.py's default Cornell eye, looking in through the open front. render() needs it in the scene.
    cornell["eye"] = torch.tensor([32.0, 32.0, -64.0], device=DEV)
    for name, scene in (("cornell", cornell), ("room64", load_npz("explainer/scenes/room_64.npz", DEV))):
        n = scene["sigma"].shape[0]
        v = (scene["sigma"] < SOLID).any(-1).float()
        _, m1, L0, b = cascade(scene, solid, cos)
        imgs = [(L0, b)]
        line = []
        for m, vol in (("model", model), ("mip", mip)):
            m1x, L0x, bx = two_pass(vol, scene, solid, cos)
            e, t = rel_l1(m1x, m1, v)
            line.append(f"{m} pass-1 L0 rel L1 {e / t:.4f}")
            imgs.append((L0x, bx))
        rgb = []
        for L0x, bx in imgs:
            torch.manual_seed(0)
            rgb.append(render(scene, L0x.contiguous(), bx))
        cas, d = rgb[0]
        scale, res = torch.quantile(cas[d].max(-1).values, 0.99), math.isqrt(len(cas))
        path = f"out/rung3/{name}{tag}.png"
        Image.fromarray(np.concatenate([tonemap(x, scale, res) for x, _ in rgb], 1)).save(path)
        print(f"{path} (cascade | model | mip), {n}^3, {levels(n)} levels: " + ", ".join(line) + "; " + ", ".join(
            f"{m} picture rel L1 {(x[d] - cas[d]).abs().sum() / cas[d].sum():.4f}, brightness {x[d].sum() / cas[d].sum():.4f}"
            for m, (x, _) in zip(("model", "mip"), rgb[1:])))

        # Frame time, pass 1: the conv net once, then march plus merge, against trace plus merge.
        def timed(f):
            f()
            sync()
            t0 = time.time()
            for _ in range(5):
                f()
            sync()
            return (time.time() - t0) / 5 * 1e3
        vols = model(scene)
        t_net = timed(lambda: model(scene))
        t_march = timed(lambda: merge(intervals(vols), scene))
        t_real = timed(lambda: merge([trace_level(scene, i) for i in range(levels(n))], scene))
        print(f"frame time, {name} {n}^3, pass 1: conv net {t_net:.1f} ms, march + merge {t_march:.1f} ms, "
              f"real trace + merge {t_real:.1f} ms")


def blockers_in_view(scene, p):
    hit, hit_idx = camera_hits(scene)[:2]
    i = hit_idx[hit]
    return sum(bool(((i[:, 0] >= x0) & (i[:, 0] < x1) & (i[:, 2] >= z0) & (i[:, 2] < z1) & (i[:, 1] <= h)).any())
               for x0, z0, x1, z1, h, *_ in p["blockers"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("smoke", "overfit", "build", "train", "eval", "real"))
    ap.add_argument("--steps", type=int, default=1000, help="overfit steps")
    ap.add_argument("--minutes", type=float, default=30, help="training time budget")
    ap.add_argument("--aux", type=float, default=0.1, help="weight of the auxiliary interval loss")
    ap.add_argument("--tag", default="")
    ap.add_argument("--lobes", action="store_true", help="order-1 spherical harmonics per cell at levels 1-3")
    args = ap.parse_args()
    if args.cmd == "smoke":
        smoke()
    elif args.cmd == "overfit":
        overfit(args.steps, args.lobes, args.aux)
    elif args.cmd == "build":
        build()
    elif args.cmd == "train":
        train(args.minutes, args.aux, args.tag, args.lobes)
    elif args.cmd == "real":
        real(args.tag)
    else:
        ck = torch.load(f"out/rung3/model{args.tag}.pt")
        model = Pyramid(ck.get("lobes", False)).to(DEV)
        model.load_state_dict(ck["state"])
        evaluate(model, load_shards(), args.tag)


if __name__ == "__main__":
    main()
