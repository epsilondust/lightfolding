"""Rung 2 of step 4: fixed geometry, four pillars with random emission. Predicts merged level-0 light.

Run:
    uv run python train_rung2.py basis       # build data/rung2/basis.pt and check that the cascade is linear
    uv run python train_rung2.py train A     # one response per pillar, summed with the emissions as weights
    uv run python train_rung2.py train B     # the rung 1 model, conditioned on the 12 emission numbers

With geometry and albedo fixed, the cascade is linear in emission, per channel. Transmittance does not
depend on emission, the merge is L + T * upper, and the bounce is linear in L0. So a room's L0 is the
sum over pillars k of e_k times B_k, where B_k is the L0 with only pillar k on, at emission (1, 1, 1).

Rooms are split by seed: 0-223 train, 224-255 are held out (shard 000224).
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
from build_dataset import render, sync
from field import HashGrid
from reference import DEV, camera_hits, light_grid, tonemap, weights

HELD = 224  # first held-out seed
PILLARS = 4


def emissions(params):
    """The 12-number input: 4 pillars x RGB, with an off pillar as zeros."""
    return torch.tensor([[0.0] * 3 if g is None else g for p in params for g in p["lights"]],
                        device=DEV).reshape(len(params), PILLARS * 3)


def basis_grids(n, solid, cos):
    """B_k for each pillar k: the L0 of the fixed room with only that pillar on, at emission (1, 1, 1)."""
    pills, _, blocks = procgen.layout(n)
    B = []
    for k in range(PILLARS):
        lights = [(1.0, 1.0, 1.0) if i == k else None for i in range(PILLARS)]
        B.append(light_grid(procgen.room(n, pills, lights, blocks, device=DEV), solid, cos)[0])
    return torch.stack(B)  # (pillars, texels, 3, n, n, n)


def combine(B, e):
    """sum_k e_k B_k, per channel. B is (pillars, texels, 3, probes), e is (pillars * 3)."""
    return torch.einsum("kc,ktcp->tcp", e.reshape(PILLARS, 3), B)


def basis(n=32):
    solid, cos = weights()
    t0 = time.time()
    B = basis_grids(n, solid, cos)
    Bf = B.reshape(PILLARS, B.shape[1], 3, -1)
    print(f"basis: 4 grids in {time.time() - t0:.1f} s")
    # Rebuild 8 random rung2 rooms from the basis, against their own cascade.
    e32 = e16 = tot = 0.0
    for seed in range(1000, 1008):
        scene, p = procgen.generate("rung2", seed, n, DEV)
        L0 = light_grid(scene, solid, cos)[0].reshape(Bf.shape[1:])
        e = emissions([p])[0]
        e32 += (combine(Bf, e) - L0).abs().sum().item()
        # The dataset stores both sides in fp16, so measure that too.
        e16 += (combine(Bf.half().float(), e) - L0.half().float()).abs().sum().item()
        tot += L0.sum().item()
    print(f"linearity, 8 rooms (seeds 1000-1007): rel L1 {e32 / tot:.2e} in fp32, {e16 / tot:.2e} with fp16 storage")
    os.makedirs("data/rung2", exist_ok=True)
    torch.save({"B": B.half().cpu()}, "data/rung2/basis.pt")
    print("saved data/rung2/basis.pt")


class Rung2(nn.Module):
    """A: one 64 x RGB response per pillar from probe position alone, weighted by the emissions and summed.
    B: one 64 x RGB output from probe position and the emission vector together."""

    def __init__(self, n, kind, T=2**15, hidden=256, texels=64):
        super().__init__()
        self.n, self.kind, self.texels = n, kind, texels
        self.enc = HashGrid(T, finest=n)
        width = len(self.enc.res) * self.enc.table.shape[-1] + (PILLARS * 3 if kind == "B" else 0)
        out = texels * 3 * (PILLARS if kind == "A" else 1)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, out))

    def forward(self, x, e):
        """x is probe positions (points, 3) in voxel units, e the emissions (points, 12). Returns (points, texels, 3)."""
        h = self.enc(x / self.n)
        if self.kind == "A":
            R = F.softplus(self.mlp(h)).reshape(-1, PILLARS, self.texels, 3)
            # The weighted sum makes the model exactly linear in emission, as the cascade is.
            return torch.einsum("pkc,pktc->ptc", e.reshape(-1, PILLARS, 3), R)
        # Emissions go in raw, scaled to about [0, 1]. The light is linear in them, so no encoding is needed.
        return F.softplus(self.mlp(torch.cat([h, e / 4], -1))).reshape(-1, self.texels, 3)

    @torch.no_grad()
    def decode(self, e, chunk=1 << 15):
        """L0 for one room with emissions e (12,), laid out like light_grid's: (texels, 3, n, n, n)."""
        n = self.n
        g = torch.stack(torch.meshgrid(*[torch.arange(n, device=DEV)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
        L = torch.cat([self(g[i:i + chunk], e.expand(len(g[i:i + chunk]), -1)) for i in range(0, len(g), chunk)])
        return L.reshape(n, n, n, self.texels, 3).permute(3, 4, 0, 1, 2)


def lit_in_view(scene, p, n):
    """How many lit pillars the camera sees."""
    hit, hit_idx = camera_hits(scene)[:2]
    i = hit_idx[hit].float() + 0.5
    pills = procgen.layout(n)[0]
    return sum(bool((((i[:, 0] - cx) ** 2 + (i[:, 2] - cz) ** 2 <= r * r) & (i[:, 1] > 1) & (i[:, 1] < n - 1)).any())
               for (cx, cz, r), g in zip(pills, p["lights"]) if g is not None)


def train(kind, steps, batch):
    t0 = time.time()
    shards = [torch.load(f) for f in sorted(glob.glob("data/rung2/shard_*.pt"))]
    L = torch.cat([s["L0"] for s in shards]).to(DEV)  # (rooms, texels, 3, n, n, n) fp16
    valid = torch.cat([s["valid"] for s in shards]).to(DEV)
    params = [p for s in shards for p in s["params"]]
    del shards
    R, n = L.shape[0], L.shape[-1]
    assert [p["seed"] for p in params] == list(range(R)), "expected seeds 0..R-1 in order"
    L = L.reshape(R, L.shape[1], 3, n**3)
    E = emissions(params)
    B = torch.load("data/rung2/basis.pt")["B"].to(DEV).reshape(PILLARS, -1, 3, n**3)
    ijk = torch.stack(torch.meshgrid(*[torch.arange(n, device=DEV)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = ijk.float() + 0.5
    # Every valid (room, probe) pair as one flat index, room * n^3 + probe. Geometry is fixed, so every room
    # has the same valid probes.
    flat = valid.reshape(R, -1).flatten().nonzero()[:, 0]
    train_idx, held = flat[flat < HELD * n**3], flat[flat >= HELD * n**3]
    print(f"loaded {R} rooms in {time.time() - t0:.0f} s: {len(train_idx)} training and {len(held)} held-out probes")

    def target(j):
        return L[j // n**3, :, :, j % n**3].float()

    def rel_l1(predict, idx, chunk=1 << 16):
        """sum |fit - target| / sum target over the given (room, probe) pairs, all texels and channels."""
        err = tot = 0.0
        with torch.no_grad():
            for i in range(0, len(idx), chunk):
                j = idx[i:i + chunk]
                y = target(j)
                err += (predict(j) - y).abs().sum().item()
                tot += y.sum().item()
        return err / tot

    exact = lambda j: torch.einsum("pkc,ktcp->ptc", E[j // n**3].reshape(-1, PILLARS, 3), B[:, :, :, j % n**3].float())
    nearest = torch.cdist(E, E[:HELD]).argmin(1)
    print(f"rel L1 exact basis:      train {rel_l1(exact, train_idx):.4f}, held-out {rel_l1(exact, held):.4f}, "
          f"{B.numel() * 2 / 1e6:.1f} MB in fp16")
    # On a training room it would find the room itself, so it is only measured on held-out rooms.
    print(f"rel L1 nearest neighbor: held-out {rel_l1(lambda j: L[nearest[j // n**3], :, :, j % n**3].float(), held):.4f}")

    torch.manual_seed(0)
    model = Rung2(n, kind).to(DEV)
    opt = torch.optim.Adam([{"params": model.enc.parameters(), "eps": 1e-15},
                            {"params": model.mlp.parameters(), "weight_decay": 1e-6}], lr=1e-2, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=steps, pct_start=0.05)
    predict = lambda j: model(pos[j % n**3], E[j // n**3])
    t0 = time.time()
    for step in range(1, steps + 1):
        j = train_idx[torch.randint(0, len(train_idx), (batch,), device=DEV)]
        y, yh = target(j), predict(j)
        # Relative L2 with eps = 1, as in step 2 (train.py explains the choice).
        loss = ((yh - y) ** 2 / (yh.detach() ** 2 + 1.0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == steps:
            sync()
            print(f"step {step}: loss {loss.item():.5f}, held-out rel L1 {rel_l1(predict, held[::16]):.4f}, "
                  f"{(time.time() - t0) / step * 1e3:.1f} ms/step", flush=True)
    train_s = time.time() - t0

    # Measure the model as it would be shipped, in fp16.
    model.half().float()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model {kind}: {nparams} parameters, {2 * nparams / 1e6:.2f} MB in fp16; trained {train_s:.0f} s, "
          f"{train_s / steps * 1e3:.1f} ms/step")
    print(f"rel L1 model {kind}:         train {rel_l1(predict, train_idx):.4f}, held-out {rel_l1(predict, held):.4f}")
    os.makedirs("out/rung2", exist_ok=True)
    torch.save({"kind": kind, "state": {k: v.half() for k, v in model.state_dict().items()}, "steps": steps,
                "train_s": train_s}, f"out/rung2/model_{kind}.pt")

    # One room's whole 32^3 grid, timed after a warm-up with the GPU synchronized.
    for _ in range(3):
        model.decode(E[HELD])
    sync()
    t0 = time.time()
    for _ in range(10):
        model.decode(E[HELD])
    sync()
    print(f"decode one room ({n}^3 probes): {(time.time() - t0) / 10 * 1e3:.1f} ms")

    # Pictures of two held-out rooms with at least two lit pillars in view: cascade left, model right, at the
    # cascade's exposure. Both use the cascade's pass-1 bounce field, since the model predicts only L0.
    solid, cos = weights()
    rooms = [procgen.generate("rung2", s, n, DEV) for s in range(HELD, R)]
    for scene, p in [(s, p) for s, p in rooms if lit_in_view(s, p, n) >= 2][:2]:
        seed = p["seed"]
        L0, b, _ = light_grid(scene, solid, cos)
        torch.manual_seed(0)
        cas, d = render(scene, L0, b)
        torch.manual_seed(0)
        fit, _ = render(scene, model.decode(E[seed]).contiguous(), b)
        scale = torch.quantile(cas[d].max(-1).values, 0.99)
        res = math.isqrt(len(cas))
        path = f"out/rung2/held_s{seed}_{kind}.png"
        Image.fromarray(np.concatenate([tonemap(cas, scale, res), tonemap(fit, scale, res)], 1)).save(path)
        print(f"{path}: picture rel L1 {(fit[d] - cas[d]).abs().sum() / cas[d].sum():.4f}, "
              f"brightness ratio model/cascade {fit[d].sum() / cas[d].sum():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("basis", "train"))
    ap.add_argument("kind", nargs="?", choices=("A", "B"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8192)
    args = ap.parse_args()
    if args.cmd == "basis":
        basis()
    else:
        train(args.kind, args.steps, args.batch)


if __name__ == "__main__":
    main()
