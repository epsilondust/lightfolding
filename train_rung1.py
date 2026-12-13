"""Rung 1 of step 4: one model for every rung1 room, predicting the merged level-0 light from the light's position.

Run:
    uv run python train_rung1.py                 # probe hash grid + light center + probe-to-light offset
    uv run python train_rung1.py --no-offset     # the same without the offset input

Rooms are split by seed, never by probe. Seeds 0-223 train, and seeds 224-255 (shard 000224) are held out.
The model is step 2's field (field.py) with the light's position fed to the MLP next to the hash features.
It is compared against a nearest-neighbor lookup: each held-out room borrows the L0 of the training room
whose light is closest. Pictures of two held-out rooms go to out/rung1/.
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
FREQS = 6


def fourier(x):
    """x is (points, d) in about [-1, 1]. Returns sin and cos at FREQS octaves, (points, 2 * FREQS * d)."""
    a = x[..., None] * (math.pi * 2.0 ** torch.arange(FREQS, device=x.device))
    return torch.cat([a.sin(), a.cos()], -1).flatten(1)


class Rung1(nn.Module):
    def __init__(self, n, offset=True, T=2**15, hidden=256, texels=64):
        super().__init__()
        self.n, self.offset, self.texels = n, offset, texels
        # The finest level matches the probe spacing, as in step 2.
        self.enc = HashGrid(T, finest=n)
        width = len(self.enc.res) * self.enc.table.shape[-1] + 2 * FREQS * 3 * (2 if offset else 1)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, texels * 3))

    def forward(self, x, c):
        """x is probe positions and c light centers, both (points, 3) in voxel units. Returns (points, texels, 3)."""
        # The hash grid sees only the probe, so it holds what all rooms share: the box itself.
        # The light enters through the MLP. The offset is what a single light's radiance mostly depends on.
        f = [self.enc(x / self.n), fourier(c / self.n * 2 - 1)]
        if self.offset:
            f.append(fourier((x - c) / self.n))
        return F.softplus(self.mlp(torch.cat(f, -1))).reshape(-1, self.texels, 3)

    @torch.no_grad()
    def decode(self, c, chunk=1 << 15):
        """L0 for a room whose light is centered at c, laid out like light_grid's: (texels, 3, n, n, n)."""
        n = self.n
        g = torch.stack(torch.meshgrid(*[torch.arange(n, device=DEV)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
        cc = torch.tensor(c, device=DEV, dtype=torch.float32).expand(chunk, 3)
        L = torch.cat([self(g[i:i + chunk], cc[:len(g[i:i + chunk])]) for i in range(0, len(g), chunk)])
        return L.reshape(n, n, n, self.texels, 3).permute(3, 4, 0, 1, 2).contiguous()


def in_view(scene):
    hit, hit_idx = camera_hits(scene)[:2]
    i = hit_idx[hit]
    return bool((scene["emission"][i[:, 0], i[:, 1], i[:, 2]].sum(-1) > 0).any())


def center(p):
    return [v + procgen.BLOCK_SIDE * p["n"] / 32 / 2 for v in p["block"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8192)
    args = ap.parse_args()

    t0 = time.time()
    shards = [torch.load(f) for f in sorted(glob.glob("data/rung1/shard_*.pt"))]
    L = torch.cat([s["L0"] for s in shards]).to(DEV)  # (rooms, texels, 3, n, n, n) fp16
    valid = torch.cat([s["valid"] for s in shards]).to(DEV)
    params = [p for s in shards for p in s["params"]]
    del shards
    R, n = L.shape[0], L.shape[-1]
    assert [p["seed"] for p in params] == list(range(R)), "expected seeds 0..R-1 in order"
    L = L.reshape(R, L.shape[1], 3, n**3)
    C = torch.tensor([center(p) for p in params], device=DEV)
    ijk = torch.stack(torch.meshgrid(*[torch.arange(n, device=DEV)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = ijk.float() + 0.5
    # Every valid (room, probe) pair as one flat index, room * n^3 + probe.
    flat = valid.reshape(R, -1).flatten().nonzero()[:, 0]
    train, held = flat[flat < HELD * n**3], flat[flat >= HELD * n**3]
    print(f"loaded {R} rooms in {time.time() - t0:.0f} s: {len(train)} training and {len(held)} held-out probes")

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

    # The baseline borrows the closest training room's L0, probe by probe.
    nearest = torch.cdist(C, C[:HELD]).argmin(1)
    # On a training room it would find the room itself, so it is only measured on held-out rooms.
    nn_held = rel_l1(lambda j: L[nearest[j // n**3], :, :, j % n**3].float(), held)

    torch.manual_seed(0)
    model = Rung1(n, args.offset).to(DEV)
    opt = torch.optim.Adam([{"params": model.enc.parameters(), "eps": 1e-15},
                            {"params": model.mlp.parameters(), "weight_decay": 1e-6}], lr=1e-2, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=args.steps, pct_start=0.05)
    predict = lambda j: model(pos[j % n**3], C[j // n**3])
    t0 = time.time()
    for step in range(1, args.steps + 1):
        j = train[torch.randint(0, len(train), (args.batch,), device=DEV)]
        y, yh = target(j), predict(j)
        # Relative L2 with eps = 1, as in step 2 (train.py explains the choice).
        loss = ((yh - y) ** 2 / (yh.detach() ** 2 + 1.0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == args.steps:
            sync()
            print(f"step {step}: loss {loss.item():.5f}, held-out rel L1 {rel_l1(predict, held[::16]):.4f}, "
                  f"{(time.time() - t0) / step * 1e3:.1f} ms/step", flush=True)
    train_s = time.time() - t0

    # Measure the model as it would be shipped, in fp16.
    model.half().float()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model: {nparams} parameters, {2 * nparams / 1e6:.2f} MB in fp16; trained {train_s:.0f} s, "
          f"{train_s / args.steps * 1e3:.1f} ms/step")
    print(f"rel L1 model:            train {rel_l1(predict, train):.4f}, held-out {rel_l1(predict, held):.4f}")
    print(f"rel L1 nearest neighbor: held-out {nn_held:.4f}")

    if not args.offset:
        return
    os.makedirs("out/rung1", exist_ok=True)
    torch.save({"state": {k: v.half() for k, v in model.state_dict().items()}, "steps": args.steps,
                "train_s": train_s}, "out/rung1/model.pt")
    # Pictures of two held-out rooms: cascade L0 on the left, the model's on the right, at the cascade's exposure.
    # Both use the cascade's pass-1 bounce field, since the model predicts only L0 after the bounce.
    # The rooms are the first two held-out seeds whose light the camera sees, since an unseen light tests little.
    solid, cos = weights()
    rooms = [procgen.generate("rung1", s, n, DEV) for s in range(HELD, R)]
    shown = [(scene, p) for scene, p in rooms if in_view(scene)][:2]
    for scene, p in shown:
        seed = p["seed"]
        L0, b, _ = light_grid(scene, solid, cos)
        torch.manual_seed(0)
        cas, d = render(scene, L0, b)
        torch.manual_seed(0)
        fit, _ = render(scene, model.decode(center(p)), b)
        scale = torch.quantile(cas[d].max(-1).values, 0.99)
        res = math.isqrt(len(cas))
        img = np.concatenate([tonemap(cas, scale, res), tonemap(fit, scale, res)], 1)
        path = f"out/rung1/held_s{seed}.png"
        Image.fromarray(img).save(path)
        print(f"{path}: picture rel L1 {(fit[d] - cas[d]).abs().sum() / cas[d].sum():.4f}, "
              f"brightness ratio model/cascade {fit[d].sum() / cas[d].sum():.4f}")


if __name__ == "__main__":
    main()
