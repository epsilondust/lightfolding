"""Fit a neural field (field.py) to the merged level-0 radiance in out/<scene>/light_grid.pt.

Run:
    uv run python train.py explainer/scenes/room_64.npz 14

The second argument is log2 of the hash table size T. The checkpoint goes to out/<scene>/field_T<n>.pt,
stored in fp16. It carries the light grid's key, so reference.py can refuse a field from another room.
"""

import argparse
import os
import time

import numpy as np
import torch

from field import Field, load
from scene import SOLID

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def rel_l1(field, L, idx, pos, chunk=1 << 14):
    """Relative L1 over the probes idx: sum |fit - target| / sum target, over all texels and channels."""
    err = tot = 0.0
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            j = idx[i:i + chunk]
            y = L[j]
            err += (field(pos[j]) - y).abs().sum().item()
            tot += y.sum().item()
    return err / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", help="scene .npz; its light grid is read from out/<name>/light_grid.pt")
    ap.add_argument("logT", type=int)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8192)
    args = ap.parse_args()

    out = os.path.join("out", os.path.splitext(os.path.basename(args.scene))[0])
    grid = torch.load(f"{out}/light_grid.pt")
    N = grid["L0"].shape[-1]
    L = grid["L0"].permute(2, 3, 4, 0, 1).reshape(N**3, -1, 3).to(DEV)  # (probes, texels, 3)
    sigma = torch.from_numpy(np.load(args.scene)["sigma"]).to(DEV)
    # The probes inside solids are left out, with the same mask the merge uses: a probe is valid when
    # light can pass its cell in at least one channel.
    valid = (sigma < SOLID).any(-1).flatten()
    probes = valid.nonzero()[:, 0]
    g = torch.Generator(device="cpu").manual_seed(0)
    probes = probes[torch.randperm(len(probes), generator=g).to(DEV)]
    # One probe in ten is held out of training, to measure how the field does between the probes it saw.
    held, train = probes[: len(probes) // 10], probes[len(probes) // 10:]
    ijk = torch.stack(torch.meshgrid(*[torch.arange(N, device=DEV)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = ijk.float() + 0.5

    torch.manual_seed(0)
    field = Field(2**args.logT, N=N, texels=L.shape[1]).to(DEV)
    opt = torch.optim.Adam([{"params": field.enc.parameters(), "eps": 1e-15},
                            {"params": field.mlp.parameters(), "weight_decay": 1e-6}], lr=1e-2, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=args.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        j = train[torch.randint(0, len(train), (args.batch,), device=DEV)]
        y, yh = L[j], field(pos[j])
        # Relative L2, as in Instant-NGP: each error is scaled by the prediction's own brightness, so the
        # bright texels don't drown out the rest. eps = 1 sits near the brightest radiance, about 3.6.
        # Dim texels therefore count in absolute terms, because they barely change the shading anyway.
        # With eps = 0.01, every texel counted alike, and the error on the bright light, which is what
        # shading sees, was worse: relative L1 0.21 against 0.18 on training probes.
        loss = ((yh - y) ** 2 / (yh.detach() ** 2 + 1.0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == args.steps:
            torch.mps.synchronize() if DEV == "mps" else None
            print(f"step {step}: loss {loss.item():.5f}, held-out rel L1 {rel_l1(field, L, held, pos):.4f}, "
                  f"{(time.time() - t0) / step * 1e3:.1f} ms/step", flush=True)
    train_time = time.time() - t0

    path = f"{out}/field_T{args.logT}.pt"
    state = {k: v.half() for k, v in field.state_dict().items()}
    # Shading also needs the pass-1 bounce field. It lives only on surface voxels, so it is kept sparse.
    # It stays fp32, so the lit scene is bit-identical to the grid's and the cached truth still matches.
    b = grid["bounce"].reshape(-1, 3)
    lit = b.any(-1).nonzero()[:, 0]
    torch.save({"T": 2**args.logT, "key": grid["key"], "state": state, "steps": args.steps, "train_s": train_time,
                "bounce_idx": lit.int(), "bounce": b[lit]}, path)
    print(f"bounce field: {len(lit)} voxels, {len(lit) * 16 / 1e6:.2f} MB as int32 index + fp32 RGB")
    # Measure the field as it will be used, after the fp16 round trip.
    f16, _ = load(path, DEV)
    print(f"saved {path}: {f16.fp16_bytes() / 1e6:.2f} MB in fp16, {L.numel() * 4 / f16.fp16_bytes():.0f}x smaller "
          f"than the fp32 grid ({L.numel() * 4 / 1e6:.1f} MB); trained {train_time:.0f} s")
    print(f"rel L1 after fp16: training probes {rel_l1(f16, L, train, pos):.4f}, held-out probes {rel_l1(f16, L, held, pos):.4f}, "
          f"all valid probes {rel_l1(f16, L, probes, pos):.4f}")


if __name__ == "__main__":
    main()
