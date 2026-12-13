"""Where the per-pixel decoder's training time goes: the training step, and the target for one room.

Run:
    uv run python profile_decoder.py        # a 32^3 rung 3 room, then a 64^3 one

Each piece is timed with torch.mps.synchronize around it, after a warm-up, as a mean of RUNS runs.
The pieces copy the code in train_decoder.py and reference.py so they can be timed one by one.
Writes nothing. Changes nothing in the scripts it imports.
"""

import math
import time

import torch
import torch.nn.functional as F

import procgen
import train_decoder as D
from build_dataset import sync
from cascades import INTERVAL0, exact_merge
from reference import DEV, NearField, bounce, code_grid, cosine_rays, far_light, first_hit, weights

RUNS = 5
P = 8192


def timed(f, runs=RUNS):
    """Wall ms, the mean of runs runs after one warm-up."""
    f()
    sync()
    t0 = time.perf_counter()
    for _ in range(runs):
        f()
    sync()
    return (time.perf_counter() - t0) / runs * 1e3


def target_profile(scene, solid, cos, K=36, pts=32768):
    """The target for one room, as train_decoder.Room and NearField.irradiance make it, piece by piece."""
    out = {}
    out["light grid: pass 1 trace and merge"] = timed(lambda: exact_merge(scene))
    m1 = exact_merge(scene)[0]
    out["light grid: bounce"] = timed(lambda: bounce(scene, m1, solid, cos))
    b = bounce(scene, m1, solid, cos)
    lit = dict(scene, emission=scene["emission"] + b)
    out["light grid: pass 2 trace and merge"] = timed(lambda: exact_merge(lit))
    L0 = exact_merge(lit)[0][:, :3].contiguous()
    # code_grid finds the emission palette with torch.unique.
    out["near field setup: code_grid"] = timed(lambda: code_grid(lit["sigma"], scene["emission"]))
    code, pal = code_grid(lit["sigma"], scene["emission"])
    out["near field setup: NearField init (layout copies)"] = timed(lambda: NearField(code, pal, lit, L0, b))
    near = NearField(code, pal, lit, L0, b)
    out["surface faces"] = timed(lambda: D.surface(scene))
    faces = D.surface(scene)
    g = torch.Generator(device=DEV).manual_seed(0)
    out[f"sample {pts} points"] = timed(lambda: D.sample_faces(faces, pts, g))
    o, n = D.sample_faces(faces, pts, g)

    # The body of NearField.irradiance, one piece at a time. All points fit one chunk at these sizes.
    d = cosine_rays(n, K, g).reshape(-1, 3)
    a = (o + 1e-3 * n)[:, None].expand(-1, K, -1).reshape(-1, 3)
    out[f"near field K={K}: ray setup (cosine rays, starts)"] = timed(
        lambda: (cosine_rays(n, K, g).reshape(-1, 3), (o + 1e-3 * n)[:, None].expand(-1, K, -1).reshape(-1, 3)))
    out[f"near field K={K}: trace (first_hit)"] = timed(lambda: first_hit(near.code, a * near.k, d, INTERVAL0 * near.k))
    c, hv = first_hit(near.code, a * near.k, d, INTERVAL0 * near.k)

    def shade():
        L = torch.empty(len(a), 3, device=DEV)
        h = c > 0
        L[h] = near.palette[c[h].long() - 1] + near.bounce_at((hv[h] + 0.5) / near.k)
        return L, h
    out[f"near field K={K}: hits (palette, bounce)"] = timed(shade)
    L, h = shade()
    out[f"near field K={K}: misses (far_light)"] = timed(
        lambda: far_light(near.L0f, near.valid, near.n, a[~h] + INTERVAL0 * d[~h], d[~h]))
    L[~h] = far_light(near.L0f, near.valid, near.n, a[~h] + INTERVAL0 * d[~h], d[~h])
    out[f"near field K={K}: accumulate (mean, variance)"] = timed(
        lambda: (math.pi * L.reshape(-1, K, 3)).mean(1) + (math.pi * L.reshape(-1, K, 3)).mean(-1).var(1)[:, None] / K)
    out[f"near field K={K}: whole irradiance call"] = timed(lambda: near.irradiance(o, n, K, 1e-3))
    # cosine_rays stratifies on an s x s grid, so K must be a square: 9 stands in for 8.
    for k in (9, 16):
        out[f"near field K={k}: whole irradiance call"] = timed(lambda: near.irradiance(o, n, k, 1e-3))
    out["hit share of rays"] = h.float().mean().item()
    return out


def batched_encode(model, x):
    """train_decoder.Decoder.encode on a batch of inputs (B, 9, n, n, n)."""
    h, feats = F.relu(model.stem(x)), []
    for i in range(D.LEVELS):
        if i:
            h = F.relu(model.down(h))
        for a, b in zip(model.convs[::2], model.convs[1::2]):
            h = h + b(F.relu(a(h)))
        feats.append(model.head(h))
    return feats


def batched_decode(model, feats, o, n, scale):
    """train_decoder.Decoder.decode with points (B, P, 3) read from each room's own features."""
    B = o.shape[0]
    g = (o / feats[0].shape[-1] * 2 - 1).flip(-1).reshape(B, -1, 1, 1, 3)
    f = [F.grid_sample(v, g, align_corners=False, padding_mode="border").reshape(B, D.FEAT, -1).transpose(1, 2) for v in feats]
    return scale * F.softplus(model.mlp(torch.cat(f + [n, o - o.floor()], -1)))


def step_profile(scene, rooms):
    """The training step on one room, split into its parts, then the scaling probes."""
    room = D.Room(scene, *weights())
    model = D.Decoder().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    g = torch.Generator(device=DEV).manual_seed(0)
    o, n = D.sample_faces(room.faces, 65536, g)
    y = room.target(o, n, D.K_TRAIN)
    out = {}
    out[f"sample {P} points"] = timed(lambda: D.sample_faces(room.faces, P, g))
    sl = slice(0, P)

    def enc():
        return model.encode(room.scene, room.scale)
    out["encoder forward"] = timed(enc)

    def dec(feats):
        return D.rel_l1(model.decode(feats, o[sl], n[sl], room.scale), y[sl])
    leaf = [f.detach().requires_grad_() for f in enc()]
    out["features and decoder forward"] = timed(lambda: dec(leaf))
    t = timed(lambda: dec(leaf).backward())
    out["features and decoder backward"] = t - out["features and decoder forward"]
    t = timed(lambda: dec(enc()).backward())
    out["encoder backward"] = t - out["encoder forward"] - out["features and decoder forward"] - out["features and decoder backward"]

    def opt_step():
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out["clip and Adam step"] = timed(opt_step)

    def step(pts=P, autocast=None):
        opt.zero_grad(set_to_none=True)
        if autocast:
            with torch.autocast("mps", dtype=autocast):
                p = model.decode(model.encode(room.scene, room.scale), o[:pts], n[:pts], room.scale)
            loss = D.rel_l1(p.float(), y[:pts])
        else:
            loss = D.rel_l1(model.decode(model.encode(room.scene, room.scale), o[:pts], n[:pts], room.scale), y[:pts])
        loss.backward()
        opt_step()
    for pts in (8192, 32768, 65536):
        out[f"whole step, {pts} points"] = timed(lambda: step(pts))
    for dt in (torch.bfloat16, torch.float16):
        try:
            out[f"whole step, {P} points, {dt} autocast"] = timed(lambda: step(P, dt))
        except Exception as e:  # report, don't stop: whether autocast runs is the question
            out[f"whole step, {P} points, {dt} autocast"] = f"fails: {type(e).__name__}: {str(e).splitlines()[0][:120]}"

    # Rooms batched through the encoder, P points from each, as one step.
    x = [torch.cat([r.scene["emission"] / r.scale, r.scene["sigma"] / D.SOLID, r.scene["albedo"]], -1).permute(3, 0, 1, 2)
         for r in rooms]
    pts = [D.sample_faces(r.faces, P, g) for r in rooms]
    ys = [r.target(p, q, D.K_TRAIN) for r, (p, q) in zip(rooms, pts)]
    for B in (b for b in (1, 2, 4, 8) if b <= len(rooms)):
        xb = torch.stack(x[:B])
        ob, nb = torch.stack([p for p, _ in pts[:B]]), torch.stack([q for _, q in pts[:B]])
        yb = torch.stack(ys[:B])
        sc = torch.tensor([r.scale for r in rooms[:B]], device=DEV)[:, None, None]

        def bstep():
            opt.zero_grad(set_to_none=True)
            D.rel_l1(batched_decode(model, batched_encode(model, xb), ob, nb, sc), yb).backward()
            opt_step()
        out[f"batched step, {B} rooms x {P} points"] = timed(bstep)
        out[f"batched encoder forward, {B} rooms"] = timed(lambda: batched_encode(model, xb))
    return out


def main():
    print(f"means of {RUNS} runs after a warm-up, with torch.mps.synchronize around each")
    solid, cos = weights()
    for n in (32, 64):
        rooms = [D.Room(procgen.generate(D.FAMILY, s, n, DEV)[0], solid, cos) for s in range(8 if n == 32 else 1)]
        print(f"\n=== rung 3 room at {n}^3 ===")
        out = {"procgen": timed(lambda: procgen.generate(D.FAMILY, 0, n, DEV))}
        out |= target_profile(rooms[0].scene, solid, cos)
        out["whole Room() (light grid, near field setup, faces)"] = timed(lambda: D.Room(rooms[0].scene, solid, cos))
        out |= step_profile(rooms[0].scene, rooms if n == 32 else rooms[:1])
        for k, v in out.items():
            print(f"{k:60s} {v:8.2f} ms" if isinstance(v, float) and "share" not in k else f"{k:60s} {v}")


if __name__ == "__main__":
    main()
