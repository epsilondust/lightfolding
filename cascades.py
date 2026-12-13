"""3D radiance cascades on a dense voxel grid.

Coordinates are in voxel units, and voxel j spans [j, j + 1] on each axis.
Level i has probes every 2^i voxels at cell centers, an R_i x R_i octahedral
direction texture with R_i = RES0 * 2^i, and traces the distance interval
[INTERVAL0 * (2^i - 1), INTERVAL0 * (2^(i+1) - 1)].
Each level is stored as a (D, 6, X, Y, Z) tensor of (r, g, b, Tr, Tg, Tb), where the
direction index is v * R + u. Transmittance is per channel, so translucent voxels can tint light.
"""

import math

import torch
import torch.nn.functional as F

from scene import SOLID

RES0 = 8  # level-0 direction texture is RES0 x RES0
INTERVAL0 = 4.0  # level-0 interval length in voxels
STEP = 0.5  # ray-march step in voxels
CHUNK = 4_000_000  # rays per batch, which keeps memory bounded


def levels(n):
    """Levels for an n^3 grid, chosen so the top level has 4^3 probes: 5 at 64^3 and 4 at 32^3.

    They reach INTERVAL0 * (2^levels - 1) voxels, 124 at 64^3 and 60 at 32^3, past the box diagonal.
    """
    return n.bit_length() - 2


def _sign(x):
    # torch.sign gives 0 at 0, which would collapse folded points onto an edge.
    return torch.where(x >= 0, 1.0, -1.0)


def oct_encode(d):
    p = d / d.abs().sum(-1, keepdim=True)
    x, y, z = p.unbind(-1)
    fold = z < 0
    u = torch.where(fold, (1 - y.abs()) * _sign(x), x)
    v = torch.where(fold, (1 - x.abs()) * _sign(y), y)
    return u, v


def oct_decode(u, v):
    z = 1 - u.abs() - v.abs()
    fold = z < 0
    x = torch.where(fold, (1 - v.abs()) * _sign(u), u)
    y = torch.where(fold, (1 - u.abs()) * _sign(v), v)
    return F.normalize(torch.stack([x, y, z], -1), dim=-1)


def texel_of(d, res):
    u, v = oct_encode(d)
    iu = ((u * 0.5 + 0.5) * res).long().clamp(0, res - 1)
    iv = ((v * 0.5 + 0.5) * res).long().clamp(0, res - 1)
    return iv * res + iu


def directions(res, device):
    """Unit directions at the texel centers, flattened as v * res + u."""
    c = (torch.arange(res, device=device) + 0.5) / res * 2 - 1
    v, u = torch.meshgrid(c, c, indexing="ij")
    return oct_decode(u.flatten(), v.flatten())


def march(scene, a, b):
    """March straight segments from a to b and return (rays, 6) radiance plus per-channel transmittance."""
    sigma, emission = scene["sigma"], scene["emission"]
    n = sigma.shape[0]
    sig, emi = sigma.reshape(-1, 3), emission.reshape(-1, 3)
    seg = b - a
    length = seg.norm(dim=-1)
    # Every segment gets the same number of steps, sized so the longest one steps at most STEP.
    # The small slack stops float error from adding a step to segments of exactly k * STEP.
    steps = max(1, math.ceil(length.max().item() / STEP - 1e-4))
    dt = length / steps
    L = torch.zeros(len(a), 3, device=a.device)
    T = torch.ones(len(a), 3, device=a.device)
    for k in range(steps):
        i = (a + (k + 0.5) / steps * seg).floor().long()
        inside = ((i >= 0) & (i < n)).all(-1)
        i = i.clamp(0, n - 1)
        flat = (i[:, 0] * n + i[:, 1]) * n + i[:, 2]
        # Outside the grid counts as empty, so alpha is zero there.
        alpha = 1 - torch.exp(-torch.where(inside[:, None], sig[flat], 0.0) * dt[:, None])
        L += T * alpha * emi[flat]
        T = T * (1 - alpha)
    return torch.cat([L, T], -1)


def trace_level(scene, level):
    n = scene["sigma"].shape[0]
    device = scene["sigma"].device
    s, X = 2**level, n >> level
    dirs = directions(RES0 << level, device)
    D = len(dirs)
    c = (torch.arange(X, device=device) + 0.5) * s
    probes = torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    t0, t1 = INTERVAL0 * (2**level - 1), INTERVAL0 * (2 ** (level + 1) - 1)
    out = []
    per = max(1, CHUNK // D)
    for p in probes.split(per):
        o = p[:, None].expand(-1, D, -1).reshape(-1, 3)
        dd = dirs[None].expand(len(p), -1, -1).reshape(-1, 3)
        out.append(march(scene, o + t0 * dd, o + t1 * dd).reshape(len(p), D, 6))
    return torch.cat(out).permute(1, 2, 0).reshape(D, 6, X, X, X).contiguous()


def merge(traced, scene):
    """Fold every level into the one below it, from the top down.

    The upper level is pooled over the 4 child directions and upsampled trilinearly to the
    lower level's probes. Each lower probe then puts it behind its own interval: L + T * U.
    """
    sigma = scene["sigma"]
    merged = [None] * len(traced)
    merged[-1] = traced[-1]
    for i in reversed(range(len(traced) - 1)):
        R, s, Xu = RES0 << i, 2 ** (i + 1), traced[i + 1].shape[-1]
        # Pool the 4 child directions (2u+a, 2v+b) into their parent (u, v).
        up = merged[i + 1].reshape(R, 2, R, 2, 6, Xu, Xu, Xu).mean((1, 3)).reshape(R * R, 6, Xu, Xu, Xu)
        # Upper probes whose center voxel is opaque get zero weight, and the rest are renormalized.
        # Translucent voxels stay valid, because light does pass through them.
        c = torch.arange(Xu, device=sigma.device) * s + s // 2
        valid = (sigma[c][:, c][:, :, c] < SOLID).any(-1).float()
        num = F.interpolate(up * valid, scale_factor=2, mode="trilinear", align_corners=False)
        den = F.interpolate(valid[None, None], scale_factor=2, mode="trilinear", align_corners=False)
        # Where all upper neighbors are opaque, the weight is 0 and so is the result.
        U = num / den.clamp(min=1e-6)
        L, T = traced[i][:, :3], traced[i][:, 3:]
        merged[i] = torch.cat([L + T * U[:, :3], T * U[:, 3:]], 1)
    return merged
