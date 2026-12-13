"""Build the radiance cascades reference for the Cornell box, check it, render it and save it.

Pass 1 lights the scene with its own emission. Its result becomes one bounce of extra
emission, and pass 2 lights the scene with both. Pass 2 is the saved reference.
"""

import argparse
import hashlib
import inspect
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import cascades
import field
from cascades import RES0, INTERVAL0, STEP, directions, levels, march, merge, oct_encode, texel_of, trace_level
from scene import SOLID, cornell_box, load_npz

DEV = "mps"
N = 64  # the Cornell box's size; .npz scenes bring their own


def full(n):
    """The reach of all levels together, in voxels: 124 at 64^3."""
    return INTERVAL0 * (2 ** levels(n) - 1)
NORMALS = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=torch.float32)


def timed(label, fn):
    torch.mps.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.mps.synchronize()
    print(f"{label}: {time.perf_counter() - t:.2f} s")
    return out


def march_chunked(scene, o, d, chunk=2_000_000):
    reach = full(scene["sigma"].shape[0])
    return torch.cat([march(scene, a, a + reach * b) for a, b in zip(o.split(chunk), d.split(chunk))])


def weights(m=8_000_000):
    """Monte Carlo solid angle and axis-normal cosine weight for each level-0 texel."""
    g = torch.Generator().manual_seed(0)
    d = F.normalize(torch.randn(m, 3, generator=g), dim=-1)
    tex = texel_of(d, RES0)
    D = RES0 * RES0
    solid = torch.bincount(tex, minlength=D).float() * 4 * math.pi / m
    cos = torch.stack([torch.bincount(tex, (d @ n).clamp(min=0), minlength=D) for n in NORMALS]) * 4 * math.pi / m
    return solid, cos.float()


def cosine_table(res=32, m=2_000_000):
    """Cosine weights of the level-0 texels for normals at the texel centers of a res x res octahedral map.

    Returns (1, RES0^2, res, res), ready for grid_sample by the normal's octahedral (u, v), so a surface
    with any normal can be lit. weights() covers only the 6 axis normals.
    """
    g = torch.Generator(device=DEV).manual_seed(0)
    nrm = directions(res, DEV)
    W = torch.zeros(RES0 * RES0, len(nrm), device=DEV)
    for _ in range(m // 32768):
        d = F.normalize(torch.randn(32768, 3, device=DEV, generator=g), dim=-1)
        W.index_add_(0, texel_of(d, RES0), (d @ nrm.T).clamp(min=0))
    return (W * 4 * math.pi / m).reshape(1, -1, res, res)


def read_exr(path):
    """Read an uncompressed scanline EXR into {channel: (height, width) float32} and its attributes.

    Handles one part or several, as Blender writes a multilayer EXR as one part per pass.
    shortcut: only the uncompressed, 32-bit float scanline layout that gbuffer.py writes.
    The OpenEXR package would read any EXR, if it gets installed.
    """
    b = open(path, "rb").read()
    flags = int.from_bytes(b[4:8], "little")
    assert b[:4] == b"v/1\x01" and not flags & 0xA00, "tiled or deep EXR"
    multi = bool(flags & 0x1000)
    pos, parts = 8, []
    # Headers are lists of (name, type, size, value) attributes, each list ended by an empty name.
    # A multipart file ends its list of headers with one more empty header.
    while True:
        attrs = {}
        while b[pos]:
            e1 = b.index(0, pos)
            e2 = b.index(0, e1 + 1)
            size = int.from_bytes(b[e2 + 1:e2 + 5], "little")
            attrs[b[pos:e1].decode()] = b[e2 + 5:e2 + 5 + size]
            pos = e2 + 5 + size
        pos += 1
        parts.append(attrs)
        if not multi or not b[pos]:
            break
    pos += multi
    out, merged = {}, {}
    for attrs in parts:
        chlist, names, k = attrs["channels"], [], 0
        while chlist[k]:
            e = chlist.index(0, k)
            assert int.from_bytes(chlist[e + 1:e + 5], "little") == 2, "channels must be 32-bit float"
            names.append(chlist[k:e].decode())
            k = e + 17
        x0, y0, x1, y1 = np.frombuffer(attrs["dataWindow"], "<i4")
        w, h = x1 - x0 + 1, y1 - y0 + 1
        assert attrs["compression"][0] == 0, "EXR must be uncompressed"
        offsets = np.frombuffer(b, "<u8", h, pos)
        pos += 8 * h
        # Each scanline chunk holds its part number (multipart only), its y and byte count, then every
        # channel's row in channel order.
        skip = 8 + 4 * multi
        data = np.stack([np.frombuffer(b, "<f4", w * len(names), o + skip) for o in offsets]).reshape(h, len(names), w)
        out |= {n: data[:, i] for i, n in enumerate(names)}
        merged |= attrs
    return out, merged


def cosine_rays(nrm, K, g):
    """K stratified, cosine-distributed unit directions around each normal, as (points, K, 3)."""
    s = math.isqrt(K)
    assert s * s == K, "K must be a square, for an s x s grid of strata"
    P, a = len(nrm), torch.arange(K, device=DEV)
    u1 = (a // s + torch.rand(P, K, device=DEV, generator=g)) / s
    # A random turn per point keeps neighboring points' strata from lining up into patterns.
    phi = 2 * math.pi * ((a % s + torch.rand(P, K, device=DEV, generator=g)) / s + torch.rand(P, 1, device=DEV, generator=g))
    # Points spread uniformly on the unit disk and lifted onto the hemisphere are cosine distributed.
    r = u1.sqrt()
    x, y, z = r * phi.cos(), r * phi.sin(), (1 - u1).clamp(min=0).sqrt()
    helper = torch.where(nrm[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=DEV), torch.tensor([0, 1.0, 0], device=DEV))
    t = F.normalize(torch.cross(nrm, helper, dim=-1), dim=-1)
    b = torch.cross(nrm, t, dim=-1)
    return x[..., None] * t[:, None] + y[..., None] * b[:, None] + z[..., None] * nrm[:, None]


def first_hit(code, o, d, length):
    """Walk each ray's voxels exactly (Amanatides-Woo) up to length, in the grid's own voxel units.

    Returns the code of the first opaque voxel (0 if none) and that voxel. The start voxel is skipped,
    so a ray can't hit the surface it leaves from.
    """
    n = code.shape[0]
    flat = code.flatten()
    i = o.floor().long()
    step = torch.where(d >= 0, 1, -1)
    t_max = (i + (step > 0).long() - o) / d
    t_delta = 1 / d.abs()
    hit = torch.zeros(len(o), dtype=code.dtype, device=DEV)
    hv = torch.zeros_like(i)
    alive = torch.ones(len(o), dtype=torch.bool, device=DEV)
    for k in range(3 * math.ceil(length) + 3):
        # Step into the next voxel first, which is what skips the start voxel.
        t, axis = t_max.min(-1)
        i = i.scatter_add(1, axis[:, None], step.gather(1, axis[:, None]))
        t_max = t_max.scatter_add(1, axis[:, None], t_delta.gather(1, axis[:, None]))
        alive &= (t < length) & ((i >= 0) & (i < n)).all(-1)
        ic = i.clamp(0, n - 1)
        c = flat[(ic[:, 0] * n + ic[:, 1]) * n + ic[:, 2]]
        new = alive & (c > 0)
        hit = torch.where(new, c, hit)
        hv = torch.where(new[:, None], i, hv)
        alive &= ~new
        if k % 16 == 15 and not alive.any():
            break
    return hit, hv


def far_light(L0f, valid, N, x, d):
    """Merged level 0 at points x (coarse voxel units), each in its own direction d.

    Trilinear in space, with probes in opaque voxels masked out as in the merge. Bilinear over the
    octahedral texels in direction. L0f is level 0 laid out as (N^3 * RES0^2, 3), and valid is (N^3,).
    N is the grid size.
    """
    R = RES0
    f = (x - 0.5).clamp(0, N - 1)
    i0 = f.floor().long().clamp(max=N - 2)
    w = f - i0
    u, v = oct_encode(d)
    fu, fv = (u + 1) / 2 * R - 0.5, (v + 1) / 2 * R - 0.5
    iu, iv = fu.floor().long(), fv.floor().long()
    wu, wv = fu - iu, fv - iv
    texels = []
    for a in (0, 1):
        for b in (0, 1):
            tu, tv = iu + a, iv + b
            # Across an edge of the octahedral map, the neighbor is the mirrored texel along that edge.
            out = (tu < 0) | (tu >= R)
            tu, tv = torch.where(out, tu.clamp(0, R - 1), tu), torch.where(out, R - 1 - tv, tv)
            out = (tv < 0) | (tv >= R)
            tu, tv = torch.where(out, R - 1 - tu, tu), torch.where(out, tv.clamp(0, R - 1), tv)
            texels.append((tv * R + tu, (wu if a else 1 - wu) * (wv if b else 1 - wv)))
    acc = torch.zeros(len(x), 3, device=DEV)
    wsum = torch.zeros(len(x), device=DEV)
    for corner in range(8):
        bit = torch.tensor([(corner >> k) & 1 for k in range(3)], device=DEV)
        q = i0 + bit
        pf = (q[:, 0] * N + q[:, 1]) * N + q[:, 2]
        ws = torch.where(bit == 1, w, 1 - w).prod(-1) * valid[pf]
        wsum += ws
        for t, wt in texels:
            acc += (ws * wt)[:, None] * L0f[pf * R * R + t]
    return acc / wsum.clamp(min=1e-6)[:, None]


def code_grid(sigma, emission):
    """One byte per voxel: 0 is empty, and 1 + j is opaque with direct emission palette[j]."""
    opaque = (sigma >= SOLID).all(-1)
    palette, inv = torch.unique(emission.reshape(-1, 3).cpu(), dim=0, return_inverse=True)
    assert len(palette) < 255, "too many emission colors for one byte"
    code = torch.where(opaque, 1 + inv.reshape(opaque.shape).to(DEV), 0).to(torch.uint8)
    return code, palette.to(DEV)


class NearField:
    """Level 0 per pixel: short rays through a fine occupancy grid, then the merged level 0 beyond.

    Contact shadows live inside level 0's interval, which one coarse probe can't resolve. So each point
    traces K cosine rays out to INTERVAL0. A ray that hits returns the hit voxel's direct emission plus
    the pass-1 bounce there, the same source the march uses. A ray that gets out reads the merged level 0
    at its end point in its own direction, which is exactly the light arriving from beyond INTERVAL0.
    shortcut: translucent voxels count as empty inside INTERVAL0, so glass doesn't tint the near field.
    The room has none. Carry transmittance along the short rays when a scene with glass needs it.
    """

    def __init__(self, code, palette, lit, L0, bounce):
        self.n = lit["sigma"].shape[0]
        self.code, self.palette, self.k = code, palette, code.shape[0] // self.n
        self.L0f = L0.permute(2, 3, 4, 0, 1).reshape(-1, 3).contiguous()
        self.valid = (lit["sigma"] < SOLID).any(-1).flatten().float()
        # The bounce lives on the coarse surface voxels. It is interpolated over those voxels only, so a
        # fine hit next to a coarse cell's edge doesn't average in zeros from the solid's interior.
        vb = bounce.any(-1, keepdim=True).float()
        self.bounce = torch.cat([bounce * vb, vb], -1).permute(3, 0, 1, 2)[None]

    def bounce_at(self, x):
        g = (x / self.n * 2 - 1).flip(-1).reshape(1, -1, 1, 1, 3)
        s = F.grid_sample(self.bounce, g, align_corners=False, padding_mode="border").reshape(4, -1).T
        return s[:, :3] / s[:, 3:].clamp(min=1e-6)

    def irradiance(self, o, nrm, K, eps, seed=0):
        """Irradiance (points, 3) at surface points o with normals nrm, in coarse voxel units.

        eps is the start offset along the normal, which keeps a ray from starting inside its own surface.
        Also returns the variance of each point's mean luminance (the mean of r, g, b), from its own rays.
        """
        g = torch.Generator(device=DEV).manual_seed(seed)
        E = torch.empty(len(o), 3, device=DEV)
        var = torch.empty(len(o), device=DEV)
        for idx in torch.arange(len(o), device=DEV).split(max(1, (1 << 22) // K)):
            d = cosine_rays(nrm[idx], K, g).reshape(-1, 3)
            a = (o[idx] + eps * nrm[idx])[:, None].expand(-1, K, -1).reshape(-1, 3)
            c, hv = first_hit(self.code, a * self.k, d, INTERVAL0 * self.k)
            L = torch.empty(len(a), 3, device=DEV)
            h = c > 0
            L[h] = self.palette[c[h].long() - 1] + self.bounce_at((hv[h] + 0.5) / self.k)
            L[~h] = far_light(self.L0f, self.valid, self.n, a[~h] + INTERVAL0 * d[~h], d[~h])
            # Cosine-distributed rays make the estimator pi times their mean radiance.
            L = math.pi * L.reshape(-1, K, 3)
            E[idx] = L.mean(1)
            var[idx] = L.mean(-1).var(1) / K
        return E, var


def denoise(E, var, ok, p, n, eye, sigma_n=64.0, sigma_p=1.0, sigma_l=1.0):
    """Edge-aware a-trous smoothing of an irradiance image, (H, W, 3), over the pixels where ok is true.

    It filters irradiance, not color, so albedo and emission edges stay sharp. Each pass is a 5 x 5
    B-spline kernel with holes, at steps 1, 2, 4 and 8 pixels. A neighbor's weight drops with the angle
    between the normals, as max(0, n . n')^sigma_n, and with its distance from this pixel's tangent plane,
    measured in pixel footprints. The plane distance, rather than |p - p'|, lets the filter reach along
    a floor seen at a grazing angle, while still stopping at depth gaps, where the plane distance jumps,
    and at corners, where the normals turn. Pixels where ok is false are neither changed nor used.
    A luminance weight, as in SVGF, keeps contact shadows on a flat floor: neighbors whose luminance differs
    by more than sigma_l of their combined noise count less. The noise is each pixel's own ray variance,
    carried through the passes, so the threshold suits any ray count.
    """
    H, W = ok.shape
    h = torch.tensor([1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16], device=DEV)
    # The footprint is the size of one pixel at the point's distance, for the renderer's 50 degree view.
    foot = ((p - eye).norm(dim=-1) * 2 * math.tan(math.radians(25)) / W).clamp(min=1e-6)
    okf = ok.float()
    for step in (1, 2, 4, 8):
        r = 2 * step
        pad = lambda t: F.pad(t.permute(2, 0, 1)[None] if t.dim() == 3 else t[None, None], (r, r, r, r))[0]
        Ep, okp, pp, np_, vp = pad(E), pad(okf), pad(p), pad(n), pad(var)
        lum = E.mean(-1)
        lp = pad(lum)
        acc = torch.zeros_like(E)
        wsum = torch.zeros(H, W, device=DEV)
        vacc = torch.zeros(H, W, device=DEV)
        for a in range(5):
            for b in range(5):
                win = lambda t: t[..., a * step:a * step + H, b * step:b * step + W]
                pn, nn = win(pp).permute(1, 2, 0), win(np_).permute(1, 2, 0)
                w = h[a] * h[b] * win(okp)[0]
                w = w * (n * nn).sum(-1).clamp(min=0) ** sigma_n
                w = w * torch.exp(-((pn - p) * n).sum(-1).abs() / (sigma_p * foot))
                vn = win(vp)[0]
                w = w * torch.exp(-(win(lp)[0] - lum).abs() / (sigma_l * (var + vn).sqrt() + 1e-6))
                acc += w[..., None] * win(Ep).permute(1, 2, 0)
                vacc += w * w * vn
                wsum += w
        wsum = wsum.clamp(min=1e-12)
        E = torch.where(ok[..., None], acc / wsum[..., None], E)
        var = torch.where(ok, vacc / wsum ** 2, var)
    return E


def mesh_picture(path, near, res, key, eye, smooth=True, K=16):
    """Shade a Blender G-buffer of the same scene, averaged down to res x res.

    Each pixel is emission + albedo * E / pi, with E from the per-pixel level 0 at the smooth normal.
    K rays per G-buffer pixel, so a 2x larger G-buffer gives 4 K rays per picture pixel.
    shortcut: no translucent or glass surfaces. Their G-buffer pixels would shade as diffuse with their
    base color. The room has none.
    """
    ch, attrs = read_exr(path)
    note = attrs.get("Note", b"").decode().split()  # gbuffer.py stores the voxel size and the scene's key here
    assert len(note) == 2 and note[1] == key, f"{path} was rendered from a different room; rerun gbuffer.py"
    h = float(note[0])
    get = lambda name, comps: torch.from_numpy(np.stack([ch[f"ViewLayer.{name}.{c}"] for c in comps], -1)).to(DEV)
    full = get("Combined", "A").shape[0]
    # Blender (x, y, z) becomes renderer (x, z, y) / h, the mapping in voxelize.py and gbuffer.py.
    p = get("Position", "XZY").reshape(-1, 3) / h
    n = F.normalize(get("Normal", "XZY").reshape(-1, 3), dim=-1)
    alb, emi = get("Diffuse Color", "RGB").reshape(-1, 3), get("Emission", "RGB").reshape(-1, 3)
    # Background, and geometry outside the light grid, stay black, as in the voxel pictures.
    hit = (get("Combined", "A").flatten() > 0.5) & ((p >= 0) & (p <= near.n)).all(-1)
    # The normals are not flipped toward the camera. The meshes are closed and the camera is outside them,
    # so a normal facing away is a smooth normal at a grazing silhouette, and flipping it would point inward.
    diffuse = hit & (emi.sum(-1) == 0)
    rgb = torch.where(hit[:, None], emi, 0.0)
    idx = diffuse.nonzero()[:, 0]
    # Start 1.5 fine voxels out, which clears the fine voxels of the pixel's own surface.
    E = torch.zeros(len(p), 3, device=DEV)
    var = torch.zeros(len(p), device=DEV)
    E[idx], var[idx] = near.irradiance(p[idx], n[idx], K, 1.5 / near.k)
    if smooth:
        g = lambda t: t.reshape(full, full, -1)
        E = denoise(g(E), var.reshape(full, full), diffuse.reshape(full, full), g(p), g(n), eye).reshape(-1, 3)
    rgb[idx] = alb[idx] * E[idx] / math.pi
    # Average blocks of G-buffer pixels down to the picture size, which antialiases the edges.
    f = full // res
    return rgb.reshape(res, f, res, f, 3).mean((1, 3)).reshape(-1, 3)


def light_grid(scene, solid, cos, keep_traced=False):
    """The merged level 0 with one bounce: returns L0 (texels, 3, n, n, n), the bounce field, and pass 2's levels.
    Pass 2's raw levels come back only with keep_traced, and are None otherwise.

    Pass 1 merges the scene's own light, and its level 0 gives the bounce. Pass 2 adds the bounce to the
    scene's own emission and merges again. The check and the brute force take that emission field as
    given, so their errors stay separate from the bounce check's.
    """
    b = bounce(scene, cascades.exact_merge(scene)[0], solid, cos)
    lit = dict(scene, emission=scene["emission"] + b)
    L0 = cascades.exact_merge(lit)[0][:, :3].contiguous()
    # The fused merge never stores the raw intervals, so pass 2's are traced again only when asked for.
    traced = [trace_level(lit, i) for i in range(levels(lit["sigma"].shape[0]))] if keep_traced else None
    return L0, b, traced


def check(scene, merged0, solid, probes=64):
    """Compare merged level 0 against full-length rays pooled to level-0 texels."""
    g = torch.Generator().manual_seed(1)
    empty = (scene["sigma"] == 0).all(-1).nonzero().cpu()
    vox = empty[torch.randperm(len(empty), generator=g)[:probes]].to(DEV)
    R = RES0 << (levels(scene["sigma"].shape[0]) - 1)
    dirs = directions(R, DEV)
    o = (vox.float() + 0.5)[:, None].expand(-1, len(dirs), -1).reshape(-1, 3)
    d = dirs[None].expand(probes, -1, -1).reshape(-1, 3)
    ref = march_chunked(scene, o, d)[:, :3].reshape(probes, RES0, R // RES0, RES0, R // RES0, 3)
    ref = ref.mean((2, 4)).reshape(probes, RES0 * RES0, 3)
    cas = merged0[:, :3, vox[:, 0], vox[:, 1], vox[:, 2]].permute(2, 0, 1)
    texel_err = (cas - ref).abs().sum() / ref.abs().sum()
    # The scene has no bounces, so a probe that cannot see the light has zero reference.
    lit = ref.sum((1, 2)) > 0
    cas, ref = cas[lit], ref[lit]
    per_probe = (cas - ref).abs().sum((1, 2)) / ref.abs().sum((1, 2))
    sw = solid.to(DEV)[None, :, None]
    flu_ref, flu_cas = (ref * sw).sum((1, 2)), (cas * sw).sum((1, 2))
    flu_err = (flu_cas - flu_ref).abs() / flu_ref
    print(f"per-texel relative error (all probes): {texel_err:.4f}, {lit.sum()} of {probes} probes see the light")
    print(f"per-probe texel error: median {per_probe.median():.4f}, max {per_probe.max():.4f}")
    print(f"fluence relative error: mean {flu_err.mean():.4f}, max {flu_err.max():.4f}, "
          f"total {(flu_cas.sum() - flu_ref.sum()).abs() / flu_ref.sum():.4f}")


def shift(a, n):
    """Return b with b[v] = a[v + n] for an axis offset n, and zero outside the grid."""
    out = torch.zeros_like(a)
    dst = tuple(slice(0, -1) if c > 0 else slice(1, None) if c < 0 else slice(None) for c in n)
    src = tuple(slice(1, None) if c > 0 else slice(0, -1) if c < 0 else slice(None) for c in n)
    out[dst] = a[src]
    return out


def bounce(scene, merged0, solid, cos):
    """One bounce of light from a merged level 0, as extra isotropic emission per voxel."""
    sig, alb = scene["sigma"], scene["albedo"]
    opaque, empty = (sig >= SOLID).all(-1), (sig == 0).all(-1)
    m = merged0[:, :3]
    # E[k] is the irradiance at each voxel center on a surface facing normal k.
    E = torch.einsum("kd,dcxyz->kxyzc", cos.to(DEV), m)
    total = torch.zeros_like(alb)
    faces = torch.zeros(sig.shape[:3], device=DEV)
    for k, n in enumerate(NORMALS.long().tolist()):
        # The face of voxel v with normal n borders voxel v + n, whose probe sees what that face sees.
        exposed = opaque & shift(empty, n)
        total += shift(E[k], n) * exposed[..., None]
        faces += exposed
    # shortcut: the march's emission is isotropic per voxel, so a voxel glows with the mean over its
    # exposed faces in every direction, while a real surface emits from each face on its own side only.
    # Upgrade to per-face emission if light bleeding around edges and corners matters.
    surface = alb * total / faces.clamp(min=1)[..., None] / math.pi
    # A translucent voxel scatters isotropically. With sigma as total extinction and albedo as
    # single-scattering albedo, a source term of albedo * fluence / 4 pi makes the march's
    # L += T * alpha * emission the exact in-scattering integral over each step.
    fluence = torch.einsum("d,dcxyz->xyzc", solid.to(DEV), m)
    medium = alb * fluence / (4 * math.pi)
    return torch.where((~opaque & ~empty)[..., None], medium, surface)


def check_bounce(scene, b, rays=16384):
    """Compare cascade bounce emission with brute-force rays at 48 surface and 16 translucent voxels."""
    sig, alb = scene["sigma"], scene["albedo"]
    opaque, empty = (sig >= SOLID).all(-1), (sig == 0).all(-1)
    g = torch.Generator().manual_seed(3)
    pick = lambda mask, k: (v := mask.nonzero().cpu())[torch.randperm(len(v), generator=g)[:k]].to(DEV)
    surf = pick(opaque & (b.sum(-1) > 0), 48)
    trans = pick(~opaque & ~empty, 16)
    # Surfaces: brute-force irradiance on each exposed face, then the same face mean as bounce().
    vox, nb, normal = [], [], []
    for k, n in enumerate(NORMALS.long().tolist()):
        q = surf + torch.tensor(n, device=DEV)
        ok = ((q >= 0) & (q < sig.shape[0])).all(-1)
        ok[ok.clone()] = empty[q[ok][:, 0], q[ok][:, 1], q[ok][:, 2]]
        vox.append(ok.nonzero()[:, 0]); nb.append(q[ok]); normal.append(torch.full((int(ok.sum()),), k, device=DEV))
    vox, nb, normal = torch.cat(vox), torch.cat(nb), torch.cat(normal)
    E = brute_irradiance(scene, nb.float() + 0.5, normal, torch.ones(len(nb), dtype=torch.bool, device=DEV), rays=rays)
    tot = torch.zeros(len(surf), 3, device=DEV).index_add_(0, vox, E)
    cnt = torch.zeros(len(surf), device=DEV).index_add_(0, vox, torch.ones(len(vox), device=DEV))
    ref_s = alb[surf[:, 0], surf[:, 1], surf[:, 2]] * tot / cnt[:, None] / math.pi
    # Translucent voxels: mean radiance over uniform directions from the voxel center.
    o = (trans.float() + 0.5).repeat_interleave(rays, 0)
    d = F.normalize(torch.randn(len(o), 3, device=DEV, generator=torch.Generator(device=DEV).manual_seed(4)), dim=-1)
    Lm = march_chunked(scene, o, d)[:, :3].reshape(len(trans), rays, 3).mean(1)
    ref_t = alb[trans[:, 0], trans[:, 1], trans[:, 2]] * Lm
    for name, v, ref in (("surface", surf, ref_s), ("translucent", trans, ref_t)):
        cas = b[v[:, 0], v[:, 1], v[:, 2]]
        # A voxel that brute force says gets no light has no relative error, so it is left out of the per-voxel stats.
        dark = ref.sum(-1) == 0
        per = ((cas - ref).abs().sum(-1) / ref.abs().sum(-1))[~dark]
        print(f"bounce {name} ({len(v)} voxels): relative error {(cas - ref).abs().sum() / ref.abs().sum():.4f}, "
              f"per-voxel median {per.median():.4f}, max {per.max():.4f}, total ratio {cas.sum() / ref.sum():.4f}, "
              f"{int(dark.sum())} unlit by brute force with cascade value {cas[dark].sum():.4f}")


def camera_hits(scene, res=256):
    """March camera rays to the first opaque voxel.

    Returns hit, the hit and last-empty voxel indices, the normal index, the emission (r, g, b)
    and transmittance (r, g, b) picked up from translucent voxels on the way, and the hit point.
    """
    sig, emission = scene["sigma"], scene["emission"]
    n = sig.shape[0]
    opaque = (sig >= SOLID).all(-1)
    # The scene's own eye if it has one, otherwise the Cornell view looking in through the open front.
    eye = scene.get("eye", torch.tensor([n / 2, n / 2, -float(n)])).to(DEV)
    f = math.tan(math.radians(25))
    c = ((torch.arange(res, device=DEV) + 0.5) / res * 2 - 1) * f
    y, x = torch.meshgrid(-c, c, indexing="ij")
    d = F.normalize(torch.stack([x, y, torch.ones_like(x)], -1).reshape(-1, 3), dim=-1)
    # Walk the voxels exactly (Amanatides-Woo), so every step crosses one face.
    # A fixed-step march can skip a voxel the ray only grazes, which gives the wrong face.
    # Start one voxel before the ray enters the grid, so the first voxel it hits always follows a step.
    # The step sets the entry face, which gives the normal.
    # The start is capped at t = 60, the Cornell view's old start, because rays that graze voxel edges
    # round differently from another start, and the Cornell picture should stay bit-identical.
    t_box = torch.stack([(0 - eye) / d, (n - eye) / d], -1)
    t_start = (t_box.min(-1).values.max(-1).values - 1).clamp(0, 60)
    p = eye + t_start[:, None] * d
    i = p.floor().long()
    step = d.sign().long()
    t_max = (i + (step > 0).long() - p) / d
    t_delta = 1 / d.abs()
    hit = torch.zeros(len(d), dtype=torch.bool, device=DEV)
    hit_idx = torch.zeros_like(i)
    axis = torch.zeros(len(d), dtype=torch.long, device=DEV)
    last = torch.zeros_like(axis)
    L = torch.zeros(len(d), 3, device=DEV)
    T = torch.ones(len(d), 3, device=DEV)
    t = torch.zeros(len(d), device=DEV)
    t_hit = torch.zeros_like(t)
    for k in range(3 * 2 * n):
        inside = ((i >= 0) & (i < n)).all(-1)
        ic = i.clamp(0, n - 1)
        new = inside & opaque[ic[:, 0], ic[:, 1], ic[:, 2]] & ~hit
        hit_idx[new], axis[new], t_hit[new] = i[new], last[new], t[new]
        hit |= new
        # Stop once every ray has hit or left the grid for good. Finished rays add nothing more,
        # so stopping early doesn't change the result. The check syncs the GPU, so it runs rarely.
        if k % 64 == 63 and (hit | ((i < 0) & (step < 0) | (i >= n) & (step > 0)).any(-1)).all():
            break
        # Before the hit, the ray absorbs and picks up emission over its exact length in this voxel.
        t_next, last = t_max.min(-1)
        s = torch.where((inside & ~hit)[:, None], sig[ic[:, 0], ic[:, 1], ic[:, 2]], 0.0)
        alpha = 1 - torch.exp(-s * (t_next - t)[:, None])
        L += T * alpha * emission[ic[:, 0], ic[:, 1], ic[:, 2]]
        T = T * (1 - alpha)
        t = t_next
        i = i.scatter_add(1, last[:, None], step.gather(1, last[:, None]))
        t_max = t_max.scatter_add(1, last[:, None], t_delta.gather(1, last[:, None]))
    # The last empty voxel is the one across the entry face.
    back = torch.zeros_like(i).scatter_(1, axis[:, None], step.gather(1, axis[:, None]))
    empty_idx = (hit_idx - back).clamp(0, n - 1)
    neg = step.gather(1, axis[:, None])[:, 0] > 0
    # t is measured from the march start p, not from the eye.
    return hit, hit_idx, empty_idx, axis * 2 + neg.long(), L, T, p + t_hit[:, None] * d


def shade(scene, hit, hit_idx, irradiance):
    """Emissive hits show emission; the rest are diffuse, albedo * E / pi."""
    h = hit_idx
    emi = scene["emission"][h[:, 0], h[:, 1], h[:, 2]]
    alb = scene["albedo"][h[:, 0], h[:, 1], h[:, 2]]
    is_emi = emi.sum(-1) > 0
    rgb = torch.where(is_emi[:, None], emi, alb * irradiance / math.pi)
    return rgb * hit[:, None], hit & ~is_emi


def brute_irradiance(scene, origin, normal, mask, rays=4096, batch=128):
    """Irradiance at origin from many full-length cosine-distributed rays per pixel."""
    E = torch.zeros(len(mask), 3, device=DEV)
    idx = mask.nonzero()[:, 0]
    n = NORMALS.to(DEV)[normal[idx]][:, None].expand(-1, batch, -1).reshape(-1, 3)
    o = origin[idx][:, None].expand(-1, batch, -1).reshape(-1, 3)
    g = torch.Generator(device=DEV).manual_seed(2)
    # Rays go in batches per pixel, so memory stays bounded however many rays there are.
    for _ in range(rays // batch):
        # A unit normal plus a uniform unit vector, normalized, is cosine distributed.
        u = F.normalize(torch.randn(len(o), 3, device=DEV, generator=g), dim=-1)
        L = march_chunked(scene, o, F.normalize(n + u, dim=-1))[:, :3]
        E[idx] += L.reshape(len(idx), batch, 3).sum(1)
    E *= math.pi / rays
    return E


def save_png(rgb, scale, path, res=256, white=20.0):
    """Save a linear picture as a PNG, exposed by scale, with a soft tone curve and gamma 1/2.2."""
    Image.fromarray(tonemap(rgb, scale, res, white)).save(path)
    print(f"saved {path}")


def tonemap(rgb, scale, res=256, white=20.0):
    """A linear (res * res, 3) picture as (res, res, 3) uint8: exposed, tone curved, gamma 1/2.2."""
    x = rgb / scale
    # Extended Reinhard compresses bright values smoothly and reaches 1 at the white point.
    # It is driven by the largest channel, not luminance, so saturated colors with little green, like
    # magenta, get compressed too. Scaling RGB by the same ratio keeps each pixel's hue.
    Y = x.max(-1).values
    Yt = Y * (1 + Y / white**2) / (1 + Y)
    x = x * (Yt / Y.clamp(min=1e-12))[:, None]
    img = x.clamp(0, 1) ** (1 / 2.2)
    return (img.reshape(res, res, 3).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def main():
    # An optional .npz path replaces the Cornell box. Its outputs go to out/<name>/, so they don't overwrite Cornell's.
    start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?", help=".npz scene, Cornell box if left out")
    # Brute force is slow, so a run never computes it unless asked. It needs a fresh run only for a new scene
    # or a change to the method (merge, intervals, bounce). Look, camera and mesh-picture changes never do.
    ap.add_argument("--truth", action="store_true", help="compute the brute-force truth and bounce check if not cached")
    ap.add_argument("--rebuild-truth", action="store_true", help="recompute the brute-force truth even if cached")
    ap.add_argument("--gbuffer", help="Blender G-buffer of the same scene, shaded to cascade_mesh.png")
    ap.add_argument("--occupancy", help="fine occupancy grid from occupancy.py, for the mesh picture's near field")
    ap.add_argument("--res", type=int, default=1024, help="size of the mesh picture")
    ap.add_argument("--field", help="neural field checkpoint from train.py, used for the lighting in place of light_grid.pt")
    ap.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True,
                    help="edge-aware smoothing of the near field's irradiance, on by default")
    ap.add_argument("--torch-trace", action="store_true",
                    help="trace and merge the cascade in plain PyTorch, the reference, instead of the Metal kernels")
    ap.add_argument("--unfused-merge", action="store_true",
                    help="trace with the Metal kernel, but merge in PyTorch, with the raw intervals stored in between")
    args = ap.parse_args()
    cascades.FUSED = not args.torch_trace
    cascades.MERGE_FUSED = not args.unfused_merge
    if args.scene:
        scene = load_npz(args.scene, DEV)
        out = os.path.join("out", os.path.splitext(os.path.basename(args.scene))[0])
    else:
        scene, out = cornell_box(N, DEV), "out"
    os.makedirs(out, exist_ok=True)
    n = scene["sigma"].shape[0]

    solid, cos = timed("weights", weights)
    print(f"solid angle sum {solid.sum():.4f} (4 pi = {4 * math.pi:.4f}), "
          f"cosine sum per normal {cos.sum(1).mean():.4f} (pi = {math.pi:.4f})")
    # The light grid is most of a run, and it changes only with the scene or the method, so it is cached.
    # Everything downstream reads only level 0's radiance and the bounce field.
    # The key hashes the scene, the method's parameters, and the code that builds the grid.
    # The trace and merge paths are in the key too. They agree to float rounding, but each flag should really run its path.
    key = hashlib.sha256(f"{RES0} {INTERVAL0} {levels(n)} {STEP} fused={cascades.FUSED} merge_fused={cascades.MERGE_FUSED}".encode())
    for t in (scene["emission"], scene["sigma"], scene["albedo"]):
        key.update(t.cpu().numpy().tobytes())
    key.update((inspect.getsource(cascades) + inspect.getsource(bounce) + inspect.getsource(light_grid)).encode())
    key = key.hexdigest()
    gpath = os.path.join(out, "light_grid.pt")
    grid = torch.load(gpath) if os.path.exists(gpath) and not args.field else None
    traced = None
    if args.field:
        # The field is decoded at the probe centers, so every reader of the grid works unchanged.
        fld, ck = field.load(args.field, DEV)
        assert ck["key"] == key, f"{args.field} was trained on a different light grid; rerun train.py"
        L0 = timed("field decode", fld.decode)
        b = torch.zeros(n**3, 3, device=DEV)
        b[ck["bounce_idx"].long()] = ck["bounce"].float()
        b = b.reshape(n, n, n, 3)
        print(f"lighting from {args.field}")
    elif grid is not None and grid["key"] == key:
        L0, b = grid["L0"].to(DEV), grid["bounce"].to(DEV)
        print("light grid: loaded from cache")
    else:
        L0, b, traced = timed("light grid", lambda: light_grid(scene, solid, cos, keep_traced=True))
        torch.save({"key": key, "L0": L0.cpu(), "bounce": b.cpu()}, gpath)
        print("light grid: built and cached")
    lit = dict(scene, emission=scene["emission"] + b)
    truth = args.truth or args.rebuild_truth
    if truth:
        timed("bounce check", lambda: check_bounce(scene, b))
    timed("check", lambda: check(lit, L0, solid))

    hit, hit_idx, empty_idx, normal, L_cam, T_cam, pos = timed("camera", lambda: camera_hits(lit))
    # The voxel picture's near field walks the 64^3 grid itself, the geometry its brute force sees.
    near = NearField(*code_grid(lit["sigma"], scene["emission"]), lit, L0, b)
    E_cas = torch.zeros(len(hit), 3, device=DEV)
    nrm = NORMALS.to(DEV)[normal]
    var = torch.zeros(len(hit), device=DEV)
    E_cas[hit], var[hit] = timed("near field", lambda: near.irradiance(pos[hit], nrm[hit], 64, 1e-3))
    if args.denoise:
        res = math.isqrt(len(hit))
        ok = hit & (scene["emission"][hit_idx[:, 0], hit_idx[:, 1], hit_idx[:, 2]].sum(-1) == 0)
        g = lambda t: t.reshape(res, res, -1)
        eye = lit.get("eye", torch.tensor([n / 2, n / 2, -float(n)])).to(DEV)
        E_cas = timed("denoise", lambda: denoise(g(E_cas), var.reshape(res, res), ok.reshape(res, res), g(pos), g(nrm), eye).reshape(-1, 3))
    cas, diffuse = shade(scene, hit, hit_idx, E_cas)
    # The brute force is the slow part and only depends on its own inputs, so it is cached per scene.
    # The key hashes exactly what it reads. The lit emission covers the scene and the bounce, and the
    # camera arrays cover the eye and the image size. The ray length and step are in it too.
    # The truth is measured at the surface, a hair outside the hit face, where contact shadows are darkest.
    # It used to be measured at the center of the empty voxel in front, which blurred them away.
    origin = pos + 1e-3 * NORMALS.to(DEV)[normal]
    # Tone and exposure come later, so they never cause a miss.
    rays = 4096
    key = hashlib.sha256(f"{rays} {full(n)} {STEP}".encode())
    for t in (lit["emission"], lit["sigma"], origin, normal, diffuse):
        key.update(t.cpu().numpy().tobytes())
    key = key.hexdigest()
    path = os.path.join(out, "brute_force.pt")
    cached = torch.load(path) if os.path.exists(path) and not args.rebuild_truth else None
    if cached is not None and cached["key"] == key:
        E_bf = cached["irradiance"].to(DEV)
        print("brute force: loaded from cache")
    elif truth:
        E_bf = timed("brute force", lambda: brute_irradiance(lit, origin, normal, diffuse, rays))
        torch.save({"key": key, "irradiance": E_bf.cpu()}, path)
        print("brute force: recomputed and cached")
    else:
        E_bf = None
        print("brute force: no cached truth for this scene and method, so no error numbers. Run with --truth to compute them.")
    # Translucent voxels in front of the surface tint it and add their own emission.
    cas = L_cam + T_cam * cas
    # Expose every picture with the same scale, taken from the diffuse cascade pixels.
    scale = torch.quantile(cas[diffuse].max(-1).values, 0.99)
    # Pictures lit by a neural field get their own names, so they sit next to the grid's for comparison.
    tag = "_field" if args.field else ""
    save_png(cas, scale, os.path.join(out, f"cascade{tag}.png"))
    if E_bf is not None:
        bf = L_cam + T_cam * shade(scene, hit, hit_idx, E_bf)[0]
        save_png(bf, scale, os.path.join(out, "brute_force.png"))
        d = diffuse
        print(f"picture relative L1 (diffuse pixels): {(cas[d] - bf[d]).abs().sum() / bf[d].abs().sum():.4f}, "
              f"mean brightness ratio cascade/brute {cas[d].sum() / bf[d].sum():.4f}")

    # reference.pt holds the traced levels, so it is written only when the grid was rebuilt.
    if traced is not None:
        timed("save reference.pt", lambda: torch.save({
            "traced": [t.cpu() for t in traced],
            # emission is the full pass-2 field. direct_emission is the scene's own, without the bounce.
            "scene": {k: v.cpu() for k, v in lit.items()} | {"direct_emission": scene["emission"].cpu()},
            "params": dict(R0=RES0, r0=INTERVAL0, levels=levels(n), N=n, step=STEP),
        }, os.path.join(out, "reference.pt")))

    if args.gbuffer:
        # The G-buffer and the occupancy grid carry the key of the scene they were made from.
        skey = hashlib.sha256(b"".join(scene[k].cpu().numpy().tobytes() for k in ("emission", "sigma", "albedo"))).hexdigest()[:16]
        fine = np.load(args.occupancy)
        assert "scene_key" in fine.files and str(fine["scene_key"]) == skey, f"{args.occupancy} was made from a different room; rerun occupancy.py"
        code = torch.from_numpy(fine["code"]).to(DEV)
        near = NearField(code, torch.from_numpy(fine["palette"]).to(DEV), lit, L0, b)
        img = timed("mesh shading", lambda: mesh_picture(args.gbuffer, near, args.res, skey, lit["eye"].to(DEV), args.denoise))
        save_png(img, scale, os.path.join(out, f"cascade_mesh{tag}.png"), args.res)
    print(f"total run time: {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
