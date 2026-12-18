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
    length is one number, or one per ray.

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
    if len(o) == 0:
        return hit, hv
    for k in range(3 * math.ceil(float(torch.as_tensor(length).max())) + 3):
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


def small_lights(scene, size=None):
    """Find the small lights, which are sampled directly instead of through the cascade.

    A light is a group of touching emissive voxels. It counts as small when the longest side of its bounding
    box is at most size voxels, 3n/32 by default: 3 at 32^3 and 6 at 64^3. That takes in lamps, pendants,
    hot spots and the smallest boxes, but not panels, windows or pillars. Level 0 sees such a light in only
    one or two direction texels per probe, and the blend between probes turns that into blotches on nearby walls.
    Returns a mask of the small lights' voxels, and their exposed faces as (centers, normals, voxels).
    A face's radiance is its voxel's emission, looked up later, so one split serves any recoloring of the lights.
    """
    emission, sigma = scene["emission"], scene["sigma"]
    n = emission.shape[0]
    size = size or 3 * n // 32
    lit = emission.sum(-1) > 0
    # Label each group by its largest voxel index, spread to touching voxels until nothing changes.
    lab = torch.where(lit, torch.arange(n ** 3, device=DEV, dtype=torch.float32).reshape(n, n, n), -1.0)
    while True:
        new = torch.where(lit, F.max_pool3d(lab[None, None], 3, 1, 1)[0, 0], -1.0)
        if torch.equal(new, lab):
            break
        lab = new
    v = lit.nonzero()
    _, group = lab[lit].unique(return_inverse=True)
    lo = torch.full((int(group.max()) + 1 if len(v) else 0, 3), n, device=DEV).scatter_reduce(0, group[:, None].expand(-1, 3), v, "amin")
    hi = torch.zeros_like(lo).scatter_reduce(0, group[:, None].expand(-1, 3), v, "amax")
    sv = v[((hi - lo + 1).max(-1).values <= size)[group]]
    small = torch.zeros(n, n, n, dtype=torch.bool, device=DEV)
    small[sv[:, 0], sv[:, 1], sv[:, 2]] = True
    empty = (sigma == 0).all(-1)
    centers, normals, voxels = [], [], []
    for nk in NORMALS.to(DEV):
        nb = sv + nk.long()
        ok = ((nb >= 0) & (nb < n)).all(-1)
        ok[ok.clone()] = empty[nb[ok, 0], nb[ok, 1], nb[ok, 2]]
        centers.append(sv[ok] + 0.5 + 0.5 * nk)
        normals.append(nk.expand(int(ok.sum()), 3))
        voxels.append(sv[ok])
    return small, (torch.cat(centers).float(), torch.cat(normals).float(), torch.cat(voxels))


def face_weights(x, nx, c, fn, lum):
    """Each face's unshadowed light at points x with normals nx, from its center: the faces' sampling weights.

    A zero normal asks for fluence instead of irradiance, for translucent voxels, and drops the cosine at x.
    A small floor keeps every face in front reachable, so the estimate stays unbiased near grazing angles.
    Points are (P, 3) and faces (F, 3). Returns (P, F).
    """
    d = c[None] - x[:, None]
    r2 = (d * d).sum(-1).clamp(min=1e-6)
    fluence = (nx == 0).all(-1, keepdim=True)
    cx = torch.where(fluence, r2.sqrt(), (d * nx[:, None]).sum(-1))
    front = ((d * fn).sum(-1) < 0) & (cx > 0)
    W = lum * (cx * -(d * fn).sum(-1)).clamp(min=0) / r2 ** 2
    return W + 1e-3 * W.mean(-1, keepdim=True).clamp(min=1e-12) * front


# One GPU thread per point. It walks the faces' weights twice, once for their total and once to pick its
# strata, then traces one shadow ray per stratum through the code grid. Its random numbers come in from
# torch's generator, so it computes exactly what the PyTorch path computes, up to float rounding.
DIRECT_METAL = """
#include <metal_stdlib>
using namespace metal;

static float weight(float3 x, float3 nx, bool fluence, float3 c, float3 fn, float lum, float floor_w) {
    float3 d = c - x;
    float r2 = max(dot(d, d), 1e-6f);
    float cx = fluence ? sqrt(r2) : dot(d, nx);
    float cf = -dot(d, fn);
    float w = lum * max(cx * cf, 0.0f) / (r2 * r2);
    return w + ((cf > 0.0f && cx > 0.0f) ? floor_w : 0.0f);
}

// ip: faces F, rays S, code size nf, code voxels per coarse voxel k.
kernel void direct_light(device const float* o [[buffer(0)]],
                         device const float* nrm [[buffer(1)]],
                         device const uchar* code [[buffer(2)]],
                         device const float* fc [[buffer(3)]],
                         device const float* fnr [[buffer(4)]],
                         device const float* Le [[buffer(5)]],
                         device const float* u [[buffer(6)]],
                         device float* E [[buffer(7)]],
                         device float* var [[buffer(8)]],
                         device const int* ip [[buffer(9)]],
                         uint gid [[thread_position_in_grid]]) {
    int F = ip[0], S = ip[1], nf = ip[2], k = ip[3];
    float3 x = float3(o[3 * gid], o[3 * gid + 1], o[3 * gid + 2]);
    float3 nx = float3(nrm[3 * gid], nrm[3 * gid + 1], nrm[3 * gid + 2]);
    bool fluence = all(nx == 0.0f);
    // First pass: the plain weights' mean, for the floor, then the total with the floor.
    float sum = 0.0f;
    for (int j = 0; j < F; j++) {
        float3 c = float3(fc[3 * j], fc[3 * j + 1], fc[3 * j + 2]);
        float3 fn = float3(fnr[3 * j], fnr[3 * j + 1], fnr[3 * j + 2]);
        sum += weight(x, nx, fluence, c, fn, (Le[3 * j] + Le[3 * j + 1] + Le[3 * j + 2]) / 3.0f, 0.0f);
    }
    float floor_w = 1e-3f * max(sum / float(F), 1e-12f);
    float total = 0.0f;
    for (int j = 0; j < F; j++) {
        float3 c = float3(fc[3 * j], fc[3 * j + 1], fc[3 * j + 2]);
        float3 fn = float3(fnr[3 * j], fnr[3 * j + 1], fnr[3 * j + 2]);
        total += weight(x, nx, fluence, c, fn, (Le[3 * j] + Le[3 * j + 1] + Le[3 * j + 2]) / 3.0f, floor_w);
    }
    float3 acc = float3(0.0f);
    float mean = 0.0f, m2 = 0.0f;
    int j = 0;
    float cdf = 0.0f, wj = 0.0f;
    bool started = false;
    for (int s = 0; s < S; s++) {
        float3 L = float3(0.0f);
        if (total > 0.0f) {
            // Stratum s picks the first face whose running total reaches it. The strata rise, so one walk serves all.
            float target = (float(s) + u[(gid * S + s) * 3]) / float(S) * total;
            if (!started) {
                wj = weight(x, nx, fluence, float3(fc[0], fc[1], fc[2]), float3(fnr[0], fnr[1], fnr[2]), (Le[0] + Le[1] + Le[2]) / 3.0f, floor_w);
                cdf = wj;
                started = true;
            }
            while (cdf < target && j < F - 1) {
                j++;
                wj = weight(x, nx, fluence, float3(fc[3 * j], fc[3 * j + 1], fc[3 * j + 2]),
                            float3(fnr[3 * j], fnr[3 * j + 1], fnr[3 * j + 2]), (Le[3 * j] + Le[3 * j + 1] + Le[3 * j + 2]) / 3.0f, floor_w);
                cdf += wj;
            }
            float3 fn = float3(fnr[3 * j], fnr[3 * j + 1], fnr[3 * j + 2]);
            float3 jit = float3(u[(gid * S + s) * 3 + 1], u[(gid * S + s) * 3 + 2], 0.0f) - 0.5f;
            // The jitter's two numbers go to the face's two tangent axes, in axis order.
            float3 t = abs(fn.x) > 0.5f ? float3(0.0f, jit.x, jit.y) : (abs(fn.y) > 0.5f ? float3(jit.x, 0.0f, jit.y) : float3(jit.x, jit.y, 0.0f));
            float3 p = float3(fc[3 * j], fc[3 * j + 1], fc[3 * j + 2]) + t;
            float3 d = p - x;
            float r = max(length(d), 1e-6f);
            d /= r;
            float cx = fluence ? 1.0f : max(dot(d, nx), 0.0f);
            float w = cx * max(-dot(d, fn), 0.0f) / (r * r) / max(wj / total, 1e-30f);
            if (w > 0.0f) {
                // Amanatides-Woo walk, as first_hit does, stopping just short of the face.
                float3 a = x * float(k);
                int3 i = int3(floor(a));
                int3 step = int3(d.x >= 0.0f ? 1 : -1, d.y >= 0.0f ? 1 : -1, d.z >= 0.0f ? 1 : -1);
                float3 tmax = (float3(i) + float3(step > 0) - a) / d;
                float3 tdelta = 1.0f / abs(d);
                float lenf = (r - 1e-3f) * float(k);
                int walk = 3 * int(ceil(lenf)) + 3;
                for (int q = 0; q < walk; q++) {
                    int ax = (tmax.x <= tmax.y && tmax.x <= tmax.z) ? 0 : (tmax.y <= tmax.z ? 1 : 2);
                    float tt = tmax[ax];
                    i[ax] += step[ax];
                    tmax[ax] += tdelta[ax];
                    if (tt >= lenf || any(i < 0) || any(i >= nf)) break;
                    if (code[(i.x * nf + i.y) * nf + i.z] > 0) { w = 0.0f; break; }
                }
                L = w * float3(Le[3 * j], Le[3 * j + 1], Le[3 * j + 2]);
            }
        }
        acc += L;
        float m = (L.x + L.y + L.z) / 3.0f;
        float dm = m - mean;
        mean += dm / float(s + 1);
        m2 += dm * (m - mean);
    }
    float3 Em = acc / float(S);
    E[3 * gid] = Em.x;
    E[3 * gid + 1] = Em.y;
    E[3 * gid + 2] = Em.z;
    var[gid] = S > 1 ? m2 / float(S - 1) / float(S) : 0.0f;
}
"""
_DIRECT_LIB = None


def direct_light(code, faces, o, nrm, n, S=16, seed=0):
    """Irradiance at points o with normals nrm from the small lights' faces, by S shadow rays per point.

    faces is (centers, normals, radiance). A face is one voxel square, which emits its voxel's radiance.
    The faces are picked in proportion to face_weights, by S strata of one walk over them, and each ray goes
    to a random point on its face. A zero normal gives fluence instead, for translucent voxels.
    Points are in coarse voxel units of an n^3 grid, and code may be finer, as in NearField.
    Also returns the variance of each point's mean luminance, as NearField.irradiance does, for the denoiser.
    """
    c, fn, Le = faces
    E, var = torch.zeros(len(o), 3, device=DEV), torch.zeros(len(o), device=DEV)
    if len(c) == 0 or len(o) == 0:
        return E, var
    k = code.shape[0] // n
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = torch.rand(len(o), S, 3, device=DEV, generator=g)
    if NEAR_FUSED and DEV == "mps":
        global _DIRECT_LIB
        if _DIRECT_LIB is None:
            _DIRECT_LIB = torch.mps.compile_shader(DIRECT_METAL)
        ip = torch.tensor([len(c), S, code.shape[0], k], dtype=torch.int32, device=DEV)
        _DIRECT_LIB.direct_light(o.float().contiguous(), nrm.float().contiguous(), code.contiguous(), c.contiguous(),
                                 fn.contiguous(), Le.float().contiguous(), u, E, var, ip, threads=len(o))
        return E, var
    lum = Le.mean(-1)
    for idx in torch.arange(len(o), device=DEV).split(max(1, (1 << 22) // max(len(c), S))):
        x, nx, ui = o[idx], nrm[idx], u[idx]
        W = face_weights(x, nx, c, fn, lum)
        cdf = W.cumsum(-1)
        total = cdf[:, -1:]
        j = torch.searchsorted(cdf, ((torch.arange(S, device=DEV) + ui[..., 0]) / S * total).contiguous()).clamp(max=len(c) - 1)
        pdf = W.gather(1, j) / total.clamp(min=1e-30)
        # The jitter's two numbers go to the face's two tangent axes, in axis order, as in the kernel.
        a, j1, j2 = fn[j].abs() > 0.5, ui[..., 1] - 0.5, ui[..., 2] - 0.5
        t = torch.stack([torch.where(a[..., 0], 0, j1), torch.where(a[..., 0], j1, torch.where(a[..., 1], 0, j2)),
                         torch.where(a[..., 2], 0, j2)], -1)
        xs = x[:, None].expand(-1, S, -1)
        d = c[j] + t - xs
        r = d.norm(dim=-1).clamp(min=1e-6)
        d = d / r[..., None]
        cx = torch.where((nx == 0).all(-1, keepdim=True), 1.0, (d * nx[:, None]).sum(-1).clamp(min=0))
        w = torch.where(total > 0, cx * (-(d * fn[j]).sum(-1)).clamp(min=0) / r ** 2 / pdf.clamp(min=1e-30), 0)
        live = w > 0
        # The ray stops just short of the face, so only something in between can block it.
        w[live] *= first_hit(code, xs[live] * k, d[live], (r[live] - 1e-3) * k)[0] == 0
        L = Le[j] * w[..., None]
        E[idx] = L.mean(1)
        var[idx] = L.mean(-1).var(1) / S
    return E, var


def sun_light(code, sky, sun, o, nrm, n, S=16, seed=0):
    """Irradiance at points o with normals nrm from a directional sun, by S shadow rays per point.

    sun is (7,): the direction toward the sun, the cosine of its angular radius, and its irradiance on a surface
    facing it, in rgb. Each ray goes toward a random point of the sun's disk, uniform over the cone. A ray reaches
    the sun if it leaves the grid, or if it hits a voxel of sky, (n, n, n) bool: an emitting voxel that is no small
    light, like a window's panel, as the app's sunVisible rules. sky_of gives it. A small light blocks the sun.
    A zero normal gives fluence instead, for translucent voxels. Points are in coarse voxel units of an n^3 grid.
    Also returns the variance of each point's mean luminance, for the denoiser, as direct_light does.
    """
    E, var = torch.zeros(len(o), 3, device=DEV), torch.zeros(len(o), device=DEV)
    if len(o) == 0:
        return E, var
    L, cosR, Es = sun[:3], sun[3], sun[4:7]
    k = code.shape[0] // n
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = torch.rand(len(o), S, 2, device=DEV, generator=g)
    c = 1 - u[..., 0] * (1 - cosR)
    s, phi = (1 - c * c).clamp(min=0).sqrt(), 2 * math.pi * u[..., 1]
    t = F.normalize(torch.linalg.cross(L, torch.tensor([1.0, 0, 0], device=DEV) if L[0].abs() < 0.9
                                       else torch.tensor([0, 1.0, 0], device=DEV)), dim=0)
    b = torch.linalg.cross(L, t)
    d = c[..., None] * L + s[..., None] * (phi.cos()[..., None] * t + phi.sin()[..., None] * b)
    cx = torch.where((nrm == 0).all(-1, keepdim=True), 1.0, (d * nrm[:, None]).sum(-1).clamp(min=0))
    live = cx > 0
    lit = torch.zeros_like(cx)
    hit, hv = first_hit(code, o[:, None].expand(-1, S, -1)[live] * k, d[live], 2 * code.shape[0])
    hv = (hv // k).clamp(0, n - 1)
    lit[live] = torch.where(hit == 0, 1.0, sky[hv[:, 0], hv[:, 1], hv[:, 2]].float())
    w = cx * lit
    E = w.mean(1)[:, None] * Es
    var = (Es.mean() * w).var(1) / S
    return E, var


def sky_of(scene, split):
    """The voxels a sun ray reaches the sun through: scene["sky"] if the scene carries it, else its emitting voxels
    that are no small light. A room traced one light at a time carries its full room's sky."""
    if "sky" in scene:
        return scene["sky"]
    # With every light direct, a window's panel is a direct light and still sky, so sky keeps the default split.
    small = small_lights(scene)[0] if DIRECT_ALL else split[0]
    lit = scene["emission"].sum(-1) > 0
    return lit if small is None else lit & ~small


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
    # The palette is found on the GPU. On the CPU, the round trip cost 13 ms at 32^3 and 107 ms at 64^3.
    palette, inv = torch.unique(emission.reshape(-1, 3), dim=0, return_inverse=True)
    assert len(palette) < 255, "too many emission colors for one byte"
    code = torch.where(opaque, 1 + inv.reshape(opaque.shape), 0).to(torch.uint8)
    return code, palette


# One GPU thread per surface point. It traces the point's K rays one after another, keeping the running
# irradiance and variance in registers, and writes only the result. The PyTorch path below writes full tensors
# for every ray at every step of the walk instead. The kernel draws its rays from a hash, not from torch's
# generator, so its rays differ from the PyTorch path's, and the two agree only statistically.
NEAR_METAL = """
#include <metal_stdlib>
using namespace metal;

// PCG hash: a well-mixed 32-bit value from a 32-bit state. Each draw advances the thread's own state.
static float rand01(thread uint& s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return float((w >> 22u) ^ w) * 2.3283064e-10f;
}

static uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float sgn(float x) { return x >= 0.0f ? 1.0f : -1.0f; }

// ip: coarse size n, fine size nf, fine voxels per coarse voxel k, rays K, strata per axis s, RES0, seed.
// fp: start offset eps, INTERVAL0.
kernel void near_field(device const float* o [[buffer(0)]],
                       device const float* nrm [[buffer(1)]],
                       device const uchar* code [[buffer(2)]],
                       device const float* palette [[buffer(3)]],
                       device const float* bounce [[buffer(4)]],
                       device const float* L0f [[buffer(5)]],
                       device const float* valid [[buffer(6)]],
                       device float* E [[buffer(7)]],
                       device float* var [[buffer(8)]],
                       device const int* ip [[buffer(9)]],
                       device const float* fp [[buffer(10)]],
                       device float* parts [[buffer(11)]],
                       uint gid [[thread_position_in_grid]]) {
    int n = ip[0], nf = ip[1], k = ip[2], K = ip[3], s = ip[4], R = ip[5];
    float eps = fp[0], len = fp[1];
    float3 nr = float3(nrm[3 * gid], nrm[3 * gid + 1], nrm[3 * gid + 2]);
    float3 a = float3(o[3 * gid], o[3 * gid + 1], o[3 * gid + 2]) + eps * nr;
    // The tangent frame of cosine_rays.
    float3 helper = abs(nr.x) < 0.9f ? float3(1, 0, 0) : float3(0, 1, 0);
    float3 t = normalize(cross(nr, helper));
    float3 b = cross(nr, t);
    // Hashing the seed, then the point index with it, keeps different points' and seeds' streams uncorrelated.
    uint st = pcg(gid + pcg(uint(ip[6])));
    // A random turn per point keeps neighboring points' strata from lining up, as in cosine_rays.
    float turn = rand01(st);
    float3 sum = float3(0.0f), emit = float3(0.0f), bnc = float3(0.0f);
    float mean = 0.0f, m2 = 0.0f, escaped = 0.0f;
    for (int j = 0; j < K; j++) {
        // Stratified cosine-distributed direction: points uniform on the disk, lifted onto the hemisphere.
        float u1 = (float(j / s) + rand01(st)) / float(s);
        float phi = 2.0f * M_PI_F * ((float(j % s) + rand01(st)) / float(s) + turn);
        float r = sqrt(u1);
        float3 d = r * cos(phi) * t + r * sin(phi) * b + sqrt(max(1.0f - u1, 0.0f)) * nr;

        // Amanatides-Woo walk through the fine code grid out to INTERVAL0, as first_hit does.
        // It steps into the next voxel first, which skips the start voxel.
        float3 af = a * float(k);
        int3 i = int3(floor(af));
        int3 step = int3(d.x >= 0.0f ? 1 : -1, d.y >= 0.0f ? 1 : -1, d.z >= 0.0f ? 1 : -1);
        float3 tmax = (float3(i) + float3(step > 0) - af) / d;
        float3 tdelta = 1.0f / abs(d);
        float lenf = len * float(k);
        int c = 0;
        int3 hv = int3(0);
        int walk = 3 * int(ceil(lenf)) + 3;
        for (int q = 0; q < walk; q++) {
            int ax = (tmax.x <= tmax.y && tmax.x <= tmax.z) ? 0 : (tmax.y <= tmax.z ? 1 : 2);
            float tt = tmax[ax];
            i[ax] += step[ax];
            tmax[ax] += tdelta[ax];
            if (tt >= lenf || any(i < 0) || any(i >= nf)) break;
            int cc = code[(i.x * nf + i.y) * nf + i.z];
            if (cc > 0) { c = cc; hv = i; break; }
        }

        float3 L;
        if (c > 0) {
            // The hit voxel's own emission plus the bounce, read as NearField.bounce_at does:
            // trilinear over the coarse surface voxels, with border padding, divided by the mask's weight.
            float3 x = (float3(hv) + 0.5f) / float(k);
            float3 f = clamp(x - 0.5f, 0.0f, float(n - 1));
            int3 i0 = int3(floor(f));
            float3 w = f - float3(i0);
            float4 acc = float4(0.0f);
            for (int corner = 0; corner < 8; corner++) {
                int3 bit = int3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
                int3 qv = min(i0 + bit, n - 1);
                float3 ww = select(1.0f - w, w, bit == 1);
                float wt = ww.x * ww.y * ww.z;
                int pf = (qv.x * n + qv.y) * n + qv.z;
                int n3 = n * n * n;
                acc += wt * float4(bounce[pf], bounce[n3 + pf], bounce[2 * n3 + pf], bounce[3 * n3 + pf]);
            }
            float3 pe = float3(palette[3 * (c - 1)], palette[3 * (c - 1) + 1], palette[3 * (c - 1) + 2]);
            emit += pe;
            bnc += acc.xyz / max(acc.w, 1e-6f);
            L = pe + acc.xyz / max(acc.w, 1e-6f);
        } else {
            escaped += 1.0f;
            // far_light: merged level 0 at the ray's end, trilinear over the valid probes, bilinear over texels.
            float3 x = a + len * d;
            float3 f = clamp(x - 0.5f, 0.0f, float(n - 1));
            int3 i0 = min(int3(floor(f)), n - 2);
            float3 w = f - float3(i0);
            float3 p = d / (abs(d.x) + abs(d.y) + abs(d.z));
            float u = p.z < 0.0f ? (1.0f - abs(p.y)) * sgn(p.x) : p.x;
            float v = p.z < 0.0f ? (1.0f - abs(p.x)) * sgn(p.y) : p.y;
            float fu = (u + 1.0f) * 0.5f * float(R) - 0.5f, fv = (v + 1.0f) * 0.5f * float(R) - 0.5f;
            int iu = int(floor(fu)), iv = int(floor(fv));
            float wu = fu - float(iu), wv = fv - float(iv);
            int tex[4];
            float twt[4];
            for (int ab = 0; ab < 4; ab++) {
                int ea = ab >> 1, eb = ab & 1;
                int tu = iu + ea, tv = iv + eb;
                // Across an edge of the octahedral map, the neighbor is the mirrored texel along that edge.
                if (tu < 0 || tu >= R) { tu = clamp(tu, 0, R - 1); tv = R - 1 - tv; }
                if (tv < 0 || tv >= R) { tu = R - 1 - tu; tv = clamp(tv, 0, R - 1); }
                tex[ab] = tv * R + tu;
                twt[ab] = (ea ? wu : 1.0f - wu) * (eb ? wv : 1.0f - wv);
            }
            float3 acc = float3(0.0f);
            float wsum = 0.0f;
            for (int corner = 0; corner < 8; corner++) {
                int3 bit = int3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
                int3 qv = i0 + bit;
                int pf = (qv.x * n + qv.y) * n + qv.z;
                float3 ww = select(1.0f - w, w, bit == 1);
                float ws = ww.x * ww.y * ww.z * valid[pf];
                wsum += ws;
                for (int ab = 0; ab < 4; ab++) {
                    int e = (pf * R * R + tex[ab]) * 3;
                    acc += (ws * twt[ab]) * float3(L0f[e], L0f[e + 1], L0f[e + 2]);
                }
            }
            L = acc / max(wsum, 1e-6f);
        }
        // Cosine-distributed rays make the estimator pi times their mean radiance.
        L *= M_PI_F;
        sum += L;
        // Welford's running variance of each ray's mean luminance.
        float m = (L.x + L.y + L.z) / 3.0f;
        float dm = m - mean;
        mean += dm / float(j + 1);
        m2 += dm * (m - mean);
    }
    float3 Em = sum / float(K);
    E[3 * gid] = Em.x;
    E[3 * gid + 1] = Em.y;
    E[3 * gid + 2] = Em.z;
    // The unbiased variance over the K rays, divided by K: the variance of the mean, as the PyTorch path gives.
    var[gid] = K > 1 ? m2 / float(K - 1) / float(K) : 0.0f;
    // The parts of E, for the far-field target: the hits' own emission, the hits' bounce, both as irradiance,
    // and the share of rays that got out. E minus the first two is the far field.
    emit *= M_PI_F / float(K);
    bnc *= M_PI_F / float(K);
    for (int c3 = 0; c3 < 3; c3++) { parts[7 * gid + c3] = emit[c3]; parts[7 * gid + 3 + c3] = bnc[c3]; }
    parts[7 * gid + 6] = escaped / float(K);
}
"""
_NEAR_LIB = None
# NearField.irradiance uses the Metal kernel on MPS unless this is False. The PyTorch path stays as the reference.
NEAR_FUSED = True
# The training teacher samples small lights directly, as small_lights picks them. False restores the
# cascade-only teacher that earlier checkpoints were trained on, so they can still be scored on their own terms.
DIRECT = True
# With DIRECT_ALL, every light is sampled directly, whatever its size: bulbs, panels, windows and pillars. The
# cascade then carries only the bounce, so its light is all indirect. See notes/indirect-only.md.
DIRECT_ALL = False
# Shadow rays per exposed face for the direct light that reaches the bounce: 16 for the small lights, and 256 with
# every light direct. A large panel spreads its rays over many faces. At 64 the living room's bounce was still 5%
# off the 256-ray one, and 256 adds only about 0.25 s to a training room's traces.
BOUNCE_RAYS, BOUNCE_RAYS_ALL = 16, 256


def split_lights(scene):
    """small_lights for the teacher, or (None, None) when DIRECT is off."""
    if not DIRECT:
        return None, None
    return small_lights(scene, scene["emission"].shape[0] if DIRECT_ALL else None)


def radiant(faces, emission):
    """small_lights' faces with their radiance read from emission: (centers, normals, radiance)."""
    c, fn, v = faces
    return c, fn, emission[v[:, 0], v[:, 1], v[:, 2]]


def teacher_grid(scene, solid, cos, split):
    """light_grid for the teacher: (L0, b). The split's small lights leave the cascade, and their light reaches
    the bounce by shadow rays instead, so it is counted once."""
    small, faces = split
    sun = scene.get("sun")
    if small is None and sun is None:
        return light_grid(scene, solid, cos)[:2]
    rest = scene["emission"] if small is None else scene["emission"] * ~small[..., None]
    code = code_grid(scene["sigma"], rest)[0]
    n = rest.shape[0]
    sky = sky_of(scene, split)
    f = None if small is None else radiant(faces, scene["emission"])
    # A sun room's sun reaches the bounce as the small lights do: its sunlit voxels glow with albedo / pi times
    # its irradiance there, averaged over their exposed faces, which is the app's sunBounce.
    def direct(o, nrm):
        E = direct_light(code, f, o, nrm, n, BOUNCE_RAYS_ALL if DIRECT_ALL else BOUNCE_RAYS)[0] if f is not None else torch.zeros(len(o), 3, device=DEV)
        return E + (sun_light(code, sky, sun, o, nrm, n)[0] if sun is not None else 0)
    return light_grid(dict(scene, emission=rest), solid, cos, direct=direct)[:2]


def teacher_near(scene, L0, b, split, mask=None):
    """The teacher's NearField for teacher_grid's L0 and b. It adds the split's small lights by shadow rays."""
    small, faces = split
    rest = scene["emission"] if small is None else scene["emission"] * ~small[..., None]
    lit = dict(scene, emission=rest + b)
    sun = None if scene.get("sun") is None else (scene["sun"], sky_of(scene, split))
    return NearField(*code_grid(lit["sigma"], rest), lit, L0, b, mask, None if small is None else radiant(faces, scene["emission"]), sun)


class NearField:
    """Level 0 per pixel: short rays through a fine occupancy grid, then the merged level 0 beyond.

    Contact shadows live inside level 0's interval, which one coarse probe can't resolve. So each point
    traces K cosine rays out to INTERVAL0. A ray that hits returns the hit voxel's direct emission plus
    the pass-1 bounce there, the same source the march uses. A ray that gets out reads the merged level 0
    at its end point in its own direction, which is exactly the light arriving from beyond INTERVAL0.
    shortcut: translucent voxels count as empty inside INTERVAL0, so glass doesn't tint the near field.
    The room has none. Carry transmittance along the short rays when a scene with glass needs it.
    """

    def __init__(self, code, palette, lit, L0, bounce, lit_mask=None, direct=None, sun=None):
        # direct is small lights' faces as (centers, normals, radiance), which irradiance adds by shadow rays.
        # sun is a sun room's (sun, sky), as sun_light takes them, which irradiance adds to direct by shadow rays too.
        self.n, self.direct, self.sun = lit["sigma"].shape[0], direct, sun
        self.code, self.palette, self.k = code, palette, code.shape[0] // self.n
        self.L0f = L0.permute(2, 3, 4, 0, 1).reshape(-1, 3).contiguous()
        self.valid = (lit["sigma"] < SOLID).any(-1).flatten().float()
        # The bounce lives on the coarse surface voxels. It is interpolated over those voxels only, so a
        # fine hit next to a coarse cell's edge doesn't average in zeros from the solid's interior.
        # lit_mask overrides which voxels count. One light alone reaches fewer voxels than all of them do,
        # so near fields of single lights sum to the full one only when they share the full room's mask.
        vb = (bounce.any(-1) if lit_mask is None else lit_mask)[..., None].float()
        self.bounce = torch.cat([bounce * vb, vb], -1).permute(3, 0, 1, 2)[None].contiguous()

    def bounce_at(self, x):
        g = (x / self.n * 2 - 1).flip(-1).reshape(1, -1, 1, 1, 3)
        s = F.grid_sample(self.bounce, g, align_corners=False, padding_mode="border").reshape(4, -1).T
        return s[:, :3] / s[:, 3:].clamp(min=1e-6)

    def irradiance(self, o, nrm, K, eps, seed=0, parts=False, direct=True):
        """Irradiance (points, 3) at surface points o with normals nrm, in coarse voxel units.

        eps is the start offset along the normal, which keeps a ray from starting inside its own surface.
        Also returns the variance of each point's mean luminance (the mean of r, g, b), from its own rays.
        With direct faces, it adds their light by K / 4 shadow rays, at least 4.
        With parts, it also returns E's parts from the same rays, as a dict of (points, 3) irradiances:
        emit, from what the near-field rays hit, by its own emission; bounce, from what they hit, by its bounce;
        far, from beyond INTERVAL0, by the rays that got out; direct, from the small lights; and V, (points,),
        the share of rays that got out. E is emit + bounce + far + direct.
        direct=False skips the direct light's shadow rays, for a target that leaves it out; its part is then zero.
        """
        near = self.irradiance_fused if NEAR_FUSED and DEV == "mps" else self.irradiance_torch
        E, var, pt = near(o, nrm, K, eps, seed)
        Ed = torch.zeros_like(E)
        if self.direct is not None and direct:
            Ed, vd = direct_light(self.code, self.direct, o + eps * nrm, nrm, self.n, max(4, K // 4), seed + 7919)
            var = var + vd
        if self.sun is not None and direct:
            Es, vs = sun_light(self.code, self.sun[1], self.sun[0], o + eps * nrm, nrm, self.n, max(4, K // 4), seed + 104729)
            Ed, var = Ed + Es, var + vs
        if not parts:
            return E + Ed, var
        p = dict(emit=pt[:, :3], bounce=pt[:, 3:6], far=E - pt[:, :3] - pt[:, 3:6], direct=Ed, V=pt[:, 6])
        return E + Ed, var, p

    def irradiance_torch(self, o, nrm, K, eps, seed=0):
        """The near field alone in plain PyTorch, the reference for the kernel."""
        g = torch.Generator(device=DEV).manual_seed(seed)
        E = torch.empty(len(o), 3, device=DEV)
        var = torch.empty(len(o), device=DEV)
        parts = torch.empty(len(o), 7, device=DEV)
        for idx in torch.arange(len(o), device=DEV).split(max(1, (1 << 22) // K)):
            d = cosine_rays(nrm[idx], K, g).reshape(-1, 3)
            a = (o[idx] + eps * nrm[idx])[:, None].expand(-1, K, -1).reshape(-1, 3)
            c, hv = first_hit(self.code, a * self.k, d, INTERVAL0 * self.k)
            L = torch.empty(len(a), 3, device=DEV)
            h = c > 0
            pe, pb = torch.zeros(len(a), 3, device=DEV), torch.zeros(len(a), 3, device=DEV)
            pe[h], pb[h] = self.palette[c[h].long() - 1], self.bounce_at((hv[h] + 0.5) / self.k)
            L[h] = pe[h] + pb[h]
            L[~h] = far_light(self.L0f, self.valid, self.n, a[~h] + INTERVAL0 * d[~h], d[~h])
            # Cosine-distributed rays make the estimator pi times their mean radiance.
            L = math.pi * L.reshape(-1, K, 3)
            E[idx] = L.mean(1)
            var[idx] = L.mean(-1).var(1) / K
            parts[idx] = torch.cat([math.pi * pe.reshape(-1, K, 3).mean(1), math.pi * pb.reshape(-1, K, 3).mean(1),
                                    (~h).float().reshape(-1, K).mean(1, keepdim=True)], -1)
        return E, var, parts

    def irradiance_fused(self, o, nrm, K, eps, seed=0):
        """irradiance as one Metal kernel launch, one thread per point. Same estimator, different random rays."""
        global _NEAR_LIB
        if _NEAR_LIB is None:
            _NEAR_LIB = torch.mps.compile_shader(NEAR_METAL)
        s = math.isqrt(K)
        assert s * s == K, "K must be a square, for an s x s grid of strata"
        E = torch.empty(len(o), 3, device=DEV)
        var = torch.empty(len(o), device=DEV)
        parts = torch.empty(len(o), 7, device=DEV)
        if len(o) == 0:
            return E, var, parts
        ip = torch.tensor([self.n, self.code.shape[0], self.k, K, s, RES0, seed], dtype=torch.int32, device=DEV)
        fp = torch.tensor([eps, INTERVAL0], dtype=torch.float32, device=DEV)
        _NEAR_LIB.near_field(o.float().contiguous(), nrm.float().contiguous(), self.code.contiguous(), self.palette.float().contiguous(),
                             self.bounce, self.L0f, self.valid, E, var, ip, fp, parts, threads=len(o))
        return E, var, parts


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


def light_grid(scene, solid, cos, keep_traced=False, direct=None):
    """The merged level 0 with one bounce: returns L0 (texels, 3, n, n, n), the bounce field, and pass 2's levels.
    Pass 2's raw levels come back only with keep_traced, and are None otherwise.

    Pass 1 merges the scene's own light, and its level 0 gives the bounce. Pass 2 adds the bounce to the
    scene's own emission and merges again. The check and the brute force take that emission field as
    given, so their errors stay separate from the bounce check's.
    direct, if given, maps surface points and normals to the irradiance from lights the scene leaves out,
    the small lights of small_lights. Their light then still reaches the bounce.
    """
    b = bounce(scene, cascades.exact_merge(scene)[0], solid, cos, direct)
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


def bounce(scene, merged0, solid, cos, direct=None):
    """One bounce of light from a merged level 0, as extra isotropic emission per voxel.
    direct, if given, adds light from lights outside the merge: irradiance at each exposed face's center,
    and fluence at each translucent voxel's center, asked for with a zero normal."""
    sig, alb = scene["sigma"], scene["albedo"]
    opaque, empty = (sig >= SOLID).all(-1), (sig == 0).all(-1)
    m = merged0[:, :3]
    # E[k] is the irradiance at each voxel center on a surface facing normal k.
    E = torch.einsum("kd,dcxyz->kxyzc", cos.to(DEV), m)
    total = torch.zeros_like(alb)
    faces = torch.zeros(sig.shape[:3], device=DEV)
    at, toward = [], []
    for k, n in enumerate(NORMALS.long().tolist()):
        # The face of voxel v with normal n borders voxel v + n, whose probe sees what that face sees.
        exposed = opaque & shift(empty, n)
        total += shift(E[k], n) * exposed[..., None]
        if direct is not None:
            at.append(exposed.nonzero())
            toward.append(torch.tensor(n, device=DEV, dtype=torch.float32).expand(len(at[-1]), 3))
        faces += exposed
    fluence = torch.einsum("d,dcxyz->xyzc", solid.to(DEV), m)
    if direct is not None:
        # All points go in one call, since the PyTorch path's cost is mostly per call, not per ray.
        med = (~opaque & ~empty).nonzero()
        v, nk = torch.cat(at + [med]), torch.cat(toward + [torch.zeros(len(med), 3, device=DEV)])
        D, f = direct(v + 0.5 + (0.5 + 1e-3) * nk, nk), len(v) - len(med)
        total.index_put_((v[:f, 0], v[:f, 1], v[:f, 2]), D[:f], accumulate=True)
        fluence.index_put_((med[:, 0], med[:, 1], med[:, 2]), D[f:], accumulate=True)
    # shortcut: the march's emission is isotropic per voxel, so a voxel glows with the mean over its
    # exposed faces in every direction, while a real surface emits from each face on its own side only.
    # Upgrade to per-face emission if light bleeding around edges and corners matters.
    surface = alb * total / faces.clamp(min=1)[..., None] / math.pi
    # A translucent voxel scatters isotropically. With sigma as total extinction and albedo as
    # single-scattering albedo, a source term of albedo * fluence / 4 pi makes the march's
    # L += T * alpha * emission the exact in-scattering integral over each step.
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
    ap.add_argument("--torch-near", action="store_true",
                    help="trace the near field in plain PyTorch, the reference, instead of the Metal kernel")
    ap.add_argument("--unfused-merge", action="store_true",
                    help="trace with the Metal kernel, but merge in PyTorch, with the raw intervals stored in between")
    args = ap.parse_args()
    cascades.FUSED = not args.torch_trace
    cascades.MERGE_FUSED = not args.unfused_merge
    global NEAR_FUSED
    NEAR_FUSED = not args.torch_near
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
