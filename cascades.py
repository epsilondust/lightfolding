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


# One GPU thread per interval. It marches the interval exactly as march() does, with the same step count,
# sample points and per-channel transmittance, but keeps L and T in registers and writes only the result.
# The PyTorch march writes a full-size temporary for every step of every interval instead.
# trace_merge also folds in the merged level above, as merge() does, so the raw interval is never stored.
TRACE_METAL = """
#include <metal_stdlib>
using namespace metal;

// ip: grid size n, probes per axis X, directions D, steps, probe spacing. fp: interval start t0 and end t1.
// Consecutive threads take consecutive probes of one direction, so the writes are contiguous.
static void march_interval(device const float* sigma, device const float* emission, device const float* dirs,
                           device const int* ip, device const float* fp, uint d, uint p,
                           thread float3& L, thread float3& T) {
    int n = ip[0], X = ip[1], steps = ip[3], s = ip[4];
    float3 o = (float3(int(p) / (X * X), (int(p) / X) % X, int(p) % X) + 0.5f) * float(s);
    float3 dir = float3(dirs[3 * d], dirs[3 * d + 1], dirs[3 * d + 2]);
    float3 a = o + fp[0] * dir;
    float3 seg = (o + fp[1] * dir) - a;
    float dt = length(seg) / float(steps);
    L = float3(0.0f);
    T = float3(1.0f);
    for (int k = 0; k < steps; k++) {
        int3 i = int3(floor(a + ((float(k) + 0.5f) / float(steps)) * seg));
        // Outside the grid is empty, so it changes nothing.
        if (any(i < 0) || any(i >= n)) continue;
        int f = ((i.x * n + i.y) * n + i.z) * 3;
        float3 alpha = 1.0f - exp(-float3(sigma[f], sigma[f + 1], sigma[f + 2]) * dt);
        L += T * alpha * float3(emission[f], emission[f + 1], emission[f + 2]);
        T = T * (1.0f - alpha);
    }
}

static void write6(device float* out, uint d, uint P, uint p, float3 L, float3 T) {
    out[(d * 6 + 0) * P + p] = L.x;
    out[(d * 6 + 1) * P + p] = L.y;
    out[(d * 6 + 2) * P + p] = L.z;
    out[(d * 6 + 3) * P + p] = T.x;
    out[(d * 6 + 4) * P + p] = T.y;
    out[(d * 6 + 5) * P + p] = T.z;
}

kernel void trace(device const float* sigma [[buffer(0)]],
                  device const float* emission [[buffer(1)]],
                  device const float* dirs [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  device const int* ip [[buffer(4)]],
                  device const float* fp [[buffer(5)]],
                  uint gid [[thread_position_in_grid]]) {
    int X = ip[1], D = ip[2];
    uint P = uint(X * X * X);
    if (gid >= uint(D) * P) return;
    uint d = gid / P, p = gid % P;
    float3 L, T;
    march_interval(sigma, emission, dirs, ip, fp, d, p, L, T);
    write6(out, d, P, p, L, T);
}

// Per axis, upsample_trilinear with align_corners=False and scale 2: lower index j reads upper
// indices i0 and i1 with weights 1 - w and w, clamped at the edges as PyTorch does.
static void axis_weights(int3 j, int Xu, thread int3& i0, thread int3& i1, thread float3& w) {
    float3 src = max(0.0f, (float3(j) + 0.5f) * 0.5f - 0.5f);
    i0 = int3(src);
    i1 = i0 + select(int3(0), int3(1), i0 < Xu - 1);
    w = src - float3(i0);
}

kernel void trace_merge(device const float* sigma [[buffer(0)]],
                        device const float* emission [[buffer(1)]],
                        device const float* dirs [[buffer(2)]],
                        device float* out [[buffer(3)]],
                        device const int* ip [[buffer(4)]],
                        device const float* fp [[buffer(5)]],
                        device const float* up [[buffer(6)]],
                        device const float* solid [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    int n = ip[0], X = ip[1], D = ip[2];
    uint P = uint(X * X * X);
    if (gid >= uint(D) * P) return;
    uint d = gid / P, p = gid % P;
    float3 L, T;
    march_interval(sigma, emission, dirs, ip, fp, d, p, L, T);

    // The merged level above has R2 = 2R directions per side, Xu = X / 2 probes per axis, spacing su = 2s.
    int R = int(round(sqrt(float(D)))), R2 = 2 * R, Xu = X / 2, su = 2 * ip[4];
    uint Pu = uint(Xu * Xu * Xu);
    int u = int(d) % R, v = int(d) / R;
    // The 4 child directions (2u + b, 2v + a) of this direction, in merge()'s summing order.
    uint c00 = uint((2 * v) * R2 + 2 * u), c01 = c00 + 1, c10 = c00 + uint(R2), c11 = c10 + 1;
    int3 j = int3(int(p) / (X * X), (int(p) / X) % X, int(p) % X);
    int3 lo, hi;
    float3 w;
    axis_weights(j, Xu, lo, hi, w);
    float num[6] = {0, 0, 0, 0, 0, 0};
    float den = 0.0f;
    for (int corner = 0; corner < 8; corner++) {
        int3 q = int3((corner & 1) ? hi.x : lo.x, (corner & 2) ? hi.y : lo.y, (corner & 4) ? hi.z : lo.z);
        float wt = ((corner & 1) ? w.x : 1.0f - w.x) * ((corner & 2) ? w.y : 1.0f - w.y) * ((corner & 4) ? w.z : 1.0f - w.z);
        // An upper probe whose center voxel is opaque in every channel gets zero weight, as in merge().
        int3 cv = q * su + su / 2;
        int f = ((cv.x * n + cv.y) * n + cv.z) * 3;
        float valid = (sigma[f] < solid[0] || sigma[f + 1] < solid[0] || sigma[f + 2] < solid[0]) ? 1.0f : 0.0f;
        den += wt * valid;
        if (valid == 0.0f) continue;
        uint pu = uint((q.x * Xu + q.y) * Xu + q.z);
        for (int c = 0; c < 6; c++) {
            float m = ((up[(c00 * 6 + c) * Pu + pu] + up[(c01 * 6 + c) * Pu + pu])
                     + (up[(c10 * 6 + c) * Pu + pu] + up[(c11 * 6 + c) * Pu + pu])) * 0.25f;
            num[c] += wt * m;
        }
    }
    float inv = 1.0f / max(den, 1e-6f);
    float3 UL = float3(num[0], num[1], num[2]) * inv, UT = float3(num[3], num[4], num[5]) * inv;
    write6(out, d, P, p, L + T * UL, T * UT);
}
"""
_TRACE_LIB = None
# trace_level uses the Metal kernel on MPS unless this is False. The PyTorch march stays as the reference.
FUSED = True


def trace_level_fused(scene, level):
    """trace_level as one Metal kernel launch: the same (D, 6, X, X, X) result, without the temporaries."""
    args = _metal_args(scene, level)
    _TRACE_LIB.trace(*args, threads=args[3].numel() // 6)
    return args[3]


def _metal_args(scene, level):
    global _TRACE_LIB
    if _TRACE_LIB is None:
        _TRACE_LIB = torch.mps.compile_shader(TRACE_METAL)
    sigma, emission = scene["sigma"].contiguous(), scene["emission"].contiguous()
    n, device = sigma.shape[0], sigma.device
    s, X = 2**level, n >> level
    dirs = directions(RES0 << level, device).contiguous()
    t0, t1 = INTERVAL0 * (2**level - 1), INTERVAL0 * (2 ** (level + 1) - 1)
    # Every interval of a level has the same length, so the step count matches march()'s.
    steps = max(1, math.ceil((t1 - t0) / STEP - 1e-4))
    ip = torch.tensor([n, X, len(dirs), steps, s], dtype=torch.int32, device=device)
    fp = torch.tensor([t0, t1], dtype=torch.float32, device=device)
    out = torch.empty(len(dirs), 6, X, X, X, device=device)
    return sigma, emission, dirs, out, ip, fp


def merged_fused(scene):
    """merge([trace_level(scene, i) ...], scene) as one Metal kernel per level, from the top down.

    Each thread traces its interval and folds in the merged level above, so the raw intervals are never stored.
    The result is the same list of merged levels. Exact cascade only: there is no autograd through it.
    """
    L = levels(scene["sigma"].shape[0])
    merged = [None] * L
    args = _metal_args(scene, L - 1)
    _TRACE_LIB.trace(*args, threads=args[3].numel() // 6)
    merged[-1] = args[3]
    solid = torch.tensor([SOLID], dtype=torch.float32, device=scene["sigma"].device)
    for i in reversed(range(L - 1)):
        args = _metal_args(scene, i)
        _TRACE_LIB.trace_merge(*args, merged[i + 1], solid, threads=args[3].numel() // 6)
        merged[i] = args[3]
    return merged


# exact_merge uses merged_fused on MPS unless this is False. Then it traces (by FUSED) and runs merge().
MERGE_FUSED = True


def exact_merge(scene):
    """The exact cascade's merged levels. Picks the fused trace and merge, or the trace plus merge()."""
    if MERGE_FUSED and FUSED and scene["sigma"].device.type == "mps":
        return merged_fused(scene)
    return merge([trace_level(scene, i) for i in range(levels(scene["sigma"].shape[0]))], scene)


def trace_level(scene, level, fused=None):
    """Trace every interval of a level: (D, 6, X, X, X). fused picks the Metal kernel or the PyTorch march.
    By default it follows FUSED, and the kernel is used only on MPS."""
    if fused is None:
        fused = FUSED and scene["sigma"].device.type == "mps"
    if fused:
        return trace_level_fused(scene, level)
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
        # Summing the 4 slices is about 250 times faster on MPS than .mean((1, 3)) over the two strided axes.
        x = merged[i + 1].reshape(R, 2, R, 2, -1)
        up = (((x[:, 0, :, 0] + x[:, 0, :, 1]) + (x[:, 1, :, 0] + x[:, 1, :, 1])) * 0.25).reshape(R * R, 6, Xu, Xu, Xu)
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
