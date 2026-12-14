/// Metal source, compiled when the app starts, so the package needs no resource bundle.
let shaderSource = """
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float3 eye; float n;
    float3 forward; float tanHalfFov;
    float3 right; float aspect;
    float3 up; float scale;    // scale: the room's largest emission, which the model's output is relative to
    int mode; int lit; int mlp[6];  // mode 0 shades, 1 writes hit points, 2 writes irradiance; lit: features loaded
    float4 selLo, selHi;            // the selected box, in voxels, highlighted on screen
};

// The decoder MLP, as in train_decoder.Decoder.decode: 4 levels of 16 features read trilinearly at the point,
// then the normal and the point's offset inside its voxel, through 70 -> 64 -> 64 -> 3 and a softplus.
// Weights are PyTorch's Linear layout, [out][in], at the offsets in u.mlp: weight then bias per layer.
float3 decode(float3 p, float3 nrm, constant Uniforms& u, device const float* w,
              array<texture3d<float>, 16> feats, sampler s) {
    float x[70], h[64], g[64];
    // grid_sample with align_corners=False and border padding is the texture's own normalized, clamped lookup.
    float3 uvw = p / u.n;
    for (int i = 0; i < 16; i++) {
        float4 f = feats[i].sample(s, uvw);
        x[4 * i] = f.x; x[4 * i + 1] = f.y; x[4 * i + 2] = f.z; x[4 * i + 3] = f.w;
    }
    float3 fr = p - floor(p);
    x[64] = nrm.x; x[65] = nrm.y; x[66] = nrm.z; x[67] = fr.x; x[68] = fr.y; x[69] = fr.z;
    for (int o = 0; o < 64; o++) {
        float a = w[u.mlp[1] + o];
        for (int i = 0; i < 70; i++) a += w[u.mlp[0] + o * 70 + i] * x[i];
        h[o] = max(a, 0.0);
    }
    for (int o = 0; o < 64; o++) {
        float a = w[u.mlp[3] + o];
        for (int i = 0; i < 64; i++) a += w[u.mlp[2] + o * 64 + i] * h[i];
        g[o] = max(a, 0.0);
    }
    float3 e;
    for (int o = 0; o < 3; o++) {
        float a = w[u.mlp[5] + o];
        for (int i = 0; i < 64; i++) a += w[u.mlp[4] + o * 64 + i] * g[i];
        e[o] = a > 20 ? a : log(1 + exp(a));  // softplus, as torch's threshold of 20
    }
    return u.scale * e;
}

// reference.py's tonemap: exposure, extended Reinhard on the largest channel with white 20, gamma 1/2.2.
float3 tonemap(float3 x) {
    float Y = max(max(x.r, x.g), x.b);
    float Yt = Y * (1 + Y / 400) / (1 + Y);
    return pow(clamp(x * (Yt / max(Y, 1e-12)), 0.0, 1.0), 1 / 2.2);
}

struct VOut { float4 pos [[position]]; float2 uv; };

// The room's grids from its boxes, one thread per voxel, as Scene.voxelize paints them on the CPU: the shell's
// walls, then the floor and the ceiling, then each box in order. It writes the albedo (alpha 1 for solid) and
// emission textures the frame marches through, and, when input is set, the conv net's 9-channel input as
// [channel][x][y][z]: emission / scale, sigma / SOLID, albedo.
struct GpuBox { float4 lo, hi, albedo, emission; };
struct StampArgs { uint n, count, writeInput; float scale; float4 wall, floor, ceiling; };

kernel void stamp(constant StampArgs& s [[buffer(0)]], constant GpuBox* boxes [[buffer(1)]], device float* input [[buffer(2)]],
                  texture3d<float, access::write> albedo [[texture(0)]], texture3d<float, access::write> emission [[texture(1)]],
                  uint3 g [[thread_position_in_grid]]) {
    uint n = s.n;
    if (any(g >= n)) return;
    float4 a = 0, e = 0;
    if (g.x == 0 || g.x == n - 1 || g.z == 0 || g.z == n - 1) a = s.wall;
    if (g.y == 0) a = s.floor;
    if (g.y == n - 1) a = s.ceiling;
    float3 p = float3(g);
    for (uint i = 0; i < s.count; i++) {
        if (all(p >= boxes[i].lo.xyz) && all(p < boxes[i].hi.xyz)) { a = boxes[i].albedo; e = boxes[i].emission; }
    }
    albedo.write(a, g);
    emission.write(e, g);
    if (s.writeInput) {
        uint m = n * n * n, v = (g.x * n + g.y) * n + g.z;
        float3 es = e.rgb / s.scale;
        input[v] = es.r; input[m + v] = es.g; input[2 * m + v] = es.b;
        input[3 * m + v] = a.a; input[4 * m + v] = a.a; input[5 * m + v] = a.a;
        input[6 * m + v] = a.r; input[7 * m + v] = a.g; input[8 * m + v] = a.b;
    }
}

// One triangle that covers the screen.
vertex VOut fullscreen(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o;
    o.pos = float4(p * 2 - 1, 0, 1);
    o.uv = p * 2 - 1;
    return o;
}

struct Hit { bool ok; int3 voxel; float3 normal; float3 pos; };

// Amanatides-Woo through the grid, as in reference.py's first_hit. A ray that starts outside the room
// passes through solid voxels until it first reaches air, so the camera sees in through the walls facing it.
Hit march(float3 o, float3 d, float n, texture3d<float> albedo) {
    Hit h; h.ok = false;
    float3 inv = 1.0 / d;
    float3 t0 = (0 - o) * inv, t1 = (n - o) * inv;
    float tin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    float tout = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (tin > tout || tout < 0) return h;
    bool inside = tin <= 0;
    float t = max(tin, 0.0);
    float3 p = o + d * (t + 1e-4);
    int3 v = clamp(int3(floor(p)), int3(0), int3(int(n) - 1));
    int3 step = int3(sign(d));
    float3 next = (float3(v) + max(float3(step), 0.0) - o) * inv;
    float3 delta = abs(inv);
    float3 normal = 0;
    // The entry face's normal, for a hit on the first voxel.
    if (t == t0.x || t == t1.x) normal = float3(-step.x, 0, 0);
    else if (t == t0.y || t == t1.y) normal = float3(0, -step.y, 0);
    else normal = float3(0, 0, -step.z);
    for (int i = 0; i < 3 * int(n); i++) {
        bool solid = albedo.read(uint3(v)).a > 0.5;
        if (solid && inside) { h.ok = true; h.voxel = v; h.normal = normal; h.pos = o + d * t; return h; }
        inside = inside || !solid;
        if (next.x < next.y && next.x < next.z) { t = next.x; next.x += delta.x; v.x += step.x; normal = float3(-step.x, 0, 0); }
        else if (next.y < next.z) { t = next.y; next.y += delta.y; v.y += step.y; normal = float3(0, -step.y, 0); }
        else { t = next.z; next.z += delta.z; v.z += step.z; normal = float3(0, 0, -step.z); }
        if (any(v < 0) || any(v >= int(n))) return h;
    }
    return h;
}

fragment float4 shade(VOut in [[stage_in]], constant Uniforms& u [[buffer(0)]], device const float* w [[buffer(1)]],
                      texture3d<float> albedo [[texture(0)]], texture3d<float> emission [[texture(1)]],
                      array<texture3d<float>, 16> feats [[texture(2)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float3 d = normalize(u.forward + in.uv.x * u.tanHalfFov * u.aspect * u.right + in.uv.y * u.tanHalfFov * u.up);
    Hit h = march(u.eye, d, u.n, albedo);
    float3 e = h.ok ? emission.read(uint3(h.voxel)).rgb : 0;
    bool diffuse = h.ok && all(e == 0);
    // The point sits exactly on the face, as training's points do, so its offset along the normal is 0.
    float3 p = h.pos;
    if (h.normal.x != 0) p.x = round(p.x); else if (h.normal.y != 0) p.y = round(p.y); else p.z = round(p.z);
    if (u.mode == 1) {
        // The hit point and the index of its normal in reference.NORMALS: +x, -x, +y, -y, +z, -z. -1 if not diffuse.
        float k = h.normal.x != 0 ? (h.normal.x > 0 ? 0 : 1) : h.normal.y != 0 ? (h.normal.y > 0 ? 2 : 3) : (h.normal.z > 0 ? 4 : 5);
        return float4(p, diffuse ? k : -1);
    }
    float3 E = diffuse && u.lit ? decode(p, h.normal, u, w, feats, s) : 0;
    if (u.mode == 2) return float4(E, 1);
    if (!h.ok) return float4(0.02, 0.02, 0.025, 1);
    float3 a = albedo.read(uint3(h.voxel)).rgb;
    // The selected box gets a red tint, so it's clear what a drag will move.
    float3 tint = all(float3(h.voxel) >= u.selLo.xyz) && all(float3(h.voxel) < u.selHi.xyz) ? float3(1.5, 0.45, 0.4) : 1;
    float3 c;
    if (diffuse && u.lit) return float4(tonemap(tint * a * E / M_PI_F / (u.scale * 0.15)), 1);
    if (!diffuse) c = e / max(max(e.r, e.g), e.b);  // lights show their color at full brightness
    else c = a * (0.45 + 0.55 * max(dot(h.normal, normalize(float3(0.4, 0.8, -0.3))), 0.0));  // flat, before any weights
    return float4(pow(clamp(tint * c, 0.0, 1.0), 1 / 2.2), 1);
}
"""
