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
    int perChannel; int pad[3];     // 1 for train_decoder.PerChannel, 0 for the joint Decoder
    float4 sel;                     // x: the selected box's index plus 1, or 0 for none; y: exposure multiplier
};

// The decoder MLP, as in train_decoder.Decoder.decode: 4 levels of 16 features read trilinearly at the point,
// then the normal and the point's offset inside its voxel, through 70 -> 64 -> 64 -> 3 and a softplus.
// Weights are PyTorch's Linear layout, [out][in], at the offsets in u.mlp: weight then bias per layer.
// The MLP's input at a point, all but the normal and the offset: the features of the 4 levels.
void features(thread float* x, float3 p, constant Uniforms& u, array<texture3d<float>, 16> feats, sampler s) {
    // grid_sample with align_corners=False and border padding is the texture's own normalized, clamped lookup.
    float3 uvw = p / u.n;
    for (int i = 0; i < 16; i++) {
        float4 f = feats[i].sample(s, uvw);
        x[4 * i] = f.x; x[4 * i + 1] = f.y; x[4 * i + 2] = f.z; x[4 * i + 3] = f.w;
    }
}

// The MLP's offset-inside-the-voxel input, held constant, as train_decoder.voxel_offset: 0.5 along the face and 0
// along the normal. The true offset jumps at every voxel boundary, which drew a square grid on flat walls.
float3 voxelOffset(float3 nrm) { return 0.5 * (1 - abs(nrm)); }

float3 mlp(thread const float* x, constant Uniforms& u, constant float* w) {
    float h[64], g[64];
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

// The per-channel model's feature textures, as Weights.featureSizes orders them: levels 0 and 1 are shared by
// every channel, two textures each, and levels 2 and 3 have two textures per channel. k picks features 4k to 4k + 3.
uint channelTexture(uint level, uint c, uint k) {
    return level < 2 ? 2 * level + k : (level == 2 ? 4 : 10) + 2 * c + k;
}

// train_decoder.PerChannel.decode, once per color channel with the same weights: 4 levels of 8 features, then the
// normal and the offset inside the voxel, through 38 -> 40 -> 40 -> 1 and a softplus.
float3 decodeChannels(float3 p, float3 nrm, constant Uniforms& u, constant float* w,
                      array<texture3d<float>, 16> feats, sampler s) {
    float3 e;
    for (uint c = 0; c < 3; c++) {
        float x[38], h[40], g[40];
        for (uint l = 0; l < 4; l++) {
            for (uint k = 0; k < 2; k++) {
                float4 f = feats[channelTexture(l, c, k)].sample(s, p / u.n);
                x[8 * l + 4 * k] = f.x; x[8 * l + 4 * k + 1] = f.y; x[8 * l + 4 * k + 2] = f.z; x[8 * l + 4 * k + 3] = f.w;
            }
        }
        float3 fr = voxelOffset(nrm);
        x[32] = nrm.x; x[33] = nrm.y; x[34] = nrm.z; x[35] = fr.x; x[36] = fr.y; x[37] = fr.z;
        for (int o = 0; o < 40; o++) {
            float a = w[u.mlp[1] + o];
            for (int i = 0; i < 38; i++) a += w[u.mlp[0] + o * 38 + i] * x[i];
            h[o] = max(a, 0.0);
        }
        for (int o = 0; o < 40; o++) {
            float a = w[u.mlp[3] + o];
            for (int i = 0; i < 40; i++) a += w[u.mlp[2] + o * 40 + i] * h[i];
            g[o] = max(a, 0.0);
        }
        float a = w[u.mlp[5]];
        for (int i = 0; i < 40; i++) a += w[u.mlp[4] + i] * g[i];
        e[c] = a > 20 ? a : log(1 + exp(a));  // softplus, as torch's threshold of 20
    }
    return u.scale * e;
}

float3 decode(float3 p, float3 nrm, constant Uniforms& u, constant float* w,
              array<texture3d<float>, 16> feats, sampler s) {
    if (u.perChannel) return decodeChannels(p, nrm, u, w, feats, s);
    float x[70];
    features(x, p, u, feats, s);
    x[64] = nrm.x; x[65] = nrm.y; x[66] = nrm.z;
    float3 fr = voxelOffset(nrm);
    x[67] = fr.x; x[68] = fr.y; x[69] = fr.z;
    return mlp(x, u, w);
}


// reference.py's tonemap: exposure, extended Reinhard on the largest channel with white 20, gamma 1/2.2.
float3 tonemap(float3 x) {
    float Y = max(max(x.r, x.g), x.b);
    float Yt = Y * (1 + Y / 400) / (1 + Y);
    return pow(clamp(x * (Yt / max(Y, 1e-12)), 0.0, 1.0), 1 / 2.2);
}

struct VOut { float4 pos [[position]]; float2 uv; };

// The room's grids from its boxes, one thread per voxel, as Scene.voxelize paints them on the CPU: the shell's
// walls, then the floor and the ceiling, or a loaded room's base grid instead, then each box in order. A box with a
// sprite paints the sprite's solid voxels only. It writes the albedo (alpha 1 for solid) and emission textures the
// frame marches through, and, when input is set, the conv net's 9-channel input as [channel][x][y][z]:
// emission / scale, sigma / SOLID, albedo. Emission's alpha holds the index plus 1 of the box that painted the voxel,
// so the frame can tint exactly the selected piece's voxels.
struct GpuBox { float4 lo, hi, albedo, emission; int4 sprite; };
struct StampArgs { uint n, count, writeInput, hasBase; float scale; float4 wall, floor, ceiling; };

kernel void stamp(constant StampArgs& s [[buffer(0)]], constant GpuBox* boxes [[buffer(1)]], device float* input [[buffer(2)]],
                  device const float4* baseEmission [[buffer(3)]], device const float4* baseAlbedo [[buffer(4)]],
                  device const float4* sprites [[buffer(5)]],
                  texture3d<float, access::write> albedo [[texture(0)]], texture3d<float, access::write> emission [[texture(1)]],
                  uint3 g [[thread_position_in_grid]]) {
    uint n = s.n;
    if (any(g >= n)) return;
    float4 a = 0, e = 0;
    if (s.hasBase) {
        uint v = (g.z * n + g.y) * n + g.x;
        a = baseAlbedo[v];
        e = baseEmission[v];
    } else {
        if (g.x == 0 || g.x == n - 1 || g.z == 0 || g.z == n - 1) a = s.wall;
        if (g.y == 0) a = s.floor;
        if (g.y == n - 1) a = s.ceiling;
    }
    float3 p = float3(g);
    for (uint i = 0; i < s.count; i++) {
        GpuBox b = boxes[i];
        if (!(all(p >= b.lo.xyz) && all(p < b.hi.xyz))) continue;
        if (b.sprite.x < 0) { a = b.albedo; e = float4(b.emission.rgb, i + 1); continue; }
        // Sprites are (albedo, emission) pairs per voxel of the box, x fastest.
        uint3 l = uint3(p - b.lo.xyz), size = uint3(b.hi.xyz - b.lo.xyz);
        uint v = uint(b.sprite.x) + (l.z * size.y + l.y) * size.x + l.x;
        if (sprites[2 * v].a > 0) { a = sprites[2 * v]; e = float4(sprites[2 * v + 1].rgb, i + 1); }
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

// Meshes. A first pass rasterizes them into a G-buffer: the point and whether it is diffuse (1) or emissive (2),
// the normal and the piece the mesh belongs to, and the albedo or emitted color. A fullscreen pass then lights
// each pixel with the decoder, so the decoder runs once per pixel, whatever the overdraw.
struct MeshVertex { packed_float3 pos; packed_float3 nrm; packed_float2 uv; };
struct DrawArgs { float4 color, emit, offset; int textured, cutout, piece, pad; };
struct GOut { float4 pos [[position]]; float3 world; float3 nrm; float2 uv; };
struct GBuf { float4 pos [[color(0)]]; float4 nrm [[color(1)]]; float4 albedo [[color(2)]]; };

// The same pinhole as the ray march's, so picking and both renderers agree. Depth runs from 0.05 to 1000 voxels.
vertex GOut meshVertex(uint vid [[vertex_id]], device const MeshVertex* v [[buffer(0)]], constant Uniforms& u [[buffer(1)]],
                       constant DrawArgs& d [[buffer(2)]]) {
    MeshVertex m = v[vid];
    float3 p = float3(m.pos) + d.offset.xyz;
    float3 q = p - u.eye;
    float z = dot(q, u.forward), near = 0.05, far = 1000;
    GOut o;
    o.pos = float4(dot(q, u.right) / (u.tanHalfFov * u.aspect), dot(q, u.up) / u.tanHalfFov, far * (z - near) / (far - near), z);
    o.world = p;
    o.nrm = float3(m.nrm);
    o.uv = float2(m.uv);
    return o;
}

fragment GBuf meshGBuffer(GOut in [[stage_in]], constant Uniforms& u [[buffer(1)]], constant DrawArgs& d [[buffer(2)]],
                          texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float4 c = d.textured ? tex.sample(s, in.uv) : float4(d.color.rgb, 1);
    if (d.cutout && c.a < 0.5) discard_fragment();  // leaves cut out by their texture's alpha
    float3 n = normalize(in.nrm);
    if (dot(n, u.eye - in.world) < 0) n = -n;  // the downloaded meshes are open, so either side can face the camera
    GBuf g;
    g.pos = float4(in.world, d.emit.a > 0 ? 2 : 1);
    g.nrm = float4(n, d.piece);
    g.albedo = float4(d.emit.a > 0 ? d.emit.rgb : c.rgb, 1);
    return g;
}

// The decoder for every mesh pixel, on the matrix units. One SIMD group lights an 8 x 4 tile of pixels.
//
// The model only knows the six axis normals. A mesh's normal points anywhere, so a pixel's irradiance blends the
// decoder at the axis normals on its side, weighted by the normal's squared components, as an ambient cube does.
// The weights sum to 1, and an axis-aligned face needs one evaluation. Each evaluation is one row of the MLP's input.
// The tile's rows are packed together and pushed through the three layers 8 rows at a time, as 8 x 8 matrix multiplies.
//
// What limits speed is how many SIMD groups fit on a GPU core at once, and threadgroup memory decides that.
// So the activations and weights are half precision, which halves that memory, and the sums stay in float.
// Batching more rows per weight load needed more memory and ran slower.
//
// The weights come from Renderer.packMLP: each layer transposed to [in][out] and zero padded to multiples of 8,
// as half. The biases are float, each repeated over 8 rows, so a bias tile loads as the sum's starting value.
constant uint W1 = 0, W2 = W1 + 72 * 64, W3 = W2 + 64 * 64;
constant uint B1 = 0, B2 = B1 + 8 * 64, B3 = B2 + 8 * 64;

// One 8 x 8 output tile of in * W + B, at column j, with in [8][K] in threadgroup memory, into T as float.
void tile(threadgroup const half* in, uint K, device const half* W, device const float* B, uint N, uint j,
          threadgroup float* T) {
    simdgroup_half8x8 a, w;
    simdgroup_float8x8 acc;
    simdgroup_load(acc, B + j, N);
    for (uint k = 0; k < K; k += 8) {
        simdgroup_load(a, in + k, K);
        simdgroup_load(w, W + k * N + j, N);
        simdgroup_multiply_accumulate(acc, a, w, acc);
    }
    simdgroup_store(acc, T, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// A hidden layer: relu(in * W + B) into out [8][N] as half.
void hidden(threadgroup const half* in, uint K, device const half* W, device const float* B, uint N,
            threadgroup half* out, threadgroup float* T, ushort lane) {
    for (uint j = 0; j < N; j += 8) {
        tile(in, K, W, B, N, j, T);
        for (uint i = lane; i < 64; i += 32) out[(i / 8) * N + j + i % 8] = half(max(T[i], 0.0f));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void decodePixels(constant Uniforms& u [[buffer(0)]], device const half* W [[buffer(1)]],
                         device const float* B [[buffer(2)]],
                         texture2d<float> gpos [[texture(0)]], texture2d<float> gnrm [[texture(1)]],
                         array<texture3d<float>, 16> feats [[texture(2)]], texture2d<float, access::write> irradiance [[texture(18)]],
                         uint2 tileId [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    threadgroup half X[8 * 72], H[8 * 64];  // layer 2 writes back into X
    threadgroup float T[64];
    uint2 px = tileId * uint2(8, 4) + uint2(lane % 8, lane / 8);
    bool inside = px.x < irradiance.get_width() && px.y < irradiance.get_height();
    float4 P = inside ? gpos.read(px) : 0, N = inside ? gnrm.read(px) : 0;
    bool diffuse = inside && P.w == 1;
    // A mesh lies inside the shell voxels voxelize.py made from it, so the point moves half a voxel off the
    // surface, toward the air, where the model was trained.
    float3 p = P.xyz + 0.5 * N.xyz;
    uint count = 0;
    for (int i = 0; i < 3 && diffuse; i++) count += N[i] * N[i] >= 1e-3;
    uint first = simd_prefix_exclusive_sum(count), total = simd_sum(count);
    float3 E = 0;
    for (uint base = 0; base < total; base += 8) {
        for (uint i = lane; i < 8 * 72; i += 32) X[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each pixel writes its own rows that fall in this block: the features, the axis normal, then the offset
        // inside the voxel, as train_decoder.Decoder.decode orders them.
        uint r = first;
        for (int i = 0; i < 3 && diffuse; i++) {
            if (N[i] * N[i] < 1e-3) continue;
            if (r >= base && r < base + 8) {
                threadgroup half* x = X + (r - base) * 72;
                // grid_sample with align_corners=False and border padding is the texture's normalized, clamped lookup.
                for (int f = 0; f < 16; f++) {
                    half4 v = half4(feats[f].sample(s, p / u.n));
                    x[4 * f] = v.x; x[4 * f + 1] = v.y; x[4 * f + 2] = v.z; x[4 * f + 3] = v.w;
                }
                x[64 + i] = sign(N[i]);
                x[67] = x[68] = x[69] = 0.5;  // voxelOffset of the axis normal
                x[67 + i] = 0;
            }
            r++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hidden(X, 72, W + W1, B + B1, 64, H, T, lane);
        hidden(H, 64, W + W2, B + B2, 64, X, T, lane);
        tile(X, 64, W + W3, B + B3, 8, 0, T);
        // softplus, as torch's threshold of 20, back to the room's scale, weighted for the blend
        r = first;
        for (int i = 0; i < 3 && diffuse; i++) {
            float k = N[i] * N[i];
            if (k < 1e-3) continue;
            if (r >= base && r < base + 8) {
                float3 a = float3(T[(r - base) * 8], T[(r - base) * 8 + 1], T[(r - base) * 8 + 2]);
                E += u.scale * select(log(1 + exp(a)), a, a > 20) * k;
            }
            r++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (inside) irradiance.write(float4(E, 1), px);
}

// decodePixels for the per-channel model. Each pixel's rows are its axis normals times the three color channels,
// so a pixel needs three times the rows, each through a smaller MLP: 38 inputs padded to 40, 40 hidden, 1 output
// padded to 8. A row reads the shared features of levels 0 and 1 and its own channel's features of levels 2 and 3.
constant uint V1 = 0, V2 = V1 + 40 * 40, V3 = V2 + 40 * 40;
constant uint C1 = 0, C2 = C1 + 8 * 40, C3 = C2 + 8 * 40;

kernel void decodePixelsPerChannel(constant Uniforms& u [[buffer(0)]], device const half* W [[buffer(1)]],
                                   device const float* B [[buffer(2)]],
                                   texture2d<float> gpos [[texture(0)]], texture2d<float> gnrm [[texture(1)]],
                                   array<texture3d<float>, 16> feats [[texture(2)]], texture2d<float, access::write> irradiance [[texture(18)]],
                                   uint2 tileId [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    threadgroup half X[8 * 40], H[8 * 40];  // layer 2 writes back into X
    threadgroup float T[64];
    uint2 px = tileId * uint2(8, 4) + uint2(lane % 8, lane / 8);
    bool inside = px.x < irradiance.get_width() && px.y < irradiance.get_height();
    float4 P = inside ? gpos.read(px) : 0, N = inside ? gnrm.read(px) : 0;
    bool diffuse = inside && P.w == 1;
    float3 p = P.xyz + 0.5 * N.xyz;  // half a voxel toward the air, as in decodePixels
    uint count = 0;
    for (int i = 0; i < 3 && diffuse; i++) count += N[i] * N[i] >= 1e-3 ? 3 : 0;
    uint first = simd_prefix_exclusive_sum(count), total = simd_sum(count);
    float3 E = 0;
    for (uint base = 0; base < total; base += 8) {
        for (uint i = lane; i < 8 * 40; i += 32) X[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each pixel writes its rows that fall in this block, in PerChannel.decode's order: the 4 levels' features,
        // the axis normal, then the offset inside the voxel.
        uint r = first;
        for (int i = 0; i < 3 && diffuse; i++) {
            if (N[i] * N[i] < 1e-3) continue;
            for (uint c = 0; c < 3; c++, r++) {
                if (r < base || r >= base + 8) continue;
                threadgroup half* x = X + (r - base) * 40;
                for (uint l = 0; l < 4; l++) {
                    for (uint k = 0; k < 2; k++) {
                        half4 v = half4(feats[channelTexture(l, c, k)].sample(s, p / u.n));
                        x[8 * l + 4 * k] = v.x; x[8 * l + 4 * k + 1] = v.y; x[8 * l + 4 * k + 2] = v.z; x[8 * l + 4 * k + 3] = v.w;
                    }
                }
                x[32 + i] = sign(N[i]);
                x[35] = x[36] = x[37] = 0.5;  // voxelOffset of the axis normal
                x[35 + i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hidden(X, 40, W + V1, B + C1, 40, H, T, lane);
        hidden(H, 40, W + V2, B + C2, 40, X, T, lane);
        tile(X, 40, W + V3, B + C3, 8, 0, T);
        // softplus, as torch's threshold of 20, back to the room's scale, weighted for the blend
        r = first;
        for (int i = 0; i < 3 && diffuse; i++) {
            float k = N[i] * N[i];
            if (k < 1e-3) continue;
            for (uint c = 0; c < 3; c++, r++) {
                if (r < base || r >= base + 8) continue;
                float a = T[(r - base) * 8];
                E[c] += u.scale * (a > 20 ? a : log(1 + exp(a))) * k;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (inside) irradiance.write(float4(E, 1), px);
}

fragment float4 shadeMesh(VOut in [[stage_in]], constant Uniforms& u [[buffer(0)]],
                          texture2d<float> gpos [[texture(0)]], texture2d<float> gnrm [[texture(1)]],
                          texture2d<float> galbedo [[texture(18)]], texture2d<float> irradiance [[texture(19)]]) {
    uint2 px = uint2(in.pos.xy);
    float4 P = gpos.read(px), N = gnrm.read(px);
    float3 a = galbedo.read(px).rgb;
    bool diffuse = P.w == 1;
    // decodePixels lit the point half a voxel off the surface. See there.
    if (u.mode == 1) return float4(P.xyz + 0.5 * N.xyz, diffuse ? 1 : -1);
    if (u.mode == 3) return float4(N.xyz, 0);
    float3 E = diffuse && u.lit ? irradiance.read(px).rgb : 0;
    if (u.mode == 2) return float4(E, 1);
    if (P.w == 0) return float4(0.02, 0.02, 0.025, 1);
    if (P.w == 2) return float4(pow(a / max(max(a.r, a.g), max(a.b, 1e-6)), 1 / 2.2), 1);  // lights at full brightness
    // The selected piece gets a red tint, so it's clear what a drag will move.
    float3 tint = u.sel.x > 0 && N.w == u.sel.x ? float3(1.5, 0.45, 0.4) : 1;
    if (u.lit) return float4(tonemap(tint * a * E / M_PI_F * u.sel.y / (u.scale * 0.15)), 1);
    float3 c = a * (0.45 + 0.55 * max(dot(N.xyz, normalize(float3(0.4, 0.8, -0.3))), 0.0));  // flat, before any weights
    return float4(pow(clamp(tint * c, 0.0, 1.0), 1 / 2.2), 1);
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

fragment float4 shade(VOut in [[stage_in]], constant Uniforms& u [[buffer(0)]], constant float* w [[buffer(1)]],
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
    // The selected box gets a red tint, so it's clear what a drag will move. The stamp marked its voxels.
    float3 tint = u.sel.x > 0 && emission.read(uint3(h.voxel)).a == u.sel.x ? float3(1.5, 0.45, 0.4) : 1;
    float3 c;
    if (diffuse && u.lit) return float4(tonemap(tint * a * E / M_PI_F * u.sel.y / (u.scale * 0.15)), 1);
    if (!diffuse) c = e / max(max(e.r, e.g), e.b);  // lights show their color at full brightness
    else c = a * (0.45 + 0.55 * max(dot(h.normal, normalize(float3(0.4, 0.8, -0.3))), 0.0));  // flat, before any weights
    return float4(pow(clamp(tint * c, 0.0, 1.0), 1 / 2.2), 1);
}
"""
