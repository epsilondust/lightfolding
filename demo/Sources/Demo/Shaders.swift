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
    int perChannel;                 // 1 for train_decoder.PerChannel, 0 for the joint Decoder
    int far;                        // 1 for a model trained with --target far: it gives two fields, see composeFar;
                                    // 2 for --target indirect, which gives F alone
    int inputs;                     // the MLP's inputs: 70 or 38 with the offset inputs, 67 or 35 without
    int rays;                       // near-field rays per pixel, for a far-field model
    int directRays;                 // shadow rays per pixel to the small lights, for a far-field model
    int faces;                      // the small lights' faces in the faces buffer
    int seed;
    int contact;                    // 1 to darken a full model's irradiance by its contact rays' visibility, the trial
    int fine;                       // fine voxels per voxel in the rays' fine grid, or 0 to use the room's own
    int history;                    // frames the traced parts average over, or 0 to drop the history, see traceNear
    int sunHits;                    // 1 to add the sun's bounce to near-field hits, 0 for a model that learned it
    int lights;                     // the lights in the lights buffer, for an indirect model's directLights
    float4 sel;                     // x: the selected box's index plus 1, or 0 for none; y: exposure multiplier;
                                    // z and w: 1 to show the direct and the indirect light, 0 to leave it out
    // The last frame's camera, for finding where a point was on screen: eye, then forward with tanHalfFov in w,
    // right with aspect in w, and up.
    float4 prevEye, prevForward, prevRight, prevUp;
    // The space the pieces moved through since the last frame, low and high corners in voxels, with moveLo.w 1
    // when one moved. Then the small lights' center, with their radius in w, or -1 without small lights.
    float4 moveLo, moveHi, light;
    // The sun, for a far-field model on the fine grid: the direction toward it, with w 1 when it shines, then its
    // irradiance on a surface facing it, in rgb, with the cosine of the sun's angular radius in w.
    float4 sun, sunE;
    // The sun's shadow map's sphere: the room's center and the radius that holds it, see sunMapAt.
    float4 shadow;
    // The room's inside, low and high corners in voxels. Only points in it get the sun, not the ground outside.
    float4 roomLo, roomHi;
};

// The decoder MLP, as in train_decoder.Decoder.decode: 4 levels of 16 features read trilinearly at the point,
// then the normal, and the offset inside the voxel for older checkpoints, through 64 -> 64 and a softplus.
// It gives 3 outputs, or 6 for a far-field model. Weights are PyTorch's Linear layout, [out][in], at the offsets
// in u.mlp: weight then bias per layer.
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
// Models trained since have no such input; their first layer reads only u.inputs entries.
float3 voxelOffset(float3 nrm) { return 0.5 * (1 - abs(nrm)); }

float softplus(float a) { return a > 20 ? a : log(1 + exp(a)); }  // as torch's, with its threshold of 20

// One row of either model's MLP: inputs -> H -> H -> outputs, each output through a softplus and times the scale.
void mlpRow(thread const float* x, int H, int outputs, constant Uniforms& u, constant float* w, thread float* out) {
    float h[64], g[64];
    for (int o = 0; o < H; o++) {
        float a = w[u.mlp[1] + o];
        for (int i = 0; i < u.inputs; i++) a += w[u.mlp[0] + o * u.inputs + i] * x[i];
        h[o] = max(a, 0.0);
    }
    for (int o = 0; o < H; o++) {
        float a = w[u.mlp[3] + o];
        for (int i = 0; i < H; i++) a += w[u.mlp[2] + o * H + i] * h[i];
        g[o] = max(a, 0.0);
    }
    for (int o = 0; o < outputs; o++) {
        float a = w[u.mlp[5] + o];
        for (int i = 0; i < H; i++) a += w[u.mlp[4] + o * H + i] * g[i];
        out[o] = u.scale * softplus(a);
    }
}

// The per-channel model's feature textures, as Weights.featureSizes orders them: levels 0 and 1 are shared by
// every channel, two textures each, and levels 2 and 3 have two textures per channel. k picks features 4k to 4k + 3.
uint channelTexture(uint level, uint c, uint k) {
    return level < 2 ? 2 * level + k : (level == 2 ? 4 : 10) + 2 * c + k;
}

// Either model at one point: out[0..2] is the irradiance, or for a far-field model the field F, and out[3..5]
// is a far-field model's field B. The per-channel model (train_decoder.PerChannel.decode) runs once per color
// channel with the same weights: 4 levels of 8 features, then the normal and, for older checkpoints, the offset.
void decode(float3 p, float3 nrm, constant Uniforms& u, constant float* w, array<texture3d<float>, 16> feats,
            sampler s, thread float* out) {
    if (u.perChannel) {
        for (uint c = 0; c < 3; c++) {
            float x[38], o2[2];
            for (uint l = 0; l < 4; l++) {
                for (uint k = 0; k < 2; k++) {
                    float4 f = feats[channelTexture(l, c, k)].sample(s, p / u.n);
                    x[8 * l + 4 * k] = f.x; x[8 * l + 4 * k + 1] = f.y; x[8 * l + 4 * k + 2] = f.z; x[8 * l + 4 * k + 3] = f.w;
                }
            }
            float3 fr = voxelOffset(nrm);
            x[32] = nrm.x; x[33] = nrm.y; x[34] = nrm.z; x[35] = fr.x; x[36] = fr.y; x[37] = fr.z;
            mlpRow(x, 40, u.far == 1 ? 2 : 1, u, w, o2);
            out[c] = o2[0];
            out[3 + c] = u.far == 1 ? o2[1] : 0;
        }
        return;
    }
    float x[70];
    features(x, p, u, feats, s);
    x[64] = nrm.x; x[65] = nrm.y; x[66] = nrm.z;
    float3 fr = voxelOffset(nrm);
    x[67] = fr.x; x[68] = fr.y; x[69] = fr.z;
    mlpRow(x, 64, u.far == 1 ? 6 : 3, u, w, out);
    if (u.far != 1) out[3] = out[4] = out[5] = 0;
}

// ---- The traced parts of a far-field model's lighting, as train_decoder.compose sums them ----
// The model learns only the smooth parts. The app traces, from each point, what the model's features would blur:
// which near-field rays are blocked, what those rays hit that glows, and the small lights' direct light.

// PCG hash, as reference.NEAR_METAL draws its rays.
float rand01(thread uint& s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return float((w >> 22u) ^ w) * 2.3283064e-10f;
}

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

bool solidAt(int3 v, texture3d<float> albedo, int n) {
    return all(v >= 0) && all(v < n) && albedo.read(uint3(v)).a > 0.5;
}

// A mesh lies inside the shell voxels voxelized from it, up to a voxel deep, while training's points sit on voxel
// faces, and a ray that starts inside a solid voxel is blocked by its neighbors. So the point moves along its
// normal's main axis onto the face between the last solid voxel and the first empty one above it. axis gets
// that face's normal.
// Only the voxels of the mesh's own piece count as solid, or of the base for a mesh that is no piece: the
// emission grid's w holds each voxel's piece. Otherwise a floor point beside a table leg climbs into the leg's
// voxels and reads the model at the table's height. That drew the leg's voxel as a box on the floor wherever the
// mesh doesn't cover its voxels, as when a piece is dragged by part of a voxel.
bool ownSolidAt(int3 v, texture3d<float> albedo, texture3d<float> emission, int n, int piece) {
    return solidAt(v, albedo, n) && int(round(emission.read(uint3(v)).w)) == piece;
}

float3 snapToFace(float3 p, float3 nrm, texture3d<float> albedo, texture3d<float> emission, int piece, int n,
                  thread float3& axis) {
    float3 m = abs(nrm);
    int a = m.x >= m.y && m.x >= m.z ? 0 : (m.y >= m.z ? 1 : 2);
    axis = 0;
    axis[a] = nrm[a] >= 0 ? 1 : -1;
    float3 q = p;
    for (int i = 0; i < 3 && ownSolidAt(int3(floor(q)), albedo, emission, n, piece); i++) q += axis;
    // The point drops onto its own solid voxels, but onto no face more than a voxel below the mesh, p - 0.5 nrm.
    // A piece's voxel replaces the base voxel it sits on, so a rug point under a table leg's voxel found no floor
    // of its own there and dropped a whole voxel too far. The model read a voxel lower, which drew the leg's
    // voxel as a bright square on the rug.
    float mesh = p[a] - 0.5 * nrm[a];
    for (int i = 0; i < 2 && !ownSolidAt(int3(floor(q - axis)), albedo, emission, n, piece); i++) {
        float face = axis[a] > 0 ? floor(q[a] - axis[a]) : floor(q[a] - axis[a]) + 1;
        if ((mesh - face) * axis[a] > 1) break;
        q -= axis;
    }
    q[a] = axis[a] > 0 ? floor(q[a]) : floor(q[a]) + 1;
    return q;
}

// reference.NearField's rays on the room's own grid: K stratified cosine rays from o out to INTERVAL0 = 4 voxels.
// Returns the irradiance from the hits' own emission in xyz, small lights left out, since they come in by
// directLight, and the share of rays that got out in w.
float4 nearField(float3 o, float3 nr, int K, thread uint& st, texture3d<float> albedo, texture3d<float> emission,
                 texture3d<float> small, int n) {
    float3 a = o + 1e-3 * nr;
    float3 t = normalize(cross(nr, abs(nr.x) < 0.9 ? float3(1, 0, 0) : float3(0, 1, 0)));
    float3 b = cross(nr, t);
    int s = int(sqrt(float(K)) + 0.5);
    float turn = rand01(st), escaped = 0;
    float3 emit = 0;
    for (int j = 0; j < K; j++) {
        float u1 = (float(j / s) + rand01(st)) / float(s);
        float phi = 2 * M_PI_F * ((float(j % s) + rand01(st)) / float(s) + turn);
        float r = sqrt(u1);
        float3 d = r * cos(phi) * t + r * sin(phi) * b + sqrt(max(1 - u1, 0.0)) * nr;
        // Amanatides-Woo, as reference.first_hit: it steps into the next voxel first, which skips the start voxel.
        int3 i = int3(floor(a)), step = int3(sign(d)), hit = int3(-1);
        step = select(step, int3(1), step == 0);
        float3 tmax = (float3(i) + float3(step > 0) - a) / d, tdelta = 1 / abs(d);
        for (int q = 0; q < 15; q++) {
            int ax = (tmax.x <= tmax.y && tmax.x <= tmax.z) ? 0 : (tmax.y <= tmax.z ? 1 : 2);
            float tt = tmax[ax];
            i[ax] += step[ax];
            tmax[ax] += tdelta[ax];
            if (tt >= 4.0 || any(i < 0) || any(i >= n)) break;
            if (albedo.read(uint3(i)).a > 0.5) { hit = i; break; }
        }
        if (hit.x < 0) escaped += 1;
        else if (small.read(uint3(hit)).r < 0.1) emit += emission.read(uint3(hit)).rgb;
    }
    return float4(emit * M_PI_F / float(K), escaped / float(K));
}

// The fine grid keeps 2 x 2 x 2 fine voxels per byte, one bit each, so the rays read 16 MB instead of 128 MB at 512^3.
uint fineBit(int3 i) { return uint((i.x & 1) | (i.y & 1) << 1 | (i.z & 1) << 2); }
bool fineAt(texture3d<uint> fine, int3 i) { return (fine.read(uint3(i >> 1)).r >> fineBit(i)) & 1; }

// The fine voxel where a ray from a along d leaves the block of B fine voxels at c, on the block's far face.
// fineHit jumps there when the block is empty.
int3 leaveBlock(int3 c, int B, float3 a, float3 d, float3 inv, float3 out, int3 step) {
    float3 tc = (float3(c * B) + out * float(B) - a) * inv;
    int cx = (tc.x <= tc.y && tc.x <= tc.z) ? 0 : (tc.y <= tc.z ? 1 : 2);
    int3 i = clamp(int3(floor(a + d * tc[cx])), c * B, c * B + B - 1);
    i[cx] = c[cx] * B + (step[cx] > 0 ? B - 1 : 0);
    return i;
}

// first_hit on the fine occupancy grid: the first opaque fine voxel along a ray from a out to len, both in fine
// voxel units, or x = -1 when the ray gets out. As in first_hit, the start voxel is not tested: each step enters
// a voxel, then tests it. mask marks the blocks of 4 fine voxels that hold anything, and coarse the blocks of 16.
// A ray crosses an empty block in one step instead of walking its fine voxels. The coarse level pays on the long
// shadow rays to the lights, which cross the room's open air.
// A ray that starts inside solid fine voxels passes through up to 3 of them and counts only what it hits after
// open air. At a seam between two parts of one piece, like a table's frame and its top, the start 1.5 fine voxels
// out can still land inside the other part. Its rays then hit at once, which drew dark dots along the seam. A ray
// still in solid after 3 is deep inside, like the ground outside the room, and stops there as before.
int3 fineHit(float3 a, float3 d, float len, texture3d<uint> fine, texture3d<uint> mask, texture3d<uint> coarse) {
    int nf = 2 * int(fine.get_width());
    int B = nf / int(mask.get_width()), C = nf / int(coarse.get_width());  // fine voxels per block, each way
    d = select(d, float3(1e-7), abs(d) < 1e-7);  // no zero components, so the slab times stay finite
    int3 i = int3(floor(a)), step = int3(sign(d));
    float3 inv = 1 / d, out = float3(step > 0);
    bool inside = all(i >= 0) && all(i < nf) && fineAt(fine, i);
    for (int q = 0; q < 3 * int(len) + 3; q++) {
        float3 tn = (float3(i) + out - a) * inv;
        int ax = (tn.x <= tn.y && tn.x <= tn.z) ? 0 : (tn.y <= tn.z ? 1 : 2);
        float tt = tn[ax];
        i[ax] += step[ax];
        if (tt >= len || any(i < 0) || any(i >= nf)) break;
        int3 c = i / C;
        if (coarse.read(uint3(c)).r == 0) { inside = false; i = leaveBlock(c, C, a, d, inv, out, step); continue; }
        c = i / B;
        if (mask.read(uint3(c)).r == 0) { inside = false; i = leaveBlock(c, B, a, d, inv, out, step); continue; }
        bool solid = fineAt(fine, i);
        if (solid && !inside) return i;
        inside = inside && solid && q < 3;
    }
    return int3(-1);
}

// The near-field rays of reference.mesh_picture, on the fine occupancy grid: K cosine rays from the mesh point
// itself, starting 1.5 fine voxels out along the normal, which clears the fine voxels of the point's own surface,
// out to INTERVAL0 = 4 voxels. k is fine voxels per voxel. Returns the irradiance from the hits' own emission in
// xyz, small lights left out, as nearField does, and the share of rays that got out in w.
// src is living_room.py --fine's grid, whose bit 7 marks the fine voxels that emit. Such a voxel takes the light
// of its own room voxel, or else of the brightest emitting room voxel around it: a mesh's fine voxels can reach
// into room voxels the coarse pass left empty.
// shortcut: src is read where the ray hit, unmoved, so a moved piece's own emission stays behind. No piece of the
// living room emits; read it through the piece's shift if one ever does.
// sunEmission is the sun's light that the hit's room voxel reflects, from sunBounce. It adds to any voxel's own
// when sunGain is 1. A model trained on sun rooms already has it in its bounce field B, so it gets sunGain 0.
// For an indirect model it is the glow from every light, which the hits trace in place of B.
// small is 255 for a small light and 64 for a bigger one that an indirect model's lights sample directly. Either
// way the hit leaves its emission to the direct light.
float3 fineEmission(int3 hit, int k, texture3d<uint> src, texture3d<float> emission, texture3d<float> small,
                    texture3d<float> sunEmission, float sunGain) {
    int n = int(emission.get_width());
    int3 c = clamp(hit / k, 0, n - 1);
    float3 bounce = sunGain * sunEmission.read(uint3(c)).rgb;
    if (small.read(uint3(c)).r > 0.1 || (src.read(uint3(hit)).r & 128) == 0) return bounce;
    float3 own = emission.read(uint3(c)).rgb, best = own;
    if (any(own > 0)) return own + bounce;
    for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        int3 v = c + int3(x, y, z);
        if (any(v < 0) || any(v >= n) || small.read(uint3(v)).r > 0.1) continue;
        float3 e = emission.read(uint3(v)).rgb;
        if (e.x + e.y + e.z > best.x + best.y + best.z) best = e;
    }
    return best + bounce;
}

// A direction toward the sun, uniform over its disk: the cone of directions within acos(cosR) of L, from two
// numbers in [0, 1). With cosR 1 it is L itself.
// sunBounce's rays take fixed directions, the same for every voxel and every scene change: sunPoint gives the
// i-th of SUN_RAYS points spread over the disk, on a golden-angle spiral. The encoder smooths the bounce anyway.
constant int SUN_RAYS = 8;
float2 sunPoint(int i) { return float2((float(i) + 0.5) / float(SUN_RAYS), fract(float(i) * 0.381966)); }
float3 sunDirection(float3 L, float cosR, float2 r) {
    float c = 1 - r.x * (1 - cosR), s = sqrt(max(1 - c * c, 0.0)), phi = 2 * M_PI_F * r.y;
    float3 t = normalize(cross(L, abs(L.x) < 0.9 ? float3(1, 0, 0) : float3(0, 1, 0)));
    return c * L + s * (cos(phi) * t + sin(phi) * cross(L, t));
}

// Whether the sun reaches p, with normal nr, on the fine grid: one ray toward it, from 1.5 fine voxels out along
// the normal, as the other rays start. It gets there if it leaves the grid, or if it reaches the sky: an emitting
// fine voxel that is not a small light, like the sky panel behind the windows.
float sunVisible(float3 p, float3 nr, float3 L, texture3d<uint> fine, texture3d<uint> mask, texture3d<uint> coarse,
                 int k, texture3d<uint> src, texture3d<float> small) {
    int nf = 2 * int(fine.get_width());
    int3 hit = fineHit((p + 1.5 / float(k) * nr) * float(k), L, 2 * float(nf), fine, mask, coarse);
    if (hit.x < 0) return 1;
    // A big light's voxels (64 in small) are sky still, as reference.sky_of keeps them.
    return (src.read(uint3(hit)).r & 128) != 0 && small.read(uint3(hit / k)).r < 0.5 ? 1 : 0;
}

// The sun's shadow map looks at the room along the sun's direction L, orthographically, over the sphere S (center,
// radius) that holds the room. sunMapAt gives a point's place in the map, x and y in [0, 1], and its depth in
// [0, 1], from the side facing the sun.
float3 sunMapAt(float3 p, float3 L, float4 S) {
    float3 x = normalize(cross(abs(L.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0), L)), y = cross(L, x), q = p - S.xyz;
    return float3(0.5 + 0.5 * dot(q, x) / S.w, 0.5 - 0.5 * dot(q, y) / S.w, 0.5 - 0.5 * dot(q, L) / S.w);
}

// The i-th of n points spread evenly over the unit disk, on a golden-angle spiral turned by turn radians.
float2 diskPoint(int i, int n, float turn) {
    float r = sqrt((float(i) + 0.5) / float(n)), a = float(i) * 2.39996 + turn;
    return r * float2(cos(a), sin(a));
}

// The share of the sun's disk that p, with normal nr, sees, from the shadow map of the meshes. It is percentage
// closer soft shadowing: the blockers' average depth near p gives the penumbra's width, which grows with their
// distance from p as a real sun's does, and the map is then filtered over that width. The taps are fixed, so the
// sun has no noise from frame to frame, and the map holds the meshes' own smooth shapes rather than voxels.
// Each pixel turns the taps by its own fixed angle, turn. With the same taps everywhere, a wide penumbra showed
// each tap's copy of the edge as a step. Turned, the steps become a fine grain that holds still, and the
// denoiser smooths it away.
float sunShadow(float3 p, float3 nr, float3 L, float cosR, float4 S, depth2d<float> map, float turn) {
    float W = float(map.get_width()), texel = 2 * S.w / W;
    // From 2 texels out along the normal, so a surface doesn't shadow itself.
    float3 m = sunMapAt(p + 2 * texel * nr, L, S);
    float bias = texel / (2 * S.w), tanR = sqrt(max(1 - cosR * cosR, 0.0)) / cosR;
    // Blockers lie between p and the map's near side, so the widest penumbra is the one cast from that side.
    float search = clamp(m.z * 2 * S.w * tanR / texel, 1.5, 48.0), sum = 0, found = 0;
    constexpr sampler pt(filter::nearest, address::clamp_to_edge);
    for (int i = 0; i < 16; i++) {
        float z = map.sample(pt, m.xy + diskPoint(i, 16, turn) * search / W);
        if (z < m.z - bias) { sum += z; found += 1; }
    }
    if (found == 0) return 1;
    float width = clamp((m.z - sum / found) * 2 * S.w * tanR / texel, 1.0, 48.0);
    constexpr sampler cmp(filter::linear, compare_func::less_equal, address::clamp_to_edge);
    float lit = 0;
    for (int i = 0; i < 64; i++) lit += map.sample_compare(cmp, m.xy + diskPoint(i, 64, turn) * width / W, m.z - bias);
    return lit / 64;
}

float4 fineNear(float3 o, float3 nr, int K, thread uint& st, texture3d<uint> fine, texture3d<uint> mask,
                texture3d<uint> coarse, int k,
                texture3d<uint> src, texture3d<float> emission, texture3d<float> small, texture3d<float> sunEmission,
                float sunGain) {
    float3 a = (o + 1.5 / float(k) * nr) * float(k);
    float3 t = normalize(cross(nr, abs(nr.x) < 0.9 ? float3(1, 0, 0) : float3(0, 1, 0)));
    float3 b = cross(nr, t);
    int s = int(sqrt(float(K)) + 0.5);
    float turn = rand01(st), escaped = 0;
    float3 emit = 0;
    for (int j = 0; j < K; j++) {
        float u1 = (float(j / s) + rand01(st)) / float(s);
        float phi = 2 * M_PI_F * ((float(j % s) + rand01(st)) / float(s) + turn);
        float r = sqrt(u1);
        float3 d = r * cos(phi) * t + r * sin(phi) * b + sqrt(max(1 - u1, 0.0)) * nr;
        int3 hit = fineHit(a, d, 4.0 * float(k), fine, mask, coarse);
        if (hit.x < 0) escaped += 1;
        else emit += fineEmission(hit, k, src, emission, small, sunEmission, sunGain);
    }
    return float4(emit * M_PI_F / float(K), escaped / float(K));
}

// The room's own grid, for directLight: rays start just off the snapped point and walk the room's voxels.
struct CoarseGrid {
    texture3d<float> albedo;
    int n;
    float start = 1e-3;
    bool blocked(float3 x, float3 d, float len) const {
        int3 i = int3(floor(x)), step = int3(sign(d));
        step = select(step, int3(1), step == 0);
        float3 tmax = (float3(i) + float3(step > 0) - x) / d, tdelta = 1 / abs(d);
        for (int q = 0; q < 3 * n; q++) {
            int ax = (tmax.x <= tmax.y && tmax.x <= tmax.z) ? 0 : (tmax.y <= tmax.z ? 1 : 2);
            float tt = tmax[ax];
            i[ax] += step[ax];
            tmax[ax] += tdelta[ax];
            if (tt >= len || any(i < 0) || any(i >= n)) return false;
            if (albedo.read(uint3(i)).a > 0.5) return true;
        }
        return false;
    }
};

// The fine grid, for directLight: rays start from the mesh point 1.5 fine voxels out, as fineNear's do.
struct FineGrid {
    texture3d<uint> fine, mask, coarse;
    int k;
    float start;
    bool blocked(float3 x, float3 d, float len) const { return fineHit(x * float(k), d, len * float(k), fine, mask, coarse).x >= 0; }
};

// FineGrid for shadow rays to an indirect model's lights. On the fine grid a light is its emitting fine voxels, a
// window's glass or a bulb's mesh, not the room voxels' faces the rays aim at. So a ray reaches the light only if the
// first fine voxel it hits emits. It looks up to a voxel past the face, since a bulb's mesh sits inside its room
// voxels. A ray that reaches the face through air alone is blocked. A bulb's room voxels are bigger than its mesh:
// their corners poke out past a lamp shade's rim, and rays from the shade's outside reached them and lit it in
// patches. The bulb's light into the room is about 30% lower for it, the share of its room voxels' faces that the
// mesh doesn't cover. sunVisible lets the sun through emitting fine voxels the same way.
struct FineLightGrid {
    texture3d<uint> fine, mask, coarse, src;
    int k;
    float start;
    bool blocked(float3 x, float3 d, float len) const {
        int3 hit = fineHit(x * float(k), d, (len + 1) * float(k), fine, mask, coarse);
        return hit.x < 0 || (src.read(uint3(hit)).r & 128) == 0;
    }
};

// reference.DIRECT_METAL's sampling weight of one face, for a point with a normal.
float faceWeight(float3 x, float3 nx, float3 c, float3 fn, float lum, float floor_w) {
    float3 d = c - x;
    float r2 = max(dot(d, d), 1e-6f);
    float cx = dot(d, nx), cf = -dot(d, fn);
    return lum * max(cx * cf, 0.0f) / (r2 * r2) + ((cf > 0 && cx > 0) ? floor_w : 0.0f);
}

// Face j's center (k = 0), normal (1) or radiance (2).
float3 faceAt(device const float* f, int j, int k) { return float3(f[9 * j + 3 * k], f[9 * j + 3 * k + 1], f[9 * j + 3 * k + 2]); }

// reference.direct_light: S shadow rays to the small lights' faces, picked in proportion to their unshadowed
// light by S strata of one walk over the faces. faces holds center, normal and radiance per face, 9 floats.
// grid is the grid the shadow rays walk: CoarseGrid or FineGrid, below. It also says how far out along the normal
// they start.
// Also returns, in w, the variance of the mean luminance of the S rays' light, as direct_light does, for the denoiser.
template <typename Grid>
float4 directLight(float3 o, float3 nx, device const float* faces, int F, int S, thread uint& st, Grid grid) {
    if (F == 0 || S == 0) return 0;
    float3 x = o + grid.start * nx;
    float sum = 0;
    for (int j = 0; j < F; j++) { float3 L = faceAt(faces, j, 2); sum += faceWeight(x, nx, faceAt(faces, j, 0), faceAt(faces, j, 1), (L.x + L.y + L.z) / 3, 0); }
    float floor_w = 1e-3f * max(sum / float(F), 1e-12f), total = 0;
    for (int j = 0; j < F; j++) { float3 L = faceAt(faces, j, 2); total += faceWeight(x, nx, faceAt(faces, j, 0), faceAt(faces, j, 1), (L.x + L.y + L.z) / 3, floor_w); }
    if (total <= 0) return 0;
    float3 acc = 0;
    float lsum = 0, lsq = 0;
    int j = 0;
    float3 L0 = faceAt(faces, 0, 2);
    float wj = faceWeight(x, nx, faceAt(faces, 0, 0), faceAt(faces, 0, 1), (L0.x + L0.y + L0.z) / 3, floor_w), cdf = wj;
    for (int s = 0; s < S; s++) {
        float target = (float(s) + rand01(st)) / float(S) * total;
        while (cdf < target && j < F - 1) {
            j++;
            float3 L = faceAt(faces, j, 2);
            wj = faceWeight(x, nx, faceAt(faces, j, 0), faceAt(faces, j, 1), (L.x + L.y + L.z) / 3, floor_w);
            cdf += wj;
        }
        float3 fn = faceAt(faces, j, 1);
        float2 jit = float2(rand01(st), rand01(st)) - 0.5;
        float3 tj = abs(fn.x) > 0.5 ? float3(0, jit.x, jit.y) : (abs(fn.y) > 0.5 ? float3(jit.x, 0, jit.y) : float3(jit.x, jit.y, 0));
        float3 d = faceAt(faces, j, 0) + tj - x;
        float r = max(length(d), 1e-6f);
        d /= r;
        float w = max(dot(d, nx), 0.0) * max(-dot(d, fn), 0.0) / (r * r) / max(wj / total, 1e-30f);
        if (w <= 0) continue;
        // The shadow ray stops just short of the face, so only something in between can block it.
        if (grid.blocked(x, d, r - 1e-3)) continue;
        float3 L = w * faceAt(faces, j, 2);
        float l = (L.x + L.y + L.z) / 3;
        acc += L; lsum += l; lsq += l * l;
    }
    float m = lsum / float(S);
    return float4(acc / float(S), S > 1 ? max(lsq - float(S) * m * m, 0.0) / float(S - 1) / float(S) : 0);
}

// Light j of the lights buffer, 12 floats: its faces' center with its first face in w, its faces' low corner with
// their count in w, then their high corner with its luminance in w. Its faces sit together in the faces buffer.
float4 lightAt(device const float* l, int j, int k) { return float4(l[12 * j + 4 * k], l[12 * j + 4 * k + 1], l[12 * j + 4 * k + 2], l[12 * j + 4 * k + 3]); }

// A light's sampling weight at a point: its luminance times its face count, by the cosine toward its center over
// the squared distance, held at a voxel or more so a light right beside the point doesn't take every ray. A floor
// keeps any light with a corner in front of the point reachable, so a big panel beside a point isn't missed.
float lightWeight(float3 x, float3 nx, device const float* l, int j, float floor_w) {
    float4 c = lightAt(l, j, 0), lo = lightAt(l, j, 1), hi = lightAt(l, j, 2);
    float3 d = c.xyz - x;
    float r2 = max(dot(d, d), 1.0f);
    float w = hi.w * lo.w * max(dot(d, nx), 0.0f) / (r2 * sqrt(r2));
    bool front = false;
    for (int i = 0; i < 8; i++) {
        float3 q = select(lo.xyz, hi.xyz, bool3(i & 1, i & 2, i & 4));
        front = front || dot(q - x, nx) > 0;
    }
    return w + (front ? floor_w : 0.0f);
}

// directLight for an indirect model, which samples every light, panels and windows too, with hundreds of faces.
// Looping over every face per ray, as directLight does, would cost several times today's frame. So a ray picks a
// light by lightWeight, by S strata of one walk over the few lights, then one of its faces uniformly and a point on
// that face. Same estimate in expectation, by a different sampling. Returns the variance in w, as directLight does.
template <typename Grid>
float4 directLights(float3 o, float3 nx, device const float* faces, device const float* lights, int L, int S,
                    thread uint& st, Grid grid) {
    if (L == 0 || S == 0) return 0;
    float3 x = o + grid.start * nx;
    float sum = 0;
    for (int j = 0; j < L; j++) sum += lightWeight(x, nx, lights, j, 0);
    float floor_w = 1e-2f * max(sum / float(L), 1e-12f), total = 0;
    for (int j = 0; j < L; j++) total += lightWeight(x, nx, lights, j, floor_w);
    if (total <= 0) return 0;
    float3 acc = 0;
    float lsum = 0, lsq = 0;
    int j = 0;
    float wj = lightWeight(x, nx, lights, 0, floor_w), cdf = wj;
    for (int s = 0; s < S; s++) {
        float target = (float(s) + rand01(st)) / float(S) * total;
        while (cdf < target && j < L - 1) {
            j++;
            wj = lightWeight(x, nx, lights, j, floor_w);
            cdf += wj;
        }
        int count = int(lightAt(lights, j, 1).w), f = int(lightAt(lights, j, 0).w) + min(int(rand01(st) * float(count)), count - 1);
        float3 fn = faceAt(faces, f, 1);
        float2 jit = float2(rand01(st), rand01(st)) - 0.5;
        float3 tj = abs(fn.x) > 0.5 ? float3(0, jit.x, jit.y) : (abs(fn.y) > 0.5 ? float3(jit.x, 0, jit.y) : float3(jit.x, jit.y, 0));
        float3 d = faceAt(faces, f, 0) + tj - x;
        float r = max(length(d), 1e-6f);
        d /= r;
        float w = max(dot(d, nx), 0.0) * max(-dot(d, fn), 0.0) / (r * r) * float(count) / max(wj / total, 1e-30f);
        if (w <= 0) continue;
        if (grid.blocked(x, d, r - 1e-3)) continue;
        float3 Lr = w * faceAt(faces, f, 2);
        float l = (Lr.x + Lr.y + Lr.z) / 3;
        acc += Lr; lsum += l; lsq += l * l;
    }
    float m = lsum / float(S);
    return float4(acc / float(S), S > 1 ? max(lsq - float(S) * m * m, 0.0) / float(S - 1) / float(S) : 0);
}

// train_decoder.compose: the traced parts plus the model's two fields, weighted by the share of rays that got out.
// near holds the hits' emission and that share, direct the small lights' light.
float3 composeFar(float4 near, float3 direct, float3 F, float3 B) {
    return near.xyz + direct + near.w * F + (1 - near.w) * B;
}

// composeFar with the demo's keys, which show the direct or the indirect light alone. The direct part is the traced
// direct light. Everything else is indirect: the near hits (their glow, or a far model's big lights and sun bounce)
// and the model's fields.
float3 composeShown(float4 near, float3 direct, float3 F, float3 B, constant Uniforms& u) {
    return u.sel.z * direct + u.sel.w * composeFar(near, 0, F, B);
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

// The rays' fine grid at the pieces' current places. src is living_room.py --fine's grid: bit 0 where the
// base is opaque, bits 1 to 6 the piece that owns the voxel, and bit 7 where it emits. A fine voxel is opaque if the base is, or if piece i,
// moved by shift[i] fine voxels, has a voxel of its own there. Each thread writes one byte: 2 x 2 x 2 fine voxels.
// shift's w is 1 for a piece that moved. An unmoved piece is settled by the voxel's own owner bits, so the loop
// over the pieces only runs over moved ones: moved lists their indices, and count says how many there are.
kernel void stampFine(constant int4* shift [[buffer(0)]], constant int& count [[buffer(1)]], constant int* moved [[buffer(2)]],
                      texture3d<uint> src [[texture(0)]], texture3d<uint, access::write> fine [[texture(1)]],
                      uint3 g [[thread_position_in_grid]]) {
    int nf = int(src.get_width());
    if (any(int3(g) >= nf / 2)) return;
    uint bits = 0;
    for (int o = 0; o < 8; o++) {
        int3 f = 2 * int3(g) + int3(o & 1, (o >> 1) & 1, o >> 2);
        uint s = src.read(uint3(f)).r, owner = (s >> 1) & 63;
        uint occ = (s & 1) | uint(owner > 0 && shift[owner - 1].w == 0);
        for (int m = 0; m < count && occ == 0; m++) {
            int i = moved[m];
            int3 h = f - shift[i].xyz;
            if (any(h < 0) || any(h >= nf)) continue;
            if (((src.read(uint3(h)).r >> 1) & 63) == uint(i + 1)) occ = 1;
        }
        bits |= occ << o;
    }
    fine.write(bits, g);
}

// The fine grid's skip mask: 1 for a block whose fine voxels hold anything. k is the block's size in the
// packed grid's bytes, half its size in fine voxels. The same kernel builds the coarse mask from the mask, with k
// the coarse block's size in mask blocks.
kernel void maskFine(constant int& k [[buffer(0)]], texture3d<uint> fine [[texture(0)]],
                     texture3d<uint, access::write> mask [[texture(1)]], uint3 c [[thread_position_in_grid]]) {
    if (any(c >= mask.get_width())) return;
    uint full = 0;
    for (int z = 0; z < k && full == 0; z++)
        for (int y = 0; y < k && full == 0; y++)
            for (int x = 0; x < k; x++) full |= fine.read(c * uint(k) + uint3(x, y, z)).r;
    mask.write(full, c);
}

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
        float3 es = s.writeInput == 2 ? 0 : e.rgb / s.scale;  // 2: an indirect model, which reads the glow instead
        input[v] = es.r; input[m + v] = es.g; input[2 * m + v] = es.b;
        input[3 * m + v] = a.a; input[4 * m + v] = a.a; input[5 * m + v] = a.a;
        input[6 * m + v] = a.r; input[7 * m + v] = a.g; input[8 * m + v] = a.b;
    }
}

// The sun's light that each room voxel reflects, as emission: for the encoder's input, so the far-field model
// carries the bounce off the sunlit patch, and for the near-field rays. Each face of a solid voxel that borders
// air and faces the sun casts 16 sun rays on the fine grid, from a 4 x 4 grid of points on the face. The voxel's
// radiance is albedo / pi times the sun's irradiance, averaged over its open faces, each face weighted by its
// cosine and the share of its rays that reach the sun. A voxel that already emits gets none.
// The patch's own surface gets its sun directly, from traceNear: its voxel lies behind the face its points sit
// on, so neither the near-field rays nor the model count it.
// The rays take the same fixed directions over the sun's disk as traceNear's, so the glowing voxels' share of
// sun matches the soft patch.
// faces and lightRays: an indirect model's lights, whose direct light joins the sun's in the glow. indirect also
// keeps the glow out of the input here: glowInput adds it once its mean is known.
struct BounceArgs { float4 sun, sunE; float scale, gain; int k, writeInput, faces, lightRays, indirect, lights; };

kernel void sunBounce(constant BounceArgs& b [[buffer(0)]], device float* input [[buffer(1)]],
                      device const float* faces [[buffer(2)]], device atomic_float* glowSum [[buffer(3)]],
                      device atomic_uint* glowCount [[buffer(4)]], device const float* lights [[buffer(5)]],
                      texture3d<float> albedo [[texture(0)]], texture3d<float> emission [[texture(1)]],
                      texture3d<float> small [[texture(2)]], texture3d<uint> fine [[texture(3)]],
                      texture3d<uint> mask [[texture(4)]], texture3d<uint> coarse [[texture(5)]],
                      texture3d<uint> src [[texture(6)]], texture3d<float, access::write> out [[texture(7)]],
                      uint3 g [[thread_position_in_grid]]) {
    int n = int(albedo.get_width());
    if (any(int3(g) >= n)) return;
    float4 a = albedo.read(g);
    float sum = 0;
    float3 direct = 0;
    int open = 0;
    uint st = pcg(g.x + 4096 * (g.y + 4096 * g.z));
    bool sun = b.sun.w > 0;
    if ((sun || b.faces > 0) && a.a > 0.5 && all(emission.read(g).rgb == 0)) {
        for (int f = 0; f < 6; f++) {
            int ax = f / 2;
            int3 dir = 0;
            dir[ax] = (f & 1) ? 1 : -1;
            int3 v = int3(g) + dir;
            if (any(v < 0) || any(v >= n) || albedo.read(uint3(v)).a > 0.5) continue;
            open++;
            if (b.faces > 0) {
                // reference.teacher_grid's direct light at the face's center: shadow rays to the lights' faces.
                float3 p = float3(g) + 0.5 + 0.5 * float3(dir);
                direct += directLights(p, float3(dir), faces, lights, b.lights, b.lightRays, st,
                                       FineLightGrid{fine, mask, coarse, src, b.k, 1.5 / float(b.k)}).rgb;
            }
            float c = dot(float3(dir), b.sun.xyz);
            if (!sun || c <= 0) continue;
            float lit = 0;
            for (int i = 0; i < 16; i++) {
                float3 p = float3(g) + 0.5 + 0.5 * float3(dir);
                p[(ax + 1) % 3] += (float(i % 4) + 0.5) / 4 - 0.5;
                p[(ax + 2) % 3] += (float(i / 4) + 0.5) / 4 - 0.5;
                float3 d = sunDirection(b.sun.xyz, b.sunE.w, sunPoint(i % SUN_RAYS));
                lit += max(dot(float3(dir), d), 0.0) * sunVisible(p, float3(dir), d, fine, mask, coarse, b.k, src, small);
            }
            sum += lit / 16;
        }
    }
    float3 e = open > 0 ? b.gain * a.rgb * (b.sunE.rgb * sum + direct) / (M_PI_F * float(open)) : 0;
    out.write(float4(e, 0), g);
    float top = max(max(e.r, e.g), e.b);
    if (b.indirect && top > 0) {
        // train_decoder.room_scale's mean glow: the sum and count of each glowing voxel's brightest channel.
        atomic_fetch_add_explicit(glowSum, top, memory_order_relaxed);
        atomic_fetch_add_explicit(glowCount, 1u, memory_order_relaxed);
    }
    if (b.writeInput && !b.indirect && any(e > 0)) {
        uint m = uint(n * n * n), v = (g.x * uint(n) + g.y) * uint(n) + g.z;
        input[v] += e.r / b.scale; input[m + v] += e.g / b.scale; input[2 * m + v] += e.b / b.scale;
    }
}

// An indirect model's encoder input: the glow over its mean, train_decoder.room_scale's scale, in place of the
// emission, which stamp leaves at zero for it.
kernel void glowInput(device float* input [[buffer(0)]], device const float* glowSum [[buffer(1)]],
                      device const uint* glowCount [[buffer(2)]], texture3d<float> glow [[texture(0)]],
                      uint3 g [[thread_position_in_grid]]) {
    uint n = glow.get_width();
    if (any(g >= n)) return;
    float s = glowCount[0] > 0 ? glowSum[0] / float(glowCount[0]) : 1;
    float3 e = glow.read(g).rgb / s;
    uint m = n * n * n, v = (g.x * n + g.y) * n + g.z;
    input[v] = e.r; input[m + v] = e.g; input[2 * m + v] = e.b;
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

// The sun's shadow map, see sunMapAt.
struct SunOut { float4 pos [[position]]; float2 uv; };

vertex SunOut sunMapVertex(uint vid [[vertex_id]], device const MeshVertex* v [[buffer(0)]], constant float4* sh [[buffer(1)]],
                           constant DrawArgs& d [[buffer(2)]]) {
    float3 m = sunMapAt(float3(v[vid].pos) + d.offset.xyz, sh[0].xyz, sh[1]);
    SunOut o;
    o.pos = float4(2 * m.x - 1, 1 - 2 * m.y, m.z, 1);
    o.uv = float2(v[vid].uv);
    return o;
}

fragment void sunMapFragment(SunOut in [[stage_in]], constant DrawArgs& d [[buffer(2)]], texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::repeat);
    if (d.cutout && tex.sample(s, in.uv).a < 0.5) discard_fragment();
}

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
                         texture2d<float> nearTex [[texture(19)]], texture2d<float> directTex [[texture(20)]],
                         texture3d<float> albedo [[texture(21)]], texture3d<float> emission [[texture(22)]],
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
    // Each axis normal's weight in the blend, and its sign. A far-field model instead runs once, at the point
    // snapped onto its voxel face, with that face's normal, as the traced parts were.
    float3 wgt = select(float3(0), N.xyz * N.xyz, N.xyz * N.xyz >= 1e-3), sgn = sign(N.xyz);
    if (u.far && diffuse) { p = snapToFace(p, N.xyz, albedo, emission, int(round(N.w)), int(u.n), sgn); wgt = abs(sgn); }
    uint count = 0;
    for (int i = 0; i < 3 && diffuse; i++) count += wgt[i] > 0;
    uint first = simd_prefix_exclusive_sum(count), total = simd_sum(count);
    float3 E = 0, Bf = 0;
    for (uint base = 0; base < total; base += 8) {
        for (uint i = lane; i < 8 * 72; i += 32) X[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each pixel writes its own rows that fall in this block: the features, the axis normal, then the offset
        // inside the voxel, as train_decoder.Decoder.decode orders them.
        uint r = first;
        for (int i = 0; i < 3 && diffuse; i++) {
            if (wgt[i] == 0) continue;
            if (r >= base && r < base + 8) {
                threadgroup half* x = X + (r - base) * 72;
                // grid_sample with align_corners=False and border padding is the texture's normalized, clamped lookup.
                for (int f = 0; f < 16; f++) {
                    half4 v = half4(feats[f].sample(s, p / u.n));
                    x[4 * f] = v.x; x[4 * f + 1] = v.y; x[4 * f + 2] = v.z; x[4 * f + 3] = v.w;
                }
                x[64 + i] = sgn[i];
                x[67] = x[68] = x[69] = 0.5;  // voxelOffset of the axis normal; padding for models without it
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
            float k = wgt[i];
            if (k == 0) continue;
            if (r >= base && r < base + 8) {
                float3 a = float3(T[(r - base) * 8], T[(r - base) * 8 + 1], T[(r - base) * 8 + 2]);
                float3 b = float3(T[(r - base) * 8 + 3], T[(r - base) * 8 + 4], T[(r - base) * 8 + 5]);
                E += u.scale * select(log(1 + exp(a)), a, a > 20) * k;
                Bf += u.scale * select(log(1 + exp(b)), b, b > 20) * k;
            }
            r++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A far-field model's E so far is its field F. An indirect model (far 2) has no B: its hits trace the glow.
    if (u.far == 2) Bf = 0;
    if (u.far && diffuse) E = composeShown(nearTex.read(px), directTex.read(px).rgb, E, Bf, u);
    // The contact trial: a full model's irradiance darkened by the contact rays' visibility.
    if (u.contact && !u.far && diffuse) E *= nearTex.read(px).w;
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
                                   texture2d<float> nearTex [[texture(19)]], texture2d<float> directTex [[texture(20)]],
                                   texture3d<float> albedo [[texture(21)]], texture3d<float> emission [[texture(22)]],
                                   uint2 tileId [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    threadgroup half X[8 * 40], H[8 * 40];  // layer 2 writes back into X
    threadgroup float T[64];
    uint2 px = tileId * uint2(8, 4) + uint2(lane % 8, lane / 8);
    bool inside = px.x < irradiance.get_width() && px.y < irradiance.get_height();
    float4 P = inside ? gpos.read(px) : 0, N = inside ? gnrm.read(px) : 0;
    bool diffuse = inside && P.w == 1;
    float3 p = P.xyz + 0.5 * N.xyz;  // half a voxel toward the air, as in decodePixels
    float3 wgt = select(float3(0), N.xyz * N.xyz, N.xyz * N.xyz >= 1e-3), sgn = sign(N.xyz);
    if (u.far && diffuse) { p = snapToFace(p, N.xyz, albedo, emission, int(round(N.w)), int(u.n), sgn); wgt = abs(sgn); }
    uint count = 0;
    for (int i = 0; i < 3 && diffuse; i++) count += wgt[i] > 0 ? 3 : 0;
    uint first = simd_prefix_exclusive_sum(count), total = simd_sum(count);
    float3 E = 0, Bf = 0;
    for (uint base = 0; base < total; base += 8) {
        for (uint i = lane; i < 8 * 40; i += 32) X[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each pixel writes its rows that fall in this block, in PerChannel.decode's order: the 4 levels' features,
        // the axis normal, then the offset inside the voxel.
        uint r = first;
        for (int i = 0; i < 3 && diffuse; i++) {
            if (wgt[i] == 0) continue;
            for (uint c = 0; c < 3; c++, r++) {
                if (r < base || r >= base + 8) continue;
                threadgroup half* x = X + (r - base) * 40;
                for (uint l = 0; l < 4; l++) {
                    for (uint k = 0; k < 2; k++) {
                        half4 v = half4(feats[channelTexture(l, c, k)].sample(s, p / u.n));
                        x[8 * l + 4 * k] = v.x; x[8 * l + 4 * k + 1] = v.y; x[8 * l + 4 * k + 2] = v.z; x[8 * l + 4 * k + 3] = v.w;
                    }
                }
                x[32 + i] = sgn[i];
                x[35] = x[36] = x[37] = 0.5;  // voxelOffset of the axis normal; padding for models without it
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
            float k = wgt[i];
            if (k == 0) continue;
            for (uint c = 0; c < 3; c++, r++) {
                if (r < base || r >= base + 8) continue;
                float a = T[(r - base) * 8], b = T[(r - base) * 8 + 1];
                E[c] += u.scale * (a > 20 ? a : log(1 + exp(a))) * k;
                Bf[c] += u.scale * (b > 20 ? b : log(1 + exp(b))) * k;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (u.far == 2) Bf = 0;
    if (u.far && diffuse) E = composeShown(nearTex.read(px), directTex.read(px).rgb, E, Bf, u);
    // The contact trial: a full model's irradiance darkened by the contact rays' visibility.
    if (u.contact && !u.far && diffuse) E *= nearTex.read(px).w;
    if (inside) irradiance.write(float4(E, 1), px);
}

// Whether a piece that moved since the last frame may have changed the traced parts at p: p is within the
// near-field rays' 4 voxels of the space the piece moved through, or its shadow ray to the small lights' center
// crosses that space, grown by the lights' radius.
// Whether the segment from p to c crosses the box from lo to hi.
bool segmentHitsBox(float3 p, float3 c, float3 lo, float3 hi) {
    float3 d = c - p;
    float3 inv = 1 / select(d, float3(1e-7), abs(d) < 1e-7);
    float3 t0 = (lo - p) * inv, t1 = (hi - p) * inv;
    float3 a = min(t0, t1), b = max(t0, t1);
    float tin = max(max(a.x, a.y), a.z), tout = min(min(b.x, b.y), b.z);
    return tin <= tout && tout >= 0 && tin <= 1;
}

bool touchedByMove(float3 p, constant Uniforms& u, device const float* lights) {
    if (all(p >= u.moveLo.xyz - 4) && all(p <= u.moveHi.xyz + 4)) return true;
    if (u.sun.w > 0) {
        // The ray toward the sun, without end, against the space grown by a voxel for the disk's spread.
        float3 inv = 1 / select(u.sun.xyz, float3(1e-7), abs(u.sun.xyz) < 1e-7);
        float3 t0 = (u.moveLo.xyz - 1 - p) * inv, t1 = (u.moveHi.xyz + 1 - p) * inv;
        float3 a = min(t0, t1), b = max(t0, t1);
        if (max(max(a.x, a.y), a.z) <= min(min(b.x, b.y), b.z) && min(min(b.x, b.y), b.z) >= 0) return true;
    }
    if (u.far == 2) {
        // An indirect model's lights include panels and windows, far apart, so one sphere around them all would
        // mark nearly every pixel. Each light is tested on its own instead, grown by half its largest side.
        for (int j = 0; j < u.lights; j++) {
            float4 c = lightAt(lights, j, 0), lo = lightAt(lights, j, 1), hi = lightAt(lights, j, 2);
            float g = 0.5 * max(max(hi.x - lo.x, hi.y - lo.y), hi.z - lo.z);
            if (segmentHitsBox(p, c.xyz, u.moveLo.xyz - g, u.moveHi.xyz + g)) return true;
        }
        return false;
    }
    if (u.light.w < 0) return false;
    float3 d = u.light.xyz - p;
    float3 inv = 1 / select(d, float3(1e-7), abs(d) < 1e-7);
    float3 t0 = (u.moveLo.xyz - u.light.w - p) * inv, t1 = (u.moveHi.xyz + u.light.w - p) * inv;
    float3 a = min(t0, t1), b = max(t0, t1);
    float tin = max(max(a.x, a.y), a.z), tout = min(min(b.x, b.y), b.z);
    return tin <= tout && tout >= 0 && tin <= 1;
}

// A far-field model's traced parts for every mesh pixel, before the decoder: the near-field rays into nearTex,
// as the hits' emission and the share of rays that got out, and the small lights' light into directTex.
// They use the mesh's own normal. The model itself still reads its features at the point snapped onto its voxel face.
// The parts also average over the last u.history frames, each with fresh random rays, so a frame can trace few
// rays. The point is found where it was in the last frame, through the last camera, and its history is kept only
// if the point there is the same one, within about two pixels. So the camera can move, and a newly seen surface
// starts again from this frame's rays. histIn holds the last frame's averages, histOut gets this frame's: the
// near-field parts, the small lights' light, and the point with the frames averaged so far in w.
// The history is unfiltered: the denoiser runs after it, on nearTex and directTex.
kernel void traceNear(constant Uniforms& u [[buffer(0)]], device const float* faces [[buffer(1)]],
                      device const float* lights [[buffer(2)]],
                      texture2d<float> gpos [[texture(0)]], texture2d<float> gnrm [[texture(1)]],
                      texture3d<float> albedo [[texture(2)]], texture3d<float> emission [[texture(3)]],
                      texture3d<float> small [[texture(4)]], texture2d<float, access::write> nearTex [[texture(5)]],
                      texture2d<float, access::write> directTex [[texture(6)]], texture3d<uint> fine [[texture(7)]],
                      texture3d<uint> fineMask [[texture(8)]], texture3d<uint> fineSource [[texture(9)]],
                      texture3d<uint> fineCoarse [[texture(10)]],
                      texture2d<float> histNearIn [[texture(11)]], texture2d<float> histDirectIn [[texture(12)]],
                      texture2d<float> histPosIn [[texture(13)]], texture2d<float, access::write> histNearOut [[texture(14)]],
                      texture2d<float, access::write> histDirectOut [[texture(15)]],
                      texture2d<float, access::write> histPosOut [[texture(16)]],
                      texture3d<float> sunEmission [[texture(17)]], depth2d<float> sunMap [[texture(18)]],
                      uint2 px [[thread_position_in_grid]]) {
    if (px.x >= nearTex.get_width() || px.y >= nearTex.get_height()) return;
    float4 P = gpos.read(px), N = gnrm.read(px);
    if (P.w != 1) { nearTex.write(0, px); directTex.write(0, px); histPosOut.write(0, px); return; }
    // A point whose traced parts a moved piece may have changed starts over, with 4 times the rays, so the
    // pixels around a dragged piece stay about as clean as before the history. The rest keep their history.
    bool fresh = u.moveLo.w > 0 && touchedByMove(P.xyz, u, lights);
    // An indirect model's direct rays reach every light, windows across the room too, so they cost the most in a
    // drag. Its fresh points take twice the rays, not four times: the denoiser takes the extra grain.
    int K = fresh ? 4 * u.rays : u.rays, S = fresh ? (u.far == 2 ? 2 : 4) * u.directRays : u.directRays;
    // Where the point was in the last frame, and its history there, if that is the same point.
    int W = nearTex.get_width(), H = nearTex.get_height();
    int2 pp = int2(-1);
    float4 hp = 0;
    float3 d = P.xyz - u.prevEye.xyz;
    float z = dot(d, u.prevForward.xyz);
    if (u.history > 0 && !fresh && z > 0.05) {
        float2 ndc = float2(dot(d, u.prevRight.xyz) / (z * u.prevForward.w * u.prevRight.w), dot(d, u.prevUp.xyz) / (z * u.prevForward.w));
        int2 at = int2(floor(float2((ndc.x + 1) * 0.5 * W, (1 - ndc.y) * 0.5 * H)));
        if (all(at >= 0) && at.x < W && at.y < H) {
            hp = histPosIn.read(uint2(at));
            float foot = length(d) * 2 * u.prevForward.w / float(H);
            if (hp.w > 0 && distance(hp.xyz, P.xyz) < 2 * foot + 0.01) pp = at;
        }
    }
    // A point with a full history traces on one frame in 4 and keeps its history on the others. Whole 8 x 8 tiles
    // take turns, so every thread of a SIMD group skips together.
    if (pp.x >= 0 && hp.w >= float(u.history) && ((px.x / 8 + px.y / 8 + uint(u.seed)) & 3) != 0) {
        float4 hn = histNearIn.read(uint2(pp)), hd = histDirectIn.read(uint2(pp));
        nearTex.write(hn, px); directTex.write(hd, px);
        histNearOut.write(hn, px); histDirectOut.write(hd, px);
        histPosOut.write(float4(P.xyz, hp.w), px);
        return;
    }
    float3 axis, nr = normalize(N.xyz);
    float3 q = snapToFace(P.xyz + 0.5 * N.xyz, nr, albedo, emission, int(round(N.w)), int(u.n), axis);
    uint st = pcg(px.x + 8192 * px.y + pcg(uint(u.seed)));
    // On the fine grid the rays start from the mesh point itself, as mesh_picture's do, and follow the pieces'
    // fine shapes. Without one they start from the snapped point on the room's own grid, so shadows are voxel-shaped.
    float4 near = u.fine > 0 ? fineNear(P.xyz, nr, K, st, fine, fineMask, fineCoarse, u.fine, fineSource, emission, small, sunEmission, float(u.sunHits))
                             : nearField(q, nr, K, st, albedo, emission, small, int(u.n));
    float4 direct = 0;
    // The contact trial for a full model, which already learned the near field's light, keeps only the visibility.
    if (!u.far) near.xyz = 0;
    else if (u.far == 2 && u.fine > 0) direct = directLights(P.xyz, nr, faces, lights, u.lights, S, st, FineLightGrid{fine, fineMask, fineCoarse, fineSource, u.fine, 1.5 / float(u.fine)});
    else direct = u.fine > 0 ? directLight(P.xyz, nr, faces, u.faces, S, st, FineGrid{fine, fineMask, fineCoarse, u.fine, 1.5 / float(u.fine)})
                             : directLight(q, nr, faces, u.faces, S, st, CoarseGrid{albedo, int(u.n)});
    if (u.far && u.sun.w > 0 && u.fine > 0) {
        // The sun joins the small lights' light, shadowed by the meshes through the sun's shadow map. Its grain
        // goes into the variance as that of a share over 64 taps, so the denoiser smooths the penumbra, where the
        // share is between 0 and 1, and keeps the lit and shadowed sides sharp.
        float c = dot(nr, u.sun.xyz);
        if (c > 0 && all(P.xyz > u.roomLo.xyz) && all(P.xyz < u.roomHi.xyz)) {
            // A fixed angle per pixel, from interleaved gradient noise, which spreads neighbors' angles evenly.
            float turn = 2 * M_PI_F * fract(52.9829189 * fract(0.06711056 * float(px.x) + 0.00583715 * float(px.y)));
            float v = sunShadow(P.xyz, nr, u.sun.xyz, u.sunE.w, u.shadow, sunMap, turn);
            float l = (u.sunE.x + u.sunE.y + u.sunE.z) / 3 * c;
            direct.rgb += c * v * u.sunE.rgb;
            direct.w += l * l * v * (1 - v) / 64;
        }
    }
    // A fresh point's 4 times the rays count as 4 frames, in the history and in the denoiser's variance.
    float count = fresh ? 4 : 1;
    if (pp.x >= 0) {
        // A running mean over the frames so far, then an exponential one once there are u.history of them. With
        // the skipped frames, a traced frame weighs as 1 in 16 still, so the history spans 4 times as many frames.
        float c = min(hp.w, float(u.history - 1)), a = 1 / (c + 1);
        near = mix(histNearIn.read(uint2(pp)), near, a);
        float4 hd = histDirectIn.read(uint2(pp));
        // w is the variance of the mean, so it mixes with the squares of the weights.
        direct = float4(mix(hd.rgb, direct.rgb, a), (1 - a) * (1 - a) * hd.w + a * a * direct.w);
        count = c + 1;
    }
    nearTex.write(near, px);
    directTex.write(direct, px);
    histNearOut.write(near, px);
    histDirectOut.write(direct, px);
    histPosOut.write(float4(P.xyz, count), px);
}

// One pass of reference.denoise's edge-aware a-trous filter, on the traced visibility V alone (nearTex.w).
// The passes run at steps 1, 2, 4 and so on, pixels. pass is the step, then 1 on the last pass. There are at least
// two, since the last writes into nearTex, which the first reads around each pixel. The first reads V from nearTex and starts its variance from
// the binomial noise of K rays; the passes in between ping-pong (V, variance) through src and dst; the last
// writes V back into nearTex. A neighbor counts less when its normal turns, when it is off this pixel's tangent
// plane, or when its V differs by more than the two pixels' combined noise, which keeps contact shadows sharp.
// In far mode the same passes also filter the small lights' light (directTex), with its own luminance weight and
// its own ray variance, through a second ping-pong pair.
// shortcut: the near hits' emission (nearTex.xyz) stays unfiltered; filter it too if its noise shows.
// The denoiser's visibility and its variance at a pixel. Half a ray each way keeps the variance above 0 where
// every ray agreed, so those pixels still smooth with their neighbors.
// K is the rays per pixel of one frame. histPos's w says how many frames the pixel's V averages.
float2 visibilityAt(uint2 q, int step, float K, texture2d<float, access::read_write> nearTex, texture2d<float> src,
                    texture2d<float> histPos) {
    if (step > 1) return src.read(q).xy;
    K *= max(histPos.read(q).w, 1.0);
    float v = nearTex.read(q).w, b = (v * K + 0.5) / (K + 1);
    return float2(v, b * (1 - b) / K);
}

// The direct light and its variance at a pixel, from directTex on the first pass, then from the ping-pong pair.
float4 directAt(uint2 q, int step, texture2d<float, access::read_write> directTex, texture2d<float> src) {
    return step > 1 ? src.read(q) : directTex.read(q);
}

kernel void denoiseNear(constant Uniforms& u [[buffer(0)]], constant int2& pass [[buffer(1)]],
                        texture2d<float> gpos [[texture(0)]], texture2d<float> gnrm [[texture(1)]],
                        texture2d<float, access::read_write> nearTex [[texture(2)]], texture2d<float> src [[texture(3)]],
                        texture2d<float, access::write> dst [[texture(4)]],
                        texture2d<float, access::read_write> directTex [[texture(5)]], texture2d<float> dsrc [[texture(6)]],
                        texture2d<float, access::write> ddst [[texture(7)]], texture2d<float> histPos [[texture(8)]],
                        uint2 px [[thread_position_in_grid]]) {
    int W = nearTex.get_width(), H = nearTex.get_height();
    if (int(px.x) >= W || int(px.y) >= H) return;
    float4 P = gpos.read(px);
    int step = pass.x;
    bool last = pass.y != 0;
    if (P.w != 1) { if (!last) { dst.write(0, px); ddst.write(0, px); } return; }
    float3 p = P.xyz, n = normalize(gnrm.read(px).xyz);
    float K = float(u.rays);
    float2 c = visibilityAt(px, step, K, nearTex, src, histPos);
    float4 dc = u.far ? directAt(px, step, directTex, dsrc) : 0;
    float lc = (dc.x + dc.y + dc.z) / 3;
    // The size of one pixel at this distance, for the camera's vertical field of view.
    float foot = max(length(p - u.eye) * 2 * u.tanHalfFov / float(H), 1e-6);
    const float h[5] = {1.0 / 16, 1.0 / 4, 3.0 / 8, 1.0 / 4, 1.0 / 16};
    float acc = 0, vacc = 0, wsum = 0, dvacc = 0, dwsum = 0;
    float3 dacc = 0;
    for (int a = 0; a < 5; a++) for (int b = 0; b < 5; b++) {
        int2 q = int2(px) + int2(b - 2, a - 2) * step;
        if (any(q < 0) || q.x >= W || q.y >= H) continue;
        float4 Pq = gpos.read(uint2(q));
        if (Pq.w != 1) continue;
        float2 o = visibilityAt(uint2(q), step, K, nearTex, src, histPos);
        float g = h[a] * h[b] * pow(max(dot(n, normalize(gnrm.read(uint2(q)).xyz)), 0.0), 64.0);
        g *= exp(-abs(dot(Pq.xyz - p, n)) / foot);
        float w = g * exp(-abs(o.x - c.x) / (sqrt(c.y + o.y) + 1e-6));
        acc += w * o.x; vacc += w * w * o.y; wsum += w;
        if (u.far) {
            float4 dq = directAt(uint2(q), step, directTex, dsrc);
            float wd = g * exp(-abs((dq.x + dq.y + dq.z) / 3 - lc) / (sqrt(dc.w + dq.w) + 1e-6));
            dacc += wd * dq.rgb; dvacc += wd * wd * dq.w; dwsum += wd;
        }
    }
    wsum = max(wsum, 1e-12);
    float2 r = float2(acc / wsum, vacc / (wsum * wsum));
    dwsum = max(dwsum, 1e-12);
    float4 rd = float4(dacc / dwsum, dvacc / (dwsum * dwsum));
    if (!last) { dst.write(float4(r, 0, 0), px); ddst.write(rd, px); }
    else {
        nearTex.write(float4(nearTex.read(px).xyz, r.x), px);
        if (u.far) directTex.write(rd, px);
    }
}

fragment float4 shadeMesh(VOut in [[stage_in]], constant Uniforms& u [[buffer(0)]],
                          texture2d<float> gpos [[texture(0)]], texture2d<float> gnrm [[texture(1)]],
                          texture2d<float> galbedo [[texture(18)]], texture2d<float> irradiance [[texture(19)]],
                          texture2d<float> nearTex [[texture(20)]], texture2d<float> directTex [[texture(21)]]) {
    uint2 px = uint2(in.pos.xy);
    float4 P = gpos.read(px), N = gnrm.read(px);
    float3 a = galbedo.read(px).rgb;
    bool diffuse = P.w == 1;
    // decodePixels lit the point half a voxel off the surface. See there.
    if (u.mode == 1) return float4(P.xyz + 0.5 * N.xyz, diffuse ? 1 : -1);
    if (u.mode == 3) return float4(N.xyz, N.w);  // w: the piece the mesh belongs to, for snapToFace
    // A far-field model's traced parts, for demo/export.py check: the hits' emission and the share of rays out,
    // then the small lights' light.
    if (u.mode == 4) return nearTex.read(px);
    if (u.mode == 5) return directTex.read(px);  // the small lights' light and the sun's
    float3 E = diffuse && u.lit ? irradiance.read(px).rgb : 0;
    if (u.mode == 2) return float4(E, 1);
    if (P.w == 0) return float4(0.02, 0.02, 0.025, 1);
    if (P.w == 2) return float4(pow(a / max(max(a.r, a.g), max(a.b, 1e-6)), 1 / 2.2), 1);  // lights at full brightness
    // No selection tint on the meshes: a moved piece shows its own colors. The voxel view keeps its tint.
    float3 tint = 1;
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
                      device const float* faces [[buffer(2)]],
                      texture3d<float> albedo [[texture(0)]], texture3d<float> emission [[texture(1)]],
                      array<texture3d<float>, 16> feats [[texture(2)]], texture3d<float> small [[texture(18)]]) {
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
    float3 E = 0;
    float4 near = 0;
    float3 direct = 0;
    if (diffuse && u.lit) {
        float out[6];
        decode(p, h.normal, u, w, feats, s, out);
        E = float3(out[0], out[1], out[2]);
        if (u.far) {
            // The traced parts, from the face point itself, which is where training's points sit.
            uint st = pcg(uint(in.pos.x) + 8192 * uint(in.pos.y) + pcg(uint(u.seed)));
            near = nearField(p, h.normal, u.rays, st, albedo, emission, small, int(u.n));
            direct = directLight(p, h.normal, faces, u.faces, u.directRays, st, CoarseGrid{albedo, int(u.n)}).rgb;
            E = composeShown(near, direct, E, float3(out[3], out[4], out[5]), u);
        }
    }
    if (u.mode == 2) return float4(E, 1);
    if (u.mode == 4) return near;
    if (u.mode == 5) return float4(direct, 0);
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
