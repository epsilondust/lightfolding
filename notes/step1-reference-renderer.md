# Step 1: reference renderer findings (coder session)

## Status

`uv run python reference.py` runs end to end in about 34 s on the M2 Max. Nothing is committed.

## Check numbers (64 random empty level-0 probes)

- Per-texel relative error: 0.3075.
- 61 of the 64 probes see the light. The other 3 have zero reference radiance, because the scene has no bounces.
- Per-probe texel error: median 0.33, max 38.5. The max is a probe that barely sees the light while interpolation leaks light in from neighbors.
- Fluence relative error: total 0.0069, mean over probes 0.90.

## Where the error comes from (diagnostics, not in the repo)

- Trace indexing was checked against a direct march: difference 0.0.
- Trilinear upsample alignment was checked with a linear field: interior error 0.0.
- Tracing every level from the exact probe position, then merging, gives per-texel error 0.09 instead of 0.31. So most of the error is spatial probe interpolation, which is inherent to the plain merge.
- The remaining 0.09 is angular. Near intervals trace one ray per coarse texel, while the reference pools 32x32 rays per level-0 texel.

## Picture (cascade vs brute force, diffuse pixels)

- Relative L1 0.44, brightness ratio cascade/brute 0.71.
- With 128^2 full rays and fine cosine weights, irradiance matches brute force (ratio 1.008). So the brute force picture is right.
- Pooling those same rays to 4x4 texels before cosine weighting gives ratio 0.82. So a 4x4 level-0 texture is too coarse for accurate irradiance with this small light.
- Spatial interpolation near walls takes the ratio from 0.82 to about 0.75 on sampled pixels. Probes inside walls darken neighbors, and coarse probes leak light into shadowed areas.
- Visible artifacts: no contact shadows under the blocks, lit block front faces, and banding on the 2^k probe grid.

## Artifact pass (after the planner's review)

- Bug fixed: camera normals. A fixed 0.05 step sometimes crossed voxel edges diagonally (3930 pixels), which made the argmax normal arbitrary. That caused the back-wall seam (also in brute force, since it shares the normals) and the floor speckle. The camera now walks voxels exactly with Amanatides-Woo DDA. Now 0 pixels are ambiguous, 0 last-empty voxels are solid, and the camera stage takes 0.42 s instead of 2.9 s.
- Brute force now uses 4096 cosine rays per pixel in batches of 128. It takes 107 s.
- Mean red irradiance over 200 pixels per region, as grid cascade / exact-position cascade / 128^2 rays pooled to 4x4 / pooled to 8x8 / truth:
  - short block front: 0.049 / 0.027 / 0.022 / 0.001 / 0.000
  - tall block front: 0.229 / 0.396 / 0.374 / 0.294 / 0.164
  - floor in front of short block: 0.281 / 0.114 / 0.131 / - / 0.138
  - back wall: 0.541 / 0.707 / 0.709 / 0.786 / 0.895
- Lit front faces: the light is in texel 13, the one around +y that straddles z>0 and z<0. That is the 4x4 angular limit, and spatial interpolation roughly doubles it. R0 = 8 nearly removes it on the short block.
- Weak floor shadows: spatial interpolation leak. The exact-position cascade matches the truth there.
- Stripes: the grid cascade is a smooth ramp along x. The stripes are per-voxel shading steps, since each voxel spans about 4 pixels.
- After the fix: picture L1 0.41, brightness ratio 0.71. The check numbers are unchanged.

## R0 = 8 plus solid-probe masking (approved and applied)

- Masking: an upper probe whose center voxel, floor((j + 0.5) * 2^(i+1)), is solid gets zero weight. The code upsamples (value * valid) and valid separately, then divides. If all 8 neighbors are solid, the result is zero.
- Check: per-texel error 0.368 (was 0.307), fluence total -0.139 (was +0.007). The texels are now 8x8, so this is a stricter test.
- Picture: L1 0.230 (was 0.410), brightness ratio 0.845 (was 0.711).
- Region values, now vs before vs truth: short front 0.008 / 0.049 / 0; tall front 0.172 / 0.229 / 0.164; floor shadow 0.224 / 0.281 / 0.138.
- Check error by variant (all / near-wall / open):
  - R0=4: exact 0.091 / 0.113 / 0.074; grid 0.307 / 0.265 / 0.338; masked 0.259 / 0.152 / 0.337.
  - R0=8: exact 0.042 / 0.056 / 0.032; grid 0.403 / 0.279 / 0.494; masked 0.368 / 0.203 / 0.489.
- Per-level interpolation attribution (R0=8, open space): level 5 +0.01, level 4 +0.16, level 3 +0.21, level 2 +0.07, level 1 +0.00. Near walls, level 1 adds +0.17.
- No bug found. The chain built from level 1 reproduces the merge exactly. A finer R0 with unchanged probe spacing makes parallax larger relative to the texel size.

## Trilinear (bilinear) fix (approved and applied)

### What the code does now

- `march(scene, a, b)` now marches straight segments from point a to point b. Every segment in a batch gets the same step count, so the longest one steps at most 0.5 voxel.
- `merge(traced, scene)` applies the fix at every level below the top. For each level-i probe p, each direction d and each of the 8 upper probes q, it traces p + t_i d to q + t_(i+1) d. It then adds T times q's merged value for d, pooled over the 4 child directions, and weights by trilinear weight times valid.
- The level-i raw traces (levels 0-4) are no longer used by the merge. They are still saved in reference.pt.
- Plumbing check: the same code with segments ending at p + t_(i+1) d reproduces the old masked merge exactly (check error 0.368, open space 0.488).

### Results, fix vs the last run (R0 = 8, masked plain merge)

| | masked plain | trilinear fix | truth |
|---|---|---|---|
| check per-texel, all | 0.368 | 0.545 | |
| check, near wall (9 probes) | 0.203 | 0.377 | |
| check, open space (55 probes) | 0.489 | 0.668 | |
| fluence total, absolute | 0.140 | 0.085 | |
| picture L1 | 0.230 | 0.269 | |
| picture brightness ratio | 0.845 | 1.097 | |
| short block front | 0.008 | 0.040 | 0.000 |
| tall block front | 0.172 | 0.307 | 0.164 |
| floor shadow in front of short block | 0.224 | 0.538 | 0.138 |
| floor, all | 0.655 | 1.004 | 0.796 |
| back wall | 0.740 | 0.836 | 0.895 |

Fix applied at one level only, plain merge elsewhere (all / near / open):

| level | all | near | open |
|---|---|---|---|
| 0 | 0.368 | 0.203 | 0.488 |
| 1 | 0.444 | 0.382 | 0.490 |
| 2 | 0.385 | 0.204 | 0.518 |
| 3 | 0.414 | 0.218 | 0.558 |
| 4 | 0.409 | 0.214 | 0.553 |

### Why the fix is worse here

No bug was found. The plumbing check passes, and the fix makes things worse at every level. The cause is geometric.

- The fix leaves U, the far light seen from q, unchanged. It only replaces p's straight near segment with segments bent toward q's ray start.
- With r0 = 2, an interval is 2s long, while the far upper neighbor is 1.5s away per axis. So bends reach about 37 degrees.
- A bent segment misses occluders near p, such as a block above a floor point, whenever q's ray clears that occluder. That is why the floor shadows mostly disappear.
- The plain merge catches near occluders with p's own straight segment. Its leak is limited to occluders in the gap between p's interval end and q's interval start.

### Lead: a longer base interval

With r0 = 4 and 5 levels (reach 124 voxels), the masked plain merge gives check 0.199 (near 0.142, open 0.241), down from 0.368. The fix at the same settings gives 0.272.

### Cost

- Merge: 11.7 s (was 0.62 s). Build: 1.56 s.
- MPS driver memory: 2.1 GB after build, 3.1 GB after merge. Process RSS is 1.34 GB.
- reference.pt: 536 MB, unchanged.

### Training-target options (float32, R0 = 8, 6 levels, N = 64)

- Raw straight intervals per level, as saved now: 504 MB of tensors. Each sample is local to its probe and interval. They only feed the plain merge.
- Merged cascades, all levels: 504 MB. Level 0 only: 256 MB. Each value depends on the whole scene along the ray.
- The fix's 8 connecting segments for levels 0-4, plus the top level's raw data: about 3.9 GB (2 GB in float16). Each segment is still local, but it is indexed by (p, d, k).

## Colored (per-channel) transmittance (approved and applied, on top of the trilinear fix)

### What changed

- `scene.py`: sigma is now (N, N, N, 3). Opaque voxels keep SOLID on all channels. A tinted glass cube sits at x 22-30, y 24-32, z 16-24 with sigma (0.3, 0.12, 0.02) per voxel. It absorbs red most, so its shadow is blue. It does not emit, and it has no albedo.
- `cascades.py`: `march` uses per-channel alpha and T and returns (r, g, b, Tr, Tg, Tb). Levels are (D, 6, X, X, X). The merge, with the fix, does L + T * U per channel. Masking skips only opaque voxels, those with all channels at SOLID.
- `reference.py`: the camera DDA stops at the first opaque voxel. On the way it absorbs and picks up emission over the exact path length in each voxel. Each pixel is L_cam + T_cam * shaded. Check probes come from fully empty voxels.

### Verification

- A ray through 8 voxels of glass gives T = exp(-8 sigma) per channel exactly.
- With the glass removed, the per-channel code reproduces the last run exactly: plain 0.368, fix 0.545.
- On the same 64 probes, adding the glass barely changes the check: plain 0.367, fix 0.544.

### Numbers before (fix, no glass) and after (fix, glass)

- Check per-texel: 0.545, then 0.681. The jump comes from a different random probe set, because the glass changed the empty-voxel list. On the same probes it is 0.544. The 64-probe check is therefore noisy by about ±0.15.
- Fluence total: 0.085, then 0.0007 (on the new probe set).
- Picture L1: 0.269, then 0.282. Brightness ratio: 1.097, then 1.103.
- Timings: build 1.56 s, then 1.10 s; merge 11.7 s, then 15.8 s; check 1.77 s, then 2.31 s; camera 0.48 s, then 0.55 s; brute force 112 s, then 149 s.
- reference.pt: 536 MB, then 802 MB. Peak RSS: 1.57 GB.

### Colored shadow (mean irradiance over floor pixels under the glass, x 18-26, z 6-14)

| | r | g | b | b/r |
|---|---|---|---|---|
| truth | 0.240 | 0.429 | 0.543 | 2.26 |
| exact-position cascade | 0.249 | 0.438 | 0.550 | 2.21 |
| trilinear fix (grid) | 0.998 | 0.958 | 0.779 | 0.78 |
| plain merge (grid) | 0.675 | 0.651 | 0.536 | 0.79 |

- Both pictures show a blue shadow. In brute force it is sharp and saturated. In the cascade it is faint and smeared.
- The per-channel math is correct: the exact-position cascade matches the truth.
- Spatial interpolation dilutes the tint. The light reaching the floor passes through the cube at a distance of about 22-35 voxels, which falls in levels 3-4 with probes every 8-16 voxels. An 8-voxel cube gets averaged across them.

## Grotto hero scene (marketing's first export)

### Loading and running it

- `scene.load_npz(path, device)` returns the same dict as `cornell_box`. It asserts that all three arrays are (N, N, N, 3).
- `uv run python reference.py explainer/scenes/grotto_64.npz` writes to `out/grotto_64/`. With no argument it renders the Cornell box into `out/` as before. Nothing in `explainer/` was changed.
- The file checks out: 161,431 opaque, 2,426 translucent, 98,287 empty and 1,208 emissive voxels. All emissive voxels are opaque. There are no NaNs and no partly opaque voxels.

### Without the bounce

This was rendered with a scratch driver. The pictures are in `out/grotto_64_nobounce/`.

- Check: per-texel 0.540, fluence total 0.017. All 64 probes are lit.
- Picture: L1 0.220, brightness ratio 1.027.
- Timings: build 1.1 s, merge 15.6 s, brute force 148 s.

### With the bounce

The pictures and data are in `out/grotto_64/`.

- Bounce field (a): surface relative error 0.139, total ratio 1.03. Translucent relative error 0.207, total ratio 0.93.
- Pass 2 (b): check per-texel 0.418, fluence total 0.005. Picture L1 0.157, brightness ratio 0.989.
- Timings: about 193 s in total, of which brute force is 149 s. reference.pt is 805 MB.

### Problems with the scene

- **Framing.** The camera (eye at (32, 32, -64), 50 degree field of view) sees the round cave mouth from far away. 63% of the hits land on the outer rock face at z < 4. Suggestion: move the eye to about z = -40, so the mouth (radius about 21 voxels) fills the frame, or put the eye just inside the mouth.
- **Emission balance.** The light falls into four groups, by color and by the number of exposed faces:
  - magenta (5.7, 0.9, 4.5): 595 voxels and 533 exposed faces. It gives about 70% of the red light and tints the whole cave magenta.
  - sky (9, 11.25, 15): 294 voxels and 84 exposed faces.
  - cyan (0.6, 5.1, 4.5): 136 voxels and 64 exposed faces.
  - orange (6, 3.6, 0.9): 183 voxels but only 18 exposed faces. It is mostly buried inside rock, so it barely shows.
- **Suggested emission:** magenta at about one third, (1.9, 0.3, 1.5); cyan doubled, (1.2, 10, 9); sky unchanged. The orange emitter needs geometry exposed rather than a brighter value: 165 of its 183 voxels are hidden.
- **Exposure.** At the 99th-percentile exposure of the diffuse pixels, all emissive pixels clip. The emitters render about 10 times brighter than the 99th-percentile surface.

## One bounce, with scattering in translucent voxels (approved and applied)

### What the code does

- Pass 1 builds and merges the cascade with the scene's own emission.
- `bounce()` turns pass 1 into extra emission per voxel:
  - Opaque voxel: albedo times the mean E over its faces that border empty voxels, divided by pi. Each face's E comes from the empty neighbor's level-0 probe with the cosine weights for that face's normal. This is marked `shortcut:` in the code, because the emission is isotropic per voxel.
  - Translucent voxel: albedo times fluence over 4 pi, taken at its own level-0 probe.
- Pass 2 uses the original emission plus the bounce. The check, the camera, brute force and reference.pt all come from pass 2.
- reference.pt saves `scene.emission` as the full pass-2 field, plus `scene.direct_emission` as the scene's own emission.

### Why the translucent form is consistent

With sigma as total extinction and albedo as the single-scattering albedo, the source term is dL/ds = sigma (S - L) with S = albedo * fluence / 4 pi. Integrated over one step, it gives T (1 - exp(-sigma dt)) S. That is exactly the march's L += T * alpha * emission with emission = S. The glass cube now has albedo 0.9, so it scatters.

### Cornell results

- (a) Bounce field against brute force, with 16,384 rays per face or voxel:
  - Surfaces, 48 voxels: relative error 0.260, total ratio 1.13. 7 voxels get no light in brute force but some in the cascade. That is leaking.
  - Translucent, 16 voxels: relative error 0.063, total ratio 0.99.
- (b) Pass 2 against its own emission field, before (RGB transmittance run) and after:
  - Check per-texel: 0.681, then 0.511. Fluence total: 0.0007, then 0.010.
  - Picture L1: 0.282, then 0.206. Brightness ratio: 1.103, then 1.093.
- Pictures: the ceiling and the block faces are lit, and the glass glows faintly, brightest on top, in both renders. The block undersides sit on the floor, so the camera cannot see them.
- Timings: pass 1 at 1.1 + 15.7 s, bounce 0.4 s, bounce check 4.7 s, pass 2 at 1.0 + 16.0 s, check 2.4 s, brute force 151 s. About 196 s in total.
- reference.pt: 805 MB. Peak RSS: 1.68 GB.

## Grotto re-export (rebalanced emission, reworked geometry, eye key)

### Code changes

- `load_npz` returns `eye` (shape (3,), voxel units) when the file has it. `camera_hits` uses `scene["eye"]` when present and the Cornell eye (32, 32, -64) otherwise.
- The camera's voxel walk now starts one voxel before the ray enters the grid, capped at t = 60. Starting at t = 60 only worked for an eye 64 voxels away.
- The cap keeps the Cornell view bit-identical. Without it, 258 edge-grazing Cornell pixels (0.4%) picked a different voxel through float rounding. I checked that all six camera outputs are equal to the old code.

### New file

- 165,662 opaque, 2,425 translucent, 94,057 empty and 1,231 emissive voxels. All emissive voxels are opaque, and nothing is non-finite. The eye is (32, 20, -20).

### Render (current code: trilinear fix, RGB, one bounce)

- Picture: L1 0.172, brightness ratio 1.058. Check: per-texel 0.497, fluence total 0.033.
- Bounce field (a): surface 0.199 (total ratio 1.005), translucent 0.100 (total ratio 0.996).
- Timings: pass 1 at 1.2 + 16.0 s, pass 2 at 1.0 + 15.9 s, brute force 137 s, about 182 s in total. reference.pt is 805 MB.

### Framing

- Every pixel hits geometry. 8.5% of hits are at z < 4. These are the near rim of the cave mouth (the dark blocks in the bottom corners), no longer the outer face that filled 63% of the old frame.

### Share of direct light on the visible surfaces, by emitter group

| group | emission | voxels | exposed faces | share (r / g / b) | total |
|---|---|---|---|---|---|
| cyan | (1.2, 10.2, 9.0) | 139 | 101 | 0.05 / 0.58 / 0.47 | 0.36 |
| magenta | (1.9, 0.3, 1.5) | 595 | 670 | 0.48 / 0.08 / 0.39 | 0.32 |
| orange | (4.0, 2.4, 0.6) | 203 | 258 | 0.43 / 0.28 / 0.07 | 0.26 |
| sky | (9.0, 11.25, 15.0) | 294 | 84 | 0.04 / 0.06 / 0.07 | 0.06 |

The balance is now reasonable: no group dominates. The sky contributes little, because few of its faces are exposed.

### Clipping, at exposure = 99th percentile of the diffuse pixels

| pixels | share of frame | any channel clips | all channels clip (white) | peak / exposure |
|---|---|---|---|---|
| emissive | 8.1% | 100% | 30% | 19 |
| seen through a crystal | 21.5% | 14.6% | 0.3% | 15.5 |
| other diffuse | 70% | 0.8% | 0% | 3.2 |

- Within the crystal pixels, the crystal's own glow is above the exposure for only 2.1%. Most of their clipping comes from emitters seen through the crystals.
- Hard per-channel clipping also shifts hue. A saturated cyan or magenta clips one or two channels first, so it washes toward pastel or white.

### Suggested exposure (not applied)

- Keep the exposure anchored on the diffuse 99th percentile.
- Replace the per-channel hard clip with a hue-preserving soft curve on luminance. For example, use extended Reinhard, Y' = Y (1 + Y / W^2) / (1 + Y), with a white point W of about 20 times the exposure (the emitter peak). Then scale RGB by Y' / Y and apply gamma.
- Where a channel still exceeds 1 after that, blend toward white only by the excess. This keeps crystals and emitters saturated and reserves white for the brightest cores.
- Exposing emitters separately would keep them from clipping too. But it breaks the link between an emitter and the light it casts, which is the point of the explainer, so I'd avoid it.

## Soft tone curve for display (applied)

- `save_png` now exposes by the same scale as before, which is the 99th percentile of the diffuse cascade pixels. It then applies extended Reinhard on Rec. 709 luminance with white point W = 20: Y' = Y (1 + Y / W^2) / (1 + Y). RGB is scaled by Y' / Y, then clamped to [0, 1] and given gamma 1/2.2.
- Both pictures use the same scale and the same curve. The L1 and brightness-ratio numbers are still computed on linear values. Only the display changes.
- The real PNGs update on the next full run. Re-rendering both scenes takes about 3 minutes each, mostly brute force.

### Cascade-only grotto preview

The preview is in the scratchpad, not in the repo.

- The orange and cyan emitters and crystals keep their hue instead of turning white. Diffuse surfaces barely change: median display luminance goes from 0.105 to 0.095.
- Limitation: the magenta areas still clip. Magenta has very low luminance, because its green is tiny, so the luminance curve barely compresses it while its R and B exceed 1. After the curve, 97.5% of emissive pixels still have a channel above 1, and 7.9% of all pixels do.
- A possible follow-up, not applied: drive the curve by max(R, G, B) instead of luminance, or by a blend of the two. Saturated low-luminance colors would then compress too.

### Tone curve driven by max(R, G, B) (applied, replaces the luminance version)

- `save_png` now drives the extended Reinhard curve by Y = max(R, G, B) after exposure, with W = 20. It scales RGB by Y' / Y. This is the only mode.
- Cascade-only grotto preview: 0% of emissive pixels and 0% of all pixels have a channel above 1, against 97.5% and 7.9% with the luminance version. Magenta now reads as saturated pink instead of washed out.
- Nothing clips as long as the brightest channel stays below W = 20 times the exposure. The grotto's peak is 19.3 times the exposure, which is close to that limit.
- Mid tones get slightly darker: the median max-channel of the diffuse pixels drops from 0.148 to 0.129 before gamma, about 6% darker after gamma.
- The PNGs in out/ update on the next full run.

## Hero room render (explainer/scenes/room_64.npz)

- Rendered from the scene's own eye, (32, 10.8, 0.4), which sits inside the grid. The camera walk starts at the eye, because the start clamps to t = 0. The eye's voxel is empty. No pitch was added.
- Scene: 154,294 opaque voxels, 0 translucent, 2,100 emissive. Pillar emission is color times 3, as exported. The tone curve and the 99th-percentile exposure handle the brightness, so I left the strength alone.
- Results: check 0.373, picture L1 0.123, brightness ratio 1.056. The bounce check on surfaces gives 0.153, with total ratio 1.09. One voxel is an outlier with per-voxel error 351, a voxel that brute force sees as nearly dark.
- Run time 155 s, of which brute force is 109 s. Peak RSS 1.2 GB.

## Brute-force cache

- The brute-force irradiance is cached in out/<scene>/brute_force.pt as a key plus the linear irradiance of the diffuse pixels.
- The key is a SHA-256 of exactly what `brute_irradiance` reads: the lit emission (scene emission plus bounce), sigma, the camera's last-empty voxel indices, the normals, the diffuse mask, and the ray count. The camera arrays cover the eye and the image size.
- Hashing the lit emission, not only the scene file, matters. The bounce field is computed by the cascade, so the truth for pass 2 changes whenever the merge or the intervals change. A key on the scene file alone would then silently reuse stale truth.
- The bounce turned out bit-deterministic across runs, so the key is stable and the cache hits.
- `--rebuild-truth` forces a recompute. The tone curve, the exposure and the PNGs are all downstream of the cache.
- Grotto check: a fresh run, a cached run, then another fresh run. The two fresh irradiances are bit-equal, and both PNGs from the cached run are bit-equal to the fresh run's.
- Grotto timings: fresh 180 s and 184 s (brute force 138 s and 141 s). Cached 42.4 s, of which the two merges are 15.7 s and 16.0 s.

## Plain merge with r0 = 4 and 5 levels (applied, replaces the trilinear fix)

### Why the trilinear fix was dropped

- The fix bends each probe's near segment toward one of the 8 upper probes. With r0 = 2 the bend reaches about 37 degrees, so near segments slip around occluders close to the probe.
- That made it worse than the plain merge it was meant to improve: check error 0.368 plain against 0.545 with the fix. On the Cornell floor shadow in front of the short block, the fix gave 0.538 against truth 0.138.
- The connecting-segment code is deleted, not kept behind a flag.

### What the merge does now

- Pool the 4 child directions, upsample trilinearly with `align_corners=False`, and keep solid-probe masking: upsample value times valid and valid separately, then divide. Then L + T * U.
- Per-channel transmittance, the one bounce, R0 = 8 and the max-channel tone curve are unchanged.
- INTERVAL0 = 4 and LEVELS = 5. The total reach is 124 voxels, down from 126, which is still past the grid diagonal of 111.
- Checked against the explicit masked trilinear formula from the old code on 200 random probes: max difference 2.4e-7.
- The brute force's ray length comes from the reach, so it is now 124. The ray length and step were added to the cache key, so a reach change can't reuse stale truth.

### Cache behavior

- The truth did not hit the cache after this change, and should not have. Pass 2's emission includes the bounce, and the bounce is computed by the cascade, so changing the merge changes the field the brute force renders. The reach change alone would also have caused a miss.

### Results, both with the bounce

| | Cornell before | Cornell now | Grotto before | Grotto now |
|---|---|---|---|---|
| Check, per-texel error | 0.511 | 0.228 | 0.497 | 0.202 |
| Fluence error, total | 0.010 | 0.086 | | 0.005 |
| Picture L1 | 0.206 | 0.176 | 0.172 | 0.096 |
| Brightness ratio, cascade over brute | 1.093 | 0.871 | 1.058 | 1.007 |
| Bounce surface error | 0.260 | 0.203 | 0.199 | 0.112 |
| Bounce surface total ratio | 1.13 | 0.84 | | 0.99 |
| Merge time per pass | 16 s | 0.95 s | 16 s | 0.92 s |
| Total run time, fresh truth | 196 s | 159 s | 182 s | 147 s |

- Peak RSS is 1.67 GB for both scenes. A cached run should now take about 12 s instead of 42 s, since the merges dropped by about 15 s each. That is estimated, not yet measured.

### Regions on Cornell, direct light only

Mean irradiance (r, g, b) over 200 surface pixels, with truth from 128 x 128 full rays.

| Region | Plain merge now | Truth | Fix (old) |
|---|---|---|---|
| Floor shadow in front of short block, red | 0.107 | 0.138 | 0.538 |
| Tall block front, red | 0.174 | 0.164 | 0.307 |
| Short block front, red | 0.003 | 0 | 0.040 |
| Open floor, red | 0.510 | 0.672 | |
| Glass shadow on the floor, b/r | 1.06 | 2.26 | 0.78 |

- The shadows now sit close to truth instead of being washed out. The glass tint is better than before (1.06 against 0.78) but still well under truth's 2.26. The tint is still diluted by spatial interpolation.

### Open item

- Cornell now reads dark rather than bright. The brightness ratio is 0.871, the open floor is 24% under truth, and the bounce totals 0.84. The grotto does not show this (ratio 1.007). I have not looked into it yet. A first guess is the masking at the floor and walls: with the wider level-0 interval, more of the upsampled light comes from upper probes, and some sit inside the 2-voxel walls.

## Room replaces the grotto as the second scene

- The user asked to stop using the grotto and use the hero room (explainer/scenes/room_64.npz) instead. From here on, results are reported for Cornell and the room.
- The grotto's outputs in out/grotto_64/ are still on disk and are no longer updated.

### Room with the plain merge, r0 = 4 and 5 levels

| | Old merge (trilinear fix) | Plain merge |
|---|---|---|
| Check, per-texel error | 0.373 | 0.181 |
| Fluence error, total | 0.079 | 0.038 |
| Picture L1 | 0.123 | 0.085 |
| Brightness ratio, cascade over brute | 1.056 | 1.002 |
| Bounce surface error | 0.153 | 0.089 |
| Merge time per pass | 16 s | 0.9 s |
| Total run time, fresh truth | 155 s | 118 s, of which brute force is 106 s |

- The room has no translucent voxels, so the translucent bounce line prints nan. That is expected.
- The room doesn't show Cornell's darkening: its brightness ratio is 1.002.

## High-resolution pictures on the coarse light grid

### What it does

- `reference.py explainer/scenes/room_64.npz --fine explainer/scenes/room_256.npz` runs the usual pipeline, then renders out/room_64/cascade_hires.png. The picture is 1024 x 1024 by default, set by `--res`.
- The light grid is unchanged: 64^3 cascades from room_64.npz, with the plain merge, r0 = 4 and 5 levels.
- The picture geometry is room_256.npz, written by the existing voxelizer: `blender -b explainer/scenes/room.blend --python explainer/scenes/voxelize.py -- 256 explainer/scenes/room_256.npz`. That takes 7 s.
- Alignment: the voxelizer puts voxel j at [j h, (j + 1) h] with h = domain / n, measured from the same origin. So the grids line up whenever the sizes divide. The run asserts that 256 is a multiple of 64, and that the fine eye equals 4 times the coarse eye. It does: (128, 43.2, 1.6) against (32, 10.8, 0.4).
- The camera is the same DDA, now sized by the grid it runs on, with the same eye and field of view. It also returns the exact hit point.
- Lighting at a fine hit:
  - Take the hit point in coarse units and push it half a coarse voxel out along the face normal.
  - Interpolate the level-0 merged cascade there trilinearly with `grid_sample`, cosine-weighted for that normal.
  - Probes in opaque coarse voxels get zero weight and the rest are renormalized, the same masking as the merge.
  - The cascade is cosine-weighted per normal before interpolating, so only 18 channels are sampled, not 64 directions times 3.
- Emissive fine voxels show the fine scene's own emission, as in the low-res picture. The exposure is the low-res cascade picture's scale, and the tone curve is the same.
- Skipped: translucent voxels along a fine camera ray get only their own emission, not scattered light. The room has no translucent voxels. This is marked with a `shortcut:` comment in `hires`.
- No brute force runs at high resolution. Error numbers still come from the 256 x 256 run on the 64^3 geometry.

### Checks

- `grid_sample` orientation and alignment: sampling at probe centers returns the probe values exactly, and a quarter-voxel offset gives the expected 0.75 / 0.25 blend.
- The camera now stops once every ray has hit or left the grid. Cornell's cascade.png and brute_force.png are bit-identical to the previous run.

### Timings and memory, room

- Hires picture at 1024^2: 2.5 s. The fine camera stops early, long before its 1,536-step limit.
- Whole run with cached truth, including the low-res picture: 13.8 s. A cached Cornell run takes 11.7 s.
- Peak RSS 2.1 GB, and MPS driver memory 5.4 GB at the end of the run.

### Where fine detail gets lit wrong

Method (scratchpad diag15.py and diag16.py):

- Direct light only, so the bounce doesn't enter the comparison.
- Truth is a brute force in the fine 256^3 geometry at every 4th pixel of the 1024 picture: 46k diffuse pixels with 256 cosine rays each, so about 6% noise per pixel.
- The baseline runs the same lookup and truth on the 64^3 geometry at 256^2. It separates what the fine geometry adds from what the cascade already gets wrong.

| Surface | Share of pixels | 64^3 geometry: rel L1, cascade / brute | 256^3 geometry: rel L1, cascade / brute |
|---|---|---|---|
| All diffuse pixels | 100% | 0.180, 1.03 | 0.222, 1.12 |
| Blockers (albedo 0.75), mostly camera-facing | 42% | 0.235, 1.01 | 0.294, 1.20 |
| Copper ceiling and pipes | 27% | 0.163, 1.04 | 0.232, 1.15 |
| Floor | 28% | 0.172, 1.03 | 0.187, 1.08 |
| Ceiling underside | 2% | 0.186, 1.05 | 0.186, 1.00 |

By how the fine hit relates to the coarse grid:

| Fine-grid case | Share | rel L1 | cascade / brute |
|---|---|---|---|
| Hit voxel's coarse voxel is opaque | 63% | 0.213 | 1.11 |
| Hit voxel's coarse voxel is empty: the detail doesn't exist in the light grid | 37% | 0.246 | 1.14 |
| Lookup point lands inside a coarse solid | 3% | 0.331 | 1.24 |
| Lookup is mostly masked, interpolation weight under 0.5 | 0.8% | 0.516 | 1.29 |

- The fine geometry adds about 0.04 of relative L1, and it leans bright: the cascade over brute ratio goes from 1.03 to 1.12. That is light leaking onto fine surfaces.
- The leak concentrates where the fine surface and the coarse grid disagree:
  - Blocker edges and fins thinner than a coarse voxel. Blockers are as thin as 0.25 coarse voxels in the fine grid, against 1 in the coarse one.
  - The copper pipes on the ceiling, which are thin.
  - Lookups that land inside coarse solids or are mostly masked. These are only 4% of pixels, but they carry the worst errors.
- Big flat surfaces such as the floor and the ceiling underside barely change.

### A larger leak that is not caused by the fine geometry

- The camera-facing fronts of the blockers and of the front ceiling beam come out at least 4 times too bright in the error map. The same faces are just as bright in the 64^3 baseline, so the leak is not from the fine geometry.
- These faces are in shadow in truth, with the lit pillars behind the walls. The walls are about 2 coarse voxels thick in z, which matches level 1's probe spacing.
- Probable cause: the merge's trilinear upsampling pulls in upper-level probes from behind the wall. Masking only drops probes whose center is inside the solid. I have not tested this.
- They are dark faces, so the share of total light is small, but the error is visible as a lift in the shadows.

## Mesh pictures: Blender G-buffer shaded by the 64^3 cascade

### Pipeline

1. `blender -b explainer/scenes/room.blend --python gbuffer.py -- explainer/scenes/room_64.npz out/room_64/gbuffer.exr 2048` renders a G-buffer with Cycles: Position, Normal, Diffuse Color and Emission. It uses 1 sample, a 0.01-pixel box filter and no bounces, so each pixel is one ray through its center.
2. `reference.py explainer/scenes/room_64.npz --gbuffer out/room_64/gbuffer.exr` shades it and writes out/room_64/cascade_mesh.png, with the same exposure and tone curve as the other pictures. It can run together with `--fine`, and cascade_hires.png stays for comparison.

### Grid mapping

- gbuffer.py uses voxelize.py's mapping: renderer (x, y, z) = Blender (x, z, y) / h, with h = domain / 64 = 0.125.
- It asserts the mapping on the eye and on the centers of all 20 pillars and blocker walls. Each must land in an emissive or opaque voxel of room_64.npz with the matching emission or albedo. All pass.
- h travels to reference.py in the EXR's Note header.

### Camera

- Blender's camera is the scene camera: the same eye, looking along +z (Blender +y), 50 degrees across a square frame. The script asserts the rotation and the angle.
- Remaining differences:
  - Blender's near clip is set to 0.001 units.
  - Blender sees the true mesh, so silhouettes and curved surfaces differ from the voxels.
  - Geometry past the grid would be blacked out. The pipes extend 0.5 units past the domain, but no visible pixel lands outside the grid.
- Blender's camera can tilt, which would give the low, looking-up view. The mesh shading works for any view, because the lighting is looked up by position. The voxel pictures and the brute-force truth would need a pitch added to `camera_hits`. Not done; the framing is unchanged.

### Shading

- pixel = emission + albedo * E(p + 0.5 n, n) / pi, with p and n converted to coarse grid units.
- E is the level-0 cascade interpolated trilinearly with the same valid-probe masking, then cosine-weighted for the smooth normal n.
- The axis-only weights don't cover arbitrary normals. So `cosine_table` precomputes the 64 texel weights for normals on a 64 x 64 octahedral map, from 4M Monte Carlo directions, and each pixel samples it bilinearly.
  - Check: at the 6 axis normals the table matches `weights()` with sums within 0.16%. At 200 random normals, the per-texel L1 error is 0.5% median and 2.2% max, and the sums stay within 0.2% of pi.
- Materials: the Principled BSDF's specular layer scales the Diffuse Color pass by a view-dependent Fresnel term, which gave thousands of distinct "albedos". gbuffer.py sets Specular IOR Level to 0 in memory, so the pass is exactly lf_color: 6 values.
- Normals: cylinders are set smooth, with edges sharper than 40 degrees kept sharp, so caps and box corners stay crisp. This is in memory only, and the .blend is untouched.
- Normals are not flipped toward the camera. The meshes are closed and the camera is outside them. The 3,611 pixels (0.09%) whose normal faces away are smooth normals at grazing silhouettes, and flipping them would point them inward.
- Translucent and glass surfaces: the room has none. A crystal would shade as diffuse with its base color, without transmission. Marked with a `shortcut:` comment.
- Anti-aliasing: the G-buffer is 2048^2 and the shaded result is averaged 2 x 2 down to 1024^2. It stayed cheap, so it's on.
- EXR reading: installing the OpenEXR package was blocked, so `read_exr` is a small numpy reader. It handles the uncompressed, 32-bit float, single or multipart scanline layout that gbuffer.py writes. The file is 269 MB at 2048^2 because it's uncompressed.

### Timings

- Blender G-buffer at 2048^2: 2.6 to 2.8 s wall clock, including startup.
- Mesh shading (EXR read, lookup, 2 x 2 average): 1.9 s.
- Whole room run with cached truth, the voxel hires picture and the mesh picture: 16 s. Peak RSS 2.15 GB, MPS driver memory 5.4 GB.

### Leaks and seams on the mesh

Same method as the voxel hires check: direct light only, with truth brute-forced in the 256^3 voxels at every 8th G-buffer pixel. Each truth ray starts one fine voxel out along the smooth normal, with 256 cosine rays around that normal. 88 pixels whose start fell inside a fine solid were skipped. The truth geometry is voxels while the shading geometry is the mesh, so differences of up to about a fine voxel are expected. (This check ran before the normal flip was removed, which affects under 0.1% of pixels.)

| | rel L1 | cascade / brute |
|---|---|---|
| 64^3 voxel geometry, baseline | 0.180 | 1.03 |
| 256^3 voxel geometry | 0.222 | 1.12 |
| Mesh, all diffuse pixels | 0.181 | 1.05 |
| Mesh, blockers | 0.189 | 1.00 |
| Mesh, copper pipes | 0.170 | 1.06 |
| Mesh, floor | 0.186 | 1.08 |
| Mesh, lookup point in a coarse solid (1.2%) | 0.201 | 1.02 |
| Mesh, mostly masked lookup (0.5%) | 0.293 | 0.90 |

- The mesh is nearly as accurate as the 64^3 baseline, and much better than the 256^3 voxels.
- Most of the fine-voxel leak came from staircase normals. On a rotated wall the voxel steps have axis normals pointing along the wall, so the half-voxel push slid along the wall instead of out of it. The smooth normal points straight out. The mid-distance blocker faces that were red in the voxel error map are clean on the mesh.
- What remains is the cascade's own leak, already in the 64^3 baseline. The two nearest blocker fronts and the front pipe come out at least 4 times too bright where truth is in shadow, with the lit pillars behind them.
- Seams: none visible. Cylinder caps, box corners and pillar-pipe intersections shade cleanly, and the 2 x 2 average smooths silhouettes.

## 256^3 voxel picture removed (final render: 64^3 light grid plus the Blender mesh picture)

- The user approved dropping the fine voxel picture. Removed:
  - `hires` and the `--fine` flag in reference.py;
  - the hit-point return of `camera_hits`, which only `hires` used;
  - explainer/scenes/room_256.npz and out/room_64/cascade_hires.png;
  - the scratch leak checks that brute-forced through the 256^3 grid.
- Kept:
  - gbuffer.py, `--gbuffer` and `cosine_table`;
  - voxelize.py taking any N;
  - `camera_hits` sized by its own grid, with the early stop;
  - the 64^3 voxel picture and its brute-force truth, which stay the error measure.
- **The mesh picture no longer has its own truth.** Its leak numbers above (rel L1 0.181, cascade / brute 1.05 against the 256^3 voxels) are history from a check that no longer exists. Errors are now measured only on the 64^3 voxel picture.
- Re-run on the room after the removal: 15.5 s with cached truth, mesh shading 1.9 s, peak RSS 1.66 GB. Check 0.181, picture L1 0.085, brightness ratio 1.002, all unchanged. cascade.png is bit-identical to the previous run.
- cascade_mesh.png differs from the previous run in one pixel, by one level out of 255. `cosine_table` uses `index_add_` on the GPU, which sums in a nondeterministic order, and the table varies by about 3e-7 relative between runs. Harmless for the picture.

## Speed rule, flags and caches

### Rule (from the user)

- Everything in this project runs fast, tests and renders alike.
- Brute force is slow, so it runs only when we truly need a fresh accuracy number: a new scene, or a change to the method (merge, intervals, bounce). Look-only, camera and mesh-picture changes never need it.

### Flags of reference.py

| Flag | What it does |
|---|---|
| `scene.npz` | The scene. Cornell box if left out. Outputs go to out/<scene>/. |
| `--truth` | Compute the brute-force truth and the bounce check if no cached truth matches, then cache the truth. |
| `--rebuild-truth` | Recompute the truth even if a cached one matches. |
| `--gbuffer path` | Shade a Blender G-buffer (from gbuffer.py) to cascade_mesh.png. |
| `--res` | Size of the mesh picture, 1024 by default. The G-buffer must be a multiple of it. |

### What a default run does

- **Truth.** It never computes brute force. If out/<scene>/brute_force.pt matches the current key, it loads it and prints the picture L1 and brightness ratio, and writes brute_force.png. Otherwise it prints one line saying there are no error numbers and that `--truth` computes them. An older brute_force.png may then still be on disk from an earlier run.
- **Bounce check.** It runs only with `--truth`, because it is a brute force too (16,384 rays for each of 64 voxels, about 4 to 6 s).
- **64-probe check.** It stays on: 0.55 s.

### Light-grid cache

- out/<scene>/light_grid.pt holds level 0's merged radiance (200 MB) and the bounce field. That is everything the check, the pictures and the truth key read.
- The key hashes the scene arrays, RES0, INTERVAL0, LEVELS and STEP, and the source of cascades.py and of `bounce`. Any edit to cascades.py, even a comment, rebuilds the grid, which takes about 5.4 s.
- reference.pt (the traced levels) is written only when the grid is rebuilt. Otherwise the one on disk already matches.
- Outputs are bit-identical between a run that builds the grid and one that loads it (checked on cascade.png and brute_force.png).

### Cosine table made cheaper

- `cosine_table` took 1.4 s per run. It is now 32 x 32 normals from 2M samples instead of 64 x 64 from 4M, and takes 0.19 s.
- Per-texel L1 against a 16M-sample reference: median 0.7% (was 0.4%), max 4.6% (was 2.1%). The worst case is near the octahedral folds.
- Effect on cascade_mesh.png: 0.2% mean change, at most 3 levels out of 255.

### Run times, room, with the cached truth present

| Run | In the script | Wall clock |
|---|---|---|
| Before these changes | 15.5 s | about 18 s |
| Default, light grid rebuilt | 9.8 s | 12.6 s |
| Default, light grid cached, with the mesh picture | 2.4 s | 5.2 s |
| Default, light grid cached, no truth on disk, no mesh picture | 2.0 s | |

- The mesh-picture-only re-render is that same cached run, so 2.4 s in the script. The mesh shading itself takes 0.64 s, of which reading the 269 MB EXR takes 0.07 s.
- About 2.8 s of every wall-clock time is Python and torch starting up.
- What remains in a cached run: weights 0.55 s, check 0.55 s, camera 0.35 s, mesh 0.64 s, loading the scene and the grid.

## Mesh picture tilted up 20 degrees

- `gbuffer.py ... --pitch 20` tilts the Blender camera up about its own x axis, in memory only. The default is 20 degrees. The eye and the 50 degree field of view are unchanged, and the .blend is not saved.
- Only the mesh picture tilts. The 64^3 voxel picture keeps the straight-ahead view, so the cached brute-force truth stays valid and the error numbers still come from that view (L1 0.085, brightness ratio 1.002). No `--truth` run was needed.
- At 20 degrees, no visible mesh pixel falls outside the 64^3 grid. 10.05% of pixels are background (9.95% before the tilt). The top of the frame is all ceiling, so that background is the band past the room's open back, between the pipes and the blockers.
- Times: Blender G-buffer at 2048^2, 5.2 s wall clock (2.6 to 2.8 s on earlier runs). Shading 0.64 s, and the whole reference.py run with the cached grid and truth 2.9 s.

## Lowered ceiling, pipes with 2 air voxels of clearance (2026-12-12)

- The modeler lowered the ceiling to 3.375 units, on a voxel boundary at 64, and moved the pipes down. Their tops now sit at least 0.25 units, 2 voxels, below the ceiling. The eye and the grid mapping are unchanged, and gbuffer.py's mapping checks pass.
- gbuffer.py's `--pitch` default is back to 0, a level camera, per the user.
- The caches behaved as designed:
  - The light-grid key caught the scene change and rebuilt the grid.
  - The brute-force key didn't match the new lit field, so no stale truth was loaded and the run printed the "no error numbers" line.
  - No `--truth` run was done, so there are no error numbers for the new room. out/room_64/brute_force.png and brute_force.pt were from the old geometry; the user had them deleted.
- Check on the new room: per-texel error 0.195, fluence total 0.017. Background is 6.5% of the mesh picture, and no geometry falls outside the grid.
- Times: G-buffer 2.7 s. Run with the grid rebuilt: 13.5 s in the script and 15.9 s wall clock. The builds were slower than in earlier runs (3.1 s and 2.5 s against 1.8 s and 1.6 s), which may be other load on the GPU. Run with the grid cached: 2.7 s in the script and 4.7 s wall clock.
- Ceiling blotches: much reduced. The level view shows only a strip of ceiling, so I also rendered a 20 degree tilted view in the scratchpad, without changing the default. The old room's dark streaks along every pipe are gone, and the ceiling reads as a smooth gradient. A soft dark patch remains around the X where the pipes cross, plus some shading along the right-hand pipe. Some of that may be real shadow from the pipes. Without a `--truth` run on the new room, I can't separate real shadow from interpolation error.

## Per-pixel level 0 for contact shadows (near field)

### Why

- Objects looked like they floated. One coarse probe per cell can't see the dark gap where a pillar or blocker meets the floor. Those contact shadows live inside level 0's interval, the first INTERVAL0 = 4 coarse voxels.

### Method (`NearField` in reference.py)

1. Each shaded point traces K short rays from p + eps n. The rays are cosine-distributed over the hemisphere of the normal, stratified on an s x s grid (K = s^2), with a random turn per point. They run out to 4 coarse voxels.
2. Rays walk an occupancy grid exactly (Amanatides-Woo, `first_hit`), skipping the start voxel.
   - A hit returns the hit voxel's direct emission plus the pass-1 bounce there. That is the same source the march uses.
   - For a fine grid, the bounce is interpolated trilinearly over the coarse voxels that carry bounce, so a fine hit near a cell edge doesn't average in zeros from inside a solid. At 64^3 this is exactly the voxel's lit emission.
3. A ray that gets out reads the merged level 0 at its end point, in its own direction (`far_light`). That is trilinear in space with opaque probes masked out, and bilinear over the 8 x 8 octahedral texels, with mirrored neighbors across the map's edges.
   - Check: at probe centers and texel-center directions it returns level 0 exactly (max difference 0).
4. E = (pi / K) sum L, and pixel = emission + albedo E / pi.
   - Constant check on open floor, where no ray hits anything: near field over the old cosine-weighted probe lookup = 1.029 in total, and near field = far-only exactly, so no ray hits its own surface.
- Mesh picture:
  - Occupancy comes from occupancy.py, a new Blender script that runs voxelize.py's `voxelize(512)` and keeps one byte per voxel: 0 empty, 1 + palette index for opaque. It is out/room_64/occupancy_512.npz, 426 KB. At 512, coarse opaque cells are 99.4% filled and coarse empty cells 0.9%.
  - eps = 1.5 fine voxels.
  - K = 16 per G-buffer pixel at 2048^2, so 64 rays per output pixel after the 2 x 2 average.
  - New flag: `--occupancy`. reference.py refuses an occupancy grid older than the scene .npz.
- Voxel picture: the same near field on the 64^3 grid itself, the geometry its brute force sees, with K = 64 and eps = 0.001 from the exact hit point. `camera_hits` returns the hit point again for this.
- shortcut: translucent voxels count as empty inside INTERVAL0, so glass doesn't tint the near field. The room has none. Cornell's glass is affected.

### The truth now measures at the surface

- The brute-force truth used to measure irradiance at the center of the empty voxel in front of the hit face, half a voxel off the surface, the same point as the old probe lookup. That blurs exactly the contact shadows the near field adds.
- Measured against that old truth, the near field looked worse: L1 0.143 against 0.096. Evaluated at the truth's own point, it matched the old method (0.098).
- The truth now starts 0.001 voxels outside the exact hit point. The origin is in its cache key. Recomputed once on the room: 111.6 s.
- `check_bounce` still measures its brute force at voxel centers, as before. A slip during this change briefly fed it voxel corners. That is fixed, and it reads 0.085 again.

### Results, room, against the surface truth (voxel picture)

| Region | Pixels | Before: probe lookup | After: near field, K = 64 | After: near field, K = 1024 |
|---|---|---|---|---|
| Full picture, diffuse | 51,056 | 0.119 (ratio 1.013) | 0.098 (ratio 1.029) | 0.078 (ratio 1.029) |
| Contact region | 7,156 | 0.107 | 0.088 | 0.068 |
| Floor within 2 voxels of an object base | 3,752 | 0.104 | 0.080 | 0.057 |
| Object sides up to 2 voxels above the floor | 3,404 | 0.116 | 0.112 | 0.101 |

- Values are relative L1. The contact region is floor pixels within 2 voxels sideways of an object's base, plus object side faces whose empty voxel is at most 2 voxels above the floor top.
- The near field cuts error everywhere, most of all on the floor around bases. With K = 64, part of the remaining error is ray noise.
- Per-pixel noise (two seeds compared): K = 16 14%, K = 64 5%, K = 256 1.6%. Stratification beats 1 / sqrt(K).
- The 64-probe check is unchanged at 0.195. It measures the merged grid, not the pictures. Bounce check 0.085.
- The mesh picture has no truth of its own. The side-by-side in out/room_64/pillar_bases_before_after.png (top before, bottom after) shows dark contact lines along the blocker bottoms, and tighter light pools at the pillar bases. There's visible grain at 64 rays per pixel. I see no stair-steps from the 512 grid along the contact lines.

### Timings

- Near field: voxel picture 0.29 s (256^2, K = 64). Mesh picture 9.3 s, including the EXR read: 2048^2 with K = 16, about 47M rays at about 200 ns each.
- A run with the cached grid, cached truth and the mesh picture: about 11 s in the script (15.7 s with `--truth`, whose bounce check adds 4.6 s). It was 2.7 s before the near field, so the mesh near field is now most of a run.
- Not measured: the 512 voxelization in Blender. It's a one-time cost per room version.

### Leftovers

- `cosine_table` is no longer used. The mesh picture used it for the old probe lookup. It can go unless we want the old lookup back for comparisons.
- Cornell: its cached truth no longer matches, since the truth now starts at the surface. Its error numbers need a `--truth` run, which wasn't done.

## Room with concrete walls on the left, right and back (rebuild)

- Rebuilt for the new room_64.npz and room.blend: the 64^3 light grid (its key caught the change), out/room_64/occupancy_512.npz, and the G-buffer. No `--truth` was run, so there are no error numbers. The brute-force key didn't match, so no stale truth was loaded.
- The occupancy grid and the G-buffer are now keyed to the scene the same way as the light grid. Both store a hash of the .npz arrays: the occupancy grid as `scene_key`, the G-buffer in its EXR Note after the voxel size. reference.py refuses either one if the key doesn't match the scene it loaded. Checked: the old files were refused with a clear message. This replaces the earlier modification-time check.
- occupancy.py now takes the .npz too. It asserts that the .blend is the same room: the fine grid fills coarse opaque cells 99.4% and coarse empty cells 1.0%.
- Times: occupancy 512 in Blender 44 s (first time measured). G-buffer 2.8 s. A render with the cached grid, near field at 64 rays per output pixel, and the mesh picture: 11.7 s in the script and 13.5 s wall clock. The mesh near field takes 9.9 s of that. The grid rebuild ran inside an earlier run that stopped at the stale-file check, so its time wasn't recorded.
- Background: 0 of 4.2M G-buffer pixels. The walls close the view completely, and no geometry falls outside the grid.
- The 64-probe check on the new room: 0.158.

## Edge-aware denoise of the near field (`denoise`, `--denoise`, on by default)

### Method

- It filters irradiance E before albedo is applied, so texture and color edges stay sharp. Emissive and background pixels are neither changed nor used.
- It runs at the G-buffer resolution (2048^2) before the 2 x 2 average for the mesh picture, and at 256^2 for the voxel picture. There are 4 a-trous passes of a 5 x 5 B-spline kernel at steps 1, 2, 4 and 8.
- Edge-stopping weights:
  - Normal: max(0, n . n')^64.
  - Position: exp(-|(p' - p) . n| / footprint). This is the distance from the pixel's tangent plane, in pixel footprints, rather than |p - p'|. A floor seen at a grazing angle has big |p - p'| between neighboring pixels, and the plane distance lets the filter work along it. It still stops at depth gaps, and the normal weight stops it at corners.
  - Luminance (SVGF style): exp(-|l - l'| / (sigma_l sqrt(var + var'))), with sigma_l = 1. var is each pixel's variance of the mean, from its own K rays. `NearField.irradiance` now returns it. It is carried through the passes as sum(w^2 var') / (sum w)^2.
- The luminance weight was needed. Without it, the filter smeared the contact shadows: contact-region L1 went from 0.082 to 0.169, and the floor near bases to 0.186, at ratio 0.95.

### Results, walled room, voxel picture against the surface truth

The truth was recomputed once for the walled room with `--truth`, in 121 s.

| | Full picture L1 | Contact L1 | Floor near bases | Object bottoms | Noise of E |
|---|---|---|---|---|---|
| K = 64 raw | 0.083 | 0.082 | 0.074 | 0.100 | 4.8% |
| K = 64 denoised, sigma_l = 1 | **0.069** | **0.068** | 0.058 | 0.092 | **1.7%** |
| K = 64 denoised, sigma_l = 2 | 0.070 | 0.071 | 0.061 | 0.093 | 1.2% |
| K = 64 denoised, sigma_l = 4 | 0.074 | 0.080 | 0.073 | 0.096 | 0.8% |
| K = 64 denoised, no luminance weight | 0.121 | 0.169 | 0.186 | 0.129 | 0.4% |
| K = 256 raw | 0.067 | 0.065 | 0.055 | 0.086 | 1.5% |
| K = 1024 raw | 0.066 | 0.063 | 0.053 | 0.085 | |

- Noise is seed-to-seed, per pixel. Brightness ratios are 1.014 to 1.03 throughout.
- With sigma_l = 1, the denoised 64 rays come within about 0.003 of 256 rays on every region, and beat 64 raw everywhere. A larger sigma_l smooths more but starts to fill in contact shadows.
- Mesh picture: per-output-pixel noise drops from 7.3% to 2.1%. The crop is in out/room_64/denoise_before_after.png (top raw, bottom denoised). It shows the pillar bases and the blocker bottoms. The contact lines stay, and the grain is gone.
- Time: 0.6 s at 2048^2 and 0.03 s at 256^2. A mesh run with cached grid and truth: 12.5 s in the script.
- Comparisons: `--no-denoise` turns it off.

## Fix: black camera-facing surfaces in the Cornell picture (Dec 13)

In out/cascade.png, every surface facing the camera (-z) rendered black: the back wall and the front faces of both blocks. The light grid was fine. The fluence check still gave 0.086, and the solid angle and cosine sums were right.

### Cause

- `camera_hits` starts its walk at `p = eye + t_start * d`, one voxel before the ray enters the grid. Its distance `t` is counted from `p`.
- But it returned the hit point as `eye + t_hit * d`, as if `t` were counted from the eye.
- For the Cornell view, the eye sits outside the box and `t_start` is 60. So every hit point was placed 60 units back toward the camera.
- The near field traces its short rays from that hit point. A -z face's points landed near z = 5, close to the open front, and their rays went out of the box into darkness. Mean irradiance on -z faces was 0.015, against 0.4 to 1.3 on the other faces.
- Faces with other normals were also shaded at the wrong point, but those points were still inside the room, so the error was much less visible.
- The brute-force picture from Dec 11 shows the back wall lit, so the bug most likely came in with the Dec 12 change that added `t_start`. There is no git history to confirm this.

### Fix

`camera_hits` now returns `p + t_hit * d`. This is a one-line change in reference.py.

### Before and after (Cornell, 256 x 256 PNG, mean 8-bit value)

| | Back wall | Block front | Whole picture |
|---|---|---|---|
| Before | 25.0 | 28.0 | 79.9 |
| After | 142.1 | 53.1 | 102.2 |
| brute_force.png (Dec 11) | 144.4 | 47.7 | 100.8 |

Mean irradiance on -z faces went from 0.015 to 0.66. There are no error numbers against truth yet. The brute-force cache is keyed on the hit points, so the old Cornell truth no longer matches, and a check needs a `--truth` run.

### What else is affected

- **room_64 is unaffected.** Its eye is inside the grid, so `t_start` is 0 and `p` equals the eye exactly. The re-rendered out/room_64/cascade.png is bit-identical to the old one, and it still scores 0.0689 against its cached truth, with brightness ratio 1.017. Its dark pillar fronts also appear in its brute-force picture, so they are real shadow.
- **The rung 1 to 3 datasets and models are unaffected.** The light grids never use `camera_hits`. The rung scripts use only its `hit` and `hit_idx` outputs, which did not change. The procgen eye is inside the grid as well, so `build_dataset.py` pictures are unchanged too.

## Fused Metal kernels: the trace, then the trace and merge together (Dec 13)

The cascade trace now runs as one Metal kernel per level on MPS, through `torch.mps.compile_shader`. The PyTorch march stays in the code as the reference. The full numbers are in `realtime-profile.md`.

### How to choose the path

The exact cascade has three paths. All three agree to float rounding.

| Path | How to select it | What it does |
|---|---|---|
| Fused trace and merge | default on MPS | One `trace_merge` kernel per level, from the top down. Each thread traces its interval and folds in the merged level above. The raw intervals are never stored. |
| Fused trace, PyTorch merge | `cascades.MERGE_FUSED = False`, or `reference.py --unfused-merge` | The trace kernel writes each level's raw intervals, and `merge()` combines them. |
| Plain PyTorch | `cascades.FUSED = False`, or `reference.py --torch-trace` | The original `march()` and `merge()`. It is the reference, and the only path on CPU. |

- **In code.** `cascades.exact_merge(scene)` returns the merged levels by whichever path the flags pick. `light_grid` and `train_rung3.cascade` call it. `cascades.trace_level(scene, level, fused=None)` still returns one level's raw intervals, by the trace kernel or by the PyTorch march.
- **Raw intervals.** `light_grid(..., keep_traced=True)` also returns pass 2's raw levels. reference.py asks for them because `reference.pt` stores them. The rung 3 builder traces its raw pass-1 levels with `trace_level`.
- **Rung 3 training** backpropagates through the PyTorch `merge()` on predicted intervals. That path is unchanged, because the kernels have no autograd.
- **Cache key.** The light-grid cache key includes both flags, so each flag rebuilds the grid with the path it names.

### What the kernel does

One GPU thread traces one interval. It takes the same steps as `march()` (the same STEP = 0.5 voxel step count, the same sample points at the middle of each step) and the same per-channel Beer-Lambert transmittance. Outside the grid counts as empty. It keeps L and T in registers and writes only (r, g, b, Tr, Tg, Tb) into the usual (D, 6, X, X, X) layout.

### Checks

- **Bit-identical intervals at every level** for the hero room and a 32³ procgen room. In Cornell's translucent glass, T differs by at most 1.8e-7, with no bias.
- **Bit-identical PNGs** for Cornell and the hero room with either path. The room scores 0.0689 against its cached truth, brightness 1.0173, as before.
- **The rung 3 smoke test passes.** Autograd still flows through the merge, and `cascade()` still matches `light_grid` bit for bit.

### Speed

- **The trace kernel** is 52 to 104 times faster per level at 64³, and 25 times faster at 32³.
- **With the merge fused in**, one pass at 64³ takes 34 ms, against 86 ms with the PyTorch merge and 1,550 ms with plain PyTorch.
- **`light_grid`** (two passes and the bounce) takes 76 ms when warm, against 183 ms with the PyTorch merge and about 3.3 s with plain PyTorch.

### Checks of the fused merge

- **Merged light.** It agrees with the fused trace plus the PyTorch merge to at most 3.6e-7 relative, with no bias.
- **PNGs.** They differ from that path in 3 to 4 pixels, by one 8-bit level.
- **Hero room score.** It still scores 0.0689 against its cached truth.
- **Other checks.** The rung 3 smoke test and the procgen self-check pass.

### The merge pooling change, the same day

`cascades.merge` now pools the 4 child directions as a sum of 4 slices. Before, it used `.mean((1, 3))`, which was very slow on MPS. This took the merge from 852 ms to 62 ms at 64³. The merged light changed only by float rounding, at most 1.9e-7 relative.

One side effect: the brute-force cache key hashes the bounce field, which changed by about 1e-7. So the cached truths for Cornell and the hero room no longer match, and `reference.py` prints no error numbers until the next `--truth` run.

