# Indirect light only: a plan (Dec 18)

The user's direction: "Model should learn indirect light. App and renderer does direct light and that becomes input."

This is a plan. No code has changed, and nothing was trained.

## Why

The Cornell split in `far-field-split.md` shows that F can't carry a large panel's direct light to the floor. `_far` gives Cornell's floor 27% of the teacher's V F, and `_far_sun` gives it 5%.

Today only the small lights' direct light is traced: groups of emissive voxels at most 6 voxels long at 64³ (`small_lights`). A ceiling panel, a window or a pillar is bigger than that. So its direct light reaches the floor through the network's far field, which is exactly what failed. The sun is already traced, and it works: `_far_sun` learned sun rooms at 0.148.

So the plan treats every light the way the sun is treated today:

- The app traces all direct light.
- The directly lit surfaces glow, and that glow is the network's input.
- The network learns only the indirect light that the glow sends on.

## What the teacher computes today

`light_grid` has exactly one bounce. Pass 1 merges the scene's emission. Its level 0 gives the bounce field `b`, which is albedo/π times each voxel's irradiance, averaged over its exposed faces. Pass 2 merges emission plus `b`. The `direct` hook adds the irradiance of the lights that `split_lights` leaves out of the emission (the small lights, and the sun) into `b`.

The near field then splits a point's irradiance into four parts from the same rays:

- **emit:** the emission of what the near rays hit.
- **bounce:** the `b` of what the near rays hit.
- **far:** level 0 where the rays escape the near range.
- **direct:** shadow rays to the small lights and the sun.

## 1. The teacher and procgen

### All lights become direct

`small_lights` gets a size limit of "no limit", behind a new flag (`--direct all`). Every emissive group then joins the direct set: bulbs, panels, windows' sky panels and pillars. The scene's `rest` emission becomes zero. The sun stays as it is in `sun_light`.

This takes no new machinery, because the pieces already exist:

- `direct_light` already samples faces in proportion to their weight, so a panel is just a light with many faces.
- `teacher_grid` already sends the direct set's light into `b` through the `direct` hook.
- `teacher_near` already adds the direct set as the near field's direct part.

With `rest` at zero, pass 1 merges nothing. So `b` becomes exactly albedo/π times the direct irradiance from every light and the sun. Pass 2 then merges `b` alone, so level 0 holds only indirect light.

One detail to check: `teacher_grid` computes `b` with 16 shadow rays per face center. A large panel then gets 16 samples spread over hundreds of faces. That is noisy for a voxel close to the panel. `b` is computed once per room, so it can afford 64 or more rays. Step 1 measures how many it needs.

### The indirect target

The target is the teacher's total minus emission minus direct. In the near field's terms, that is **bounce + far**. The emit part becomes zero by construction, since `rest` is zero. Direct light lands only in the direct part.

So a training step no longer needs the direct part at all. Today that part costs 3 ms per step for the small lights, and 57 ms per sun room for `sun_light`. Both drop out of the target, and only evaluation still traces them. Target-making gets faster, not slower.

### What goes into the network

The input should be the glow `b` only, not the lights' own emission.

With a one-bounce teacher, the indirect light at a point is the transport of `b` through the room's geometry, and nothing else. A light's emission affects the indirect light only through the glow it causes, and that glow is already in `b`. An emissive voxel still blocks light, and sigma already says so.

Albedo stays in the input. It costs nothing, and it keeps the door open for a teacher with a second bounce, where albedo would matter.

`LightRoom` keeps working unchanged. The direct light and `b` are linear in each light's color, so each light is still traced once and recolored. The sun is already one more traced light.

Procgen needs no change. Windows, pendants, lamps, panels and the sun are all lights already. The tables matter more than before, because their contact shadow is now partly indirect light.

### Checks without training

- **Energy.** Direct + bounce + far must equal the cascade-only teacher's total, as the split check has done before (1.000 on a sun room). Run this on Cornell, the living room, a sun room and a `wide` room.
- **b's noise.** Compute `b` at 16, 64 and 256 rays on Cornell and the living room, and pick the smallest count within 1% of the 256-ray `b`.

## 2. The app

### Direct light from every light, per pixel

Today the app traces 2 shadow rays per pixel to the small lights' faces (`directRays = 2`), plus the sun through its shadow map. Under this plan, the faces buffer holds every light.

The per-pixel loop has a cost problem. `faceWeight` sums over every face to build each pixel's sampling weights, so its cost grows with the face count. A panel has hundreds of faces, so that loop would grow by the same factor.

Instead, each light becomes one record: its emitting rectangle (an axis-aligned box face), its radiance, and its area. Procgen's panels, pillars and windows' sky panels are boxes, and so are the living room's lights. A pixel then does two things:

1. It picks a light in proportion to its estimated irradiance there, which is a loop over at most about 10 lights.
2. It picks a point uniformly on that light's rectangle.

The shadow ray walks the fine grid, as the near rays already do (`fineHit`, which starts outside the solid voxel it leaves from). The sun keeps its shadow map.

**Sample count and noise.** A big area light gives a soft penumbra. That is exactly what the history buffer and the denoiser already smooth for the sun, since the sun's variance goes into the denoiser. The plan is 4 direct rays per pixel, using the same stratified per-pixel rotation the sun's PCSS taps use, with each ray's variance passed to the denoiser.

- From the benches below, 4 rays cost about 0.6 ms more than today's 2 on a still frame, and about 3 ms more during a drag.
- Step 4 renders the living room and Cornell at 4 rays, and compares them with a 256-ray direct picture after 32 frames of history. If 2 rays are within the noise once accumulated, the plan keeps 2.

### sunBounce becomes the path for all lights

Yes. `sunBounce` already does the right thing for the sun. For each solid, non-emitting voxel, it takes each open face and 16 points on that face, and averages albedo/π × the sun's irradiance there. It writes the result to the encoder's input and to the `sunEmission` texture.

A general `directBounce` kernel does the same with one more term. Each of the 16 points also gets one light sample, picked by the per-pixel rule above, tested for visibility on the fine grid. Its output texture is the glow, and it replaces `sunEmission`.

The glow texture has two consumers:

- **The encoder,** as its emission input. The lights' own emission drops out of the input.
- **The near-field hits,** which read the glow at the hit voxel. This reverses the "no double count" change for `_far_sun`, as part 3 explains.

### When the input is recomputed

The input is recomputed on every scene change, as `sunBounce` is today. A scene change means a piece moved (its shadow moves the glow), a light changed, or the sun moved. It runs before the encoder, in the same command buffer, so a drag already picks it up. The double-buffered upload that skips stale drag positions stays as it is.

## 3. The near and far split

### B is no longer learned

Today E = emit + direct + V F + (1 − V) B.

With all lights direct, the emit part is zero. The bounce part, (1 − V) B, is the glow of what the near rays hit. The app already has that glow in a texture, and the near rays already read `sunEmission` at their hits. So the app can trace (1 − V) B exactly, as the teacher does with `bounce_at`. It no longer needs the network for it.

The composition becomes:

E = direct + near-hit glow + V F

The network then predicts only F, the far field's indirect radiance. That is 3 outputs for the joint network, or 1 per channel for the per-channel model.

### V stays, and so do the near rays

V carries the indirect light's contact shadows. Under the coffee table, the trainer measured that the far models' shadow depth comes from the traced V (57% against the teacher's 52%). That shadow was mostly direct light from the ceiling panel. That part is now traced exactly. The indirect share that remains is smaller and smoother.

So it is worth measuring whether one smooth field without V is enough, before deciding. The check (step 3) needs no training: take the teacher's own V F on the living room and Cornell, and replace it with the best smooth field. That field is V F averaged over each 2³ block of voxels, which is about the decoder's finest resolution.

- **Where the error is under 2% overall and under 5% on the rug under the coffee table:** a single field without V is enough. The near rays then serve only the glow at their hits, and that could drop too.
- **Otherwise:** V F + glow stays, as above. This is the expected outcome, and it costs nothing new.

The 4 near rays stay in either case for the first version. They cost about 0.8 ms on a still frame and about 4 ms during a drag (from the benches below), so they are the only place this plan could save time later.

## 4. Cost

Measured today on the living room at 1080p, with `weights_far`:

| Configuration | Still frame | Smooth drag | Scene change |
|---|---|---|---|
| Today | 12.24 ms | 19.54 ms | 14.09 ms |
| Sun off (no sunBounce) | 12.07 ms | 18.83 ms | 12.47 ms |
| 8 direct rays instead of 2 | 14.13 ms | 28.43 ms | 14.09 ms |
| 8 near rays instead of 4 | 13.06 ms | 23.57 ms | 14.29 ms |

From these, each direct ray costs about 0.3 ms on a still frame and about 1.5 ms during a drag. Each near ray costs about 0.2 ms still and about 1 ms during a drag. `sunBounce` costs about 1.6 ms per scene change.

The expected costs, with 4 direct rays and 4 near rays kept:

| | Today | Expected |
|---|---|---|
| Still frame | 12.2 ms | about 12.8 ms |
| Smooth drag | 19.6 ms | about 22.5 ms |
| Scene change | 14.1 ms | about 16 ms (one more light sample per bounce point) |

The decoder gets a little cheaper, with 3 outputs instead of 6. Light sampling by rectangle keeps the per-ray cost flat in the number of faces. If step 4 shows that 2 direct rays are enough, the drag stays near today's 19.6 ms.

## 5. Loss scale

The indirect target's scale should come from the glow, not from the lights.

Every light now reaches the network the same way, as glow. So one rule covers bulbs, panels, windows and the sun, and no light needs its own special case. The sun-specific term in `room_scale` goes away. That term is one suspect for `_far_sun` going dark on the never-trained rooms, so dropping it also removes the confound.

The candidate scales are:

- The brightest glow.
- The 99th percentile of the nonzero glow.
- The mean nonzero glow.

The brightest glow is fragile. A wall voxel right next to a bulb glows far brighter than the rest of the room, so the maximum swings with small layout changes.

Step 2 picks among the candidates without training. For each candidate, it measures the mean indirect target over the scale on 8 rooms each of `wide`, `chairs`, sun rooms, the held-out combination, Cornell, the hero room and the living room. It then picks the scale whose per-room means vary least across rooms. That is the property the sun rooms broke.

The app computes the same statistic on the GPU right after `directBounce`, using a reduction over the 64³ glow grid. The input is divided by it before the encoder runs. The decoder reads the scale from a buffer, not from a uniform, so the CPU never waits for the GPU. Exposure stays on the emission scale, as it does now.

## 6. Steps, in order

Steps 1 to 7 need no training.

1. **Teacher.** Add `--direct all` and `--target indirect` to `train_decoder.py`: all lights direct, target = bounce + far, and the model outputs F only. Run the energy check on four rooms, and measure `b`'s ray count.
2. **Scale.** Measure the candidate scales on the seven room sets, and pick one. Write the numbers into this note.
3. **Field form.** Run the smooth-field check on the living room and Cornell, to decide whether V stays.
4. **App direct light.** Add light rectangles and per-pixel sampling for every light, with the variance going to the denoiser. Bench 2 and 4 rays, and compare a 32-frame picture with 256 rays.
5. **App glow.** Add the `directBounce` kernel and the glow texture, and use the glow at the near hits. Dump the glow grid and compare it per voxel with the teacher's `b` on a procgen room loaded into the app, where the fine and coarse grids agree. Also compare it on the living room, where the app's mesh window lets in more sun than the 64³ window (7.1% sunlit pixels against 3.1%).
6. **App model path.** E = direct + near-hit glow + V F, with the glow scale read from a buffer. Bench the still frame, the drag and the scene change.
7. **Bridge check.** Update `export.py` for the indirect target. Export an untrained model at initialization, and check that the app matches PyTorch. The check doesn't need trained weights, so the whole app path is verified before any training.
8. **One training run**, after the user's go-ahead:

```
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --tables 0.5 --sun-rooms 0.6 --direct all --target indirect --symmetries 4 --points 32768 --steps 40000 --tag _indirect
```

Then evaluate the total (direct traced, plus the model's indirect light) on every tier against `_far` and `_far_sun`. In particular, check Cornell's floor, the hero room's brightness and the coffee table's shadow.

## Risks

- **The teacher has one bounce.** The network learns one bounce of indirect light, as it does today. Rooms lit mostly by bounce light will stay a little dark against a real renderer. That is no worse than now.
- **Living room glow.** The app's mesh window lets in more sun than the teacher's 64³ window does. Training never sees the living room, so this is an evaluation gap, not a training one.
- **Light records.** The light records assume rectangular emitting faces. A light that isn't a box, such as a mesh lamp shade, would need its own sampling. No room so far has one.

# Building it (Dec 18)

## Step 1: the teacher

`train_decoder.py --direct all --target indirect` is in. `reference.DIRECT_ALL` makes `split_lights` take every emissive group, whatever its size. The cascade then carries only the bounce. A window's panel is a direct light, and it is still sky for the sun: `sky_of` keeps the default split. The indirect model outputs F alone: 3 outputs for the joint network, 1 per channel for the per-channel model. `compose` adds the traced bounce part, and the loss compares V F with the teacher's far part. The encoder reads the bounce field `b` as its emission input (`encoder_input`). A training target skips the direct light's shadow rays (`irradiance(direct=False)`). On a 64³ sun room the target takes 22 to 41 ms, against 75 to 95 ms for the far target.

### Energy

The all-direct split against the cascade-only teacher, both from 256 rays at 32,768 points:

| Room | All direct / cascade only | Direct share | Far share | Bounce share |
|---|---|---|---|---|
| Cornell | 1.191 | 0.70 | 0.29 | 0.01 |
| Living room | 0.909 | 0.78 | 0.18 | 0.05 |
| Sun room (chairs s1) | 1.015 | 0.70 | 0.26 | 0.04 |
| wide s0 (32³) | 1.016 | 0.64 | 0.32 | 0.04 |

The procgen rooms agree to 1.5%. Cornell and the living room don't, so the direct light was checked against brute force (4,096 full-length rays). This is a method change, so the speed rule allows it.

| Light | Direct sampling / brute | Cascade / brute |
|---|---|---|
| Cornell's ceiling panel (512 points) | 1.020 | 0.853 |
| Living room's window (2,048 points) | 0.931 | 0.996 |
| Living room's bulb (2,048 points) | 0.971 | 1.214 |

- **Cornell:** direct sampling is right, and the cascade was 15% short on the panel's direct light. That is part of why the earlier models found Cornell hard.
- **Living room window:** direct sampling is 7% under brute force, but it agrees with a deterministic quadrature over the panel's faces (8 × 8 points per face, with the same shadow rays) at every point except one on the sill's edge. Brute force and the cascade both march in fixed 0.5-voxel steps from midpoints (`cascades.march`). Half the panel sits behind a window frame one voxel thick, and a fixed-step march leaks through its corners. The DDA shadow rays don't. So the march is a few percent too bright here, and the all-direct teacher is the more exact one.

### Bounce rays

`b`'s direct light comes from shadow rays at each exposed face's center. With every light direct, a large panel spreads them over hundreds of faces. Against 256 rays:

| Room | 16 rays | 64 rays |
|---|---|---|
| Cornell | 0.016 | 0.006 |
| Living room | 0.125 | 0.054 |

So `BOUNCE_RAYS_ALL` is 256. It adds about 0.25 s to a 4-light 64³ training room's traces, which is about 15 ms per step at one new room every 16 steps. The small-light teacher keeps 16, so the far models' evaluation is unchanged.

## Step 2: the loss scale

The learned part's mean, V F, over each candidate scale, from 16,384 points per room at 64 rays:

| Rooms | Brightest glow | 99th percentile glow | Mean glow | Old (emission) |
|---|---|---|---|---|
| wide (8) | 0.122 (0.027–0.267) | 0.358 | 1.88 (1.70–2.01) | 0.028 |
| chairs (8) | 0.057 | 0.177 | 1.68 (1.31–2.01) | 0.0089 |
| Sun rooms (8) | 0.056 (0.010–0.236) | 0.185 | 1.77 (1.51–2.13) | 0.0082 |
| Held-out combination (8) | 0.114 | 0.284 | 1.56 (1.22–1.84) | 0.021 |
| Cornell | 0.100 | 0.251 | 1.14 | 0.010 |
| Hero room | 0.224 | 0.334 | 1.53 | 0.111 |
| Living room | 0.017 | 0.180 | 1.15 | 0.0041 |
| **Spread (std of log10)** | 0.405 | 0.276 | **0.065** | 0.460 |

The mean glow wins by far: the mean over glowing voxels of each one's brightest channel of `b`. Every room's normalized target lands between 1.1 and 2.1, sun rooms included. `room_scale` uses it with every light direct. The per-channel model's output starts at 1.5 of the scale for an indirect model, instead of 0.05.

## Step 3: the field form

The teacher's own V F on the living room and Cornell, against the best smooth field without V: V F averaged over each 2³ block of voxels, per normal. That is about the decoder's finest resolution. 4 points per face, 256 rays, with a second 256-ray trace as the noise floor:

| Room | V F, smooth against per point | Effect on the total irradiance |
|---|---|---|
| Living room | 0.084 (noise 0.021) | 0.015 (noise 0.004) |
| Cornell | 0.028 (noise 0.013) | 0.008 (noise 0.004) |
| Rug under the coffee table (252 points) | 0.301 (noise 0.037) | **0.051** |

V is 0.26 on the rug under the table. Overall a smooth field would do, but under the table it misses the total by 5.1%, just over the plan's 5% bar. So V stays, with E = direct + near-hit glow + V F, and so do the near rays.

## Step 4: the app's direct light

With indirect weights, `findSmallLights(every:)` takes every light. A light bigger than a small one is marked 64 in the mask instead of 255. The near hits skip any marked voxel's emission, since its light is direct now. The sun still passes a window's panel (`sunVisible` tests 255 only), as `reference.sky_of` has it. A big light keeps the teacher's faces, the ones that border an empty voxel. With the fine-grid rule that small lights use, a window's faces into its emitting frame counted the panel twice.

**Sampling by light.** At first the per-pixel `directLight` looped over all 484 light faces twice per ray. That made a still frame 16.3 ms and a drag frame 55 ms at 2 rays. Each light now has a record of 12 floats: its faces' center and first face, their box and count, and its luminance. `directLights` picks a light by a cheap weight, then a face uniformly, then a point on it. At 256 rays it gives the per-face sampler's result, to 0.15% rel L1 and 1.0000 brightness.

**Fine-grid visibility.** On the fine grid, a light's own emitting fine voxels (a window's glass, a bulb's mesh) sit in front of the room voxel's face that a shadow ray aims at. So `FineLightGrid` counts a hit on an emitting fine voxel as reaching the light, as `sunVisible` does for the sky. Without it, the window's light was blocked and the glow was 6% of the teacher's.

**The move test.** `touchedByMove` used one sphere around all the small lights. With the window in it, nearly every pixel went fresh during a drag. An indirect model's lights are now tested one by one, each grown by half its largest side.

**Rays.** Against 256 rays, after 32 frames of history:

| Direct rays | Direct light, rel L1 | Picture, rel L1 | Picture, first frame |
|---|---|---|---|
| 4 | 0.0069 | 0.0012 | 0.0250 |
| 2 | 0.0093 | 0.0017 | 0.0253 |

The direct-light column was first measured too early. The dumps then traced one frame from scratch, whatever `--frames` said, so they compared about one frame against another. Since Dec 18 a dump reads the history that `--frames` built and leaves it unchanged. The numbers above are after 32 frames, against 256 rays after 64 frames, and 256 rays after 32 frames sit at 0.0014 from that reference.

2 rays are as clean as 4 once the denoiser has run, so an indirect model keeps the default 2. Its fresh points during a drag take twice the rays, not four times. The first-frame numbers don't exercise fresh points, so a moving piece's grain is unmeasured.

## Step 5: the glow

`sunBounce` now adds every light's direct light at each open face's center (16 rays, `directLights`) to the sun's. It writes the glow to the `sunEmission` texture, and its mean (the sum and count of each glowing voxel's brightest channel) to a small buffer. A new kernel, `glowInput`, writes glow over mean into the encoder's emission channels. `stamp` leaves the emission out of an indirect model's input. The near hits read the glow at their hit voxel. `--dump-glow` writes it out.

Against the teacher's `b` on the app's living room, sun off:

| | Total glow | Glowing voxels | Mean glow |
|---|---|---|---|
| App | 1,368 | 5,255 | 0.112 |
| Teacher, 64³ | 865 | 4,758 | 0.078 |
| Teacher on the app's 512³ fine grid | 973 | | |

To tell geometry from a bug, the teacher's glow was recomputed on the app's own fine grid (`living_room_fine.bin`, with emitting fine voxels letting shadow rays through, as the app's rule does):

- **Where both glow, they agree:** total ratio 0.979, median 1.005.
- **The rest is 1,130 voxels the fine-grid teacher leaves dark,** which hold 388 of the app's 1,368. Their face centers start inside fine geometry. The app's `fineHit` lets a ray pass up to 3 fine voxels of the solid it starts in, by design. The teacher's `first_hit` stops at once.
- **The 64³ teacher is darker still,** because the living room's voxelized window is more closed than its mesh. This is the same gap the sun showed (7.1% of pixels sunlit in the app, against 3.1% for the teacher).

A procgen room has the same coarse and fine geometry, so neither gap can arise in training. A procgen room couldn't be loaded into the app, which draws meshes, so the plan's check on one was replaced by the fine-grid comparison above.

## Step 6: the app's model path

For indirect weights (`"target": "indirect"` in the JSON), `u.far` is 2:

- The decoder reads one output per channel.
- B is zero, and E = direct + near-hit glow + V F.
- The model's scale is the glow mean from the upload that made the features. The CPU reads it in the upload's completion handler, so a frame never waits on the GPU.
- Exposure stays on the emission scale.

`weights_far` keeps its path. Its check against PyTorch is unchanged (0.0001 with the sun and no bounce, 0.0006 without the sun), and its picture is identical to before.

Living room at 1080p:

| Weights | Still frame | Smooth drag | Scene change |
|---|---|---|---|
| far | 12.34 ms | 19.80 ms | 14.26 ms |
| indirect (untrained) | 12.61 ms | 21.84 ms | 15.68 ms |

## Step 7: the bridge

`out/decoder/model_indirect_init.pt` is the per-channel indirect model at initialization, exported as `out/demo/weights_indirect_init`. `export.py check` takes `--glow` (the app's `--dump-glow`) as the model's input, and `--scale` from `--dump-scene`'s printout.

| Sun | Scale (mean glow) | Rel L1 | Brightness |
|---|---|---|---|
| On | 0.399 | 0.0000 | 1.0000 |
| Off | 0.112 | 0.0000 | 1.0000 |

The training side's evaluation also runs on an indirect model (`irradiance_error`, and the swap probe at 0.0000).

## The run

```
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --tables 0.5 --sun-rooms 0.6 --direct all --target indirect --symmetries 4 --points 32768 --steps 40000 --tag _indirect
```

The room-size mix stays as it is (chairs rooms at 64³, others at 64³ one time in five). Target-making is faster than `_far_sun`'s, with no direct shadow rays per step. Each new pool room's traces take about 0.25 s longer for the 256 bounce rays. Once trained, run `demo/export.py weights out/decoder/model_indirect.pt out/demo/weights_indirect`, and the app picks the indirect path from the JSON.

# Results (Dec 18)

The run finished 40,000 steps in 7,272 s, at 182 ms per step. About 36% of each step went to making targets. The GPU was idle for the whole run: a check every minute found no demo, FromThinAir job or export running beside it. The weights are exported as `out/demo/weights_indirect` (71,721 floats, per-channel, level 0 one).

## Two teachers

The indirect model is trained against the all-direct teacher, where every light's direct light is traced. The earlier models, `_far` and `_far_sun`, were trained against the small-light teacher, where small lights such as Cornell's panel go through the cascade. The two teachers do not agree everywhere. On Cornell the all-direct teacher is 1.19 times brighter, and on the living room it is 0.91 times as bright.

For that reason every number below is given against both teachers. Each model's own prediction is composed from a room built under its own teacher, so it gets the direct light it was trained with. The prediction is then scored against both teachers' 256-ray targets, on the same points. The fair score for each model is against its own teacher: all-direct for `_indirect`, small-light for the other two. The scores are total light, so the traced direct and bounce parts count too.

## Training tiers

The built-in tiers move little after step 20,000. Held-out seeds settle near 0.083 and the combination tier near 0.051. The never-trained tier drifts up late in the run, from 0.128 at step 33,000 to 0.169 at step 40,000, and its brightness rises from 1.08 to 1.12. The final checkpoint is the one evaluated, since we take results as they come.

## Against `_far` and `_far_sun`

These are the earlier tiers, drawn with the chairs 0.5 mix and no tables or sun, the same rooms as the earlier comparisons. Each cell gives rel L1 and brightness.

| Tier | `_indirect`, all-direct | `_indirect`, small-light | `_far`, small-light | `_far_sun`, small-light |
|---|---|---|---|---|
| Held-out seeds (32) | 0.047 / 1.00 | 0.084 / 1.04 | 0.165 / 0.99 | 0.186 / 0.96 |
| Held-out combination (16) | 0.043 / 1.01 | 0.070 / 1.03 | 0.145 / 1.00 | 0.158 / 1.00 |
| Held-out chairs s224–231 (8) | 0.064 / 1.01 | 0.088 / 1.04 | 0.202 / 1.05 | 0.201 / 0.98 |
| Never trained (2) | 0.171 / 1.12 | 0.245 / 1.20 | 0.351 / 1.08 | 0.442 / 0.62 |
| Cornell | 0.105 / 1.08 | 0.310 / 1.28 | 0.629 / 1.30 | 0.590 / 0.47 |
| Hero room | 0.208 / 1.15 | 0.215 / 1.16 | 0.212 / 0.98 | 0.366 / 0.70 |
| Living room, voxel faces | 0.134 / 1.03 | 0.172 / 0.95 | 0.613 / 1.45 | 0.661 / 1.37 |

The indirect model's error is a third to a quarter of the far models' error on the held-out tiers. It is lower even when it is scored against the small-light teacher it never saw. Cornell drops from 0.63 to 0.10 and the living room from 0.61 to 0.13.

The hero room is the one place it does not gain. There it scores 0.208 against `_far`'s 0.212, and it runs 15% too bright.

## Sun rooms

These are held-out seeds drawn with tables 0.5 and sun 0.6, as training drew them. Four of the 32 rooms have a sun.

| Rooms | `_indirect`, all-direct | `_far`, small-light | `_far_sun`, small-light |
|---|---|---|---|
| Sun rooms (4) | 0.083 / 0.97 | 0.229 / 1.11 | 0.148 / 0.99 |
| Other rooms (28) | 0.047 / 1.00 | 0.165 / 0.99 | 0.189 / 0.96 |

Sun rooms are about twice as hard as the others for the indirect model, but still well under `_far_sun`.

## Color

The red-blue swap probe is 0.0000 on every tier without a sun, as per-channel weights promise. The probe is not run on sun rooms, since the sun's color and glow are not swapped. Chroma sits close to the target on every tier: 0.426 against 0.441 on held-out seeds, and 0.352 against 0.369 on the living room. The far models fell further short, at 0.378 and 0.336.

## The coffee table's shadow

This is the rug under the table over the open rug, from the npz masks (71 cells under, 163 open), with 16 points per cell on the rug's top face.

| Source | Ratio |
|---|---|
| Small-light teacher | 0.518 |
| All-direct teacher | 0.505 |
| `_indirect`, 256 traced rays | 0.538 |
| `_indirect`, 16 traced rays | 0.521 |
| `_far`, 16 rays | 0.576 |
| `_far_sun`, 16 rays | 0.574 |

The indirect model's shadow is within 0.02–0.03 of its teacher's. The far models' shadows were 0.07 too light.

## Cornell's regions

Each row gives mean total light as a multiple of the all-direct teacher. The last column is the learned far part V·F over the teacher's far part.

| Region | Teacher: direct / far / bounce | `_indirect` total | `_far` total | `_far_sun` total | `_indirect` V·F over teacher's far |
|---|---|---|---|---|---|
| Floor | 0.591 / 0.113 / 0.006 | 1.13x | 0.19x | 0.04x | 1.80x |
| Ceiling | 0.000 / 0.348 / 0.003 | 1.22x | 2.36x | 1.00x | 1.22x |
| Back wall | 0.662 / 0.160 / 0.008 | 1.07x | 1.01x | 0.37x | 1.39x |

The floor's lost light is back. Traced direct light now carries most of the floor and back wall, so the learned part only has to add the far bounce. That learned part is too large everywhere, by 1.2 to 1.8 times. The overshoot is the source of Cornell's 8% extra brightness, and most of the ceiling's 22%.

## Pictures

- `out/decoder/cornell_indirect.png`: rel L1 0.131, brightness 1.12. The walls, the floor and the panel's spill match the teacher closely. The error panel shows soft blotches on the ceiling and walls, and some noise along the cube's floor contact.
- `out/decoder/living_room_indirect.png`: rel L1 0.084, brightness 0.98. Against the earlier pictures this is 0.49 for `_far` and 0.43 for `_far_sun`, scored against the small-light teacher. The error is a fine grain spread over the whole frame, with no blotches and no missing light under the table.

## Summary

Tracing all direct light and learning only the far bounce cuts error by three to five times on every tier except the hero room. It also brings back Cornell's floor and the coffee table's shadow. What remains is an overshoot in the learned far part: it is 1.2 to 1.8 times too large on Cornell, and the hero room is 15% too bright. The never-trained tier also crept up over the last 7,000 steps.

## The lamp shade's patches (Dec 19)

With `weights_indirect`, the outside of the pendant shade showed bright, blotchy patches. `--no-indirect` kept them and `--no-direct` removed them, so they were direct light. Skipping the bulb in the light sampler removed them too, so they were the bulb's light.

The bulb's room voxels (2×2×2) are bigger than its mesh. Their bottom corners hang out past the shade's rim. Shadow rays from the shade's outside aimed at those face points and reached them through open air, which `FineLightGrid` counted as reaching the light. A test from the face point to the light's center didn't help, because the center is visible from below the rim, through the opening.

Now a shadow ray reaches a light only if the first fine voxel it hits emits, looking up to a voxel past the face. On the fine grid the light is its emitting fine voxels, the bulb's mesh or the window's glass. Results:

- The shade's outside is smooth.
- The window's direct light is unchanged.
- The bulb's direct light into the room is 29% lower: the share of its room voxels' faces that its mesh doesn't cover. Over the README view, direct light drops 6% outside the lamp, and the glow drops 4%.
- `export.py check` still matches (0.0001 with the sun, 0.0002 without), and `weights_far` is unchanged.
- Frame times hold: 12.6 ms still, 21.9 ms drag, 16.2 ms scene change.

A faceted dark wedge on the shade's right side remains. It is in the indirect part and was there before.
