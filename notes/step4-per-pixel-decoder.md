# Step 4: the per-pixel decoder, proved in PyTorch (Dec 13)

This is step 2 of the order of work in `notes/step4-general-model-plan.md`, under "Main path: a per-pixel decoder in the pixel shader".

The script is `train_decoder.py`. Run it like this:

```
uv run python train_decoder.py overfit             # the gate: one room
uv run python train_decoder.py train --minutes 30  # train on rooms made on the fly, then evaluate
uv run python train_decoder.py eval                # evaluate out/decoder/model.pt again
```

Outputs go to `out/decoder/`. Rung 3's code and checkpoints are unchanged. The script only imports `Pyramid`, `two_pass` and `blockers_in_view` from `train_rung3.py`, to draw the rung 3 lobe panel.

## Summary

On held-out rung 3 rooms, the decoder is almost as good as the target's own noise allows:

- The irradiance rel L1 at surface points is 0.0154 held out, against 0.0148 on training rooms.
- The noise floor is 0.0125. That is the rel L1 between two independent 256-ray targets.
- The pictures score 0.028 and 0.026, against rung 3's 0.163 and 0.175. Brightness is 0.99 to 1.00, so there is no darkening.

It does not generalize past rung 3's lights:

- Rung 3 rooms all share the same four pillars and the same pillar lights. Only the blockers move.
- The decoder learned those lights by heart. It does not read the light from the scene.
- On rung 4 rooms, where pillars and lights move, the error is 0.61.
- Cornell comes out 12× too bright and the hero room is tinted pink. Both pictures show rung 3's pillar colors.

So the method works where the training data covers the scene. The data does not yet cover lights that move. The next run should train on rooms whose lights vary, such as rung 4 or a mix of rung 3 and rung 4.

## What the model is

**Target.** The model predicts the diffuse irradiance at a surface point with a given normal, after the bounce. This is what reference.py's picture shades with, before the denoiser. The target is computed with `NearField.irradiance`: short exact rays out to INTERVAL0, a hit voxel's emission plus bounce, and the merged level 0 for rays that get out.

The target is a Monte Carlo estimate, so it carries noise:

| Rays per point | Noise per point (rel L1 against the mean) | Cost per 16k points |
|---|---|---|
| 36 (training) | about 3% | about 40 ms |
| 256 (evaluation) | about 0.9% | about 280 ms |

The noise floor of 0.0125 in the tables is between two 256-ray targets. So a perfect decoder would score about 0.009 against one target.

**Samples.** Points are spread on the faces of opaque, non-emissive voxels that border a non-opaque voxel. Each point is jittered uniformly across its face, and the normal is the face axis. Emissive faces are left out, because the picture shows their emission directly.

**Encoder.** It is rung 3's pyramid: a stem, two residual blocks of 3³ convolutions shared by every level, a strided 2³ downsample, and a shared 1×1 head. It has 32 channels. There are two changes:

- The input adds albedo, since the light after the bounce depends on it. The input is emission, sigma / SOLID and albedo, 9 channels in all.
- Level 0 runs the residual blocks too. Its features must see a few voxels around a point for contact shadows.

The head writes 16 features per cell at levels 0 to 3, which are spacings of 1, 2, 4 and 8 voxels. A 64³ scene also stops at level 3. Its level 3 already sees the whole room, as a 32³ room's does. That keeps the decoder's input the same size for every scene.

**Decoder.** It reads the 4 levels' features trilinearly at the point, giving 64 values. It adds the normal (3) and the point's offset inside its voxel (3). Then come two hidden layers of 64 units with ReLU, and 3 outputs through softplus. That is 17,536 FLOPs per pixel in the MLP, plus about 1,024 for the trilinear weights.

**Emission scale.** The brief asked to randomize each room's emission strength from 1 to 30. I did something stronger instead:

- The model sees emission divided by the room's largest emission, and its output is multiplied back by that value.
- The light is exactly linear in emission, so this makes the model exactly invariant to the light's strength.
- With that in place, randomizing the strength would change nothing, so I left it out.

The Cornell failure below is therefore not about the light's strength. It is about where the light is and what color it is.

**Model size.**

- Encoder: 127,280 parameters, 0.5 MB in fp32.
- Decoder MLP: 8,899 parameters, 17.8 KB in fp16. That fits a Metal constant buffer, which is 64 KB.
- The feature volumes at 64³ hold 16 channels at 64³, 32³, 16³ and 8³: about 9.6 MB in fp16.

## Data: rooms made on the fly

Making a target for one room takes about 115 ms:

- procgen: 3 ms;
- the light grid (two passes with the fused kernel, plus the bounce): about 30 ms;
- the near field: about 80 ms for 32,768 points at 36 rays.

A training step of 8,192 points takes about 38 ms. So each new room serves 4 steps, with fresh points for each step. Targets then take 43% of the time, and each step takes 70 ms.

That is fast enough, so I chose rooms on the fly over recomputing targets for `data/rung3`.

- The seeds run 0 to 223, then 256 onward, and never reach the held-out rooms 224 to 255.
- The 30-minute run took 25,752 steps and saw about 6,400 different rooms.
- Note that rung 3 only moves blockers. So "unlimited rooms" here means unlimited blocker layouts, always with the same four lit pillars.

## Training

- **Loss.** Relative L1: the sum of |error| over the sum of the target, per batch.
- **Recipe.** Rung 3's stable recipe: Adam, a peak learning rate of 5e-4, a 5% warm-up, cosine decay over elapsed time, and gradient clipping at 1.
- **Overfit gate.** On seed 0, with 65,536 fixed points and 2,000 steps, it reached 0.030, against a noise floor of 0.013. It passed. Its error was still falling.
- **Full run.** The training loss went from 0.11 at step 1,000 to 0.061 at step 10,000 and 0.049 at step 20,000. That loss is measured against 36-ray targets, so most of it is target noise.

## Results

### Irradiance at surface points

There are 16,384 random face points per room, scored against 256-ray targets.

| Rooms | Rel L1 |
|---|---|
| Training seeds (32 rooms, every 7th seed) | 0.0148 |
| Held out, seeds 224–255 | 0.0154 |
| Noise floor (two targets against each other) | 0.0125 |
| Rung 4 seeds 0–15, never trained on | 0.6090 |

Train and held out are nearly equal, so there is no overfitting to blocker layouts. Both sit just above the noise floor.

### Where the held-out error sits

These numbers are over 8 held-out rooms, 131k points.

By how enclosed a point is. This is the share of 64 near-field rays that hit something inside INTERVAL0. A high share means a crease, a contact or a narrow gap.

| Hit fraction | Share of points | Rel L1 | Share of the error |
|---|---|---|---|
| 0 | 41.5% | 0.012 | 31% |
| 0.01–0.25 | 29.5% | 0.017 | 30% |
| 0.25–0.5 | 22.2% | 0.023 | 26% |
| over 0.5 | 6.9% | 0.054 | 13% |

By how fast the light changes across the face. This is the relative change in irradiance half a voxel away, summed over both face directions. A high value means a shadow edge.

| Relative change | Share of points | Rel L1 | Share of the error |
|---|---|---|---|
| under 0.1 | 80.5% | 0.014 | 66% |
| 0.1–0.25 | 14.7% | 0.031 | 24% |
| 0.25–0.5 | 3.3% | 0.048 | 6.5% |
| over 0.5 | 1.5% | 0.115 | 3.3% |

How to read this:

- The error does rise in contact regions and at shadow edges. It is 4× the flat-region error in the most enclosed points and 8× at the sharpest edges.
- But those points are few. The worst buckets of each table together hold only about 10–15% of the error. Most of the error sits in smooth, open regions, and much of it is target noise.
- So at 32³, the feature volume alone gets contact shadows and shadow edges mostly right. Exact near-field rays on top are not needed for rooms like these.
- That may change at a finer grid or with thinner geometry. Blockers here are at least 2 voxels wide.

### Held-out pictures

The tiles are cascade | decoder | rung 3 lobe model | 4× the decoder's absolute error. The cascade picture is reference.py's: 64 near-field rays, denoised. The decoder needs no rays and no denoiser. It gives each pixel's irradiance directly.

| Room | Decoder rel L1 | Decoder brightness | Rung 3 lobes rel L1 | Rung 3 lobes brightness |
|---|---|---|---|---|
| s224 (`out/decoder/held_s224.png`) | 0.0275 | 0.998 | 0.163 | 0.838 |
| s225 (`out/decoder/held_s225.png`) | 0.0258 | 0.992 | 0.175 | 0.825 |

The decoder is about 6× more accurate than rung 3, and it has none of rung 3's darkening. The error panel shows mostly the cascade picture's own leftover noise. There is a little extra at the base of the blockers and along their vertical edges.

### Cornell and the hero room, at 64³

| Scene | Irradiance rel L1 | Decoder picture rel L1 | Decoder brightness | Rung 3 lobes rel L1 | Rung 3 lobes brightness |
|---|---|---|---|---|---|
| Cornell (`out/decoder/cornell.png`) | 11.8 | 11.4 | 12.4 | 0.997 | 0.003 |
| Hero room (`out/decoder/room64.png`) | 0.69 | 0.75 | 1.05 | 0.289 | 0.714 |

Both fail:

- **Cornell.** It is lit by one white ceiling light. The decoder paints the box pink and violet, which are the rung 3 pillar colors, at 12× the brightness.
- **Hero room.** Its total brightness is about right (1.05). But the floor and walls are pink and violet where the cascade is warm white and blue.
- **The cause.** The decoder does not read the light from the emission input. It learned rung 3's four fixed pillar lights. The rung 4 result (0.61) confirms this on 32³ procgen rooms, with no change of grid size involved.

Rung 3's lobe model is less wrong on the hero room. Its march carries emission through the volumes, so the light's color comes from the scene. It still fails on Cornell, by going dark.

## Timing in PyTorch

These are on MPS, the M2 Max. Each is the mean of 10 runs after a warm-up. The decoder is timed at a given number of surface points.

| Scene | Conv net, once per change | Decoder at 256² (fp32 / fp16) | Decoder at 1080p (fp32 / fp16) |
|---|---|---|---|
| 32³ room | 4.1 ms | 1.83 / 1.58 ms | 54.4 / 46.4 ms |
| 64³ hero room | 18.9 ms | 1.92 / 1.63 ms | 55.6 / 49.1 ms |

The 1080p numbers were measured directly at 1920×1080 points, not scaled up.

PyTorch is the wrong place to judge the per-frame cost:

- Each op writes its full output to memory. The 70-wide input alone is about 580 MB per 1080p frame in fp32.
- A fragment shader keeps everything in registers. It reads 16 trilinear texels (4 levels × 4 RGBA16F textures) and does the MLP.
- The math is about 18.5k FLOPs × 2.07M pixels, or 38 GFLOP per 1080p frame. The M2 Max peaks at about 13.6 TFLOPS in fp32, so that is about 3 ms at peak. Realistically it is 4 to 8 ms, which is more than the plan's estimate of 1 to 3 ms.
- At 256² it is 2.4 GFLOP, well under 1 ms.

If 1080p needs to be faster, the first knobs are a narrower first layer (fewer features per level), or rendering the irradiance at half resolution and upsampling it.

## What to do next

1. **Train on lights that move.** The results above are the next step. Use rung 4 rooms, or a mix of rung 3 and rung 4, held out the same way. Then check whether held-out error on rung 4, Cornell and the hero room comes down. Nothing in the model needs to change for this, only the data stream (`FAMILY` in `train_decoder.py`).
2. **Retest the near field after that.** The finding that exact near-field rays are not needed holds for rung 3 rooms at 32³. Check it again on the more varied data, and at 64³.
3. **Then the Metal fragment shader,** to measure the real per-frame cost.

## Decision: relative L2 is the training loss (Dec 13)

The user decided to make relative L2 the decoder's training loss, without the planned side-by-side check against relative L1. The reason is in the plan's "Loss" section. The ray-traced targets are noisy and skewed. Relative L1 learns each target's median, which sits below the mean where few rays find the light. L2 learns the mean, which is the true light.

**The loss.** It is in `train_decoder.py` as `rel_l2`. Each point's squared error, per channel, is divided by the square of the model's own prediction plus a floor:

```
((p - y) / (p.detach() + L2_FLOOR * scale)) ** 2, averaged
```

- The prediction is detached, so the denominator is not trained. Dividing by the noisy target instead would bring the bias back.
- `scale` is the room's largest emission, the same value the model's input is normalized by. So the loss does not depend on the light's strength.

**The floor, `L2_FLOOR = 0.01`.** It is 1% of the room's largest emission. I measured how that compares with the light in 8 held-out rung 3 rooms, at 256 rays:

- the median irradiance is 0.38 of the largest emission;
- the 5th percentile is 0.098, and the 1st percentile 0.027;
- only 0.46% of channel values fall below 0.01.

So the floor only changes the loss in the darkest half percent of points. There, it stops a near-zero prediction from blowing up the weight of its error.

**Flags.** `--loss l2` is the default for `train` and `overfit`. `--loss l1` gives the first run's relative L1. `--rays` sets the near-field rays per training target (default 36, a square). Evaluation stays relative L1, against 256-ray targets.

**Not done.** The planned loss check (runs on 9-ray targets, with each loss in turn) was dropped. One run had started and was stopped after 36 seconds. It left no checkpoint. So there is no measured comparison yet between the two losses. The first model, trained with relative L1 on 36-ray targets, scores a held-out brightness of 0.9999 overall, 1.0006 on the most enclosed points and 1.0104 on shadow edges. That is against 256-ray targets from the new kernel. So at 36 rays, the median bias was not visible on rung 3 rooms.

**Also new:** `uv run python train_decoder.py compare --tags "" _x` scores several checkpoints on the same held-out points and 256-ray targets. It reports overall, enclosed and shadow-edge rel L1 and brightness, and writes cascade | model | ... pictures of s224 and s225 to `out/decoder/compare_s*.png`.

## Steps 4 and 5 built: varied lights, symmetry, a room pool and the wide family (Dec 13)

This follows "Per-pixel decoder: data and training strategy" in `notes/step4-general-model-plan.md`. Its goal is to stop the model from memorizing lights, so that it reads lights, geometry and albedo from the scene. Nothing was trained.

### The wide family

`procgen.py` has a new family, `wide`. It varies everything the decoder has to read:

- **Lights.** Each room has 1 to 6 lights. Each light is a pillar, a box on the floor, a thin panel set into a wall or the ceiling, or a small floating hot spot. Colors and strengths are random. A third of the rooms have one light 3 to 6 times brighter than the rest.
- **Light strength by kind.** Small lights get more strength, so that they still matter next to a pillar. The gain is 1× for pillars, 1.5× for boxes, 3× for panels and 8× for hot spots.
- **Geometry.** Rooms can have blockers, beams under the ceiling, thin one-voxel plates and shelves, and up to two openings in the side and back walls. A quarter of the rooms are open at the front, as the Cornell box is.
- **Materials.** Each wall, the floor and the ceiling get their own albedo. A fifth of these surfaces, and a third of the objects, get a strongly saturated color.
- **Glass** stays out for now.

Each light gets its own emission color, so a light can be found again from the emission grid. The procgen self-check now also covers `wide`, at 32³ and 64³. It asserts that every light is visible in the emission grid and that no two lights share a color. All five families pass.

### The training mix and the room pool

Training rooms come from `mix(seed)` in `train_decoder.py`. The wide family makes up 80% of the rooms, and rungs 2 to 4 share the other 20%. A fifth of the rooms are 64³.

The rooms live in a pool (`--pool 24`). Each room is traced once per light, in white, at procgen's strength. Every step then does four things without tracing again:

1. It picks a pool room at random.
2. It gives each light a random color and strength (`recolor`). Each color's largest channel is 1, and 30% of lights get a strongly saturated color. Strength varies from 0.5 to 2× of procgen's. In a third of the rooms with several lights, one light is made 3 to 6× brighter.
3. It applies one of the 8 rotations and mirrors about the vertical axis (`transform`), to the scene and to the points together.
4. It samples 32k fresh surface points, with targets from the recolored room's near field at 36 rays.

Every `--refresh 16` steps, the oldest pool room is replaced. The training stream skips seeds 224–255, and it skips every room with the held-out combination described below.

**Why this works.** With geometry and albedo fixed, the light grid, the bounce and the near field are all linear in each color channel of each light. A recolored room's light grid and bounce are therefore weighted sums of the per-light traces. The near field is then built once from those sums.

**One change to `reference.py`.** `NearField` takes an optional `lit_mask`, which sets the voxels that its bounce interpolation averages over. By default it is the bounce's own nonzero voxels, as before. One light alone reaches fewer voxels than all the lights together. So the per-light sums match a full trace exactly only when they share the full room's mask, which is the union of the per-light masks.

**Emission normalization.** Each step's scale is the recolored room's largest emission, so the model's invariance to light strength holds as before.

**Cost**, from a smoke test of the pool code, with no training:

- Tracing a room into the pool takes about 210 ms on average, with 4 lights per room. A 64³ room with 6 lights takes up to 0.74 s.
- A step's sample without a refresh takes 7–19 ms.
- At one refresh every 16 steps, the target work should be roughly a quarter of the step time.
- Memory: about 5.5 GB for a 24-room pool, plus 6.6 GB for the test tiers.

### Three test tiers

`make_tiers` builds three tiers. None of their rooms is ever trained on.

- **Held-out seeds:** the training mix on seeds 224–255. That is 30 rooms once the held-out combination is removed.
- **Held-out combination:** 16 wide rooms that have a ceiling panel and an open front. Training sees each of these features, but never the two together.
- **Never trained:** the Cornell box and the hero room.

Every 1,000 steps, training prints each tier's rel L1 on up to 8 rooms per tier at 4,096 points. The final evaluation scores every tier room at 16,384 points. It also breaks down the held-out error, makes pictures of two held-out rooms, one held-out-combination room, Cornell and the hero room, and reports frame time and parameters.

### Self-check numbers

`uv run python train_decoder.py check` runs these. It does not train. The room is wide seed 0, with 4 lights, and the check uses 16,384 points at 256 rays.

- **Linearity.** The sum of the single-light traces matches a full trace of the combined lights to within float error. With the same rays, rel L1 is 2.6e-8 with procgen's colors and 3.1e-8 with random colors.
- **Noise floor.** For scale, a second 256-ray target against the first gives 0.0221.
- **Symmetry.** Each test compares a carried-over target against a fresh trace of the turned room:
  - mirror: rel L1 0.0263, brightness 1.0062
  - half turn: rel L1 0.0269, brightness 1.0030
  - quarter turn: rel L1 0.0632, brightness 0.9924

The mirror and the half turn match within ray noise. Both targets carry their own noise, so about 0.022 to 0.03 is the floor here.

The quarter turn is off by more, because the octahedral direction grid has its pole along z. Mirrors of x and z are symmetries of that grid, but swapping x and z is not. A quarter-turned room's carried-over target therefore holds the cascade's grid error in a different orientation from a fresh trace. Brightness still agrees within 0.8%.

The default keeps all 8 transforms, as the plan says. `--symmetries 4` limits training to the 4 mirrors that are exact for the grid.

### Contact sheet

`uv run python train_decoder.py contact` writes `out/decoder/wide_contact_sheet.png`. It shows 24 wide rooms (seeds 0–23, of which 5 are at 64³), rendered with the exact cascade and labeled with their light kinds. It needs a check by eye before any training.

The camera stands at the front and looks level, so ceiling panels and hot spots are often out of view, though their light is not.

### The 1-hour run (step 6), not started

```
uv run python train_decoder.py train --minutes 60 --level0 one --points 32768 --tag _wide
```

The other settings stay at their defaults: relative L2, 36 rays, a pool of 24 rooms, a refresh every 16 steps and 8 symmetries. The checkpoint goes to `out/decoder/model_wide.pt`, and the pictures go to `out/decoder/*_wide.png`.

## The 1-hour wide run: results (Dec 13)

The run used this command:

```
uv run python train_decoder.py train --minutes 60 --level0 one --points 32768 --symmetries 4 --tag _wide
```

It differs from the plan above in one setting. It trains on the 4 mirrors that are exact for the direction grid, not all 8 symmetries. The checkpoint is `out/decoder/model_wide.pt`, and the full log is `out/decoder/log_wide.txt`.

### Summary

- The model now follows the scene's lights. Cornell went from rel L1 11.8 in the first run to 0.44, and the hero room went from 0.69 to 0.26. The first run's failure, where the decoder had learned rung 3's fixed pillar lights, is gone.
- Held-out error is about 0.21 to 0.23. That is far above the 0.023 noise floor, and far above the first run's 0.015 on rung 3 alone. The wide family is a much harder task, and one hour of training does not get close to the floor.
- Brightness is right on held-out rooms (1.00). On the never-trained rooms it is low: Cornell 0.72 and the hero room 0.89.
- The pictures show a clear color problem. The decoder's light is too gray. It loses much of the colored bounce from walls and the tint of colored lights.

### Training

- 44,147 steps in 3,600 s, at 82 ms per step. About 23% of that time went to making targets.
- The step time held steady at 81–83 ms for most of the run. A few early stretches ran at 68–77 ms, and a few later ones at 84–91 ms. That spread may be other work on the GPU, since the coder session was active on this Mac during the run, but the log cannot tell.
- The pool of 24 rooms traced in 2.7 s, at 3.8 lights per room.
- Large loss spikes came only early. The logged samples (every 100th step) show loss values of 8 to 36 between steps 600 and 1,200, and none above 5 after that. Gradient clipping held them, as before.

### The three test tiers over time

These are the in-training checks: up to 8 rooms per tier at 4,096 points each. "Bright." is brightness, the prediction's total over the target's.

| Step | Held-out seeds rel L1 | Bright. | Held-out combination rel L1 | Bright. | Cornell + hero rel L1 | Bright. |
|---|---|---|---|---|---|---|
| 1,000 | 0.784 | 1.19 | 0.983 | 1.34 | 0.964 | 0.65 |
| 5,000 | 0.376 | 1.04 | 0.449 | 1.07 | 0.572 | 0.80 |
| 10,000 | 0.324 | 0.93 | 0.325 | 0.91 | 0.516 | 0.63 |
| 15,000 | 0.285 | 1.05 | 0.293 | 1.02 | 0.371 | 0.82 |
| 20,000 | 0.282 | 1.09 | 0.281 | 1.06 | 0.364 | 0.82 |
| 25,000 | 0.253 | 0.96 | 0.253 | 0.98 | 0.396 | 0.74 |
| 30,000 | 0.254 | 1.00 | 0.252 | 1.01 | 0.329 | 0.87 |
| 35,000 | 0.251 | 1.02 | 0.242 | 1.00 | 0.334 | 0.82 |
| 40,000 | 0.250 | 1.03 | 0.242 | 1.02 | 0.316 | 0.84 |
| 41,000 | 0.251 | 1.03 | 0.244 | 1.03 | 0.311 | 0.85 |

The held-out tiers improve quickly until about step 25,000 and then flatten near 0.24–0.25. The never-trained tier keeps improving slowly, from about 0.36 at step 20,000 to 0.31 at the end. The learning rate follows a cosine schedule to zero over the hour, so part of the late flattening is the schedule.

The held-out combination tracks the held-out seeds closely all the way. Rooms with a ceiling panel and an open front together are no harder than the rest, so the model combines features it saw apart.

### Final evaluation

Every tier room is scored at 16,384 points against 256-ray targets.

| Tier | Rooms | Rel L1 | Brightness |
|---|---|---|---|
| Held-out seeds | 30 | 0.229 | 1.000 |
| Held-out combination | 16 | 0.214 | 1.004 |
| Never trained, both | 2 | 0.322 | 0.831 |
| Cornell | 1 | 0.440 | 0.718 |
| Hero room | 1 | 0.262 | 0.886 |
| Noise floor | | 0.023 | |

The held-out error is spread almost evenly over the kinds of point. By near-field hit fraction it runs from 0.24 in open regions to 0.27 in the most enclosed ones. By relative change over half a voxel it runs from 0.23 in flat regions to 0.34 at the sharpest edges. In the first run, contact and edge points were 4–8× worse than flat ones. Here they are at most 1.5× worse. The error is no longer about fine detail. It is a broad error over whole surfaces.

### Pictures

Each picture's tiles are cascade | decoder | rung 3 lobe model | 4× the decoder's absolute error. The rung 3 lobe model was trained only on rung 3 rooms, so its column is not a fair comparison on these rooms. It is kept because the picture code draws it.

| Picture | Room | Decoder picture rel L1 | Decoder brightness |
|---|---|---|---|
| `out/decoder/cornell_wide.png` | Cornell | 0.452 | 0.743 |
| `out/decoder/room64_wide.png` | Hero room | 0.291 | 0.933 |
| `out/decoder/s224_wide.png` | Held-out seed 224 | 0.100 | 1.029 |
| `out/decoder/s225_wide.png` | Held-out seed 225 | 0.185 | 1.038 |
| `out/decoder/s1000003_wide.png` | Held-out combination | 0.221 | 1.146 |

The 4× error tile saturates at this error level, so it shows where the error is but not how much.

**The decoder's light is too gray.** In Cornell, the cascade's floor and back wall pick up a warm tint from the light and red and green bleed from the side walls. The decoder's version is a neutral gray. The hero room loses most of the warm and blue tints from its colored pillars. The held-out rooms show the same thing, for example the green tint on the wall in s225.

To put a number on it, I measured the mean saturation of the lit pixels in the cascade tile and the decoder tile. Saturation here is (max − min) / max per pixel.

| Room | Cascade | Decoder |
|---|---|---|
| Cornell | 0.392 | 0.213 |
| Hero room | 0.211 | 0.144 |
| s224 | 0.091 | 0.070 |
| s225 | 0.208 | 0.162 |
| s1000003 | 0.158 | 0.102 |

The decoder keeps only 55–80% of the cascade's color. A likely cause is the per-light recoloring. Each step gives the lights random colors, so the model may be learning to hedge toward the average color rather than reading each light's color from the emission input. This is a guess from the pictures and has not been tested.

**Dark surfaces come out too bright.** In s1000003, the dark pillar in front is near black in the cascade and mid-gray in the decoder. That room's brightness is 1.15. Since the picture shades with the surface albedo, this means the decoder predicts too much light reaching that pillar's front face.

### Timing and size

These were measured at the end of the run, in PyTorch on MPS.

| Scene | Conv net, once per change | Decoder at 256² (fp32 / fp16) | Decoder at 1080p (fp32 / fp16) |
|---|---|---|---|
| 32³ room | 3.4 ms | 1.96 / 1.69 ms | 54.8 / 46.4 ms |
| 64³ hero room | 14.1 ms | 2.03 / 1.65 ms | 59.1 / 49.5 ms |

The decoder MLP does 17,536 FLOPs per pixel, plus 1,024 for the trilinear reads. That is a little less than the first run's 18.5k, because `--level0 one` makes level 0 cheaper. The encoder has 127,280 parameters, and the decoder MLP has 8,899, which is 17.8 KB in fp16.

## Why the wide model is gray: it never reads color (Dec 14)

`model_wide.pt` outputs R = G = B to within about 1% everywhere. I checked three checkpoints to find out why. No training was run for this.

### Summary

- None of the three decoders reads color from its input, including the first run's `model.pt`, which looked colored.
- The rung 3 models output the same fixed color everywhere. Every rung 3 room has the same four light colors, so a constant color was correct for their training rooms.
- With random light colors, the best constant color is gray, and that is what the wide model learned.
- The cause is therefore neither the L2 loss nor a bug in the recoloring. Recoloring only exposed a model that was color-blind all along.

### What I measured

The three checkpoints were:

- `model.pt`: L1 loss, rung 3's fixed lights, 30 minutes.
- `model_l0one.pt`: relative L2 loss, rung 3's fixed lights, 10 minutes.
- `model_wide.pt`: relative L2 loss, the wide mix with per-light recoloring, 60 minutes.

Each was scored on four room sets:

- rung 3 held-out seeds 224–227;
- the first four wide held-out seeds (224 and up, skipping the held-out combination), with procgen's own light colors;
- the same four wide rooms, recolored once by `recolor` with a fixed seed;
- the Cornell box.

Each room uses 16,384 points against 256-ray targets, with the same sampling as `compare`. R/G and B/G are channel sums over all points. Chroma is the mean over points of (max − min) / max of the RGB irradiance. A gray prediction has a chroma of 0.

| Rooms | Source | R/G | B/G | Chroma | Rel L1 R / G / B |
|---|---|---|---|---|---|
| rung 3 held-out | target | 1.624 | 1.883 | 0.477 | |
| | `model.pt` | 1.624 | 1.882 | 0.475 | 0.018 / 0.022 / 0.016 |
| | `model_l0one.pt` | 1.621 | 1.879 | 0.473 | 0.028 / 0.031 / 0.025 |
| | `model_wide.pt` | 0.997 | 1.004 | 0.015 | 0.143 / 0.492 / 0.209 |
| wide held-out, procgen colors | target | 1.176 | 0.939 | 0.383 | |
| | `model.pt` | 1.598 | 1.864 | 0.463 | 4.22 / 2.88 / 6.60 |
| | `model_l0one.pt` | 1.636 | 1.887 | 0.466 | 4.44 / 2.94 / 6.82 |
| | `model_wide.pt` | 0.999 | 1.002 | 0.009 | 0.214 / 0.238 / 0.185 |
| wide held-out, recolored | target | 0.612 | 0.764 | 0.333 | |
| | `model.pt` | 1.607 | 1.868 | 0.463 | 8.57 / 2.70 / 7.92 |
| | `model_l0one.pt` | 1.643 | 1.891 | 0.467 | 8.91 / 2.75 / 8.16 |
| | `model_wide.pt` | 0.999 | 1.001 | 0.009 | 0.322 / 0.225 / 0.148 |
| Cornell | target | 1.177 | 0.665 | 0.463 | |
| | `model.pt` | 1.600 | 1.889 | 0.467 | 10.0 / 7.15 / 22.0 |
| | `model_l0one.pt` | 1.743 | 2.032 | 0.488 | 11.9 / 7.76 / 25.7 |
| | `model_wide.pt` | 0.998 | 1.005 | 0.015 | 0.490 / 0.422 / 0.378 |

The two rung 3 models give R/G about 1.6 and B/G about 1.9 on every set, whatever the target is. That is the color of rung 3's light. Every rung 3 seed has the same four light colors, which I checked on seeds 0, 5, 224 and 300. The wide model gives 1.00 and 1.00 on every set.

### Channel-swap probe

For this probe, I swapped the R and B channels of the input. I did it once for the emission and once, separately, for the albedo. Light transport is independent per channel, so the correct output is the original output with R and B swapped.

The probe compares the new output against two things:

- the original output with its R and B swapped. A value near 0 means the model reads color.
- the original output unchanged. A value near 0 means the model ignores color.

For scale, the original output against its own swap is also given.

| Rooms | Swap | Model | Against swapped original | Against unchanged original | Original against its swap |
|---|---|---|---|---|---|
| wide, recolored | emission | `model.pt` | 0.122 | 0.0004 | 0.122 |
| | | `model_l0one.pt` | 0.120 | 0.0007 | 0.120 |
| | | `model_wide.pt` | 0.0049 | 0.0020 | 0.0040 |
| | albedo | `model.pt` | 0.123 | 0.0016 | 0.122 |
| | | `model_l0one.pt` | 0.121 | 0.0024 | 0.120 |
| | | `model_wide.pt` | 0.0062 | 0.0033 | 0.0040 |
| Cornell | emission | `model.pt` | 0.135 | 0.0005 | 0.135 |
| | | `model_l0one.pt` | 0.129 | 0.0003 | 0.129 |
| | | `model_wide.pt` | 0.0117 | 0.0075 | 0.0079 |
| | albedo | `model.pt` | 0.137 | 0.0041 | 0.135 |
| | | `model_l0one.pt` | 0.130 | 0.0031 | 0.129 |
| | | `model_wide.pt` | 0.0321 | 0.0300 | 0.0079 |

All three models leave their output almost unchanged when R and B are swapped in the input. The rung 3 models stay within 0.05% for an emission swap and within 0.4% for an albedo swap. Neither model reads color from either input.

The wide model's output is so close to gray that swapping it hardly changes anything. Even so, its output also moves less than its own swap would. For example, on the recolored rooms, the emission swap moves the output by 0.0020, against 0.0049 for a true swap.

### Verdict

- **The L2 loss is not the cause.** The L1 model is just as color-blind as the L2 ones. It looked colored only because it had memorized rung 3's light color.
- **The recoloring is not the cause either, and it is not buggy.** The linearity self-check earlier in this file already matched recolored traces to full traces at 3e-8, and the coder confirmed the batches have colored targets. What recoloring does is make the memorized constant wrong. The constant that best fits random colors is gray.
- **The real cause is that the network has not learned to carry three independent color channels.** The physics is separate per channel. Channel c's irradiance depends only on channel c's emission, albedo and sigma. The encoder's ReLU convolutions mix the 9 input channels from the first layer on. Learning to keep three linear transports apart is hard, and it is a small part of the loss next to geometry and brightness. In one hour, the model got brightness right (1.00 on held-out rooms) and left color at the average.

### Proposed fix (not run)

A new run needs the user's approval. I would build color into the architecture rather than hope the model learns it.

**1. Per-channel weight sharing. This is my recommendation.**

- Run the encoder once per color channel, with a 3-value input per voxel: (emission_c, sigma_c, albedo_c). The three channels go through as a batch of 3, with shared weights.
- The MLP outputs one value per channel.
- Color then follows the input exactly, by construction. The channel-swap test passes with no training.
- Each step also gets 3 grayscale training examples instead of one colored one.
- The cost:
  - The encoder does 3× the work, but its first layer gets narrower.
  - The feature volume grows 3×.
  - Most important for real time, the per-pixel MLP runs 3 times. That is about 52k FLOPs per pixel at H = 64.
  - Narrowing H to about 40 brings the MLP back near today's cost. Whether that is accurate enough would need checking.

**2. A cheaper first try: keep the RGB model and add channel-permutation augmentation.**

- This would be applied to emission, albedo, sigma and the target together, as an exact symmetry like the spatial mirrors.
- It costs nothing at run time.
- I rate it less likely to work. The recolored stream already gives the model uncorrelated light colors, and it still settled on gray.

Either way, the next run should report the channel-swap probe and the per-set chroma as standard checks next to rel L1 and brightness.

## Per-channel architecture (Dec 15)

`train_decoder.py --arch perchannel` builds `PerChannel`, after Gai et al. 2025 (arXiv 2508.08826). It runs one network per color channel with shared weights, so it cannot ignore color the way `model_wide.pt` did. Swapping two input channels swaps the same two output channels exactly, by construction. The joint network stays the default. No training was run beyond the smoke tests below.

### Layout

- A density trunk reads sigma once per scene. When sigma is tinted, as in the Cornell box's glass cube, it runs once per channel instead. That is exact too.
- The channel trunk runs on each channel's emission and albedo, as a batch of three, guided by the density features at every level.
- On MPS a 3D convolution costs about the same at 16 channels as at 32, even pointwise. So a batch of three at full resolution cost about 3.7 times the joint step. Only the density trunk now works at full resolution. Level 0's features come from it alone, the same for every channel. The channel trunk starts at level 1, on emission and albedo averaged over 2 × 2 × 2 voxels.
- The decoder runs once per channel: 8 features per level and channel, plus the normal and the position in the voxel, then 40, 40 and 1.

### Size and cost

| | joint | per-channel |
|---|---|---|
| encoder parameters | 127,280 | 68,464 |
| decoder MLP parameters | 8,899 | 3,241 |
| MLP FLOPs per pixel | 17,536 | 18,960 |
| trilinear reads per pixel, FLOPs | 1,024 | 1,536 |
| training step at 32³, 32k points | 40 ms | 73 ms |
| training step at 64³, 32k points | 259 ms | 336 ms |

### Smoke tests

`overfit` on its rung 3 room (seed 0), relative L2 loss:

| steps | joint rel L1 | joint chroma | per-channel rel L1 | per-channel chroma |
|---|---|---|---|---|
| 300 | 0.084 | 0.475 | 0.251 | 0.000 |
| 2000 | 0.031 | 0.476 | 0.054 | 0.471 |

The target's chroma is 0.476, and the noise floor is 0.013. The per-channel model stays gray for about 900 steps, then picks up color. This room flatters the joint network. Every rung 3 room has the same light colors, so the joint network can output one fixed color. The per-channel network has to carry each light's color through the pyramid.

### Evaluation

Every eval tier now also prints the output's chroma against the target's, and the red-blue swap probe from the section above. On two wide held-out rooms, `model_wide.pt` gives chroma 0.009 against the target's 0.249, and the swap moves its output by 0.0075 against a true swap's 0.0043, which confirms the earlier finding.

## The 1-hour per-channel run: results (Dec 15)

The run used this command:

```
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --symmetries 4 --points 32768 --minutes 60 --tag _perchannel
```

It ran at commit 1854930, with the direct-light teacher. The checkpoint is `out/decoder/model_perchannel.pt`, and the log is `out/decoder/log_perchannel.txt`.

### Summary

- **Color is fixed.** The red-blue swap probe gives 0.0000 on every tier. The output's chroma is now 0.24–0.35, against the targets' 0.31–0.46. The wide model's chroma was 0.01–0.02.
- **Accuracy is worse than the wide model on every tier.** Held-out error went from 0.24 to 0.31. The never-trained rooms went from 0.32 to 0.50, and their brightness from 0.83 to 0.63.
- **The run got about a third of the wide run's steps.** It did 15,452 steps against the wide run's 44,147. Part of that is the heavier model and the 64³ chairs rooms. Part of it is contention from another job, described below.
- **The living room fails badly.** It scores rel L1 1.81 with brightness 2.30. The floor and rug are far too bright, and the back wall is too dark.

### Training

- 15,452 steps in 3,600 s, at 233 ms per step. About 41% of the time went to making targets.
- The coder's estimate was about 28,000 steps, at about 128 ms per step on average.
- **The GPU was idle at the start, but not for the whole run.** About 10 minutes in, another session started `text_furniture.py data` in FromThinAir. That job runs 10 CPU worker processes, and it was still running when training ended. The step time went from 166 ms at that point to 225 ms by the end. A Parallels VM was also running, at about 20% CPU. So a share of the slowdown is contention, and the step count is lower than it would have been on an idle machine.
- The in-training checks were noisy until about step 11,000. Held-out error jumped between 0.34 and 0.69, and brightness between 0.81 and 1.44. After that they settled.

| Step | Held-out seeds rel L1 / bright. | Held-out combination | Never trained |
|---|---|---|---|
| 2,000 | 0.507 / 0.81 | 0.607 / 0.85 | 0.596 / 0.96 |
| 6,000 | 0.387 / 0.98 | 0.451 / 1.04 | 0.502 / 0.71 |
| 11,000 | 0.341 / 1.05 | 0.343 / 0.94 | 0.450 / 0.75 |
| 13,000 | 0.312 / 1.02 | 0.330 / 0.96 | 0.473 / 0.65 |
| 15,000 | 0.299 / 0.98 | 0.332 / 0.93 | 0.519 / 0.59 |

At step 15,000, the wide run was at 0.285, 0.293 and 0.371. So on the held-out tiers, the per-channel model is close to the wide model at the same step. On the never-trained rooms it is clearly behind, and it was getting darker over the last 4,000 steps.

### Both models on the same rooms

Each model was scored on the same rooms, at 16,384 face points per room, against 256-ray targets from the direct-light teacher.

The tiers differ from the ones in the wide run's own write-up. With `--chairs 0.5`, the held-out seeds tier now includes chairs rooms, so it has 32 rooms instead of 30. The held-out chairs set is the chairs family's seeds 224–231. Training never sees those seeds, in any family. The raw output is in `out/decoder/eval_perchannel_vs_wide.txt`.

Chroma is the mean over points of (max − min) / max. The swap columns are the red-blue swap probe. The first is the swapped output against the original output with its own R and B swapped, where 0 means the model reads color. The second is the original output against its own swap, which gives the scale.

| Rooms | Model | Rel L1 | Brightness | Chroma (target) | Swap: against true swap | Swap: scale |
|---|---|---|---|---|---|---|
| Held-out seeds (32) | per-channel | 0.310 | 1.059 | 0.351 (0.443) | 0.0000 | 0.190 |
| | wide | 0.245 | 0.999 | 0.012 | 0.0096 | 0.0066 |
| Held-out combination (16) | per-channel | 0.307 | 1.086 | 0.267 (0.310) | 0.0000 | 0.146 |
| | wide | 0.210 | 0.996 | 0.010 | 0.0072 | 0.0053 |
| Held-out chairs (8) | per-channel | 0.414 | 1.058 | 0.277 (0.394) | 0.0000 | 0.166 |
| | wide | 0.305 | 1.057 | 0.013 | 0.0153 | 0.0065 |
| Never trained (2) | per-channel | 0.505 | 0.632 | 0.242 (0.381) | 0.0000 | 0.202 |
| | wide | 0.322 | 0.831 | 0.018 | 0.0219 | 0.0087 |
| Cornell | per-channel | 0.648 | 0.504 | 0.272 (0.463) | 0.0000 | 0.191 |
| | wide | 0.440 | 0.718 | 0.015 | 0.0354 | 0.0079 |
| Hero room | per-channel | 0.432 | 0.698 | 0.214 (0.300) | 0.0000 | 0.211 |
| | wide | 0.262 | 0.886 | 0.021 | 0.0166 | 0.0090 |
| Living room | per-channel | 1.806 | 2.296 | 0.269 (0.362) | 0.0000 | 0.149 |
| | wide | 0.527 | 0.873 | 0.020 | 0.0195 | 0.0128 |

The per-channel model still reaches only about 60–80% of the target's chroma. Its color is exact in how it follows the input, but it is muted. The held-out noise floor is 0.016.

### The living room

These scores use the voxel-face path, the same scoring as the tiers above.

| Model | Teacher | Rel L1 | Brightness |
|---|---|---|---|
| per-channel | direct | 1.806 | 2.296 |
| per-channel | cascade | 1.771 | 2.244 |
| wide | direct | 0.527 | 0.873 |
| wide | cascade | 0.523 | 0.854 |

The earlier figure for the wide model was rel L1 0.699 with brightness 0.639, and these numbers do not reproduce it. The living room picture's own numbers do match it closely: picture rel L1 0.709, brightness 0.638. So the earlier figure was most likely the picture score, which uses camera-visible pixels, not the voxel-face score.

### Pictures

Each picture's tiles are cascade | decoder | rung 3 lobe model | 4× the decoder's absolute error.

| Picture | Decoder picture rel L1 | Decoder brightness |
|---|---|---|
| `out/decoder/living_room_perchannel.png` | 0.782 | 1.186 |
| `out/decoder/living_room_wide.png` (for comparison) | 0.709 | 0.638 |
| `out/decoder/cornell_perchannel.png` | 0.613 | 0.642 |
| `out/decoder/room64_perchannel.png` | 0.616 | 1.023 |
| `out/decoder/s224_perchannel.png` | 0.692 | 1.678 |
| `out/decoder/s225_perchannel.png` | 0.197 | 1.099 |
| `out/decoder/s1000003_perchannel.png` | 0.368 | 1.231 |

What the pictures show:

- **The color is real now.** Cornell's red and green walls and the tinted glass come through, and so do the living room's warm lamp and wall tones.
- **Horizontal banding.** Fine horizontal stripes cross flat faces. They are clearest on the Cornell blocks and on the large blocks in s224. This may come from `--channel-start 2`, where the color features start at level 1, at a 2-voxel spacing. That is untested.
- **Dark surfaces come out too bright.** The dark blocks in s224 come out mid-purple, and that picture's brightness is 1.68. This is the same fault the wide model showed on dark pillars, now stronger.
- **The living room has its light in the wrong places.** The floor and rug are washed out, and the back wall and ceiling are too dark.

### Timing and size

| Scene | Conv net, once per change | Decoder at 256² (fp32 / fp16) | Decoder at 1080p (fp32 / fp16) |
|---|---|---|---|
| 32³ room | 5.3 ms | 6.37 / 5.10 ms | 151.9 / 151.0 ms |
| 64³ hero room | 13.6 ms | 5.08 / 5.24 ms | 131.4 / 144.2 ms |

The MLP does 18,960 FLOPs per pixel, plus 1,536 for the trilinear reads. The encoder has 68,600 parameters, and the decoder MLP has 3,241, which is 6.5 KB in fp16. In PyTorch the decoder is about 2.7 times slower than the joint one at 1080p, since it runs three times. These timings were taken while the other CPU job was still running.

### What this suggests

The architecture fixed color, as designed. What it lost is accuracy, and most of all on rooms unlike the training mix: Cornell, the hero room and the living room.

Two things are mixed together in this run:

- fewer steps, from a heavier model, 64³ chairs rooms and a busy machine;
- the architecture itself.

The in-training checks at equal steps point to steps as the bigger factor on the held-out tiers. They do not explain the never-trained rooms, which got darker late in the run, or the living room's 2.3× brightness. A next run should separate the two causes before anything else is changed.

## The 40,000-step per-channel run: results (Dec 16)

The run used this command:

```
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --symmetries 4 --points 32768 --steps 40000 --tag _perchannel2
```

It is the same setup as the 1-hour per-channel run, with the direct-light teacher. The difference is the budget. This run used the new `--steps` option (commit c521694), so the learning-rate schedule follows the step count instead of the clock. The checkpoint is `out/decoder/model_perchannel2.pt`, and the log is `out/decoder/log_perchannel2.txt`.

A 2-hour time-budget run with the same tag was started first. It was stopped at step 5,000 when the user asked for a step budget instead, and it saved no checkpoint. Its log is kept as `out/decoder/log_perchannel2_stopped.txt`.

### Summary

- **With enough steps, the per-channel model beats the wide model on most tiers.** Held-out error is 0.194 against the wide model's 0.245. The held-out chairs are 0.270 against 0.305. The held-out combination is 0.193 against 0.210.
- **Color stays exact.** The red-blue swap probe gives 0.0000 on every tier. Chroma rose to about 75–95% of the target's, up from 60–80% in the 1-hour run.
- **The never-trained rooms are close to the wide model, and their brightness is now right.** The tier scores 0.328 against wide's 0.322, but with brightness 0.986 against 0.831. Cornell is better than wide, at 0.375 against 0.440. The hero room is a little worse, at 0.304 against 0.262.
- **The living room is still the weak spot.** Its voxel-face score is 0.953 with brightness 1.62, against wide's 0.527 and 0.873. It is about twice as good as the 1-hour run's 1.81. Its picture score is closer to the wide model: 0.725 with brightness 1.05, against wide's 0.709 and 0.638.

### Training

- 40,000 steps in 7,208 s, at 180 ms per step. About 33% of the time went to making targets.
- The 1-hour run did 15,452 steps, so this run had about 2.6 times as many.
- **Contention.** The FromThinAir `text_furniture.py redraw` job, from another session, was running when training started. It was left alone. The monitor last saw it at 09:28, about 47 minutes in, near step 16,700. The rest of the run had the machine to itself. No demo process or coder GPU check showed up in the monitor. The step time reported in the log stayed between 152 and 208 ms. The slowest readings came in the first few minutes, while the redraw job was running, and there was no sudden jump later.

The in-training checks were noisy until about step 20,000, then settled.

| Step | Held-out seeds rel L1 / bright. | Held-out combination | Never trained |
|---|---|---|---|
| 10,000 | 0.375 / 0.95 | 0.341 / 0.92 | 0.553 / 0.57 |
| 15,000 | 0.306 / 1.02 | 0.293 / 1.02 | 0.414 / 0.76 |
| 20,000 | 0.261 / 0.98 | 0.264 / 0.97 | 0.348 / 0.90 |
| 25,000 | 0.232 / 0.93 | 0.245 / 0.94 | 0.389 / 0.73 |
| 30,000 | 0.236 / 1.06 | 0.241 / 1.04 | 0.346 / 1.04 |
| 35,000 | 0.225 / 1.01 | 0.230 / 1.02 | 0.337 / 1.02 |
| 40,000 | 0.220 / 1.01 | 0.221 / 1.01 | 0.324 / 0.98 |

At step 15,000 this run matches the 1-hour run at the same step (0.299, 0.332 and 0.519 there). That supports the earlier reading: the 1-hour run was short of steps, and the architecture was not the main problem. The never-trained rooms no longer drift darker late in the run. Their brightness settles near 1.0 once the learning rate falls.

### Three models on the same rooms

Each model was scored on the same rooms, at 16,384 face points per room, against 256-ray targets from the direct-light teacher. The tiers, chroma and swap columns are as defined in the 1-hour per-channel section above. The raw output is in `out/decoder/eval_perchannel2_vs_others.txt`.

| Rooms | Model | Rel L1 | Brightness | Chroma (target) | Swap: against true swap | Swap: scale |
|---|---|---|---|---|---|---|
| Held-out seeds (32) | per-channel 40k | **0.194** | 1.024 | 0.380 (0.443) | 0.0000 | 0.192 |
| | per-channel 1 h | 0.310 | 1.059 | 0.351 | 0.0000 | 0.190 |
| | wide | 0.245 | 0.999 | 0.012 | 0.0096 | 0.0066 |
| Held-out combination (16) | per-channel 40k | **0.193** | 1.021 | 0.278 (0.310) | 0.0000 | 0.147 |
| | per-channel 1 h | 0.307 | 1.086 | 0.267 | 0.0000 | 0.146 |
| | wide | 0.210 | 0.996 | 0.010 | 0.0072 | 0.0053 |
| Held-out chairs (8) | per-channel 40k | **0.270** | 1.054 | 0.308 (0.394) | 0.0000 | 0.150 |
| | per-channel 1 h | 0.414 | 1.058 | 0.277 | 0.0000 | 0.166 |
| | wide | 0.305 | 1.057 | 0.013 | 0.0153 | 0.0065 |
| Never trained (2) | per-channel 40k | 0.328 | **0.986** | 0.259 (0.381) | 0.0000 | 0.189 |
| | per-channel 1 h | 0.505 | 0.632 | 0.242 | 0.0000 | 0.202 |
| | wide | **0.322** | 0.831 | 0.018 | 0.0219 | 0.0087 |
| Cornell | per-channel 40k | **0.375** | 0.958 | 0.307 (0.463) | 0.0000 | 0.247 |
| | per-channel 1 h | 0.648 | 0.504 | 0.272 | 0.0000 | 0.191 |
| | wide | 0.440 | 0.718 | 0.015 | 0.0354 | 0.0079 |
| Hero room | per-channel 40k | 0.304 | 0.995 | 0.212 (0.300) | 0.0000 | 0.163 |
| | per-channel 1 h | 0.432 | 0.698 | 0.214 | 0.0000 | 0.211 |
| | wide | **0.262** | 0.886 | 0.021 | 0.0166 | 0.0090 |
| Living room | per-channel 40k | 0.953 | 1.618 | 0.374 (0.362) | 0.0000 | 0.228 |
| | per-channel 1 h | 1.806 | 2.296 | 0.269 | 0.0000 | 0.149 |
| | wide | **0.527** | 0.873 | 0.020 | 0.0195 | 0.0128 |

The held-out noise floor is 0.016, as before.

### The living room

These scores use the voxel-face path.

| Model | Teacher | Rel L1 | Brightness |
|---|---|---|---|
| per-channel 40k | direct | 0.953 | 1.618 |
| per-channel 40k | cascade | 0.937 | 1.581 |
| per-channel 1 h | direct | 1.806 | 2.296 |
| wide | direct | 0.527 | 0.873 |

The living room is the only scene where the voxel-face score and the picture score disagree this much. The faces are 62% too bright on average, but the camera-visible pixels are only 5% too bright. That suggests the excess sits on faces the camera does not see, such as the undersides and backs of furniture, or the inside faces of thin parts. That is a guess and has not been checked.

### Pictures

Each picture's tiles are cascade | decoder | 4× the decoder's absolute error. The rung 3 lobe tile was dropped from these pictures (commit fb97014).

| Picture | Decoder picture rel L1 | Decoder brightness |
|---|---|---|
| `out/decoder/living_room_perchannel2.png` | 0.725 | 1.049 |
| `out/decoder/living_room_wide.png` (for comparison) | 0.709 | 0.638 |
| `out/decoder/cornell_perchannel2.png` | 0.384 | 1.031 |
| `out/decoder/room64_perchannel2.png` | 0.439 | 1.227 |
| `out/decoder/s224_perchannel2.png` | 0.269 | 1.254 |
| `out/decoder/s225_perchannel2.png` | 0.113 | 0.942 |
| `out/decoder/s1000003_perchannel2.png` | 0.215 | 1.126 |

What the pictures show:

- **The living room looks right in color and overall level.** The wall is the right warm pink and the lamp glows. The rug and floor are now close in brightness to the cascade. The cushions and the floor in front of the table are a little too warm and too dark.
- **Cornell is much closer.** The red and green walls are correct, and the brightness is right. The floor and ceiling miss some of the colored bleed from the walls, and the shadow next to the red wall is too dark.
- **Horizontal banding is still there.** It is weaker than in the 1-hour run, but it still shows on the large dark faces in s224 and in the hero room. That still points at `--channel-start 2`, which remains untested.
- **Dark surfaces are still too bright.** The dark blocks in s224 come out lighter and bluer than the cascade, and the chair turns olive. The picture's brightness is 1.25, down from 1.68.

### Timing and size

| Scene | Conv net, once per change | Decoder at 256² (fp32 / fp16) | Decoder at 1080p (fp32 / fp16) |
|---|---|---|---|
| 32³ room | 4.2 ms | 3.90 / 3.93 ms | 122.3 / 120.2 ms |
| 64³ hero room | 10.9 ms | 3.96 / 3.96 ms | 125.3 / 123.7 ms |

The model size is unchanged: 18,960 FLOPs per pixel in the MLP, 68,600 encoder parameters, and 3,241 decoder MLP parameters. These timings ran on an idle machine, which explains why they are faster than the 1-hour run's.

### What this suggests

The 1-hour run's weak scores came mostly from too few steps. Given 40,000 steps, the per-channel model reads color exactly and is more accurate than the wide model on every held-out tier and on Cornell. It still trails the wide model on the hero room and the living room.

The open faults are the living room's excess on faces the camera cannot see, the horizontal banding, and dark surfaces that come out too bright. Of these, only the banding has a named suspect, `--channel-start 2`.

## The square banding: the offset-in-voxel input (Dec 16)

Flat walls, the ceiling and the rug showed a faint square grid, both in the app and in the PyTorch mesh pictures. Both models had it. The cascade pictures were smooth.

### Cause

The decoder's last 3 inputs were the point's offset inside its voxel, `o - o.floor()`. That value jumps from 1 back to 0 at every voxel boundary. The MLP learned it as a ramp inside each voxel, so its output was a sawtooth with a period of 1 voxel.

Training points were already jittered across each face, so missing sub-voxel coverage was not the cause. Nothing in training ties the output just before a boundary to the output just after it.

### Evidence

I decoded along a 12-voxel line on the living room's largest wall, every 1/16 voxel. The plot is `out/decoder/banding_profile.png`. The table gives the mean step across voxel boundaries over the mean step elsewhere. A smooth curve gives about 1.

| decoding | wide | perchannel2 |
|---|---|---|
| target, 4096 near-field rays | 1.1 | 1.1 |
| as trained | 3.2 | 17.5 |
| offset input held constant | 1.0 | 1.1 |
| features held at the voxel center | 44.5 | 34.4 |

So the trilinear features are smooth, and the offset input alone makes the steps. On the ceiling the as-trained ratios were 13.4 and 4.2.

The input bought nothing. On 8 held-out rooms, holding it constant gives rel L1 0.2439 against 0.2440 for `model_wide.pt`, and 0.1753 against 0.1754 for `model_perchannel2.pt`.

### Fix, with no retrain

`voxel_offset(n)` in `train_decoder.py` now feeds a constant: 0.5 along the face, and 0 along the normal, where training's face points sit. Both `Decoder.decode` and `PerChannel.decode` use it, and so do the app's four decoder paths. Old checkpoints keep working.

**Still to do at the next real retrain: drop the 3 offset inputs.** The MLP's first layer goes from 70 inputs to 67 for the joint network, and from 38 to 35 for the per-channel model. The app's kernels and `packMLP` padding need the same change, and so does the `voxel_offset` call in both `decode` methods. A constant input only feeds the first layer's bias, so a model trained without it loses nothing.
