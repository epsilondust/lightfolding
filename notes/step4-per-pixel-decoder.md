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
