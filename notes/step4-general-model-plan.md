# Step 4 plan: a general model that approximates radiance cascades

## Status (2026-12-13)

- Steps 2 and 3 are done. Step 2 fit a neural field to the hero room's merged level-0 light. Step 3, measuring that field's size against its error, is the T sweep in `notes/step2-neural-field.md`.
- Rung 0 is done. The generator, the dataset builder and the rung 1 dataset are described in `notes/step4-rung0-dataset.md`.
- The rung 1 light was enlarged from 3³ to 5³, and the rung 1 dataset was rebuilt. A 3³ light spans about one direction texel at every level, and it left soft blotches on the walls. At 5³ the walls fall off smoothly, and the blotches are largely gone (`out/procgen/contact_rung1.png`, against `contact_rung1_3cubed.png`). One room, seed 5, keeps a faint unevenness around the block. This is a visual check only, without brute force.
- Rung 1 is done (2026-12-13), written up in `notes/step4-rung1.md`. One 2.4 MB model covers every rung 1 room. Held-out rel L1 is 0.144, against 0.140 on training rooms and 0.469 for nearest neighbor. Without the probe-to-light offset input it is 0.212. Held-out pictures differ from the cascade's by 0.026 and 0.033. Both pictures still use the cascade's bounce field for the near field.
- Rung 2 is done (2026-12-13), written up in `notes/step4-rung2.md`. With geometry fixed, the cascade is linear in emission to fp32 precision (4.8e-8). Pillars now always have albedo 0.7, lit or not, to keep it that way. Model A, which outputs one response per pillar and sums them by emission, reaches held-out rel L1 0.046 in 2.6 MB. The generic model B reaches 0.099, nearest neighbor 0.240, and the 50 MB exact basis 0.0002. Held-out pictures with model A differ from the cascade's by about 0.006. Decoding a 32³ grid takes 15 ms in plain PyTorch.
- Rung 3 is done (2026-12-13), written up in `notes/step4-rung3.md`. The first full run collapsed. Starting the net as a correction to the mip, with a lower learning rate and gradient clipping, fixed it. The lobe model reaches held-out pass-1 rel L1 0.104, against 0.119 without lobes and 0.461 for the mip. After the bounce the lobe model is at 0.201. Train and held-out agree to within 0.001. Both models are 0.50 MB.
- Rung 3 leaves three open problems. First, the model renders at 0.80 to 0.84 of the cascade's brightness, worst on the shaded faces of the blockers. Second, at 32³ the plain march plus merge takes 153 ms against 245 ms for the real trace, and the lobe march takes 254 ms, which is no faster. Third, the lobe model was still improving when its 30 minutes ran out. Rung 4 has not started.

## Goal

Step 2 fit one neural field per room. That field compresses one room's light, and it is wrong for any other room.

Step 4 is a model that works for rooms it has never seen. It takes the scene as input, meaning the emission, density and color grids, and predicts the cascade's light for that scene. At rungs 1 and 2 it predicts the merged level-0 light. At rungs 3 and 4 it predicts the raw intervals, and the exact merge runs on them (see "Training target" below). In effect, it learns to do the cascade's job instead of storing one result.

We do not jump straight to arbitrary rooms. We climb a ladder of small rungs. Each rung has a small model and a short training run. We move up only once a rung works.

## Why this is affordable

The cascade renderer is the teacher, and it is cheap. A 32³ room builds in 0.51 s, measured in rung 0, including the save. A 64³ room takes about 10–15 s. Brute force is never needed to make training data. It is only used now and then to check that the teacher itself is still accurate.

## The ladder

Each rung lists what varies, the model, and what "works" means. Every rung is measured on held-out scenes that were never trained on, against the cascade's own output.

### Rung 0: scene generator and dataset tooling (done)

- A procedural room generator. Its parameters are the room box, pillar positions, glow colors and brightness, and blocker positions and sizes.
- A batch script that builds the cascade grid for each generated room and stores the merged level-0 light compactly, in fp16.
- Start at 32³. That gives cheaper data and faster training, and we move to 64³ later.

### Rung 1: one light moving in an empty box (32³)

- What varies: the position of a single glowing block.
- Input: a short parameter vector, the light's position.
- Model: the per-room field from step 2, conditioned on that vector.
- Purpose: prove that the training pipeline and the held-out evaluation work end to end.

### Rung 2: fixed geometry, several lights with varying color and brightness

- What varies: which pillars glow, and how brightly.
- Baseline worth beating: with geometry fixed, light is linear in emission. One field per light, summed, is exact up to fitting error. The learned model should match that baseline while being smaller.

### Rung 3: geometry varies (blockers move)

- What varies: blocker positions and sizes, which means shadows move.
- Input changes from a parameter vector to the scene grids themselves.
- Target changes from merged light to raw intervals. The model is the pyramid conv net and fixed-step march described under "Likely model shape".
- This is the first rung where the model has to learn occlusion.

### Rung 4: procedural rooms like the hero room (64³)

- What varies: everything the generator offers.
- Test: held-out rooms, plus the hand-made hero room, which is never trained on.
- Compare against the per-room field from step 2 on size, accuracy and speed.

## Training target: merged light for rungs 1–2, raw intervals for rungs 3–4

Decided 2026-12-12.

Rungs 1 and 2 learn the merged level-0 light, as the step 2 field does.

Rungs 3 and 4 learn the raw cascade intervals instead. That means, per level, probe and direction, the light gathered (RGB) and the light let through (RGB). The merge then runs as exact math, the same code as now, on the predicted intervals.

### Why

A raw interval depends only on the scene along that interval, which is a short segment near its probe. The merged light depends on the whole room. A model that maps "a local patch of scene" to "the light along this interval" has a much easier job generalizing to new rooms. It is also the most faithful version of "a model that approximates radiance cascades": the network learns the tracing, and the cascade structure stays.

Rungs 3 and 4 are where blockers move and shadows matter. Shadows come from transmittance, which is exactly what the raw intervals carry.

### Risks to measure

- **Errors compound through the merge.** Transmittance multiplies down through every level. Small per-level errors can stack up in the final picture. Measure picture error after the merge, not only per-interval error.
- **Transmittance is sharp.** An interval mostly either hits something or doesn't. Expect a classification-like target, and consider a loss suited to it.
- **Data volume.** At 32³, all levels take about 94 MB per room in fp32, against 13 MB for merged level 0. Thousands of rooms won't fit on disk. Plan for storing only the scene and tracing intervals on the fly on the GPU (about 0.5 s per room), or for storing a random subset of intervals per room.

### Likely model shape

The model has three parts: a pyramid conv net that reads the room, a decoder that predicts each interval, and the existing merge.

#### How far each level reaches

Each level's intervals start and end farther out than the level below, and its probes are farther apart. At 32³:

| Level | Interval (voxels from the probe) | Probe spacing | Reach in probe spacings |
|---|---|---|---|
| 0 | 0 – 4 | 1 | 4 |
| 1 | 4 – 12 | 2 | 6 |
| 2 | 12 – 28 | 4 | 7 |
| 3 | 28 – 60 | 8 | 7.5 |

In voxels, the reach grows with the level. Measured in that level's own probe spacing, it stays at about 4–8. This is what keeps the model small: each level only needs to see about 8 of its own cells around a probe.

#### Part 1: a pyramid 3D conv net

- It builds one feature grid per level, at that level's probe spacing: 32³, 16³, 8³ and 4³.
- Strided convolutions shrink the scene grids (emission, density, color) one level at a time. A few convolutions at each level give each cell a view about 8 cells wide.
- The same conv block can run at every level, with shared weights, because each level needs the same view in its own spacing.
- The shrinking step is learned, not a plain average. A thin wall has to stay a wall at the coarse levels. Averaging would turn it into fog, and light would leak through.

The last layer at each level outputs a learned volume instead of abstract features: a glow (RGB) and a density (RGB) per cell, at that level's probe spacing.

Two changes came out of rung 3's single-room overfit test (2026-12-13):

- **Level 0 reads the scene itself.** Level 0's cells are the same size as the scene's voxels, so the scene is already exact there, and a learned volume could only add error. The learned volumes start at level 1. On the overfit room this cut error from 0.151 to 0.106.
- **Directional lobes at levels 1–3.** The remaining 0.106 is a floor. Training more steps didn't lower it. One glow and one density value per coarse cell can't block from one side and pass from the other: a ray that clips a blocker's corner reads the same density as a ray through its center. Each cell at levels 1–3 now stores order-1 spherical harmonics for glow and density, 4 coefficients per channel. The march evaluates them at the interval's direction, with softplus to keep density positive. This is rung 3's second run, measured against the run without lobes.

The conv net runs only when the scene changes, not every frame. See "Real-time inference" below for why.

#### Part 2: a fixed-step march through the learned volume

For a probe at level i looking in direction d, the interval is a line segment from its start point to its end point.

1. Take a fixed 4–8 sample points along the segment, at every level.
2. At each point, read the level-i learned volume with trilinear interpolation. That gives a glow and a density for that stretch of the segment.
3. Combine the samples with exact Beer-Lambert compositing, the same formula the real ray march uses. The result is the 6 outputs: light gathered (RGB) and light let through (RGB).

There is no neural network inside this loop. Each sample is a texture fetch and a few multiplies. An earlier draft ran a tiny MLP at every sample, but that comes to about 260 million MLP calls per frame at 64³, which is far too slow (see below).

The network never outputs light let through directly. It predicts density, and the compositing turns density into light let through. That keeps every output valid by construction: light let through stays between 0 and 1, and it only gets darker along the segment. It should also handle the sharp hit-or-miss cases better than a direct prediction would.

The learned part is what makes the coarse volume work. A plain average of a thin wall turns it into fog at the coarse levels, and light leaks through. A learned volume can keep the wall solid.

#### Part 3: the existing merge

The predicted intervals go through the existing merge code, unchanged. The loss compares the merged light, and the picture, against the real cascade. That trains away errors that stack up through the levels, instead of only measuring them afterward.

#### Why it should generalize

The network learns one local thing: how much light a short stretch of room gives, and how much it blocks. That holds in every room. The global structure, meaning how far light travels and how the levels combine, comes from the cascade's own math, and the network never has to learn it.

## Real-time inference

Decided 2026-12-12. The model has to run in real time at inference. That means the network must cost less per frame than the cascade trace it replaces.

### What one frame costs

- Each level holds 64·n³/2^i intervals. Summed over the levels, that is about 124·n³: about 32 million intervals at 64³, and about 4 million at 32³.
- A tiny MLP at 4–8 samples per interval would be about 260 million MLP calls per frame at 64³. That is roughly 3 TFLOP. The M2 Max peaks around 13 TFLOPS, so even perfect kernels would take about 250 ms per frame. This is why the march above has no MLP in its loop.
- These are arithmetic estimates from the interval counts and the GPU's peak. Nothing here has been timed yet.

### What makes it fit

1. **The network builds a volume once, and the march reads it.** The conv net produces the learned per-level volume when the scene changes. The per-frame work is only the fixed-step march.
2. **A fixed, small number of steps per interval.** The real trace marches in 0.5-voxel steps, so a level-3 interval is about 64 steps. On the learned per-level volume, every interval takes 4–8 steps. That is about 2–3× fewer samples per frame than the real trace at 64³.
3. **Reuse work across frames.** With static geometry, density doesn't change, and only glow has to update when lights change. The upper levels change slowly. They can update every few frames, or a slice of probes at a time, while level 0 updates every frame.
4. **One fused GPU kernel per level.** The march, the compositing and the merge run as one pass per level, in fp16, from the top level down. The intervals are never all stored at once (today's code holds about 780 MB of them). On this Mac that means a custom Metal compute kernel, because PyTorch MPS pays overhead on every operation. This holds with or without the network, since today's grid build takes about 13 s.
5. **A cheaper per-pixel step.** The near field shoots 64 rays per pixel, which is the other large cost. Real time needs 1–4 rays per pixel with temporal accumulation, plus the existing denoise.

### Order of work

- Rungs 3 and 4 prove the model's accuracy first, in PyTorch.
- Every rung 3 and 4 report includes the frame time of the learned-volume march next to the real trace's, both in PyTorch. That shows whether the step-count savings are real before any kernel work.
- A frame-time budget is set once rung 3 gives the first measured numbers.
- The fused Metal kernel and the temporal reuse are a separate engineering step after the model works.

## Rules for every rung

- Keep runs short: minutes per training run at the low rungs, and at most about an hour at rung 4.
- Report held-out error, training time, model size and one rendered picture. From rung 3 on, also report the frame time against the real trace.
- Move up a rung only after the user has seen the result.

## When to start

Step 4 has started, and rung 0 is done. The rung 1 dataset is rebuilt with a 5³ light, and rung 1 training starts on the user's go. The step 2 field and its training code are the starting point for rung 1.
