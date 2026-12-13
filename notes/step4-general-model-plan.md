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

Decided 2026-12-12. Revised 2026-12-13 with the first measured frame times from rung 3. The model has to run in real time at inference. That means one full update must fit in a frame budget, and the network must cost less than the cascade trace it replaces.

### What one frame costs today

Measured in plain PyTorch on the M2 Max, pass 1 only, means of 5 to 10 runs:

| | Conv net | March + merge | Real trace + merge |
|---|---|---|---|
| Procgen room, 32³ | 3 ms | 153 ms plain, 254 ms lobes | 245 ms |
| Cornell, 64³ | 11 ms | 2,149 ms | 2,775 ms |
| Hero room, 64³ | 24 ms | 3,074 ms | 3,970 ms |

One full update of the hero room is about 7 to 8 s. That covers pass 1, the bounce, pass 2 and the 256² picture. The conv net is under 1% of it. The march and the merge are almost all of it.

The cascade has about 124·n³ intervals: about 32 million at 64³ and 4 million at 32³. Today's code writes every interval out to memory before the merge reads them back. The work per interval is about 8 texture reads, so the time goes into moving data rather than math.

### Why the learned march alone cannot get there

The real trace steps through the full-resolution scene. At level i an interval is about 4·2^i voxels long, and the level holds 64·n³/2^i intervals. So every level costs the same, about 256·n³ steps.

The learned march always takes 8 samples per interval. Its cost halves at each level. Level 0 is traced exactly in both.

At 64³ (5 levels) that is about 1,280·n³ steps for the trace against about 740·n³ for the march, or 1.7× fewer. The measured gain is 1.3×. At 128³ the gain would only grow to about 2×. A faster march alone cannot close a gap of 100× or more.

### Main path: a per-pixel decoder in the pixel shader

Decided 2026-12-13. The network runs once per visible pixel instead of once per cascade interval. The cascade does not run at runtime at all. It becomes only the training target.

**Why it is cheap.** A small network per march sample is about 260 million evaluations per frame at 64³. Per pixel it is about 2 million at 1080p, and about 65 thousand at 256². A decoder of 2 to 3 layers with 32 to 64 units each, in fp16, is then about 1 to 3 ms per frame at 1080p on this Mac. The weights fit in a constant buffer, and a Metal fragment shader loops over them directly. These are estimates and are not measured yet.

**How it works.**

1. **When the scene changes,** the conv net reads the voxel scene and writes a 3D feature texture. This is the part rung 3 already has, at 3 to 24 ms. It runs only when a blocker moves or a light changes.
2. **Every frame, in the pixel shader:**
   - find the surface hit from the G-buffer;
   - sample the feature texture at the hit point, with trilinear filtering;
   - run the small decoder on those features, the hit position and the normal;
   - output the light arriving at that point.
3. **Near field.** A few exact short rays per pixel, or an exact level 0, keep contact shadows sharp. Learned light at a coarse scale tends to blur them.

**What changes in training.** Rung 3 learns cascade intervals. This path needs the merged light at surface points instead, as rungs 1 and 2 learned it, but now with varying geometry. That is new training. The conv net and the rung 3 dataset's scenes carry over.

**Risks.**

- Shadow edges sharper than the feature volume's cell size. The exact near-field rays have to cover these.
- The quality problems from rung 3 carry over: the darkening, and the failure on Cornell's bright light and open front.
- The cost numbers above are not measured.

This path replaces items 2 and 4 below, the screen-space probes and the learned far field. The fused kernel still matters, but now for the exact cascade and for building training data faster.

### Other speed-ups

These were the plan before the per-pixel decoder. They are ordered by how much each is expected to buy. All are estimates, and none is tested yet.

1. **One fused GPU kernel for the march and merge.** Each interval's light stays in registers or threadgroup memory, and the merge consumes it at once. The large interval tensors disappear. About 260 million samples is a few milliseconds of GPU time on this Mac. Expected gain: 10 to 100×. The exact trace gets the same kernel, so the comparison stays fair.
2. **Probes only where the camera can see.** Today every voxel has a level-0 probe, 262k at 64³. A picture needs light only on visible surfaces. Screen-space or surface probes cut the probe count by about 10 to 60×.
3. **Reuse work across frames.** When one blocker moves, most of the room does not change. The upper levels change slowly. They can update every few frames, or a slice of probes at a time, while level 0 updates every frame.
4. **A learned far field.** The network predicts merged light at the coarse levels directly, as rungs 1 and 2 did, instead of predicting intervals. The upper-level intervals then disappear entirely, and only levels 0 and 1 are traced exactly. This is where the network saves work rather than making each interval a little cheaper.
5. **A cheaper per-pixel step.** The near field shoots 64 rays per pixel. Real time needs 1 to 4 rays per pixel with temporal accumulation, plus the existing denoise.

### Order of work

1. **Profile.** Split the 3.1 s march plus merge at 64³ into march, merge, memory traffic and PyTorch overhead, for the exact cascade and for the learned march. This was started 2026-12-13 and is still useful, because the exact cascade still builds the training data.
2. **Per-pixel decoder, proved in PyTorch.** Train the conv net plus decoder on rung 3 rooms against merged light at surface points. Compare its pictures and error with the rung 3 interval model and the mip.
3. **Port the decoder to a Metal fragment shader** and measure the frame time for real.
4. **Fused kernel for the exact cascade**, if building training data or the near field turns out to be the bottleneck.
5. **Frame reuse** for the conv net's feature volume, if rebuilding it on every change is too slow.

Target: about 30 fps while dragging a blocker in a 64³ room, then 60 fps.

Quality is a separate track and is not fixed by any of this: the rung 3 darkening, and the model's failure on Cornell (a light 6× brighter than in training, and an open front).

## Rules for every rung

- Keep runs short: minutes per training run at the low rungs, and at most about an hour at rung 4.
- Report held-out error, training time, model size and one rendered picture. From rung 3 on, also report the frame time against the real trace.
- Move up a rung only after the user has seen the result.

## When to start

Rungs 0 to 3 are done. Rung 4 waits for the user's go. Real-time work has started with profiling, the first item in the order of work above.
