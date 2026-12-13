# Step 4, rung 3: random blockers, a conv net that predicts cascade intervals

Rung 3 is the first rung where the geometry changes from room to room. Each room has random blockers. So the model can no longer learn one fixed light field. It has to read the scene and predict what the cascade would see.

The model is a small 3D conv net. It turns the scene into one coarse volume per cascade level. A fixed ray march then reads each volume to get every interval's light L and transmittance T. Those intervals feed the existing differentiable merge, which is unchanged. The baseline is the "mip": the same march over plain density-weighted averages of the scene, with no network.

The results, in short:

- **The first full run collapsed.** Its loss stalled at about 0.18, and levels 2 and 3 lost all their light. The fixes were: start the network as a correction to the mip, use a lower learning rate, clip the gradients, and follow a time-based schedule.
- **With the fixes, both models train well.** Held-out pass-1 rel L1 is 0.104 with directional lobes and 0.119 without them. The mip scores 0.461. Train and held-out agree to within 0.001, so there is no overfitting.
- **Lobes help, and they have not stalled.** The lobe model reached the plain model's final loss in 1,000 steps instead of 6,000, and it was still improving when time ran out. But each step costs 3.3 times as much.
- **The pictures are too dark.** The model renders at 0.80 to 0.84 of the cascade's brightness. The worst error is on the dark faces of the blockers. The mip renders 1.33 times too bright.
- **There is no frame-time win at 32³ yet.** The plain march plus merge takes 153 ms, against 244 ms for the real trace plus merge. The lobe march takes 254 ms, which is no faster than the real trace. The conv net itself takes 3 ms.

Code: `train_rung3.py`. Background: `step4-general-model-plan.md`, `step4-rung0-dataset.md`, `step4-rung1.md` and `step4-rung2.md`.

## Model

### Pyramid conv net

The input is the scene at 32³: emission and sigma per voxel. The net has these parts:

- a stem conv;
- 2 residual blocks of 2 convs each, whose weights are shared across levels;
- a shared down conv with kernel 2 and stride 2, which halves the grid for the next level;
- a head that writes 6 channels per voxel (plain) or 24 channels (lobes).

Each level runs the shared blocks on its own grid, so the same weights serve levels 1, 2 and 3. Width is 32 channels. The plain model has 124,358 parameters and the lobe model has 124,952, both 0.50 MB in fp32.

### March

Each interval is marched with S = 8 samples, read from its level's volume with `F.grid_sample`. The samples are composited front to back with Beer-Lambert: alpha from density times step length, and T as a cumulative product. The output per level is (directions, 6, X, X, X), with RGB light and RGB transmittance.

### Directional lobes (run 2)

The lobe head writes 24 channels. The first 6 are a mean glow and a mean density. The other 18 are order-1 directional coefficients c, one 3-vector per channel. The value seen along direction d is the mean times 2·sigmoid(c·d). So a zero coefficient gives exactly the mean, and the scale stays between 0 and 2. Lobes are used only at levels 1 to 3.

## Departures from the brief, and why

- **Level 0 is the scene itself, not learned.** Level 0 reads the scene directly with nearest sampling, which makes it exact. In the overfit check, trilinear sampling at level 0 made it 1.28 times too bright, because it smears the thin bright walls into empty space.
- **Glow is interpolated premultiplied.** The march reads glow·density and density, and divides afterward. Interpolating glow on its own lost about half the light near surfaces, because it mixes a bright surface value with an empty neighbor at full weight.
- **The mip glow is density-weighted.** A plain average of glow would dim a thin bright wall by the empty space around it. Weighting by density keeps the surface's own color.
- **Albedo is not a network input.** The brief's loss is on pass-1 light, which does not depend on albedo. The bounce for the final number uses the real albedo.
- **The head starts at zero, as a correction to the mip.** The head output is added to the mip in softplus input space, so the untrained model equals the mip exactly. This was the main fix for the collapse in run 1.
- **Peak learning rate 5e-4, gradient clipping at 1.0, time-based schedule.** Run 1 used 2e-3 with no clipping. The schedule now warms up for 5% of the time budget, then decays with a cosine, so a slower model still gets a full schedule.
- **Lobes are a linear mean times a 2·sigmoid scale, not softplus of SH.** The first lobe version applied softplus to an SH sum before interpolation. Interpolating in that log-like space hollowed out the walls: the untrained model saw 25 times the real light at level 3. Training then found unphysical intervals, with T near 1 at levels 2 and 3. A higher aux weight did not fix it.
- **Aux weight 0.03.** The aux loss is relative L2 on the interval L plus L2 on the interval T. It keeps the intervals physical, but at higher weights it pulled against the main loss.
- **A stored interval subset.** The dataset stores 32,768 random intervals per level per room, instead of tracing intervals on the fly during training. This keeps training free of the real trace.

## Data

`uv run python train_rung3.py build` wrote 256 rooms in 166 s. Each room stores the scene, the interval subset per level, pass-1 L0 and final L0. That is 27.9 MB per room and 7.1 GB in total. Rooms 0 to 223 are for training and 224 to 255 are held out.

## Overfit gate (seed 0, 5 blockers, 1,000 steps)

The overfit check fits one room before any full run. The first gate number was 0.106. It came from the exact-level-0 model before the collapse fixes.

| Run | Pass-1 rel L1 |
|---|---|
| Mip | 0.446 |
| Exact level 0, before the collapse fixes | 0.106 |
| Plain, with the fixes | 0.132 |
| Lobes, linear-space version, with the fixes | 0.124 |

The fixed runs are slightly worse than 0.106 on one room. That is expected: starting from the mip and using a lower learning rate trades some single-room speed for stable training across many rooms.

The more important check was per level. The question was whether levels 2 and 3 keep their light, and whether T beats the mip at every level.

| Interval rel L1, levels 0 to 3 | L | T | L sum / real |
|---|---|---|---|
| Plain, fixed | 0, 0.466, 0.933, 2.329 | 0, 0.320, 0.235, 0.066 | 1.000, 0.980, 1.051, 1.736 |
| Lobes, linear-space | 0, 0.469, 0.938, 2.534 | 0, 0.296, 0.226, 0.070 | 1.000, 1.010, 1.047, 1.828 |
| Mip | 0, 0.933, 1.330, 5.058 | 0, 0.418, 0.260, 0.082 | 1.000, 1.742, 1.895, 4.696 |

Both fixed runs keep glow at every level and beat the mip on T at every level. So the gate passed.

The overfit timings for the lobe runs (1,054 to 1,211 ms per step) were inflated by another session's GPU job. The full runs below were clean.

## Full runs, 30 minutes each

| | Run 1 (collapsed) | Run 2: lobes | Plain, fixed | Mip |
|---|---|---|---|---|
| Steps | 6,000 | 1,902 | 6,328 | |
| ms per step | 316 | 947 | 284 | |
| Pass-1, train | 0.2938 | 0.1036 | 0.1188 | 0.4626 |
| Pass-1, held-out | 0.2926 | **0.1043** | 0.1194 | 0.4606 |
| Final, train | 0.3519 | 0.2006 | 0.2364 | 0.4752 |
| Final, held-out | 0.3522 | **0.2006** | 0.2364 | 0.4727 |

Run 1 used the old settings: learning rate 2e-3, no clipping, no mip start. It is shown only for comparison.

The final error is about twice the pass-1 error for every model. The bounce takes the pass-1 light as its input, so pass-1 errors grow when they bounce.

### Held-out interval error per level

| Interval rel L1, levels 0 to 3 | L | T |
|---|---|---|
| Run 1 (collapsed) | 0, 0.835, 1.000, 1.000 | 0, 0.572, 0.423, 0.0996 |
| Run 2: lobes | 0, 0.433, 0.903, 2.169 | 0, 0.281, 0.225, 0.0588 |
| Plain, fixed | 0, 0.424, 0.871, 1.622 | 0, 0.360, 0.244, 0.0598 |
| Mip | 0, 0.943, 1.343, 5.140 | 0, 0.412, 0.262, 0.0817 |

Run 1's L error of 1.000 at levels 2 and 3 means those levels predicted no light at all. Both fixed models beat the mip on L and T at every level.

The two fixed models differ in where they spend their error. The lobe model has the better T at every level. The plain model has the better L, most clearly at level 3. The merge cares more about T, because T decides how much of the coarser levels shows through. That is consistent with the lobe model winning on merged light.

### Do lobes help, or stall?

Lobes clearly help. At step 1,000 the lobe model's main loss was 0.00312. The plain model reached 0.00313 only at step 6,000. The lobe run was cut off by its time budget at 1,902 steps, still on its schedule, so it had not stalled.

The cost is speed. A lobe step takes 947 ms against 284 ms, because the lobe march reads 24 channels per sample and evaluates a sigmoid per direction. Order 2 was not tried, as the brief said.

## Size and frame time

Both models are about 125k parameters, 0.50 MB in fp32.

Frame time is for one 32³ room, pass 1 only. Each number is a synchronized mean of 10 runs after warm-up.

| | Conv net | March + merge | Total |
|---|---|---|---|
| Lobes | 3.0 ms | 254.0 ms | 257 ms |
| Plain, fixed | 3.0 ms | 152.6 ms | 156 ms |
| Real trace + merge | | | 244–247 ms |

The conv net is cheap. The march is the cost, because it still runs one ray per interval with 8 samples each, in PyTorch. At 32³ the plain march is 1.6 times faster than the real trace, and the lobe march is no faster. The real trace walks the full-resolution scene, so it should scale worse at larger sizes than the march, which reads coarse volumes. That was not measured here.

## Pictures

The pictures use the lobe model. Each one has three panels: cascade, model, mip. Each half of the picture runs its own bounce. The held-out rooms were picked automatically, as the first ones with at least two blockers in view.

| Room | Model rel L1 | Model brightness | Mip rel L1 | Mip brightness |
|---|---|---|---|---|
| s224 | 0.163 | 0.838 | 0.335 | 1.327 |
| s225 | 0.175 | 0.825 | 0.376 | 1.346 |

Files: `out/rung3/held_s224_lobes.png` and `held_s225_lobes.png`. The plain model's pictures are `held_s*_fixed.png`. It scores 0.174 and 0.203, with brightness 0.83 and 0.80.

What the pictures show:

- **The model is too dark, and the mip is too bright.** The model loses 16 to 18% of the light. The mip adds about a third.
- **The blockers' shadowed faces are the worst part.** In the model panel they are darker than the cascade and shifted toward red. In the mip panel they are lighter and shifted toward green. These faces see light only through the coarse levels, so they show the coarse-level errors directly.
- **The pillars and walls in direct view look right in both.** Their light comes mostly from level 0, which is exact.

## The lobe model on the two real scenes (Cornell and the hero room)

This was a look at how the general model does far outside its training set, not a gate. Both scenes are 64³ instead of 32³, and neither looks like a procgen room. The model was not retrained or fine-tuned.

Run: `uv run python train_rung3.py real --tag _lobes`. It takes about a minute.

### How it was run

- **Native 64³, not downsampled.** The net is convolutional and its blocks are shared, so it runs on a 64³ scene unchanged. levels(64) is 5, so the shared blocks run once more for level 4, at 4³.
- **Level 0 is the scene itself**, read nearest, as in training. The merge is unchanged.
- **The bounce uses the real albedo**, and each panel runs its own bounce, as in the rung 3 pictures.
- **The camera and picture path are reference.py's.** So the pictures line up with out/cascade.png and out/room_64/cascade.png.
- **Code changes.** `intervals`, `mip` and `Pyramid` now take the grid size from the scene instead of the fixed N = 32. `intervals` also marches a 64³ level a few directions at a time, to fit in memory. A 32³ room still marches each level in one piece. A check on a held-out room showed the old and new code give bit-identical intervals at 32³, for both the model and the mip.

### Results

The error is pass-1 L0 rel L1 over the valid probes. The picture numbers are rel L1 and brightness against the cascade, over the diffuse pixels.

| | Pass-1 L0, model | Pass-1 L0, mip | Picture, model | Brightness, model | Picture, mip | Brightness, mip |
|---|---|---|---|---|---|---|
| Hero room | **0.370** | 0.565 | **0.289** | 0.714 | 0.375 | 1.360 |
| Cornell | 0.909 | **0.509** | 0.997 | 0.003 | **0.381** | 0.723 |

Files: `out/rung3/room64_lobes.png` and `out/rung3/cornell_lobes.png`, each with the panels cascade | model | mip.

- **The hero room works.** The model beats the mip on both measures, as it does on procgen rooms, though its error is about 3.5 times its procgen error. It is too dark again, at 0.71, and the floor takes on a blue-green tint.
- **Cornell fails.** The model's picture is black except for the light panel and the near field around it.

### Why Cornell fails

There are two separate problems, and both are outside what the model was trained on.

- **Level 4 comes out empty.** Running the shared blocks a fifth time drives the head far negative, so level 4 has density near 1e-26 and no glow. Replacing it with the mip's level 4 barely helps: Cornell goes from 0.909 to 0.890, and the room is unchanged at 0.370. Level 4 starts 60 voxels out, so it matters little in a 64³ scene.
- **Cornell's emission is out of range.** Its light has emission 20, against at most about 3 in training. At levels 1 to 3, the model's mean glow·density is 0.0006, against 0.8 for the mip. So the net has learned a response to emission that does not extend to 20. Feeding the net the emission divided by 20/3, then scaling the predicted glow back up, brings Cornell to 0.675. Since the cascade is linear in emission, this is a fair fix. But the model is still worse than the mip, so something else about Cornell is also out of range. One candidate is the open front, because every training room is closed.

Neither variant is in the code. The reported numbers are the plain run.

### Frame time at 64³ (pass 1)

| | Conv net | March + merge | Real trace + merge | Speedup |
|---|---|---|---|---|
| Cornell | 10.9 ms | 2,149 ms | 2,775 ms | 1.29× |
| Hero room | 24.1 ms | 3,074 ms | 3,970 ms | 1.29× |
| Procgen room, 32³ (from above) | 3.0 ms | 254 ms | 247 ms | 0.97× |

This answers the open question from rung 3. The lobe march does scale better than the real trace, but only slightly: from no gain at 32³ to 1.3 times faster at 64³. For 8 times the voxels, the real trace costs 11 to 16 times as much, and the march 8.5 to 12 times as much. So the march is still not a large win at this size. The conv net stays cheap.

These are means of 5 runs after one warm-up. The two scenes differ by about 40% in both columns at the same size, and I did not look into why.

## Open questions for rung 4

- **The darkening.** Both fixed models land at 0.80 to 0.84 brightness. The level-3 L sum in the overfit check was too high, not too low, so the loss is somewhere in the merge. A direct check would compare the merged light per level against the cascade's.
- **The march cost.** The lobe model wins on error but loses on speed. A fused march, or fewer samples at the coarse levels, would change that trade.
- **Longer lobe training.** The lobe model got under a third of the plain model's steps and still won. A longer run would show where it levels off.

Nothing was committed.
