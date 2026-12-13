# Where the decoder's training time goes (Dec 13)

This is step 1 of "Per-pixel decoder: data and training strategy" in `notes/step4-general-model-plan.md`. It profiles `train_decoder.py` as the first run used it: 8,192 points per step from one room, and a target for each room of 32,768 points at 36 rays.

The script is `profile_decoder.py`. It does not change `train_decoder.py`.

```
uv run python profile_decoder.py
```

## How it was measured

- Each piece runs with `torch.mps.synchronize` around it. It gets one warm-up, then the mean of 5 runs.
- The whole script ran twice, back to back. The numbers below are from the second run. The two runs agree within a few percent, except for one first-call outlier in the first run (pass 1 of the light grid, 17 ms against 8 ms).
- Another session's Blender job (`executor.py --set dogwood`) was running at the same time. It uses about one CPU core. Today's step time matches what the training run saw (39 ms against 38 ms), so it did not visibly slow the GPU.
- The rooms are rung 3 rooms: seed 0 at 32³ and at 64³.

## Summary

- **The encoder's backward pass is the training step.** At 32³ it takes 31 of the 39 ms, and at 64³ 237 of the 259 ms. That is about 7× its forward pass.
- **The cause is the weight gradient of the full-resolution convolutions.** Level 0 runs the residual blocks at the scene's own resolution, which rung 3 did not do. Skipping them cuts the encoder's forward and backward by roughly half.
- **Batching rooms does not help.** The step grows in proportion to the number of rooms: 2 rooms take 1.9× as long, and 8 rooms take 7.2×. One 32³ room already keeps the GPU busy.
- **More points per room are almost free.** Going from 8k to 32k points adds 2 ms.
- **bf16 autocast runs on MPS, but it does not help.** It gives 40 ms against 39 ms. fp16 autocast is slower, at 44 ms.
- **The near field is 80 ms of the target.** Half of that is the voxel walk and half is reading the merged level 0 for rays that escape. Both look easy to fuse into one Metal kernel.
- **`code_grid` costs 14 ms at 32³ and 104 ms at 64³.** It finds the emission palette with `torch.unique` on the CPU. That is a cheap fix.

## The training step

These numbers are at 8,192 points from one room.

| Piece | 32³ | 64³ |
|---|---|---|
| Point sampling | 0.4 ms | 0.5 ms |
| Encoder forward | 4.3 ms | 19.3 ms |
| Feature sampling and decoder, forward | 0.6 ms | 0.6 ms |
| Feature sampling and decoder, backward | 1.2 ms | 1.4 ms |
| Encoder backward | 31.4 ms | 236.8 ms |
| Gradient clipping and Adam step | 1.2 ms | 1.2 ms |
| **Whole step** | **38.6 ms** | **259.2 ms** |

The backward pieces are found by subtraction. The decoder's backward is timed with the features as a leaf. The encoder's backward is the whole forward and backward, minus everything else.

### Why the encoder's backward is slow

One 3³ convolution with 32 channels in and out, at 32³, takes:

- 1.2 ms forward;
- 1.5 ms forward plus the gradient to its input;
- 3.8 ms forward plus the gradient to its weights;
- 5.7 ms forward plus both.

So MPS spends most of the backward time on the weight gradient. Level 0 has five such convolutions at full resolution: the stem and the four in the residual blocks. Those five are most of the encoder's backward.

As a probe, I timed the encoder's forward and backward without level 0's residual blocks. That is rung 3's layout, where the stem alone feeds level 0. This is not a design change, only a measurement.

| Scene | Level-0 blocks run (today) | Level-0 blocks skipped |
|---|---|---|
| 32³ | 36–58 ms | 17–29 ms |
| 64³ | 258–281 ms | 103–169 ms |

The ranges cover three runs, and the GPU's speed swung between them. In each run, skipping the blocks cut the time by 40% to 60%.

The first run's breakdown showed that contact shadows were mostly fine. So whether level 0 needs the blocks is worth a short side-by-side run, set against this cost.

### Scaling probes

**Points per room**, from one room at each size:

| Points | 32³ step | 64³ step |
|---|---|---|
| 8,192 | 38.6 ms | 259.2 ms |
| 32,768 | 40.8 ms | 264.6 ms |
| 65,536 | 54.7 ms | 280.5 ms |

Four times the points costs about 6% more at 32³. So 32k points per room is the better default, as long as each room's target supplies them.

**Rooms batched through the encoder,** at 8,192 points each. This used a batched copy of `encode` and `decode` in the profile script.

| Rooms | Step | Per room | Encoder forward |
|---|---|---|---|
| 1 | 39.4 ms | 39.4 ms | 4.0 ms |
| 2 | 72.7 ms | 36.4 ms | 6.1 ms |
| 4 | 139.6 ms | 34.9 ms | 10.5 ms |
| 8 | 282.4 ms | 35.3 ms | 19.3 ms |

The forward pass alone does batch well: 8 rooms cost 4.8× one room. But the backward pass does not, so the whole step only saves about 10% per room.

The plan expected one 32³ room to leave the GPU underused. The backward pass already fills it. Batching is still useful for smoother gradients, but it does not buy speed.

**Autocast**, at 8,192 points:

| Precision | 32³ step | 64³ step |
|---|---|---|
| fp32 (today) | 38.6 ms | 259.2 ms |
| bf16 autocast | 40.4 ms | 257.7 ms |
| fp16 autocast | 43.8 ms | 283.1 ms |

Both run without errors on MPS with torch 2.15. Neither is faster. The default stays fp32.

## The target for one room

| Piece | 32³ | 64³ |
|---|---|---|
| procgen | 2.3 ms | 3.7 ms |
| Light grid, pass 1 trace and merge | 8.0 ms | 35.2 ms |
| Light grid, bounce | 2.6 ms | 8.7 ms |
| Light grid, pass 2 trace and merge | 8.4 ms | 34.7 ms |
| `code_grid`: CPU `torch.unique` and copies | 13.7 ms | 104.1 ms |
| `NearField` setup: layout copies | 1.0 ms | 2.9 ms |
| Surface faces | 2.3 ms | 2.1 ms |
| Sampling 32,768 points | 0.6 ms | 0.4 ms |
| **Whole `Room()`** (light grid, near-field setup, faces) | **30.9 ms** | **195.7 ms** |

The near field at 32,768 points and 36 rays, piece by piece:

| Piece | 32³ | 64³ |
|---|---|---|
| Ray setup: cosine rays and start points | 3.3 ms | 2.7 ms |
| Trace: `first_hit`, the voxel walk | 35.3 ms | 36.5 ms |
| Hits: palette and bounce | 1.4 ms | 1.4 ms |
| Misses: `far_light` | 36.5 ms | 40.0 ms |
| Accumulate: mean and variance | 0.3 ms | 0.3 ms |
| **Whole `irradiance` call** | **78.0 ms** | **82.7 ms** |

Some notes on these:

- The near field costs about the same at 64³ as at 32³. Its rays are INTERVAL0 long in voxels at both sizes, so the walk takes the same number of steps.
- 82% of rays escape at 32³, and 90% at 64³. So `far_light`, the interpolated read of merged level 0, runs for most rays.
- The `code_grid` cost is the CPU round trip in `torch.unique`. The palette could be found on the GPU, or kept once per room. That would save 14 ms at 32³ and 104 ms at 64³, with no change to the result.

**Rays per point**, for the whole `irradiance` call at 32,768 points. `cosine_rays` stratifies on an s × s grid, so the ray count must be a square, and 9 stands in for 8.

| Rays | 32³ | 64³ |
|---|---|---|
| 9 | 23.4 ms | 24.1 ms |
| 16 | 36.2 ms | 39.3 ms |
| 36 | 78.0 ms | 82.7 ms |

The cost is roughly linear in the rays, plus a fixed part of about 10 ms.

## Where a training step's time goes today

One room serves 4 steps of 8,192 points:

- the target is about 31 ms for `Room()` plus 78 ms for the near field, so about 110 ms per room, or about 27 ms per step;
- the step itself is 39 ms.

That matches the 70 ms per step that the run saw.

## How hard a fused Metal near-field kernel looks

It looks easy, and simpler than the trace kernel already in `cascades.py`.

**What it would do.** One thread per point. It loops over its K rays and keeps everything in registers. For each ray, it does three things:

1. It makes the ray's cosine direction from a hash-based random number. A PCG hash of the point index, the ray index and the seed would do. PyTorch's generator can't run inside a kernel, so the rays would differ from today's. The check would then be statistical: the kernel's mean against PyTorch's at many rays, plus the variance.
2. It walks the code grid with Amanatides-Woo, at most `3·INTERVAL0 + 3` steps. The trace kernel's `march_interval` uses fixed half-voxel steps instead, so the walk is new code. It is about 20 lines.
3. On a hit, it reads the palette and the bounce: one trilinear read of 8 corners with the surface mask. On a miss, it does `far_light`: 8 probe corners, each with 4 octahedral texels and the mirrored-edge rule, masked by `valid`. That is a straight port of the PyTorch code.

The thread then writes the mean irradiance and the variance. Nothing per ray goes to memory.

**Size.** About 120 to 180 lines of Metal, plus a Python wrapper, compiled with `torch.mps.compile_shader` as `_TRACE_LIB` is. It is about a day of work, including the statistical check.

**Expected speed.** 32,768 points × 36 rays is 1.2 million rays, each with at most 15 walk steps and about 40 texel reads. That should take well under 2 ms. Today it takes 78 ms, because every step of the walk writes full tensors for 1.2 million rays.

**What a room's target would then cost:** at 32³, about 2 ms procgen + 19 ms light grid + 1–2 ms near field + 5 ms setup, with `code_grid` fixed. That is about 28 ms instead of about 110 ms. The light grid would then be most of it.

## What this changes in the plan

These are findings, not decisions:

- **Encoder backward first.** It is 80% of the step at 32³ and 91% at 64³. The cheapest lever is level 0's residual blocks. Other options are fewer channels at level 0, or a lighter level-0 path such as one convolution.
- **Room batching gives no speed.** Use it only if it steadies the gradients.
- **Use 32k points per room.** That is 4× the points for 6% more step time.
- **Leave autocast off.** Neither bf16 nor fp16 is faster.
- **The near-field kernel and the `code_grid` fix remain worth doing.** Together they would cut a room's target about 4×.
- **64³ rooms cost about 7× a 32³ room in the step,** and about 3× in the target before the `code_grid` fix. That matters for the plan's 20% share of 64³ rooms.
