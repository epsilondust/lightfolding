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

## Step 3: 32k points per step and a cheaper level 0 (Dec 13)

`train_decoder.py` now defaults to 32,768 points per step (`--points`), and it has a new `--level0` flag. The flag picks how many of the two shared residual blocks run at level 0:

- `full` runs both, as in the first run. This is still the default.
- `one` runs only the first block.
- `none` runs neither, which is rung 3's layout. Level 0's features then come from the stem alone.

The blocks are shared across levels, so all three variants have the same 127,280 encoder parameters. The variants differ in compute, not in size.

A fourth variant, `thin`, gave level 0 its own two blocks at 16 channels. It was only 8% faster than `full` (37 against 40 ms per step at 32k points), because 16-channel convolutions on MPS are not much cheaper than 32-channel ones. It also added parameters. It was removed without training.

### Step time

These are back-to-back timings in one process on one 32³ room. The variants were interleaved over three rounds, and the rounds agreed within 0.5 ms. The step covers the encoder, the decoder and the optimizer, but not the target.

| level 0 | 8,192 points | 32,768 points |
|---|---|---|
| full | 38.0 ms | 40.4 ms |
| one | 28.5 ms | 30.5 ms |
| none | 18.6 ms | 20.6 ms |

A room's target for 4 × 32,768 points at 36 rays takes 6.8 ms, now that the near field is a fused kernel. Spread over 4 steps, that is under 2 ms per step.

### Accuracy after 10 minutes

Each variant trained for 10 minutes on the first run's rung 3 room stream, with relative L2, 32k points per step, 36 rays per target and 4 steps per room.

The first `full` and `one` runs shared the GPU with another session's job. Their step times came out 1.5 to 2× too slow. Both were rerun on a quiet GPU, and the numbers below are from the reruns. The contended logs are kept in `out/decoder/contended/`.

The errors come from `train_decoder.py compare`: rel L1 against 256-ray targets on held-out seeds 224–255, 16,384 points per room. "Enclosed" means a near-field hit fraction over 0.5. "Shadow edge" means the light changes by more than 25% over half a voxel.

| level 0 | ms/step in training | steps | held-out | enclosed | shadow edge | picture s224 / s225 | conv net, 32³ / 64³ |
|---|---|---|---|---|---|---|---|
| full | 48 | 12,512 | 0.0259 | 0.0889 | 0.0747 | 0.0600 / 0.0412 | 4.2 / 19.0 ms |
| one | 38 | 15,676 | **0.0226** | **0.0746** | **0.0650** | 0.0487 / 0.0355 | 3.4 / 14.0 ms |
| none | 28 | 21,244 | 0.0230 | 0.0758 | **0.0650** | 0.0463 / 0.0352 | 2.6 / 9.0 ms |
| first run (L1, 8k points, 30 min) | 70 | 25,700 | 0.0154 | 0.0476 | 0.0483 | 0.0274 / 0.0261 | — |

The training ms/step includes the targets and the logging. Brightness stayed within 2% of the target for every variant and region. Rung 4 rooms stayed at about 0.60 for all three, so none of them fixes the memorized lights. That is step 4's job.

### What it shows

- **`full` is the worst at equal wall-clock time.** It does the fewest steps, and its extra level-0 compute does not pay for itself in 10 minutes.
- **`one` and `none` tie.** Their held-out errors differ by 0.0004, and their shadow-edge errors are identical. Point sampling alone moves results by about that much.
- **Per step, `one` learns more.** It reaches the same error in 26% fewer steps than `none`.
- **These runs are short.** All three are well behind the first run's 0.0154, which trained 3× longer. The ranking is reliable for 10-minute budgets, but it could shift in 1-hour runs, where model capacity starts to matter more than step count.

### Recommendation

Make `one` the new default. It ties `none` on accuracy and on shadow edges, it costs 25% less per step than `full`, and it keeps one block of context at full resolution for contact shadows. Since it learns more per step than `none`, it should hold up better in longer runs, where the step budget limits less.

`none` is the fallback. If the first 1-hour run shows `one` and `none` still tied, switch to `none`: it is another 33% cheaper per step and 36% cheaper in the conv net at 64³.

The flag's default is still `full`. The change to `one` is a one-word edit, left for approval.

## Per-channel step and the late color (Dec 15)

This profiles `--arch perchannel` for the planned run: `--chairs 0.5`, `--level0 one`, 32k points per step. No real training was run, only short overfits on one room. Times were taken on an idle GPU. Later, another process shared the GPU and every time went up, though the ratios held.

### Where the per-channel step went

| | joint 32³ | per-channel 32³ | joint 64³ | per-channel 64³ |
|---|---|---|---|---|
| whole step | 30 ms | 65 ms | 182 ms | 272 ms |
| encoder forward and backward | 26 | 37 | 179 | 245 |
| decoder forward and backward, encoder features fixed | 1.7 | 21.3 | 1.7 | 21.4 |

- **The decoder's 21 ms was an MPS slow path.** A small MLP's backward pass slows sharply past about 32k rows. Its 98k rows (32k points × 3 channels) took 21 ms in one call and 5.7 ms in three. `run_mlp` now splits any MLP call into 32k-row chunks. That gives the same result and serves both architectures.
- **The encoder is the wall, in MPS's 3D convolution.** None of these helped:
  - fp16 autocast was slower, and bf16 tied fp32;
  - `channels_last_3d` was about 50% slower;
  - writing each 3 × 3 × 3 conv as one 2D conv over stacked depth slices tied conv3d, and as three 2D convs it was 2.3 times slower;
  - grouped convs with shared weights saved about 15% over the batch of three.
  
  A 64³ conv at 32 channels takes 40 ms forward and backward, about 1 TFLOP/s, or 8% of the GPU's fp32 peak. The cost hardly depends on the channel count, so a batch of three costs about three times one. Only a custom Metal kernel would get past this.
- **The level-1 channel trunk was the rest.** `--channel-start 2` starts the per-channel trunk at level 2, with the density trunk alone below it.

### Step times after

| level0 one, 32k points | 32³ | 64³ |
|---|---|---|
| joint | 30 ms | 183 ms |
| per-channel, before | 65 ms | 272 ms |
| per-channel, channel start 1 | 48 ms | 254 ms |
| per-channel, channel start 2 | 37 ms | 179 ms |

With `--chairs 0.5`, 52% of rooms are 64³. Counting about 16 ms per step for targets and room refreshes, that gives:

| | steps per hour |
|---|---|
| per-channel, before | 19,000 |
| per-channel, channel start 1 | 21,000 |
| per-channel, channel start 2 | 28,000 |
| joint | 29,000 |

### The late color was the output's starting brightness

These are 2000-step overfits on one recolored chairs room at 32³, with target chroma 0.47. Rung 3's room flatters the joint network, because its light colors never change.

| variant | rel L1 at 2000 | chroma | color appears |
|---|---|---|---|
| joint | 0.078 | 0.46 | from the start |
| per-channel, as committed | 0.162 | 0.35 | about step 1500 |
| zero-initialized guide | 0.322 | 0.00 | never |
| channel start 2 | 1.000, output zero | 0.00 | never |
| lr 2e-3, either start | 1.000, output zero | 0.00 | never |
| leaky ReLU in the MLP | 0.260 | 0.10 | barely |
| **output bias init, start 1** | **0.092** | **0.45** | **about step 750** |
| **output bias init, start 2** | **0.104** | **0.45** | **about step 1100** |

The decoder started at softplus(0), which is 0.69 of the room's scale. A typical training room's mean irradiance is 0.044 of its scale, the median over 12 recolored rooms. So the output started 16 times too bright. The per-channel network then sat gray for a long time, or its output collapsed to zero. `PerChannel` now starts its output bias at softplus⁻¹(0.05). No per-channel checkpoint exists yet, so this changes no saved behavior.

### More decoder work per encoder pass doesn't help

At an equal 60 s on the same room, with channel start 2:

| setting | encoder steps | rel L1 |
|---|---|---|
| 32k points | 881 | 0.330 |
| 128k points | 526 | 0.355 |
| 32k points plus 2 decoder-only updates per encoder pass | 606 | 0.347 |

None had found color yet at 60 s. In every case the encoder steps were what counted.
