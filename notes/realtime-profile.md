# Real-time profile: where one pass takes its time at 64³

This is step 1 of the order of work in "Real-time inference" in `step4-general-model-plan.md`. It splits one pass-1 frame of the hero room at 64³ into its parts. It covers two paths:

- **The exact cascade**: the real trace of every level, then the merge, as in `cascades.py`.
- **The rung 3 learned march**: the conv net, then the march of every level's volume, then the same merge, as in `train_rung3.py real`. Both the lobe model and the plain model were measured.

Script: `uv run python profile_realtime.py room` profiles the hero room only. Without `room`, it runs the hero room, then Cornell, then the hero room again. It writes no files.

## The short version

- **The merge spends almost all its time in one line.** Pooling the 4 child directions with `reshape(...).mean((1, 3))` takes 423 of the 442 ms of the level-0 merge. Summing the 4 slices instead takes 1.6 ms and gives the same result to 8e-8. That one change would cut the merge from about 850 ms to about 50 ms. This is the biggest and cheapest win by far.
- **The exact trace costs about 300 ms per level, and it is bound by GPU memory traffic.** Each level runs 1,000 to 2,900 small kernels. Each march step writes and reads several full-size temporaries. Kernel launch overhead is under 4% of the time. A fused kernel is the fix here, as the plan expected.
- **PyTorch overhead is small everywhere.** The learned march runs about 100 kernels per level, and the merge runs 12. The Python side returns in under 2 ms for each.
- **The 40% gap between the hero room and Cornell is not caused by the scene.** It came from the GPU running about 2 times slower at some moments than at others. Measured back to back, the two scenes take the same time to within 1%.
- **`torch.mps.compile_shader` exists in the installed PyTorch, 2.15.0.** A one-line test kernel compiled and ran on an MPS tensor. So a custom Metal kernel can be called straight from Python, with no new dependency.

## Method

- **Timing.** Every piece is warmed up once, then timed as a mean of 5 runs, with `torch.mps.synchronize` before and after.
- **Wall ms.** The time from the call to the end of the sync.
- **CPU ms.** The time until the Python call returns, before the sync. MPS runs asynchronously, so this is the time spent issuing work. If it were close to the wall time, the frame would be bound by issuing kernels.
- **Kernels.** A count of the leaf aten operators that do work, taken from the PyTorch profiler. On MPS each one is about one GPU kernel.
- **Per-level merge.** The script copies the merge's loop body into `merge_step`, so each level can be timed alone. It asserts that the result equals `cascades.merge` exactly.
- **Peak memory.** The memory the MPS allocator holds after one full pass, starting from an empty cache. This is a high-water mark.

## The GPU speed swings by about 2 times

The same work took very different times at different moments. For example, the exact trace of level 3 took about 640 ms per call during one stretch and about 300 ms during another, for both scenes.

A back-to-back check settled this. Over 20 seconds I timed level 3 alternately on the hero room and on Cornell. The two always agreed to within 1%. Swapping the scenes' sigma and emission did not change the time either. Every op in the trace and the merge does the same work for any scene of the same size, so there is nothing scene-dependent to find.

So the 40% gap in the rung 3 timings came from the order of the runs. Cornell happened to run while the GPU was faster. I did not find what makes the GPU slow down. No other GPU job of mine was running, and macOS recorded no thermal warning.

**The absolute numbers below can be up to 2 times off. The shares within one run are reliable.** All tables come from one run of the hero room in the fast state. The same run gave Cornell's numbers to within a few percent.

## Exact cascade

| Level | Trace ms | Merge into this level, ms | Kernels (trace) | Interval tensor, MB |
|---|---|---|---|---|
| 0 | 330 | 442 | 962 | 403 |
| 1 | 316 | 222 | 1,116 | 201 |
| 2 | 308 | 118 | 1,457 | 101 |
| 3 | 283 | 71 | 1,446 | 50 |
| 4 | 264 | | 2,854 | 25 |
| **Total** | **1,501** | **852** | | **780** |

- **Whole pass: 2,351 ms.** The trace is 64% of it and the merge 36%. Peak MPS memory is 2.1 to 3.2 GB.
- **Every level costs about the same to trace.** This matches the plan's estimate of about 256·n³ steps per level.
- **The merge cost doubles at each level down.** This is the pooling problem described below.
- **The merge runs only 12 kernels per level.** Its CPU time is 0.1 to 0.2 ms.
- **The CPU column for the trace needs care.** At levels 0 to 2 the CPU time (295 to 312 ms) is nearly the whole wall time. But that is not overhead. These levels run in several chunks, and `march` calls `.item()` once per chunk, which waits for the GPU. Levels 3 and 4 fit in one chunk, and they show the real issuing cost: 6 to 10 ms for 1,450 to 2,850 kernels, or about 4 µs per kernel. That is under 4% of the trace.

### Why the trace is slow

Level 0 is 16.7 million rays of 8 steps each, which is 134 million ray-steps in 330 ms. Each step is about 15 separate elementwise kernels over a chunk of 4 million rays. Each kernel reads and writes full-size temporaries: the voxel index, the inside mask, the gathered sigma and emission, alpha, and the updated L and T.

My rough estimate is 150 to 200 bytes of traffic per ray-step. That is 20 to 27 GB per level, or 60 to 80 GB/s. That rate is well below the M2 Max's 400 GB/s. But it is all spent on temporaries that a fused kernel would keep in registers. The real work per ray-step is two voxel reads and a few multiplies.

## The merge: one line takes almost all of it

The level-0 merge, split into its parts:

| Part | ms |
|---|---|
| Pool the 4 child directions: `reshape(R, 2, R, 2, ...).mean((1, 3))` | **423** |
| Mask by valid probes | 1.2 |
| Trilinear upsample | 4.6 |
| Divide by the weight | 8.0 |
| L + T·U, T·U and the concatenation | 7.2 |
| For scale: a plain copy of the 403 MB level-0 tensor | 2.3 |

The pooling is a mean over two non-adjacent, strided axes. The MPS reduction for that layout is very slow, at about 200 times the cost of copying the same data.

Two equivalent forms are fast:

| Form | ms | Largest difference from today's pooling |
|---|---|---|
| Sum of the 4 slices `x[:, a, :, b]`, times 0.25 | 1.6 | 8e-8 relative |
| `.mean(3).mean(1)` | 2.6 | 8e-8 relative |

I did not change `cascades.py`. The change is not bit-identical, so it would change the cached light grids and the rung datasets' reference numbers by float rounding. It also was not part of this task. But it is a one-line change, and it would take the merge from about 850 ms to about 50 ms in both paths.

## Learned march

| | Lobes, ms | Plain, ms | Kernels (lobes / plain) | Sample coordinates, MB |
|---|---|---|---|---|
| Conv net | 12 | 12 | 91 / 83 | |
| March, level 0 | 205 | 205 | 113 / 113 | 1,611 |
| March, level 1 | 573 | 111 | 73 / 57 | 805 |
| March, level 2 | 287 | 56 | 37 / 29 | 403 |
| March, level 3 | 143 | 28 | 19 / 15 | 201 |
| March, level 4 | 71 | 14 | 19 / 15 | 101 |
| March, total | 1,279 | 413 | | 3,121 |
| Merge | 859 | 859 | 12 per level | |
| **Whole pass** | **2,150** | **1,272** | | |
| Peak MPS memory | 6.4 GB | 1.1 to 2.1 GB | | |

- **The merge is the same code, so it costs the same 859 ms.** It is 40% of the lobe pass and 68% of the plain pass.
- **Level 0 costs the same in both models.** It reads the scene itself, with 6 channels and nearest sampling.
- **From level 1 on, a lobe level costs about 5 times a plain one.** It samples 24 channels instead of 6, and the einsum for the directional scale builds a (6, 3, directions, probes, samples) intermediate. That is also why the lobe model peaks at 6.4 GB.
- **The march cost halves at each level**, as the plan predicted, because the sample count per interval is fixed.
- **The march reads 3.1 GB of precomputed sample coordinates every frame.** That is 4 times the size of the exact cascade's interval tensors. A kernel would compute these coordinates from the probe, the direction and the step, and never store them.
- **The CPU side is under 1.5 ms per level**, so the march is GPU-bound.

## What this means for the plan

| Path | Today, ms | With the pooling fix (estimate), ms |
|---|---|---|
| Exact cascade | 2,351 | about 1,550 |
| Lobe march | 2,150 | about 1,350 |
| Plain march | 1,272 | about 460 |

The estimates replace the 852 to 859 ms merge with about 50 ms. That figure assumes the other levels gain as level 0 did, which I did not measure.

With the pooling fixed, the exact trace becomes the largest cost of the exact path, at about 1.5 s. The plain learned march becomes about 3 times cheaper than the exact cascade, not the 1.7 times the step count predicts. That is because each march sample is a single texture read, while each trace step is about 15 kernels.

### The biggest wins, in order

1. **Fix the direction pooling in `cascades.merge`.** It is one line, and it saves about 800 ms per pass in every path. It should come before any kernel work, because it changes which part dominates.
2. **A fused Metal kernel for the exact trace**, through `torch.mps.compile_shader`. The trace is then about 1.5 s of pure memory traffic on temporaries. One kernel per level, with L and T kept in registers, removes that traffic and also the `.item()` syncs. The same kernel shape, with the merge folded in, then serves the learned march, which would no longer need its 3.1 GB of sample coordinates.

## Step 1 done: the pooling fix

`cascades.merge` now pools the 4 child directions as a sum of 4 slices, times 0.25, at every level. The per-level copy in `profile_realtime.merge_step` got the same change. No other code had the pattern. `reference.py` has a similar `.mean((1, 3))`, but it downsamples a small picture, not the merge, so I left it alone.

### Accuracy against the old merge

| Scene | Largest relative difference, any level | Mean relative difference, level 0 |
|---|---|---|
| Hero room, 64³ | 1.6e-7 | 4.0e-9 |
| Cornell, 64³ | 1.9e-7 | 2.3e-9 |
| rung3 seed 0, 32³ | 1.5e-7 | 6.0e-9 |

The top two levels are bit-identical, and the rest differ only by float rounding. Nothing is larger than rounding, so the rung 1 to 3 datasets and models were not rebuilt.

### Merge time (hero room; Cornell is the same to 0.1 ms)

| Merge into level | Before, ms | After, ms |
|---|---|---|
| 3 | 71 | 18.0 |
| 2 | 118 | 12.7 |
| 1 | 222 | 11.6 |
| 0 | 442 | 20.8 |
| **Whole merge, 64³** | **852** | **62** |
| Whole merge, 32³ | 103 | 10.4 |

These were measured back to back, old against new, twice. That is 14 times faster at 64³ and 10 times at 32³. The remaining merge time is mostly in the trilinear upsample and the elementwise steps.

### Renders

- **Hero room.** out/room_64/cascade.png is bit-identical to before. Against the cached brute force it still scores 0.0689, with brightness ratio 1.0173.
- **Cornell.** out/cascade.png differs from before in one pixel, by one 8-bit level.
- **The light grids rebuilt once**, because the cache key hashes the cascade source.
- **The brute-force cache no longer matches**, because its key hashes the bounce field, which changed by about 1e-7. So `reference.py` prints no error numbers until the next `--truth` run. The 0.0689 above came from scoring against the old cached truth with a one-off script that skips the key check. That is a fair score, because the truth's input changed only by rounding.

## Step 2 done: a fused Metal kernel for the exact trace

`cascades.trace_level` now runs one Metal kernel per level on MPS, compiled with `torch.mps.compile_shader`. There is no new dependency. One GPU thread traces one interval. It walks the full-resolution scene with the same step count, the same sample points and the same per-channel transmittance as `march()`. It keeps L and T in registers and writes only the final 6 numbers per interval. There are no full-size temporaries and no `.item()` syncs.

### The switch

- `trace_level(scene, level, fused=None)`: `fused=False` runs the PyTorch march, which stays as the reference. `fused=True` runs the kernel.
- By default it follows the module flag `cascades.FUSED`, which is True, and the kernel is used only on MPS tensors. On CPU the PyTorch march runs.
- `reference.py --torch-trace` sets `FUSED = False` for a whole run. The light-grid cache key includes the flag, so switching it really rebuilds the grid with the chosen path.

### Accuracy against the PyTorch trace, every level

| Scene | L | T |
|---|---|---|
| Hero room, 64³ | bit-identical | bit-identical |
| rung3 seed 0, 32³ | bit-identical | bit-identical |
| Cornell, 64³ | bit-identical | largest 1.8e-7 at levels 1 and 2, mean 3e-11 |

The kernel does the same float operations in the same order as the PyTorch march, and both run on the same GPU's math, so the results come out bit-identical. The only differences are in Cornell's translucent glass, where T is not 0 or 1. There they are single rounding steps with no bias: the signed mean is ±4e-12.

Both scenes render to bit-identical PNGs with either path. The hero room scores 0.0689 against the cached truth, as before.

### Time, measured back to back with the PyTorch trace, twice

| Level | 64³ PyTorch, ms | 64³ kernel, ms | Speedup | 32³ PyTorch, ms | 32³ kernel, ms | Speedup |
|---|---|---|---|---|---|---|
| 0 | 328 | 6.3 | 52× | 41.5 | 1.64 | 25× |
| 1 | 315 | 5.8 | 54× | 37.1 | 1.51 | 25× |
| 2 | 307 | 5.2 | 59× | 35.0 | 1.46 | 24× |
| 3 | 289–299 | 4.5 | 64–68× | 32.9 | 1.26 | 26× |
| 4 | 264–268 | 2.6 | 101–104× | | | |
| **All levels** | **1,501** | **23.6** | **64×** | **147** | **5.2** | **28×** |

| One pass, trace + merge | PyTorch trace, ms | Kernel, ms | Speedup |
|---|---|---|---|
| Hero room, 64³ | 1,549–1,555 | 85.2–85.8 | 18× |
| rung3 room, 32³ | 156–160 | 15.4 | 10× |

The pass speedup is 18× rather than 64× because the merge (62 ms) is now about three quarters of the pass. Counting from the start of the profile, one exact pass at 64³ went from 2,351 ms to 85 ms, which is 28 times faster.

The whole `light_grid` in `reference.py` (pass 1, the bounce and pass 2) went from 3.3 s to 0.40 s for both scenes.

### Fusing the merge next

Fusing the merge into the same kernel looks easy. The merge runs top-down, one level at a time. So a kernel per level, from the top, can trace an interval and fold in the merged level above it in the same thread. It would read 8 upper probes times 4 child directions, with the same validity weights, then write L + T·U. This removes the separate traced tensors and the merge's temporaries. It is about 40 more lines of Metal, and the current merge is a direct reference for checking it. I have not built it.

### What still costs time

At 64³, one exact pass is now about 24 ms of tracing and 62 ms of merging. A full `light_grid` is 0.4 s, and the 256² picture takes about 1 s more, mostly in the near field. The 30 fps target needs about 33 ms for everything, so after a fused merge the near field and the bounce become the next things to look at.

## Step 3 done: the merge fused into the trace kernel

The exact cascade now runs as one Metal kernel per level, from the top level down. Each thread traces its interval, as before. It then reads the merged level above, pools the 4 child directions, interpolates over the 8 parent probes with the same solid-probe masking, and composites with the per-channel transmittance. It writes merged[i] directly. The raw intervals are never stored.

### Code

- **`cascades.merged_fused(scene)`** returns the same list of merged levels as `merge([trace_level(...)], scene)`. The top level uses the plain `trace` kernel. Every level below uses the new `trace_merge` kernel. Both kernels share one Metal march function, so they trace identically.
- **`cascades.exact_merge(scene)`** is what the exact cascade calls. It picks one of three paths:
  - fused trace and merge: the default on MPS;
  - fused trace, then the PyTorch `merge()`: when `cascades.MERGE_FUSED` is False;
  - plain PyTorch trace and merge: when `cascades.FUSED` is False, or on CPU.
- **Callers.** `reference.light_grid` uses `exact_merge` for both passes, and so does `train_rung3.cascade`. Dataset building goes through `light_grid`, so it uses the fused path too.
- **Rung 3 training is unchanged.** It still backpropagates through the PyTorch `merge()` on predicted intervals. The fused kernels have no autograd and are used only for the exact cascade.
- **Raw intervals are still available where needed.**
  - `light_grid(..., keep_traced=True)` also returns pass 2's raw levels, traced with the trace kernel. reference.py asks for them, because `reference.pt` stores them. Other callers get None and skip the extra trace.
  - `train_rung3.cascade` traces the raw pass-1 levels separately, for the stored interval subsets. Its merged light comes from `exact_merge`, so it still matches `light_grid` bit for bit.
- **Flags in reference.py.** `--unfused-merge` selects the fused trace plus the PyTorch merge. `--torch-trace` selects plain PyTorch for both. Both choices are in the light-grid cache key.

### Accuracy against the previous path (fused trace + PyTorch merge)

| Scene | Largest relative difference, any level | Mean relative difference, level 0 |
|---|---|---|
| Hero room, 64³ | 3.0e-7 | 2.5e-8 (L), 1.4e-8 (T) |
| Cornell, 64³ | 3.6e-7 | 1.1e-8 (L), 2.0e-8 (T) |
| rung3 seed 0, 32³ | 1.9e-7 | 2.5e-8 (L), 1.2e-8 (T) |

The top level is bit-identical, because it is the same trace. Below it, the differences are float rounding from a different summation order in the interpolation. There is no bias: the signed mean differences are 1e-8 or smaller.

### Renders and checks

- **PNGs.** Cornell differs from the previous path in 3 pixels and the hero room in 4, each by one 8-bit level. With `--torch-trace` both PNGs are identical to the previous path.
- **Hero room score.** It scores 0.0689 with brightness ratio 1.0173 against the cached brute force, scored the same way as last time.
- **Other checks.** The rung 3 smoke test passes, including `cascade()` matching `light_grid` bit for bit. The procgen self-check passes for all 4 families.

### Time, back to back against the previous path, twice

The first timing run overlapped with another session's GPU job, and its numbers were up to 2 times off. The numbers below come from a rerun after that job finished. The two rounds agree to within 2%.

| Level | 64³ previous: trace + merge, ms | 64³ fused, ms | 32³ previous: trace + merge, ms | 32³ fused, ms |
|---|---|---|---|---|
| 0 | 6.4 + 20.8 = 27.3 | 10.5 | 1.6 + 3.0 = 4.6 | 2.5 |
| 1 | 5.9 + 11.6 = 17.5 | 8.6 | 1.5 + 3.3 = 4.9 | 2.1 |
| 2 | 5.4 + 12.7 = 18.1 | 7.4 | 1.5 + 4.7 = 6.2 | 1.9 |
| 3 | 4.5 + 18.0 = 22.5 | 5.9 | 1.2 | 1.2 |
| 4 | 2.7 | 2.6 | | |

| | Previous, ms | Fused, ms | Speedup |
|---|---|---|---|
| One pass, 64³ | 86 | 33.6 | 2.6× |
| One pass, 32³ | 15.4 | 6.5 | 2.4× |
| Whole `light_grid`, 64³ (two passes and the bounce) | 183 | 76 | 2.4× |
| Whole `light_grid`, 32³ | 33–36 | 14.8 | 2.3× |

Since the start of this profile, one exact pass at 64³ has gone from 2,351 ms to 34 ms, which is 70 times faster. The whole `light_grid` has gone from about 3.3 s to 76 ms.

The `light_grid` times in reference.py's own printout are a bit higher, at 0.27 to 0.65 s. They come from a single cold call that includes compiling the Metal library, and in reference.py also re-tracing pass 2's raw levels for `reference.pt`.

### Where the time goes now

- **The fused level costs about 1.5 to 2 times the plain trace.** For example, level 0 takes 10.5 ms against 6.4 ms. The extra work is reading 8 parent probes times 4 child directions times 6 channels, which is 192 reads per thread.
- **The obvious next step** is to pool the 4 child directions once per parent probe, in a small pass after each level is merged. That would cut each thread's reads by 4 times. I have not tried it.
- **The bounce and the two passes** now total about 76 ms at 64³. A 30 fps frame has 33 ms for everything.

### A side effect

`train.py` neural field checkpoints are tied to the light-grid key, which changed with each of these steps. A `reference.py --field` run will refuse an old checkpoint until `train.py` is rerun. That was already true after the pooling fix.

## Step 4 tried: pooling the child directions once per parent probe

The idea was to cut each `trace_merge` thread's reads of the level above from 192 to 48. Before each level's kernel runs, the 4 child directions of merged[i + 1] would be pooled once per parent probe. Each thread would then read the pooled values instead of pooling its own.

**Result: no gain. The code was reverted on 2026-12-13, and the current kernel is unchanged.**

### Code

- **The pooling runs in PyTorch.** It is the same sum of 4 slices that `merge()` uses, moved into a shared helper. There is no separate Metal kernel for it, because the PyTorch version costs only 0.3 to 1.6 ms per level.
- **The kernel gets one switch.** `trace_merge` took a switch in `ip[5]`. When it was set, the kernel read one pre-pooled value instead of 4 children. When it was not, the kernel did what it did before.
- **The flag.** A module flag turned the new path on. It was off by default.
- **A small refactor.** `merge()` called the shared helper too. Its output was bit-identical to commit 09662b5.

### Accuracy

The pre-pooled path is **bit-identical** to the current fused path, at every level of the hero room, Cornell and a 32³ procgen room. The pooling does the same additions in the same order, only in a different place.

Since the merged light is bit-identical, so are the PNGs. The hero room still scores 0.0689, with brightness 1.0173, scored the same way as before. The rung 3 smoke test passes, including `cascade()` matching `light_grid` bit for bit. The procgen self-check passes for all 4 families.

### Time, back to back against the current fused path, twice

No other GPU job was running.

| Merge into level | 64³ current, ms | 64³ pre-pooled, ms (of it pooling) | 32³ current, ms | 32³ pre-pooled, ms (of it pooling) |
|---|---|---|---|---|
| 3 | 5.2–5.3 | 5.3–5.4 (0.3) | | |
| 2 | 6.8–6.9 | 6.8–6.9 (0.5) | 1.6 | 1.6 (0.3) |
| 1 | 7.8–7.9 | 8.2–8.4 (0.9) | 1.9 | 1.9 (0.3) |
| 0 | 9.7–9.8 | 10.9 (1.6) | 2.3 | 2.3 (0.4) |

| | Current, ms | Pre-pooled, ms | Change |
|---|---|---|---|
| One pass, 64³ | 31.7 | 33.4–33.6 | 5–6% slower |
| One pass, 32³ | 6.4 | 6.5–6.6 | 2–4% slower |
| `light_grid`, 64³ | 72.6–75.5 | 76.2 | 1–5% slower |
| `light_grid`, 32³ | 14.8–14.9 | 14.9–15.0 | about 1% slower |

### Why it did not help

Without its pooling step, the pre-pooled kernel is only about 5% faster than the current one at level 0: 9.2 ms against 9.7 ms. The separate pooling then costs more than that.

So the 4 times more reads cost almost nothing. Neighboring threads read the same parent probes and the same 4 children, so those reads are served from the GPU cache. The trace itself, the walk through the full-resolution scene, is most of each level's time.

### Caches

The merged light is bit-identical, so nothing goes stale in substance. But the light-grid key hashes the source of `cascades.py`, so these caches were rebuilt or will be:

- **out/light_grid.pt and out/room_64/light_grid.pt.** Both were rebuilt once during this check, at about 0.24 s each.
- **The `train.py` neural field checkpoints.** They are tied to the light-grid key, so `reference.py --field` will refuse them until `train.py` is rerun.
- **The brute-force caches are unaffected.** They hash the bounce field, which is bit-identical to commit 09662b5. They are still the stale versions from the pooling fix, and they need one `--truth` run to match again.
- **The rung 1 to 3 datasets** do not need a rebuild. Their light is bit-identical.

Nothing was committed.

