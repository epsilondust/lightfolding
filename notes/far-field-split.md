# Splitting the lighting: traced near field, learned far field (Dec 16)

The model's features live on a 64³ grid, and trilinear blending erases anything sharper than about a voxel. That is why contact shadows under legs, sofa bases and corners are missing, and why the shadows of small lamps are soft. `reference.mesh_picture` gets them by tracing.

So the lighting is now split the same way. The app traces the sharp parts per pixel, and the network learns only the smooth parts. Nothing has been trained with it yet.

## The split

The teacher's irradiance at a point is already a sum. `NearField` traces K cosine rays out to INTERVAL0, 4 voxels.

- A ray that hits something returns that voxel's own emission, plus its bounce.
- A ray that gets out reads the cascade's level 0, the light from beyond 4 voxels.
- The small lights come in separately, by shadow rays.

`NearField.irradiance(..., parts=True)` now returns these pieces from the same rays:

| part | what it is | who gives it in the app |
|---|---|---|
| `emit` | what the near rays hit, by its own emission | traced |
| `direct` | the small lights, by shadow rays | traced |
| `V` | the share of near rays that get out | traced |
| `far` | the light from beyond 4 voxels, through the rays that got out | the network, as V × F |
| `bounce` | what the near rays hit, by its bounce | the network, as (1 − V) × B |

### Why the network also gives the bounce

The brief asked for near field + direct + the network's far field. Taken literally, that doesn't work in the app.

- **The hit's bounce.** A near ray that hits a wall needs that wall's bounce, which the teacher reads from its cascade. The app has no cascade. Its only source of indirect light is the network.
- **Blocked far light.** The teacher's far part counts only the rays that get out. So it holds the contact shadow itself: under the sofa, most rays are blocked, and the far part drops sharply. A network that learns it directly has to learn that sharp drop, which is the problem we started with.

So the network learns two smooth fields instead of one sharp one:

- **F**, the mean light arriving from beyond 4 voxels, over the rays that get out;
- **B**, the mean bounce of what the near rays hit, over the rays that hit.

The app traces V and weighs them: **E = emit + direct + V F + (1 − V) B** (`train_decoder.compose`, and `composeFar` in the app). The contact shadow then comes from V, which is traced per pixel. The network never has to draw it.

Training doesn't need F and B as targets. The loss compares V F with the teacher's far part, and (1 − V) B with its bounce part (`far_loss`). Where V is near 0 or 1, the weight makes the undefined field not matter.

### Training

`train_decoder.py train --target far` trains a model with two fields: 6 outputs for the joint network, 2 per channel for the per-channel model. The default, `--target full`, is unchanged.

The offset inputs are dropped from every new model, as `notes/step4-per-pixel-decoder.md` planned: 70 to 67 inputs for the joint network and 38 to 35 for the per-channel model. Checkpoints without an `offset` key still load with them.

Evaluation composes the same way. The traced parts come from the teacher's own `NearField`, with their own rays (seed 2), as the app traces its own.

## The app

A far-field model's `weights.json` says `"target": "far"`. The app then adds a pass before the decoder, `traceNear`, one thread per pixel.

1. **Snap.** The mesh point moves along its normal's main axis onto the face between the last solid voxel and the first empty one. See "Where the app's queries sit" below for why.
2. **Near field.** It traces K stratified cosine rays from there, out to 4 voxels, on the room's own 64³ grid, with the same walk as `first_hit`. It keeps the hits' emission, without the small lights, and the share of rays that get out. The mesh's own smooth normal sets the ray directions.
3. **Small lights.** `findSmallLights` finds them on the CPU at each scene change, as `reference.small_lights` does. `directLight` is the teacher's `DIRECT_METAL` kernel moved into the pixel pass. It uses the PCG hash for its random numbers instead of torch's.
4. **Decoder.** It runs once per pixel at the snapped point, with the face's normal, and composes.

The starter room's voxel path does the same in its fragment shader, from the face point itself.

The full-target path is unchanged. Its living room output is byte for byte the same, and the starter room's differs by at most 2e-6 from float rounding.

**Flags:** `--rays` sets the near-field rays per pixel (default 16, a square). `--direct-rays` sets the shadow rays (default 4). `--dump-near` and `--dump-direct` write the traced parts.

## Checks, with no training

**The split, on the living room** (`train_decoder.py check`, in `check_parts`):

| check | result |
|---|---|
| emit + bounce + far + direct against the full teacher, same rays | rel L1 2.8e-9 |
| Metal kernel's parts against the PyTorch path's, 1024 different rays each | emit 0.012, bounce 0.016, far 0.015, V within 0.003 |
| a perfect far-field model, the teacher's own F and B, composed with 16 traced rays | rel L1 0.077 against the full teacher |
| the full teacher itself from 16 rays | rel L1 0.216 |

The mean parts are emit 0.066, far 0.110, bounce 0.011 and direct 0.010, with 63% of rays getting out.

The perfect model's 0.077 is the cost of 16 traced rays. That's about a third of the full teacher's noise at the same ray count, because only V and the emission are noisy.

**The app's traced parts against PyTorch** (`demo/export.py near`), from the same snapped points, with 256 near and 64 shadow rays in the app and 1024 and 256 in PyTorch:

| | living room | starter room 32³ |
|---|---|---|
| near hits' emission | rel L1 0.038, brightness 1.0000 | 0.071, 1.0000 |
| small lights | rel L1 0.007, brightness 1.0001 | no small lights |
| share of rays out | mean 0.5175 both, mean difference 0.005 | 0.8602 both, 0.004 |

The rel L1 values are ray noise. The living room has one small light, the lamp's bulb, with 4 faces.

**The app's composition against PyTorch** (`demo/export.py check` with the app's own traced parts). No far-field checkpoint exists yet. So I made stand-ins from the trained ones: the offset inputs' columns dropped, and the output rows repeated for the second field. I deleted them afterward.

| | living room | starter room 32³ |
|---|---|---|
| joint | rel L1 0.0008, brightness 1.0006 | 0.0003 |
| per-channel | rel L1 0.0011, brightness 0.9993 | 0.0005 |

**Training path.** One forward and backward pass of `far_loss` on a pool sample, and the eval and picture paths, run for both architectures. No optimizer step was taken.

## Cost at 1080p, living room, 64³

| model | frame |
|---|---|
| wide, full target | 6.7 ms |
| per-channel, full target | 8.2 ms |
| joint, far target, 16 rays | 8.5 ms |
| per-channel, far target, 16 rays | 9.6 ms |
| joint, far target, 64 rays | 13.2 ms |

The far target runs the decoder once per pixel instead of 1.17 times, and the trace adds about 2 to 3 ms at 16 rays.

16 rays leave visible noise. `out/demo/living_room_near_visibility.png` shows V at 16 rays (left) and 256 (right). The contact shadows under the table, the sofa and the armchair are sharp in both. There's no denoiser yet. `mesh_picture` uses one.

## Where the app's queries sit (item 5)

The brief suspected that training's axis-aligned face points don't match the app's mesh points, and that this explains the living room's brightness: 1.05 in the training-style picture, against 0.45 on the mesh path. I measured it on the app's 510,495 living room pixels.

- **Normals.** 91% are within 5° of an axis, and 95% within 25°. That's close to training's.
- **Position.** The app's point, half a voxel off the mesh, ranges from 0.6 voxels inside a solid voxel to 0.5 above the face. The median is 0.09 above. Training's points sit exactly on the face.

That position gap matters for traced rays. A ray that starts inside a solid voxel is blocked by its neighbors, which darkens V by up to half. So the app snaps every point onto its face before tracing, as described above.

It doesn't explain the network's brightness, though. On 63,812 of those pixels, I compared the models against the coarse teacher at the snapped face points.

| model | app's point, blended normals | snapped, blended | snapped, face normal |
|---|---|---|---|
| wide | 0.62 | 0.64 | 0.64 |
| perchannel2 | 1.86 | 1.87 | 1.87 |

That's brightness against the teacher, on the npz room. With the app's 3× sky it's 0.55 to 0.57 for wide, and 1.81 to 1.86 for perchannel2.

The query style moves brightness by under 4%. The models are simply wrong on the surfaces the mesh camera sees. The coarse teacher itself is within 9% of the fine-grid teacher that `mesh_picture` uses: 0.91 brightness, rel L1 0.21.

So I changed no training queries. The smallest change that closes the traced parts' gap is the app's snap. The network's gap is what the retrain is for.

## Limits

- **Coarse rays.** Without `--fine`, the app traces on the 64³ grid, the same one training's teacher uses, not `mesh_picture`'s 512³ grid. Shadows are then voxel-shaped, and steps show along some wall edges. With `--fine`, the far path traces on the fine grid. See "The far path on the fine grid" at the end.
- **Tilted normals.** A tilted mesh normal sends some near rays into the wall's own voxels below the face plane, which darkens V a little. That's 9% of pixels.
- **Not timed.** `findSmallLights` runs on the CPU at every scene change. It's outside the timed scene change, and I didn't time it.
- **Joint-only commands.** `compare`, `contact` and `color_line` still assume a full-target model.
- **Untested on a trained far model.** No far-field model is trained. Whether F and B come out as smooth as expected is what the first run will show.

## The contact trial (Dec 16)

The user wanted to see contact rays before any far-field model is trained. The current models learned the full light, near field included. So adding a traced near field on top of them would count it twice.

For this trial, the contact rays act only as a visibility factor. The app multiplies a full model's irradiance by the cosine-weighted share of short rays that get out. That's approximate: the model's own darkening in corners now counts twice. The proper sum comes with the far-field retrain.

### How it runs

```
blender -b out/living_room/living_room_voxels.blend --python demo/living_room.py -- 512 out/demo/living_room_fine.bin --fine
uv run python demo/export.py weights out/decoder/model_perchannel2.pt out/demo/weights_perchannel
demo/.build/release/Demo --room out/demo/living_room --weights out/demo/weights_perchannel --fine out/demo/living_room_fine.bin --contact
```

- **The rays.** They are `mesh_picture`'s: from the mesh point itself, 1.5 fine voxels out along the smooth normal, then K cosine rays out to 4 voxels, through a 512³ grid of the room.
- **Controls.** The `c` key toggles the trial, and `--contact` starts with it on. `--rays` sets K, default 16.
- **Moving pieces.** `living_room.py --fine` writes one byte per fine voxel: bit 0 where the base room is opaque, and above it the piece that owns the voxel. At each scene change, the app's `stampFine` kernel rebuilds the grid with each piece shifted by its box's move. It's the same base-plus-sprites scheme the coarse grid uses. With every piece in place, the file matches occupancy.py's grid voxel for voxel. The export takes 9 s.
- **Without the fine grid.** Without `--fine`, the rays use the room's own 64³ grid, from the snapped point.
- **Meshes only.** It runs on the mesh path only.

### Check

From the app's 510,495 mesh points, the app's visibility at 256 rays averages 0.5734. The same from PyTorch's `NearField` on the fine grid, with 1024 rays, also averages 0.5734. The mean absolute difference is 0.004.

### Pictures

`out/demo/living_room_contact_off.png` and `out/demo/living_room_contact_on.png`, with model_perchannel2.

With the trial on, the floor darkens under the coffee table, the sofa and the armchair, and so do the corners and the bookshelf's cubbies.

The floor and the walls also darken along the cut-away walls. Those walls are hidden from the camera but still in the grid, so the rays see them.

At 16 rays, the raw visibility is speckled. So the app now smooths it with `reference.denoise`'s filter, ported to Metal as `denoiseNear`. It runs 4 edge-aware à-trous passes, at steps of 1, 2, 4 and 8 pixels, on V alone.

- **Edge stops.** A neighbor counts less when its normal turns, or when it sits off this pixel's tangent plane.
- **Noise stop.** A neighbor also counts less when its V differs by more than the two pixels' combined noise. The noise starts from the binomial variance of K rays, and the filter carries it through the passes. This is what keeps the contact shadows sharp.
- **Controls.** The `d` key toggles the filter, and `--no-denoise` starts with it off.
- **Far mode.** In far mode, the near hits' emission and the direct light stay unfiltered for now.

The filter costs 2.8 ms at 1080p, taking the frame from 26.8 ms to 29.6 ms.

### Cost at 1080p

| | frame |
|---|---|
| off | 8.3 ms |
| on, fine grid, 4 rays | 13.2 ms |
| on, fine grid, 9 rays | 18.9 ms |
| on, fine grid, 16 rays | 26.8 ms |
| on, fine grid, 64 rays | 77.8 ms |
| on, the room's own 64³ grid, 16 rays | 10.0 ms |

Those times are from the first version, before the speedup below.

### Faster contact rays

The first version walked every fine voxel, which made each fine-grid ray cost about 1.15 ms at 1080p. Two changes followed:

- **Empty-space skipping.** A 128³ mask marks each block of 4³ fine voxels that holds anything. A ray crosses an empty block in one step, landing on the fine voxel where it leaves. Blocks of 8 (one room voxel) measured 21.2 ms a frame, blocks of 4 measured 20.5 ms, and blocks of 2 measured 24.8 ms.
- **Packing.** The stamped grid keeps 2 × 2 × 2 fine voxels per byte. That cuts it from 128 MB to 16 MB. It didn't change the speed, so the walk is bound by its steps, not by memory.

The app's visibility still matches PyTorch's `NearField` to a mean difference of 0.004. That holds both in place and with the coffee table moved by (−6, 0, 4) voxels, which `--move 1,-6,4` does offscreen.

| contact at 1080p, 16 rays | before | after |
|---|---|---|
| with the denoiser | 29.6 ms | 20.9 ms |
| without it | 26.8 ms | 18.2 ms |
| 64 rays, with the denoiser | | 49.8 ms |

The contact rays now cost about 10 ms at 16 rays. The rest of the frame is the decoder, at 8.3 ms, and the denoiser, at 2.7 ms.

The frame stamps the fine grid and its mask itself, in its own command buffer, on frames where a piece has moved. That costs about 1.5 ms. The first version stamped them with the scene change instead, which runs behind the feature encoder. That left the contact shadows a few frames behind the meshes during a drag.

Tracing at half resolution and upsampling through the denoiser would cut the rays by 4×. The denoised V is smooth enough for that. Its silhouettes would need an edge-aware upsample.

### The rug left out of the grids

The rug is a 1 cm box. Voxelizing made it a whole voxel layer, 12.5 cm thick at 64³. That raised a slab in the lighting, and the snapped query points and the contact rays started on top of it. It also overwrote the bottom two layers of the coffee table's legs, because the rug is voxelized after the table.

`demo/living_room.py` now leaves objects in its `THIN` list out of both the 64³ grid and the fine grid. The app still draws the rug's mesh. The floor under it lights with the wood's albedo.

The coffee table's box now reaches the floor: it was 3 voxels tall from y = 3, and it's 5 tall from y = 1. The check against `living_room_64.npz` skips the rug's 795 voxels, since the npz, which training's evaluation uses, still has the rug.

## The first far-field run: results (Dec 16)

The run used this command, at commit 3111dee:

```
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --symmetries 4 --points 32768 --steps 40000 --target far --tag _far
```

It is the same recipe as `model_perchannel2`, plus `--target far`, with the direct-light teacher. The checkpoint is `out/decoder/model_far.pt`, and the log is `out/decoder/log_far.txt`.

### Summary

- **The far model is the most accurate model so far on the training-like rooms.** Held-out error is 0.165, against perchannel2's 0.194 and wide's 0.245. The held-out chairs went from 0.270 to 0.202. The hero room went from 0.304 to 0.212, which now beats wide's 0.262.
- **Cornell got much worse.** It scores 0.629 with brightness 1.30, against perchannel2's 0.374. That pulls the never-trained tier to 0.351, a little behind perchannel2's 0.328.
- **The living room improved, but it is still too bright.** The voxel-face score is 0.613 with brightness 1.45, against perchannel2's 0.953 and 1.62. The picture score is 0.493 with brightness 1.31.
- **Color stays exact.** The red-blue swap probe gives 0.0000 on every tier, with the composed light.

### Training

- 40,000 steps in 6,538 s, at 163 ms per step. About 29% of the time went to making targets.
- **The GPU was idle for the whole run.** The monitor saw no FromThinAir job, no demo process and no coder GPU check. The step time stayed between 135 and 184 ms.
- The checks during training show the composed light E against the full teacher. They were noisy until about step 20,000, as in perchannel2's run. The never-trained tier jumped once, to 0.435 at step 30,000.

| Step | Held-out seeds rel L1 / bright. | Held-out combination | Never trained |
|---|---|---|---|
| 10,000 | 0.364 / 1.11 | 0.385 / 1.17 | 0.398 / 0.97 |
| 15,000 | 0.262 / 1.09 | 0.302 / 1.03 | 0.369 / 0.91 |
| 20,000 | 0.223 / 1.04 | 0.232 / 0.93 | 0.328 / 0.97 |
| 25,000 | 0.197 / 1.05 | 0.197 / 0.99 | 0.293 / 1.05 |
| 30,000 | 0.197 / 1.12 | 0.226 / 1.07 | 0.435 / 1.19 |
| 35,000 | 0.160 / 1.00 | 0.193 / 0.98 | 0.330 / 1.08 |
| 40,000 | 0.160 / 1.03 | 0.194 / 0.99 | 0.351 / 1.09 |

At every step from 10,000 on, the far model is ahead of perchannel2 at the same step on the held-out tiers. At step 15,000 it is at 0.262, against perchannel2's 0.306.

### The eval crash and its fix

The run's own evaluation crashed after the first tier line. The cause was `color_line`, which compared the raw two-field output, 6 numbers per point, with the composed light, 3 numbers per point. The checkpoint was already saved by then.

The fix is in `color_line`. For a far model, it now composes the swapped output the same way `predict` does, with the same traced rays. The traced parts are linear in each channel's emission. So the swapped scene's parts are the original parts with red and blue swapped, and no new trace is needed.

The training process had already loaded the old code, so it still crashed. The evaluation below was run afterward, with the fix.

### Commands that assume a full-target model

The coder's note lists `compare`, `contact` and `color_line`. After the fix above:

- **`color_line`** now handles far models.
- **`compare`** still calls `model.decode` directly, so it would score a far model's raw fields as if they were irradiance. It needs `predict`, as `irradiance_error` uses. It was not used here.
- **`contact`** renders only the cascade and loads no model. It does not depend on the target at all.

### Three models on the same rooms

Each model was scored on the same rooms, at 16,384 face points per room, against 256-ray targets from the direct-light teacher. The far model is scored by its composed light, E = emit + direct + V F + (1 − V) B, against the full teacher. So its numbers compare directly with the other two. The tiers, chroma and swap columns are as defined in `notes/step4-per-pixel-decoder.md`. The raw output is in `out/decoder/eval_far_vs_others.txt`.

| Rooms | Model | Rel L1 | Brightness | Chroma (target) | Swap: against true swap | Swap: scale |
|---|---|---|---|---|---|---|
| Held-out seeds (32) | far | **0.165** | 0.993 | 0.378 (0.443) | 0.0000 | 0.189 |
| | perchannel2 | 0.194 | 1.024 | 0.380 | 0.0000 | 0.192 |
| | wide | 0.245 | 0.998 | 0.012 | 0.0095 | 0.0066 |
| Held-out combination (16) | far | **0.145** | 0.996 | 0.273 (0.310) | 0.0000 | 0.148 |
| | perchannel2 | 0.193 | 1.022 | 0.278 | 0.0000 | 0.147 |
| | wide | 0.210 | 0.996 | 0.010 | 0.0071 | 0.0052 |
| Held-out chairs (8) | far | **0.202** | 1.053 | 0.304 (0.394) | 0.0000 | 0.148 |
| | perchannel2 | 0.270 | 1.054 | 0.308 | 0.0000 | 0.150 |
| | wide | 0.305 | 1.056 | 0.013 | 0.0153 | 0.0063 |
| Never trained (2) | far | 0.351 | 1.085 | 0.273 (0.381) | 0.0000 | 0.227 |
| | perchannel2 | 0.328 | 0.986 | 0.259 | 0.0000 | 0.189 |
| | wide | **0.322** | 0.830 | 0.018 | 0.0219 | 0.0086 |
| Cornell | far | 0.629 | 1.296 | 0.306 (0.463) | 0.0000 | 0.216 |
| | perchannel2 | **0.374** | 0.958 | 0.307 | 0.0000 | 0.247 |
| | wide | 0.440 | 0.718 | 0.015 | 0.0353 | 0.0079 |
| Hero room | far | **0.212** | 0.983 | 0.239 (0.300) | 0.0000 | 0.236 |
| | perchannel2 | 0.304 | 0.995 | 0.212 | 0.0000 | 0.164 |
| | wide | 0.262 | 0.886 | 0.021 | 0.0166 | 0.0089 |
| Living room | far | 0.613 | 1.445 | 0.336 (0.362) | 0.0000 | 0.262 |
| | perchannel2 | 0.953 | 1.619 | 0.374 | 0.0000 | 0.228 |
| | wide | **0.529** | 0.874 | 0.020 | 0.0194 | 0.0127 |

Two caveats apply to the far model's numbers:

- **The traced parts use 256 rays here.** `predict` traces V, emit and direct with K_EVAL = 256 rays. The app uses 16. With 16, the traced parts are noisier, and the scores would be somewhat worse. The check above estimated that cost at about 0.08 for a perfect model.
- **The standalone eval uses other tiers.** `train_decoder.py eval --tag _far` does not read `--chairs` from the checkpoint. So its held-out tier has 30 rooms with no chairs, and it scores 0.138 there. Its output is in `out/decoder/eval_far.txt`. The table above uses the chairs mix, as perchannel2's did.

### Where the error sits

From the standalone eval, on the 30 held-out rooms without chairs, the error is now nearly flat across how enclosed a point is. The most enclosed points, with a near-field hit fraction over 0.5, score 0.154, against 0.145 for open points. For perchannel2 on its own tiers, those were 0.275 against 0.214. That is the effect the split was built for: the traced V now carries the contact shadows.

The points with the steepest change over half a voxel score 0.238, against 0.434 for perchannel2.

### Pictures

Each picture's tiles are cascade | decoder | 4× the decoder's absolute error.

| Picture | Decoder picture rel L1 | Decoder brightness |
|---|---|---|
| `out/decoder/living_room_far.png` | 0.493 | 1.309 |
| `out/decoder/living_room_perchannel2.png` (for comparison) | 0.725 | 1.049 |
| `out/decoder/cornell_far.png` | 0.731 | 1.375 |
| `out/decoder/room64_far.png` | 0.408 | 1.301 |
| `out/decoder/s224_far.png` | 0.188 | 0.951 |
| `out/decoder/s225_far.png` | 0.128 | 1.058 |
| `out/decoder/s1000003_far.png` | 0.267 | 1.109 |

The s224 and s225 pictures come from the standalone eval's tiers, which have no chairs. So they are different rooms from `s224_perchannel2.png` and `s225_perchannel2.png`, and should not be compared with them.

What the pictures show:

- **The living room's shading is close in shape.** The shadows under the coffee table and along the sofa base now follow the cascade. The rug and the floor in front of the table are too bright, and so is the lamp's shade. The sofa cushions come out a little too blue.
- **Cornell's walls are too bright and too saturated.** The red and green walls glow, and the error is largest along the red wall and the ceiling. The floor and the far wall are close. This suggests F or B overshoots near strongly colored walls. That is a guess and has not been checked.
- **The horizontal banding is not visible.** It is gone from the large flat faces in s1000003 and the hero room.

### Timing and size

| Scene | Conv net, once per change | Decoder at 256² (fp32 / fp16) | Decoder at 1080p (fp32 / fp16) |
|---|---|---|---|
| 32³ room | 4.1 ms | 4.56 / 4.50 ms | 142.6 / 136.7 ms |
| 64³ hero room | 10.6 ms | 4.62 / 4.50 ms | 146.6 / 143.6 ms |

These time only the PyTorch decoder, not the trace. The MLP does 18,480 FLOPs per pixel, plus 1,536 for the trilinear reads. The encoder has 68,600 parameters, and the decoder MLP has 3,162, which is 6.3 KB in fp16. The app's own frame times are in the cost table above.

### What this suggests

The split works as designed on the rooms the model was trained near. It is the best model on every held-out tier and on the hero room, and its error no longer grows in enclosed places.

The open faults are Cornell, which got much worse, and the living room, which is still 30–45% too bright. Both are rooms unlike the training mix. The next step is to look at F and B themselves on those two rooms, to see which field overshoots. None of these numbers were measured at the app's 16 rays.

## The far path on the fine grid (Dec 16)

The user ran the trained far model in the app, and its shadows were voxel-shaped. The far path still traced its parts on the 64³ grid, from the snapped point. Only the contact trial used the fine grid.

### What changed

- **Near field.** With `--fine`, the far path's near-field rays are `mesh_picture`'s. They start from the mesh point itself, 1.5 fine voxels out along the smooth normal, and go out to 4 voxels on the 512³ grid. One walk, `fineHit`, now serves both the contact trial and the far path, with the same empty-space skipping.
- **Shadow rays.** The shadow rays to the small lights walk the same fine grid, from the same start. `directLight` takes the grid it walks as a parameter, so the voxel path keeps its coarse rays.
- **Stamping.** The fine grid is stamped in the frame for the far path too, so the near-field and shadow rays follow moved pieces.
- **Denoiser.** The same à-trous passes now also filter the small lights' light in far mode. They use its own luminance weight, and its own variance, which `directLight` returns. The near hits' emission stays unfiltered.
- **Model inputs unchanged.** The model itself still reads its features at the snapped point. That is where training's points sit.
- **Fallback.** Without a fine grid, everything stays on the 64³ grid as before.

### The near hits' emission on the fine grid

The first version gave a fine hit the emission of the room voxel it lies in. Both the app and PyTorch then found no emission at all. The cause is the sky panel. Its fine voxels reach 3/8 of a voxel into room voxels that the 64³ pass left empty, so the lookup misses the glowing face.

Copying the room grid's materials down to the fine voxels is too lossy in general. Scored against occupancy.py's true per-fine-voxel palette, only 7% of the emitting fine surface voxels got any emission from their own room voxel. Taking the nearest solid neighbor raised that to only 20%.

So `living_room.py --fine` now sets bit 7 on the fine voxels of emitting objects. The piece numbers move to bits 1 to 6. The file is otherwise unchanged, bit for bit. In the app, an emitting fine voxel takes its own room voxel's light. If that voxel has none, it takes the brightest emitting room voxel around it. Small lights are left out, as before, since their light comes in through the shadow rays.

### The lamp shade

Its inside rendered dark in the far model, while the full model lights it warm. The suspicion was that the shade's own voxels block the bulb's shadow rays. That is not what happens: no shadow ray reached the inside at all.

The bulb is 2 × 2 × 2 room voxels, and on the 64³ grid the shade's voxels touch it on every side except the bottom. `findSmallLights` keeps only the faces that border an empty voxel, which leaves the 4 downward faces. A point inside the shade, above the bulb's bottom, sits behind all 4 faces, so its direct light is 0.

On the fine grid there is air between the bulb and the shade. So with `--fine`, the face list keeps every face that borders a voxel outside the light, 24 for the bulb. The fine shadow rays then decide what each face lights. The coarse path keeps the old rule, since there the neighbor really is solid.

### Checks

From the app's 510,495 mesh pixels, at 256 rays and without the denoiser, against PyTorch's `NearField` and `direct_light` on the same fine grid. The PyTorch side codes each fine voxel with the emission the app's rule gives it, and uses the same 24 faces. The two draw different random rays.

| Part | Rel L1 | Brightness or means |
|---|---|---|
| Near hits' emission | 0.036 | 1.0006 |
| Small lights' light | 0.040 | 1.0003 |
| Share of rays that get out, V | | 0.5741 against 0.5741, mean absolute difference 0.0043 |

`export.py check` with model_far, on the app's own traced parts at 16 rays: rel L1 0.0006, brightness 0.9999.

### Pictures

- `out/demo/living_room_far_coarse.png`: before, on the 64³ grid. The shadows are stair-stepped on the back wall and the rug.
- `out/demo/living_room_far_fine.png`: after, on the fine grid. The steps are gone, and the shadows under the sofa, the armchair and the table follow the meshes.

Seen from below, the inside of the lamp shade is now lit warm and smooth, as in the full model.

### Cost at 1080p, 16 rays, 4 shadow rays

| Setting | Frame |
|---|---|
| Far model, 64³ grid | 12.4 ms |
| Far model, fine grid | 30.7 ms |
| Fine grid, no shadow rays | 22.1 ms |
| Fine grid, no denoiser | 26.1 ms |
| Fine grid, neither | 17.5 ms |

The fine near-field rays cost about 9 ms. The shadow rays cost about 8.5 ms, since they run all the way to the bulb on the fine grid. The denoiser costs about 4.5 ms, now that it filters the direct light too.


## A faster fine-grid far path (Dec 16)

The fine-grid far path took 30.7 ms a frame at 1080p. The aim was 12 to 15 ms, without losing the fine shadows. A frame now takes 11.8 ms once the scene has been still for a moment, and 16.1 ms on a frame where a piece has just moved.

### What changed, step by step

Each step was timed at 1080p on an idle GPU, as the median of 20 frames. "Idle frame" means a still scene whose history has filled, which is what `--bench` now times after 64 warm-up frames.

| Step | Frame |
|---|---|
| Before, 16 rays and 4 shadow rays, 4 denoiser passes | 30.5 ms |
| A coarse skip level in the fine walk | 27.6 ms |
| A history over frames, at 4 rays and 2 shadow rays a frame | 18.5 ms |
| 2 denoiser passes instead of 4 | 16.3 ms |
| Pixels with a full history trace on 1 frame in 4 | 11.8 ms |
| A frame with no history to reuse, such as during a drag | 16.1 ms |

Of the idle 11.8 ms, about 7.2 ms is the frame without any tracing: the G-buffer, the decoder and the shading.

**The coarse skip level.** `fineHit` now checks two masks: blocks of 16 fine voxels, then blocks of 4. A ray crosses an empty block of 16 in one step. This pays mostly on the shadow rays, which cross the room's open air to reach the bulb. The picture is unchanged, pixel for pixel.

**The history.** `traceNear` keeps a running average of the traced parts over 16 frames: the near hits' emission, V and the small lights' light. Each frame draws fresh random rays, since the seed now changes every frame. A pixel finds where its point was in the last frame through the last camera. It keeps that history only if the point stored there is the same one, within about two pixels. So the camera can orbit without losing the history, and a newly seen surface starts over from its own frame's rays. The average is taken before the denoiser, so the denoising does not pile up over frames. The denoiser's V variance counts the frames a pixel has averaged.

When any piece moves, the whole history is dropped. The piece's shadows from the bulb can fall anywhere in the room, so there is no simple region to reset. That keeps the shadows exactly in step with a drag, at the cost of a noisier picture while dragging.

**The skipped frames.** Once a pixel has 16 frames of history, it traces only on 1 frame in 4 and carries its history forward on the others. Whole 8 × 8 tiles take turns, so all the threads of a SIMD group skip together. A per-pixel pattern would save nothing, since a SIMD group waits for its slowest thread.

**The denoiser.** With the history, 2 passes at steps of 1 and 2 pixels look the same as 4 passes. `--denoise-passes` sets the count, with at least 2.

### How close the pictures are

Rel L1 of 960 × 720 snapshots. The "256-ray" image is the old single frame at 256 rays and 64 shadow rays, as a stand-in for the converged truth.

| Picture | Against the old `living_room_far_fine.png` | Against the 256-ray image |
|---|---|---|
| Old frame, `living_room_far_fine.png` | 0 | 0.0058 |
| New, after 32 frames, `living_room_far_fast.png` | 0.0065 | 0.0032 |
| New, one frame from scratch, as during a drag | | 0.0135 |
| New, 32 frames, then the camera turned by 0.05 rad | | 0.0048 |

The new still frame is closer to the 256-ray image than the old one was. Its difference from the old frame is mostly the old frame's own noise. A frame from scratch is grainier than the old frame, on the rug and the sofa, but its shadows are in the right place. With the table moved (`--move 1,-6,4`), the converged frame is at 0.0031 from the moved 256-ray image, and the drag frame at 0.0141.

`export.py check` with model_far still gives rel L1 0.0006 and brightness 0.9999. The dump modes trace one fixed frame without the history, so that each of the check's dumps gets the same rays.

### Controls

- The t key and `--no-accumulate` turn the history off.
- `--frames N` sets how many frames `--snapshot` draws before it keeps one. The default is 32. With 1, it shows a frame from scratch, as during a drag.
- `--rays` and `--direct-rays` are now per frame, 4 and 2 by default. `--no-accumulate --rays 16 --direct-rays 4 --denoise-passes 4` draws the old frame.

### Not done

- The half-resolution tracing with an edge-aware upsample. After the history and the skipped frames it would save at most about 1 ms on an idle frame.
- A frame during a drag traces every pixel at 4 rays and 2 shadow rays, so it is grainier than the old 16-ray frame. Tracing more rays on pixels with no history would fix the look, at about 30 ms for those frames.
- The near hits' emission is still not denoised. Its speckle on the window sill shows in all the pictures, old and new.

## Smooth dragging (Dec 17)

A dragged piece used to snap to whole voxels. It now follows the mouse smoothly, and so does its lighting, as closely as each grid allows.

- **The mesh** draws exactly where the mouse puts it. The renderer keeps each piece's place off its box's whole voxels in `offsets`.
- **The fine grid** is stamped at the nearest fine voxel, an eighth of a voxel. So the near-field rays and the shadow rays move in steps too small to see.
- **The room's 64³ grid** keeps the box at the nearest whole voxel, since the encoder and the model read whole voxels. It still changes, and runs the encoder, only when the box crosses into a new voxel.

During a drag the fine grid restamps, and the history starts over, on most frames. `stampFine` now settles an unmoved piece from the voxel's own owner bits and loops only over moved pieces. That took the restamp from about 1.5 ms to about 1 ms.

`--bench` now also times a smooth drag, with a box moving a tenth of a voxel each frame. At 1080p on an idle GPU:

| Frame | Time |
|---|---|
| Still scene, full history | 11.8 ms |
| Smooth drag, no scene change | 17.1 ms GPU |
| Drag frame that crosses into a new voxel, while the encoder runs | 21.7 ms wall |

`--move` now takes parts of a voxel, as in `--move 1,-5.5,4.375`. Whole-voxel moves give the same pictures as before, pixel for pixel.

## A clean drag (Dec 17)

The user found two problems while dragging a piece in the live app, after the smooth drag. The shading around the moved piece looked voxel-shaped, and the drag showed raw noise.

### The voxel shapes came from the snap, not the rays

The fine tracing of a moved piece was fine: V follows the moved table's fine shape. The boxes came from the decoder's point. `snapToFace` moves a mesh point along its normal through solid 64³ voxels, onto the first open face. A floor point beside a table leg climbed through the leg's coarse voxels and read the model at the table's height. A coarse leg voxel is wider than the leg, and with a sub-voxel offset it no longer sits under its mesh. So the leg's voxel showed as a bright box on the floor. The same happened beside the lamp's end table.

Now only the voxels of the point's own piece count as solid for the snap, or the base's voxels for a mesh that is no piece. The 64³ emission grid's w already held each voxel's piece, and the G-buffer's normal holds the mesh's piece. `export.py`'s `snap` does the same, from the piece in the normals dump and the owner in the scene dump. `Scene.voxelize` now writes that owner too, as the GPU stamp does. `export.py check` is back to rel L1 0.0006 and brightness 0.9999. A small patch remains where the floor's face lies under a piece's own coarse voxel, which training never saw.

### The noise came from dropping the history

Every moved frame dropped the whole history, so a drag showed single frames at 4 rays and 2 shadow rays. Now a moved piece drops the history only at points it may have changed:

- points within 4 voxels of the space the piece moved through, which the near-field rays reach, and
- points whose shadow ray to the small lights' center crosses that space, grown by the lights' radius.

Those points trace 4 times the rays, which count as 4 frames in the history and in the denoiser's variance. The rest of the screen keeps its history, and its skipped frames.

### Checks

`--drag i,dx,dz,frames` runs a real drag offscreen, through the same `Renderer.move` the mouse uses, at 120 frames a second, with the scene changes running behind the frames as in the app. `--drag 1,-6,4,60` slides the table 6 voxels left and 4 forward.

- `out/demo/living_room_drag_before.png`: halfway through the drag, before this change. It is grainy, with bright boxes at the table's leg and the end table.
- `out/demo/living_room_drag_after.png`: the same frame now. It is clean.
- `out/demo/living_room_drag_zoom.png`: the table in both, enlarged.

The last frame of the drag is now at rel L1 0.0027 from the same view once the history has filled again, against 0.0136 before.

At 1080p on an idle GPU, a frame of the smooth drag in `--bench` takes 18.3 ms, against 17.1 ms before. The still frame stays at 11.9 ms. The drag's cost depends on how much of the screen the moved piece and its shadow path cover.

## Sunlight through the windows (Dec 17)

The user wanted a hot, sharp, window-shaped patch of sun on the floor, with the rest of the room in soft light. It works in two parts: the direct sun, traced in the app, and its bounce, fed to the encoder as emission. No retraining.

### The direct sun

The sun is a direction and a power. `--sun az,el,power` sets them, with the azimuth from +x toward +z and the elevation in degrees. The power is the irradiance on a surface facing the sun, in multiples of π times the room's brightest emission, so 1 equals a whole hemisphere of the brightest sky. The default is `160,35,3`. It throws a patch through the window in the x = 15 wall onto the floor and the rug in front of it. `--no-sun` and the s key turn it off. It works for a far-field model with the fine grid only.

At each mesh pixel, `traceNear` casts one ray toward the sun on the fine grid, from 1.5 fine voxels out along the normal, as the other rays start. The ray reaches the sun if it leaves the grid, or if it hits the sky: an emitting fine voxel that is not a small light. The sky panel sits right behind the windows. The pixel's cosine goes to its own texture, and the decoder adds cosine × the sun's irradiance to the small lights' light when it composes the far model's parts.

The sun ray stays out of the history and the denoiser. It has no noise, being one ray along a fixed direction, so the patch's edge stays as sharp as the fine grid. It is traced on every frame, so a dragged piece's sun shadow keeps up exactly.

### The bounce

On each scene change, `sunBounce` gives each solid 64³ voxel the sun's light it reflects, as emission. Each of its faces that borders air and faces the sun casts 16 sun rays, from a 4 × 4 grid of points on the face. The voxel's radiance is albedo / π times the sun's irradiance, averaged over its open faces. Each face counts with its cosine and the share of its rays that reached the sun. A voxel that already emits gets none. The scene change stamps its own copy of the fine grid for this, since it runs on its own queue and can't read the frame's grid while a frame may be stamping it.

The emission goes into the encoder's input, so the far model's fields carry the bounce. It also goes to the near-field rays, which add the hit voxel's bounce to its own emission. It does not go into the room's emission grid, so the small-light search never sees it.

There is no double count on the patch by construction. Its points sit on the face of their own voxel, and that voxel lies behind them, so neither the near-field rays nor the model's hemisphere includes it. On the patch, the model's bounce is 2% of the irradiance there.

The bounce follows a moved piece on whole-voxel steps, with the encoder, about 2 ms more per scene change.

### Does the encoder respond in proportion?

I dumped the irradiance with the bounce at 0, 0.5 and 1 times (`--bounce-gain`), and took out the traced near part, which is exactly linear.

- The model's bounce over the whole picture: 1 times gives 1.92 times the 0.5 times result, against 2 for a linear response.
- Per pixel, over the half of the pixels with the most bounce: median 1.87, 10th percentile 1.64, 90th percentile 2.20.

So the response is close to proportional, slightly under. The bounce emission is about 0.86 times the room's brightest emission, inside the range training saw, since the floor's albedo and the sun's cosine bring the power down.

### What looks wrong

The model puts a glow on the floor around the patch. Within 20 pixels of the patch, its bounce doubles the irradiance (+103%), against +66% in the rest of the room. Floor points beside the patch shouldn't get much from an emitter in their own plane. So this is the model smearing the patch's emission sideways, not light that is really there. `out/demo/living_room_sun_bounce_parts.png` shows it: the traced near part on the left, the model's part on the right. Without a brute-force render I can't say how far off it is.

### Pictures

- `out/demo/living_room_sun_off.png`: no sun.
- `out/demo/living_room_sun_direct.png`: the direct sun only (`--bounce-gain 0`).
- `out/demo/living_room_sun_bounce.png`: the direct sun and its bounce.

### Cost and checks

At 1080p on an idle GPU:

| Frame | Sun off | Sun on |
|---|---|---|
| Still | 12.0 ms | 14.1 ms |
| Smooth drag | 18.3 ms | 20.6 ms |
| During a scene change | 22.6 ms wall | 24.0 ms wall |

The sun ray costs about 2.2 ms a frame, since it runs at every pixel on every frame. Keeping it in the history would save most of that.

`export.py check` gives rel L1 0.0006 with the sun off, and 0.0001 with the direct sun but no bounce. With the bounce it can't be checked this way: the check's encoder runs from the scene dump, which has no sun emission.

## A soft sun (Dec 17)

The user wanted the patch softer, as sun through a window looks. The sun now has an angular size. `--sun-size` sets the cone's full angle in degrees, 4 by default. `--sun-size 0` gives the sharp sun back, and its picture matches the sharp sun's exactly.

### How it works

Each frame, each pixel casts its sun ray toward a random point of the sun's disk, uniform over the cone. A point that sees part of the disk ends up partly lit, so the penumbra widens with the distance from what casts it. A contact shadow stays crisp, while the patch's far edge, cast by the window's top about 30 voxels away, gets a penumbra of about 2 voxels. A window bar thinner than its penumbra fades out of the patch, as under a real sun.

The ray is noisy now, so it moved back into the small lights' light. It shares their history, their skipped frames and their denoising. Its variance for the denoiser is that of the share of rays that got through, with half a ray each way, as for V. A sun of no size has no noise, so its variance is 0, and the denoiser keeps the sharp edge exact. A fresh point traces 4 sun rays, or 1 for a sun of no size, where more would add nothing. A moved piece now also resets the points whose ray toward the sun crosses the space it moved through, since its sun shadow can fall anywhere along that ray. The separate sun texture is gone.

`sunBounce` gives each of its 16 rays per face its own direction over the disk, so the glowing voxels' share of sun matches the soft patch.

### Checks

`out/demo/living_room_sun_size4_penumbra.png` shows the patch's edge with the denoiser off, after 64 frames (left), and on (right). The edge is as wide on both, so the softness is the cone's. The denoiser only takes out the grain.

`export.py check` with the direct sun and no bounce: rel L1 0.0001, brightness 1.0000.

### Pictures

- `out/demo/living_room_sun_size0.png`: the sharp sun, `--sun-size 0`.
- `out/demo/living_room_sun_size4.png`: the 4° sun, a still frame.
- `out/demo/living_room_sun_size4_drag.png`: the 4° sun, halfway through a drag of the table through the patch.

### Cost at 1080p, idle GPU

| Frame | No sun | Sun of no size | 4° sun |
|---|---|---|---|
| Still | 11.9 ms | 13.2 ms | 13.5 ms |
| Smooth drag | 18.3 ms | 20.0 ms | 21.0 ms |

A still frame with the sun is now cheaper than the sharp sun's 14.1 ms before. Its ray now skips frames with the rest of the history.

## A shadow-mapped sun (Dec 17)

The user found the random sun rays bad looking: the patch's edge shimmered from frame to frame. Fixed ray directions, the same on every frame, held still but showed each ray's copy of the window's blocky fine-voxel edge as a step, even at 24 rays, and cost up to 6 ms more. The user asked for a shadow map with blurring instead.

### How it works

The sun's shadow now comes from a shadow map of the meshes, not from rays through the fine grid. The map is 2048 texels square, an orthographic view along the sun's direction over the sphere that holds the room, about 0.05 voxels a texel. It holds every mesh but the emitting ones, like the sky panel behind the windows, and it keeps the walls that the camera cuts away, since they still block the sun. It is drawn again only when a piece or the sun moves.

`traceNear` reads it with percentage closer soft shadowing. A first search finds the blockers' average depth near the point. That depth gives the penumbra's width, from the sun's angular size, so a contact shadow stays crisp and the far edge of the patch softens. The map is then filtered over that width with 64 taps on a spiral, each a bilinear depth comparison.

The taps are fixed in time, so the sun has no noise from frame to frame. With the same taps at every pixel, though, a wide penumbra showed each tap's copy of the edge as a step. So each pixel turns its taps by its own fixed angle, from interleaved gradient noise. The steps become a fine grain that holds still. The sun's variance, that of a share over 64 taps, lets the denoiser smooth that grain in the penumbra while it keeps the lit and shadowed sides sharp.

Only points inside the room get the sun. The ground outside the walls was lit too, which the user didn't want.

The network's input is unchanged. `sunBounce` still lights the room's voxels by tracing the sun through the fine grid, now with 8 fixed directions over the disk. The encoder smooths that bounce anyway.

### Checks

Frames 32 and 33 differ by rel L1 0.0002. `export.py check` gives rel L1 0.0006 without the sun and 0.0000 with the direct sun and no bounce.

`out/demo/living_room_sun_shadowmap.png` is the 4° sun from the shadow map.

### Cost at 1080p, idle GPU

| Frame | Random rays | 8 fixed rays | 24 fixed rays | Shadow map |
|---|---|---|---|---|
| Still | 13.5 ms | 15.2 ms | 17.8 ms | 12.2 ms |
| Smooth drag | 21.0 ms | 23.0 ms | 27.8 ms | 19.2 ms |

The shadow map is cheaper than any of the rays. A drag redraws it on every frame, which the drag's time includes.

## Clean seams (Dec 17)

The user saw dotted squares along the coffee table's frame. They came from the near-field rays, which still walk the fine grid. Where the frame meets the stone top, a ray's start, 1.5 fine voxels out along the normal, can land inside the other part of the same piece. Such a ray hit at once, so those pixels went dark in a dotted line along the fine voxels' staircase.

`fineHit` now lets a ray that starts inside solid fine voxels pass through up to 3 of them, and counts only what it hits after open air. A ray still in solid after 3 is deep inside, like the ground outside the room, and stops there as before. Letting those through as well cost 2.5 ms on a still frame and 10 ms during a drag, because their rays then crossed the ground and the walls.

The shadow rays to the small lights and `sunBounce`'s rays go through `fineHit` too, so they get the same fix.

### Checks

The near-field share that got out changes by more than 0.3 on 1897 pixels, along seams and the edges where pieces meet the floor and walls. The frame changes by rel L1 0.0020 overall. `export.py check` gives rel L1 0.0006 without the sun and 0.0001 with the direct sun. A still frame takes 12.2 ms and a drag 19.6 ms, as before.

`out/demo/living_room_seams.png` is the room after the fix.

## No squares at the table's legs (Dec 17)

The user saw bright squares on the rug around the coffee table's legs. Each was the size of a leg's 64³ voxel.

A piece's box replaces the base voxels it covers, so the floor voxel under a leg belongs to the table. `snapToFace` drops a point onto the voxels of its own piece, and a rug point, which belongs to the base, found no floor of its own under the leg. It dropped a whole voxel, onto the face below the missing floor voxel, and the model read its fields a voxel too low.

The point now drops onto no face more than a voxel below its mesh. The rug sits 0.08 voxels above the floor's face, so it keeps that face. `export.py`'s `snap` does the same.

### Dead ends

- Moving a covered point sideways, onto a neighbor's open face: no change, since the point had already dropped below.
- Counting a piece's voxel as no cover in `sunBounce`: only a little fainter.
- Thinning the pieces' voxels in the encoder's input by how full their fine voxels are: fainter, but it brightened and flattened the whole room by 6.5%. With the pieces taken out of the input altogether, the squares still showed.

These pointed at the sun's bounce, because the squares vanish with `--bounce-gain 0`. The bounce only made the fields differ more between the two faces.

### Checks

Frames change by rel L1 0.0001 overall, on 2110 pixels. `export.py check` gives rel L1 0.0006 without the sun and 0.0001 with the direct sun. `out/demo/living_room_leg_squares.png` is the room after the fix.

## Tables and sun rooms for the next far-field run (Dec 17)

Marketing's check found the teacher's F field carries the soft shadow under the living room's coffee table, at depth 0.57, while the far model's doesn't, at 0.87. The procedural rooms rarely had a low, wide piece over the floor. The app also feeds the sun's bounce to the encoder as glowing sunlit voxels, which the network never trained on, and the glow around the sun patch is likely that leak. So the training rooms get tables and suns. Nothing was trained.

### Tables

`procgen.tables` stands 1 to 3 low, wide pieces on the floor of a wide or chairs room, each clear of everything by a voxel. A coffee table is a top on 4 legs. A low shelf is a top and a middle board on 2 side panels. A bench is a top on 2 side panels. The floor under each is partly open and partly shaded. Heights run from 3 to 8 voxels at 64³, footprints from 4 to 12 by 3 to 7 voxels, and each piece gets a random albedo, strongly colored a third of the time. `train_decoder.py --tables 0.5` gives half the wide and chairs rooms tables.

### Sun rooms

`procgen.sun` gives a room with a window a directional sun through it. It comes in through the window's wall from 20 to 55° up and up to 50° to either side. Its color runs from the app's warm sun toward white, and its size is the app's 4°. Its power is 1.5 to 4.5 times π times the room's brightest emission, around the app's default of 3, in the app's own units (`sunUniforms`). `--sun-rooms 0.3` gives a sun to 30% of the rooms with a window.

How the teacher counts the sun, once each:

- **Direct.** `reference.sun_light` adds the sun to the direct term, by cone shadow rays toward the sun's disk. A ray reaches the sun if it leaves the grid or hits sky: an emitting voxel that is no small light, like a window's panel. That is the app's `sunVisible` rule. The near field's `direct` part then holds the small lights and the sun, as the app's direct term does.
- **Bounce.** `teacher_grid` passes the sun to `light_grid`'s `direct` hook, as it passes the small lights. So the teacher's one bounce includes the sunlit voxels: albedo/π times the sun's irradiance, averaged over each voxel's exposed faces, which is the app's `sunBounce`. That glow then reaches F through the merged level 0, and B through the near-field hits' bounce.
- **Encoder input.** The encoder reads the scene's emission plus that same glow (`encoder_input`), the teacher's bounce of the sun alone (`sun_trace`). It stays out of the small-light set, as in the app.

`LightRoom` traces the sun as one more light, at its own color and unit power, with the full room's sky. `lit` scales it to its power times π times the recolored room's brightest emission, so recoloring keeps the sun's share. Each light's trace runs with the other lights off, so the sky comes as its own mask, and the windows' panels still let the sun through. The symmetries turn the glow with the grids and mirror the sun's direction. The target needs neither, since it carries over as before.

### The loss scale with the sun

Each room's light scale normalizes its encoder input and its decoder output, and it sets the floor of the relative L2 loss. It used to be the brightest emission alone. A sun room's targets then came out about 7 times the other rooms', which would weigh them about 50 times in L2. `room_scale` now adds the sun's irradiance in its brightest channel. Rooms without a sun keep the old scale, so their evaluation stays comparable to earlier runs.

The mean target over the scale, from 16,384 points in each of 6 sun rooms and 6 rooms without a sun, all 64³ chairs rooms with tables:

| Rooms | Before | After |
|---|---|---|
| No sun | 0.026 (rooms 0.011 to 0.034) | unchanged |
| Sun | 0.195 (rooms 0.071 to 0.378) | 0.018 (rooms 0.006 to 0.038) |

Adding the glow to the brightest emission instead gave 0.118, still too bright. Adding the sun's irradiance over π gave 0.047.

**The app has to follow, once a model trains on this.** The teacher's B already holds the sun's bounce, so the app must stop adding `sunEmission` to its near-field hits, or it counts the glow twice. The encoder's input keeps it. The app must also pass `room_scale`'s scale to the model while the sun is on: the brightest emission plus the sun's irradiance in its brightest channel. The app's `sunBounce` traces the 512³ fine grid from 16 points per face, while the teacher traces the 64³ grid from each face's center. They agree up to that.

### Checks

On a 64³ chairs room with a sun at power 2.85:

- `LightRoom` at procgen's own colors gives the same target and glow as `Room`.
- The split teacher's total matches the cascade-only teacher's: 1.000.
- The sun makes the room 4.5 times brighter on average. The glow lights 2,264 voxels, up to 21.3, against the room's brightest emission of 14.8.

With `--chairs 0.5 --tables 0.5 --sun-rooms 0.3`, 43% of rooms have tables and 7% a sun, since only chairs rooms have windows. The run uses `--sun-rooms 0.6` instead, for about 14% sun rooms. A sun room's target takes 57 ms instead of 3 ms at 32,768 points and 36 rays, because the sun's shadow rays run in plain PyTorch. At 14% sun rooms that adds about 8 ms to an average step, against the `_far` run's 163 ms, so about 5% slower. Tables cost nothing.

`out/decoder/chairs_tables_sun_contact_sheet.png` shows 16 chairs rooms with tables and suns. `out/decoder/sun_room_teacher.png` is the teacher's picture of a sun room.

### The proposed run

```
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --tables 0.5 --sun-rooms 0.6 --symmetries 4 --points 32768 --steps 40000 --target far --tag _far_sun
```

## The sun-room run: results (Dec 18)

The run used the proposed command above, at commit b4d093e. The checkpoint is `out/decoder/model_far_sun.pt`, and the log is `out/decoder/log_far_sun.txt`.

### Summary

- **Sun rooms are learned.** On the 4 held-out sun rooms, `_far_sun` scores 0.148 with brightness 0.99. `_far` scores 0.229 there, and perchannel2 fails at 0.806 with brightness 0.44.
- **The earlier tiers got a little worse.** Held-out seeds went from 0.165 to 0.186, and the held-out combination from 0.145 to 0.158. The held-out chairs held steady, at 0.201 against 0.202.
- **The never-trained rooms got much darker.** Cornell's brightness fell from 1.30 to 0.47, and the hero room's from 0.98 to 0.70. The hero room's error went from 0.212 to 0.366. Cornell's error went down a little, from 0.629 to 0.590, but only because it is now too dark instead of too bright.
- **The coffee table's shadow is unchanged from `_far`.** Under the table, the rug gets 57% of the open rug's light, where the teacher gives 52%. Perchannel2 makes it 32%, which is far too deep.
- **Color stays exact.** The red-blue swap probe gives 0.0000 on every tier without a sun.

### Training

- 40,000 steps in 7,357 s, at 184 ms per step. About 37% of the time went to making targets. That is 13% slower than `_far`'s 163 ms, against the expected 5%.
- **The GPU was idle for the whole run.** The monitor saw no FromThinAir job, no demo, and no `demo/export.py` check. The step time stayed between 161 and 247 ms. The slowest readings were the first ones.
- The run's own checks drew their held-out rooms with tables and sun, as training did. So those checks, and the run's final evaluation in the log, are not comparable with `_far`'s. The table below is.

| Step | Held-out seeds, with tables and sun | Held-out combination | Never trained |
|---|---|---|---|
| 10,000 | 0.234 / 0.98 | 0.367 / 1.12 | 0.504 / 0.68 |
| 20,000 | 0.192 / 0.97 | 0.243 / 0.93 | 0.446 / 0.77 |
| 30,000 | 0.202 / 1.06 | 0.238 / 1.05 | 0.425 / 0.68 |
| 40,000 | 0.167 / 1.00 | 0.215 / 0.99 | 0.441 / 0.62 |

The never-trained tier stayed dark through the whole run, between 0.54 and 0.77 brightness after step 10,000. `_far`'s stayed near 1.0. So the darkness is not a late drift. It came with the new rooms from the start.

### Three models on the same rooms

These are the same tiers as in the first far-field run's table, with no tables and no sun, against 256-ray targets from the direct-light teacher. Far models are scored by their composed light. The raw output is in `out/decoder/eval_far_sun_vs_others.txt`.

| Rooms | Model | Rel L1 | Brightness | Chroma (target) | Swap: against true swap | Swap: scale |
|---|---|---|---|---|---|---|
| Held-out seeds (32) | far_sun | 0.186 | 0.964 | 0.407 (0.443) | 0.0000 | 0.198 |
| | far | **0.165** | 0.993 | 0.378 | 0.0000 | 0.189 |
| | perchannel2 | 0.194 | 1.024 | 0.380 | 0.0000 | 0.192 |
| Held-out combination (16) | far_sun | 0.158 | 1.002 | 0.279 (0.310) | 0.0000 | 0.152 |
| | far | **0.145** | 0.996 | 0.273 | 0.0000 | 0.148 |
| | perchannel2 | 0.193 | 1.022 | 0.278 | 0.0000 | 0.147 |
| Held-out chairs (8) | far_sun | **0.201** | 0.981 | 0.337 (0.394) | 0.0000 | 0.151 |
| | far | 0.202 | 1.053 | 0.304 | 0.0000 | 0.148 |
| | perchannel2 | 0.270 | 1.054 | 0.308 | 0.0000 | 0.150 |
| Never trained (2) | far_sun | 0.442 | 0.621 | 0.324 (0.381) | 0.0000 | 0.285 |
| | far | 0.351 | 1.085 | 0.273 | 0.0000 | 0.227 |
| | perchannel2 | **0.328** | 0.986 | 0.259 | 0.0000 | 0.189 |
| Cornell | far_sun | 0.590 | 0.474 | 0.358 (0.463) | 0.0000 | 0.311 |
| | far | 0.629 | 1.296 | 0.306 | 0.0000 | 0.216 |
| | perchannel2 | **0.374** | 0.958 | 0.307 | 0.0000 | 0.247 |
| Hero room | far_sun | 0.366 | 0.697 | 0.288 (0.300) | 0.0000 | 0.277 |
| | far | **0.212** | 0.983 | 0.239 | 0.0000 | 0.236 |
| | perchannel2 | 0.304 | 0.995 | 0.212 | 0.0000 | 0.164 |
| Living room | far_sun | 0.661 | 1.366 | 0.326 (0.362) | 0.0000 | 0.243 |
| | far | **0.613** | 1.445 | 0.336 | 0.0000 | 0.262 |
| | perchannel2 | 0.953 | 1.619 | 0.374 | 0.0000 | 0.228 |

`_far_sun`'s chroma is the closest to the target on every tier. The living room's picture score improved more than its voxel-face score: 0.427 with brightness 0.92, against `_far`'s 0.493 and 1.31.

### Held-out rooms with tables and sun

These are seeds 224–255, drawn with tables 0.5 and sun 0.6 as in training, without the held-out combination's rooms. Only 4 of the 32 have a sun, so the sun row rests on few rooms. The swap probe is left out here. It swaps the scene's emission, albedo and sigma, but not a sun's color or its glow input, so it does not test a sun room correctly. That is also why the run's own evaluation shows a swap of 0.0150 on its held-out tier.

| Rooms | far_sun | far | perchannel2 |
|---|---|---|---|
| Sun rooms (4) | **0.148** / 0.99 | 0.229 / 1.11 | 0.806 / 0.44 |
| Others, some with tables (28) | 0.189 / 0.96 | **0.165** / 0.99 | 0.200 / 1.03 |

### The coffee table's shadow

This measures how dark the rug is under the living room's coffee table, against the open rug. The output is in `out/decoder/shadow_depth_coffee_table.txt`, from `shadow_depth.py` in the trainer's scratchpad.

Marketing's check script was not available to me. Its mask, x 27–38 and z 33–38, does not line up with the table in `living_room_64.npz`. In that grid, the rug lies at y = 2, and the table covers the rug at about x 26–38, z 30–36. So the masks come from the npz itself:

- **Under the table:** rug cells inside x 26–38, z 30–36 with something solid in the 13 voxels above them. That is 71 cells.
- **Open rug:** rug cells with nothing solid in the 13 voxels above them. That is 163 cells.

Each cell gets 16 random points on the rug's top face. The number is the mean irradiance under the table over the mean on the open rug.

| Source | Under the table | Open rug | Ratio |
|---|---|---|---|
| teacher, 256 rays | 0.123 | 0.238 | **0.518** |
| far_sun, traced with 256 rays | 0.114 | 0.198 | 0.574 |
| far_sun, traced with 16 rays | 0.114 | 0.198 | 0.574 |
| far, traced with 256 rays | 0.143 | 0.248 | 0.577 |
| perchannel2 | 0.089 | 0.277 | 0.322 |

- Both far models make the shadow about 10% too shallow. The traced V carries it, so the sun rooms didn't change it.
- `_far_sun` is darker than the teacher in both places: the open rug by 17%, and the area under the table by 8%. `_far` is close in both.
- Perchannel2 gets the shadow badly wrong. It makes the open rug 16% too bright and the area under the table 28% too dark.
- 16 traced rays give the same ratio as 256. Averaged over a few hundred points, the ray noise cancels out. Per pixel it doesn't, which is why the app needs its denoiser.

### Pictures

| Picture | Decoder picture rel L1 | Decoder brightness |
|---|---|---|
| `out/decoder/living_room_far_sun.png` | 0.427 | 0.916 |
| `out/decoder/cornell_far_sun.png` | 0.560 | 0.538 |
| `out/decoder/room64_far_sun.png` | 0.489 | 0.882 |
| `out/decoder/s224_far_sun.png` | 0.168 | 1.164 |
| `out/decoder/s225_far_sun.png` | 0.139 | 1.103 |
| `out/decoder/s1000003_far_sun.png` | 0.254 | 1.102 |

The s224 and s225 pictures come from the run's own evaluation, whose rooms were drawn with tables and sun. So they may differ from the earlier runs' pictures of the same seeds.

- **The living room is the best one yet.** The rug and the floor are now close to the cascade, and the overall level is right. The right edge, near the armchair and the plant, is too dark.
- **Cornell is dark all over.** The floor, the ceiling and the back wall are all too dark, and the walls' color is right. The error is largest around the ceiling light.
- **The hero room is darker in its shadowed parts.** The floor between the pillars and the far wall come out too dark.

### What this suggests

The sun rooms did what they were for. The model now handles sunlit rooms, and the living room's picture improved.

The cost is the never-trained rooms, which lost 30–50% of their brightness. Both are lit by one ceiling panel, with no sun. One possible cause is the new loss scale. Sun rooms are scaled by their sun, so their indoor lighting counts for less in the loss. That could teach the model to expect less bounce light per unit of emission. That is a guess and has not been tested.

The coffee table's shadow is the same in both far models, about 10% shallower than the teacher's.

## The app runs the sun-room model (Dec 18)

`out/demo/weights_far_sun` is `model_far_sun.pt`, exported as `weights_far` was. `weights_far` is unchanged. The export now writes `"sun": true` into the weights' JSON for a model trained with `--sun-rooms`, and the app reads it as `Weights.sun`. Files without it are false, so `weights_far` runs exactly as before.

For a sun-trained model the app changes two things:

- **Scale.** While the sun shines, `Renderer.modelScale` adds the sun's irradiance in its brightest channel to the brightest emission, as `room_scale` does in training. The encoder's input, the sun's glow in that input, and the decoder's output all use it. The sun's own uniforms stay on the emission's scale. So does the exposure: the frame divides the sun's share back out, so the picture's level doesn't jump when the sun is toggled. With the sun off, the scale is the brightest emission, as before. For the living room it is 125.1 with the sun on, which is 12 × (1 + 3π), and 12 with it off.
- **No double count.** A new uniform, `sunHits`, is 0 for a sun-trained model. `fineEmission` then leaves `sunEmission` out of the near-field hits, because the model's B already holds the sun's bounce. The encoder still reads the glow.

`export.py check` takes `--scale` for the sun-on case, and `--dump-scene` prints the scale to pass.

### Checks

The app against the PyTorch decoder, on the living room:

| Weights | Sun | Rel L1 | Brightness |
|---|---|---|---|
| far_sun | on, `--bounce-gain 0` | 0.0001 | 1.0000 |
| far_sun | off | 0.0010 | 0.9993 |
| far | on, `--bounce-gain 0` | 0.0001 | 1.0000 |
| far | off | 0.0006 | 0.9999 |

The trainer's 0.427 and 0.92 are a picture score on `living_room_64.npz` without a sun. The app can't reproduce that number: its room is voxelized from the meshes, and its picture has no cascade counterpart. So instead, the split teacher was built on the app's own dumped room, with the app's sun when on, and compared at 65,536 of the app's pixels snapped onto their faces:

| Weights | Sun | Rel L1 | Brightness |
|---|---|---|---|
| far_sun | on | 1.473 | 2.26 |
| far_sun | off | 1.338 | 1.80 |
| far | on | 1.536 | 2.35 |
| far | off | 0.872 | 1.42 |

- Without the sun, `_far` is 1.42 times the teacher here, close to the trainer's voxel-face score for the living room (1.45). `_far_sun` is 1.80 on this room, against the trainer's 1.37 on the npz.
- With the sun, most of the gap is the direct sun, not the model. The app's shadow map lights 7.1% of the pixels, and the teacher's 64³ shadow rays only 3.1%, nearly all inside the app's patch. The app's direct term averages 2.91 there, the teacher's 1.17. The coarse window lets less sun through than the mesh shadow map does.

`out/demo/living_room_far_vs_far_sun.png` shows both models with the sun on, `_far` on the left. `_far_sun` is dimmer away from the sun patch. It also puts a reddish glow on the right-hand wall and on the ground outside the room's corner.

Frame times at 1080p are the same for both: 12.21 ms on a still frame and 19.55 ms during a smooth drag for `_far_sun`, against 12.24 ms and 19.56 ms for `_far`.

## Cornell's split: which field lost the light (Dec 18)

`_far_sun` lights Cornell at 0.47 brightness, against `_far`'s 1.30. Cornell's ceiling panel is too big for `small_lights`, so none of its light is traced as direct light. Its light on the floor has to come through F. This section checks which field lost it. Inference only, no training.

### How it was measured

For the teacher, V F is the near field's `far` part and (1 − V) B is its `bounce` part, from 256 rays. For each model, F and B come from the decoder, and V is traced with its own 256 rays, as `predict` does.

- **Picture:** `out/decoder/cornell_far_split_fields.png`. The top row is V F, and the bottom row is (1 − V) B. The columns are the teacher, `_far` and `_far_sun`. All six tiles share one exposure, set by the teacher's V F.
- **Means:** each region is the room's outermost layer of faces with that normal, with 16 points per face. The output is in `out/decoder/cornell_far_split_fields.txt`.

### Results

The model columns are ratios to the teacher's mean.

| Region | Teacher V F | Teacher (1 − V) B | V | `_far` V F | `_far` (1 − V) B | `_far_sun` V F | `_far_sun` (1 − V) B |
|---|---|---|---|---|---|---|---|
| Floor | 0.493 | 0.0037 | 0.93 | 0.27× | 1.03× | **0.05×** | 0.32× |
| Ceiling | 0.328 | 0.0027 | 0.96 | 2.49× | 4.02× | 1.06× | 1.14× |
| Back wall | 0.664 | 0.0067 | 0.94 | 1.25× | 1.59× | 0.46× | 0.38× |

### What it shows

- **F lost the light.** In the teacher, B is about 1% of F in all three regions. So B can't explain a change in brightness, however wrong it is. The loss is in V F.
- **The floor is where it went.** `_far_sun` gives the floor 5% of the teacher's V F. The floor is dark in the picture's top right tile.
- **`_far` was wrong in the same place.** It also gives the floor too little, 27% of the teacher's. It made up for that with a ceiling 2.5 times too bright and a back wall 25% too bright. Those overshoots are what made its Cornell brightness 1.30. `_far_sun` lost the overshoots and lost more of the floor.
- **The ceiling is right in `_far_sun`.** It is at 1.06× in V F, where `_far` was at 2.49×.

### Against the leading guess

The leading guess was that the sun loss scale makes indoor light count for little in sun rooms, which would show up as F being short.

The numbers fit that in part. In `_far_sun`, F is the field that's short, and it's short on the floor and the back wall.

They don't fit it all the way. The floor's F was already at 27% in `_far`, which had no sun rooms and no new loss scale. So the main fault comes before the sun change: the model doesn't carry a large ceiling panel's light down to the floor through F. Training on sun rooms made that worse. It also removed the ceiling overshoot that had been hiding the fault.

Whether the loss scale caused the extra loss, or the sun rooms themselves did, these numbers can't say. Separating the two would need a run with sun rooms on the old scale, or the new scale without sun rooms.
