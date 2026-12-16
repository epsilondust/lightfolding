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

- **Coarse rays.** The app traces on the 64³ grid, the same one training's teacher uses, not `mesh_picture`'s 512³ grid. Shadows are therefore voxel-shaped, and steps show along some wall edges. A fine grid would need fine sprites for the movable pieces.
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
