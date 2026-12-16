# The real-time demo app (Swift and Metal)

This follows "Demo app (Swift and Metal)" in `notes/step4-general-model-plan.md`. The app shows one voxel room in a macOS window. The per-pixel decoder will light it, and its lights and blockers can be moved.

## Build and run

The app is a Swift package in `demo/`. It needs no dependencies beyond the macOS SDK.

Run everything from the repo root. Export the weights once per checkpoint, then build and run:

```
uv run python demo/export.py weights out/decoder/model_wide.pt out/demo/weights
swift build -c release --package-path demo
demo/.build/release/Demo --weights out/demo/weights            # the 32^3 room, lit by the decoder
demo/.build/release/Demo --weights out/demo/weights --n 64     # the same room at 64^3
```

Without `--weights`, the room is drawn with flat albedo. Other flags render offscreen and exit:

- `--snapshot out.png` renders one 960×720 frame to a PNG.
- `--bench` times a scene change and a frame at 960×720 and 1920×1080.
- `--move i,dx,dz` moves box i, as a drag would, before the snapshot or the bench.
- `--dump-scene`, `--dump-hits` and `--dump-E` write the grids, the hit points and the irradiance, for `demo/export.py check`.
- `--features prefix` uses feature volumes from PyTorch (`demo/export.py features`) instead of the app's own encoder.

The Metal shaders sit in `Shaders.swift` as a string and are compiled when the app starts. This means the package needs no resource bundle.

The target builds in Swift 5 language mode. Swift 6's strict concurrency checks reject the hand-off of GPU timings from Metal's completion handlers to the main thread, and that hand-off is safe here.

## Controls

- Drag empty space to orbit.
- Scroll to zoom.
- Shift-drag or right-drag to pan.
- Click a light or a blocker to select it. It turns red. Drag it to slide it across the floor plan, in whole voxels. The lighting updates on every step.

The top-left corner shows the frame time, the decoder pass's GPU time, and the encoder's GPU time for the last scene change.

## Milestone 1: window, orbit camera, flat voxel room (Dec 13)

- `Scene.swift` keeps the room as boxes: a 1-voxel shell, as `procgen.py` makes it, then blockers and lights. It voxelizes them into emission and albedo grids whenever the scene changes. The starter room has three blockers (one a thin plate), a warm pillar light and a cool ceiling panel. Sizes are written for 32³ and scale with n.
- Each pixel's ray walks the grid with Amanatides-Woo, as `reference.py`'s `first_hit` does.
- A ray that starts outside the room passes through solid voxels until it first reaches air. That cuts away whichever walls face the camera, so the room reads like a dollhouse from any angle. An earlier version skipped only the first voxel, which left a sawtooth of wall voxels on grazing rays.
- Shading is flat for now. Surfaces get their albedo under a fixed light direction, and emissive voxels show their normalized color.

The screenshot is at `out/demo/milestone1.png`.

## Milestone 2: the decoder in the fragment shader (Dec 13)

`demo/export.py weights` writes every tensor of `out/decoder/model_wide.pt` (level0 `one`) into one float32 file, plus a JSON file with each tensor's offset and shape.

The fragment shader runs `train_decoder.Decoder.decode` per pixel:

- **Features.** It samples the 4 levels × 16 features from 16 `rgba16Float` 3D textures, 4 features per texture. PyTorch's `grid_sample` with `align_corners=False` and border padding is exactly a texture's normalized, clamped, linear lookup at the point divided by the room size.
- **Inputs.** It appends the normal and the point's offset inside its voxel. The hit point is snapped onto its face, as training's points are, so the offset along the normal is 0.
- **MLP.** It runs 70 → 64 → 64 → 3 with ReLU, then a softplus, and multiplies by the room's largest emission.
- **Shading.** Diffuse surfaces get albedo × E / π, as in `reference.shade`. Emissive voxels show their color. The tone curve is `reference.tonemap`'s, with the exposure fixed at 0.15 of the largest emission.

**Check.** The app dumped its room. PyTorch encoded it, and the app rendered with PyTorch's features. On all 221,144 diffuse pixels of a 960×720 frame, the app's irradiance matches PyTorch's decoder with rel L1 0.0003 and brightness 1.0000. The small difference comes from the fp16 feature textures and the hardware's filtering weights. The picture is `out/demo/milestone2.png`.

## Milestone 3: the encoder on the GPU, and live editing (Dec 13)

`Encoder.swift` builds the conv net as an MPSGraph, with 3D convolutions in NCDHW and OIDHW, so PyTorch's weights go in unchanged:

- the stem
- level 0's residual blocks (1 for `one`)
- the strided downsample and 2 blocks at levels 1 to 3
- the 1×1 head at each level

A small Metal kernel then packs each level's 16 channels into its 4 textures. The CPU builds the 9-channel input (emission / scale, opacity, albedo) from the voxelized boxes.

**Check.** The same comparison, with the app's own encoder: rel L1 0.0004 and brightness 1.0002 against PyTorch's encoder and decoder.

**Editing.**

- A click casts the pixel's ray against the scene's boxes. The walls aren't boxes, so they can't be picked.
- A drag slides the picked box on the horizontal plane through the grabbed point, snapped to whole voxels and kept inside the shell.
- Every step of a drag re-voxelizes the room and reruns the encoder.

`--move 3,-14,10` moves the pillar light into the back corner offscreen. The before and after pictures are in `out/demo/milestone3_before_after.png`. The room relights: the back walls brighten and the front of the room darkens.

**Not checked by hand.** The mouse picking and dragging were not exercised in the window. I only launched the app and confirmed that it runs. The offscreen `--move` covers the same edit path from voxelizing onward.

## Milestone 4: timings (Dec 13)

These come from a release build on the M2 Max, with `--bench`. Each figure is the median of 20 runs.

| room | scene change, wall | encoder, GPU | frame 960×720, GPU | frame 1920×1080, GPU |
|---|---|---|---|---|
| 32³ | 13.7 ms | 8.0 ms | 4.0 ms | 6.7 ms |
| 64³ | 83.4 ms | 42.6 ms | 4.2 ms | 7.1 ms |

- **Frames are real time at both sizes.** A 1080p frame takes about 7 ms on the GPU, against 54 ms for the same decoder in PyTorch (`notes/decoder-training-profile.md`). Room size barely matters, since the march is short and the decoder's cost is per pixel.
- **A scene change is fine for dragging at 32³ and sluggish at 64³.** About half of the wall time is the CPU: voxelizing and building the 9-channel input. The other half is MPSGraph's conv net.
- **MPSGraph is 2 to 3× slower than PyTorch here.** PyTorch's conv net took 3.4 ms at 32³ and 14 ms at 64³ for level0 `one`. Writing the convolutions as Metal kernels, or voxelizing on the GPU, would be the next speedups.

## Faster scene changes (Dec 13)

The goal was a scene change of 20 ms or less at 64³, and a drag that feels smooth.

### Profile before the change

These are medians of 20 back-to-back scene changes, with a debug switch that ran the conv net in its own command buffer so it could be timed alone.

| part | 32³ | 64³ |
|---|---|---|
| voxelize on the CPU | 0.1 ms | 0.6 ms |
| copy grids into textures | 0.5 ms | 2.6 ms |
| build the 9-channel encoder input on the CPU | 2.8 ms | 19.9 ms |
| MPSGraph encode call, CPU | 1.8 ms | 1.3 ms |
| conv net, wall time to finish | 5.0 ms | 25.8 ms |
| `exportData` of the outputs plus packing, GPU | 7.3 ms | 41.2 ms |
| **total** | **about 19 ms** | **about 92 ms** |

The surprise was `exportData`. Copying the graph's results out of its own arrays into buffers took 41 ms at 64³, more than the conv net itself. The input loop on the CPU was the second cost. The conv net alone was about 26 ms.

### What changed

1. **The graph is compiled once into an `MPSGraphExecutable`** for each room size. It reads its input from, and writes its results into, `MTLBuffer`s the app owns. Nothing is exported or copied per scene change.
2. **The boxes are stamped on the GPU.** A `stamp` kernel paints the shell and the boxes into the albedo and emission textures, and writes the conv net's input buffer directly. The CPU now only sends the box list, a few hundred bytes. The stamp takes 0.3 ms at 64³. `Scene.voxelize` stays only for `--dump-scene`.
3. **Frames don't wait for scene changes.** The room's textures and features are double-buffered. A scene change runs on its own command queue into the back set, which is swapped to the front when it finishes. Until then, frames draw the old set. A drag only marks the scene dirty. When the running change finishes, the next one starts from the latest box positions, so stale drag positions are skipped.
4. **The conv net runs channels-last** (NDHWC, with weights transposed to DHWIO inside the graph). It is about as fast as NCDHW (25.0 against 25.6 ms), and it lets the pack kernel read each voxel's 16 features as four `float4`s.

**Tried and dropped: fp16 in the graph.** It came out no faster, at 27.6 against 25.6 ms.

**Timing.** MPSGraph spreads its work over command buffers of its own, so their GPU timestamps cover only a fraction of it. Scene changes are therefore timed from the request to the finished work, which is also what a drag feels. The readout now shows that as "scene change".

### After the change

These are medians from `--bench` on a release build. The GPU swings between runs, so compare within a row.

| | 32³ | 64³ |
|---|---|---|
| scene change, before | 13.7 ms | 83.4 ms |
| scene change, after | 4.2–4.6 ms | 22–25 ms |
| 1080p frame, alone | 8.5 ms | 11.2 ms |
| 1080p frame, while a scene change runs | 10.5 ms | 14.2 ms |

**Checks against PyTorch.** With the app's own encoder, rel L1 is 0.0004 and brightness 1.0002 at both 32³ and 64³.

### What is left

- **64³ misses the 20 ms target slightly, at 22 to 25 ms.** Nearly all of that is MPSGraph's conv net. PyTorch runs the same net in 14 ms on this GPU, so MPSGraph is about 1.8× slower. Custom Metal convolution kernels are the remaining lever, and they would be a larger piece of work.
- **The frame rate no longer drops to the encoder's rate during a drag.** Frames share the GPU with the encoder, so they slow by about a quarter while it runs. They no longer wait for it.
- **Dragging in the window has still not been tried by hand.** The bench covers the asynchronous path offscreen.

## Two fixes from trying the app at 64³ (Dec 13)

**Boxes floated above the floor at 64³.** `Scene.starter` doubled every position at 64³, but the shell stays one voxel thick. So a box written at y = 1 landed at y = 2, one voxel above the floor, and the pillar stopped short of the ceiling.

Positions now map across the interior instead: c' = 1 + (c − 1) × (n − 2) / 30, rounded and clamped to n. Voxel 1 stays on the floor, and the 32³ ceiling at 31 lands on 63. Interior boxes come out about 2.07× their 32³ size instead of exactly 2×.

A plain (c − 1) × 2 + 1 would not have worked. It maps the pillar's top at 31 to 61, which is still two voxels short. Dragging, picking and `--move` work in voxels at the room's own size, so they needed no change. A check of the 64³ grid finds no column with air at y = 1 under a solid at y = 2.

**The red tint lagged the shape during a drag.** The tint came from the scene's live box positions, while the geometry came from the front texture set, which updates only when the asynchronous scene change finishes. Each set now keeps the box list it was stamped from, and the tint uses the front set's list.

**Check.** The 64³ output against PyTorch is still rel L1 0.0004, brightness 1.0002.

The snapshot is `out/demo/selected_64.png`: box 0 is selected, tinted red, and standing on the floor.

## The living room, with movable furniture (Dec 15)

The app loads the furnished living room from `notes/living-room-scene.md` in place of the starter room. It draws the room's real meshes. The voxels are used only for the lighting. Each piece of furniture can be dragged across the floor while the lighting updates.

```
blender -b out/living_room/living_room_voxels.blend --python demo/living_room.py -- 64 out/demo/living_room --sky 3
demo/.build/release/Demo --room out/demo/living_room --weights out/demo/weights
```

`--sky 3` triples the daylight, the glowing panel outside the window, from strength 4 to 12. The script applies it after its check against the npz. That makes the window the room's brightest light, so the exposure now follows the daylight instead of the bulb.

### Export

`demo/living_room.py` runs in Blender on the tagged scene, in about 1.5 s. It writes two things.

**The lighting voxels.** The script repeats `voxelize.py`'s pass and keeps track of which piece wrote each voxel last. It writes a base grid, which is the room without the movable pieces, so it holds the floor and rug under each piece. It also writes one voxel sprite per piece. The script checks that base plus pieces rebuilds `explainer/scenes/living_room_64.npz` exactly.

**The meshes.** These are 347,360 triangles in 55 draws, one per object and material, in renderer voxel units. They come with 17 base color textures saved as PNGs.

- A material whose base color is procedural, like the floor's planks, takes the voxel albedo as a flat color.
- Materials with alpha 0 are left out. That is the picture frame's glass.
- Leaves are cut out by their texture's alpha.
- The floor and ceiling slabs reach past the walls, so the room's boxes are clipped to the room plus the walls' thickness.

There are seven pieces: the sofa with its pillows, the coffee table, the armchair, the side table with its vase, two plants, and the shelves. The window trinkets, the painting and the lamp stay fixed.

### Drawing

A frame takes two passes.

1. **G-buffer.** The meshes are rasterized into a G-buffer that holds the point, the normal, the piece and the albedo. They use the same pinhole camera as the ray march, so picking still agrees with the picture.
2. **Lighting.** A compute kernel, `decodePixels`, runs the decoder for every pixel of the G-buffer and writes an irradiance texture. So the decoder runs once per pixel, however much the meshes overdraw.
3. **Shading.** A fullscreen pass shades each pixel from the G-buffer and the irradiance.

**Cut-away.** A wall, the floor or the ceiling is hidden while the camera is outside its inner face.

**Normals.** The model only knows the six axis normals, while a mesh's normal can point anywhere. So the irradiance blends the decoder at the axis normals on the normal's side, weighted by its squared components, as an ambient cube does. An axis-aligned face needs one evaluation. On average a pixel needs 1.17.

**Where the lighting is read.** A mesh lies inside the shell voxels that were voxelized from it. So the point is moved half a voxel along its normal, toward the air, which is where the model was trained.

**Moving pieces.** A drag moves the piece's box, as before. The stamp moves its lighting sprite, and the piece's meshes are offset by how far the box has moved. The red tint covers the selected piece's meshes.

**Exposure.** The room is lit by a small bulb and the window. On average that is far dimmer than its brightest emitter, which the exposure follows, and the decoder also renders it about a third too dark. So a loaded room starts at 5× the starter room's exposure. The `-` and `=` keys change it, and `--exposure` sets it from the command line.

### Checks

- **Starter room at 64³:** unchanged. Rel L1 0.0004, brightness 1.0002 against PyTorch.
- **Living room:** `demo/export.py check` now takes the app's normals (`--dump-normals`) and blends the same way. Over 510,495 pixels it gives rel L1 0.0012 and brightness 1.0007.
- **Pictures:** `out/demo/living_room.png`, and `out/demo/living_room_moved.png`, which has the armchair moved 8 voxels and selected.

### The decoder kernel

Each SIMD group lights an 8 × 4 tile of pixels.

- **Rows.** Each of the tile's decoder evaluations (pixel and axis normal) is one row of the MLP's input. The rows are packed together.
- **Layers.** Each block of 8 rows goes through the three layers as 8 × 8 `simdgroup_matrix` multiplies.
- **Precision.** Activations and weights are half precision, and sums and biases stay in float. `Renderer.packMLP` transposes each layer and pads it to multiples of 8.

**What limits the speed.** The limit is how many SIMD groups fit on a GPU core at once, and threadgroup memory decides that. I tried four versions at 1080p:

| version | 1080p frame |
|---|---|
| decoder in the fragment shader, fp32 | 32 ms |
| kernel, fp32, all 48 rows through each weight tile (28 KB per group) | 88 ms |
| kernel, fp32, 8 rows at a time (5 KB per group) | 20 ms |
| kernel, half storage, 8 rows at a time (2.4 KB per group) | 6.7 ms |

Batching rows to reuse weights needed more memory, and it ran slower.

**Check.** The kernel still matches PyTorch's fp32 decoder: rel L1 0.0014, brightness 1.0007, over 510,495 pixels.

**The starter room.** The starter room's voxel path still runs the decoder in its fragment shader.

### Timings at 64³

| | time |
|---|---|
| scene change | 19 ms |
| frame at 960×720 | 2.9 ms |
| frame at 1080p | 6.7 ms |
| 1080p frame during a scene change | 15 ms |

### Limits

- **The model.** The lighting is gray and too dark, because `model_wide.pt` outputs gray irradiance in every room. It scores rel L1 0.70 on this room.
- **Picking.** It uses each piece's voxel bounding box.
- **Movement.** Pieces only slide on the floor plan, and they can overlap.

## The per-channel model in the app (Dec 16)

The app now runs `model_perchannel.pt`, from `train_decoder.py --arch perchannel --channel-start 2`, as well as the joint `model_wide.pt`.

```
uv run python demo/export.py weights out/decoder/model_perchannel.pt out/demo/weights_perchannel
demo/.build/release/Demo --room out/demo/living_room --weights out/demo/weights_perchannel
```

### How the app tells the models apart

`export.py weights` now writes `arch` into `weights.json`, either `joint` or `perchannel`. For the per-channel model it also writes `channel_start`. A file without `arch` is read as joint, so the shipped `demo/weights` still loads.

### Encoder

The per-channel graph follows `PerChannel.encode`.

- **Density trunk.** It runs once, at full resolution, on the sigma channel. Its heads give levels 0 and 1, which every color channel shares.
- **Channel trunk.** It runs on the three color channels as a batch of three, from level 2. Its input is each channel's emission and albedo, averaged over 4 × 4 × 4 voxels. The density features guide it at each level.
- **No per-channel density.** PyTorch runs the density trunk once per channel when sigma is tinted. The app's sigma can't be tinted: the stamp writes it from the albedo's solid flag, the same in every channel. So the app always runs the density trunk once.

### Feature textures

The shaders still bind 16 RGBA feature textures. With the channel trunk starting at level 2, the per-channel model fills exactly 16.

| textures | holds |
|---|---|
| 0–1 | level 0, shared |
| 2–3 | level 1, shared |
| 4–9 | level 2, two per channel: red, green, blue |
| 10–15 | level 3, two per channel |

A per-channel model with another channel start would need a different layout. The app refuses one with a clear message.

### Decoder

- **Meshes.** A second kernel, `decodePixelsPerChannel`, follows `decodePixels`. Each axis normal of a pixel now gives three rows, one per color channel. Each row goes through the smaller MLP: 38 inputs padded to 40, 40 hidden, and 1 output padded to 8.
- **The starter room.** Its fragment shader runs the same MLP once per channel, in fp32.
- **Packing.** `packMLP` now pads each layer to the next multiple of 8 from the weight shapes, so it serves both models.

### Checks

The app's irradiance against PyTorch's fp32 decoder:

| | pixels | rel L1 | brightness |
|---|---|---|---|
| living room, per-channel | 510,495 | 0.0011 | 0.9997 |
| starter room 32³, per-channel | 221,144 | 0.0006 | 0.9995 |
| starter room 64³, per-channel | 232,819 | 0.0006 | 0.9995 |
| living room, wide | 510,495 | 0.0014 | 1.0007 |

The joint path is unchanged. Its living room irradiance is byte for byte the same as before this change.

### Timings at 64³, on the living room

Another training run shared the GPU during these, so both models' times run a little high. The 1080p frame was 6.7 ms for wide before.

| | wide | per-channel |
|---|---|---|
| scene change | 19–21 ms | 14 ms |
| 1080p frame | 6.8–7.9 ms | 8.4–9.7 ms |
| 1080p frame during a scene change | 18–20 ms | 20 ms |

- **The frame costs about 1.2 times as much.** Each pixel runs three rows where wide runs one. Each row's MLP is about a third of the size, but it reads 8 feature textures where wide reads 16.
- **The scene change is faster.** The channel trunk works only at levels 2 and 3.

The picture is `out/demo/living_room_perchannel.png`. The per-channel model renders this room too bright, with rel L1 1.81 and brightness 2.3 against the reference, so it looks worse than wide.

## No more square grid (Dec 16)

The faint square grid on flat walls and the rug came from the decoder's offset-in-voxel input. `notes/step4-per-pixel-decoder.md` has the diagnosis. All four decoder paths now feed that input as a constant, matching PyTorch's `voxel_offset`: `decode`, `decodeChannels`, `decodePixels` and `decodePixelsPerChannel`.

- **Checks against PyTorch, living room:** wide rel L1 0.0014, brightness 1.0007. perchannel2 rel L1 0.0013, brightness 0.9992.
- **Checks against PyTorch, starter room 32³:** wide 0.0004. perchannel2 0.0006.
- **Change in the app's output:** wide's living room irradiance moved by rel L1 0.048 and got 3% brighter.
- **Pictures:** `out/demo/living_room_wide_nooffset.png` and `out/demo/living_room_perchannel_nooffset.png`. The grid is gone from the walls and the rug.
