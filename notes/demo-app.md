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
- Click a light or a blocker to select it. It turns yellow. Drag it to slide it across the floor plan, in whole voxels. The lighting updates on every step.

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
