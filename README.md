# lightfolding

**Global illumination you can drag around.** lightfolding teaches a small neural network to stand in for 3D radiance cascades. You move a light or a wall, and the network gives you the new bounced lighting in a few milliseconds. The exact method has to retrace the whole room to do the same.

![A furnished living room lit by the exact radiance cascade, with a pendant lamp, a sofa and a coffee table](docs/hero.png)

## Why this matters

Real-time global illumination usually forces a trade. Baked lighting looks great, but it breaks the moment anything moves. Fully dynamic methods handle movement, but they cost a lot of frame time or leave noise behind.

lightfolding takes a third path. An exact renderer is slow but correct, so it becomes the teacher. A compact network learns from it across thousands of generated rooms. The network then runs in real time, on rooms and light layouts it has never seen.

- **Small.** About 136k parameters in total. The per-pixel part is under 9k.
- **Fast.** In the living room, a 1080p frame takes about 13 ms on an M2 Max, sunlight included. A frame where you are dragging furniture takes about 22 ms. A scene change takes about 5 ms at 32³ and about 25 ms at 64³.
- **General.** It is trained on procedural rooms. It still lights a Cornell box and a furnished living room it never saw during training.

## See it move

The demo is a native Swift and Metal app. You click a piece of furniture and drag it, and the lighting follows in real time. The piece slides smoothly, without snapping to the voxel grid. Sunlight comes in through the window as a soft patch on the floor.

![The demo app before and after the coffee table is dragged out of the sun: its shadow leaves the sunlit patch on the floor](docs/demo_move.png)

These two shots come from the live app with the indirect-light model. The app traces the direct light from the lamp and the sun, and the network fills in the light that bounces around the room.

![The living room from above in the demo app: sun through the window falls across the floor and the rug, with the plant's soft shadow on the floor](docs/demo_indirect_top.png)

![A low view of the coffee table in the demo app: the sun patch crosses the rug, with the table's shadow and its legs' shadows on it. The overlay shows a 12.7 ms frame](docs/demo_indirect_table.png)

## How it works

![The pipeline: offline, procedural rooms go through the exact cascade to train the network. In the app, the encoder reruns when something moves and the decoder lights every pixel.](docs/pipeline.png)

The model has two halves.

- **The encoder** is a 3D conv net. It reads the room's voxel grids once, every time something moves, and writes a 3D feature volume. This is the only step that has to rerun when the scene changes.
- **The decoder** is a tiny MLP. For each pixel it reads the feature volume at the visible surface, along with the surface normal, and outputs the light arriving there. It runs inside the fragment shader.

The split is what makes the demo fast. Moving the camera only reruns the decoder, which is cheap. Moving an object reruns the encoder once, and the decoder picks up the new volume on the next frame.

### What the network learns, and what the app traces

A coarse grid is good at smooth light and bad at sharp detail. Direct light is sharp: it carries the hard edges of shadows and the bright patch where the sun lands. The light that bounces around the room is smooth. The newest model, the indirect-light model, splits the work along that line.

- **The app traces all direct light.** That covers the lamps, the ceiling panels, the windows and the sun. It traces on a fine 512³ grid that follows the meshes, which keeps the shadows' shape. Each pixel picks one light, then a point on it, and sends 2 shadow rays.
- **The lit surfaces become the network's input.** Every voxel the direct light reaches glows with the light it reflects. The encoder reads those glowing voxels, the way it once read the lights themselves.
- **The network learns only the indirect light.** For each pixel it gives one smooth field, the bounced light arriving from farther away. Close to each surface, the app traces the glow itself and blends the two by how much of the near field it found open.

The traced parts are noisy at a few rays per pixel. The app keeps a short history over frames and runs a small edge-aware denoiser. When a piece moves, it resets only the pixels the move can affect.

The earlier far-field model left the direct light of big lights to the network. A ceiling panel is too large for the app to treat as a small light. Its light reached the floor only through the network. The network could not carry it there, and a Cornell box's floor came out at a fifth of its true brightness. Tracing every light directly fixed that.

### The teacher

The exact renderer is a full 3D radiance cascades implementation in PyTorch. Each cascade level has probes on a coarser grid than the level below. It also has a finer set of directions and covers a longer stretch of each ray. The levels are merged from the top down into the light at every point. A second pass then adds one bounce of indirect light.

The renderer began as plain PyTorch. Fused Metal kernels made one pass about 70 times faster, with the same output to within float rounding. That speedup is what made it practical to generate training data at all.

![Bar chart: one cascade pass went from 2,351 ms in plain PyTorch to 34 ms with fused kernels, 70 times faster](docs/speedup.png)

### The training rooms

The network trains on an endless stream of procedural rooms. Each room has 1 to 6 lights of different kinds: pillars, glowing boxes, wall and ceiling panels, and hot spots. Each room also has blockers, beams, shelves, openings and saturated wall colors.

![A grid of 24 procedural training rooms with different lights, colors and layouts](docs/rooms.png)

Two tricks make the training data cheap.

- **Lighting is linear.** Each light is traced once in white. Any mix of light colors and brightnesses is then a weighted sum of those traces, with no new tracing needed.
- **Rooms have symmetry.** Mirroring a room mirrors its lighting. That turns each traced room into several training examples for free.

## Results

Training is still early. After a 40,000-step training run of about two hours, the model lights rooms it has never seen, and it follows their colors. The indirect-light model cut the error by three to six times on almost every test set.

![Left: the exact cascade on the living room. Right: the indirect-light model in the live app, from the same camera. The shadow under the table is kept, softer and lighter, and the light is about an eighth brighter. A faceted dark wedge shows on the lamp shade's right side](docs/cascade_vs_model.png)

The picture above puts the live app next to the exact cascade on the living room, a room the model never trained on. Both panels use the same camera and the same surface colors. The only difference between them is the light. The app's picture has a relative L1 error of 0.34 against the cascade and comes out 13% brighter. The faceted dark wedge on the right side of the lamp shade comes from the network's part of the light and is still open.

| Test set | Indirect-light model | Far-field model | Per-channel model |
| --- | --- | --- | --- |
| New rooms from the training family | 0.05 | 0.17 | 0.19 |
| A combination of features held out from training | 0.04 | 0.15 | 0.19 |
| Sunlit rooms from the training family | 0.08 | 0.23 | 0.81 |
| A 64³ starter room | 0.21 | 0.21 | 0.30 |
| A Cornell box | 0.11 | 0.63 | 0.37 |
| The living room, on its voxel faces | 0.13 | 0.61 | 0.95 |

The numbers are relative L1 error on the full light, where lower is better. The full light is the traced parts plus the network's output. Each model is scored against the exact renderer set up the way that model was trained. The indirect-light model's renderer traces all lights directly, and the other two trace only small ones. The two set-ups differ by up to a fifth in brightness. Scored against the other set-up, which it never trained on, the indirect-light model still wins on every test set except the starter room.

Two things improved most. The Cornell box's floor has its light back. The broad soft shadow under the living room's coffee table now matches the renderer's depth, where the far-field model washed it out.

The starter room is the open problem. The indirect-light model is no better there than the far-field model, and it comes out about 15% too bright.

The earlier joint model came out gray. Its encoder mixed the red, green and blue channels together from its first layer, and it never learned to keep them apart. The per-channel models fix that with the physics directly. Light travels through each color channel independently, so the same network runs once per channel with shared weights. The models now follow the input colors by design.

## Try it

You need a Mac with Apple Silicon running macOS 14 or newer. The demo needs Swift 6 and Xcode. Training also needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

### Run the demo

Trained weights for the earlier joint model come with the repo, in `demo/weights.bin` and `demo/weights.json`. You only need Swift and Xcode to run the demo, with no Python and no training.

Build it.

```bash
swift build -c release --package-path demo
```

Run it.

```bash
demo/.build/release/Demo --weights demo/weights --n 64
```

`--n` sets the grid size, 32 or 64. In the app, drag to orbit, scroll to zoom, and shift-drag or right-drag to pan. Click a light or a blocker, then drag it to move it.

These weights light the simple box rooms. The living room in the pictures above needs the indirect-light model and the room's files, which you make yourself (see below).

### Train your own

Set up the Python environment.

```bash
uv sync
```

Train the indirect-light model. This runs for 40,000 steps, about two hours on an M2 Max, then evaluates on held-out rooms. The checkpoint goes to `out/decoder/model_indirect.pt`.

```bash
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --tables 0.5 --sun-rooms 0.6 --direct all --target indirect --symmetries 4 --points 32768 --steps 40000 --tag _indirect
```

To train the far-field model instead, leave out `--tables`, `--sun-rooms` and `--direct all`, and use `--target far --tag _far`.

Export the new weights for the demo.

```bash
uv run python demo/export.py weights out/decoder/model_indirect.pt out/demo/weights_indirect
```

The indirect-light model is meant for the living room, which the app draws from its meshes. Build the room in Blender first. Its furniture comes from [Poly Haven](https://polyhaven.com) (CC0), as 1k glTF files in `out/room_assets/<name>/<name>_1k.gltf`, and `explainer/scenes/living_room_build.py` lists the models it uses.

```bash
blender -b --python explainer/scenes/living_room_build.py -- out/living_room --voxels
```

```bash
blender -b out/living_room/living_room_voxels.blend --python demo/living_room.py -- 64 out/demo/living_room --sky 3
```

```bash
blender -b out/living_room/living_room_voxels.blend --python demo/living_room.py -- 512 out/demo/living_room_fine.bin --fine
```

Run the demo in the living room. The app reads the model type from the weights file.

```bash
demo/.build/release/Demo --room out/demo/living_room --weights out/demo/weights_indirect --fine out/demo/living_room_fine.bin
```

`--sun az,el,power` sets the sun, `--sun-size` sets how soft its shadows are, and `--no-sun` turns it off. The `s` key also turns the sun on and off. The `l` key turns the direct light on and off, and the `i` key does the same for the indirect light. With one of them off, you see the other part alone. The window title shows the frame time.

Run `uv run python train_decoder.py --help` to see every training mode. The Blender scripts (`gbuffer.py`, `occupancy.py` and the ones in `explainer/scenes/`) run inside Blender, not in the Python environment.

## What's in the repo

| Path | What it does |
| --- | --- |
| `cascades.py` | 3D radiance cascades on a dense voxel grid |
| `reference.py` | The two-pass exact reference: build, check, render and save |
| `scene.py` | Voxel scenes: emission, density and albedo grids |
| `procgen.py` | Procedural room families for training |
| `train_decoder.py` | The model: training, evaluation and self-checks |
| `demo/` | The Swift and Metal demo, plus `export.py` to bring weights over from PyTorch |
| `build_dataset.py`, `train_rung*.py` | Earlier steps on the way to the general model |
| `field.py`, `train.py` | An earlier experiment: a hash-grid neural field fitted to one room |
| `check_near.py`, `profile_*.py` | Checks and timing for the fused kernels and the training step |
| `gbuffer.py`, `occupancy.py` | Blender scripts that render a mesh scene lit by the cascade |
| `notes/` | Design notes, results and the plan, one file per step |

The notes tell the story of how the project got here. Start with `notes/step4-general-model-plan.md`.

## License

MIT. See [LICENSE](LICENSE).
