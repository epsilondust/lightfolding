# lightfolding

**Global illumination you can drag around.** lightfolding teaches a small neural network to stand in for 3D radiance cascades. You move a light or a wall, and the network gives you the new bounced lighting in a few milliseconds. The exact method has to retrace the whole room to do the same.

![A furnished living room lit by the exact radiance cascade, with a pendant lamp, a sofa and a coffee table](docs/hero.png)

## Why this matters

Real-time global illumination usually forces a trade. Baked lighting looks great, but it breaks the moment anything moves. Fully dynamic methods handle movement, but they cost a lot of frame time or leave noise behind.

lightfolding takes a third path. An exact renderer is slow but correct, so it becomes the teacher. A compact network learns from it across thousands of generated rooms. The network then runs in real time, on rooms and light layouts it has never seen.

- **Small.** About 136k parameters in total. The per-pixel part is under 9k.
- **Fast.** A 1080p frame takes about 7 ms on an M2 Max. A scene change takes about 5 ms at 32³ and about 25 ms at 64³.
- **General.** It is trained on procedural rooms. It still lights a Cornell box it never saw during training.

## See it move

The demo is a native Swift and Metal app. You click a light or a blocker and drag it, and the lighting follows in real time.

![The demo app before and after moving the light: the glow on the walls and the shadows follow the light](docs/demo_move.png)

## How it works

![The pipeline: offline, procedural rooms go through the exact cascade to train the network. In the app, the encoder reruns when something moves and the decoder lights every pixel.](docs/pipeline.png)

The model has two halves.

- **The encoder** is a 3D conv net. It reads the room's voxel grids once, every time something moves, and writes a 3D feature volume. This is the only step that has to rerun when the scene changes.
- **The decoder** is a tiny MLP. For each pixel it reads the feature volume at the visible surface, along with the surface normal, and outputs the light arriving there. It runs inside the fragment shader.

The split is what makes the demo fast. Moving the camera only reruns the decoder, which is cheap. Moving an object reruns the encoder once, and the decoder picks up the new volume on the next frame.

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

Training is still early. After a 40,000-step training run of about two hours, the model lights rooms it has never seen, and it follows their colors. Its brightness is not there yet.

![Left: the exact cascade on the living room. Right: the learned model on the same room, with the same warm light but darker](docs/cascade_vs_model.png)

| Test set | Per-channel model | Earlier joint model |
| --- | --- | --- |
| New rooms from the training family | 0.19 | 0.25 |
| A combination of features held out from training | 0.19 | 0.21 |
| A 64³ starter room | 0.30 | 0.26 |
| A Cornell box | 0.37 | 0.44 |
| The living room above, shaded on its meshes | 0.79 | 0.81 |

The numbers are relative L1 error against the exact cascade, where lower is better.

The earlier joint model came out gray. Its encoder mixed the red, green and blue channels together from its first layer, and it never learned to keep them apart. The per-channel model fixes that with the physics directly. Light travels through each color channel independently, so the same network runs once per channel with shared weights. The model now follows the input colors by design, and it beats the joint model on most test sets.

The comparison above shows what is still open. The living room is far from the procedural training rooms. The model now picks up the warm color of the lamp and the soft shadow under the table, but its light there is less than half as bright as the cascade's.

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

### Train your own

Set up the Python environment.

```bash
uv sync
```

Train the model. This runs for 40,000 steps, about two hours on an M2 Max, then evaluates on held-out rooms. The checkpoint goes to `out/decoder/model_perchannel2.pt`.

```bash
uv run python train_decoder.py train --arch perchannel --channel-start 2 --level0 one --chairs 0.5 --symmetries 4 --points 32768 --steps 40000 --tag _perchannel2
```

Export the new weights for the demo.

```bash
uv run python demo/export.py weights out/decoder/model_perchannel2.pt out/demo/weights_perchannel
```

Run the demo with them. The app reads the model type from the weights file.

```bash
demo/.build/release/Demo --weights out/demo/weights_perchannel --n 64
```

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
