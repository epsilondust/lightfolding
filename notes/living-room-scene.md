# Living room scene

A furnished living room for marketing shots and the demo, built from Poly Haven models (CC0). The user directed the look over many rounds.

## Files

- **Build script:** `explainer/scenes/living_room_build.py`. It builds the room in Blender and renders four Cycles stills (`wide`, `sofa`, `window`, `low`) into `out/living_room/`.
- **Voxel mode:** with `--voxels`, the script tags the scene for `voxelize.py` and saves `out/living_room/living_room_voxels.blend` without rendering.
- **Voxel scene:** `explainer/scenes/living_room_64.npz`, made with:
  ```
  blender -b --python explainer/scenes/living_room_build.py -- out/living_room --voxels
  blender -b out/living_room/living_room_voxels.blend --python explainer/scenes/voxelize.py -- 64 explainer/scenes/living_room_64.npz
  ```
- **Assets:** the downloaded models are in `out/room_assets/`, which git ignores. The painting is Van Gogh's *Cypresses* (public domain, the Met), in `out/room_assets/art/cypresses.jpg`.

## The room

- The inside is 4.2 × 4.6 m with a 2.5 m ceiling, in the usual 8-unit domain, so one unit is one meter.
- The left wall has a window with a slim black frame and a wooden ledge with trinkets.
- The back wall is a muted brick red. The other walls are blush, the floor is wood planks, and the rug is cream.
- The furniture:
  - a charcoal leather sofa, scaled 1.25×
  - a matching armchair
  - a coffee table, scaled 1.15×
  - a side table with a vase
  - shelves on the front wall
  - two plants
  - a pendant lamp
  - the painting

## How it voxelizes

- **A new "shell" kind in `voxelize.py`.** The downloaded models are open meshes, so `inside_mask`'s ray parity breaks on them. On the first try, the sofa got 158 voxels and the plant dirt filled columns to the ceiling. A shell voxel is any voxel the surface passes through: the surface comes within half a voxel's diagonal of its center. For light, an opaque shell blocks just as well as a solid. The closed boxes (walls, floor, ceiling) stay "rock".
- **Colors.** Each mesh's albedo is its texture's mean color, converted from sRGB to linear and weighted by face count.
- **Lights.** The renderer has only emitters, with no sun or sky:
  - A glowing panel just outside the window stands in for daylight: warm white × 4.
  - A 2×2×2-voxel emitter stands in for the bulb: warm × 8.
  - Both strengths are first guesses.
- **Camera.** The eye is the sofa shot's position, at (32.8, 8.8, 16.8) in voxel units. It uses the renderer's fixed +z view at 50°.

## Results at 64³

- **Cascade:** `reference.py explainer/scenes/living_room_64.npz` writes `out/living_room_64/cascade.png`. It takes 2.4 s.
- **Trained decoder:** `out/decoder/model_wide.pt` on this room scores picture rel L1 0.70 and brightness 0.64. The picture is `out/living_room_64/cascade_vs_model.png` (cascade | decoder | 4× error). That is far worse than its held-out 0.21. The light comes out dark and gray. This room is out of distribution: hollow-shell furniture, a small bulb, and a window panel as the only lights.
- **Mesh shading (`--gbuffer`) is blocked.** It needs `occupancy.py`, which asserts that the fine grid fills more than 95% of the coarse solid cells. Shell furniture is hollow, so that check fails. The shell pass is also a Python loop, too slow at 512³. The G-buffer itself renders fine, at `out/living_room_64/gbuffer.exr`.
