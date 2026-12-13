# Step 4, rung 0: room generator and training data

## What was built

- **procgen.py.** `generate(family, seed, n=32)` returns `(scene, params)`.
  - The scene has the same keys and layout as `load_npz`: emission, sigma and albedo as (n, n, n, 3), plus eye.
  - params are the generator's parameters, as plain lists and numbers.
  - Pure numpy. Sizes are set at 32^3 and scale with n.
- **build_dataset.py.** It builds the light grid for each room and writes shards of up to 32 rooms to data/<family>/. `--contact` renders a contact sheet instead.
- **cascades.py and reference.py work for any n.** `levels(n)` sets the levels so the top one has 4^3 probes: 5 at 64^3 (reach 124) and 4 at 32^3 (reach 60, past the 55-voxel diagonal).
- **light_grid(scene, solid, cos)** in reference.py is the two-pass build (merge, bounce, merge again), pulled out of main so build_dataset.py uses exactly the same code.
- data/ is in .gitignore.

## The rooms

Every room is a closed box with 1-voxel walls, floor and ceiling. The camera stands just inside the front wall, at a third of the height, looking down the room along +z.

| Family | What varies | What is fixed |
|---|---|---|
| rung1 | Position of one 5 x 5 x 5 glowing block (3 x 3 x 3 before the rebuild, see Contact sheets), floating anywhere with a voxel of space to the shell | Its color and brightness (3.0, 2.1, 1.2), the hero room's warm pillar. No other objects |
| rung2 | Each of the 4 fixed pillars: on (70%) or off, and its color and brightness. At least one is on. An off pillar stays as gray geometry. Every pillar has albedo 0.7, lit or not, so the light is exactly linear in emission (changed in rung 2; lit pillars used their glow color as albedo before) | Pillar and blocker layout |
| rung3 | 0 to 6 blockers: positions, sizes, albedo | The 4 pillars and their lights |
| rung4 | Everything: 1 to 5 pillars, their lights, 0 to 6 blockers | Only the shell |

- Pillars run from floor to ceiling, with radius 1.2 to 2.5 voxels.
- A light is a random color with its largest channel at 1, times a brightness from 1 to 4. The hero room's pillars peak at 3.
- Blockers are 2 to 7 voxels wide and deep, and 3 to 14 high. They stand on the floor.
- Sane ranges:
  - Pillars keep a voxel of space to the walls and two voxels to each other.
  - Blockers keep a voxel of space to every pillar, so they never swallow a light.
  - Objects stay out of the first quarter of the room in z, so the camera never starts inside or right against one.
- The fixed layout of rungs 2 and 3 is rung 4's draw with a fixed seed.
- Self-check (`uv run python procgen.py`): 50 seeds per family are deterministic, the shell is always closed, the eye is in air, and every room has light.

## The cascade at 32^3

- Same method: R0 = 8, r0 = 4, plain merge with masking, one bounce. 4 levels.
- At 64^3 nothing changed. The hero room's L0, bounce, voxel picture and mesh picture are bit-identical to before. The cascade code's source changed, so the grid key changed and the grid rebuilt once. The step 2 field checkpoints were re-keyed to the identical grid after the check.
- One `--truth` run, on rung4 seed 0 (5 pillars, no blockers), saved as out/procgen/rung4_s0.npz:

| | 32^3 rung4 room | 64^3 walled hero room |
|---|---|---|
| 64-probe check, per-texel | 0.107 | 0.158 |
| Fluence, total | 0.009 | 0.010 |
| Bounce check, surface | 0.085 (ratio 1.048) | 0.111 (ratio 1.041) |
| Voxel picture L1 vs surface truth | 0.024 (ratio 0.993) | 0.069 (ratio 1.017) |
| Brute force time | 30 s | 121 s |

- The 32^3 room scores better, but it isn't a like-for-like test of grid size. This room has no blockers, so there are few shadows and contact regions, which is where the cascade's error lives. It shows that 32^3 works, not that it is more accurate.

## Dataset

- Per room: emission, sigma and albedo (n^3 x 3, fp16), L0 after the bounce (64 texels x 3 x n^3, fp16), the validity mask (n^3, bool), and params.
- The validity mask is the merge's own: (sigma < SOLID).any(-1).
- fp16 is safe for L0: radiance stays well under 10, and the builder asserts that every value is finite.
- rung1 is built: 256 rooms (seeds 0 to 255) in 8 shards, data/rung1/shard_000000.pt to shard_000224.pt.
  - It was rebuilt with the 5 x 5 x 5 block, overwriting the 3 x 3 x 3 shards.
  - Time: 202 s in total, 0.79 s per room, including the fp16 conversion and the save. The first build took 130 s (0.51 s per room). The work per room is the same, so the difference is likely load on the machine.
  - Size: 13.2 MB per room (12.6 MB of it is L0), 3.3 GB on disk for the family by du.
- rung2 is built too, in rung 2: see `step4-rung2.md`.
- rungs 3 and 4 are not built yet. They generate, and they're on the contact sheets.

## Contact sheets

- out/procgen/contact_<family>.png show 8 rooms each (seeds 0 to 7), as voxel pictures lit by their cascades: the near field at 64 rays, denoised. Each tile is exposed on its own.
- The rung 2, 3 and 4 sheets were re-rendered after the pillar albedo change in rung 2. The 32³ truth run above (rung4 seed 0) predates that change, so it used glow-colored pillars.
- rungs 2, 3 and 4 look right. Pillars glow in their colors, off pillars are gray, blockers cast shadows and stand clear of pillars, and the shells are closed.
- rung1, now with a 5 x 5 x 5 block: the blotches are largely gone. The walls show smooth falloff from the light, and the floor and ceiling are clean. A faint unevenness remains around the block in seed 5, much weaker than before. The old sheet is kept as out/procgen/contact_rung1_3cubed.png for comparison.
- Superseded, the 3 x 3 x 3 finding: rung1 showed a real problem with the teacher. With one small, bright light, the walls are covered in soft blotches. They come from the cascade, not from the generator: a 3-voxel light is resolved coarsely by the upper levels' direction textures. This is the same kind of artifact as the hero room's old ceiling blotches, and it's more visible with only one small light. The model will learn these blotches as part of its target. Not quantified: that would take a truth run on a rung1 room. The cause: a 3-voxel light spans about one direction texel at every level, so each texel's single ray hits or misses it depending on the probe's position, and interpolation between probes smears that into blotches. At 5 voxels each texel sees the light through 2 to 3 rays.
- The camera's view is narrow for a 32-voxel room. Near pillars fill much of the frame, and little floor is visible. It's good enough to check the rooms, but not for showing results later.
