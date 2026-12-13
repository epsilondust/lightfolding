# Hero room: approved (2026-12-11)

- Scene: explainer/scenes/room_64.npz (built by explainer/scenes/room_build.py, saved as room.blend). The user approved it in the unlit preview.
- The 64^3 grid is a patch of a bigger room. Air, floor and ceiling run past every edge, so there are no walls. Rays leaving the back edge see empty space.
- The eye is stored in the npz: [32, 10.8, 0.4] in voxel units, which puts it inside the grid, low and at the front. The camera looks along +z, level.
- The pillars are lf_kind "emit" with emission = color * 3.0 (WARM 1,0.7,0.4 and COOL 0.35,0.75,1). The strength is a guess for the coder to tune.
- The user wanted the camera "low, looking up". The renderer has no pitch, so the ceiling was lowered to make it visible. A real tilt would be a coder change in reference.py.
- Rebuild at another N: blender -b explainer/scenes/room.blend --python explainer/scenes/voxelize.py -- 96 explainer/scenes/room_96.npz
- 2026-12-12: The ceiling was lowered from 3.75 to 3.375 Blender units, 3 voxels at 64, for a level camera. Its underside is now voxel y = 27. The pipes moved down too, so their tops are at or below 3.125 (voxel y = 24). That leaves 2 voxels of air between pipe and ceiling in every column. The eye is unchanged at [32, 10.8, 0.4].
- 2026-12-12: The user asked for walls instead of the black void. I added concrete walls 0.25 thick (2 voxels at 64) on the left, right and back, at the domain edges. The front stays open, where the camera sits. The last row of the field moved from y 7.8 to 7.3, so it clears the back wall. The eye is unchanged.
