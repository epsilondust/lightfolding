"""Voxelize a tagged .blend scene into a compact occupancy grid, for the near-field rays of the mesh picture.

Run:
    blender -b explainer/scenes/room.blend --python occupancy.py -- explainer/scenes/room_64.npz 512 out/room_64/occupancy_512.npz

It reuses voxelize.py at any N, then keeps one byte per voxel. 0 is empty, and 1 + j is opaque with
direct emission palette[j], where palette[0] is no emission. Translucent voxels count as empty.
"""

import hashlib
import os
import sys

import bpy
import numpy as np

sys.path.append(os.path.join(os.path.dirname(bpy.data.filepath)))
from voxelize import SOLID, voxelize  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
ref, n, out = np.load(args[0]), int(args[1]), args[2]
# The scene's key: a hash of its arrays, as float32 in [x, y, z] order. reference.py computes the same one
# from the loaded scene and refuses files made from a different room.
key = hashlib.sha256(b"".join(np.ascontiguousarray(ref[k], np.float32).tobytes() for k in ("emission", "sigma", "albedo"))).hexdigest()[:16]
emission, sigma, albedo, eye = voxelize(n)
opaque = (sigma >= SOLID).all(-1)
# The .blend must be the room the .npz was made from: the fine grid must fill the coarse opaque cells
# and leave the coarse empty ones nearly empty.
c, k = ref["sigma"].shape[0], n // ref["sigma"].shape[0]
fill = opaque.reshape(c, k, c, k, c, k).mean((1, 3, 5))
coarse = (ref["sigma"] >= SOLID).all(-1)
print(f"fine fill: coarse opaque cells {fill[coarse].mean():.3f}, coarse empty cells {fill[~coarse].mean():.3f}")
assert fill[coarse].mean() > 0.95 and fill[~coarse].mean() < 0.05, "the .blend and the .npz are different rooms"
del sigma, albedo
lit = emission.any(-1)
palette, inv = np.unique(emission[lit], axis=0, return_inverse=True)
palette = np.concatenate([np.zeros((1, 3), np.float32), palette])
assert len(palette) < 255, "too many emission colors for one byte"
code = opaque.astype(np.uint8)
code[lit] = 2 + inv.ravel()
code[~opaque] = 0
np.savez_compressed(out, code=code, palette=palette, eye=eye, scene_key=key)
print("saved", out, code.shape, "opaque", opaque.mean(), "palette", palette.tolist())
