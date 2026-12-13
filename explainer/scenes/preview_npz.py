"""Quick look at a voxelized scene, without the renderer.

Run:
    uv run python explainer/scenes/preview_npz.py explainer/scenes/grotto_64.npz out.png

This is unlit. It uses the renderer's camera, takes the first opaque voxel's albedo, shades it by
depth, adds any emission, and tints it by translucent voxels on the way. It only checks shapes and
colors. Real lighting comes from reference.py.
"""

import sys

import numpy as np
from PIL import Image

d = np.load(sys.argv[1])
emission, sigma, albedo = d["emission"], d["sigma"], d["albedo"]
n = sigma.shape[0]
res, step = 384, 0.25
opaque = (sigma >= 50).all(-1)

# Same camera as reference.py: the scene's eye, or (N/2, N/2, -N) by default, looking +z, tan(25 degrees) half-width.
f = np.tan(np.radians(25))
c = ((np.arange(res) + 0.5) / res * 2 - 1) * f
y, x = np.meshgrid(-c, c, indexing="ij")
dirs = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
eye = d["eye"] if "eye" in d else np.array([n / 2, n / 2, -n], np.float32)

rgb = np.zeros((len(dirs), 3))
T = np.ones((len(dirs), 3))
alive = np.ones(len(dirs), bool)
for t in np.arange(0, n * 3.2, step):
    p = eye + t * dirs
    i = np.floor(p).astype(int)
    inside = alive & ((i >= 0) & (i < n)).all(-1)
    if not inside.any():
        continue
    ii = i[inside]
    idx = np.nonzero(inside)[0]
    hit = opaque[ii[:, 0], ii[:, 1], ii[:, 2]]
    h, ih = idx[hit], ii[hit]
    shade = np.clip(1.6 - t / (2 * n), 0.15, 1)  # nearer is brighter, so depth reads
    rgb[h] += T[h] * (albedo[ih[:, 0], ih[:, 1], ih[:, 2]] * shade + emission[ih[:, 0], ih[:, 1], ih[:, 2]] * 0.15)
    alive[h] = False
    m, im = idx[~hit], ii[~hit]
    s = sigma[im[:, 0], im[:, 1], im[:, 2]]
    a = 1 - np.exp(-s * step)
    rgb[m] += T[m] * a * (albedo[im[:, 0], im[:, 1], im[:, 2]] * 0.6 + emission[im[:, 0], im[:, 1], im[:, 2]] * 0.15)
    T[m] *= 1 - a

img = (np.clip(rgb.reshape(res, res, 3), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
Image.fromarray(img).save(sys.argv[2])
print("saved", sys.argv[2])
