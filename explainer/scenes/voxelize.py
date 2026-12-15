"""Voxelize a tagged .blend scene into the renderer's scene format.

Run:
    blender -b explainer/scenes/room.blend --python explainer/scenes/voxelize.py -- 64 explainer/scenes/room_64.npz

Writes a compressed .npz with emission, sigma and albedo, each (N, N, N, 3) float32.
It also writes eye, the scene camera's position in renderer voxel units (3,) float32.
They are indexed [x, y, z] in voxel units with y up, like scene.py.
Blender has z up, so renderer (x, y, z) = Blender (x, z, y) divided by the voxel size.
Blender's -y side is the renderer's front (small z), where its camera looks in.

See scene_tags.py for the lf_* properties this reads.
"""

import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SOLID = 50.0  # matches scene.SOLID: opaque voxels get this sigma on every channel
WALL = (0.42, 0.40, 0.45)  # albedo of the rock the cave is carved from
ORDER = {"air": 0, "rock": 1, "shell": 1, "crystal": 2, "emit": 3}  # later kinds overwrite earlier ones


def inside_mask(obj, n, h):
    """Boolean (n, n, n) grid in Blender axes: which voxel centers lie inside the closed mesh.

    Each column of voxels along Blender z gets one ray. Counting how many surface hits lie below
    a voxel center tells whether it is inside (odd) or outside (even).
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bvh = BVHTree.FromBMesh(bm)
    lo = np.min([v.co for v in bm.verts], 0)
    hi = np.max([v.co for v in bm.verts], 0)
    bm.free()
    out = np.zeros((n, n, n), bool)
    i0, i1 = np.clip(np.floor(lo / h - 0.5).astype(int), 0, n - 1), np.clip(np.ceil(hi / h - 0.5).astype(int), 0, n - 1)
    zc = (np.arange(n) + 0.5) * h
    up = Vector((0, 0, 1))
    for ix in range(i0[0], i1[0] + 1):
        for iy in range(i0[1], i1[1] + 1):
            # A tiny odd offset keeps the ray off mesh edges, where a hit could count twice.
            o = Vector(((ix + 0.5) * h + 1.3e-5, (iy + 0.5) * h + 2.9e-5, lo[2] - 1.0))
            hits = []
            while True:
                loc, _, _, _ = bvh.ray_cast(o, up)
                if loc is None:
                    break
                hits.append(loc.z)
                o = loc + up * 1e-5
            if len(hits) >= 2:
                out[ix, iy] = np.searchsorted(np.array(hits), zc) % 2 == 1
    return out


def shell_mask(obj, n, h):
    """Boolean (n, n, n) grid in Blender axes: which voxels the mesh surface passes through.

    This is for open meshes, such as most downloaded models, where inside_mask's ray parity breaks.
    A voxel counts when the surface comes within half its diagonal of the voxel center.
    For light, an opaque shell blocks just as well as a solid.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bvh = BVHTree.FromBMesh(bm)
    lo = np.min([v.co for v in bm.verts], 0)
    hi = np.max([v.co for v in bm.verts], 0)
    bm.free()
    out = np.zeros((n, n, n), bool)
    i0, i1 = np.clip(np.floor(lo / h - 1).astype(int), 0, n - 1), np.clip(np.ceil(hi / h).astype(int), 0, n - 1)
    reach = h * 3 ** 0.5 / 2
    for ix in range(i0[0], i1[0] + 1):
        for iy in range(i0[1], i1[1] + 1):
            for iz in range(i0[2], i1[2] + 1):
                c = Vector(((ix + 0.5) * h, (iy + 0.5) * h, (iz + 0.5) * h))
                out[ix, iy, iz] = bvh.find_nearest(c, reach)[0] is not None
    return out


def voxelize(n):
    domain = float(bpy.context.scene["lf_domain"])
    h = domain / n
    # Start as solid rock. Air objects then carve out the cave.
    sigma = np.full((n, n, n, 3), SOLID, np.float32)
    albedo = np.broadcast_to(np.array(WALL, np.float32), (n, n, n, 3)).copy()
    emission = np.zeros((n, n, n, 3), np.float32)
    objs = sorted((o for o in bpy.data.objects if "lf_kind" in o), key=lambda o: ORDER[o["lf_kind"]])
    for obj in objs:
        m = (shell_mask if obj["lf_kind"] == "shell" else inside_mask)(obj, n, h)
        kind = obj["lf_kind"]
        if kind == "air":
            sigma[m], albedo[m], emission[m] = 0, 0, 0
            continue
        sigma[m] = SOLID if kind != "crystal" else np.array(obj["lf_sigma"]) * h  # per unit to per voxel
        albedo[m] = obj["lf_color"]
        emission[m] = obj["lf_emit"]
        print(f"{obj.name:20s} {kind:8s} {m.sum():7d} voxels")
    # Blender [x, y, z] with z up becomes renderer [x, y, z] with y up.
    swap = lambda a: np.ascontiguousarray(a.transpose(0, 2, 1, 3))
    c = bpy.context.scene.camera.matrix_world.translation
    eye = np.array([c.x, c.z, c.y], np.float32) / h
    return swap(emission), swap(sigma), swap(albedo), eye


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    n, out = int(args[0]), args[1]
    emission, sigma, albedo, eye = voxelize(n)
    np.savez_compressed(out, emission=emission, sigma=sigma, albedo=albedo, eye=eye)
    print("saved", out, emission.shape, "eye", eye)
