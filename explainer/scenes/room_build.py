"""Build the hero room in Blender: a room with pipes, glowing light pillars, and blockers.

Run:
    blender -b --python explainer/scenes/room_build.py -- explainer/scenes/room.blend

Then voxelize it the same way as any tagged scene:
    blender -b explainer/scenes/room.blend --python explainer/scenes/voxelize.py -- 64 explainer/scenes/room_64.npz

The room is wide and low, with walls on the left, right and back at the domain's edges. The front stays
open because the camera sits there. Inside are a floor, a ceiling, crossing pipes, and a staggered field of glowing pillars and short blocker
walls. The camera sits inside the room, low and near the front. Object tags (lf_kind and the rest)
are described in grotto_build.py.
"""

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Vector

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from grotto_build import mesh_object, tag  # noqa: E402

DOMAIN = 8.0
SEED = 3
FLOOR_TOP = 0.25  # 2 voxels at 64
WALL = 0.25  # thickness of the side and back walls
CEIL = 3.375  # underside of the ceiling, on a voxel boundary at 64. A low ceiling is what lets a level camera see it.
# Every pipe top stays at or below CEIL - 0.25, so at least one full 64^3 voxel of air sits between pipe and ceiling.
# The 64^3 light grid can't separate surfaces closer than that, and they come out blotchy.
PIPE_TOP = CEIL - 0.25
EYE = (4.0, 0.05, 1.35)  # Blender units: centered, at the front edge, 1.1 above the floor

CONCRETE = (0.60, 0.60, 0.62)
FLOOR = (0.50, 0.50, 0.52)
PIPE = (0.62, 0.42, 0.30)  # copper
BLOCK = (0.75, 0.75, 0.75)
WARM = (1.00, 0.70, 0.40)
COOL = (0.35, 0.75, 1.00)
STRENGTH = 3.0  # a first guess, for the coder to tune


def box(name, center, size, rot_z=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    obj = mesh_object(name, bm)
    obj.location, obj.scale = center, size
    obj.rotation_euler = (0, 0, math.radians(rot_z))
    return obj


def cylinder(name, a, b, radius):
    """A closed cylinder from point a to point b."""
    a, b = Vector(a), Vector(b)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=radius, radius2=radius, depth=(b - a).length)
    obj = mesh_object(name, bm)
    obj.location = (a + b) / 2
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (b - a).to_track_quat("Z", "Y")
    return obj


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene["lf_domain"] = DOMAIN
    rng = random.Random(SEED)

    # The domain starts as solid. This carves one slab of air, open past the front edge where the camera sits.
    tag(box("room", (4, 4, (FLOOR_TOP + CEIL) / 2), (DOMAIN + 1, DOMAIN + 1, CEIL - FLOOR_TOP)), "air")
    # Walls on the left, right and back close the room in, so the far view ends in lit wall instead of black.
    tag(box("wall_left", (WALL / 2, 4, 4), (WALL, DOMAIN, DOMAIN)), "rock", CONCRETE)
    tag(box("wall_right", (DOMAIN - WALL / 2, 4, 4), (WALL, DOMAIN, DOMAIN)), "rock", CONCRETE)
    tag(box("wall_back", (4, DOMAIN - WALL / 2, 4), (DOMAIN, WALL, DOMAIN)), "rock", CONCRETE)
    tag(box("floor", (4, 4, FLOOR_TOP / 2), (DOMAIN, DOMAIN, FLOOR_TOP)), "rock", FLOOR)
    tag(box("ceiling", (4, 4, (CEIL + DOMAIN) / 2), (DOMAIN, DOMAIN, DOMAIN - CEIL)), "rock", CONCRETE)

    # Pipes hung under the ceiling. Two diagonal runs cross in an X, with two more across the room.
    pipes = [
        ((-0.5, 1.5, 2.85), (8.5, 8.5, 2.85), 0.22),
        ((8.5, 1.0, 2.90), (-0.5, 8.5, 2.90), 0.22),
        ((-0.5, 4.2, 2.60), (8.5, 4.2, 2.60), 0.18),
        ((2.6, -0.5, 2.95), (2.6, 8.5, 2.95), 0.16),
        ((-0.5, 6.6, 2.75), (8.5, 7.4, 2.75), 0.25),
    ]
    assert all(max(a[2], b[2]) + r <= PIPE_TOP + 1e-6 for a, b, r in pipes), "a pipe is too close to the ceiling"
    for k, (a, b, r) in enumerate(pipes):
        tag(cylinder(f"pipe_{k}", a, b, r), "rock", PIPE)

    # A staggered field seen from above: each row is offset by half a cell, and cells alternate between a
    # glowing pillar and a short blocker wall. Only cells inside the camera's 50 degree view are kept.
    pitch, k = 1.5, 0
    for row, y in enumerate((3.0, 4.2, 5.4, 6.6, 7.3)):
        half = math.tan(math.radians(25)) * (y - EYE[1]) + 0.6
        for col in range(-4, 5):
            x = 4 + (col + 0.5 * (row % 2)) * pitch
            # The front row leaves the middle open, so the eye looks down a lane into the field.
            if abs(x - 4) > half or (row == 0 and abs(x - 4) < 0.5):
                continue
            x, yy = x + rng.uniform(-0.2, 0.2), y + rng.uniform(-0.2, 0.2)
            if (row + col) % 2 == 0:
                color = (WARM, COOL)[k % 2]
                tag(cylinder(f"pillar_{k}", (x, yy, FLOOR_TOP), (x, yy, CEIL), 0.2), "emit", color,
                    emit=[c * STRENGTH for c in color])
                k += 1
            else:
                h = rng.uniform(0.8, 1.6)
                tag(box(f"wall_{row}_{col}", (x, yy, FLOOR_TOP + h / 2), (rng.uniform(0.9, 1.4), 0.25, h),
                        rot_z=rng.uniform(-40, 40)), "rock", BLOCK)

    # The renderer's camera always looks along +z (Blender +y), 50 degrees across. Only its eye moves.
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    bpy.context.collection.objects.link(cam)
    cam.location = EYE
    cam.rotation_euler = (math.pi / 2, 0, 0)
    cam.data.angle = math.radians(50)
    scene.camera = cam
    for obj in bpy.data.objects:
        if obj.get("lf_kind") == "air":
            obj.hide_render = True
            obj.display_type = "WIRE"


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--") + 1]
    build()
    bpy.context.view_layer.update()  # so matrix_world is current in the saved file
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print("saved", out, len(bpy.data.objects), "objects")
