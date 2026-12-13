"""Build the crystal grotto blockout in Blender and save it as a .blend.

Run:
    blender -b --python explainer/scenes/grotto_build.py -- explainer/scenes/grotto.blend

The scene lives in a cube from (0, 0, 0) to (DOMAIN, DOMAIN, DOMAIN) in Blender units, with z up.
The camera looks in through the cave mouth from the -y side, which matches the renderer's camera.

Each object carries custom properties that voxelize.py reads. Nothing here depends on the grid size,
so the same .blend can be voxelized at 64, 96 or 128 per axis.
  lf_kind:  "air" (carves the cave out of rock), "rock", "crystal" (translucent) or "emit"
  lf_color: albedo, which is the scattering color for crystals
  lf_emit:  emitted radiance (r, g, b), already multiplied by strength
  lf_sigma: extinction per Blender unit (r, g, b), only for crystals
"""

import math
import random
import sys

import bmesh
import bpy
from mathutils import Euler, Vector, noise

DOMAIN = 8.0
SEED = 7

TEAL = (0.10, 0.85, 0.75)
MAGENTA = (0.95, 0.15, 0.75)
AMBER = (1.00, 0.60, 0.15)
VIOLET = (0.55, 0.30, 1.00)
MOON = (0.60, 0.75, 1.00)
ROCK = (0.42, 0.40, 0.45)
FLOOR = (0.50, 0.46, 0.42)

# Emission strength per crystal color. These follow the coder's first render: magenta has many exposed
# faces, so at 6 it tinted the whole cave. Teal has few faces, so it needs more.
EMIT = {TEAL: 12.0, MAGENTA: 2.0, AMBER: 4.0}
MOON_EMIT = 15.0
# A crystal absorbs the channels its color lacks. Per Blender unit, so it does not depend on grid size.
DENSITY, BASE = 6.0, 0.4


def tag(obj, kind, color=(0, 0, 0), emit=(0, 0, 0), sigma=(0, 0, 0)):
    obj["lf_kind"] = kind
    obj["lf_color"] = list(color)
    obj["lf_emit"] = list(emit)
    obj["lf_sigma"] = list(sigma)
    obj.data.materials.append(material(kind, color, emit))
    return obj


_materials = {}


def material(kind, color, emit):
    """A viewport and Eevee look only. The voxelizer ignores materials and reads the custom properties."""
    key = (kind, tuple(color), tuple(emit))
    if key in _materials:
        return _materials[key]
    m = bpy.data.materials.new(f"{kind}_{len(_materials)}")
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = 0.9 if kind == "rock" else 0.15
    if kind == "emit":
        strength = max(emit)
        p.inputs["Emission Color"].default_value = (*[e / strength for e in emit], 1)
        p.inputs["Emission Strength"].default_value = strength
    if kind == "crystal":
        p.inputs["Transmission Weight"].default_value = 1.0
    if kind == "air":
        m.diffuse_color = (1, 1, 1, 0.05)
    _materials[key] = m
    return m


def mesh_object(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def blob(name, center, radii, amp, freq, subdiv=5, seed=0):
    """A closed ellipsoid with its surface pushed in and out by noise."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    off = Vector((seed * 13.1, seed * 7.7, seed * 3.3))
    for v in bm.verts:
        n = v.co.normalized()
        p = Vector((n.x * radii[0], n.y * radii[1], n.z * radii[2]))
        p += n * amp * noise.noise(p * freq + off)
        v.co = Vector(center) + p
    return mesh_object(name, bm)


def spike(name, base, direction, radius, length, sides):
    """A cone from base along direction: a stalactite or stalagmite."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=radius, radius2=0.0, depth=length)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, length / 2))
    return place(mesh_object(name, bm), base, direction)


def crystal_mesh(name, radius, length, tip=0.3):
    """A hexagonal prism with a pointed tip, along +z from the origin."""
    bm = bmesh.new()
    shaft = length * (1 - tip)
    # The base starts below the origin, so the crystal stays rooted in the rock it grows from.
    low = [bm.verts.new((radius * math.cos(a), radius * math.sin(a), -radius))
           for a in (k * math.pi / 3 for k in range(6))]
    high = [bm.verts.new((v.co.x, v.co.y, shaft)) for v in low]
    apex = bm.verts.new((0, 0, length))
    bm.faces.new(list(reversed(low)))
    for k in range(6):
        j = (k + 1) % 6
        bm.faces.new((low[k], low[j], high[j], high[k]))
        bm.faces.new((high[k], high[j], apex))
    return mesh_object(name, bm)


def place(obj, base, direction):
    obj.location = base
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector(direction).normalized().to_track_quat("Z", "Y")
    return obj


def tilt(rng, normal, spread):
    """A direction within about `spread` degrees of normal."""
    n = Vector(normal).normalized()
    e = Euler([math.radians(rng.uniform(-spread, spread)) for _ in range(3)])
    d = n.copy()
    d.rotate(e)
    return d


def cluster(name, rng, base, normal, count, radius, length, kind, color):
    out = []
    for k in range(count):
        jitter = Vector([rng.uniform(-1, 1) for _ in range(3)]) * radius * 1.2
        r = rng.uniform(*radius_range(radius))
        ln = rng.uniform(*length)
        obj = place(crystal_mesh(f"{name}_{k}", r, ln), Vector(base) + jitter, tilt(rng, normal, 35))
        if kind == "emit":
            tag(obj, "emit", color, emit=[c * EMIT[color] for c in color])
        else:
            sigma = [DENSITY * (1 - c) + BASE for c in color]
            tag(obj, "crystal", color, sigma=sigma)
        out.append(obj)
    return out


def radius_range(r):
    return (0.7 * r, 1.3 * r)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng = random.Random(SEED)
    scene = bpy.context.scene
    scene["lf_domain"] = DOMAIN

    # Rock fills the domain everywhere except where an "air" object carves it out.
    # The cave pokes through the y = 0 face, which leaves an open mouth for the camera.
    # At the floor height (z = 1.3) the cave spans about x 1.3 to 6.7 and y 0.1 to 6.7.
    # Anything placed outside that ends up buried in rock.
    tag(blob("cave", (4.0, 3.4, 3.4), (3.6, 4.4, 3.2), 0.35, 0.6, seed=1), "air")
    # A shaft up through the ceiling, with a cool light at the top: moonlight.
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.65, radius2=0.65, depth=2.4)
    shaft = mesh_object("shaft", bm)
    shaft.location = (5.0, 4.8, 7.0)
    tag(shaft, "air")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.7, radius2=0.7, depth=0.4)
    moon = mesh_object("moon", bm)
    moon.location = (5.0, 4.8, 7.85)
    tag(moon, "emit", MOON, emit=[c * MOON_EMIT for c in MOON])

    # A flat floor, so crystals and rocks have somewhere level to sit.
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    floor = mesh_object("floor", bm)
    floor.location, floor.scale = (4.0, 4.0, 0.65), (DOMAIN, DOMAIN, 1.3)
    tag(floor, "rock", FLOOR)

    for k, (c, r) in enumerate([((1.6, 3.0, 1.4), 0.55), ((6.4, 3.6, 1.3), 0.7),
                                ((2.6, 5.6, 1.4), 0.6), ((5.6, 5.4, 1.2), 0.45)]):
        tag(blob(f"boulder_{k}", c, (r * 1.3, r, r * 0.8), 0.15, 2.0, subdiv=3, seed=10 + k), "rock", ROCK)

    for k in range(9):
        base = (rng.uniform(1.8, 6.2), rng.uniform(2.0, 6.2), 6.9)
        if math.dist(base[:2], (5.0, 4.8)) < 1.0:
            continue  # keep the moonlight shaft clear
        spike(f"stalactite_{k}", base, (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), -1),
              rng.uniform(0.25, 0.45), rng.uniform(0.8, 1.8), 7)
    for k in range(6):
        base = (rng.uniform(1.8, 6.2), rng.uniform(3.0, 6.0), 1.1)
        spike(f"stalagmite_{k}", base, (0, 0, 1), rng.uniform(0.25, 0.4), rng.uniform(0.6, 1.4), 7)
    for obj in bpy.data.objects:
        if obj.name.startswith("stala"):
            tag(obj, "rock", ROCK)

    # The crystals. Bright ones emit. The rest are translucent: they tint the light passing
    # through them, and once the bounce lands they glow from within near a bright crystal.
    cluster("teal_core", rng, (2.4, 4.0, 1.3), (0.2, -0.2, 1), 3, 0.18, (0.5, 0.9), "emit", TEAL)
    cluster("teal", rng, (2.4, 4.0, 1.3), (0.3, -0.3, 1), 7, 0.32, (1.2, 2.6), "crystal", TEAL)
    cluster("magenta_wall", rng, (7.1, 5.0, 3.0), (-1, -0.2, 0.4), 5, 0.28, (0.9, 1.8), "emit", MAGENTA)
    cluster("amber", rng, (3.6, 5.4, 1.3), (0.1, -0.4, 1), 4, 0.2, (0.6, 1.3), "emit", AMBER)
    cluster("violet_hang", rng, (3.6, 4.4, 6.7), (0, 0, -1), 6, 0.28, (0.8, 1.8), "crystal", VIOLET)
    cluster("magenta_front", rng, (5.5, 2.4, 1.3), (-0.2, -0.3, 1), 5, 0.28, (0.9, 2.0), "crystal", MAGENTA)
    for k, (base, normal, color) in enumerate([((4.6, 6.0, 1.3), (0, -1, 1), TEAL),
                                               ((1.0, 4.6, 3.0), (1, 0, 0.3), AMBER),
                                               ((5.9, 1.6, 1.3), (-0.3, 0, 1), TEAL),
                                               ((4.0, 7.4, 4.5), (0, -1, 0.2), MAGENTA)]):
        cluster(f"seed_{k}", rng, base, normal, 1, 0.16, (0.4, 0.8), "emit", color)

    # The renderer's camera looks +z (Blender +y) with a 50 degree field of view. Only its eye moves.
    # This eye sits close to the mouth and low, so the frame shows the inside of the cave and the floor.
    # voxelize.py stores it in the .npz as `eye`, in voxel units: (32, 20, -20) at 64.
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    bpy.context.collection.objects.link(cam)
    cam.location = (DOMAIN / 2, -2.5, 2.5)
    cam.rotation_euler = (math.pi / 2, 0, 0)
    cam.data.angle = math.radians(50)
    scene.camera = cam
    scene.render.resolution_x = scene.render.resolution_y = 512
    world = bpy.data.worlds.new("world")
    world.color = (0.005, 0.005, 0.01)
    scene.world = world

    # Air objects are carving tools, so they stay hidden in renders.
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
