"""Build a furnished living room in Blender from Poly Haven models, and render it from a few cameras.

This is a look-development scene for marketing shots. It is not voxelized yet.

Run:
    blender -b --python explainer/scenes/living_room_build.py -- out/living_room

Or tag it for the voxelizer and save it without rendering, then voxelize it like any tagged scene:
    blender -b --python explainer/scenes/living_room_build.py -- out/living_room --voxels
    blender -b out/living_room/living_room_voxels.blend --python explainer/scenes/voxelize.py -- 64 explainer/scenes/living_room_64.npz

The models come from Poly Haven (CC0) as 1k glTF files in out/room_assets/<name>/<name>_1k.gltf.
They are in meters, with the origin at the bottom center, and they face -y.
The room uses the same 8 unit domain as room_build.py, with one unit equal to one meter.
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ASSETS = "out/room_assets"
FLOOR = 0.25  # top of the floor slab
CEIL = FLOOR + 2.5  # underside of the ceiling
X0, X1 = 2.0, 6.2  # inside faces of the left and right walls
Y0, Y1 = 1.9, 6.5  # inside faces of the front and back walls
T = 0.2  # wall thickness
WIN = (3.2, 5.2, 0.9, 2.2)  # window in the left wall: y from, y to, sill height, top height (above the floor)

# Palette: crimson dawn. Blush walls, a crimson accent wall, plum rug, rose sofa, afternoon sun.
WALL_COLOR = (0.86, 0.76, 0.72)
ACCENT_WALL = (0.40, 0.17, 0.15)  # muted brick red behind the sofa
WOOD = ((0.42, 0.25, 0.13), (0.30, 0.17, 0.08))  # two plank tones
RUG_COLOR = (0.76, 0.66, 0.48)  # earthy cream
PILLOW_COLOR = (0.82, 0.74, 0.60)  # cream
ART = "out/room_assets/art/cypresses.jpg"  # Van Gogh, Cypresses, 1889. Public domain, from the Met.


def material(name, color, rough=0.6, emit=None):
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    if emit:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1)
        bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def wood_floor():
    """Planks from a brick texture in world space, so they line up across the whole floor."""
    mat = material("floor", WOOD[0], 0.35)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    pos = nodes.new("ShaderNodeNewGeometry")
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.37
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.4
    brick.inputs["Row Height"].default_value = 0.18
    brick.inputs["Mortar Size"].default_value = 0.004
    brick.inputs["Color1"].default_value = (*WOOD[0], 1)
    brick.inputs["Color2"].default_value = (*WOOD[1], 1)
    brick.inputs["Mortar"].default_value = (0.08, 0.04, 0.02, 1)
    links.new(pos.outputs["Position"], brick.inputs["Vector"])
    links.new(brick.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    return mat


def unlink(tree, socket, value):
    """Cut whatever texture drives a shader input and set it to a fixed value."""
    for link in list(socket.links):
        tree.links.remove(link)
    socket.default_value = value


def box(name, lo, hi, mat):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    lo, hi = Vector(lo), Vector(hi)
    obj.location, obj.scale = (lo + hi) / 2, hi - lo
    me.materials.append(mat)
    return obj


def place(name, xy, rot_z=0.0, z=FLOOR, scale=1.0):
    """Import one Poly Haven model and put its bottom center at (x, y, z), turned rot_z degrees."""
    path = os.path.join(ASSETS, name, f"{name}_1k.gltf")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
    root.location = (xy[0], xy[1], z)
    root.rotation_euler = (0, 0, math.radians(rot_z))
    root.scale = (scale, scale, scale)
    return root


def shell():
    wall = material("wall", WALL_COLOR, 0.9)
    box("floor", (0, 0, 0), (8, 8, FLOOR), wood_floor())
    box("ceiling", (X0 - T, Y0 - T, CEIL), (X1 + T, Y1 + T, CEIL + T), wall)
    box("wall_back", (X0 - T, Y1, FLOOR), (X1 + T, Y1 + T, CEIL), material("accent_wall", ACCENT_WALL, 0.9))
    box("wall_front", (X0 - T, Y0 - T, FLOOR), (X1 + T, Y0, CEIL), wall)
    box("wall_right", (X1, Y0, FLOOR), (X1 + T, Y1, CEIL), wall)
    # The left wall is four pieces around the window opening.
    ya, yb, za, zb = WIN[0], WIN[1], FLOOR + WIN[2], FLOOR + WIN[3]
    box("wall_left_front", (X0 - T, Y0, FLOOR), (X0, ya, CEIL), wall)
    box("wall_left_back", (X0 - T, yb, FLOOR), (X0, Y1, CEIL), wall)
    box("wall_left_sill", (X0 - T, ya, FLOOR), (X0, yb, za), wall)
    box("wall_left_head", (X0 - T, ya, zb), (X0, yb, CEIL), wall)
    window(ya, yb, za, zb)
    box("rug", (2.9, 3.7, FLOOR), (5.3, 5.9, FLOOR + 0.01), material("rug", RUG_COLOR, 1.0))


def window(ya, yb, za, zb):
    """A slim black aluminium frame set in the opening, with a wooden ledge inside for trinkets."""
    frame = material("window_frame", (0.03, 0.03, 0.03), 0.35)
    f, d = 0.05, 0.07  # frame profile: face width, depth through the wall
    x0, x1 = X0 - T / 2 - d / 2, X0 - T / 2 + d / 2
    box("frame_bottom", (x0, ya, za), (x1, yb, za + f), frame)
    box("frame_top", (x0, ya, zb - f), (x1, yb, zb), frame)
    box("frame_front", (x0, ya, za), (x1, ya + f, zb), frame)
    box("frame_back", (x0, yb - f, za), (x1, yb, zb), frame)
    ym = (ya + yb) / 2  # one slim mullion: two tall panes
    box("mullion", (x0, ym - 0.02, za), (x1, ym + 0.02, zb), frame)
    # The ledge sits in the inner half of the reveal and sticks 0.18 m into the room, a little wider than the opening.
    box("ledge", (X0 - T / 2 + d / 2, ya - 0.08, za - 0.04), (X0 + 0.18, yb + 0.08, za), material("ledge", (0.62, 0.45, 0.30), 0.4))
    return za  # top of the ledge


def furnish():
    # Trinkets on the window ledge, turned to face into the room (+x).
    sill, x = FLOOR + WIN[2], X0 - 0.02
    place("potted_plant_04", (x, 3.3), 90, sill)
    place("carved_wooden_elephant", (x, 3.7), 70, sill)
    place("ceramic_vase_03", (x, 4.45), 90, sill)
    place("alarm_clock_01", (x, 4.8), 110, sill)
    place("brass_vase_01", (x, 5.05), 90, sill, scale=0.55)
    sofa = place("sofa_02", (4.1, Y1 - 0.6), scale=1.25)  # scaled up to sit in proportion with the armchair  # the leather texture is near black
    place("throw_pillows_01", (4.1, Y1 - 0.65), z=FLOOR + 0.47)
    tree = bpy.data.materials["throw_pillows_01"].node_tree  # plain cream, keeping the fabric bump
    unlink(tree, next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"], (*PILLOW_COLOR, 1))
    place("modern_coffee_table_01", (4.1, 4.5), rot_z=90, scale=1.15)
    place("modern_arm_chair_01", (5.45, 4.85), rot_z=-73)
    # The sofa gets the armchair's black leather, so the two read as a set.
    leather = bpy.data.materials["modern_arm_chair_01_pillow"]
    # Charcoal, not the texture's near black. The grain stays, through the normal and roughness maps.
    tree = leather.node_tree
    unlink(tree, next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"], (0.09, 0.09, 0.095, 1))
    for obj in sofa.children_recursive:
        if obj.type == "MESH":
            obj.data.materials.clear()
            obj.data.materials.append(leather)  # beside the sofa, turned toward the coffee table
    place("side_table_01", (2.6, Y1 - 0.4))
    place("ceramic_vase_01", (2.6, Y1 - 0.4), z=FLOOR + 0.55)
    place("wooden_display_shelves_01", (X0 + 0.6, Y0 + 0.2), rot_z=90)  # flat on the front wall, in the corner left of the window
    place("potted_plant_01", (X1 - 0.45, Y1 - 0.45))
    place("potted_plant_02", (X1 - 0.45, Y0 + 1.6))
    place("hanging_picture_frame_01", (4.1, Y1 - 0.02), z=FLOOR + 1.85)
    # The model ships with a placeholder card. Swap in a real painting, and hide the glass, which renders dark.
    art = bpy.data.materials["hanging_picture_frame_01_artwork"].node_tree
    bsdf = next(n for n in art.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].links[0].from_node.image = bpy.data.images.load(os.path.abspath(ART))
    unlink(art, bsdf.inputs["Metallic"], 0.0)  # the card's metallic map would make the canvas render black
    unlink(art, bsdf.inputs["Roughness"], 0.8)
    glass = bpy.data.materials["hanging_picture_frame_01_glass"].node_tree
    unlink(glass, next(n for n in glass.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"], 0.0)
    lamp = place("modern_ceiling_lamp_01", (4.1, 3.9), z=CEIL - 1.17)  # top is 1.17 above origin. Toward the front, so it hangs above the painting in the sofa shot.
    bulb = material("bulb", (1, 1, 1), emit=(1.0, 0.78, 0.5))
    bulb.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 30.0
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.06, location=(4.1, 3.9, CEIL - 0.9))
    bpy.context.object.data.materials.append(bulb)
    return lamp


def lights():
    world = bpy.data.worlds.new("sky")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.55, 0.7, 1.0, 1)
    bg.inputs["Strength"].default_value = 1.5
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    bpy.context.collection.objects.link(sun)
    sun.data.energy = 14.0
    sun.data.color = (1.0, 0.9, 0.75)
    sun.data.angle = math.radians(1.5)
    # Low afternoon sun from the left, so a bright patch falls across the floor and the rug.
    sun.rotation_euler = (math.radians(58), 0, math.radians(-110))


CAMERAS = {
    # name: (eye, look-at, horizontal field of view in degrees)
    "wide": ((6.0, 2.05, 1.55), (2.8, 5.8, 1.0), 80),
    "sofa": ((4.1, 2.1, 1.1), (4.1, 6.0, 1.0), 65),
    "window": ((5.3, 6.2, 1.7), (2.0, 3.8, 1.2), 70),
    "low": ((3.4, 2.1, 0.6), (4.8, 5.6, 0.9), 75),
}


def camera(name, eye, at, fov):
    cam = bpy.data.objects.new(f"cam_{name}", bpy.data.cameras.new(name))
    bpy.context.collection.objects.link(cam)
    cam.location = eye
    cam.rotation_euler = (Vector(at) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    cam.data.angle = math.radians(fov)
    return cam


def render(out):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.samples = 256
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 1.0
    os.makedirs(out, exist_ok=True)
    for name, spec in CAMERAS.items():
        scene.camera = camera(name, *spec)
        scene.render.filepath = os.path.join(out, f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", scene.render.filepath)


SKY_EMIT = [c * 4.0 for c in (1.0, 0.92, 0.80)]  # warm daylight. Strengths are first guesses, for the coder to tune.
BULB_EMIT = [c * 8.0 for c in (1.0, 0.78, 0.50)]


def albedo(obj):
    """One albedo for a mesh: each material's flat base color or the mean of its base color texture, weighted by faces."""
    total, weight = np.zeros(3), 0
    for i, slot in enumerate(obj.material_slots):
        faces = sum(p.material_index == i for p in obj.data.polygons)
        if not faces or not slot.material:
            continue
        base = next(n for n in slot.material.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"]
        if base.links and base.links[0].from_node.type == "TEX_IMAGE":
            px = np.array(base.links[0].from_node.image.pixels[:], np.float32).reshape(-1, 4)[:, :3]
            color = px.mean(0) ** 2.2  # the textures are sRGB, the renderer wants linear
        else:
            color = np.array(base.default_value[:3])
        total, weight = total + faces * color, weight + faces
    return (total / weight).tolist() if weight else [0.5, 0.5, 0.5]


def tag_for_voxels():
    """Add the lf_* tags voxelize.py reads (see scene_tags.py). The domain starts solid, so the room is carved out as air."""
    def tag(obj, kind, color=(0, 0, 0), emit=(0, 0, 0)):
        obj["lf_kind"], obj["lf_color"], obj["lf_emit"], obj["lf_sigma"] = kind, list(color), list(emit), [0, 0, 0]
        return obj

    bpy.context.scene["lf_domain"] = 8.0
    # The walls and floor are closed boxes. The downloaded models are open meshes, and so are thin boxes like the rug
    # and the ledge, so those are voxelized from their surface.
    for obj in list(bpy.data.objects):
        if obj.type == "MESH":
            closed = obj.parent is None and min(obj.dimensions) > 0.15
            tag(obj, "rock" if closed else "shell", albedo(obj))
    plain = material("voxel_proxy", (1, 1, 1))
    ya, yb, za, zb = WIN[0], WIN[1], FLOOR + WIN[2], FLOOR + WIN[3]
    proxies = [
        tag(box("air_room", (X0, Y0, FLOOR), (X1, Y1, CEIL), plain), "air"),
        tag(box("air_window", (X0 - T - 0.01, ya, za), (X0, yb, zb), plain), "air"),
        # The renderer has no sun or sky, only emitters, so a glowing panel just outside the window stands in for daylight.
        tag(box("sky_panel", (X0 - T - 0.3, ya, za), (X0 - T, yb, zb), plain), "emit", (1, 1, 1), SKY_EMIT),
        # The real bulb is smaller than a voxel, so a voxel-sized emitter stands in for it.
        tag(box("bulb_proxy", (4.0, 3.8, CEIL - 1.0), (4.2, 4.0, CEIL - 0.8), plain), "emit", (1, 1, 1), BULB_EMIT),
    ]
    for obj in proxies:
        obj.hide_render = True
        obj.display_type = "WIRE"
    # The renderer's camera always looks along Blender +y, 50 degrees across. Its eye is the sofa shot's.
    cam = camera("renderer", CAMERAS["sofa"][0], (0, 0, 0), 50)
    cam.rotation_euler = (math.pi / 2, 0, 0)
    bpy.context.scene.camera = cam


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    out = args[0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shell()
    furnish()
    lights()
    if "--voxels" in args:
        tag_for_voxels()
        bpy.context.view_layer.update()  # so matrix_world is current in the saved file
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.abspath(out), "living_room_voxels.blend"))
    else:
        render(out)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.abspath(out), "living_room.blend"))
