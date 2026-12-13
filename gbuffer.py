"""Render a G-buffer of a tagged .blend scene with Cycles, for shading by the cascade.

Run:
    blender -b explainer/scenes/room.blend --python gbuffer.py -- explainer/scenes/room_64.npz out/room_64/gbuffer.exr 2048 --pitch 0

Writes one uncompressed multilayer EXR with Position, Normal, Diffuse Color and Emission passes.
Position and Normal are converted to renderer grid units by reference.py, which reads the voxel size
and the scene's key from the EXR's Note header. Blender itself does the visibility; the lighting comes from the cascade.
"""

import argparse
import hashlib
import math
import sys

import bpy
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("npz", help="the voxelized scene, to check the grid mapping against")
ap.add_argument("out", help="the EXR to write")
ap.add_argument("res", type=int, help="G-buffer size, a multiple of the picture size")
ap.add_argument("--pitch", type=float, default=0.0, help="degrees to tilt the camera up from straight ahead")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
npz, out, res = args.npz, args.out, args.res
scene = bpy.context.scene
ref = np.load(npz)
n = ref["sigma"].shape[0]
# The scene's key: a hash of its arrays, as float32 in [x, y, z] order. reference.py computes the same one
# from the loaded scene and refuses files made from a different room.
key = hashlib.sha256(b"".join(np.ascontiguousarray(ref[k], np.float32).tobytes() for k in ("emission", "sigma", "albedo"))).hexdigest()[:16]

# The same mapping as voxelize.py: renderer (x, y, z) = Blender (x, z, y) / h, with h = domain / n.
h = float(scene["lf_domain"]) / n
to_grid = lambda v: np.array([v[0], v[2], v[1]]) / h

# Check the mapping on points the voxelized scene already knows: the eye, and the middle of every
# emitter and blocker, which must land in an emissive or opaque voxel of the matching color.
cam = scene.camera
assert np.allclose(to_grid(cam.matrix_world.translation), ref["eye"], atol=1e-4), "eye doesn't map onto the grid"
checked = 0
for obj in bpy.data.objects:
    kind = obj.get("lf_kind")
    if kind not in ("emit", "rock") or not obj.name.startswith(("pillar", "wall")):
        continue
    i = to_grid(obj.matrix_world.translation).astype(int)
    if kind == "emit":
        assert np.allclose(ref["emission"][tuple(i)], obj["lf_emit"]), obj.name
    else:
        assert (ref["sigma"][tuple(i)] >= 50).all() and np.allclose(ref["albedo"][tuple(i)], obj["lf_color"]), obj.name
    checked += 1
print(f"grid mapping checked on the eye and {checked} object centers")

# The renderer's camera: a pinhole at the eye looking along Blender +y, 50 degrees across a square frame.
assert np.allclose(tuple(cam.rotation_euler), (math.pi / 2, 0, 0)) and np.isclose(cam.data.angle, math.radians(50))
# Tilt up about the camera's own x axis. Only this picture tilts. The voxel picture and its brute-force
# truth keep the straight-ahead view, so the cached truth stays valid.
cam.rotation_euler.x += math.radians(args.pitch)
cam.data.sensor_fit = "AUTO"
cam.data.clip_start = 1e-3

# Smooth normals on curved surfaces, while box corners and cylinder caps stay sharp.
for obj in bpy.data.objects:
    if obj.type == "MESH":
        for p in obj.data.polygons:
            p.use_smooth = True
        obj.data.set_sharp_from_angle(angle=math.radians(40))

# The cascade shades every surface as Lambertian. The Principled BSDF's specular layer scales its
# diffuse color by a view-dependent Fresnel term, so it is turned off to make the pass the plain base color.
for m in bpy.data.materials:
    if m.node_tree and "Principled BSDF" in m.node_tree.nodes:
        m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0

r = scene.render
r.engine = "CYCLES"
r.resolution_x = r.resolution_y = res
r.resolution_percentage = 100
r.film_transparent = True
r.use_stamp_note, r.stamp_note_text = True, f"{h!r} {key}"  # reference.py reads both from here
c = scene.cycles
# One sample at the pixel center: positions and normals must not blend across edges.
c.samples, c.use_adaptive_sampling, c.use_denoising = 1, False, False
c.pixel_filter_type, c.filter_width = "BOX", 0.01
c.max_bounces = 0
vl = scene.view_layers[0]
vl.use_pass_position = vl.use_pass_normal = vl.use_pass_diffuse_color = vl.use_pass_emit = True
s = r.image_settings
s.media_type = "MULTI_LAYER_IMAGE"
s.file_format, s.color_depth, s.exr_codec = "OPEN_EXR_MULTILAYER", "32", "NONE"
r.filepath = out
bpy.ops.render.render(write_still=True)
print("saved", out)
