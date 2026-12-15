"""Tagging helpers for scenes built in Blender and read by voxelize.py.

Each object carries custom properties that voxelize.py reads. Nothing here depends on the grid size,
so the same .blend can be voxelized at 64, 96 or 128 per axis.
  lf_kind:  "air" (carves space out of the solid domain), "rock", "shell" (rock, voxelized from the surface, for open meshes),
            "crystal" (translucent) or "emit"
  lf_color: albedo, which is the scattering color for crystals
  lf_emit:  emitted radiance (r, g, b), already multiplied by strength
  lf_sigma: extinction per Blender unit (r, g, b), only for crystals
"""

import bpy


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
