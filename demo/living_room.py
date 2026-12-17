"""Export the living room for the demo app: a static base grid, plus each movable piece of furniture as its own
voxel sprite, so the app can slide the pieces around. Run from the repo root:

    blender -b out/living_room/living_room_voxels.blend --python demo/living_room.py -- 64 out/demo/living_room [--sky 3]

--sky multiplies the daylight, the glowing panel outside the window, after the check against the npz.

The app's contact rays trace a fine grid of the same room, which must follow the pieces as they move:

    blender -b out/living_room/living_room_voxels.blend --python demo/living_room.py -- 512 out/demo/living_room_fine.bin --fine

That writes one byte per fine voxel, x fastest: bit 0 is set where the base room is opaque, bits 1 to 6 hold the
piece that owns the voxel (1 + its index in PIECES), or 0, and bit 7 is set where the voxel emits. The app stamps
each piece in at its moved place, and gives an emitting fine voxel the light of the emitting room voxel nearest it.

It writes <prefix>.bin and <prefix>.json:
  - The base grid is the room with every movable piece left out: its emission, then its albedo, each n^3 float32
    RGBA with x fastest, as the app's textures are. Albedo's alpha is 1 for solid voxels.
  - Then each piece's sprite: its bounding box of voxels, x fastest, as (albedo, emission) RGBA pairs. A sprite
    voxel with albedo alpha 0 is empty and leaves the base voxel under it alone.
  - The JSON gives each piece's name, its box (lo, size) in the grid, and where its sprite starts, in voxels.

The pass voxelizes every object in voxelize.py's order, so base plus pieces rebuilds explainer/scenes/living_room_64.npz
exactly. The script checks that before writing.

The voxels are only for the lighting. The app draws the meshes themselves, so the script also writes:
  - <prefix>_mesh.bin: every visible triangle's corners as (position, normal, uv), 8 float32 each, in renderer voxel units.
  - <prefix>_tex/: each base color texture as a PNG.
  - In the JSON, "draws": one entry per object and material, with its triangle range, its piece (0 for the fixed room),
    its texture or flat color, whether it emits, whether its texture's alpha cuts it out, and for the room's walls,
    the inner face, so the app can hide whichever walls face the camera.
"""

import os

import json
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, "explainer/scenes")
T = 0.2  # the walls' thickness in living_room_build.py, in meters
from voxelize import ORDER, SOLID, WALL, inside_mask, shell_mask  # noqa: E402

# Each movable piece, and the top-level objects (Blender adds a .001 suffix to some names) that move with it.
PIECES = {
    "sofa": ("sofa_02", "throw_pillows_01"),
    "coffee table": ("modern_coffee_table_01",),
    "armchair": ("modern_arm_chair_01",),
    "side table": ("side_table_01", "ceramic_vase_01"),
    "plant": ("potted_plant_01",),
    "tall plant": ("potted_plant_02",),
    "shelves": ("wooden_display_shelves_01",),
}


# Objects drawn but never voxelized. The rug is a 1 cm box, which would become a whole voxel layer at 12.5 cm per
# voxel: a raised slab in the lighting, with the snapped query points and the contact rays starting on top of it.
THIN = ("rug",)


def voxelized(obj):
    return "lf_kind" in obj and root(obj).name.split(".")[0] not in THIN


def root(obj):
    while obj.parent:
        obj = obj.parent
    return obj


def piece_of(obj):
    name = root(obj).name
    for i, prefixes in enumerate(PIECES.values()):
        if any(name.split(".")[0] == p for p in prefixes):
            return i + 1
    return 0


def voxelize(n):
    """voxelize.py's pass, keeping which piece wrote each voxel last (0 for the base), and the base on its own."""
    h = float(bpy.context.scene["lf_domain"]) / n
    sigma = np.full((n, n, n), SOLID, np.float32)
    albedo = np.broadcast_to(np.array(WALL, np.float32), (n, n, n, 3)).copy()
    emission = np.zeros((n, n, n, 3), np.float32)
    owner = np.zeros((n, n, n), np.int32)
    base = [sigma.copy(), albedo.copy(), emission.copy()]
    for obj in sorted((o for o in bpy.data.objects if voxelized(o)), key=lambda o: ORDER[o["lf_kind"]]):
        kind = obj["lf_kind"]
        assert kind != "crystal", "the app has no translucent voxels"
        m = (shell_mask if kind == "shell" else inside_mask)(obj, n, h)
        s, a, e = (0, 0, 0) if kind == "air" else (SOLID, obj["lf_color"], obj["lf_emit"])
        p = piece_of(obj)
        sigma[m], albedo[m], emission[m], owner[m] = s, a, e, p
        if p == 0:
            base[0][m], base[1][m], base[2][m] = s, a, e
    # Blender [x, y, z] with z up becomes renderer [x, y, z] with y up.
    swap = lambda a: np.ascontiguousarray(a.swapaxes(1, 2))
    c = bpy.context.scene.camera.matrix_world.translation
    return [swap(x) for x in (sigma, albedo, emission, owner, *base)], np.array([c.x, c.z, c.y]) / h


def fine(n):
    """voxelize's pass at a fine size, keeping only what the near-field rays need: where the base is opaque, which
    piece wrote each voxel last, and which voxels emit. Only booleans and bytes, so 512^3 fits in memory.
    The emission itself stays on the room's grid. A mesh's fine voxels often reach into room voxels that the
    coarse pass left empty, like the sky panel's face, so the app can't tell from the room's grid alone which
    fine voxels glow."""
    h = float(bpy.context.scene["lf_domain"]) / n
    base = np.ones((n, n, n), bool)
    owner = np.zeros((n, n, n), np.uint8)
    emits = np.zeros((n, n, n), bool)
    assert len(PIECES) < 64, "a piece's number must fit in bits 1 to 6"
    for obj in sorted((o for o in bpy.data.objects if voxelized(o)), key=lambda o: ORDER[o["lf_kind"]]):
        m = (shell_mask if obj["lf_kind"] == "shell" else inside_mask)(obj, n, h)
        solid, p = obj["lf_kind"] != "air", piece_of(obj)
        # A later object overwrites a voxel, as in voxelize: a piece takes it, and air or the base frees it.
        owner[m] = p if solid else 0
        emits[m] = solid and any(obj["lf_emit"])
        if p == 0:
            base[m] = solid
    code = base.astype(np.uint8) | (owner << 1) | (emits.astype(np.uint8) << 7)
    return np.ascontiguousarray(code.swapaxes(1, 2).transpose(2, 1, 0))


def base_color(mat):
    """The image behind a material's base color, or its flat color, whether its alpha is cut out, its emission,
    and whether it is hidden: the picture frame's glass has alpha 0."""
    p = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat and mat.node_tree else None
    if p is None:
        return None, (0.8, 0.8, 0.8), False, None, False

    def image(sock, depth=0):
        if not sock.is_linked or depth > 6:
            return None
        node = sock.links[0].from_node
        if node.type == "TEX_IMAGE":
            return node.image
        return next((i for i in map(lambda s: image(s, depth + 1), node.inputs) if i), None)

    strength = p.inputs["Emission Strength"].default_value
    emit = tuple(p.inputs["Emission Color"].default_value[:3]) if strength > 0 else None
    alpha = p.inputs["Alpha"]
    hidden = not alpha.is_linked and alpha.default_value < 0.5
    bc = p.inputs["Base Color"]
    # A procedural base color, like the floor's planks, has no image. The voxel albedo stands in for it.
    procedural = bc.is_linked and image(bc) is None
    return image(bc), None if procedural else tuple(bc.default_value[:3]), alpha.is_linked, emit, hidden


def export_meshes(prefix, h):
    """Every visible mesh as triangles in renderer voxel units, grouped by object and material, for the app to draw."""
    dg = bpy.context.evaluated_depsgraph_get()
    os.makedirs(prefix + "_tex", exist_ok=True)
    room = bpy.data.objects["air_room"]
    corners = np.array([room.matrix_world @ v.co for v in room.data.vertices])[:, [0, 2, 1]] / h
    center, half = corners.mean(0), (corners.max(0) - corners.min(0)) / 2
    swap = [0, 2, 1]  # Blender z up to renderer y up
    chunks, draws, saved, first = [], [], {}, 0
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        # The proxies only exist for the voxels, except the glowing panel outside the window, which is the daylight.
        if obj.type != "MESH" or (obj.hide_render and obj.name != "sky_panel"):
            continue
        m = obj.evaluated_get(dg).to_mesh()
        m.calc_loop_triangles()
        nt = len(m.loop_triangles)
        loops = np.empty(nt * 3, np.int32)
        m.loop_triangles.foreach_get("loops", loops)
        mat_idx = np.empty(nt, np.int32)
        m.loop_triangles.foreach_get("material_index", mat_idx)
        vert = np.empty(len(m.loops), np.int32)
        m.loops.foreach_get("vertex_index", vert)
        co = np.empty(len(m.vertices) * 3, np.float32)
        m.vertices.foreach_get("co", co)
        nrm = np.empty(len(m.loops) * 3, np.float32)
        m.corner_normals.foreach_get("vector", nrm)
        uv = np.zeros(len(m.loops) * 2, np.float32)
        if m.uv_layers.active:
            m.uv_layers.active.data.foreach_get("uv", uv)
        M = np.array(obj.matrix_world)
        N = np.array(Matrix(M[:3, :3]).inverted().transposed())
        pos = (co.reshape(-1, 3)[vert] @ M[:3, :3].T + M[:3, 3])[:, swap] / h
        nrm = nrm.reshape(-1, 3) @ N.T
        nrm = (nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-12))[:, swap]
        uv = uv.reshape(-1, 2) * [1, -1] + [0, 1]  # Metal's textures start at the top row
        corner = np.concatenate([pos, nrm, uv], 1).astype(np.float32)
        wall = None
        if obj.get("lf_kind") == "rock":
            # The floor and ceiling slabs reach past the walls. Clip every room box to the room plus the walls'
            # thickness, so nothing pokes out of the cut-away. Clamping corners is exact for axis-aligned boxes.
            pos = pos.clip(corners.min(0) - T / h, corners.max(0) + T / h)
        lo, hi = pos.min(0), pos.max(0)
        if obj.get("lf_kind") == "rock":
            # The room's walls, floor and ceiling. Each faces the room's center along the axis it is farthest out on.
            off = ((lo + hi) / 2 - center) / half
            axis = int(np.abs(off).argmax())
            inward = -float(np.sign(off[axis]))
            wall = {"axis": axis, "sign": inward, "plane": float(hi[axis] if inward > 0 else lo[axis])}
        piece = piece_of(obj)
        for k in np.unique(mat_idx):
            mat = obj.material_slots[k].material if len(obj.material_slots) > k else None
            img, color, cutout, emit, hidden = base_color(mat)
            if hidden:
                continue
            if obj.name == "sky_panel":
                img, emit = None, tuple(obj["lf_emit"])
            elif color is None:
                color = tuple(obj["lf_color"])
            tex = ""
            if img is not None:
                if img.name not in saved:
                    saved[img.name] = os.path.join(prefix + "_tex", f"{len(saved)}.png")
                    img.save(filepath=os.path.abspath(saved[img.name]))
                tex = saved[img.name]
            tri = loops.reshape(-1, 3)[mat_idx == k].ravel()
            chunks.append(corner[tri])
            draws.append({"name": obj.name, "piece": piece, "first": first, "count": len(tri), "texture": tex,
                          "color": list(color), "emit": list(emit) if emit else None, "cutout": cutout, "wall": wall})
            first += len(tri)
        obj.to_mesh_clear()
    np.concatenate(chunks).tofile(prefix + "_mesh.bin")
    print(f"{first // 3} triangles in {len(draws)} draws, {len(saved)} textures")
    return draws


def rgba(rgb, alpha):
    """[x, y, z, 3] and [x, y, z] to float32 RGBA laid out [z][y][x][4], so x runs fastest."""
    return np.concatenate([rgb, alpha[..., None]], -1).astype(np.float32).transpose(2, 1, 0, 3)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    n, prefix = int(args[0]), args[1]
    if "--fine" in args:
        code = fine(n)
        code.tofile(prefix)
        print(f"saved {prefix}, {n}^3: {(code & 1).mean():.3f} base, {(((code >> 1) & 63) > 0).mean():.4f} pieces, {(code >> 7).mean():.4f} emitting")
        sys.exit(0)
    (sigma, albedo, emission, owner, b_sigma, b_albedo, b_emission), eye = voxelize(n)
    ref = np.load("explainer/scenes/living_room_64.npz") if n == 64 else None
    if ref is not None:
        # The npz still has the thin objects, so the check skips the voxels they cover.
        h = float(bpy.context.scene["lf_domain"]) / n
        thin = np.zeros((n, n, n), bool)
        for o in bpy.data.objects:
            if "lf_kind" in o and not voxelized(o):
                thin |= (shell_mask if o["lf_kind"] == "shell" else inside_mask)(o, n, h)
        keep = ~np.ascontiguousarray(thin.swapaxes(1, 2))
        print(f"left out of the grid: {(~keep).sum()} voxels of {', '.join(THIN)}")
        for k, v in (("sigma", sigma), ("albedo", albedo), ("emission", emission)):
            r = ref[k][..., 0] if k == "sigma" else ref[k]
            assert np.array_equal(r[keep], v[keep]), f"{k} differs from living_room_64.npz"
    k = float(args[args.index("--sky") + 1]) if "--sky" in args else 1.0
    sky = np.array(bpy.data.objects["sky_panel"]["lf_emit"], np.float32)
    for e in (emission, b_emission):
        e[(e == sky).all(-1)] *= k
    parts = [rgba(b_emission, np.zeros_like(b_sigma)), rgba(b_albedo, b_sigma > 0)]
    pieces, at = [], 0
    for i, name in enumerate(PIECES, 1):
        idx = np.argwhere(owner == i)
        lo, hi = idx.min(0), idx.max(0) + 1
        box = tuple(slice(l, h) for l, h in zip(lo, hi))
        mine = owner[box] == i
        sprite = np.stack([rgba(albedo[box], mine), rgba(emission[box], np.zeros_like(mine, float))], -2)
        parts.append(sprite)
        pieces.append({"name": name, "lo": lo.tolist(), "size": (hi - lo).tolist(), "offset": at})
        at += mine.size
        print(f"{name:14s} {mine.sum():6d} voxels in a {(hi - lo).tolist()} box at {lo.tolist()}")
    air = np.argwhere(sigma == 0)
    draws = export_meshes(prefix, float(bpy.context.scene["lf_domain"]) / n)
    for d in draws:
        if d["name"] == "sky_panel":
            d["emit"] = [x * k for x in d["emit"]]
    meta = {"n": n, "draws": draws, "eye": eye.tolist(), "pieces": pieces, "scale": float(emission.max()),
            "room": {"lo": air.min(0).tolist(), "hi": (air.max(0) + 1).tolist()}}
    np.concatenate([p.ravel() for p in parts]).tofile(prefix + ".bin")
    json.dump(meta, open(prefix + ".json", "w"), indent=1)
    print(f"saved {prefix}.bin and .json" + (", base plus pieces matches living_room_64.npz, but for the thin objects" if ref is not None else ""))
