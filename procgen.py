"""Procedural rooms for training a general model, voxelized directly in numpy.

generate(family, seed, n) returns (scene, params). The scene has the same keys and layout as
scene.load_npz: emission, sigma and albedo as (n, n, n, 3) float tensors indexed [x, y, z], plus eye.
y is up, and the camera looks along +z. params holds what made the room, as plain lists and numbers.

Every room is a closed box with 1-voxel walls, floor and ceiling. Inside go vertical emissive pillars
(cylinders from floor to ceiling) and blockers (boxes standing on the floor, no emission).
Sizes are given at 32^3 and scale with n.

Families, one per rung of the ladder in notes/step4-general-model-plan.md:
    rung1  an empty box plus one glowing block at a random position, with a fixed color and brightness
    rung2  the fixed layout, with each pillar randomly on or off, and a random color and brightness
    rung3  the fixed pillars with their fixed lights, plus a random set of blockers
    rung4  everything random
    wide   everything the decoder has to read, varied: see wide()
    chairs a wide room with 2 to 6 chairs from FromThinAir standing on its floor (see procgen_chairs.py),
           lit by the living room's kinds of light as well: windows, pendants and lamps

generate's tables and sun add to a wide or chairs room, from the same random stream after everything else, so a
room drawn without them is exactly as before:
    tables  1 to 3 low, wide pieces on the floor: coffee tables, low shelves and benches (see tables())
    sun     a directional sun through one of the room's windows, for a room that has one (see sun())
"""

import numpy as np
import torch

from scene import SOLID

FAMILIES = ("rung1", "rung2", "rung3", "rung4", "wide", "chairs")  # new families go last: the index seeds the rng
WALL, FLOOR, CEILING = (0.6, 0.6, 0.62), (0.5, 0.5, 0.52), (0.75, 0.75, 0.75)
BLOCK_LIGHT = (3.0, 2.1, 1.2)  # rung 1's fixed glow, the hero room's warm pillar
# Rung 1's block side at 32^3. A 3^3 block spans about one direction texel at every level,
# so it flickers between probes and blotches the walls. At 5^3 each texel sees it through 2-3 rays.
BLOCK_SIDE = 5
LAYOUT_SEED = 0  # rungs 2 and 3 share the layout that rung 4 draws with this seed


def light(rng):
    """A random glow: a color with its largest channel at 1, times a brightness from 1 to 4."""
    c = rng.uniform(0.2, 1.0, 3)
    return (c / c.max() * rng.uniform(1.0, 4.0)).round(3).tolist()


def pillars(rng, n, count):
    """Non-overlapping pillars as [cx, cz, radius], clear of the walls and of the camera's end."""
    s, out = n / 32, []
    for _ in range(200):
        if len(out) == count:
            break
        r = rng.uniform(1.2, 2.5) * s
        # A pillar keeps a voxel of empty space to the walls, and stays out of the first quarter in z,
        # so the camera at the front never starts inside or right against one.
        cx, cz = rng.uniform(1 + r + s, n - 1 - r - s), rng.uniform(n / 4 + r, n - 1 - r - s)
        if all(np.hypot(cx - x, cz - z) > r + rr + 2 * s for x, z, rr in out):
            out.append([cx, cz, r])
    return [[round(v, 3) for v in p] for p in out]


def blockers(rng, n, count, pills):
    """Boxes on the floor as [x0, z0, x1, z1, height, r, g, b], in whole voxels, clear of the pillars."""
    s, out = n / 32, []
    for _ in range(200):
        if len(out) == count:
            break
        w, d = rng.integers(round(2 * s), round(7 * s) + 1, 2)
        h = int(rng.integers(round(3 * s), round(14 * s) + 1))
        x0 = int(rng.integers(1, n - 1 - w + 1))
        z0 = int(rng.integers(n // 4, n - 1 - d + 1))
        x1, z1 = x0 + int(w), z0 + int(d)
        # Keep a voxel of space between a blocker and any pillar, so a blocker never swallows a light.
        if all(np.hypot(np.clip(cx, x0, x1) - cx, np.clip(cz, z0, z1) - cz) > r + s for cx, cz, r in pills):
            alb = rng.uniform(0.3, 0.8) * rng.uniform(0.85, 1.0, 3)
            out.append([x0, z0, x1, z1, h] + alb.round(3).tolist())
    return out


def paint(n, pills, lights, blocks, glow_box=None):
    sigma, emission, albedo = (np.zeros((n, n, n, 3), np.float32) for _ in range(3))
    solid = np.full(3, SOLID, np.float32)
    # The shell: walls on x and z, floor at y = 0 and ceiling at y = n - 1.
    for sl, alb in (((0,), WALL), ((n - 1,), WALL), ((slice(None), 0), FLOOR), ((slice(None), n - 1), CEILING),
                    ((slice(None), slice(None), 0), WALL), ((slice(None), slice(None), n - 1), WALL)):
        sigma[sl], albedo[sl] = solid, alb
    c = np.arange(n) + 0.5
    X, Z = np.meshgrid(c, c, indexing="ij")
    for (cx, cz, r), glow in zip(pills, lights):
        xs, zs = np.nonzero((X - cx) ** 2 + (Z - cz) ** 2 <= r * r)
        sigma[xs, 1:n - 1, zs] = solid
        # Every pillar is light gray, lit or not. Rung 2 needs an off pillar to match an on pillar in sigma
        # and albedo, so that the room's light is exactly linear in the pillars' emission.
        albedo[xs, 1:n - 1, zs] = 0.7
        if glow is not None:
            emission[xs, 1:n - 1, zs] = glow
    for x0, z0, x1, z1, h, *alb in blocks:
        sigma[x0:x1, 1:1 + h, z0:z1], albedo[x0:x1, 1:1 + h, z0:z1] = solid, alb
    if glow_box is not None:
        (x0, y0, z0), k = glow_box, BLOCK_SIDE * n // 32
        sigma[x0:x0 + k, y0:y0 + k, z0:z0 + k] = solid
        emission[x0:x0 + k, y0:y0 + k, z0:z0 + k] = BLOCK_LIGHT
        albedo[x0:x0 + k, y0:y0 + k, z0:z0 + k] = np.array(BLOCK_LIGHT) / max(BLOCK_LIGHT)
    # Pillars and blocks reach into empty voxels only, so they never cut the shell open.
    shell = np.zeros((n, n, n), bool)
    shell[[0, -1]] = shell[:, [0, -1]] = shell[:, :, [0, -1]] = True
    assert (sigma[shell] == SOLID).all()
    return sigma, emission, albedo


def layout(n):
    """The fixed layout of rungs 2 and 3: four pillars, their lights and four blockers."""
    lay = np.random.default_rng([3, LAYOUT_SEED])
    pills = pillars(lay, n, 4)
    lights = [light(lay) for _ in pills]
    return pills, lights, blockers(lay, n, 4, pills)


def room(n, pills, lights, blocks, glow_box=None, device="cpu"):
    sigma, emission, albedo = paint(n, pills, lights, blocks, glow_box)
    # The camera stands just inside the front wall, at a third of the height, looking down the room.
    eye = np.array([n / 2, n / 3, 1.2], np.float32)
    return {k: torch.from_numpy(v).to(device) for k, v in
            (("emission", emission), ("sigma", sigma), ("albedo", albedo), ("eye", eye))}


def albedo(rng, saturated):
    """A gray from 0.3 to 0.85, or with saturated set, a strong color with its largest channel up to 0.85."""
    if not saturated:
        return (rng.uniform(0.3, 0.85) * rng.uniform(0.9, 1.0, 3)).round(3).tolist()
    c = rng.uniform(0.05, 1.0, 3)
    c[rng.integers(3)] = 1.0
    return (c * rng.uniform(0.5, 0.85)).round(3).tolist()


def box_in(rng, n, lo, hi, z_min):
    """A random box [x0, y0, z0, x1, y1, z1] inside the shell with side lengths from lo to hi per axis.
    It starts past z_min, so it stays out of the camera's end of the room."""
    size = [int(rng.integers(a, b + 1)) for a, b in zip(lo, hi)]
    x0 = int(rng.integers(1, n - 1 - size[0] + 1))
    y0 = int(rng.integers(1, n - 1 - size[1] + 1))
    z0 = int(rng.integers(z_min, n - 1 - size[2] + 1))
    return [x0, y0, z0, x0 + size[0], y0 + size[1], z0 + size[2]]


# Light kinds in the wide family, and how much brighter than light() each one is. A small light needs more
# strength to matter next to a pillar, as the Cornell box's ceiling patch does.
KINDS = {"pillar": 1.0, "box": 1.5, "wall panel": 3.0, "ceiling panel": 3.0, "hot spot": 8.0}
# The living room's kinds of light, used by the chairs family on top of KINDS. Their strengths keep the living
# room's ratio of bulb to daylight, 8 to 4. A window's panel glows from warm sun to cool sky.
ROOM_KINDS = {"window": 4.0, "pendant": 8.0, "lamp": 8.0}
SUN, SKY = np.array([1.0, 0.85, 0.6]), np.array([0.65, 0.8, 1.0])


def wide(rng, n, room_lights=False):
    """A room that varies everything the decoder must read from the scene: lights, geometry and albedo.

    Lights: 1 to 6, each a pillar, a box on the floor, a thin panel set into a wall or the ceiling, or a
    small floating hot spot, with a random color and strength. A third of the rooms have one dominant light.
    Geometry: blockers, beams under the ceiling, thin one-voxel plates and shelves, openings in the side and
    back walls, and a quarter of the rooms open at the front, as the Cornell box is.
    Materials: each wall, the floor and the ceiling get their own albedo, and a fifth of them, and a third
    of the objects, are strongly colored. Glass stays out for now.
    room_lights adds the living room's kinds of light, from ROOM_KINDS, and gives 30% of rooms only a window and a lamp:
      - A window is an opening through a thickened wall, with a glowing panel at the shell behind it, so the room
        sees the panel only through the opening, as the living room sees its daylight.
      - A pendant is a small glowing cube on a cord from the ceiling. A lamp is one on a post standing on the floor.
    It also keeps the walls closed where wide rooms have openings, so the only way out of the room is through
    a window, which ends at its glowing panel. The openings are still drawn, so the rest of the room is unchanged.
    Left off, the rooms and the random draws are exactly as before.
    Returns the scene grids and params."""
    s = n / 32
    S = lambda v: max(1, round(v * s))
    sigma, emission, alb = (np.zeros((n, n, n, 3), np.float32) for _ in range(3))
    solid = np.full(3, SOLID, np.float32)
    zc = n // 4  # objects stay past the first quarter in z, where the camera stands
    p = {"open_front": bool(rng.random() < 0.25)}
    shell = [(0,), (n - 1,), (slice(None), 0), (slice(None), n - 1), (slice(None), slice(None), n - 1)]
    if not p["open_front"]:
        shell.append((slice(None), slice(None), 0))
    p["shell_albedo"] = [albedo(rng, rng.random() < 0.2) for _ in shell]
    for sl, a in zip(shell, p["shell_albedo"]):
        sigma[sl], alb[sl] = solid, a

    def put(b, a):
        x0, y0, z0, x1, y1, z1 = b
        sigma[x0:x1, y0:y1, z0:z1], alb[x0:x1, y0:y1, z0:z1] = solid, a

    # Openings: rectangular holes through the side and back walls. Outside the room is black, so room_lights,
    # which stands for a real room seen from inside, draws them but leaves the wall closed.
    p["openings"] = []
    for _ in range(int(rng.integers(0, 3))):
        wall = int(rng.integers(3))  # 0 and 1 are the x walls, 2 the back wall
        w, h = int(rng.integers(S(3), S(9) + 1)), int(rng.integers(S(3), S(9) + 1))
        u, v = int(rng.integers(1 + S(2), n - 1 - S(2) - w + 1)), int(rng.integers(S(2), n - 1 - S(2) - h + 1))
        if wall < 2:
            u = max(u, zc)  # keep the walls beside the camera closed, so the picture isn't mostly black
            hole = (wall * (n - 1), slice(v, v + h), slice(u, min(u + w, n - 1)))
        else:
            hole = (slice(u, u + w), slice(v, v + h), n - 1)
        if not room_lights:
            sigma[hole] = 0
            alb[hole] = 0
            p["openings"].append([wall, u, v, w, h])

    # Geometry, painted before the lights so that a light is never covered.
    p["blockers"] = []
    for _ in range(int(rng.integers(0, 5))):
        b = box_in(rng, n, (S(2), S(3), S(2)), (S(7), S(14), S(7)), zc)
        b[4] = b[4] - b[1] + 1  # stand on the floor
        b[1] = 1
        p["blockers"].append(b + [albedo(rng, rng.random() < 0.33)])
    p["beams"] = []
    for _ in range(int(rng.integers(0, 3))):
        t, y = S(int(rng.integers(1, 4))), int(rng.integers(n - S(8), n - 1))
        c = int(rng.integers(zc, n - 1 - t))
        b = [1, y - t, c, n - 1, y, c + t] if rng.random() < 0.5 else [c, y - t, max(zc, 1), c + t, y, n - 1]
        p["beams"].append(b + [albedo(rng, rng.random() < 0.33)])
    p["plates"] = []
    for _ in range(int(rng.integers(0, 3))):
        b = box_in(rng, n, (S(4), S(4), 1), (S(12), S(14), 1), zc)
        b[4] = b[4] - b[1] + 1
        b[1] = 1
        if rng.random() < 0.5:  # turn it to face x instead of z
            b = [b[2], b[1], max(b[0], zc), b[2] + 1, b[4], min(max(b[0], zc) + b[3] - b[0], n - 1)]
        p["plates"].append(b + [albedo(rng, rng.random() < 0.33)])
    p["shelves"] = []
    for _ in range(int(rng.integers(0, 3))):
        d, w, y = int(rng.integers(S(2), S(6) + 1)), int(rng.integers(S(4), S(12) + 1)), int(rng.integers(S(4), n - S(6)))
        z0 = int(rng.integers(zc, n - 1 - w))
        b = [1, y, z0, 1 + d, y + 1, z0 + w] if rng.random() < 0.5 else [n - 1 - d, y, z0, n - 1, y + 1, z0 + w]
        p["shelves"].append(b + [albedo(rng, rng.random() < 0.33)])
    for k in ("blockers", "beams", "plates", "shelves"):
        for *b, a in p[k]:
            put(b, a)

    # Lights, painted last. Each gets its own color, so the emission grid tells them apart.
    if not room_lights:
        count = int(rng.integers(1, 7))
        kinds = [str(k) for k in rng.choice(list(KINDS), count)]
    elif rng.random() < 0.3:
        kinds = ["window", str(rng.choice(["pendant", "lamp"]))]
    else:
        kinds = [str(k) for k in rng.choice(list(KINDS | ROOM_KINDS), int(rng.integers(1, 7)))]
    # Windows go first. Their thick wall then never covers a light painted before it.
    kinds.sort(key=lambda k: k != "window")
    count = len(kinds)
    dominant = int(rng.integers(count)) if rng.random() < 0.33 else None
    p["lights"] = []
    thick = {}  # each window's wall and its thickness, so a later wall panel is set into the wall's inner face
    c = np.arange(n) + 0.5
    X, Z = np.meshgrid(c, c, indexing="ij")
    for i, kind in enumerate(kinds):
        glow = np.array(light(rng)) * (KINDS | ROOM_KINDS)[kind] * (rng.uniform(3, 6) if i == dominant else 1)
        m = np.zeros((n, n, n), bool)
        if kind == "window":
            wall, d = int(rng.integers(3)), S(2)  # 0 and 1 are the x walls, 2 the back wall. d is the wall's thickness.
            w, h = int(rng.integers(S(4), S(12) + 1)), int(rng.integers(S(4), S(10) + 1))
            u = int(rng.integers(max(zc, 1 + d) if wall < 2 else 1 + d, n - 1 - d - w))
            v = int(rng.integers(S(2), n - 1 - S(2) - h))
            t = rng.random()
            glow = ((1 - t) * SUN + t * SKY) * glow.max()
            a = p["shell_albedo"][wall if wall < 2 else 4]
            if wall < 2:
                x = slice(1, 1 + d) if wall == 0 else slice(n - 1 - d, n - 1)
                sigma[x, 1:n - 1, :], alb[x, 1:n - 1, :], emission[x, 1:n - 1, :] = solid, a, 0
                hole = (x, slice(v, v + h), slice(u, u + w))
                m[wall * (n - 1), v:v + h, u:u + w] = True
            else:
                z = slice(n - 1 - d, n - 1)
                sigma[:, 1:n - 1, z], alb[:, 1:n - 1, z], emission[:, 1:n - 1, z] = solid, a, 0
                hole = (slice(u, u + w), slice(v, v + h), z)
                m[u:u + w, v:v + h, n - 1] = True
            sigma[hole], alb[hole] = 0, 0
            thick[wall] = d
            where = ["window", wall, u, v, w, h, d]
        elif kind in ("pendant", "lamp"):
            k = S(2)
            x0, z0 = int(rng.integers(2, n - 2 - k)), int(rng.integers(zc, n - 2 - k))
            # A pendant hangs in the top half of the room. A lamp's post is a table's height up to a floor lamp's.
            y0 = int(rng.integers(n // 2, n - 1 - k - S(2))) if kind == "pendant" else int(rng.integers(S(4), n // 2))
            post = slice(y0 + k, n - 1) if kind == "pendant" else slice(1, y0)
            cx, cz = x0 + k // 2, z0 + k // 2
            sigma[cx, post, cz], alb[cx, post, cz] = solid, 0.2
            m[x0:x0 + k, y0:y0 + k, z0:z0 + k] = True
            where = [kind, x0, y0, z0, k]
        elif kind == "pillar":
            (cx, cz, r), = pillars(rng, n, 1) or [[n / 2, n / 2, 1.5 * s]]
            xs, zs = np.nonzero((X - cx) ** 2 + (Z - cz) ** 2 <= r * r)
            m[xs, 1:n - 1, zs] = True
            where = [cx, cz, r]
        elif kind == "box":
            b = box_in(rng, n, (S(2), S(2), S(2)), (S(5), S(6), S(5)), zc)
            b[4], b[1] = b[4] - b[1] + 1, 1
            m[b[0]:b[3], b[1]:b[4], b[2]:b[5]] = True
            where = b
        elif kind == "hot spot":
            k = S(3)
            x0, y0, z0 = int(rng.integers(2, n - 2 - k)), int(rng.integers(n // 2, n - 2 - k)), int(rng.integers(zc, n - 2 - k))
            m[x0:x0 + k, y0:y0 + k, z0:z0 + k] = True
            where = [x0, y0, z0, k]
        else:
            # A panel is a patch of the shell itself, so it adds no geometry inside the room.
            w, h = int(rng.integers(S(3), S(10) + 1)), int(rng.integers(S(3), S(10) + 1))
            u, v = int(rng.integers(1, n - 1 - w)), int(rng.integers(max(1, zc if kind == "ceiling panel" else 1), n - 1 - h))
            if kind == "ceiling panel":
                m[u:u + w, n - 1, v:v + h] = True
                where = ["ceiling", u, v, w, h]
            else:
                wall = int(rng.integers(3))
                y0 = int(rng.integers(S(2), n - 1 - h))
                if wall < 2:
                    d = thick.get(wall, 0)
                    x = d if wall == 0 else n - 1 - d
                    m[x, y0:y0 + h, max(u, zc):min(max(u, zc) + w, n - 1)] = True
                else:
                    m[u:u + w, y0:y0 + h, n - 1 - thick.get(2, 0)] = True
                where = ["wall", wall, u, y0, w, h]
        sigma[m], emission[m], alb[m] = solid, glow, 0.7
        p["lights"].append({"kind": kind, "at": where, "glow": glow.round(3).tolist()})
    p["dominant"] = dominant
    return sigma, emission, alb, p


def tables(rng, n, sigma, alb, count, zc):
    """Low, wide pieces standing on the floor, clear of everything already in the room: a top on legs or on side
    panels, so the floor under it is partly open and partly shaded, as under the living room's coffee table.
    Each is a coffee table (a top on 4 legs), a low shelf (a top and a middle board on 2 side panels) or a bench
    (a top on 2 side panels). Heights run from 3 to 8 voxels at 64^3, scaled with n.
    Returns each piece as [kind, x0, z0, x1, z1, height, albedo]."""
    s = n / 32
    S = lambda v: max(1, round(v * s))
    solid = np.full(3, SOLID, np.float32)
    out = []
    for _ in range(100):
        if len(out) == count:
            break
        kind = str(rng.choice(["coffee table", "low shelf", "bench"]))
        h = int(rng.integers(max(2, S(1.5)), S(4) + 1))
        w, d = int(rng.integers(S(4), S(12) + 1)), int(rng.integers(S(3), S(7) + 1))
        if rng.random() < 0.5:
            w, d = d, w
        x0, z0 = int(rng.integers(2, n - 2 - w)), int(rng.integers(zc, n - 2 - d))
        x1, z1 = x0 + w, z0 + d
        # A voxel of air all around, so a piece never touches a light or another piece.
        if (sigma[x0 - 1:x1 + 1, 1:h + 2, z0 - 1:z1 + 1] != 0).any():
            continue
        a = albedo(rng, rng.random() < 0.33)
        t = 1  # the top's and the legs' thickness: one voxel, as thin as the room grid allows
        parts = [(x0, h - t + 1, z0, x1, h + 1, z1)]  # the top, its upper face at height h
        if kind == "coffee table":
            parts += [(x, 1, z, x + t, h - t + 1, z + t) for x in (x0, x1 - t) for z in (z0, z1 - t)]
        else:
            # The side panels run along the shorter side, at the ends of the longer one.
            if w >= d:
                parts += [(x0, 1, z0, x0 + t, h - t + 1, z1), (x1 - t, 1, z0, x1, h - t + 1, z1)]
            else:
                parts += [(x0, 1, z0, x1, h - t + 1, z0 + t), (x0, 1, z1 - t, x1, h - t + 1, z1)]
            if kind == "low shelf" and h >= 4:
                m = 1 + (h - t) // 2
                parts.append((x0, m, z0, x1, m + 1, z1))
        for b0, b1, b2, b3, b4, b5 in parts:
            sigma[b0:b3, b1:b4, b2:b5], alb[b0:b3, b1:b4, b2:b5] = solid, a
        out.append([kind, x0, z0, x1, z1, h, a])
    return out


# The app's default sun, --sun 160,35,3, in sun()'s terms: its color, and its irradiance in multiples of pi times
# the room's brightest emission. Its angular size is the app's default too, 4 degrees across.
SUN_COLOR, SUN_SIZE = np.array([1.0, 0.9, 0.75]), 4.0


def sun(rng, p):
    """A directional sun through one of the room's windows, or None for a room without one.
    It comes in through the window's wall from 20 to 55 degrees up, and up to 50 degrees to either side of
    straight on, so its patch falls inside the room. Its power is 1.5 to 4.5 times pi times the room's brightest
    emission, around the app's default of 3, and its color runs from the app's warm sun toward white.
    Returns [direction toward the sun (x, y, z), cosine of its angular radius, color (r, g, b), power]."""
    windows = [l["at"] for l in p["lights"] if l["kind"] == "window"]
    if not windows:
        return None
    wall = windows[int(rng.integers(len(windows)))][1]
    out = {0: np.array([-1.0, 0, 0]), 1: np.array([1.0, 0, 0]), 2: np.array([0, 0, 1.0])}[wall]  # out of the room
    side = np.array([-out[2], 0, out[0]])
    el, az = np.radians(rng.uniform(20, 55)), np.radians(rng.uniform(-50, 50))
    d = np.cos(el) * (np.cos(az) * out + np.sin(az) * side) + np.sin(el) * np.array([0, 1.0, 0])
    color = SUN_COLOR + rng.uniform(0, 0.6) * (1 - SUN_COLOR)
    return [*d.round(4).tolist(), float(np.cos(np.radians(SUN_SIZE / 2))), *color.round(3).tolist(),
            round(float(rng.uniform(1.5, 4.5)), 3)]


def sun_vector(s, emission):
    """sun()'s list as reference.sun_light takes it: direction, cosine of its radius, and its irradiance in rgb, from
    its power times pi times the brightest emission, as the app's sunUniforms makes it."""
    return [*s[:4], *(np.array(s[4:7]) * s[7] * np.pi * float(emission.max()))]


def held_combination(params):
    """True for the pairing kept out of training to test generalization: a ceiling panel in a room open at the front."""
    return bool(params.get("open_front")) and any(l["kind"] == "ceiling panel" for l in params.get("lights", ()))


def generate(family, seed, n=32, device="cpu", with_tables=False, with_sun=False):
    """A room of a family. with_tables and with_sun add tables and a sun to a wide or chairs room, see the module
    docstring. A sun room's scene has a "sun" entry as reference.sun_light takes it."""
    assert family in FAMILIES, family
    rng = np.random.default_rng([FAMILIES.index(family), seed])
    if family in ("wide", "chairs"):
        sigma, emission, albedo_, params = wide(rng, n, room_lights=family == "chairs")
        if family == "chairs":
            import procgen_chairs  # only here, since a chair not cached yet needs FromThinAir and torch

            # The chairs keep clear of everything wide() made, so no light is ever covered.
            params["chairs"] = procgen_chairs.place(rng, n, sigma, albedo_, int(rng.integers(2, 7)), n // 4, albedo)
        if with_tables:
            params["tables"] = tables(rng, n, sigma, albedo_, int(rng.integers(1, 4)), n // 4)
        if with_sun:
            params["sun"] = sun(rng, params)
        eye = np.array([n / 2, n / 3, 1.2], np.float32)
        scene = {k: torch.from_numpy(v).to(device) for k, v in
                 (("emission", emission), ("sigma", sigma), ("albedo", albedo_), ("eye", eye))}
        if params.get("sun"):
            scene["sun"] = torch.tensor(sun_vector(params["sun"], emission), dtype=torch.float32, device=device)
        return scene, {"family": family, "seed": seed, "n": n} | params
    fixed_pills, fixed_lights, fixed_blocks = layout(n)
    params, glow_box = {"family": family, "seed": seed, "n": n}, None
    if family == "rung1":
        k = BLOCK_SIDE * n // 32
        # The block floats anywhere inside the box with a voxel of space to the shell, past the camera.
        glow_box = [int(rng.integers(2, n - 2 - k + 1)), int(rng.integers(2, n - 2 - k + 1)),
                    int(rng.integers(n // 4, n - 2 - k + 1))]
        pills, lights, blocks = [], [], []
        params["block"] = glow_box
    elif family == "rung2":
        pills, blocks = fixed_pills, fixed_blocks
        lights = [light(rng) if rng.random() < 0.7 else None for _ in pills]
        if all(g is None for g in lights):
            lights[int(rng.integers(len(pills)))] = light(rng)
        params["lights"] = lights
    elif family == "rung3":
        pills, lights = fixed_pills, fixed_lights
        blocks = blockers(rng, n, int(rng.integers(0, 7)), pills)
        params["blockers"] = blocks
    else:
        pills = pillars(rng, n, int(rng.integers(1, 6)))
        lights = [light(rng) for _ in pills]
        blocks = blockers(rng, n, int(rng.integers(0, 7)), pills)
        params |= {"pillars": pills, "lights": lights, "blockers": blocks}
    return room(n, pills, lights, blocks, glow_box, device), params


if __name__ == "__main__":
    # Self-check: every family generates, deterministically, with no light in a wall and the eye in air.
    for fam in FAMILIES:
        for seed in range(50):
            n = 64 if fam in ("wide", "chairs") and seed % 5 == 0 else 32
            a, p = generate(fam, seed, n)
            b, _ = generate(fam, seed, n)
            assert all(torch.equal(a[k], b[k]) for k in a), "not deterministic"
            e = a["eye"].long()
            assert (a["sigma"][e[0], e[1], e[2]] == 0).all(), "eye inside geometry"
            assert (a["emission"].sum(-1) > 0).any(), "no light"
            if fam == "chairs":
                import procgen_chairs

                # Each placed chair's voxels are solid, in its own albedo, exactly where its stamp says.
                assert p["chairs"], "no chair placed"
                for c_seed, turn, x0, z0, alb in p["chairs"]:
                    s = torch.from_numpy(np.rot90(procgen_chairs.stamp(c_seed, n), turn, axes=(0, 2)).copy())
                    sx, sy, sz = s.shape
                    region = (slice(x0, x0 + sx), slice(1, 1 + sy), slice(z0, z0 + sz))
                    assert (a["sigma"][region][..., 0][s] == SOLID).all(), "a chair voxel is missing"
                    assert torch.allclose(a["albedo"][region][s], torch.tensor(alb)), "a chair voxel has the wrong albedo"
                # No line of sight leaves the room except through an open front: rays from points in the air, in
                # all directions and aimed through each window, must stop at something. Through a window, that is its panel.
                from reference import DEV, code_grid, first_hit

                code, palette = code_grid(a["sigma"], a["emission"])
                g = torch.Generator().manual_seed(seed)
                air = (a["sigma"] == 0).all(-1).nonzero()
                o = air[torch.randint(len(air), (4,), generator=g)].float() + 0.5
                d = torch.nn.functional.normalize(torch.randn(4, 2000, 3, generator=g), dim=-1)
                for wall, u, v, w, h in [l["at"][1:6] for l in p["lights"] if l["kind"] == "window"]:
                    # Points on the panel, inside the opening's outline. The panel is the shell behind the opening.
                    q = torch.rand(4, 500, 2, generator=g)
                    up, across = v + q[..., 0] * h, u + q[..., 1] * w
                    shell = torch.full_like(up, wall * (n - 1) + 0.5 if wall < 2 else n - 0.5)
                    q = torch.stack([shell, up, across] if wall < 2 else [across, up, shell], -1)
                    d = torch.cat([d, torch.nn.functional.normalize(q - o[:, None], dim=-1)], 1)
                oo, dd = o[:, None].expand_as(d).reshape(-1, 3), d.reshape(-1, 3)
                hit, hv = (t.cpu() for t in first_hit(code.to(DEV), oo.to(DEV), dd.to(DEV), 3 * n))
                # A ray may leave only through the front, when it is open: the side its exit lies on.
                t = torch.where(dd > 0, (n - oo) / dd, torch.where(dd < 0, -oo / dd, torch.inf))
                out_front = (t.argmin(-1) == 2) & (dd[:, 2] < 0) & p["open_front"]
                assert ((hit > 0) | out_front).all(), "a line of sight leaves the room"
                aimed = torch.zeros(4, d.shape[1], dtype=torch.bool)
                aimed[:, 2000:] = True
                at = palette[hit.long().clamp(min=1) - 1].sum(-1) > 0
                # A ray aimed at a panel ends on it, unless a chair, a lamp or other geometry is in the way first.
                ends = (hv[:, 0] == 0) | (hv[:, 0] == n - 1) | (hv[:, 2] == n - 1)
                assert (at | ~ends | ~aimed.reshape(-1)).all(), "a window's opening shows bare wall instead of its panel"
            if fam in ("wide", "chairs"):
                # Each light has its own color, so the decoder's training can tell them apart by emission.
                colors = torch.unique(a["emission"].reshape(-1, 3), dim=0)
                assert len(colors) == len(p["lights"]) + 1, "a light was covered or two share a color"
        print(fam, "ok, last params:", p)
