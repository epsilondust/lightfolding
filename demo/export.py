"""Bridge between the PyTorch decoder and the Swift demo. Run from the repo root.

    uv run python demo/export.py weights out/decoder/model_wide.pt out/demo/weights
        writes weights.bin (every tensor as float32, back to back) and weights.json (names, offsets, shapes, and
        the architecture: joint, or perchannel with its channel start)
    uv run python demo/export.py features out/decoder/model_wide.pt out/demo/scene.bin out/demo/features
        reads a room the app dumped with --dump-scene, runs the conv net, and writes its feature volumes
    uv run python demo/export.py check out/decoder/model_wide.pt (or model_perchannel.pt) out/demo/scene.bin out/demo/hits.bin out/demo/E.bin [normals.bin]
        decodes the app's hit points in PyTorch and compares with the app's own irradiance. With the app's mesh
        normals (--dump-normals), it blends the decoder over the axis normals, as the app's decodeBlend does.
        A far-field model also takes the app's traced parts, near.bin and direct.bin (--dump-near, --dump-direct),
        after the normals for meshes, and adds the model's two fields to them as the app does. Its rays are the app's own.
    uv run python demo/export.py near out/demo/scene.bin out/demo/hits.bin normals.bin near.bin direct.bin
        traces the near field and the small lights' light in PyTorch, as the teacher does, from the points the app
        traced from, and compares with the app's. The two draw different random rays, so give the app many.

The app's grids are float32 RGBA with x fastest, then y, then z. PyTorch's are indexed [x, y, z, channel].
"""

import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
import train_decoder as D  # noqa: E402
from scene import SOLID  # noqa: E402


def load_scene(path):
    """emission, sigma and albedo from the app's dump: emission RGBA, then albedo RGBA with alpha 1 for solid.
    Emission's alpha is the piece that owns the voxel, 1 + its box index, or 0 for the base."""
    raw = np.fromfile(path, np.float32)
    n = round((len(raw) // 8) ** (1 / 3))
    e, a = raw.reshape(2, n, n, n, 4).transpose(0, 3, 2, 1, 4)  # [z, y, x] to [x, y, z]
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(D.DEV)
    return {"emission": t(e[..., :3]), "albedo": t(a[..., :3]), "sigma": t(np.repeat(a[..., 3:] * SOLID, 3, -1)),
            "owner": t(np.rint(e[..., 3]).astype(np.int64))}


def snap(p, n, scene, piece=None):
    """The app's snapToFace: each point moves along its normal's main axis onto the face between the last solid
    voxel and the first empty one above it. Returns the points and their faces' normals. With piece, each point's
    mesh's piece or 0, only the voxels of the point's own piece count as solid, as in the app's mesh path."""
    solid = (scene["sigma"] >= SOLID).all(-1)
    N = solid.shape[0]
    a = n.abs().argmax(1)
    e = torch.nn.functional.one_hot(a, 3).float() * torch.where(n.gather(1, a[:, None]) >= 0, 1.0, -1.0)
    def sol(q):
        v = q.floor().long()
        inside = ((v >= 0) & (v < N)).all(-1)
        v = v.clamp(0, N - 1)
        s = inside & solid[v[:, 0], v[:, 1], v[:, 2]]
        return s if piece is None else s & (scene["owner"][v[:, 0], v[:, 1], v[:, 2]] == piece)
    q = p.clone()
    for _ in range(3):
        m = sol(q)
        q[m] += e[m]
    # Onto no face more than a voxel below the mesh point, p - 0.5 n, as in snapToFace.
    up = e.sum(-1) > 0
    mesh = (p - 0.5 * n).gather(1, a[:, None])[:, 0]
    for _ in range(2):
        below = (q - e).gather(1, a[:, None])[:, 0]
        face = torch.where(up, below.floor(), below.floor() + 1)
        m = ~sol(q - e) & ((mesh - face) * e.sum(-1) <= 1)
        q[m] -= e[m]
    qa = q.gather(1, a[:, None])[:, 0]
    q.scatter_(1, a[:, None], torch.where(e.sum(-1) > 0, qa.floor(), qa.floor() + 1)[:, None])
    return q, e


def read(path, rows=None):
    x = torch.from_numpy(np.fromfile(path, np.float32).reshape(-1, 4)).to(D.DEV)
    return x if rows is None else x[rows]


def near_check():
    """The app's traced parts against the teacher's, from the same points: see the module docstring."""
    import reference as R
    scene = load_scene(sys.argv[2])
    hits = read(sys.argv[3])
    ok = hits[:, 3] >= 0
    nr = torch.nn.functional.normalize(read(sys.argv[4], ok)[:, :3], dim=-1)
    q, _ = snap(hits[ok, :3], nr, scene, read(sys.argv[4], ok)[:, 3].round().long())
    app_near, app_direct = read(sys.argv[5], ok), read(sys.argv[6], ok)[:, :3]
    split = R.small_lights(scene)
    solid, cos = D.weights()
    L0, b = R.teacher_grid(scene, solid, cos, split)
    near = R.teacher_near(scene, L0, b, split)
    with torch.no_grad():
        # 1024 near-field rays per point, and with them 256 shadow rays to the small lights.
        _, _, parts = near.irradiance(q, nr, 1024, 1e-3, 1, parts=True)
    print(f"{ok.sum().item()} pixels, {len(split[1][0])} small-light faces")
    for name, a, t in (("near-field hits' emission", app_near[:, :3], parts["emit"]), ("small lights' light", app_direct, parts["direct"])):
        print(f"  {name}: app against PyTorch, rel L1 {D.rel_l1(a, t).item():.4f}, brightness {(a.sum() / t.sum().clamp(min=1e-12)).item():.4f}")
    V = parts["V"]
    print(f"  share of rays that get out: app mean {app_near[:, 3].mean().item():.4f}, PyTorch {V.mean().item():.4f}, "
          f"mean absolute difference {(app_near[:, 3] - V).abs().mean().item():.4f}")


def main():
    if sys.argv[1] == "near":
        near_check()
        return
    # --scale S overrides the room's scale, for a sun-trained model with the sun on, or an indirect model: the app
    # prints it. --glow G gives an indirect model its input, the glow the app dumped with --dump-glow.
    scale = glow = None
    if "--scale" in sys.argv:
        i = sys.argv.index("--scale")
        scale = float(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    if "--glow" in sys.argv:
        i = sys.argv.index("--glow")
        glow = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    cmd, ck = sys.argv[1], sys.argv[2]
    model = D.load(ck.removeprefix("out/decoder/model").removesuffix(".pt"))
    if cmd == "weights":
        out, layout, off = [], {}, 0
        for k, v in model.state_dict().items():
            v = v.float().cpu().numpy()
            layout[k] = {"offset": off, "shape": list(v.shape)}
            out.append(v.ravel())
            off += v.size
        np.concatenate(out).tofile(sys.argv[3] + ".bin")
        # The app reads arch to pick its encoder graph and decoder kernel. Old files without it are joint.
        arch = "perchannel" if isinstance(model, D.PerChannel) else "joint"
        meta = {"arch": arch, "target": model.target, "level0": model.level0, "feat": getattr(model, "fc", D.FEAT), "levels": D.LEVELS, "tensors": layout}
        # A model trained on sun rooms reads light on a scale that counts the sun, and learned the sun's bounce.
        meta["sun"] = torch.load(ck).get("sun_rooms", 0) > 0
        if arch == "perchannel":
            meta["channel_start"] = model.first
        json.dump(meta, open(sys.argv[3] + ".json", "w"), indent=1)
        print(f"wrote {sys.argv[3]}.bin ({off} floats) and .json, {arch}, level0 {model.level0}")
        return
    scene = load_scene(sys.argv[3])
    scale = scale or scene["emission"].max().item()
    if glow:
        n = scene["emission"].shape[0]
        g = np.fromfile(glow, np.float32).reshape(n, n, n, 4).transpose(2, 1, 0, 3)[..., :3]  # [z, y, x] to [x, y, z]
        scene["bounce"] = torch.from_numpy(np.ascontiguousarray(g)).to(D.DEV)
    with torch.no_grad():
        feats = model.encode(scene, scale)
    if cmd == "features":
        # The app's loadFeatures reads the joint network's 16 features per level only.
        assert isinstance(model, D.Decoder), "features is for the joint network"
        # Each level as [z, y, x, feature] float32, so x runs fastest, as the app's textures expect.
        np.concatenate([f[0].permute(3, 2, 1, 0).cpu().numpy().ravel() for f in feats]).tofile(sys.argv[4] + ".bin")
        json.dump({"scale": scale, "sizes": [f.shape[-1] for f in feats]}, open(sys.argv[4] + ".json", "w"))
        print(f"wrote {sys.argv[4]}.bin, scale {scale}")
        return
    hits = torch.from_numpy(np.fromfile(sys.argv[4], np.float32).reshape(-1, 4)).to(D.DEV)
    E_app = torch.from_numpy(np.fromfile(sys.argv[5], np.float32).reshape(-1, 4)[:, :3]).to(D.DEV)
    ok = hits[:, 3] >= 0
    with torch.no_grad():
        if model.target != "full":
            # The app runs a far-field model once per pixel, at the point snapped onto its face, with that face's
            # normal, and composes the result with its own traced parts.
            # Mesh pixels come with the normals file, voxel pixels with their normal's index in the hits file.
            mesh = len(sys.argv) == 9
            nrm = torch.nn.functional.normalize(read(sys.argv[6], ok)[:, :3], dim=-1) if mesh else D.NORMALS.to(D.DEV)[hits[ok, 3].long()]
            q, e = snap(hits[ok, :3], nrm, scene, read(sys.argv[6], ok)[:, 3].round().long() if mesh else None)
            nf, direct = read(sys.argv[6 + mesh], ok), read(sys.argv[7 + mesh], ok)[:, :3]
            # The app's near part holds its hits' emission and, for an indirect model, their glow, all in emit.
            E = D.compose(model.decode(feats, q, e, scale), dict(emit=nf[:, :3], V=nf[:, 3], direct=direct, bounce=0))
        elif len(sys.argv) > 6:
            # Mesh pixels: hits hold the point and 1, and the normals file holds any unit normal.
            nrm = torch.from_numpy(np.fromfile(sys.argv[6], np.float32).reshape(-1, 4)[:, :3]).to(D.DEV)[ok]
            o, E = hits[ok, :3], 0
            for i in range(3):
                k = nrm[:, i] ** 2
                k = torch.where(k < 1e-3, 0, k)
                axis = torch.zeros_like(nrm)
                axis[:, i] = torch.sign(nrm[:, i])
                E = E + k[:, None] * model.decode(feats, o, axis, scale)
        else:
            o, k = hits[ok, :3], hits[ok, 3].long()
            E = model.decode(feats, o, D.NORMALS.to(D.DEV)[k], scale)
    print(f"{ok.sum().item()} diffuse hit pixels: app against PyTorch decoder, rel L1 {D.rel_l1(E_app[ok], E).item():.4f}, "
          f"brightness {(E_app[ok].sum() / E.sum()).item():.4f}")


if __name__ == "__main__":
    main()
