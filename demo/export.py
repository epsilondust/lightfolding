"""Bridge between the PyTorch decoder and the Swift demo. Run from the repo root.

    uv run python demo/export.py weights out/decoder/model_wide.pt out/demo/weights
        writes weights.bin (every tensor as float32, back to back) and weights.json (names, offsets, shapes, and
        the architecture: joint, or perchannel with its channel start)
    uv run python demo/export.py features out/decoder/model_wide.pt out/demo/scene.bin out/demo/features
        reads a room the app dumped with --dump-scene, runs the conv net, and writes its feature volumes
    uv run python demo/export.py check out/decoder/model_wide.pt (or model_perchannel.pt) out/demo/scene.bin out/demo/hits.bin out/demo/E.bin [normals.bin]
        decodes the app's hit points in PyTorch and compares with the app's own irradiance. With the app's mesh
        normals (--dump-normals), it blends the decoder over the axis normals, as the app's decodeBlend does.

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
    """emission, sigma and albedo from the app's dump: emission RGBA, then albedo RGBA with alpha 1 for solid."""
    raw = np.fromfile(path, np.float32)
    n = round((len(raw) // 8) ** (1 / 3))
    e, a = raw.reshape(2, n, n, n, 4).transpose(0, 3, 2, 1, 4)  # [z, y, x] to [x, y, z]
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(D.DEV)
    return {"emission": t(e[..., :3]), "albedo": t(a[..., :3]), "sigma": t(np.repeat(a[..., 3:] * SOLID, 3, -1))}


def main():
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
        meta = {"arch": arch, "level0": model.level0, "feat": getattr(model, "fc", D.FEAT), "levels": D.LEVELS, "tensors": layout}
        if arch == "perchannel":
            meta["channel_start"] = model.first
        json.dump(meta, open(sys.argv[3] + ".json", "w"), indent=1)
        print(f"wrote {sys.argv[3]}.bin ({off} floats) and .json, {arch}, level0 {model.level0}")
        return
    scene = load_scene(sys.argv[3])
    scale = scene["emission"].max().item()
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
        if len(sys.argv) > 6:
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
