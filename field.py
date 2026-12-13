"""A neural field for the merged level-0 radiance: a multiresolution hash grid plus a tiny MLP.

One query at a 3D position returns the whole 8 x 8 octahedral texture there, 64 texels x RGB, the
same layout as one probe of the grid in light_grid.pt. Positions are in voxel units, in [0, N].
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PRIMES = (1, 2654435761, 805459861)


class HashGrid(nn.Module):
    """Instant-NGP style encoding: levels x features, trilinear between the 8 corners of each level's cell."""

    def __init__(self, T, levels=16, feats=2, base=4, finest=64):
        super().__init__()
        # The finest level matches the probe spacing. At 128, each probe got vertices of its own there,
        # and positions between the training probes were never fit.
        self.T = T
        growth = math.exp(math.log(finest / base) / (levels - 1))
        self.res = [int(base * growth**l) for l in range(levels)]
        # Small initial values, as in Instant-NGP, so the network starts from a near-constant field.
        self.table = nn.Parameter(torch.empty(levels, T, feats).uniform_(-1e-4, 1e-4))
        corners = torch.tensor([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])
        self.register_buffer("corners", corners, persistent=False)

    def forward(self, x):
        """x is (points, 3) in [0, 1]. Returns (points, levels * feats)."""
        out = []
        for l, r in enumerate(self.res):
            p = x * r
            p0 = p.floor().long()
            f = p - p0
            c = p0[:, None] + self.corners  # (points, 8, 3)
            # Coarse levels fit in the table, so they index it densely and have no collisions.
            if (r + 1) ** 3 <= self.T:
                idx = (c[..., 0] * (r + 1) + c[..., 1]) * (r + 1) + c[..., 2]
            else:
                idx = (c[..., 0] * PRIMES[0]) ^ (c[..., 1] * PRIMES[1]) ^ (c[..., 2] * PRIMES[2])
            idx = idx % self.T
            w = torch.where(self.corners.bool(), f[:, None], 1 - f[:, None]).prod(-1)  # (points, 8)
            out.append((self.table[l][idx] * w[..., None]).sum(1))
        return torch.cat(out, -1)


class Field(nn.Module):
    def __init__(self, T, N=64, texels=64, hidden=256):
        super().__init__()
        # 256 wide, not 64: with 192 outputs per query, a 64-wide layer was the bottleneck. On training
        # probes it reached a relative L1 of 0.21, where 256 reached 0.14.
        self.N, self.texels = N, texels
        self.enc = HashGrid(T)
        width = len(self.enc.res) * self.enc.table.shape[-1]
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, texels * 3))

    def forward(self, x):
        """x is (points, 3) in voxel units. Returns radiance (points, texels, 3), positive."""
        # softplus keeps the output positive. Unlike exp, it grows only linearly where the field is unsure.
        return F.softplus(self.mlp(self.enc(x / self.N))).reshape(-1, self.texels, 3)

    @torch.no_grad()
    def decode(self, chunk=1 << 15):
        """The field at every probe center, laid out like light_grid.pt's L0: (texels, 3, N, N, N)."""
        N, dev = self.N, self.enc.table.device
        g = torch.stack(torch.meshgrid(*[torch.arange(N, device=dev)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
        L = torch.cat([self(g[i:i + chunk]) for i in range(0, len(g), chunk)])
        return L.reshape(N, N, N, self.texels, 3).permute(3, 4, 0, 1, 2).contiguous()

    def fp16_bytes(self):
        return 2 * sum(p.numel() for p in self.parameters())


def load(path, device):
    ck = torch.load(path, map_location=device)
    f = Field(ck["T"]).to(device)
    f.load_state_dict(ck["state"])
    return f, ck
