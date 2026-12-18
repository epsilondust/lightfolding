"""Step 4, the per-pixel decoder: a conv net reads the scene once, and a small MLP decodes light per surface point.

Run:
    uv run python train_decoder.py overfit             # train on one room, as a gate
    uv run python train_decoder.py train --minutes 60 --level0 one  # train on a pool of rooms, then evaluate
    uv run python train_decoder.py train --steps 18000 # a step budget instead of a time budget
    uv run python train_decoder.py contact             # 24 wide rooms by the exact cascade, to check by eye
    uv run python train_decoder.py contact --chairs 0.5  # the same for 24 rooms of the chairs family
    uv run python train_decoder.py check               # self-check of per-light targets, symmetry and channel swaps
    uv run python train_decoder.py train --arch perchannel  # one network per color channel; see PerChannel
    uv run python train_decoder.py eval                # evaluate a saved checkpoint again
    uv run python train_decoder.py train --loss l1     # the first run's relative L1 loss instead of relative L2
    uv run python train_decoder.py compare --tags "" _x   # checkpoints side by side on held-out rooms
    uv run python train_decoder.py train --level0 one  # a cheaper level 0; see Decoder

This follows "Main path: a per-pixel decoder in the pixel shader" in notes/step4-general-model-plan.md.
The encoder is rung 3's pyramid conv net. It writes a feature volume per level, at that level's probe spacing.
The decoder reads each level's features trilinearly at a surface point, adds the normal and the point's offset
inside its voxel, and outputs the irradiance there. The target is what reference.py's picture shades with:
the near field's irradiance after the bounce, with the merged level 0 beyond INTERVAL0.

Training rooms come from a mix: procgen's wide family for 80% and rungs 2 to 4 for the rest, a fifth of them at 64^3.
They live in a pool, each traced once per light. A step takes a pool room, gives its lights random colors and
strengths, turns it by one of the 8 symmetries about the vertical axis, and samples fresh points. All of that needs
no new trace, so the model sees far more lighting than there are traced rooms. Three test tiers are scored during
training and at the end: held-out seeds, a held-out combination of features, and the Cornell box and the hero room.

Training uses relative L2 by default, since the targets are noisy ray-traced estimates and L2 learns their mean.
Evaluation is relative L1, against targets with many more rays.

The model sees emission divided by the room's largest emission, and its output is multiplied back by it.
The light is exactly linear in emission, so this makes the model exactly invariant to the light's strength.
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

import procgen
import reference
from build_dataset import picture as dataset_picture, render, sync
from cascades import INTERVAL0
from reference import (DEV, NORMALS, cosine_rays, first_hit, shade, shift, sky_of,
                       split_lights, teacher_grid, teacher_near, tonemap, weights, camera_hits)
from scene import SOLID, cornell_box, load_npz

FAMILY, HELD, N = "rung3", 224, 32
FEAT = 16  # features per level
LEVELS = 4  # feature levels 0-3, at spacings 1, 2, 4 and 8 voxels
K_TRAIN, K_EVAL = 36, 256  # near-field rays per training and per evaluation target; each must be a square
MIX = {"wide": 0.8, "rung2": 0.2 / 3, "rung3": 0.2 / 3, "rung4": 0.2 / 3}  # families in training, by share of rooms
BIG = 0.2  # share of training rooms at 64^3
# Shares of the wide and chairs rooms that get tables, and of those with a window that get a sun: --tables and
# --sun-rooms. At 0 the mix is exactly as before.
TABLES, SUN_ROOMS = 0.0, 0.0


def room_scale(scene):
    """A room's light scale, which normalizes its encoder input, its decoder output and its loss.
    It is the brightest emission, plus a sun room's sun's irradiance in its brightest channel. With the emission
    alone, a sun room's targets come out about 7 times the other rooms' and would swamp the L2 loss. With the sun,
    they land in the same range. A room without a sun keeps the old scale, so its evaluation is unchanged.
    With every light direct (an indirect model), it is the mean glow instead: the mean over glowing voxels of each
    one's brightest channel of the bounce. Every light reaches an indirect model as glow, so one rule fits them all,
    and it varied least across room sets of the candidates tried (notes/indirect-only.md)."""
    if reference.DIRECT_ALL and "bounce" in scene:
        g = scene["bounce"].amax(-1)
        return g[g > 0].mean().item()
    return scene["emission"].max().item() + (scene["sun"][4:].max().item() if "sun" in scene else 0)


def encoder_input(scene, target="far"):
    """The emission the encoder reads: the scene's own, plus a sun room's sunlit voxels' glow, as the app feeds the
    sun's bounce to its encoder. The glow is the teacher's own first bounce of the sun, see sun_trace.
    An indirect model reads only the bounce: every voxel's glow from the direct light of all lights and the sun,
    which is all the indirect light comes from. The lights' own emission reaches it only through that glow."""
    if target == "indirect":
        return scene["bounce"]
    return scene["emission"] + scene["glow"] if "glow" in scene else scene["emission"]


def sun_trace(scene, solid, cos, split):
    """teacher_grid's (L0, b) for a sun room's sun alone, with every other light off and the full room's sky, so
    its windows' panels still let the sun through. b is then the sunlit voxels' glow: albedo / pi times the sun's
    irradiance there, averaged over each voxel's exposed faces, which is the app's sunBounce."""
    sun_only = dict(scene, emission=torch.zeros_like(scene["emission"]), sky=sky_of(scene, split))
    return teacher_grid(sun_only, solid, cos, split)


def surface(scene):
    """Every face of a non-emissive opaque voxel that borders a non-opaque voxel: (voxel, normal index)."""
    opaque = (scene["sigma"] >= SOLID).all(-1)
    plain = opaque & (scene["emission"].sum(-1) == 0)
    vox, nrm = [], []
    for k, n in enumerate(NORMALS.long().tolist()):
        v = (plain & shift(~opaque, n)).nonzero()
        vox.append(v)
        nrm.append(torch.full((len(v),), k, device=DEV))
    return torch.cat(vox), torch.cat(nrm)


def sample_faces(faces, P, g):
    """P points jittered uniformly across random surface faces, with their unit normals, in voxel units."""
    vox, k = faces
    i = torch.randint(0, len(vox), (P,), device=DEV, generator=g)
    n = NORMALS.to(DEV)[k[i]]
    j = torch.rand(P, 3, device=DEV, generator=g) - 0.5
    # The face's center is the voxel's center pushed half a voxel along the normal. The jitter moves along the face only.
    return vox[i].float() + 0.5 + 0.5 * n + j * (1 - n.abs()), n


class Room:
    """A scene with its light grid and near field, which give irradiance targets at any surface points."""

    def __init__(self, scene, solid, cos):
        split = split_lights(scene)
        # A sun room's encoder input carries its sunlit voxels' glow, see encoder_input.
        self.scene = scene if "sun" not in scene else dict(scene, glow=sun_trace(scene, solid, cos, split)[1])
        self.L0, self.b = teacher_grid(scene, solid, cos, split)
        self.scene = dict(self.scene, bounce=self.b)  # an indirect model's input
        self.scale = room_scale(self.scene)
        self.near = teacher_near(scene, self.L0, self.b, split)
        self.faces = surface(scene)

    def target(self, o, n, K, seed=0):
        # The same start offset as the picture's, in build_dataset.render.
        return self.near.irradiance(o, n, K, 1e-3, seed)[0]

    def hit_fraction(self, o, n, K=64, seed=0):
        """The share of a point's near-field rays that hit something inside INTERVAL0: how enclosed it is."""
        g = torch.Generator(device=DEV).manual_seed(seed)
        d = cosine_rays(n, K, g).reshape(-1, 3)
        a = (o + 1e-3 * n)[:, None].expand(-1, K, -1).reshape(-1, 3)
        return (first_hit(self.near.code, a, d, INTERVAL0)[0] > 0).float().reshape(-1, K).mean(1)


def voxel_offset(n):
    """The MLP's offset-inside-the-voxel input, held constant: 0.5 along the face, 0 along the normal, where face points sit.
    The true offset, o - o.floor(), jumps from 1 to 0 at every voxel boundary. The MLP learned it as a ramp inside each
    voxel, which drew a faint square grid on flat walls, one voxel apart. Holding it constant left held-out rel L1 the same,
    0.2440 against 0.2439 for model_wide.pt. Models trained since leave the 3 inputs out (offset=False).
    Older checkpoints still have them, and get this constant."""
    return 0.5 * (1 - n.abs())


def run_mlp(mlp, x, rows=32768):
    """mlp over the rows of x, at most rows at a time. On MPS a small MLP's backward pass slows sharply past
    about 32k rows: 98k rows took 21 ms in one call and 5.7 ms in three. The result is the same."""
    x = x.reshape(-1, x.shape[-1])
    return torch.cat([mlp(c) for c in x.split(rows)]) if len(x) > rows else mlp(x)


class Decoder(nn.Module):
    """The encoder writes feature volumes once per scene. decode reads them per point."""

    def __init__(self, C=32, H=64, level0="full", out=3, offset=False, target=None):
        super().__init__()
        # out is 3 for irradiance, or 6 for the far-field target's two fields; see compose. An indirect model has 3
        # outputs too, its far field F, and says so with target.
        # offset keeps the 3 offset-in-voxel inputs of older checkpoints; see voxel_offset.
        self.target, self.offset = target or ("full" if out == 3 else "far"), offset
        # Rung 3's layout: a stem, two residual blocks shared by every level, and a strided downsample.
        # The input adds albedo, since the light after the bounce depends on it.
        # level0 picks a cheaper level 0, where the full-resolution blocks cost most of the training step:
        # "full" runs both shared blocks, "one" only the first, and "none" neither, as in rung 3.
        self.level0, self.nb0 = level0, {"full": 2, "one": 1, "none": 0}[level0]
        self.stem = nn.Conv3d(9, C, 3, padding=1)
        self.convs = nn.ModuleList(nn.Conv3d(C, C, 3, padding=1) for _ in range(4))
        self.down = nn.Conv3d(C, C, 2, stride=2)
        self.head = nn.Conv3d(C, FEAT, 1)
        # Two hidden layers, small enough to unroll in a fragment shader.
        self.mlp = nn.Sequential(nn.Linear(LEVELS * FEAT + 3 + 3 * offset, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, out))

    def encode(self, scene, scale):
        x = torch.cat([encoder_input(scene, self.target) / scale, scene["sigma"] / SOLID, scene["albedo"]], -1).permute(3, 0, 1, 2)[None]
        h, feats = F.relu(self.stem(x)), []
        # Level 0 runs the blocks too by default, unlike rung 3. Its features must see a few voxels around a point
        # for contact shadows. A 64^3 scene still stops at level 3. Its level 3 sees the whole room already, as a 32^3 room's does.
        for i in range(LEVELS):
            if i:
                h = F.relu(self.down(h))
            nb = self.nb0 if i == 0 else 2
            for a, b in zip(self.convs[0:2 * nb:2], self.convs[1:2 * nb:2]):
                h = h + b(F.relu(a(h)))
            feats.append(self.head(h))
        return feats

    def encoder_params(self):
        return sum(p.numel() for p in self.parameters()) - sum(p.numel() for p in self.mlp.parameters())

    def decode(self, feats, o, n, scale):
        g = (o / (feats[0].shape[-1]) * 2 - 1).flip(-1).reshape(1, -1, 1, 1, 3)
        f = [F.grid_sample(v, g, align_corners=False, padding_mode="border").reshape(FEAT, -1).T for v in feats]
        return scale * F.softplus(run_mlp(self.mlp, torch.cat(f + [n] + [voxel_offset(n)] * self.offset, -1)))

    def flops(self):
        """Multiply-adds times 2 per point in the MLP, plus 8 corner weights times the features for trilinear reads."""
        mlp = sum(2 * m.in_features * m.out_features for m in self.mlp if isinstance(m, nn.Linear))
        return mlp, LEVELS * FEAT * 8 * 2


class PerChannel(nn.Module):
    """Decoder's interface, run once per color channel with shared weights, after Gai et al. 2025 (arXiv 2508.08826).

    Light transport is independent per color channel, so one network that sees one channel's emission and albedo
    can serve all three. A density trunk reads sigma once per scene, and its features guide the channel trunk at
    every level. The channel trunk and the decoder run on the three channels as a batch of three, so swapping two
    input channels swaps the same two output channels exactly, before any training. The joint network mixes all
    nine input channels in its first layer, and model_wide.pt learned to ignore their color.
    Sharing the density is exact only when sigma is the same in every channel. A tinted scene, such as the
    Cornell box's glass cube, runs the density trunk per channel instead, which is exact too and costs a bit more.
    Widths: C channels in the channel trunk, D in the density trunk, FC features per level and channel, and
    H in the decoder's hidden layers. They keep the per-pixel cost near the joint network's.
    On MPS a 3D convolution costs about the same at 16 channels as at 32, even pointwise, so a batch of three
    at full resolution costs about three times the joint network. So only the density trunk works at full
    resolution, and level0 applies to it alone. Levels below first take their features from it, the same for every
    channel: contact shadows are geometry. The channel trunk starts at level first, on emission and albedo averaged
    to that level's spacing, where a batch of three costs an eighth as much per level. first = 2 makes the step
    as fast as the joint network's, at some cost in accuracy; see notes/decoder-training-profile.md.
    The output starts at INIT_OUT of the room's scale, near a typical room's mean irradiance. Starting at softplus(0),
    16 times too bright, left the output gray for over 1000 steps, or collapsed it to zero.
    """

    INIT_OUT = 0.05  # median over 12 recolored training rooms of mean irradiance over scale: 0.044

    def __init__(self, C=16, D=16, FC=8, H=40, level0="full", first=1, out=1, offset=False, target=None):
        super().__init__()
        # out is 1 per channel for irradiance, or 2 for the far-field target's two fields. offset and target as in Decoder.
        self.target, self.offset, self.out = target or ("full" if out == 1 else "far"), offset, out
        self.level0, self.nb0, self.fc, self.first = level0, {"full": 2, "one": 1, "none": 0}[level0], FC, first
        self.dstem = nn.Conv3d(1, D, 3, padding=1)
        self.dconvs = nn.ModuleList(nn.Conv3d(D, D, 3, padding=1) for _ in range(4))
        self.ddown = nn.Conv3d(D, D, 2, stride=2)
        self.dheads = nn.ModuleList(nn.Conv3d(D, FC, 1) for _ in range(first))
        self.stem = nn.Conv3d(2 + D, C, 3, padding=1)
        self.convs = nn.ModuleList(nn.Conv3d(C, C, 3, padding=1) for _ in range(4))
        self.down = nn.Conv3d(C, C, 2, stride=2)
        self.guide = nn.Conv3d(D, C, 1)
        self.head = nn.Conv3d(C + D, FC, 1)
        self.mlp = nn.Sequential(nn.Linear(LEVELS * FC + 3 + 3 * offset, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, out))
        # An indirect model's F is about 1.1 to 2 times its mean-glow scale, so it starts at 1.5 instead.
        nn.init.constant_(self.mlp[-1].bias, math.log(math.expm1(1.5 if self.target == "indirect" else self.INIT_OUT)))

    def trunk(self, h, convs, i):
        nb = self.nb0 if i == 0 else 2
        for a, b in zip(convs[0:2 * nb:2], convs[1:2 * nb:2]):
            h = h + b(F.relu(a(h)))
        return h

    def encode(self, scene, scale):
        sig = scene["sigma"] / SOLID
        # One density pass when sigma is gray, else one per channel. Either way it lines up with the channel batch.
        sig = sig[..., :1] if (sig == sig[..., :1]).all() else sig
        d = self.trunk(F.relu(self.dstem(sig.permute(3, 0, 1, 2)[:, None])), self.dconvs, 0)
        feats = [self.dheads[0](d).expand(3, -1, -1, -1, -1)]
        # Each channel's emission and albedo at the first channel level's spacing, as a batch of three.
        x = F.avg_pool3d(torch.stack([encoder_input(scene, self.target) / scale, scene["albedo"]]).permute(4, 0, 1, 2, 3), 2 ** self.first)
        for i in range(1, LEVELS):
            d = self.trunk(F.relu(self.ddown(d)), self.dconvs, i)
            if i < self.first:
                feats.append(self.dheads[i](d).expand(3, -1, -1, -1, -1))
                continue
            de = d.expand(3, -1, -1, -1, -1)
            h = F.relu(self.stem(torch.cat([x, de], 1))) if i == self.first else F.relu(self.down(h))
            h = self.trunk(h + self.guide(d), self.convs, i)
            feats.append(self.head(torch.cat([h, de], 1)))
        return feats

    def encoder_params(self):
        return sum(p.numel() for p in self.parameters()) - sum(p.numel() for p in self.mlp.parameters())

    def decode(self, feats, o, n, scale):
        g = (o / (feats[0].shape[-1]) * 2 - 1).flip(-1).reshape(1, -1, 1, 1, 3).expand(3, -1, -1, -1, -1)
        f = [F.grid_sample(v, g, align_corners=False, padding_mode="border").reshape(3, self.fc, -1).transpose(1, 2) for v in feats]
        x = torch.cat(f + [torch.cat([n] + [voxel_offset(n)] * self.offset, -1).expand(3, -1, -1)], -1)
        # (channels, points, out) to (points, out * channels): the fields one after another, each in r, g, b.
        y = run_mlp(self.mlp, x).reshape(3, -1, self.out).permute(1, 2, 0).reshape(len(o), -1)
        return scale * F.softplus(y)

    def flops(self):
        """As Decoder.flops, for all three channels."""
        mlp = sum(2 * m.in_features * m.out_features for m in self.mlp if isinstance(m, nn.Linear))
        return 3 * mlp, 3 * LEVELS * self.fc * 8 * 2


ARCHS = {"joint": Decoder, "perchannel": PerChannel}


def rel_l1(a, y):
    return (a - y).abs().sum() / y.sum()


# The constant in rel_l2's denominator, as a fraction of the room's largest emission. In held-out rung 3 rooms the
# median irradiance is 0.38 of it and the 1st percentile 0.027, so the floor only matters in the darkest 0.5% of points.
L2_FLOOR = 0.01


def rel_l2(a, y, scale):
    """Squared error over the prediction squared. L2 learns the mean of noisy targets, where L1 learns the median.
    The prediction is held fixed in the denominator: dividing by the noisy target would bring the bias back.
    The floor keeps dark points from dominating. It scales with the room's light, so the loss doesn't depend on its strength."""
    return ((a - y) / (a.detach() + L2_FLOOR * scale)).pow(2).mean()


def compose(p, q):
    """Irradiance from a far-field model's output p (points, 6) and the traced parts q of NearField.irradiance.
    The model gives two mean radiances, as irradiance: F over the near-field rays that get out, and B over the
    rays that hit. The traced share V of rays that get out weighs them, so contact shadows come from the rays,
    not from the model's smooth features. The hits' own emission and the small lights are traced too.
    The teacher's far part is V F and its bounce part (1 - V) B, so the model learns far / V and bounce / (1 - V)."""
    V = q["V"][:, None]
    if p.shape[1] == 3:
        # An indirect model gives F alone. B is traced: the near rays' hits carry the teacher's bounce field, which
        # the app has as its glow texture, so (1 - V) B is the traced bounce part. emit is zero with every light direct.
        return q["emit"] + q["direct"] + q["bounce"] + V * p
    return q["emit"] + q["direct"] + V * p[:, :3] + (1 - V) * p[:, 3:]


def predict(model, feats, near, o, n, scale, K=K_EVAL, seed=2):
    """The model's irradiance at points. A far-field model's traced parts come from near with their own rays,
    seed 2, as the app traces its own, so they don't share the target's rays."""
    p = model.decode(feats, o, n, scale)
    return p if model.target == "full" else compose(p, near.irradiance(o, n, K, 1e-3, seed, parts=True)[2])


def far_loss(name, p, q, scale):
    """The far-field target's loss: each of the model's fields, weighted by its share of rays, against its part."""
    V = q["V"][:, None]
    if p.shape[1] == 3:  # an indirect model's F alone
        return loss_fn(name, V * p, q["far"], scale)
    return loss_fn(name, V * p[:, :3], q["far"], scale) + loss_fn(name, (1 - V) * p[:, 3:], q["bounce"], scale)


def train_seeds():
    """Seeds 0-223, then 256 onward: an endless stream that never reaches the held-out rooms 224-255."""
    s = 0
    while True:
        yield s
        s = s + 1 if s + 1 != HELD else 256


def mix(seed, family=None):
    """A training room for a seed: the wide family most of the time, rungs 2 to 4 for the rest, and 64^3 for a fifth.
    Chairs rooms are always 64^3, where the chairs read as chairs, as in the living room.
    A share TABLES of wide and chairs rooms get tables, and a share SUN_ROOMS of those with a window get a sun.
    Each step trains on one room, so rooms of both sizes mix freely. Returns procgen's (scene, params)."""
    rng = np.random.default_rng([99, seed])
    drawn = str(rng.choice(list(MIX), p=list(MIX.values())))  # always drawn, so the size draw below stays put
    fam = family or drawn
    n = 64 if rng.random() < BIG or fam == "chairs" else 32
    # Drawn after the size, so the family and size draws stay as they were.
    tables, sun = rng.random() < TABLES, rng.random() < SUN_ROOMS
    return procgen.generate(fam, seed, n, DEV, with_tables=tables, with_sun=sun)


def train_scenes():
    """The training stream: mix() over train_seeds(), without the held-out combination."""
    for s in train_seeds():
        scene, p = mix(s)
        if not procgen.held_combination(p):
            yield scene


class LightRoom:
    """A room traced once per light, so its lights can take any colors and strengths without a new trace.

    With geometry and albedo fixed, the light grid, the bounce and the near field are all linear in each
    color channel of each light's emission. So the room's light for any mix is the same mix of the single-light
    traces. Each light is traced in white at procgen's strength, and lit() scales it per channel.
    A sun room's sun is one more trace, at its own color and unit power. lit() scales it to the sun's power times pi
    times the lit room's brightest emission, as the app's sunUniforms does, so recoloring keeps the sun's share."""

    def __init__(self, scene, solid, cos):
        sun = scene.get("sun")
        scene = {k: v for k, v in scene.items() if k != "sun"}
        self.scene, self.faces = scene, surface(scene)
        # Each light has its own emission color, as procgen makes them. Row 0 is black, the non-emissive voxels.
        colors, inv = torch.unique(scene["emission"].reshape(-1, 3), dim=0, return_inverse=True)
        assert (colors[0] == 0).all() and len(colors) > 1
        self.id, self.strength = inv.reshape(scene["sigma"].shape[:3]), colors[1:].amax(-1)
        self.color = colors[1:] / self.strength[:, None]  # procgen's own colors, for checks
        # The small lights are found once in the full room, so every light's trace splits the same way.
        self.split = split_lights(scene)
        L0, b = [], []
        for i, s in enumerate(self.strength.tolist()):
            one = ((self.id == i + 1).float() * s)[..., None].expand(-1, -1, -1, 3).contiguous()
            l, bb = teacher_grid(dict(scene, emission=one), solid, cos, self.split)
            L0.append(l)
            b.append(bb)
        self.L0, self.b = torch.stack(L0), torch.stack(b)
        self.sun = None
        if sun is not None:
            # The sun at its own color, with its largest channel at 1, and its power relative to pi times the room's
            # brightest emission. Its trace's bounce is the encoder's glow at that power, see sun_trace.
            E = sun[4:7]
            self.sun_power = (E.max() / (math.pi * scene["emission"].max())).item()
            self.sun = torch.cat([sun[:4], E / E.max()])
            self.sky = sky_of(scene, self.split)
            self.sun_L0, self.sun_b = sun_trace(dict(scene, sun=self.sun), solid, cos, self.split)
        # Where any light's bounce lands: the full room's bounce mask, for every mix of positive strengths.
        self.mask = self.b.any(-1).any(0) | (self.sun_b.any(-1) if self.sun is not None else False)

    def lit(self, c):
        """The room with light i's color times strength set to c[i] (lights, 3): (scene, scale, near field)."""
        emission = torch.cat([torch.zeros(1, 3, device=DEV), self.strength[:, None] * c])[self.id]
        L0 = torch.einsum("lc,ltcxyz->tcxyz", c, self.L0).contiguous()
        b = torch.einsum("lc,lxyzc->xyzc", c, self.b).contiguous()
        scene = dict(self.scene, emission=emission)
        if self.sun is not None:
            s = self.sun_power * math.pi * emission.max()
            L0, b = L0 + s * self.sun_L0, b + s * self.sun_b
            scene |= dict(sun=torch.cat([self.sun[:4], s * self.sun[4:]]), sky=self.sky, glow=s * self.sun_b)
        scene["bounce"] = b
        return scene, room_scale(scene), teacher_near(scene, L0, b, self.split, self.mask)


def recolor(rng, count):
    """Random colors and strengths for a room's lights, relative to procgen's strengths: per light, a color with
    its largest channel at 1 (strongly saturated for 30% of lights) times 0.5 to 2, and in a third of the rooms
    with several lights, one light 3 to 6 times brighter. The light is free of what procgen picked."""
    lo = np.where(rng.random((count, 1)) < 0.3, 0.0, 0.5)
    c = rng.uniform(lo, 1.0, (count, 3))
    c[np.arange(count), rng.integers(3, size=count)] = 1.0
    c *= rng.uniform(0.5, 2.0, (count, 1))
    if count > 1 and rng.random() < 0.33:
        c[rng.integers(count)] *= rng.uniform(3, 6)
    return torch.tensor(c, dtype=torch.float32, device=DEV)


def transform(k, scene, o, n):
    """One of the 8 rotations and mirrors about the vertical axis, applied to the scene grids and to points and
    normals in voxel units. Bit 0 mirrors x, bit 1 mirrors z, and bit 2 swaps x and z. Irradiance is unchanged
    by it, so a target computed before the transform still holds after it.
    The octahedral direction grid has its pole along z. So the mirrors (k < 4) are symmetries of the grid too, but
    a swap is not, and a swapped room's carried-over target differs from a fresh trace by the grid's error.
    A sun room's glow turns with the grids, and its sun's direction with the normals. The target needs neither, but
    the encoder reads the glow, and the sun keeps pointing through the same window."""
    size = scene["sigma"].shape[0]
    g = {key: scene[key] for key in ("emission", "sigma", "albedo", "glow", "bounce") if key in scene}
    sun = scene["sun"].clone() if "sun" in scene else None
    o, n = o.clone(), n.clone()
    for bit, axis in ((1, 0), (2, 2)):
        if k & bit:
            g = {key: v.flip(axis) for key, v in g.items()}
            o[:, axis], n[:, axis] = size - o[:, axis], -n[:, axis]
            if sun is not None:
                sun[axis] = -sun[axis]
    if k & 4:
        g = {key: v.transpose(0, 2) for key, v in g.items()}
        o, n = o[:, [2, 1, 0]], n[:, [2, 1, 0]]
        if sun is not None:
            sun[[0, 2]] = sun[[2, 0]]
    out = {key: v.contiguous() for key, v in g.items()}
    return (out if sun is None else out | {"sun": sun}), o, n


class Pool:
    """Rooms traced per light, kept for many steps. Each step takes one at random, with random light colors,
    one of the 8 symmetries and fresh points. Every refresh steps the oldest room makes way for a new one."""

    def __init__(self, scenes, size, refresh, solid, cos, symmetries=8):
        self.scenes, self.refresh, self.solid, self.cos, self.next = scenes, refresh, solid, cos, 0
        self.symmetries = symmetries
        t0 = time.time()
        self.rooms = [LightRoom(next(scenes), solid, cos) for _ in range(size)]
        sync()
        print(f"pool of {size} rooms traced in {time.time() - t0:.1f} s, "
              f"{sum(len(r.strength) for r in self.rooms) / size:.1f} lights per room", flush=True)

    def sample(self, step, P, rays, g, rng, parts=False, direct=True):
        if step and step % self.refresh == 0:
            self.rooms[self.next] = LightRoom(next(self.scenes), self.solid, self.cos)
            self.next = (self.next + 1) % len(self.rooms)
        room = self.rooms[int(rng.integers(len(self.rooms)))]
        scene, scale, near = room.lit(recolor(rng, len(room.strength)))
        o, n = sample_faces(room.faces, P, g)
        # The far-field target takes E's parts, which no symmetry changes, so they carry over as the irradiance does.
        # An indirect target leaves the direct light out, so its shadow rays are skipped.
        y = near.irradiance(o, n, rays, 1e-3, step, parts=True, direct=direct)[2] if parts else near.irradiance(o, n, rays, 1e-3, step)[0]
        scene, o, n = transform(int(rng.integers(self.symmetries)), scene, o, n)
        return scene, scale, o, n, y


def loss_fn(name, p, y, scale):
    return rel_l1(p, y) if name == "l1" else rel_l2(p, y, scale)


def train_loop(model, pool, minutes, P, rays=K_TRAIN, loss_name="l2", tiers=None, log=100, check_every=1000, steps=None):
    """Adam with rung 3's stable recipe: peak 5e-4, warm-up, cosine decay, gradients clipped.
    The schedule and the stop follow elapsed time, or the step count when steps is given. A step budget keeps
    runs comparable when other jobs share the machine, since a busy machine then costs time, not training.
    Every check_every steps it scores the test tiers on a few rooms each."""
    torch.manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    g, rng = torch.Generator(device=DEV).manual_seed(0), np.random.default_rng(0)
    t0, step, t_data = time.time(), 0, 0.0
    while True:
        f = step / steps if steps else (time.time() - t0) / (60 * minutes)
        if f >= 1:
            sync()
            return step, time.time() - t0, t_data
        # Wait for the queued training steps first, so their GPU time isn't counted as target time.
        sync()
        td = time.time()
        far = model.target != "full"
        scene, scale, o, n, y = pool.sample(step, P, rays, g, rng, far, direct=model.target != "indirect")
        sync()
        t_data += time.time() - td
        step += 1
        for grp in opt.param_groups:
            grp["lr"] = 5e-4 * min(f / 0.05, 0.5 * (1 + math.cos(math.pi * f)))
        p = model.decode(model.encode(scene, scale), o, n, scale)
        loss = far_loss(loss_name, p, y, scale) if far else loss_fn(loss_name, p, y, scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log == 0:
            sync()
            el = time.time() - t0
            print(f"step {step}: {loss_name} loss {loss.item():.4f}, {el / step * 1e3:.0f} ms/step "
                  f"({t_data / el:.0%} making targets), {el / 60:.1f} min", flush=True)
        if tiers and step % check_every == 0:
            print(f"step {step} tiers: " + ", ".join(
                f"{name} {tier_line(*irradiance_error(model, rooms[:8], 4096))}" for name, rooms in tiers.items()), flush=True)


def make_tiers(solid, cos):
    """The three test tiers, as lists of (label, Room) by tier name. No room in them is ever trained on.
    held-out seeds: the training mix on seeds 224-255. held-out combination: wide rooms with a ceiling panel
    and an open front, a pairing training never shows. never trained: the Cornell box and the hero room."""
    t1 = [(f"s{s}", Room(scene, solid, cos)) for s in range(HELD, 256)
          for scene, p in [mix(s)] if not procgen.held_combination(p)]
    t2, s = [], 1_000_000
    while len(t2) < 16:
        scene, p = mix(s, "wide")
        if procgen.held_combination(p):
            t2.append((f"s{s}", Room(scene, solid, cos)))
        s += 1
    cornell = cornell_box(64, DEV)
    cornell["eye"] = torch.tensor([32.0, 32.0, -64.0], device=DEV)
    t3 = [("cornell", Room(cornell, solid, cos)), ("room64", Room(load_npz("explainer/scenes/room_64.npz", DEV), solid, cos))]
    return {"held-out seeds": t1, "held-out combination": t2, "never trained": t3}


def tier_line(e, rows):
    """Rel L1 and brightness: the decoder's summed irradiance over the target's."""
    return f"rel L1 {e:.4f} brightness {sum(p.sum().item() for *_, p in rows) / sum(y.sum().item() for *_, y, _ in rows):.4f}"


def tier_rooms(tiers):
    return {name: [r for _, r in rooms] for name, rooms in tiers.items()}


@torch.no_grad()
def irradiance_error(model, rooms, P=16384):
    """Rel L1 of the decoder's irradiance against K_EVAL-ray targets at P random face points per room, summed over rooms.
    Also returns the points' data for breaking the error down."""
    g = torch.Generator(device=DEV).manual_seed(1)
    e = t = 0.0
    rows = []
    for room in rooms:
        o, n = sample_faces(room.faces, P, g)
        y = room.target(o, n, K_EVAL, seed=1)
        p = predict(model, model.encode(room.scene, room.scale), room.near, o, n, room.scale)
        e += (p - y).abs().sum().item()
        t += y.sum().item()
        rows.append((room, o, n, y, p))
    return e / t, rows


def chroma(E):
    """Mean over points of (max - min) / max of the RGB irradiance. Gray is 0."""
    return ((E.amax(-1) - E.amin(-1)) / E.amax(-1).clamp(min=1e-6)).mean().item()


@torch.no_grad()
def color_line(model, rows):
    """Output chroma against target chroma, and the channel-swap probe.

    The probe swaps red and blue in the scene's emission, albedo and sigma, and decodes again. Light transport is
    independent per channel, so the right answer is the first output with red and blue swapped. It reports how far
    the new output is from that, and from the unchanged first output. Near 0 against the swap means the model reads
    color, and near 0 against the unchanged output means it ignores it. The first output against its own swap gives the scale.
    """
    rb = [2, 1, 0]
    y, p = (torch.cat([r[k] for r in rows]) for k in (3, 4))
    swapped = []
    for room, o, n, _, _ in rows:
        scene = dict(room.scene, **{k: room.scene[k][..., rb].contiguous() for k in ("emission", "albedo", "sigma", "bounce")})
        s = model.decode(model.encode(scene, room.scale), o, n, room.scale)
        if model.target != "full":
            # Compose as predict does, with the same rays. The traced parts are linear in each channel's
            # emission, so the swapped scene's parts are the original parts with red and blue swapped.
            q = room.near.irradiance(o, n, K_EVAL, 1e-3, 2, parts=True)[2]
            s = compose(s, dict(q, emit=q["emit"][:, rb], direct=q["direct"][:, rb], bounce=q["bounce"][:, rb]))
        swapped.append(s)
    s = torch.cat(swapped)
    return (f"chroma {chroma(p):.3f} against the target's {chroma(y):.3f}; red-blue swap: against the swapped output "
            f"{rel_l1(s, p[:, rb]):.4f}, against the unchanged output {rel_l1(s, p):.4f}, output against its own swap {rel_l1(p[:, rb], p):.4f}")


@torch.no_grad()
def breakdown(rows):
    """Where the held-out error sits: by how enclosed a point is, and by how fast the light changes across its face.
    Also the noise floor: the rel L1 of a second K_EVAL-ray target against the first."""
    hf, grad, err, y_all, noise = [], [], [], [], [0.0, 0.0]
    for room, o, n, y, p in rows:
        hf.append(room.hit_fraction(o, n))
        # The light half a voxel away along the face, in both face directions, against the light here.
        u = torch.roll(n, 1, -1).abs()
        v = torch.roll(n, 2, -1).abs()
        ya, yb = room.target(o + 0.5 * u, n, K_EVAL, seed=2), room.target(o + 0.5 * v, n, K_EVAL, seed=3)
        grad.append(((ya - y).abs().sum(-1) + (yb - y).abs().sum(-1)) / y.sum(-1).clamp(min=1e-6))
        err.append((p - y).abs().sum(-1))
        y_all.append(y.sum(-1))
        y2 = room.target(o, n, K_EVAL, seed=4)
        noise[0] += (y2 - y).abs().sum().item()
        noise[1] += y.sum().item()
    hf, grad, err, y_all = (torch.cat(t) for t in (hf, grad, err, y_all))
    lines = [f"noise floor (second {K_EVAL}-ray target against the first): {noise[0] / noise[1]:.4f}"]
    for name, x, edges in (("near-field hit fraction", hf, (0, 0.01, 0.25, 0.5, 1.01)),
                           ("relative change over half a voxel", grad, (0, 0.1, 0.25, 0.5, 1e9))):
        lines.append(f"by {name}:")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            lines.append(f"  [{lo:g}, {hi:g}): {m.float().mean():.1%} of points, rel L1 {err[m].sum() / y_all[m].sum():.4f}, "
                         f"{err[m].sum() / err.sum():.1%} of the error")
    return lines


@torch.no_grad()
def picture(model, scene, room, path):
    """cascade | decoder | 4x the decoder's absolute error, with picture rel L1 and brightness."""
    cas, d = render(scene, room.L0, room.b, room.near)
    # The decoder needs no near-field rays and no denoiser: it gives each hit point's irradiance directly.
    hit, hit_idx, _, normal, L_cam, T_cam, pos = camera_hits(dict(scene, emission=scene["emission"] + room.b))
    E = torch.zeros(len(hit), 3, device=DEV)
    E[hit] = predict(model, model.encode(scene, room.scale), room.near, pos[hit], NORMALS.to(DEV)[normal[hit]], room.scale)
    dec = L_cam + T_cam * shade(scene, hit, hit_idx, E)[0]
    scale, res = torch.quantile(cas[d].max(-1).values, 0.99), math.isqrt(len(cas))
    tiles = [tonemap(x, scale, res) for x in (cas, dec, 4 * (dec - cas).abs())]
    Image.fromarray(np.concatenate(tiles, 1)).save(path)
    return (f"{path} (cascade | decoder | 4x decoder error): decoder picture rel L1 "
            f"{(dec[d] - cas[d]).abs().sum() / cas[d].sum():.4f}, brightness {dec[d].sum() / cas[d].sum():.4f}")


def timed(f, reps=10):
    f()
    sync()
    t0 = time.time()
    for _ in range(reps):
        f()
    sync()
    return (time.time() - t0) / reps * 1e3


@torch.no_grad()
def evaluate(model, tag, tiers=None):
    """The three test tiers on all their rooms, the held-out error broken down, pictures, frame time and size."""
    solid, cos = weights()
    model.eval()
    os.makedirs("out/decoder", exist_ok=True)
    tiers = tiers or make_tiers(solid, cos)
    for name, rooms in tiers.items():
        e, rows = irradiance_error(model, [r for _, r in rooms])
        print(f"{name} ({len(rooms)} rooms): irradiance {tier_line(e, rows)}")
        print(f"  color: {color_line(model, rows)}")
        if name == "held-out seeds":
            print("\n".join(breakdown(rows[:8])))
        elif name == "never trained":
            for label, r in rooms:
                print(f"  {label}: irradiance {tier_line(*irradiance_error(model, [r]))}")

    shown = tiers["held-out seeds"][:2] + tiers["held-out combination"][:1] + tiers["never trained"]
    for label, room in shown:
        print(picture(model, room.scene, room, f"out/decoder/{label}{tag}.png"))

    # Frame time. The conv net runs when the scene changes. The decoder runs per pixel, every frame.
    small = next(r for _, r in tiers["held-out seeds"] if r.scene["sigma"].shape[0] == 32)
    for name, scene in (("32^3 room", small.scene), ("64^3 hero room", tiers["never trained"][1][1].scene)):
        feats = model.encode(scene, 1.0)
        t_enc = timed(lambda: model.encode(scene, 1.0))
        line = f"{name}: conv net {t_enc:.1f} ms once per change; decoder per frame"
        for res, pts in (("256^2", 256 * 256), ("1080p", 1920 * 1080)):
            o, nrm = sample_faces(surface(scene), pts, torch.Generator(device=DEV).manual_seed(0))
            t32 = timed(lambda: model.decode(feats, o, nrm, 1.0))
            model.half()
            fh, oh, nh = [f.half() for f in feats], o.half(), nrm.half()
            t16 = timed(lambda: model.decode(fh, oh, nh, 1.0))
            model.float()
            line += f", {res} {t32:.2f} ms fp32 / {t16:.2f} ms fp16"
        print(line)
    mlp, tri = model.flops()
    nenc = model.encoder_params()
    nmlp = sum(p.numel() for p in model.mlp.parameters())
    print(f"decoder: {mlp} FLOPs per pixel in the MLP, plus {tri} for the trilinear reads; "
          f"parameters: encoder {nenc}, decoder MLP {nmlp} ({nmlp * 2 / 1e3:.1f} KB in fp16)")


@torch.no_grad()
def contact(count=24, cols=6, family="wide"):
    """count rooms of a family, each rendered with the exact cascade and labeled, for a check by eye."""
    solid, cos = weights()
    tiles = []
    for s in range(count):
        scene, p = mix(s, family)
        room = Room(scene, solid, cos)
        img = Image.fromarray(dataset_picture(scene, room.L0, room.b, room.near))
        kinds = ", ".join(sorted({l["kind"] for l in p["lights"]}))
        text = f"s{s} {p['n']}^3 {len(p['lights'])} lights{' (dominant)' if p['dominant'] is not None else ''}" \
               f"{', open front' if p['open_front'] else ''}{', %d chairs' % len(p['chairs']) if 'chairs' in p else ''}" \
               f"{', %d tables' % len(p['tables']) if p.get('tables') else ''}{', sun' if p.get('sun') else ''}\n{kinds}"
        ImageDraw.Draw(img).multiline_text((4, 2), text, fill=(255, 255, 0))
        tiles.append(np.asarray(img))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, count, cols)]
    os.makedirs("out/decoder", exist_ok=True)
    path = f"out/decoder/{family}{'_tables' if TABLES else ''}{'_sun' if SUN_ROOMS else ''}_contact_sheet.png"
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    print(f"saved {path}")


@torch.no_grad()
def check_swap(P=8192):
    """PerChannel at initialization: swapping red and blue in the input swaps them in the output, to float rounding.
    It holds by construction, so it needs no training. The Cornell box's tinted glass takes the per-channel density path."""
    torch.manual_seed(0)
    m, rb = PerChannel().to(DEV), [2, 1, 0]
    cornell = cornell_box(64, DEV)
    for name, scene in (("chairs s4", mix(4, "chairs")[0]), ("Cornell", cornell)):
        o, n = sample_faces(surface(scene), P, torch.Generator(device=DEV).manual_seed(0))
        p = m.decode(m.encode(scene, 1.0), o, n, 1.0)
        sw = dict(scene, **{k: scene[k][..., rb].contiguous() for k in ("emission", "albedo", "sigma")})
        q = m.decode(m.encode(sw, 1.0), o, n, 1.0)
        err, spread = (q - p[:, rb]).abs().max().item(), (p - p[:, rb]).abs().max().item()
        print(f"channel swap, {name}: swapped output against the swapped input's output, max difference {err:.1e}; "
              f"the output's own red-blue difference {spread:.1e}")
        # The second number shows the channels do differ, so the first isn't zero only because the output is gray.
        assert err <= 1e-6 * p.abs().max().item() and spread > 0


@torch.no_grad()
@torch.no_grad()
def check_parts(P=16384):
    """The far-field target's split of the teacher, on the living room, with no training.
    Same rays: emit + bounce + far + direct must be the full teacher, to float rounding.
    Two implementations: the Metal kernel's parts against the plain PyTorch path's, which draw different rays.
    A perfect far-field model: the teacher's own fields F = far / V and B = bounce / (1 - V) from 1024 rays,
    composed with traced parts from 16 other rays, as the app would, against the full teacher from 1024 rays."""
    solid, cos = weights()
    room = Room(load_npz("explainer/scenes/living_room_64.npz", DEV), solid, cos)
    o, n = sample_faces(room.faces, P, torch.Generator(device=DEV).manual_seed(0))
    E, _, q = room.near.irradiance(o, n, 1024, 1e-3, 1, parts=True)
    total = q["emit"] + q["bounce"] + q["far"] + q["direct"]
    print(f"split, living room: parts against the full teacher, same rays, rel L1 {rel_l1(total, E).item():.1e}")
    print("  mean irradiance: " + ", ".join(f"{k} {q[k].mean().item():.4f}" for k in ("emit", "bounce", "far", "direct"))
          + f", share of rays out {q['V'].mean().item():.3f}")
    reference.NEAR_FUSED = False
    _, _, t = room.near.irradiance(o, n, 1024, 1e-3, 2, parts=True)
    reference.NEAR_FUSED = True
    print("  Metal kernel against PyTorch path, 1024 rays each: " + ", ".join(
        f"{k} rel L1 {rel_l1(q[k], t[k]).item():.4f}" for k in ("emit", "bounce", "far")) +
        f", share out mean difference {(q['V'] - t['V']).abs().mean().item():.4f}")
    V = q["V"][:, None]
    p = torch.cat([q["far"] / V.clamp(min=1e-6), q["bounce"] / (1 - V).clamp(min=1e-6)], -1)
    E16, _, q16 = room.near.irradiance(o, n, 16, 1e-3, 3, parts=True)
    print(f"  a perfect far-field model with 16 traced rays: rel L1 {rel_l1(compose(p, q16), E).item():.4f} against the "
          f"full teacher; the full teacher from 16 rays scores {rel_l1(E16, E).item():.4f}")


def check(P=16384):
    """Self-checks of the pool's two shortcuts and of PerChannel's channel swaps, with no training.
    Linearity: a room traced once per light and recolored must match a full trace of the recolored room.
    Symmetry: a rotated room's target, carried over by transform, must match a fresh trace of the rotated room,
    up to ray noise and the direction grid's slight asymmetry."""
    check_swap()
    check_parts()
    solid, cos = weights()
    g = torch.Generator(device=DEV).manual_seed(1)
    seed = next(s for s in range(100) if len(mix(s, "wide")[1]["lights"]) >= 4)
    scene = mix(seed, "wide")[0]
    lr = LightRoom(scene, solid, cos)
    o, n = sample_faces(lr.faces, P, g)
    full = Room(scene, solid, cos)
    y = full.target(o, n, K_EVAL, seed=1)
    noise = rel_l1(full.target(o, n, K_EVAL, seed=2), y).item()
    same = rel_l1(lr.lit(lr.color)[2].irradiance(o, n, K_EVAL, 1e-3, 1)[0], y).item()
    c = recolor(np.random.default_rng(5), len(lr.strength))
    s2, _, near = lr.lit(c)
    y2 = Room(dict(scene, emission=s2["emission"]), solid, cos).target(o, n, K_EVAL, seed=1)
    mixed = rel_l1(near.irradiance(o, n, K_EVAL, 1e-3, 1)[0], y2).item()
    print(f"linearity, wide seed {seed} ({len(lr.strength)} lights), {P} points at {K_EVAL} rays with the same rays: "
          f"sum of single-light traces against the full trace, procgen's colors {same:.2e}, random colors {mixed:.2e}")
    print(f"noise floor for scale (a second {K_EVAL}-ray target against the first): {noise:.4f}")
    for k, name in ((5, "a quarter turn"), (3, "a half turn"), (1, "a mirror")):
        rs, ro, rn = transform(k, scene, o, n)
        yr = Room(dict(rs, eye=scene["eye"]), solid, cos).target(ro, rn, K_EVAL, seed=1)
        print(f"symmetry, {name}: carried-over target against a fresh trace of the turned room, rel L1 "
              f"{rel_l1(y, yr).item():.4f}, brightness {(y.sum() / yr.sum()).item():.4f}")


def overfit(steps, loss_name, arch="joint", level0="full", channel_start=1):
    """Train on one room's fixed points until the decoder fits them: the gate before the full run."""
    solid, cos = weights()
    seed = next(s for s in range(100) if len(procgen.generate(FAMILY, s, N)[1]["blockers"]) >= 4)
    room = Room(procgen.generate(FAMILY, seed, N, DEV)[0], solid, cos)
    g = torch.Generator(device=DEV).manual_seed(0)
    o, n = sample_faces(room.faces, 65536, g)
    y = room.target(o, n, K_EVAL)
    model = build(arch, level0, channel_start).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(1, steps + 1):
        for grp in opt.param_groups:
            grp["lr"] = 5e-4 * min(step / (0.05 * steps), 0.5 * (1 + math.cos(math.pi * step / steps)))
        i = torch.randint(0, len(o), (8192,), device=DEV, generator=g)
        loss = loss_fn(loss_name, model.decode(model.encode(room.scene, room.scale), o[i], n[i], room.scale), y[i], room.scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % (steps // 10) == 0:
            sync()
            print(f"step {step}: {loss_name} loss {loss.item():.4f}, {(time.time() - t0) / step * 1e3:.0f} ms/step", flush=True)
    with torch.no_grad():
        p = model.decode(model.encode(room.scene, room.scale), o, n, room.scale)
        y2 = room.target(o, n, K_EVAL, seed=1)
    print(f"room seed {seed}: overfit rel L1 on all 65536 points {rel_l1(p, y):.4f}, "
          f"noise floor (a second target) {rel_l1(y2, y):.4f}, chroma {chroma(p):.3f} against the target's {chroma(y):.3f}")


def build(arch, level0, channel_start=1, target="full", offset=False):
    out = (6 if target == "far" else 3) if arch == "joint" else (2 if target == "far" else 1)
    if arch == "joint":
        return Decoder(level0=level0, out=out, offset=offset, target=target)
    return PerChannel(level0=level0, first=channel_start, out=out, offset=offset, target=target)


def load(tag):
    ck = torch.load(f"out/decoder/model{tag}.pt")
    # An indirect model's scale and input need every light direct, as it was trained.
    reference.DIRECT_ALL = ck.get("direct") == "all"
    # Checkpoints from before the offset inputs were dropped have no offset key, and still have them.
    model = build(ck.get("arch", "joint"), ck.get("level0", "full"), ck.get("channel_start", 1),
                  ck.get("target", "full"), ck.get("offset", True)).to(DEV)
    model.load_state_dict(ck["state"])
    return model.eval()


@torch.no_grad()
def compare(tags, P=16384):
    """Several checkpoints on the same held-out points and 256-ray targets: overall rel L1 and brightness, and the same
    on the most enclosed points (near-field hit fraction over 0.5) and on shadow edges (relative change over half a
    voxel above 0.25), as in notes/step4-per-pixel-decoder.md. Then pictures of s224 and s225: cascade, then each model."""
    solid, cos = weights()
    models = {t: load(t) for t in tags}
    g = torch.Generator(device=DEV).manual_seed(1)
    acc = {(t, r): [0.0, 0.0, 0.0] for t in tags for r in ("all", "enclosed", "edge")}  # |error|, prediction, target
    for s in range(HELD, 256):
        room = Room(procgen.generate(FAMILY, s, N, DEV)[0], solid, cos)
        o, n = sample_faces(room.faces, P, g)
        y = room.target(o, n, K_EVAL, seed=1)
        u, v = torch.roll(n, 1, -1).abs(), torch.roll(n, 2, -1).abs()
        ya, yb = room.target(o + 0.5 * u, n, K_EVAL, seed=2), room.target(o + 0.5 * v, n, K_EVAL, seed=3)
        grad = ((ya - y).abs().sum(-1) + (yb - y).abs().sum(-1)) / y.sum(-1).clamp(min=1e-6)
        masks = {"all": torch.ones_like(grad, dtype=torch.bool), "enclosed": room.hit_fraction(o, n) > 0.5, "edge": grad > 0.25}
        for t, m in models.items():
            p = m.decode(m.encode(room.scene, room.scale), o, n, room.scale)
            for r, k in masks.items():
                a = acc[t, r]
                a[0] += (p[k] - y[k]).abs().sum().item()
                a[1] += p[k].sum().item()
                a[2] += y[k].sum().item()
    for t in tags:
        print(f"model{t or ' (first run)'}: " + ", ".join(
            f"{r} rel L1 {acc[t, r][0] / acc[t, r][2]:.4f} brightness {acc[t, r][1] / acc[t, r][2]:.4f}" for r in ("all", "enclosed", "edge")))
    for s in (224, 225):
        scene = procgen.generate(FAMILY, s, N, DEV)[0]
        room = Room(scene, solid, cos)
        cas, d = render(scene, room.L0, room.b, room.near)
        hit, hit_idx, _, normal, L_cam, T_cam, pos = camera_hits(dict(scene, emission=scene["emission"] + room.b))
        rgb = [cas]
        for t, m in models.items():
            E = torch.zeros(len(hit), 3, device=DEV)
            E[hit] = m.decode(m.encode(scene, room.scale), pos[hit], NORMALS.to(DEV)[normal[hit]], room.scale)
            rgb.append(L_cam + T_cam * shade(scene, hit, hit_idx, E)[0])
        scale, res = torch.quantile(cas[d].max(-1).values, 0.99), math.isqrt(len(cas))
        path = f"out/decoder/compare_s{s}.png"
        Image.fromarray(np.concatenate([tonemap(x, scale, res) for x in rgb], 1)).save(path)
        print(f"{path} (cascade | " + " | ".join(f"model{t}" for t in tags) + "): " + ", ".join(
            f"model{t} picture rel L1 {(x[d] - cas[d]).abs().sum() / cas[d].sum():.4f}, brightness {x[d].sum() / cas[d].sum():.4f}"
            for t, x in zip(tags, rgb[1:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("overfit", "train", "eval", "compare", "contact", "check"))
    ap.add_argument("--steps", type=int, default=None,
                    help="overfit steps (default 2000); with train, a step budget that replaces --minutes")
    ap.add_argument("--minutes", type=float, default=30, help="training time budget")
    ap.add_argument("--points", type=int, default=32768, help="surface points per step")
    ap.add_argument("--level0", choices=("full", "one", "none"), default="full",
                    help="residual blocks at level 0: both shared blocks, only the first, or none")
    ap.add_argument("--pool", type=int, default=24, help="rooms kept in the training pool")
    ap.add_argument("--refresh", type=int, default=16, help="steps between replacing the pool's oldest room")
    ap.add_argument("--symmetries", type=int, choices=(4, 8), default=8,
                    help="8 rotations and mirrors, or only the 4 mirrors that are exact for the direction grid")
    ap.add_argument("--chairs", type=float, default=0.0,
                    help="share of the wide family's rooms that get FromThinAir chairs; with contact, show chairs rooms")
    ap.add_argument("--tables", type=float, default=0.0,
                    help="share of wide and chairs rooms that get coffee tables, low shelves and benches")
    ap.add_argument("--sun-rooms", type=float, default=0.0,
                    help="share of rooms with a window that get a directional sun through it")
    ap.add_argument("--arch", choices=tuple(ARCHS), default="joint",
                    help="joint: one network over all nine input channels. perchannel: one network per color channel, "
                         "with shared weights and a shared density trunk; see PerChannel")
    ap.add_argument("--channel-start", type=int, choices=(1, 2), default=1,
                    help="perchannel: the first level of the per-channel trunk. 2 is about 30%% faster at 64^3")
    ap.add_argument("--teacher", choices=("direct", "cascade"),
                    help="the target's light: small lights sampled directly (the default), or the cascade alone, as "
                         "checkpoints before it were trained. eval takes it from the checkpoint")
    ap.add_argument("--direct", choices=("small", "all"), default="small",
                    help="the teacher's direct light: the small lights only (the default), or every light, as the "
                         "indirect target needs; eval takes it from the checkpoint")
    ap.add_argument("--target", choices=("full", "far", "indirect"), default="full",
                    help="full: the model learns all the irradiance. far: it learns only the smooth parts, the light "
                         "from beyond the near field and the near hits' bounce, and the app traces the rest; see compose. "
                         "indirect: with --direct all, it learns only the far field's indirect light F; see notes/indirect-only.md")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rays", type=int, default=K_TRAIN, help="near-field rays per training target, a square")
    ap.add_argument("--loss", choices=("l1", "l2"), default="l2",
                    help="relative L2 over the detached prediction (default), or relative L1 as in the first run")
    ap.add_argument("--tags", nargs="+", default=[""], help="checkpoints for compare, by tag")
    args = ap.parse_args()
    # Checkpoints without a teacher key learned from the cascade alone, so eval scores them against it.
    if args.teacher is None and args.cmd == "eval":
        args.teacher = torch.load(f"out/decoder/model{args.tag}.pt").get("teacher", "cascade")
    args.teacher = args.teacher or "direct"
    reference.DIRECT = args.teacher == "direct"
    if args.cmd == "eval":
        args.direct = torch.load(f"out/decoder/model{args.tag}.pt").get("direct", "small")
    reference.DIRECT_ALL = args.direct == "all"
    assert args.target != "indirect" or args.direct == "all", "--target indirect needs --direct all"
    if args.cmd == "compare":
        compare(args.tags)
        return
    global TABLES, SUN_ROOMS
    TABLES, SUN_ROOMS = args.tables, args.sun_rooms
    if args.chairs > 0:
        # The chairs family takes its share out of the wide family's. Left at 0, the mix stays exactly as it was.
        global MIX
        MIX = {"wide": MIX["wide"] * (1 - args.chairs), "chairs": MIX["wide"] * args.chairs} | {
            k: v for k, v in MIX.items() if k != "wide"}
    if args.cmd == "contact":
        contact(family="chairs" if args.chairs > 0 else "wide")
        return
    if args.cmd == "check":
        check()
        return
    if args.cmd == "overfit":
        overfit(args.steps or 2000, args.loss, args.arch, args.level0, args.channel_start)
        return
    if args.cmd == "train":
        solid, cos = weights()
        model = build(args.arch, args.level0, args.channel_start, args.target).to(DEV)
        tiers = make_tiers(solid, cos)
        pool = Pool(train_scenes(), args.pool, args.refresh, solid, cos, args.symmetries)
        steps, secs, t_data = train_loop(model, pool, args.minutes, args.points, args.rays, args.loss, tier_rooms(tiers), steps=args.steps)
        os.makedirs("out/decoder", exist_ok=True)
        torch.save({"state": model.state_dict(), "steps": steps, "secs": secs, "rays": args.rays, "loss": args.loss,
                    "points": args.points, "level0": args.level0, "pool": args.pool, "refresh": args.refresh,
                    "symmetries": args.symmetries, "chairs": args.chairs, "tables": args.tables,
                    "sun_rooms": args.sun_rooms, "direct": args.direct, "arch": args.arch,
                    "channel_start": args.channel_start, "target": args.target, "offset": False,
                    "teacher": args.teacher},
                   f"out/decoder/model{args.tag}.pt")
        print(f"trained {steps} steps in {secs:.0f} s, {secs / steps * 1e3:.0f} ms/step, "
              f"{t_data / secs:.0%} of the time making targets; saved out/decoder/model{args.tag}.pt")
        evaluate(model, args.tag, tiers)
    else:
        evaluate(load(args.tag), args.tag)


if __name__ == "__main__":
    main()
