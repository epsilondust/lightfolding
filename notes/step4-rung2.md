# Step 4, rung 2: fixed geometry, four pillars with random emission

Rung 2 trains one model for rooms that share their geometry but differ in which pillars glow, and in each pillar's color and brightness. The input is 12 numbers: 4 pillars x RGB emission, with an off pillar as zeros. The output is the merged level-0 light after the bounce, as in rung 1.

The results, in short:

- **The cascade is exactly linear in emission.** Four basis grids rebuild any room to 2e-4, which is fp16 rounding.
- **Model A has linearity built in.** It reaches 0.046 held-out rel L1 in 2.6 MB, against the exact basis at 50 MB.
- **Model B is the generic rung 1 model.** It reaches 0.099.
- **Both beat nearest neighbor**, which scores 0.240.
- **Model A's pictures are within 0.7% of the cascade's.**

Code: `train_rung2.py`. Background: `step4-general-model-plan.md`, `step4-rung0-dataset.md` and `step4-rung1.md`.

## Pillar albedo change in procgen

Linearity needs an off pillar to have the same sigma and albedo as an on pillar. Before this rung, a lit pillar took its glow color as albedo (g / max g), and an off pillar was 0.7 gray. So the geometry the light bounced off changed with the emission.

- **The fix.** Now every pillar has albedo 0.7, lit or not. The code is in `procgen.paint`.
- **Checks.** The procgen self-check passes for all four families.
- **What else changed.**
  - rung1 has no pillars, so its dataset is unchanged.
  - The rung 2, 3 and 4 contact sheets were re-rendered.
  - The rung 0 truth run on rung4 seed 0 predates the change.
- **Two small helpers.** `procgen.layout(n)` returns the fixed layout, and `procgen.room(...)` paints a room. The basis grids use them, and `generate` uses them too.

## Linearity check

`uv run python train_rung2.py basis` builds the 4 basis grids B_k. Each one is the fixed room with only pillar k on, at emission (1, 1, 1). Building all four took 2.2 s.

It then rebuilds 8 rung2 rooms outside the dataset (seeds 1000 to 1007) as sum_k e_k B_k, per channel, and compares against each room's own cascade.

| | Rel L1 |
|---|---|
| fp32 | 4.8e-8 |
| fp16 storage, as in the dataset | 2.3e-4 |

The cascade is linear to float precision, so there was no reason to stop before training. The basis is stored in `data/rung2/basis.pt`, in fp16.

## Data

- **The dataset.** `data/rung2/` holds 256 rooms, seeds 0 to 255, in the same shard layout as rung1.
- **Build.** 138 s, at 0.54 s and 13.2 MB per room, 3.2 GB in total.
- **Split.** By room.
  - Seeds 0 to 223 train.
  - Seeds 224 to 255 are held out.
  - Geometry is fixed, so every room has the same valid probes.

## Models

Both models keep rung 1's hash grid: T = 2^15, finest level 32, 16 levels x 2 features. They also keep rung 1's MLP of 256 x 256 with softplus outputs, the relative L2 loss with eps = 1, Adam, the one-cycle schedule, batch 8192 and 20k steps. Every number is measured after rounding the weights to fp16.

- **Model A, linear by construction.** The MLP sees only the probe position. It outputs one 64 x RGB response per pillar, which is 768 outputs. The prediction is the sum of the responses, weighted per channel by the pillars' emissions. So the network only has to learn four fixed fields. No emission ever enters the network itself.
- **Model B, generic.** This is rung 1's model, with the light's position replaced by the 12 emission numbers.
  - **Departure: no Fourier encoding.** The emissions go in raw, divided by 4, which puts them at about [0, 1]. The light is linear in them, so a smooth input suits it better than sines at many octaves.

## Results

Rel L1 is sum |fit - target| / sum target, over valid probes, all texels and channels.

| | Train rel L1 | Held-out rel L1 | Parameters | Size (fp16) | Training time | ms per step | Decode one room |
|---|---|---|---|---|---|---|---|
| Exact basis (4 cascade grids) | 0.00023 | 0.00023 | | 50.3 MB | 2.2 s to build | | |
| Model A (linear by construction) | 0.0440 | 0.0462 | 1,320,192 | 2.64 MB | 321 s | 16.1 | 15.0 ms |
| Model B (generic) | 0.0895 | 0.0993 | 1,175,232 | 2.35 MB | 182 s | 9.1 | 7.9 ms |
| Nearest neighbor | (n/a) | 0.240 | | | | | |

- **Model A is the better model.** Its held-out error is half of B's, at almost the same size. It is about 19 times smaller than the exact basis.
- **Both models generalize.**
  - Model A's held-out error is only 0.002 above its training error.
  - Model B's gap is 0.010. It has to learn how emission mixes the light, and it does that less exactly.
- **Model A's error is pure fitting error.** Linearity is exact by construction, so A's 0.046 is the cost of storing four 64-texel fields in a hash grid and an MLP.
  - Step 2's per-room field reached 0.125 on held-out probes of the hero room. The two are not directly comparable, since rung 2's rooms are simpler and every probe here was seen in training.
- **Model A trains slower per step.** Its last layer is 4 times wider, so a step takes 16.1 ms against 9.1 ms. It is still well inside the 10-minute budget.
- **The exact basis only works for this layout.** It is a lookup table for one room, as step 2's field is. The models keep the layout's geometry in their weights too, so none of them carries over to new geometry. That is rung 3's job.

### Decode time

The decode time is for one room's whole 32³ grid: 32,768 probes x 64 texels x RGB. It is timed after 3 warm-up decodes, as a mean over 10, with MPS synchronized.

- Model A takes 15.0 ms and model B takes 7.9 ms. This is for the whole grid, but it is plain PyTorch, not a fused kernel.
- For real time, notice that model A's responses don't depend on the emissions. So A can decode its four responses once. After that, changing the lights is just the weighted sum of four grids, which is the same cost as the exact basis but from 2.6 MB of weights. I didn't time this path.

## Pictures

Each picture shows the voxel picture lit by the cascade's L0 (left) next to the same room lit by model A's L0 (right). Both use the near field at 64 rays with denoise on, the same random seed, and the cascade's exposure.

The rooms are the first two held-out seeds with at least 2 lit pillars in view, chosen automatically: seeds 224 and 225.

| Room | Model | Picture rel L1 | Brightness ratio model/cascade |
|---|---|---|---|
| `out/rung2/held_s224_A.png` | A | 0.0055 | 1.000 |
| `out/rung2/held_s225_A.png` | A | 0.0067 | 0.996 |
| `out/rung2/held_s224_B.png` | B | 0.043 | 1.010 |
| `out/rung2/held_s225_B.png` | B | 0.037 | 1.002 |

- **Model A's halves can't be told apart by eye.** That includes the color bleeding from the pillars onto the walls and floor, and the shadows next to the blocker.
- **Model B's pictures are kept for comparison.** Its picture error is about 7 times A's.
- **The same caveat as rung 1.** Both halves use the cascade's pass-1 bounce field, since the models predict only L0 after the bounce.
  - For rung 2 this could be closed exactly, because the bounce is linear in emission too. Model A could carry four bounce responses, or the bounce could be derived from its own light.

Checkpoints: `out/rung2/model_A.pt` and `out/rung2/model_B.pt`.

## Rerun

```bash
uv run python train_rung2.py basis
uv run python build_dataset.py --family rung2 --count 256 --seed 0 --n 32
uv run python train_rung2.py train A
uv run python train_rung2.py train B
```

`train` prints the exact-basis and nearest-neighbor baselines first, then the model's numbers, the decode time and the pictures.
