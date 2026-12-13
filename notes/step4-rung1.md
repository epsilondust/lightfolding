# Step 4, rung 1: one model for a light moving in an empty box

Rung 1 trains one model on many rung1 rooms. Each room is the empty 32³ box with one glowing 5³ block at a random position. The model predicts the merged level-0 light after the bounce from the light's position. It is tested on rooms it never saw.

The point of the rung is to prove the training pipeline and the held-out evaluation end to end. Both work. The model generalizes to held-out rooms almost as well as it fits the training rooms, and it beats a nearest-neighbor lookup by a factor of three.

Code: `train_rung1.py`. Background: `step4-general-model-plan.md` and `step4-rung0-dataset.md`.

## Data and split

- The data is `data/rung1/`: 256 rooms, seeds 0 to 255, built in rung 0.
- The target is L0 after the bounce: 64 texels x RGB per probe, 32³ probes, masked by the stored validity mask. This is the same target as step 2.
- The split is by room, never by probe.
  - Seeds 0 to 223 train: 6.02 M valid probes.
  - Seeds 224 to 255 (shard 000224) are held out: 0.86 M valid probes. They are never seen in training.
- All 256 rooms are loaded once onto the GPU in fp16, about 3.2 GB, in about 2 s. Each batch samples random (room, probe) pairs from the training rooms.

## Model

The model is step 2's field with the light's position added as an input.

- **Hash grid over probe position.** It is the same as step 2's, with T = 2^15. The finest level is 32, to match the probe spacing at 32³. The grid sees only the probe position, so it can hold only what every room shares, which is the box itself.
- **Light inputs to the MLP.** Two Fourier encodings at 6 octaves are concatenated with the hash features:
  - the light's center, scaled to [-1, 1];
  - the offset from the probe to the light's center, divided by n.
- **MLP.** 104 inputs, then 256, 256, and 192 softplus outputs.
- **Training.** Relative L2 loss with eps = 1, Adam with lr 1e-2 and betas (0.9, 0.99), a one-cycle schedule, batch 8192, and 20k steps. All of this is unchanged from step 2.
- **Measured in fp16.** The weights are rounded to fp16 before every measurement, since that is how the model would ship. The checkpoint is `out/rung1/model.pt`.

There are no departures from the brief.

## Results

Relative L1 per texel is sum |fit - target| / sum target, over the valid probes, all texels and channels.

| | Train rel L1 | Held-out rel L1 | Parameters | Size (fp16) | Training time | ms per step |
|---|---|---|---|---|---|---|
| Model with offset | 0.140 | 0.144 | 1,190,592 | 2.38 MB | 161 s | 8.1 |
| Model without offset | 0.204 | 0.212 | 1,181,376 | 2.36 MB | 172 s | 8.6 |
| Nearest neighbor | (n/a) | 0.469 | | | | |

- **The model generalizes.** Held-out error is only 0.004 above training error. So the remaining error is how well the model fits, not a failure to carry over to new rooms.
- **It beats lookup.** Nearest neighbor is 0.469 on held-out rooms, about 3.3 times worse. The model has learned how the light moves, not just which stored room looks closest.
- **The offset input matters.** Without it, held-out error rises from 0.144 to 0.212. That confirms the brief's reasoning: a single light's radiance depends mostly on where the light sits relative to the probe.
- **Nearest neighbor has no training number.** On a training room it would find the room itself, so it is measured on held-out rooms only.
- **Compared with step 2.** Step 2's per-room field reached 0.125 held-out on probes inside the hero room. Here one model covers a whole family of rooms at 0.144. The rooms are much simpler, so the two numbers are not directly comparable.

### Timing

- The offset model was trained twice with the same settings. The second run picked new picture rooms (see below).
- The second run took 204 s at 10.2 ms per step. Its numbers matched the first: train 0.1399, held-out 0.1445.
- The table uses the first run's time. The second run was slower for no reason in the code. I believe it was load on the machine, but I didn't check.

## Pictures

Each picture puts the voxel picture lit by the cascade's L0 (left) next to the same room lit by the model's L0 (right). Both use the near field at 64 rays with denoise on, the same random seed, and the cascade's exposure.

The rooms are the first two held-out seeds whose glowing block the camera sees: seeds 224 and 225. The selection is automatic. The first draft used seed 229, whose light is out of frame, and an unseen light makes a weak test. That draft was replaced.

| Room | Picture rel L1 | Brightness ratio model/cascade |
|---|---|---|
| `out/rung1/held_s224.png` | 0.026 | 0.999 |
| `out/rung1/held_s225.png` | 0.033 | 0.984 |

- **They look alike.** The two halves are hard to tell apart.
- **Where they differ.** In seed 225 the model's wall near the light is slightly smoother and brighter, and it lacks a little of the cascade's faint mottling.
- **The picture error is lower than the per-texel error.** The near field traces the nearby scene itself, and it reads L0 only for rays that escape. Shading also averages many texels together. So 0.144 per texel becomes about 0.03 in the picture.

### Caveat: the bounce field

Both halves of each picture use the cascade's pass-1 bounce field. The model predicts only L0 after the bounce, but the near field also needs the bounce as emission on nearby surfaces. So the model's picture is not fully independent of the cascade.

This is fine for rung 1, whose target is L0 only. A model that renders on its own will also need the bounce field, either predicted or derived from its own light. That's an open question for the later rungs.

## Rerun

```bash
uv run python train_rung1.py
uv run python train_rung1.py --no-offset
```

The first command trains the model, prints both rel L1 numbers and the baseline, saves `out/rung1/model.pt`, and renders the two pictures. The `--no-offset` run prints numbers only.
