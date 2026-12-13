# Step 2: neural field for the merged level-0 light

## Target

- The merged level-0 radiance of the walled room, from out/room_64/light_grid.pt. Its L0 is (64 texels, 3, 64, 64, 64) in fp32, which is 201.3 MB of the file's 204 MB. The rest is the pass-1 bounce field, (64^3, 3), 3.1 MB.
- Probes inside solids are left out of the loss, with the merge's validity mask: (sigma < SOLID).any(-1).
- Merged transmittance is not a target. It isn't even stored: the cache keeps only L0[:, :3]. Nothing that shades reads it. `check`, `bounce` and the near field all slice [:3].
- 90% of the valid probes train, and 10% are held out, chosen at random with seed 0.
- This field is per-scene. It is compression of this one room's light, not a model that generalizes. Any change to the room means rebuilding the grid and retraining. The checkpoint carries the light grid's key, and reference.py refuses a field that doesn't match.

## Model (field.py) and training (train.py)

- Hash grid: 16 levels, 2 features per level, base resolution 4, finest 64. Levels whose (r + 1)^3 vertices fit in the table index it densely. The others use the Instant-NGP spatial hash.
- MLP: 32 inputs, then two hidden layers of 256 with ReLU, then 192 outputs (64 texels x RGB), then softplus.
- Loss: relative L2, (yh - y)^2 / (sg(yh)^2 + 1).
- Adam with lr 1e-2, betas (0.9, 0.99), one-cycle schedule, batches of 8192 probes, 20k steps.
- Checkpoints are stored in fp16. Errors are measured after the fp16 round trip. The checkpoint also carries the bounce field, sparse and in fp32: 17,034 surface voxels, 0.27 MB. So `--field` doesn't need light_grid.pt at all. The bounce was first stored in fp16, but that changed the lit scene slightly, and the cached truth's key no longer matched. In fp32 the lit scene is bit-identical to the grid run's.

### Departures from the brief, and why

- **Finest level 64, not 128.** At 128, each probe center fell on a hash vertex of its own at the finest levels. Held-out probes were then never fit, and held-out error grew during training: 0.30 to 0.46 at T = 2^14, and up to 3.7 at T = 2^16.
- **softplus, not exp.** exp blew up at positions the field hadn't seen. It drove the 3.7 above.
- **Hidden width 256, not 64.** With 192 outputs, 64 was the bottleneck. In 3000-step runs at T = 2^16, training error was 0.21 at width 64, 0.17 at 128, 0.14 at 256 and 0.12 at 512.
- **eps = 1 in the relative L2, not about 0.01.** With eps = 0.01, every texel counted alike, including the many nearly black ones. The bright light, which is what shading sees, fit worse: 0.21 against 0.18 on training probes at width 64. eps = 1 is close to the brightest radiance, about 3.6. So bright texels are still scaled down, but dim ones count in absolute terms. At width 256, eps = 1 matched width 512 with eps = 0.01.

## T sweep, 20k steps

Relative L1 is sum |fit - grid| / sum grid, over all texels and channels of the probes in question.

| T | Parameters | fp16 size | vs 201.3 MB grid | Train rel L1 | Held-out rel L1 | Training time |
|---|---|---|---|---|---|---|
| 2^14 | 647,872 | 1.30 MB | 155x | 0.102 | 0.143 | 133 s (6.7 ms/step) |
| 2^16 | 2,220,736 | 4.44 MB | 45x | 0.093 | 0.171 | 145 s (7.2 ms/step) |
| 2^18 | 8,512,192 | 17.0 MB | 12x | 0.086 | 0.125 | 252 s (12.6 ms/step) |

- Parameters: 32 T for the hash table plus 123,584 for the MLP. The sparse bounce field adds 0.27 MB to each checkpoint.
- Training error falls with T. Held-out error doesn't fall steadily: 2^16 is worse than 2^14, and 2^18 is the best.
- Held-out error is still falling slowly at 20k steps for T = 2^14 (0.145 at 15k, 0.143 at 20k).

## End to end

`--field` decodes the field once at the 64^3 probe centers, then every reader of the grid runs unchanged: the near field's escaped-ray lookups and the 64-probe check. The cascade method itself is unchanged. Pictures lit by a field are saved with a `_field` suffix.

| T | Decode | Voxel picture vs surface truth | Voxel picture vs grid picture | Mesh picture vs grid mesh picture | Mesh brightness vs grid |
|---|---|---|---|---|---|
| grid | | 0.0689 | | | |
| 2^14 | 0.14 s | 0.0661 | 0.0137 | 0.0040 | 0.998 |
| 2^16 | 0.07 s | 0.0677 | 0.0135 | 0.0038 | 0.998 |
| 2^18 | 0.07 s | 0.0668 | 0.0112 | 0.0032 | 0.999 |

- All values are relative L1 over the diffuse pixels. Both pictures use the near field at 64 rays, with denoise on.
- The field's 9 to 11% error against the grid nearly vanishes in the pictures, at 0.3 to 0.4% on the mesh picture. Irradiance averages many directions, and per-texel errors mostly cancel.
- Against the surface truth, every field is about as good as the grid, and slightly better. Within this measurement that's noise, not a real gain.
- 64-probe check with T = 2^18: 0.178, against 0.158 for the grid. That is the field's per-texel error showing through.
- Picture shown: T = 2^18, the most accurate, in out/room_64/cascade_mesh_field.png. out/room_64/grid_vs_field.png puts grid on the left and field on the right. They're visually the same. T = 2^14 is nearly as good at 13x less storage.
- Time: the full mesh run is 12.6 s, the same as with the grid, because decoding takes 0.07 to 0.14 s.
- Querying the field directly at each escaped ray's end point, instead of decoding once, costs about 240 ns per point. The mesh picture has tens of millions of escaped rays, so that would add over 10 s, far past the 1 s budget. Decoding once at the probes is the only option that fits the budget here.
