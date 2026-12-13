# Explainer animation: storyboard (draft for review)

This is the plan for the After Effects explainer. Nothing has been built in After Effects yet. The storyboard needs an OK before that starts.

## Summary

- One video, about 4 minutes, 1920x1080 at 30 fps.
- Three parts, in order: how radiance cascades work, how we approximate them, and how we compress the approximation.
- Part 1 is complete and can be built now. Part 2 is half real (the reference renderer) and half placeholder (the neural model). Part 3 is mostly placeholder.
- Every graphic is made by us, either in After Effects or rendered from our own code. Nothing needs to be found online, so there are no outside licenses to track.
- Placeholders are marked **[PLACEHOLDER]** in this file. In the video they appear as a dashed outline with a small "TBD" tag, so nobody mistakes them for results.

## Hero scene (beyond the Cornell box)

The video should not live in the Cornell box. The plan is to build a more striking scene in Blender, convert it to voxels, and run it through our renderer. The hero scene carries the opening, the Part 1 diagrams and the closing shots.

The Cornell box still appears in Part 2. That is where all of our measured numbers come from, so it stays as the "lab" scene for the before-and-after comparisons.

### What our renderer is good and bad at

These limits shape which scenes will look good.

- **One bounce is coming, and only one.** Today only direct light shows up, so anything no emitter sees is pure black. The coder adds one bounce with scattering after colored transmittance. Then light reflects once off surfaces, so areas the lights can't see directly get some light. A second bounce doesn't happen, so deep corners stay dark. The scene still looks best with several emitters spread around, but it no longer needs them everywhere.
- **Colored emitters look great.** Each emitter can have its own color, and cascades handle many small lights at no extra cost. That is a real selling point to show off.
- **Voxels are coarse.** At 64³, each voxel is about 1.5% of the scene width. Chunky, blocky shapes read well. Thin details like railings or leaves disappear.
- **Shadows are the star.** Long shadows through gaps, arches and pillars show the penumbra condition directly on screen.
- **Colored translucency is coming.** The cascade march already uses absorption (Beer-Lambert), so a low-density voxel is a see-through volume that dims the light behind it. After the trilinear fix lands, the coder adds per-channel density and transmittance, a per-channel merge, and a camera pass that marches through translucent voxels. A magenta crystal will then tint the light passing through it. With the bounce, translucent voxels also scatter light, so a crystal looks lit from within when an emitter is nearby. There is still no refraction and no mirror reflection.
- **Decision (planner, 2026-12-11): colored transmittance is approved.** An earlier call to keep it scalar was reversed after the user approved it. The raw data grows by 50%, from about 536 MB to about 804 MB.
- **Decision (planner, 2026-12-11): one bounce with scattering is approved.** It comes after colored transmittance. The data size stays the same, because the bounce changes what the data holds, not its shape.

### Concepts

**Chosen (2026-12-11): a room with pipes, light pillars and blockers.** The user dropped the crystal grotto after a first render. They described the room to a separate modeler session, approved `explainer/scenes/room_64.npz`, and kept the coder's render in `out/room_64/` as it is. The room's details are in `notes/room-modeler.md`. The concepts below are the earlier options and stay for reference only.

1. **Crystal grotto.** A cave with crystals in three or four colors (teal, magenta, amber). A few crystals glow. The rest don't emit at all. They are translucent, so they tint the light passing through them and glow from within when a lit crystal sits nearby. Stalagmites cast colored shadows that overlap, and the bounce picks up color from the crystals onto the cave walls. It is naturally chunky, so it suits voxels.
2. **Lantern ruin at night.** Stone arches and broken columns, with hanging lanterns in warm colors and one cool moonlight emitter through a gap in the roof. The arches throw long shadows, which is ideal for the penumbra scene. The bounce lifts the stone undersides of the arches. Lanterns could have translucent colored paper shades.
3. **Neon alley.** Blocky buildings with neon signs in pink and cyan, plus lit windows. Very colorful, but it reads as city clutter at 64³.
4. **Stone lantern garden.** A small courtyard with stone lanterns, a gate, steps and a pond edge, lit only by the lanterns. The bounce fills the courtyard floor softly.

### Pipeline

1. Model the scene in Blender with blocky geometry. Emitters get an emission material, translucent objects get a colored density, and everything else gets a base color.
2. An export script samples the scene into a 64³ grid. It writes emission, sigma and albedo in the same format as `scene.py`. Sigma becomes per channel once colored transmittance lands, and the format may gain scattering fields with the bounce, so the exporter follows whatever format the coder settles on.
3. The reference renderer loads that grid instead of `cornell_box()`. That needs a small loader in the renderer, which is the coder session's code, so it is a request to that session rather than something this session edits.
4. Render the cascade and brute-force images, plus a camera path of stills if we want camera moves.

The files for this are in `explainer/scenes/`:

- `room_build.py` builds `room.blend`, the approved hero room. `grotto_build.py` builds the dropped grotto, and its helpers are reused by `room_build.py`.
- `voxelize.py` runs inside Blender and writes `<scene>_<N>.npz` for any grid size N. It reads tags on each object (air, rock, translucent crystal, emitter) rather than materials.
- `preview_npz.py` makes a quick unlit picture of a voxelized scene to check shapes and colors. Real lighting comes from the renderer.

### Open questions for the hero scene

Grid size is still open with the planner. Until it is settled, the scene is designed to read well at 64³.

- Should the hero scene use 128³ instead of 64³? It would look much better. But the raw cascade data scales with the probe count. Doubling the grid on each axis gives 8× the probes, so about 6.4 GB instead of about 804 MB, and tracing time grows by at least as much. That may be too much for the M2 Max, so 96³ (about 2.7 GB) might be a middle ground. This assumes the level count and direction sizes stay the same.

## Look and feel

The look is dark and calm. The background is a deep blue-gray gradient with a soft vignette. Diagrams use thin light-gray lines.

Each cascade level gets its own color, and that color stays the same through the whole video. Level 0 is warm (amber), and the colors move toward cool (blue, violet) as levels go up. This means a viewer can tell which level a ray, probe or texel belongs to without reading a label.

The Cornell box colors (red wall, green wall, white light) appear only when we show the scene or our renders. That keeps "scene" and "diagram" visually separate.

Text is short and sits in the title-safe area. The font needs to be one we can use freely. Inter (SIL Open Font License) is the proposal, unless you prefer another font you already have.

Motion follows one rule set throughout. Lines draw on, rays shoot out along their direction, grids build in with a quick stagger, and holds keep a slow push so nothing freezes.

## Narration

Each scene below has draft narration. It can be voice-over or on-screen captions; that is one of the open questions at the end.

---

## Part 0: Opening (0:00 to 0:10)

### Scene 0.1: Title (0:00 to 0:10)

- **Shows:** Our cascade render of the hero scene fades up. A few faint rays trace across it, colored by level.
- **On-screen text:** "lightfolding" and, under it, "Radiance cascades, approximated and compressed".
- **Narration:** "This is a quick look at how radiance cascades light a scene, how we're approximating them with a small network, and how much that saves."
- **Graphics:** Make. Uses `out/cascade.png`.

---

## Part 1: How radiance cascades work (0:10 to 1:55)

### Scene 1.1: The problem (0:10 to 0:30)

- **Shows:** A side view of the box. One point on the floor sends rays out in a hemisphere. Then the camera pulls back, and every pixel does the same thing, until the frame is a haze of rays.
- **On-screen text:** "Every point gathers light from every direction." Then a counter: "256 × 256 pixels × 4,096 rays = 268 million rays".
- **Narration:** "Global illumination means each point collects light from all around it. Do that the direct way, with lots of rays per pixel, and the ray count gets huge fast. Our brute-force reference uses 4,096 rays per pixel and takes about 107 seconds."
- **Numbers:** 4,096 rays per pixel and 107 s come from `notes/step1-reference-renderer.md`. The 256 × 256 image size is from `reference.py`.
- **Graphics:** Make (2D diagram and rays). The counter is a plain number count-up.

### Scene 1.2: The penumbra condition (0:30 to 0:55)

- **Shows:** A 2D side view with a light, a box (occluder) and a floor. The shadow edge is sharp right next to the box and gets blurrier farther away.
  - Near the box, a row of tightly spaced probes appears. Each probe has only a few direction lines.
  - Far away, a row of widely spaced probes appears. Each has many direction lines.
- **On-screen text:** "Close: dense probes, few directions." Then "Far: sparse probes, many directions."
- **Narration:** "Shadows give us a shortcut. Close to an object, light changes quickly from place to place, but you don't need many directions to see it. Far away, it's the reverse. Light changes slowly across space, but distant things are small, so you need finer directions to catch them."
- **Graphics:** Make (2D diagram).

### Scene 1.3: The cascade hierarchy (0:55 to 1:15)

- **Shows:** A stack of probe grids, one per level, in a slightly tilted 3D view. Level 0 is dense and each level above it is sparser. Next to each grid, a small square direction texture grows larger with each level.
- Then a compact table builds in, one row per level, with the real numbers from our renderer:

  | Level | Probe spacing | Probes | Directions | Distance interval (voxels) |
  |---|---|---|---|---|
  | 0 | 1 | 64³ | 8 × 8 | 0 to 2 |
  | 1 | 2 | 32³ | 16 × 16 | 2 to 6 |
  | 2 | 4 | 16³ | 32 × 32 | 6 to 14 |
  | 3 | 8 | 8³ | 64 × 64 | 14 to 30 |
  | 4 | 16 | 4³ | 128 × 128 | 30 to 62 |
  | 5 | 32 | 2³ | 256 × 256 | 62 to 126 |

- **On-screen text:** "Each level up: 2× probe spacing per axis, 2× directions per axis (4× in total), 2× interval length."
- **Narration:** "That shortcut turns into a hierarchy. Each level up, probes are twice as far apart on each axis. Each probe gets twice as many directions on each axis, so four times as many in total. And each level looks twice as far."
- **Numbers:** From `cascades.py` (`RES0 = 8`, `INTERVAL0 = 2.0`, `LEVELS = 6`, 64³ grid). These should be rechecked right before building, since the renderer is still being refined.
- **Graphics:** Make (3D layers in After Effects).

### Scene 1.4: Direction textures (1:15 to 1:25)

- **Shows:** A sphere of directions around one probe. It unfolds into an octahedron, and the octahedron flattens into a square grid of texels. Each texel is a small patch of directions.
- **On-screen text:** "Directions are stored as a small square image."
- **Narration:** "Each probe keeps its directions in a little square image. Every pixel in it stands for a small patch of the sphere."
- **Graphics:** Make. The sphere-to-octahedron-to-square unfold can be done as a 3D shape animation in After Effects. A fallback is to pre-render the unfold in Python (matplotlib or Blender, both under licenses that allow this use) and import it as footage.

### Scene 1.5: Intervals, radiance and transmittance (1:25 to 1:40)

- **Shows:** One probe position with concentric shells around it, one shell per level, in the level colors. Ray segments shoot out, and each level only draws its own segment between two shells.
  - One segment hits a wall and turns solid. A label shows "L" (light it found) and "T = 0" (nothing gets through).
  - Another segment passes through empty space. It shows "L = 0" and "T = 1".
- **On-screen text:** "Each level traces only its own distance range." Then "It stores radiance (L) and transmittance (T)."
- **Narration:** "Each level only traces its own slice of distance. For each direction it stores two things: how much light it found, and how much of the view is still open past that slice."
- **Graphics:** Make (2D or 3D diagram).

### Scene 1.6: The merge (1:40 to 1:55)

- **Shows:** Three short beats, top level first, folding down toward level 0.
  1. **Average directions.** A 2×2 block of upper texels collapses into one texel, which lines up with one lower texel.
  2. **Interpolate probes.** A lower probe sits inside a cube of 8 upper probes. Lines from the 8 corners blend into the center, weighted by distance.
  3. **Combine.** The formula appears and fills in: "L + T × upper".
- Then the whole stack folds down level by level, with a pulse of light running from the top level to level 0.
- **On-screen text:** "Average 4 child directions", "Interpolate between 8 upper probes", "L + T × upper".
- **Narration:** "Then you merge from the top down. Average each group of four directions, blend between the eight nearest upper probes, and add what's beyond to what's close, scaled by how much of the view was open."
- **Graphics:** Make.

### Scene 1.7: From probes to pixels (1:55 to 2:05)

- **Shows:** A level-0 probe on the floor. Its direction texture tilts into a hemisphere, brighter near the surface normal (cosine weighting). The hemisphere collapses into a single colored dot, and the dot becomes a pixel of the final render, which wipes in.
- **On-screen text:** "Level 0, cosine-weighted, gives the lighting at each surface point."
- **Narration:** "Once everything has folded into level 0, each surface point sums those directions, favoring ones that face it head on. That's the lighting."
- **Graphics:** Make. Ends on `out/cascade.png`.

---

## Part 2: How we approximate it (2:05 to 3:15)

### Scene 2.1: Our reference renderer (2:05 to 2:20)

- **Shows:** Our cascade render and the brute-force render side by side, labeled. A small spec card lists the setup.
- **On-screen text:** "64³ voxel Cornell box, 6 levels, 8 × 8 directions at level 0." Then "Cascade: about 34 s. Brute force (4,096 rays per pixel): about 107 s."
- **Narration:** "Here's our reference version. It's a 64-cube voxel Cornell box with six levels. On the right is a brute-force render we use as ground truth."
- **Graphics:** Our renders, `out/cascade.png` and `out/brute_force.png`. These are 256 × 256 and will be scaled up with nearest-neighbor so the voxel look stays crisp.
- **Note:** The 34 s timing in the notes was measured before the later fixes. It should be re-measured before it goes on screen.

### Scene 2.2: What goes wrong (2:20 to 2:45)

Three problems, each with a small diagram and a crop of a real render.

1. **Too few directions at level 0.** A 4 × 4 direction texture is shown. The ceiling light falls inside one texel that also covers directions on the other side of the box face. The front face of the short block lights up when it should be dark.
2. **Parallax between levels.** A lower probe sits in a shadow. The upper probe it borrows from is a few voxels away and can see the light. Its light leaks into the shadow, so the shadows under the blocks come out weak.
3. **Probes inside walls.** An upper probe lands inside a solid voxel. It sees nothing, and blending it in darkens its neighbors.

- **On-screen text:** "Too few directions", "Parallax leak", "Probes inside walls".
- **Narration:** "Cutting corners like this has costs. With too few directions, a bright light smears into the wrong side of a surface. Upper probes sit somewhere else, so they can see light the lower probe can't. And some probes end up inside walls, which drags their neighbors darker."
- **Numbers (from notes):** With the 4 × 4 texture, the short block's front face reads 0.049 against a truth of 0.000. The floor shadow in front of it reads 0.281 against 0.138.
- **Graphics:** Make (diagrams). Needs "before" renders (see the asset list below).

### Scene 2.3: The fixes (2:45 to 3:00)

Each fix gets a before/after slider over the render.

1. **8 × 8 directions at level 0.** Before/after wipe on the short block's front face.
2. **Masking probes inside solids.** Probes inside walls blink out. The ones next to them reweight.
3. **The trilinear fix.** A lower probe shoots a short connecting ray to each of its 8 upper probes, so the path from the lower probe to the far light has no gaps. Rays that hit a wall on the way are blocked, and the leaked light disappears.

- **On-screen text:** A small results card that builds in.
  - "8 × 8 directions + masking: image error 0.41 → 0.23, brightness 71% → 85% of truth".
  - "Short block front: 0.049 → 0.008 (truth 0)".
  - "Trilinear fix: **[PLACEHOLDER]** numbers pending".
- **Narration:** "We fixed these three ways. More directions at level 0. Ignoring probes that sit inside solids. And for each lower probe, tracing a short ray to each of the eight upper probes, so light can't skip past a wall."
- **Numbers:** The first two lines come from the "R0 = 8 plus solid-probe masking" section of `notes/step1-reference-renderer.md`. The notes don't yet have results for the trilinear fix, so it stays a placeholder until they do.
- **Graphics:** Make (diagrams), plus before/after renders.

### Scene 2.4: The neural approximation (3:00 to 3:15) **[PLACEHOLDER: design not final]**

- **Shows:** A diagram of three inputs on the left: "level", "probe position" and "direction". They feed into a hash grid, drawn as a few stacked grids at different resolutions, and then into a small MLP, drawn as a few columns of nodes. Out the right side come radiance (r, g, b) and transmittance (one T per color channel). Next to it, one slice of a real cascade level and the network's version of that slice sit side by side.
- **On-screen text:** "A small network learns what each cascade level holds." The output comparison carries the "TBD" tag.
- **Narration:** "Instead of storing every level, we train a small network to answer the same question. Give it a level, a probe position and a direction, and it returns the light and transmittance the cascade would have stored."
- **Graphics:** Make (diagram). The output comparison is a placeholder frame until the model exists.
- **To confirm with the planner:** The architecture (whether it is a hash grid plus MLP), how level is fed in, and whether the merge runs on the network's output or the network learns merged values.

---

## Part 3: How we compress it (3:15 to 3:50)

### Scene 3.1: Weights instead of probe data (3:15 to 3:35)

- **Shows:** The six level blocks from Scene 1.3 stack into one tall bar labeled "about 804 MB [PLACEHOLDER: final number from the coder]". Next to it, a tiny bar labeled "network" appears, with a dashed outline and a "TBD" tag. The camera zooms in on the small bar so its size reads clearly.
- **On-screen text:** "Raw cascade data: **[PLACEHOLDER: about 804 MB]**." Then "Network: **[PLACEHOLDER]** MB."
- **Narration:** "The raw reference data is about 800 megabytes. The network's weights stand in for all of it."
- **Numbers:** Today `out/reference.pt` is 535,826,215 bytes, about 536 MB. That matches the arithmetic: each level holds 64⁴ / 2^i texels with 4 float32 values each (r, g, b, T), summed over 6 levels. Colored transmittance adds two more values per texel (6 instead of 4), which gives about 804 MB. The final number comes from the coder once colored transmittance lands. The narration number gets checked against it then.
- **Graphics:** Make (animated bar chart).

### Scene 3.2: Size against error (3:35 to 3:50) **[PLACEHOLDER]**

- **Shows:** Three renders side by side: brute force, reference cascade, and the network's result. Under them, a single line: compression ratio and error in the final lighting.
- **On-screen text:** "**[PLACEHOLDER]**× smaller, **[PLACEHOLDER]** error in final lighting".
- **Narration:** "Here's how small it gets, and what that costs in the final image." The rest is written once the results exist.
- **Graphics:** Make, using our own renders when they exist.
- **To confirm with the planner:** Which error metric to show (for example image L1 against brute force, or against the reference cascade).

---

## Part 4: Close (3:50 to 4:00)

### Scene 4.1: Summary card

- **Shows:** Three short lines, one per part, over a slow push on the final render.
- **On-screen text:** "Summary", then "Cascades: dense near, sparse far", "Reference: three fixes for leaks", "Network: **[PLACEHOLDER]** smaller".
- **Narration:** None, or a single closing line.

---

## Asset list

### Made from our own code (need the coder session or the user)

These renders don't exist in `out/` yet. Each would be saved as a separate file in `explainer/renders/` so the existing `out/` files stay untouched.

1. **Before render: 4 × 4 directions, no masking, no trilinear fix.** Needed for Scenes 2.2 and 2.3.
2. **Middle render: 8 × 8 directions and masking, no trilinear fix.** This is probably today's `out/cascade.png`. A named copy keeps it from being overwritten.
3. **After render: all three fixes.** This exists once the trilinear fix is done.
4. **Optional, per-level debug images.** One slice of each level's radiance, for Scenes 1.3 and 2.4.
5. **Optional, larger renders.** 512 × 512 or 1024 × 1024 would look sharper full screen. The 256 × 256 renders still work if scaled up with nearest-neighbor.

### Made in After Effects

All diagrams: probe grids, direction textures, interval shells, animated rays, the merge steps, the network diagram and the bar chart.

### Found online

None planned. If something is added later, its source and license get noted here.

---

## Repository and .gitignore

Project assets will live in `explainer/`. The planned layout is:

- `explainer/explainer.aep` for the After Effects project.
- `explainer/renders/` for the stills from our code.
- `explainer/output/` for rendered video.

Some files may need a `.gitignore` entry. I'm flagging them rather than deciding.

- **Rendered video** in `explainer/output/` can run to hundreds of megabytes.
- **Voxelized scenes** (`explainer/scenes/*.npz`). They are only about 40 KB at 64³ because they compress well, but they grow with the grid, and they can be rebuilt from the scripts.
- **The .blend files** (`explainer/scenes/*.blend` and Blender's `*.blend1` backups). They are small and can be rebuilt from the build scripts.
- **After Effects auto-save and cache folders** (for example `explainer/Adobe After Effects Auto-Save/`).

The `.aep` file itself is usually a few megabytes, so it could be committed or ignored. That choice is yours.

---

## Open questions

1. **Narration.** Voice-over (recorded by you, or text-to-speech), or on-screen captions only?
2. **Length.** Is about 4 minutes right, or should it be shorter?
3. **Music.** Music needs a license that allows reuse. Should there be any?
4. **Placeholders.** Should Parts 2.4 and 3 be built now with placeholders, or should we wait until the neural model has results?
5. **Font.** Is Inter fine?
