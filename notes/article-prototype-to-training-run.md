# Article draft: the prototype is never what you train with

This is a draft for the user to review. Nothing has been posted.

## Terms used

These are the words ML engineers use for each stage. The article sticks to them.

| Stage | Term in the article | Other names people use |
|---|---|---|
| The first basic version | prototype | naive implementation, baseline, proof of concept |
| The slow version, kept to check results | reference implementation | ground truth path |
| Working out the cost on paper | back-of-the-envelope estimate | napkin math |
| Measuring where the time goes | profiling | finding the bottleneck, the hot path |
| Speed per unit of work | time per step, throughput | wall-clock time, samples per second |
| Making it fast | optimization | fused kernels, moving work to the GPU |
| The real thing | the training run | training at scale |

## Article

**The prototype is never what you train with**

A lot of ML engineering happens between "the idea works" and "start the training run". It rarely gets written about, and it decides whether the run takes an afternoon or a month.

It goes in four stages.

**1. Prototype.** You write the most basic version of the idea, in plain PyTorch, at a small size. Its only job is to show that the idea works. It is the default implementation of everything: every operation written the obvious way, every intermediate result stored in memory.

**2. Estimate.** Before training anything, you measure the time per step and multiply it out. Steps per run, runs per experiment, and the number of experiments you expect to need. This back-of-the-envelope estimate takes ten minutes. For a prototype, the answer is usually days or months.

Some ideas end right here, on paper. One design I considered needed a small network evaluated about 260 million times per frame. The arithmetic ruled it out, and I never built it.

**3. Profile and optimize.** You profile the prototype to find where the time goes. The bottleneck is almost never where you'd guess. Then you fix the worst part, measure again, and repeat.

**4. Train.** Only now do you start the long run.

**One example**

I'm building a model that approximates a lighting method called radiance cascades. The cascade produces the training targets, which means its speed sets how much data a training run sees.

The prototype took 2,351 ms for one pass on my MacBook's GPU. Profiling showed that a single line, a reshape followed by a mean, took about 850 ms of that. Rewriting that one line brought the pass to about 1,550 ms.

The rest of the time was the GPU reading and writing temporary tensors between hundreds of small operations. I replaced those with a few fused GPU kernels, which keep the intermediate values in registers. The pass went to 85 ms, then to 34 ms.

That is about 70× faster, with the same output to within float rounding.

**Three things I'd pass on**

- **Keep the prototype as the reference implementation.** The slow version is the one you trust. Every optimized version gets checked against it, number for number.
- **Measure every optimization.** Several ideas that looked obviously good did nothing. Batching more work per step didn't help. Half precision wasn't faster. One change I was sure about made things 5% slower. I only know because I timed each one before and after.
- **Estimate again after optimizing.** The estimate tells you when to stop optimizing and start training.

The prototype answers "does this work?". The optimized version answers "can I afford to train it?". They are different pieces of code, and most of the engineering sits in the gap between them.

## Notes for the user

- The numbers are from `notes/realtime-profile.md`: 2,351 ms, about 850 ms in one line, about 1,550 ms, 85 ms, 34 ms, and 70×.
- "Days or months" is stated as the general pattern. Our own measured gap is the 70× on one pass.
- The article doesn't say the training run has happened, and it doesn't claim real time.
- It says "I", like the LinkedIn post.
- It is about 450 words. It can be cut down for a LinkedIn post or extended for a blog.
