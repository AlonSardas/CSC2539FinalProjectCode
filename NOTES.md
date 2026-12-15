# Project notes

Status as of 2026-12-12. Niu's parameters: Y=1, ν=0.4, h=0.5, stitch size dx=1.4, dy=1.2. Network: MLP, 3×50, GELU.

## Settled (one pattern, the squiggles)

- **Energy:** matches Niu's functional (formulas and constants checked against their code). On their final shape ours gives about 2.29 against their 2.149; the gap is probably discretization.
- **Sign convention:** K = +1, P = −1, with b0 = −κ·diag(s, −s), following Niu's code. The energy is exactly mirror-symmetric: E(R; κ) = E(mirror(R); −κ).
- **Network:** the (x, y)-only MLP can represent Niu's folded shape (1% fit error).
- **Optimizer:** Adam folds, L-BFGS does not.
  - Adam, no ramp, 1500 steps, κ=+1, 512 fresh Sobol points per step: all 5 seeds fold (energy 2.27 to 2.31, mean 2.29). κ=−1, seed 3: energy 2.257, the same.
  - L-BFGS, 100 epochs, 3 seeds × both signs: energy 2.39 to 2.46, none folded.
  - The κ ramp is not needed. Untested explanation for Adam vs L-BFGS: Adam's fresh random points each step act like Niu's vertex noise.

## The whole pattern as network input (10×10)

- With the pattern as input the network stayed flat at first (energy 3.0 on the 240-value squiggles, 1.25 on the 10×10 crop) while the output drifted by a huge constant. Penalties on the rigid modes (`--shift-weight`, `--tilt-weight`, `--spin-weight`) removed the drift but did not make it learn.
- **What fixed it:** multiplying the first-layer weights of the x, y inputs by a further 10 at the start (`--xy-init-scale 10`, on top of the rescale by √(fan_in/2) and zero pattern columns). On the 10×10 crop, 5 seeds, 1500 steps: energy 0.904 to 0.923 against 0.865 to 0.872 for xy-only. A factor 3 was not enough. Not yet understood beyond "the x, y signal has to beat the many pattern weights in Adam's first steps".
- Five fixed patterns at once (`patterns/predefined10X10`, 3000 steps): mean energy 0.937 against 1.284 for the flat sheet (diagonal 0.931, checker 0.918, halves 0.917, circle 0.965, anti-circle 0.954). The shapes keep "breathing" at the end because the learning rate is constant.

## Random patterns: one network for many patterns

- **Generator** (`neuralstitches.pattern_fields`): white noise blurred with Gaussian widths σx, σy ~ U(1, 3) cells, rescaled to mean 0 / std 1 and then to a random mean ~ U(−0.3, 0.3) and std ~ U(0.8, 1), then tanh. Values in (−1, 1); no hard threshold.
- **Benchmark** (`random_patterns_benchmark.py`), made once: 10 patterns from seed 10000, each with its own xy-only network (3000 steps, 16384 points). `fields_10x10_n10_seed10000_kappa1_steps3000_pts16384`. Reference energies 0.208 to 0.365 (mean 0.279), about 65% of the flat sheet (mean 0.426).
- **Training** (`random_patterns_train.py`): each step 8 new random patterns and shared Sobol points, one Adam step on the mean energy, 20,000 steps, lr 0.01. **Evaluation** is a separate step (`random_patterns_evaluate.py`): the gap of the network's energy on the benchmark patterns to the references, (network − reference) / reference.

| run | mean gap, step 0 | best | step 20,000 |
|---|---|---|---|
| constant lr 0.01, 16384 points | 65.6% | 11.4% (step 6000) | 49.1% |
| cosine decay 0.01 → 0.0001, 4096 points | 65.6% | 6.1% (the end) | 6.1% |
| cosine decay 0.01 → 0.0001, 16384 points | 65.6% | 6.6% (the end) | 6.6% |

- Constant lr: the gap plateaued at 11 to 13% from step 6000, then jumped to 53% between steps 14,000 and 15,000 and did not recover (cause not verified; probably one destabilizing step at the large learning rate).
- With the smooth decay the gap falls steadily to 6.1%, no break (one run). Judged by eye on 4 benchmark patterns, the big network's surfaces look similar to the xy-only references. The comparison viewer is `random_patterns_compare_view.py`.
- More points per step do not help: 16384 points end at 6.6% against 6.1% for 4096 (one run each), at 2.5× the time and 4× the memory. Both level off near 6%, so the limit is probably not the sampling noise. Use 4096 points.
- **Speed:** a step with 8 patterns × 4096 points takes about 55 ms on the GPU, 1.1 GB. The first test took 0.97 s per step because the pattern generation on the shared cluster's CPU used many threads (722 ms per step); `--threads 1` (now the default) fixed it. 16384 points per pattern: about 140 ms per step, 4.8 GB.

## Open

- **Shape distance:** the evaluation measures energy only. A per-pattern distance between the big network's surface and the reference's would back up "looks similar"; the two can sit in different local minima with similar energy.
- **Hard patterns:** generalization to ±1 patterns like Niu's is untested.
- **Capacity and roles:** a wider network (a departure from 3×50) and the pattern encoder with FiLM below.
- **Assumption for the app, for now:** the user keeps the anchors, so the sheet cannot move rigidly and the tracked field u is pure deformation. u is the change between what the user saw before and after each update (ARAP's few iterations per mouse move, as displayed), with no settling step and no removal of rigid motion. If anchors are removed or moved far, u would contain a rigid part; the fix then is to subtract the best rigid fit before sending u to the network.
- **Later: inverse design.** Optimize a pattern through the trained network to match a target shape. The patterns the network trained on are soft, so the relaxation passes through values it has seen.

## Ideas (not implemented)

- **Pattern encoder plus conditioning (FiLM).** The network takes only (x, y). A small encoder turns the whole pattern into a short code (about 8 to 16 numbers), and in each hidden layer the code scales and shifts the activations: `h -> gamma(code) * h + beta(code)`. With gamma = 1 and beta = 0 at init the net starts as the (x, y)-only net, and the pattern enters only by modulation, so the two inputs have different roles. Related: a hypernetwork (the code produces weights), Fourier features on (x, y) only.

## App: from the user's deformation back to the pattern

The network is a function f: pattern → deformation u at the grid. The user's edit gives a small field du; the pattern change that produces it comes from the linearization du = J dp, with J = ∂f/∂p (3n × 100). J depends on the pattern, so it is recomputed at the current suggested pattern before every step (a Gauss–Newton-like walk along the edits; the result now depends on the path of the edits). `DisplacementMLP.pattern_jacobian` builds it from the output side, a 3 × width matrix per point, in about 4 ms (autograd's reverse Jacobian: 5.5 s; forward mode: 0.2 s). Keep the solve for P in torch too: numpy's BLAS right after torch's threads took 150 ms instead of 8 ms. On a 0.8 pull of the middle vertex: |dp| 7.4 vs 7.2 with J fixed at the start, the two differ by 2.0; the network reproduces 50% of the deformation vs 46%.

- **The realization (the user's):** to get dp from du you **invert** the linearization, dp = J⁻¹ du, accurate up to the linear assumption. My first version used Jᵀ du (autograd's backward pass, the gradient direction times an arbitrary step η = 1). That is the transpose, not the inverse; they are equal only if JᵀJ = I, which is far from true here. On the real network (pull of the middle vertex, 0.05 to 0.8, suggested pattern run through the full non-linear net): error with the inverse 6% to 15%, with Jᵀu (η = 1) 290% to 470%.
- **Regularized inverse:** dp = (JᵀJ + λI)⁻¹ Jᵀ du. J is not square (1323 × 100) and ill-conditioned (singular values from 4.4 down to about 0). Each direction is scaled by σ/(σ² + λ) instead of 1/σ: directions with σ² ≫ λ are inverted fully, directions with σ² ≪ λ are damped to nearly zero (cutoff at σ ≈ √λ). λ also keeps dp small, which keeps the linearization accurate. The price: a larger λ reproduces less of the deformation. `fit` = 1 − |J dp − u| / |u| says how much of the deformation the pattern can produce at all.
- **The network responds to the pattern about 40× less in x and y than in z:** largest singular value of the ux block 0.10 (10th: 0.04), uy 0.20 (10th: 0.05), uz 4.4 (10th: 1.4). The pattern controls bending and lifting, hardly in-plane shifts. A mouse drag has sideways components, so with a small λ the inverse chases them with huge pattern changes (largest change 41, 98 of 100 stitches out of range) for almost no gain.
- **How λ = 0.1 was chosen, honestly:** I looked at the singular values: the in-plane responses are about 0.1 to 0.2, so σ² is about 0.01 to 0.04, and the z responses are 1.4 and above, so σ² is about 2 and above. A λ between the two damps the in-plane directions and keeps the z ones. I then tried 0.001, 0.01, 0.1 and 1 and took 0.1. It is not optimized. Measured (largest dp / fit residual): pull up in z: λ 0.001: 0.23 / 0.10, λ 0.1: 0.11 / 0.16, λ 1: 0.07 / 0.34; sideways pull: λ 0.001: 1.59 / 0.85, λ 0.1: 0.04 / 0.99 (correctly: the pattern cannot do this).
- **More principled choices, not done:** L-curve (residual against |dp|), the discrepancy principle (residual = the unreachable part, about 6% for a z pull), truncated SVD, or drop the guess and solve the constrained least squares min |J dp − du| subject to −1 ≤ p₀ + dp ≤ 1 (100 unknowns, milliseconds, with a tiny ridge for stability).
- **Status:** the suggested pattern (start + the accumulated dp) is only displayed, with X marks and orange / purple cells for values outside −1 ... +1; it is not yet applied to the network, so the surface on the right does not change. Next: apply it and recompute the surface, and the constrained solve.

## App: check with optimization

- **Why:** the network's surface is what we want to compare with a standard relaxed configuration of the suggested (soft) pattern; Niu's solver is the reference, not our own continuous energy (they differ by about 7%).
- **Port instead of a dependency:** libshell (evouga/libshell, C++, Eigen only, MPL-2.0) has no Python binding and no PyPI package. To keep the package standalone, `triangle_shell.py` re-implements its mid-edge-average bending (normal on an edge = mean of the two face normals, no edge variables) and the St. Venant-Kirchhoff material in torch, from the published formulas. Niu's fork uses edge directors instead (extra DOFs), so small differences are expected.
- **Checks done:** gradient equals finite differences (1e-9); rigid invariance; on Niu's squiggles patch (10x24 stitches) the relaxed total energy is 2.35 (refine 3; 2.39 at refine 2) against his 2.149: stretching 0.051 vs 0.072, bending 2.30 vs 2.08. Against a compiled libshell (MidedgeAverage + StVK, a throwaway C++ program linked to its liblibshell.a, kept outside the repo): on a strongly deformed mesh with soft stitch values the stretching and bending energies agree to 15 digits and the gradients to 5e-15. The check caught a real bug: libshell's face normals are the *unnormalized* cross products (the mean edge normal is area-weighted); with unit normals the bending energy was 2.44 instead of 1.06. The Niu comparison above is unchanged by the fix (near-flat meshes).
- **Sign:** libshell's second form has the opposite sign to ours (`geometry.compute_fundamental_forms`: b = N . d_a d_b R, a bowl toward +z has b > 0): on z = 0.1 x^2 libshell gives -0.160, ours +0.163. The port negates it (a test checks it against the continuous form); without that the relaxed sheet was the mirror image of the network's. Now the z-correlation of the relaxed and network surfaces is +0.88 to +0.93, and the oracle agrees when libshell gets the negated rest form.
- **Where the sign differs from Niu's code:** his rest form is the same numbers as ours (`bbar = E^T diag(xCurv s, yCurv s) E`, `GrowthHelper::computeBbarsOrthoGrowthViaBbar`, no sign flip) and his face normal is the same, e2 x e0 = (v1-v0) x (v2-v0). His current second form (`ExtendedTriangleInfo::computeSecondFundamentalForm`, with edge-director angles alpha = theta/2) evaluated on the bowl z = 0.1 x^2 gives +0.157 and +0.178 on two interior faces, ours +0.160 and +0.175: same sign. So his older code agrees with our convention and the current evouga/libshell mid-edge-average form is the one that is negated. His saved squiggles surface also has the low energy in our convention (2.50) and not in its mirror (5.31).
- **Solver:** L-BFGS with strong Wolfe line search, curvature raised in 10 equal steps, a small out-of-plane push (0.01 h) before each step, as in his `Sim_Knit.cpp`.

## 2026-12-13: wide patterns, width 128, diagnostics

- **Why:** the network predicts flatter surfaces than the relaxation, and the backward app saturates at +-1. Diagnostic (25 patterns, current 4k net vs `TriangleShell` relaxation, results in `../Results/Tests/diagnostic_flatness/`): flatness ratio 0.69 soft / 0.65 hard patterns, energy gap 7.3% soft / 11.6% hard; the per-pattern xy-only reference nets (same 3x50 width) are as deep as the relaxation (ratio 1.19, rms 0.23 from it), so width 50 can represent a single surface, the flatness is in the one-network-for-all-patterns model. The energy is a weak guide to depth (a surface 40% too shallow costs only ~3% more energy).
- **Capacity checks on the 4k net:** no dead units; about 28 of 50 directions carry 99% of the activation variance per layer; the response to the 100 pattern values has rank at most 50 (first layer has 50 units), 22 directions above 10% of the largest response. First-layer pattern columns move the output about 3x less than x, y (std 0.41 vs 1.39).
- **Changes (all new runs):** hidden width 128 (`--hidden-dim`, the width is read from the saved weights, so old runs load); the pattern columns of the first layer are no longer zeroed (the zeroing was added on 2026-12-12 together with the x,y rescale and `--xy-init-scale 10`; the notes show no test of the zeroing on its own); the x,y rescale and the x10 stay.
- **Pattern families** (`pattern_fields.PATTERN_FAMILIES`, `--pattern-family`): `tanh` is the first one (squashed into (-1, 1), blur 1-3, mean +-0.3, std 0.8-1; it reproduces the benchmark `fields_10x10_n10_seed10000_...` exactly; the tanh was my addition to the user's spec, which wanted the values beyond +-1). `wide` is the default: the field itself, blur 0.5-2, mean +-0.5, std 0.3-0.8 (all the user's choices). Snapping (`--snap-fraction`, default 0.25 = 2 of 8 per batch, exact): the finished field, +1 where >= 0 and -1 where < 0.
- **Not reproducible any more:** the 4k run itself (width 50, zeroed columns, tanh family).

## Where things are

Experiments are standalone scripts in `experiments/` (trainer + viewer pairs); shared code is in the package (`Code/`, imported as `neuralstitches`); `Code/utils` is generic. Runs make their own timestamped folder in `../Results/Runs`, benchmarks go in `../Results/Benchmarks`.

| experiment | trainer | viewer |
|---|---|---|
| one pattern | `single_pattern_train.py` | `single_pattern_view.py`, `view_result.py`, `plot_history.py` |
| fixed patterns | `predefined_train.py` | `predefined_view.py`, `predefined_plot_energy.py` |
| random patterns | `random_patterns_benchmark.py`, `random_patterns_train.py`, `random_patterns_evaluate.py` | `random_patterns_benchmark_view.py`, `random_patterns_benchmark_plot.py`, `random_patterns_plot.py`, `random_patterns_compare_view.py` |
| the generator | | `pattern_fields_view.py` |

The backward app (`Code/app/`, `python -m neuralstitches.app.backward_app`): a flat 10 × 10 stitch sheet, each stitch meshed 2 × 2 (21 × 21 vertices; `--refine 5` for 51 × 51), deformed with the mouse in a Qt window (toolbar with buttons and a slider) around a pyvista view, by ARAP (handles, pins, groups) plus a thin-plate bending term (slider, default 1; plain ARAP allows sharp creases because bending is free for it). The sheet starts held by 5 draggable anchors per outer edge (removes the rigid motions); the Align button fits the shape rigidly back to the rest sheet, like the training penalties on shift, tilt and spin. Terrain camera style (turns around z, no roll). The displacement field u of every change (new positions minus the previous ones) is tracked by `DeformationTracker` and printed after every change; next: send u backwards through the network to gradients in the knit pattern.
