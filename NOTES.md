# Project notes

Status as of 2026-12-12. Squiggles pattern, Niu's parameters (Y=1, ν=0.4, h=0.5, dx=1.4, dy=1.2).

## Settled

- **Energy:** matches Niu's functional (formulas and constants checked against their code). On their final shape ours gives about 2.29 against their 2.149; the gap is probably discretization.
- **Sign convention:** K = +1, P = −1, with b0 = −κ·diag(s, −s), following Niu's code. The energy is exactly mirror-symmetric: E(R; κ) = E(mirror(R); −κ).
- **Network:** the (x, y)-only MLP (3×50, GELU) can represent Niu's folded shape (1% fit error).
- **Optimizer:** Adam folds, L-BFGS does not.
  - Adam, no ramp, 1500 steps, κ=+1, 4096-point-equivalent fresh Sobol batches of 512: all 5 seeds fold (energy 2.27 to 2.31, mean 2.29).
  - Adam at κ=−1, seed 3: energy 2.257, the same as κ=+1. One run; judged from the energy only, fold not measured.
  - L-BFGS, 100 epochs, 3 seeds × both signs: energy 2.39 to 2.46, none folded.
- **κ ramp:** not needed. With a 10-stage ramp the runs are slower to reach the same energy.
- **Untested explanation for Adam vs L-BFGS:** Adam's fresh random points each step act like Niu's vertex noise.

## Open: whole pattern as network input

- With the 240-value pattern as input, Adam stays at energy 3.0 for 1500 steps.
- After 300 local steps the output mean had drifted to uz ≈ −45 (xy-only: −1.1) with almost no shape variation. The energy has zero gradient on a constant offset, so nothing restores it.
- Rescaling the first-layer x, y init (commit 636ef3b) did not fix it. First-layer gradients at init are the same size for pattern and x, y columns.
- Next: fix the translation null mode (pin it, e.g. subtract the mean displacement, and/or a much smaller learning rate on the pattern columns). Test on the laptop for about 100 steps first.

## Ideas (not implemented)

- **Pattern encoder plus conditioning (FiLM).** The network takes only (x, y). A small encoder turns the whole pattern into a short code (about 8 to 16 numbers), and in each hidden layer the code scales and shifts the activations: `h -> gamma(code) * h + beta(code)`. With gamma = 1 and beta = 0 at init the net starts as the (x, y)-only net, and the pattern enters only by modulation, so the two inputs have different roles. Relevant for the goal of one network for many 10x10 patterns (the code is what changes from pattern to pattern). Related options: a hypernetwork (the code produces weights), Fourier features on (x, y) only.

## 10x10 target (single pattern first)

Pattern: `patterns/knit_10x10_squiggles_crop.txt` (flat energy 1.25). Goal: one network for many 10x10 patterns, after it learns one.

- xy-only net, Adam 600 steps, seed 3: energy 0.92, z std 0.82 over the sheet.
- Pattern-input net with the (x, y) columns at the (x, y)-only scale and zero pattern columns: stays flat (1.25). Penalties on mean displacement, mean normal and spin (`--shift-weight`, `--tilt-weight`, `--spin-weight`) remove the offset drift but do not unstick it.
- Same net with the (x, y) first-layer columns multiplied by a further 10: energy 0.917, z std 1.07, like the xy-only net. By 3 it is not enough (1.26, drifts); by 3 with all weights doubled it also learns (0.973). One seed, not yet in the code.
