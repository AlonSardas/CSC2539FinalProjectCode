# Inverse Design of Knit and Purl Stitches Using Neural Fields

This is the code for the CSC2539 Physics Informed Neural Networks final project.

## Layout

The code expects to sit next to a `Results` folder, and writes its figures to a `Figures` folder that it creates
next to it:

```text
Code/        this folder: the package (Code/Code, imported as neuralstitches), experiments/, report_figures/, tests/
Results/
  Runs/2026_12_15_00_09_47/        the network of the report (final_model.pt, config.json) and its evaluations
  Benchmarks/fields_wide_10x10_n8_snap2_seed10000_kappa1_steps3000_pts16384/
                                   8 evaluation patterns, a per-pattern network for each, their reference-solver shapes
  ReportFigures/                   the inputs of the report figures (designs, the saved app session) and their saved results
Figures/Report/                    the figures, made by report_figures/ (created on the first run)
```

All the commands below are run from this folder (`Code/`), and their paths are relative to it.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run one of

```bash
uv sync --extra laptop    # CPU PyTorch
uv sync --extra cluster   # GPU PyTorch (CUDA 12.6 build)
```

uv installs Python 3.14 if it is missing. The 3D viewers and the apps (pyvista, Qt) are part of the normal install.
Run the tests with `uv run pytest`.

## The apps

Both apps load the report's network, `../Results/Runs/2026_12_15_00_09_47` (`DEFAULT_RUN` in
`Code/app/common.py`); `--run RUN_FOLDER` loads another run of `experiments/random_patterns_train.py`.

### Forward app (pattern to surface)

Paint the 10 x 10 stitch pattern and see the surface the network predicts for it.

```bash
uv run python -m neuralstitches.app.forward_app          # --run RUN_FOLDER, --refine N
```

On the left, choose what to paint with: **Knit** (+1), **Purl** (-1), **Value k** (any number from -10 to 10) or
**Flip** (a click turns a knit cell into purl and any other cell into knit; keys `K`, `P`, `N`, `T`), then click or
drag over the cells. On the right is the network's surface, which you can turn with the mouse. **Clear** sets the
pattern flat, **Fill all** paints every cell with the current value (in flip mode it flips every cell), **Save
pattern** (`S`) writes it as `.npy`, and **Check with optimization** (`C`) relaxes the thin-shell energy from a flat
sheet for the same pattern in a window of its own, next to the network's prediction. The network was trained on
values from -1 to +1, so cells outside that range are marked with an X.

### Backward app (surface to pattern)

A flat 10 x 10 stitch sheet (every stitch meshed 2 x 2, `--refine 5` for 5 x 5) that you deform with the mouse; the
surface follows by as-rigid-as-possible (ARAP) deformation with a bending term. Every edit is turned into a change of
the pattern, dp = (J^T J + lambda I)^-1 J^T u (`--regularization`, lambda = 0.1 by default), and the network's
surface for the suggested pattern is shown above the edited one.

```bash
uv run python -m neuralstitches.app.backward_app         # --run RUN_FOLDER, --regularization L, --flat, --refine N, --bending B, --anchors N
```

The sheet starts held by 5 blue anchors on each outer edge; `--anchors 0` starts without. The **Help** button lists
all the controls: drag a vertex to move it (it stays a handle, an orange marker), shift+drag pushes or pulls along the
view, ctrl+click adds an anchor, right-click or `X` removes a handle, `S` then drag a box groups handles, **Anchors**
(`L`), **Align** (`A`), **Reset view** (`V`), **Reset shape** (`R`), a slider for the bending stiffness, and **Save
state** (`Ctrl+S`), which writes the session (surfaces, handles, pattern, camera) to an `.npz` that
`report_figures/backward_example.py` draws.

**Check with optimization** (`C`, in both apps) relaxes the shell for the current pattern on a triangle mesh (each
stitch 3 x 3 squares, 10 curvature steps, as Niu et al.) in a separate window; it can also be run on a saved pattern:

```bash
uv run python -m neuralstitches.app.check_app PATTERN.npy     # (Ny, Nx) .npy; --run RUN_FOLDER, --refine N, --steps N, --no-window
```

The energy of this reference solver is `neuralstitches.triangle_shell.TriangleShell`, a PyTorch port of the mid-edge
discretization of libshell (Chen et al. 2018) with the St. Venant-Kirchhoff material.

## Reproducing the report

Every script below writes its numbers to a JSON file and prints them; the figure scripts take no options (their
settings are in the script). The results are already in `../Results`, so each step can be run on its own; scripts
that relax the shell keep the relaxed `.npz` files and reuse them (pass `--recompute` to `relax_patterns.py` to relax
again). RUN and BENCH below stand for

```bash
RUN=../Results/Runs/2026_12_15_00_09_47
BENCH=../Results/Benchmarks/fields_wide_10x10_n8_snap2_seed10000_kappa1_steps3000_pts16384
```

### Training (Sec. 3.4)

```bash
uv run python experiments/random_patterns_train.py --shift-weight 1 --tilt-weight 1 --spin-weight 1
```

20,000 Adam steps of 8 new patterns and 4096 Sobol points each, float32; about an hour on one NVIDIA TITAN RTX
(`--device cpu` works, slowly). It makes a new folder `../Results/Runs/<timestamp>/` with `config.json`,
`final_model.pt`, `history.json`, `penalties.json` and snapshots; `$RUN/config.json` holds the settings of the
report's run. Its evaluation on the benchmark (energy gap per pattern, per snapshot):

```bash
uv run python experiments/random_patterns_evaluate.py $RUN --benchmark $BENCH       # writes $RUN/evaluation_<benchmark>.json
```

### Figure 1 and Table 1 (Sec. 4.1)

```bash
uv run python report_figures/generated_patterns.py                                   # Fig. 1; also saves the 8 patterns
uv run python experiments/relax_patterns.py ../Results/ReportFigures/generated_patterns/patterns.npy --run $RUN
```

`relax_patterns.py` relaxes each pattern with the reference solver (about 12 s each) and compares it with the
network. Table 1 is `../Results/ReportFigures/generated_patterns/energies.json`: per pattern, the network's
stretching and bending energy (`network`), the errors with respect to `relaxed` (bending: network / relaxed - 1;
total: of stretching + bending), and `rms_distance`.

### Figure 2 (Sec. 4.1)

```bash
uv run python report_figures/forward_example.py
```

Draws the designs in `../Results/ReportFigures/` (`diagonal_stripes` and `failure_four_squares` are the two in the
report; `failure_t_shape` is a third), each with its reference-solver shape, and writes their energies and RMS
distances to `<design>/energies.json`.

### Cost of amortization (Sec. 4.2)

The benchmark: 8 patterns of seed 10000 and a separate network trained on each alone (GPU), then their
reference-solver shapes:

```bash
uv run python experiments/random_patterns_benchmark.py --n 8 --snap-fraction 0.25   # makes $BENCH
uv run python experiments/benchmark_triangle_check.py $BENCH                        # $BENCH/triangles/relaxed_refine{3,5}_K.npz, comparison.json
```

The comparison of the per-pattern networks, the shared network and the reference solver (the RMS distances in the
text) and the timing:

```bash
uv run python experiments/benchmark_full_comparison.py $BENCH --run $RUN            # $BENCH/triangles/full_comparison.json
uv run python experiments/time_network_vs_relaxation.py $BENCH --run $RUN           # $BENCH/triangles/timing.json
```

The timings depend on the machine; the report's are from a laptop CPU.

### Inverse design, Figures 3 and 4 (Sec. 4.3)

```bash
uv run python report_figures/backward_example.py
```

Fig. 3, from the saved session `../Results/ReportFigures/backward/backward_state.npz`; it relaxes the suggested pattern
once and writes the RMS distances, the energies and the number of stitches outside [-1, 1] to
`../Results/ReportFigures/backward/energies.json`.

The singular values of J (the 29 directions above sqrt(lambda) and the 23 to 28 at the patterns of Fig. 1), then Fig. 4:

```bash
uv run python experiments/pattern_jacobian_svd.py --run $RUN \
    ../Results/ReportFigures/{diagonal_stripes,failure_t_shape,failure_four_squares}/pattern.npy \
    ../Results/ReportFigures/generated_patterns/patterns.npy                         # $RUN/pattern_jacobian_svd.json
uv run python report_figures/jacobian_singular_values.py                            # Fig. 4, left
uv run python report_figures/jacobian_column.py                                     # Fig. 4, right
```

The locality of a single-vertex edit (the share of the squared pattern change outside the 3 x 3 stitches around it):

```bash
uv run python experiments/jacobian_locality.py --run $RUN                           # stitch (4, 4), lambda 0.001 ... 1: $RUN/jacobian_locality.json
uv run python experiments/jacobian_locality.py --run $RUN --all --lambdas 0.001 0.1 1   # every stitch: $RUN/jacobian_locality_all.json
```

## Earlier experiments: one network per pattern

```bash
uv run python experiments/single_pattern_train.py --pattern-file patterns/knit_3e_squiggles.txt \
    --kappa 1 --optimizer lbfgs --epochs 100 --points 4096 --xy-only
```

The pattern files are in `patterns/` (one patch each; the tiling header is ignored). They come from
[Niu et al.'s code](https://github.com/jeffersontide/knitogami2024), see `patterns/README.md`. Useful options:
`--device cpu|cuda`, `--dtype float64|float32`, `--snapshot-every N`, `--interpolate`, `--optimizer adam`.
A run writes the `.pt` weights and the `.json` numbers to `../Results/Tests` (set `KNIT_RESULTS` to write elsewhere);
the viewers turn them into plots:

```bash
uv run python experiments/view_result.py ../Results/Tests/<name>.pt              # surface and energy maps
uv run python experiments/single_pattern_view.py ../Results/Tests/<name>.pt      # snapshots with energies
uv run python experiments/plot_history.py ../Results/Tests/<name>.json           # energy vs epoch
```

On a GPU use `--device cuda --dtype float32` (float64 is about 32 times slower on consumer GPUs); the
finite-difference derivatives (`--derivatives finite_difference`) need float64. Saved results always hold CPU
tensors, so they can be viewed on any machine.
