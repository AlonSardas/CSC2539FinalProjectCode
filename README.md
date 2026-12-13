# Inverse Design of Knit and Purl Stitches Using Neural Fields

This is the code for the CSC2539 Physics Informed Neural Networks final project.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from this folder run one of

```bash
uv sync --extra laptop    # CPU PyTorch
uv sync --extra cluster   # GPU PyTorch (CUDA 12.6 build)
```

uv installs Python 3.14 if it is missing. The 3D viewers and the deformation app (pyvista) are part of the normal install.

## Running

```bash
uv run python experiments/single_pattern_train.py --pattern-file patterns/knit_3e_squiggles.txt \
    --kappa 1 --optimizer lbfgs --epochs 100 --points 4096 --xy-only
```

The pattern files are in `patterns/` (one patch each; the tiling header is ignored). They come from
[Niu et al.'s code](https://github.com/jeffersontide/knitogami2024), see `patterns/README.md`. Useful options:
`--device cpu|cuda`, `--dtype float64|float32`, `--snapshot-every N`, `--interpolate`, `--optimizer adam`.
A run only trains and saves data: the `.pt` weights and the `.json` numbers are written to `../Results/Tests`
(set `KNIT_RESULTS` to write elsewhere). The viewers below turn them into plots.

## Viewing results

```bash
uv run python experiments/view_result.py ../Results/Tests/<name>.pt          # surface and energy maps
uv run python experiments/single_pattern_view.py ../Results/Tests/<name>.pt       # snapshots with energies
uv run python experiments/plot_history.py ../Results/Tests/<name>.json       # energy vs epoch
```

## On a GPU machine

```bash
git clone <repo> && cd <repo>
uv sync --extra cluster
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run python experiments/single_pattern_train.py --pattern-file patterns/knit_3e_squiggles.txt \
    --kappa 1 --optimizer lbfgs --epochs 100 --points 4096 --xy-only --device cuda --dtype float32
```

Use `--dtype float32` on consumer-class GPUs (float64 is about 32 times slower there). The
finite-difference derivatives (`--derivatives finite_difference`) need float64. Saved results always hold CPU
tensors, so copy the `.pt` and `.json` files to a machine with a display and view them there.
Run the tests with `uv run pytest`.

## Forward app (pattern to surface)

The other direction: paint the 10 x 10 stitch pattern and see the surface the network predicts for it.

```bash
python -m neuralstitches.app.forward_app          # --run RUN_FOLDER (default: the 4096-point decay run), --refine N
```

On the left, choose what to paint with: **Knit** (+1), **Purl** (-1) or **Value k** (any number from -10 to 10; keys `K`, `P`, `N`), then click or drag over the cells. On the right is the network's surface, which you can turn with the mouse. **Clear** sets the pattern flat, **Fill all** paints every cell with the current value, and **Check with optimization** (`C`) relaxes the thin-shell energy from a flat sheet for the same pattern in a window of its own, next to the network's prediction. The network was trained on values from -1 to +1, so cells outside that range are marked with an X. It shares the heatmap, the 3D view, the network loading and the check button with the backward app (`neuralstitches.app.common`).

## Backward app (surface to pattern)

A flat 10 x 10 stitch sheet (every stitch meshed 2 x 2, `--refine 5` for 5 x 5) that you deform with the mouse; the surface follows by as-rigid-as-possible (ARAP) deformation with a bending term (default stiffness 1), so it does not crease sharply. The window is a Qt window around a pyvista 3D view.
Open it from any folder with the venv active:

```bash
python -m neuralstitches.app.backward_app            # --run RUN_FOLDER (default: the 4096-point decay run), --flat, --refine N, --bending B, --anchors N
```

The sheet starts held by 5 blue anchors on each outer edge (16 in all, which also removes the rigid motions of the sheet); `--anchors 0` starts without. Anchors are ordinary handles: drag them, remove them, add more. The buttons are in the toolbar at the top right; the **Help** button lists all the controls: drag a vertex to move it (it stays a handle, an orange marker), shift+drag pushes or pulls along the view, ctrl+click adds an anchor, right-click or `X` removes a handle, `S` then drag a box groups vertices, **Anchors** (key `L`) puts the default anchors back or removes them, **Align** (`A`) moves the whole shape rigidly back into the frame of the rest sheet, **Reset view** (`V`), **Reset shape** (`R`), **Group handles** (`S`, then drag a box around the handles to move together), and a slider sets the bending stiffness (0 is plain ARAP, where creases are free).
Dragging the background turns the view around the vertical z axis (left-right) and tilts it (up-down), with no roll; the wheel zooms.

Every change of the surface is turned into the displacement field u (new positions minus the previous ones, one (ux, uy, uz) per vertex) by `neuralstitches.app.tracking.DeformationTracker`; the app prints a summary line of it after every change (`--print-deformation off|summary|full`), and the network step will be another listener.

**Check with optimization** (button, key `C`): opens a second window that relaxes the thin-shell energy from a flat sheet for the suggested pattern (soft values as shown, not rounded to +-1) in 10 curvature steps, as Niu et al. do, and shows it next to the network's prediction with both energies and the rms distance after the best rigid motion. It runs in a process of its own (about 15 s on 4,000 triangles); it can also be started on a saved pattern:

```bash
python -m neuralstitches.app.check_app PATTERN.npy     # (Ny, Nx) .npy; --run RUN_FOLDER, --refine N, --steps N, --no-window
```

The energy is `neuralstitches.triangle_shell.TriangleShell`, a PyTorch version of the mid-edge-average discretization of libshell (Chen et al. 2018) with the St. Venant-Kirchhoff material, so the package has no compiled dependency.
