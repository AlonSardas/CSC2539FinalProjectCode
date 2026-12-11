# Inverse Design of Knit and Purl Stitches Using Neural Fields

This is the code for the CSC2539 Physics Informed Neural Networks final project.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from this folder run one of

```bash
uv sync --extra laptop --python 3.14    # CPU PyTorch, exact pins (uv installs Python 3.14 if it is missing)
uv sync --extra cluster --python 3.10   # GPU PyTorch (CUDA 12.6 build) for a GPU machine with Python 3.10
```

Add `--extra view` for the 3D viewers (pyvista).

## Running

```bash
uv run python experiments/run_knit.py --pattern-file patterns/knit_3e_squiggles.txt \
    --kappa 1 --optimizer lbfgs --epochs 100 --points 4096 --xy-only
```

The pattern files are in `patterns/` (one patch each; the tiling header is ignored). They come from
[Niu et al.'s code](https://github.com/jeffersontide/knitogami2024), see `patterns/README.md`. Useful options:
`--device cpu|cuda`, `--dtype float64|float32`, `--snapshot-every N`, `--interpolate`, `--optimizer adam`.
Results (`.pt` weights and `.json` numbers) and figures are written next to this folder, to `../Results/Tests`
and `../Figures/Tests`; set `KNIT_RESULTS` and `KNIT_FIGURES` to write elsewhere.

## Viewing results

```bash
uv run python experiments/view_result.py ../Results/Tests/<name>.pt          # surface and energy maps
uv run python experiments/view_snapshots.py ../Results/Tests/<name>.pt       # snapshots with energies
uv run python experiments/plot_history.py ../Results/Tests/<name>.json       # energy vs epoch
```

## On a GPU machine

```bash
git clone <repo> && cd <repo>
uv sync --extra cluster --python 3.10   # the cluster Python, no download
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run python experiments/run_knit.py --pattern-file patterns/knit_3e_squiggles.txt \
    --kappa 1 --optimizer lbfgs --epochs 100 --points 4096 --xy-only --device cuda --dtype float32
```

Use `--dtype float32` on consumer-class GPUs (float64 is about 32 times slower there). The
finite-difference derivatives (`--derivatives finite_difference`) need float64. Saved results always hold CPU
tensors, so copy the `.pt` and `.json` files to a machine with a display and view them there.
Run the tests with `uv run pytest`.
