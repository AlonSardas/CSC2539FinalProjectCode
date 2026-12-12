"""Show a saved result in an interactive window: python experiments/view_result.py <result.pt>"""
import argparse

import matplotlib.pyplot as plt
import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.plotting import plot_energy_maps, plot_result

torch.set_default_dtype(torch.float64)

parser = argparse.ArgumentParser()
parser.add_argument("result", help="a .pt file written by single_pattern_train.py")
parser.add_argument("--per-cell", type=int, default=6, help="surface resolution per stitch")
args = parser.parse_args()

saved = torch.load(args.result, map_location="cpu")
config = saved["config"]
knit_energy = KnitShellMaterial(**config["material"])
pattern = config["pattern"]
model = DisplacementMLP(pattern_dim=config.get("pattern_dim", pattern.numel()), domain_size=knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0]))
model.load_state_dict(saved["state_dict"])
plot_result(model, knit_energy, pattern, saved["history"], config["x_label"], config["final_energy"], args.per_cell)
plot_energy_maps(model, knit_energy, pattern, args.per_cell)
plt.show()
