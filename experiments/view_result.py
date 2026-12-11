"""Show a saved result in an interactive window: python experiments/view_result.py <result.pt>"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from energy import KnitEnergy  # noqa: E402
from network import DisplacementMLP  # noqa: E402
from plotting import plot_energy_maps, plot_result  # noqa: E402

torch.set_default_dtype(torch.float64)

parser = argparse.ArgumentParser()
parser.add_argument("result", help="a .pt file written by run_knit.py")
parser.add_argument("--per-cell", type=int, default=6, help="surface resolution per stitch")
args = parser.parse_args()

saved = torch.load(args.result, map_location="cpu")
config = saved["config"]
knit_energy = KnitEnergy(**config["material"])
pattern = config["pattern"]
model = DisplacementMLP(pattern_dim=config.get("pattern_dim", pattern.numel()), domain_size=knit_energy.domain_size(pattern))
model.load_state_dict(saved["state_dict"])
plot_result(model, knit_energy, pattern, saved["history"], config["x_label"], config["final_energy"], args.per_cell)
plot_energy_maps(model, knit_energy, pattern, args.per_cell)
plt.show()
