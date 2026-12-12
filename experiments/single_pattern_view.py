"""Step through the training snapshots of single_pattern_train.py results with a slider (or the left/right keys).

python experiments/single_pattern_view.py <result.pt> [<result2.pt> ...] [--labels A B] [--columns N] [--png out.png [--snapshot K]]
Several results are shown side by side (or in a grid) with the same camera, see neuralstitches.utils.pyvistautils.
"""
import argparse

from neuralstitches.utils.pyvistautils import view_snapshots

parser = argparse.ArgumentParser()
parser.add_argument("results", nargs="+", help=".pt files written by single_pattern_train.py with snapshots")
parser.add_argument("--labels", nargs="+", default=None, help="a title for each result")
parser.add_argument("--columns", type=int, default=3, help="panels per row")
parser.add_argument("--per-cell", type=int, default=4, help="surface resolution per stitch")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
parser.add_argument("--snapshot", type=int, default=-1, help="with --png: which snapshot (default: the last)")
args = parser.parse_args()
view_snapshots(args.results, args.labels, args.per_cell, args.png, args.snapshot, args.columns)
