"""What the apps share: the default network, the look of the windows, and the button that checks a pattern by optimization."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# the network the apps start from: the same training as 2026_12_13_20_57_13 (width 128, the "wide" pattern family with 2 snapped of 8,
# 20,000 steps, 4096 points per pattern, decaying learning rate) plus the rigid-mode penalties (shift, tilt, spin, weights 1), so
# the surfaces do not drift or tilt. Without the penalties: 2026_12_13_20_57_13; the width-50 network on the tanh family:
# 2026_12_12_20_49_46 (--run).
DEFAULT_RUN = Path(__file__).resolve().parents[3] / "Results" / "Runs" / "2026_12_15_00_09_47"

ABOVE, BELOW = "#ff9f1c", "#8e44ad"  # the colours of the stitch values above +1 and below -1

STYLE = """
QToolBar { spacing: 8px; padding: 8px; background: #f3f6fa; border-bottom: 1px solid #d5dde8; }
QToolButton { padding: 5px 11px; border: 1px solid #1b2a41; border-radius: 7px; background: #ffffff; color: #1b2a41; font-weight: 600; }
QToolButton:hover { background: #e3ebf5; }
QToolButton:pressed, QToolButton:checked { background: #1b2a41; color: #ffffff; }
QLabel, QRadioButton { color: #1b2a41; font-weight: 600; }
QSlider::groove:horizontal { height: 6px; background: #c9d3e0; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #1b2a41; border-radius: 3px; }
QSlider::handle:horizontal { background: #1b2a41; width: 16px; margin: -6px 0; border-radius: 8px; }
QStatusBar { background: #f3f6fa; color: #1b2a41; }
"""


def check_options(run, stitch_size: tuple[float, float], snapshot: int | None = None) -> list[str]:
    """The command line options that make check_app use the same network and stitch size as the app that starts it."""
    return ["--run", str(run), "--stitch-size", *map(str, stitch_size)] + ([] if snapshot is None else ["--snapshot", str(snapshot)])


def start_check_window(pattern: np.ndarray, options: list[str]) -> Path:
    """Relax the shell energy from a flat sheet for the pattern, in a window of its own (it takes a while). Returns the saved pattern file."""
    path = Path(tempfile.mkdtemp(prefix="pattern_to_check_")) / "pattern.npy"
    np.save(path, np.asarray(pattern, dtype=float))
    subprocess.Popen([sys.executable, "-m", "neuralstitches.app.check_app", str(path), *options])
    return path
